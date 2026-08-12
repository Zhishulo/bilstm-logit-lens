"""
intervention.py —— 因果干预模块（v3 事后特征干预版）
====================================================
在模型推理过程中对中间隐状态进行干预，验证特定维度/时间步
对最终决策的因果影响。

核心改进（v2→v3）：
v2 通过逐时间步 LSTM 前向传播修改 hidden+cell state，但双向 LSTM
反向层无法在逐时间步模式下访问未来上下文，导致 stepwise 输出与
full forward 输出不一致（即使无干预也存在偏差）。

v3 采用"事后特征干预"(Post-hoc Feature Intervention)：
1. 先完整跑 BiLSTM → all_hidden 含完整双向上下文
2. 在 all_hidden 上修改目标步特征（消融/增强）
3. 重新走分类头（池化 + FC）得到干预后预测

由于全局最大池化选取各维度在整个时间轴上的最大值，消融掉某步
特征后池化层会"看向"其他时间步——自然模拟了"移除该步信息后
模型依赖什么做决策"的因果问题。

实现两种干预方式：
1. 维度消融 (Ablation)：指定时间步的隐藏状态缩放至零/弱化
2. 定向增强 (Amplification)：放大指定时间步的隐藏状态

答辩要点：
- 干预实验回答了"相关性 ≠ 因果性"的问题：
  Logit Lens 显示某步置信度高，但未必是"该步导致了决策"；
  消融掉该步后若预测显著变化 → 因果证据。
- 事后干预在 all_hidden（最终特征）层面操作，保持 BiLSTM 双向
  上下文完整性，干预效果纯粹归因于分类头对该步特征的依赖程度。
"""

import torch
import torch.nn.functional as F

# 导入 probe 模块的 extract_step_logits
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))
from probe import extract_step_logits


def intervene_hidden(hidden_states, step_indices, dim_indices=None, mode="ablate", strength=0.0):
    """
    对指定时间步/维度的隐藏状态进行干预（静态版本——仅修改已产生的隐状态）。

    此函数作为底层工具，不涉及模型前向传播。
    推荐使用 intervention_analysis() 进行完整的因果干预实验。

    参数:
        hidden_states:  (batch_size, seq_len, hidden_dim) 原始隐藏状态
        step_indices:   list[int] 要干预的时间步索引（0-based）
        dim_indices:    list[int] 或 None。
                        指定时仅干预特定维度；None 时干预全部维度。
        mode:           "ablate" 或 "amplify"
        strength:       float。消融时为置零值（默认0），增强时为放大系数

    返回:
        modified_hidden: (B, T, D) 干预后的隐藏状态（深拷贝）
    """
    modified = hidden_states.clone()
    B, T, D = modified.shape

    for t in step_indices:
        if t < 0 or t >= T:
            continue
        if dim_indices is None:
            slice_obj = slice(None)
        else:
            slice_obj = dim_indices

        if mode == "ablate":
            modified[:, t, slice_obj] = strength
        elif mode == "amplify":
            modified[:, t, slice_obj] *= (1.0 + strength)
        else:
            raise ValueError(f"未知干预模式: {mode}，可选 'ablate' 或 'amplify'")

    return modified


def intervention_analysis(model, x, word2idx, step_indices,
                           mode="ablate", strength=0.0):
    """
    执行一次完整干预实验：原始双向推理 vs 事后特征干预推理。

    【核心流程（v3 事后干预）】
    1. 调用 model(x) 原始双向 LSTM 前向 → 得到 all_hidden（双向上下文完整）
    2. 从 all_hidden 提取原始 step_probs 全轨迹
    3. 调用 model.forward_posthoc_intervene()：
       - 在 all_hidden 上修改干预点的特征
       - 重新走分类头得到干预后分类结果
    4. 从干预后 hidden 提取干预后 step_probs 全轨迹
    5. 比较两条轨迹 + 最终预测差异

    【关键优势】
    - 原始轨迹与干预轨迹共享同一个 BiLSTM 全序列前向，
      双向上下文完全一致，干预效果纯粹来自特征修改
    - 干预点的 step_prob 直接反映该步特征被修改后的效果
    - 其他位置的 step_prob 不变（因为它们的 hidden 没被修改）

    参数:
        model:          BiLSTMSentiment 模型
        x:              (seq_len,) 或 (1, seq_len) 输入索引
        word2idx:       词汇表
        step_indices:   list[int] 干预的时间步
        mode:           "ablate" | "amplify"
        strength:       float

    返回:
        dict: {
            # 最终预测对比
            "original_pred":    int (0/1),
            "original_prob":    float,
            "intervened_pred":  int (0/1),
            "intervened_prob":  float,
            "prob_shift":       float,    # 概率变化量（正=向正面偏移）
            "flipped":          bool,     # 预测是否翻转

            # 全时序轨迹（前端渲染双折线图用）
            "tokens":                 [...],   # 词元列表（跳过pad）
            "original_step_probs":   [...],   # 原始每步正面概率
            "intervened_step_probs": [...],   # 干预后每步正面概率
        }
    """
    model.eval()
    device = next(model.parameters()).device
    if x.dim() == 1:
        x = x.unsqueeze(0)
    x = x.to(device)

    with torch.no_grad():
        # ── 1. 原始双向推理（标准 forward）──
        logits_orig, hidden_orig = model(x)
        prob_orig = torch.sigmoid(logits_orig[0, 0]).item()
        pred_orig = 1 if prob_orig >= 0.5 else 0

        # 原始每时间步概率（基于完整双向上下文）
        _, step_probs_orig_t = extract_step_logits(model, hidden_orig)

        # ── 2. 事后特征干预推理 ──
        logits_intv, hidden_intv = model.forward_posthoc_intervene(
            x,
            intervene_steps=step_indices,
            intervene_mode=mode,
            intervene_strength=strength,
        )
        prob_intv = torch.sigmoid(logits_intv[0, 0]).item()
        pred_intv = 1 if prob_intv >= 0.5 else 0

        # 干预后每时间步概率
        _, step_probs_intv_t = extract_step_logits(model, hidden_intv)

    # ── 3. 提取非 pad token ──
    pad_idx = word2idx.get("<pad>", 0)
    tokens_raw = x[0].cpu().tolist()
    idx2word = {v: k for k, v in word2idx.items()}

    tokens = []
    orig_probs = []
    intv_probs = []
    for i, idx in enumerate(tokens_raw):
        if idx != pad_idx:
            tokens.append(idx2word.get(idx, "<unk>"))
            orig_probs.append(round(step_probs_orig_t[0, i].item(), 4))
            intv_probs.append(round(step_probs_intv_t[0, i].item(), 4))

    prob_shift = prob_intv - prob_orig

    return {
        "original_pred": pred_orig,
        "original_prob": round(prob_orig, 4),
        "intervened_pred": pred_intv,
        "intervened_prob": round(prob_intv, 4),
        "prob_shift": round(prob_shift, 4),
        "flipped": pred_orig != pred_intv,
        "tokens": tokens,
        "original_step_probs": orig_probs,
        "intervened_step_probs": intv_probs,
    }


def scan_all_positions(model, x, word2idx):
    """
    全局位置扫描：逐非填充位置做单步消融，计算 ΔP。

    【v3 优化版】
    - 只需一次完整 BiLSTM 前向传播（而非每位置一次）
    - 对每个位置克隆 all_hidden、修改该位置、重新走分类头
    - 性能：O(1) BiLSTM + O(n) 分类头，远优于旧版 O(n) BiLSTM

    参数:
        model:    BiLSTMSentiment
        x:        (seq_len,) 或 (1, seq_len)
        word2idx: 词汇表

    返回:
        list[dict]: [
            {
                "position": int,
                "token": str,
                "original_prob": float,
                "intervened_prob": float,
                "prob_shift": float,
            },
            ...
        ]
    """
    model.eval()
    device = next(model.parameters()).device
    if x.dim() == 1:
        x = x.unsqueeze(0)
    x = x.to(device)

    pad_idx = word2idx.get("<pad>", 0)
    tokens_raw = x[0].cpu().tolist()
    idx2word = {v: k for k, v in word2idx.items()}

    with torch.no_grad():
        # ── 一次完整 BiLSTM 前向 ──
        _, all_hidden = model(x)  # (1, L, H*D)

        # 原始分类结果
        pooled_orig = torch.max(all_hidden, dim=1).values
        fc1_orig = F.relu(model.fc1(pooled_orig))
        fc1_orig = model.fc_dropout(fc1_orig)
        logits_orig = model.fc2(fc1_orig)
        prob_orig = torch.sigmoid(logits_orig[0, 0]).item()

    results = []
    for t, idx in enumerate(tokens_raw):
        if idx == pad_idx:
            continue

        # 对该位置做单步消融（仅修改 all_hidden，重算分类头）
        with torch.no_grad():
            modified = all_hidden.clone()
            modified[:, t, :] = 0.0  # 完全消融该位置

            pooled = torch.max(modified, dim=1).values
            fc1_out = F.relu(model.fc1(pooled))
            fc1_out = model.fc_dropout(fc1_out)
            logits = model.fc2(fc1_out)
            prob_intv = torch.sigmoid(logits[0, 0]).item()

        results.append({
            "position": t,
            "token": idx2word.get(idx, "<unk>"),
            "original_prob": round(prob_orig, 4),
            "intervened_prob": round(prob_intv, 4),
            "prob_shift": round(prob_intv - prob_orig, 4),
        })

    return results


def batch_ablation_scan(model, x, word2idx, step_indices_list):
    """
    批量消融扫描：对多组时间步分别做消融，汇总效果。

    参数:
        step_indices_list: list[list[int]] 每组要消融的时间步

    返回:
        list[dict]: 每组干预的结果
    """
    results = []
    for step_indices in step_indices_list:
        r = intervention_analysis(
            model, x, word2idx,
            step_indices=step_indices,
            mode="ablate", strength=0.0
        )
        r["ablated_steps"] = step_indices
        results.append(r)
    return results


if __name__ == "__main__":
    print("intervention.py —— 因果干预模块（v3 事后特征干预版）已加载。")
    print("核心改进：先完整跑 BiLSTM，再在 all_hidden 上干预 → 双向上下文一致")
    print("使用方法:")
    print("  intervention_analysis(model, x, word2idx, [t1,t2], mode='ablate')")
    print("  scan_all_positions(model, x, word2idx)")
    print("  batch_ablation_scan(model, x, word2idx, [[0],[1],[0,1,2],...])")
