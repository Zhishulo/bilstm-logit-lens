"""
probe.py —— Logit Lens 探针模块（可解释性核心）
================================================
原理：LSTM 版 Logit Lens —— 每时间步隐藏状态直接复用分类头，映射为分类置信度。

核心思路：
1. 模型前向传播得到所有时间步的隐藏状态 h_1, h_2, ..., h_T
2. 对于每个 h_t，复用分类头（全局最大池化 → 全连接层）得到该步的预测 logits
3. 将 logits 经 sigmoid 映射为正面概率，形成时序推理轨迹
4. 检测"决策定型点"——模型何时做出稳定判断

所有数值来自真实前向传播，不硬编码任何预设值。

答辩要点：
- Logit Lens 最早由 nostalgebraist (2021) 在 Transformer 中提出，用于"阅读"残差流；
  本项目将其思想迁移至 LSTM，通过分类头直接读取各时间步隐状态，观察模型推理过程。
- 意义：将"黑箱"分类过程展开为时序可解释序列，直观展示模型何时"下决心"。
"""

import torch
import torch.nn.functional as F
import numpy as np


def extract_step_logits(model, hidden_states):
    """
    对每个时间步隐状态，复用分类头计算 logits。

    复用路径（与 model.py 前向传播保持一致的子结构）：
        h_t → max_pool(作为单步"全序列") → fc1 → relu → fc2 → logit

    由于单时间步没有序列维度，池化操作退化为恒等映射；
    实际上 h_t 本身即为该时间步的特征表达，直接送入全连接层。

    参数:
        model: BiLSTMSentiment 模型实例
        hidden_states: (batch_size, seq_len, lstm_output_dim) 来自 model.forward 输出

    返回:
        step_logits: (batch_size, seq_len) 每时间步的 logits
        step_probs: (batch_size, seq_len) 每时间步的正面概率 (sigmoid)
    """
    model.eval()
    B, T, D = hidden_states.shape

    with torch.no_grad():
        # 将 (B, T, D) reshape 为 (B*T, D) 批量处理
        flat_hidden = hidden_states.reshape(B * T, D)         # (B*T, D)

        # 复用分类头
        fc1_out = F.relu(model.fc1(flat_hidden))              # (B*T, 64)
        fc1_out = model.fc_dropout(fc1_out)                   # (B*T, 64)
        flat_logits = model.fc2(fc1_out).squeeze(-1)          # (B*T,)

        # 还原为时序形状
        step_logits = flat_logits.reshape(B, T)               # (B, T)
        step_probs = torch.sigmoid(step_logits)               # (B, T) 正面概率

    return step_logits, step_probs


# 最大分析序列长度（安全上限，防止超长文本导致 OOM）
MAX_ANALYSIS_LEN = 512


def full_logit_lens_analysis(model, x, word2idx):
    """
    完整 Logit Lens 分析流程：
    前向传播 → 提取隐状态 → 时序探针 → 决策定型点检测。

    参数:
        model: BiLSTMSentiment
        x: (1, seq_len) 单样本索引张量
        word2idx: 词汇表（用于还原文本）

    返回:
        dict: {
            "tokens":           [...],      # 词元列表（跳过pad）
            "step_probs":       [...],      # 每步正面概率（跳过pad）
            "decision_point":   int or None,# 决策定型点索引（0-based)
            "final_logits":     float,      # 模型最终分类 logits
            "final_pred":       int,        # 0/1 预测标签
            "final_prob":       float,      # 最终正面概率
            "final_label":      str,        # "positive"|"negative"
            "oov_count":        int,        # 未登录词数量
            "total_tokens":     int,        # 有效词元总数
        }
    """
    model.eval()
    device = next(model.parameters()).device
    if x.dim() == 1:
        x = x.unsqueeze(0)
    x = x.to(device)

    # ── 边界检查：序列长度安全截断 ──
    if x.shape[1] > MAX_ANALYSIS_LEN:
        x = x[:, :MAX_ANALYSIS_LEN]

    with torch.no_grad():
        logits, hidden_states = model(x)                     # (1,1), (1,T,D)
        _, step_probs = extract_step_logits(model, hidden_states)

    # 还原词元
    idx2word = {v: k for k, v in word2idx.items()}
    pad_idx = word2idx.get("<pad>", 0)
    unk_idx = word2idx.get("<unk>", 1)
    tokens_raw = x[0].cpu().tolist()

    # 过滤 pad token + 统计 OOV
    tokens = []
    probs_filtered = []
    oov_count = 0
    for i, idx in enumerate(tokens_raw):
        if idx != pad_idx:
            token = idx2word.get(idx, "<unk>")
            tokens.append(token)
            probs_filtered.append(step_probs[0, i].item())
            if idx == unk_idx:
                oov_count += 1

    # ── 边界检查：全 pad / 空序列兜底 ──
    if len(tokens) == 0:
        return {
            "tokens": ["<empty>"],
            "step_probs": [0.5],
            "decision_point": None,
            "final_logits": 0.0,
            "final_pred": 0,
            "final_prob": 0.5,
            "final_label": "negative",
            "oov_count": 0,
            "total_tokens": 0,
        }

    # 检测决策定型点
    decision_idx = detect_decision_point(probs_filtered)

    final_logits_val = logits[0, 0].item()
    final_prob = torch.sigmoid(logits[0, 0]).item()
    final_pred = 1 if final_prob >= 0.5 else 0

    return {
        "tokens": tokens,
        "step_probs": probs_filtered,
        "decision_point": decision_idx,
        "final_logits": round(final_logits_val, 6),
        "final_pred": final_pred,
        "final_prob": round(final_prob, 4),
        "final_label": "positive" if final_pred == 1 else "negative",
        "oov_count": oov_count,
        "total_tokens": len(tokens),
    }


def detect_decision_point(probs, threshold=0.85, stable_steps=5):
    """
    决策定型点检测算法。

    判定逻辑：
    1. 置信度超过 threshold（默认 0.85）认为模型"偏向"某侧
    2. 连续 stable_steps 步置信度均超过阈值且方向一致 → 决策定型
    3. 取首次满足条件的时间步作为决策点

    参数:
        probs: list[float] 正面概率序列
        threshold: 置信度阈值（>0.85 或 <0.15 视为高置信）
        stable_steps: 需要连续稳定的步数

    返回:
        int 或 None: 决策定型点索引，未找到返回 None
    """
    if len(probs) < stable_steps:
        return None

    for i in range(len(probs) - stable_steps + 1):
        window = probs[i:i + stable_steps]
        # 全部偏向正面
        if all(p > threshold for p in window):
            return i
        # 全部偏向负面
        if all(p < (1 - threshold) for p in window):
            return i
    return None


def format_probe_result(result: dict) -> dict:
    """
    格式化探针结果，适配前端接口。
    保留精度并转为可 JSON 序列化格式。
    """
    return {
        "tokens": result["tokens"],
        "step_probs": result["step_probs"],
        "decision_point": result["decision_point"],
        "decision_word": (
            result["tokens"][result["decision_point"]]
            if result["decision_point"] is not None and result["decision_point"] < len(result["tokens"])
            else None
        ),
        "final_logits": result["final_logits"],
        "final_pred": result["final_pred"],
        "final_prob": result["final_prob"],
        "final_label": result["final_label"],
        "oov_count": result.get("oov_count", 0),
        "total_tokens": result.get("total_tokens", len(result["tokens"])),
    }


if __name__ == "__main__":
    print("probe.py —— Logit Lens 探针模块已加载。")
    print("使用方法: probe.full_logit_lens_analysis(model, x_tensor, word2idx)")
