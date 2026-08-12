"""
Logit Lens探针模块（可解释性核心）
实现：提取每个时间步隐藏状态 → 复用分类头映射为分类置信度 → 决策定型点检测
"""

import torch
import torch.nn.functional as F
import numpy as np
from src.utils import clean_text, tokenize, detect_decision_point, tensor_to_list


def extract_hidden_states(model, indices_tensor, device='cpu'):
    """
    前向传播并提取所有时间步的隐藏状态
    参数：
        model: BiLSTM模型
        indices_tensor: 输入索引张量 [1, seq_len]
        device: 计算设备
    返回：
        hidden_states: [seq_len, hidden_dim*2] 每个时间步的隐藏状态
        final_logits: [1, num_classes] 最终分类logits
    """
    model.eval()
    with torch.no_grad():
        indices_tensor = indices_tensor.to(device)
        final_logits, all_hidden = model(indices_tensor)  # all_hidden: [1, seq_len, H*2]

    # 去掉batch维度
    hidden_states = all_hidden.squeeze(0)       # [seq_len, H*2]
    return hidden_states, final_logits


def apply_classifier_head(model, hidden_states):
    """
    将模型分类头应用于单个时间步的隐藏状态（Logit Lens核心操作）
    模拟：pooling → fc1 → relu → fc2，但跳过池化直接对每个时间步应用fc层
    参数：
        model: BiLSTM模型
        hidden_states: [seq_len, hidden_dim*2] 或 [batch, seq_len, hidden_dim*2]
    返回：
        timestep_logits: [seq_len, num_classes] 每个时间步的分类logits
    """
    model.eval()
    with torch.no_grad():
        # 确保是3D: [batch=1, seq_len, H*2]
        if hidden_states.dim() == 2:
            hidden_states = hidden_states.unsqueeze(0)  # [1, seq_len, H*2]

        # 对每个时间步独立应用分类头（跳过池化）
        # shape: [1, seq_len, H*2] → 逐个时间步处理
        seq_len = hidden_states.size(1)
        timestep_logits_list = []

        for t in range(seq_len):
            h_t = hidden_states[:, t, :]          # [1, H*2]
            out = model.fc1(h_t)                   # [1, H]
            out = model.relu(out)
            out = model.dropout(out)
            logits_t = model.fc2(out)               # [1, num_classes]
            timestep_logits_list.append(logits_t)

        # 堆叠所有时间步的logits
        timestep_logits = torch.cat(timestep_logits_list, dim=0)  # [seq_len, num_classes]

    return timestep_logits


def logit_lens_probe(model, text, word2idx, max_len=500, device='cpu',
                      decision_threshold=0.8, consecutive_steps=3):
    """
    Logit Lens完整探针流程：
    1. 文本预处理 → 索引转换
    2. 前向传播提取隐藏状态
    3. 每个时间步应用分类头得到置信度
    4. 检测决策定型点
    参数：
        model: BiLSTM模型
        text: 原始文本字符串
        word2idx: 词汇表
        max_len: 最大序列长度
        device: 计算设备
        decision_threshold: 决策定型点阈值
        consecutive_steps: 连续稳定步数
    返回：
        result: 包含完整分析结果的字典
    """
    # Step 1: 文本预处理
    cleaned = clean_text(text)
    tokens = tokenize(cleaned)
    # 截断
    tokens = tokens[:max_len]
    actual_len = len(tokens)

    # 转换为索引
    unk_idx = word2idx.get('<unk>', 1)
    pad_idx = word2idx.get('<pad>', 0)
    indices = [word2idx.get(t, unk_idx) for t in tokens]
    # 填充到max_len
    pad_len = max_len - len(indices)
    if pad_len > 0:
        indices = indices + [pad_idx] * pad_len

    indices_tensor = torch.tensor([indices], dtype=torch.long)

    # Step 2: 前向传播提取隐藏状态
    hidden_states, final_logits = extract_hidden_states(model, indices_tensor, device)
    # hidden_states: [max_len, H*2]

    # Step 3: 每个时间步应用分类头
    with torch.no_grad():
        timestep_logits = apply_classifier_head(model, hidden_states)
        # timestep_logits: [max_len, num_classes]
        timestep_probs = F.softmax(timestep_logits, dim=-1)  # [max_len, num_classes]

    # 只取实际长度内的结果
    pos_probs = tensor_to_list(timestep_probs[:actual_len, 1])   # 正面概率
    neg_probs = tensor_to_list(timestep_probs[:actual_len, 0])   # 负面概率

    # 最终预测
    final_probs = F.softmax(final_logits, dim=-1)
    final_pred = int(torch.argmax(final_probs, dim=-1).item())
    final_pos_prob = float(final_probs[0, 1].item())
    final_neg_prob = float(final_probs[0, 0].item())

    # Step 4: 决策定型点检测
    decision_step, decision_type = detect_decision_point(
        pos_probs, decision_threshold, consecutive_steps
    )

    # 构建返回结果
    result = {
        'tokens': tokens,
        'actual_length': actual_len,
        'timestep_probs': {
            'positive': [round(p, 4) for p in pos_probs],
            'negative': [round(p, 4) for p in neg_probs],
        },
        'final_prediction': {
            'class': 'positive' if final_pred == 1 else 'negative',
            'class_id': final_pred,
            'positive_prob': round(final_pos_prob, 4),
            'negative_prob': round(final_neg_prob, 4),
        },
        'decision_point': {
            'step': decision_step,
            'type': decision_type,
            'confidence': round(pos_probs[decision_step], 4) if decision_step >= 0 else None,
        },
        'statistics': {
            'max_prob': round(max(pos_probs), 4),
            'min_prob': round(min(pos_probs), 4),
            'final_prob': round(pos_probs[-1], 4) if pos_probs else 0,
            'prob_range': round(max(pos_probs) - min(pos_probs), 4),
        }
    }

    return result


def format_probe_for_line_chart(result):
    """
    为前端折线图格式化探针结果（精简版）
    参数：
        result: logit_lens_probe返回的完整结果
    返回：
        前端可直接渲染的数据格式
    """
    tokens = result['tokens']
    pos_probs = result['timestep_probs']['positive']

    # 构建ECharts所需的数据点
    data_points = []
    for i, (token, prob) in enumerate(zip(tokens, pos_probs)):
        data_points.append({
            'step': i + 1,
            'token': token,
            'positive_prob': prob,
        })

    return {
        'data_points': data_points,
        'decision_step': result['decision_point']['step'],
        'decision_type': result['decision_point']['type'],
        'final_class': result['final_prediction']['class'],
        'final_pos_prob': result['final_prediction']['positive_prob'],
    }
