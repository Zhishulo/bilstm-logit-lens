"""
因果干预模块
实现两种干预方式：
1. 维度消融：将指定层/时间步隐藏状态的对应语义维度置零
2. 定向增强：通过强度参数增减指定语义维度的激活幅值
所有干预仅修改中间激活值，不改动模型权重
"""

import torch
import torch.nn.functional as F
import numpy as np
from src.utils import tensor_to_list


def intervene_ablation(model, hidden_states, target_dim_indices, target_timesteps=None):
    """
    维度消融干预：将隐藏状态中指定维度在指定时间步上的值置零
    参数：
        model: BiLSTM模型（保留接口兼容）
        hidden_states: 隐藏状态张量 [seq_len, hidden_dim]
        target_dim_indices: 要消融的维度索引列表，如 [0, 10, 50]
        target_timesteps: 要消融的时间步列表，None表示全部时间步
    返回：
        intervened_hidden: 干预后的隐藏状态（与原张量同形状）
    """
    hidden_copy = hidden_states.clone()

    if target_timesteps is None:
        target_timesteps = list(range(hidden_copy.size(0)))

    for t in target_timesteps:
        if t < hidden_copy.size(0):
            for dim in target_dim_indices:
                if dim < hidden_copy.size(1):
                    hidden_copy[t, dim] = 0.0

    return hidden_copy


def intervene_enhancement(model, hidden_states, target_dim_indices, target_timesteps=None,
                          strength=1.5):
    """
    定向增强干预：按强度参数增减指定语义维度的激活幅值
    参数：
        model: BiLSTM模型（保留接口兼容）
        hidden_states: 隐藏状态张量 [seq_len, hidden_dim]
        target_dim_indices: 要增强的维度索引列表
        target_timesteps: 要干预的时间步列表，None表示全部时间步
        strength: 增强强度系数（>1放大，<1缩小，0等效消融）
    返回：
        intervened_hidden: 干预后的隐藏状态
    """
    hidden_copy = hidden_states.clone()

    if target_timesteps is None:
        target_timesteps = list(range(hidden_copy.size(0)))

    for t in target_timesteps:
        if t < hidden_copy.size(0):
            for dim in target_dim_indices:
                if dim < hidden_copy.size(1):
                    hidden_copy[t, dim] = hidden_copy[t, dim] * strength

    return hidden_copy


def compute_probs_from_hidden(model, hidden_states):
    """
    从隐藏状态计算每个时间步的分类概率（复用probe中的分类头应用逻辑）
    参数：
        model: BiLSTM模型
        hidden_states: [seq_len, hidden_dim]
    返回：
        pos_probs: 每个时间步的正面概率列表
    """
    model.eval()
    with torch.no_grad():
        if hidden_states.dim() == 2:
            hidden_states = hidden_states.unsqueeze(0)  # [1, seq_len, hidden_dim]

        seq_len = hidden_states.size(1)
        probs_list = []

        for t in range(seq_len):
            h_t = hidden_states[:, t, :]
            out = model.fc1(h_t)
            out = model.relu(out)
            out = model.dropout(out)
            logits_t = model.fc2(out)
            prob_t = F.softmax(logits_t, dim=-1)  # [1, num_classes]
            probs_list.append(float(prob_t[0, 1].item()))  # 正面概率

    return probs_list


def run_intervention_experiment(model, text, word2idx, intervention_type,
                                 dim_indices, timesteps=None, strength=1.5,
                                 max_len=500, device='cpu'):
    """
    运行一次完整的因果干预实验，返回干预前后对比
    参数：
        model: BiLSTM模型
        text: 输入文本
        word2idx: 词汇表
        intervention_type: 'ablation' 或 'enhance'
        dim_indices: 目标维度索引列表
        timesteps: 目标时间步列表
        strength: 增强强度（仅enhance模式使用）
        max_len: 最大序列长度
        device: 计算设备
    返回：
        result: 干预前后对比结果字典
    """
    from src.utils import clean_text, tokenize

    # 文本预处理
    cleaned = clean_text(text)
    tokens = tokenize(cleaned)
    tokens = tokens[:max_len]
    actual_len = len(tokens)

    # 转换为索引
    unk_idx = word2idx.get('<unk>', 1)
    pad_idx = word2idx.get('<pad>', 0)
    indices = [word2idx.get(t, unk_idx) for t in tokens]
    pad_len = max_len - len(indices)
    if pad_len > 0:
        indices = indices + [pad_idx] * pad_len

    indices_tensor = torch.tensor([indices], dtype=torch.long).to(device)

    model.eval()
    with torch.no_grad():
        # Step 1: 原始前向传播
        # 需要内联前向传播以获取中间隐藏状态
        embedded = model.embedding(indices_tensor)  # [1, seq_len, E]

        lengths_tensor = torch.tensor([actual_len], dtype=torch.long)
        lengths_sorted, perm_idx = lengths_tensor.sort(0, descending=True)
        embedded_sorted = embedded[perm_idx]
        packed = torch.nn.utils.rnn.pack_padded_sequence(
            embedded_sorted, lengths_sorted.cpu(), batch_first=True
        )
        lstm_out_packed, _ = model.lstm(packed)
        lstm_out, _ = torch.nn.utils.rnn.pad_packed_sequence(
            lstm_out_packed, batch_first=True, total_length=max_len
        )
        _, unperm_idx = perm_idx.sort(0)
        lstm_out = lstm_out[unperm_idx]

        original_hidden = lstm_out.squeeze(0)  # [max_len, hidden_dim]

        # 原始最终预测
        pooled, _ = torch.max(lstm_out, dim=1)
        out = model.fc1(pooled)
        out = model.relu(out)
        out = model.dropout(out)
        original_logits = model.fc2(out)
        original_pred = int(torch.argmax(original_logits, dim=-1).item())
        original_probs = F.softmax(original_logits, dim=-1)

        # Step 2: 计算原始时间步概率
        original_timestep_probs = compute_probs_from_hidden(model, original_hidden)

        # Step 3: 施加干预
        if intervention_type == 'ablation':
            intervened_hidden = intervene_ablation(
                model, original_hidden,
                target_dim_indices=dim_indices,
                target_timesteps=timesteps if timesteps else list(range(actual_len))
            )
        elif intervention_type == 'enhance':
            intervened_hidden = intervene_enhancement(
                model, original_hidden,
                target_dim_indices=dim_indices,
                target_timesteps=timesteps if timesteps else list(range(actual_len)),
                strength=strength
            )
        else:
            raise ValueError(f"不支持的干预类型: {intervention_type}，仅支持 'ablation' 或 'enhance'")

        # Step 4: 干预后的最终预测
        intervened_hidden_3d = intervened_hidden.unsqueeze(0)  # [1, max_len, H]
        pooled_int, _ = torch.max(intervened_hidden_3d, dim=1)
        out_int = model.fc1(pooled_int)
        out_int = model.relu(out_int)
        out_int = model.dropout(out_int)
        intervened_logits = model.fc2(out_int)
        intervened_pred = int(torch.argmax(intervened_logits, dim=-1).item())
        intervened_probs = F.softmax(intervened_logits, dim=-1)

        # Step 5: 干预后的时间步概率
        intervened_timestep_probs = compute_probs_from_hidden(model, intervened_hidden)

    # 截取实际长度
    original_pos_probs = original_timestep_probs[:actual_len]
    intervened_pos_probs = intervened_timestep_probs[:actual_len]

    # 构建结果
    result = {
        'text': text,
        'tokens': tokens,
        'actual_length': actual_len,
        'intervention': {
            'type': intervention_type,
            'dim_indices': dim_indices,
            'timesteps': timesteps if timesteps else list(range(actual_len)),
            'strength': strength if intervention_type == 'enhance' else None,
        },
        'original': {
            'prediction': 'positive' if original_pred == 1 else 'negative',
            'positive_prob': round(float(original_probs[0, 1].item()), 4),
            'negative_prob': round(float(original_probs[0, 0].item()), 4),
            'timestep_pos_probs': [round(p, 4) for p in original_pos_probs],
        },
        'intervened': {
            'prediction': 'positive' if intervened_pred == 1 else 'negative',
            'positive_prob': round(float(intervened_probs[0, 1].item()), 4),
            'negative_prob': round(float(intervened_probs[0, 0].item()), 4),
            'timestep_pos_probs': [round(p, 4) for p in intervened_pos_probs],
        },
        'prediction_flipped': original_pred != intervened_pred,
    }

    return result
