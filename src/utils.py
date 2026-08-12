"""
工具函数模块
包含：文本预处理、决策定型点检测、可视化辅助、通用工具函数
"""

import os
import re
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 非交互式后端，避免GUI依赖
import matplotlib.pyplot as plt


# ==================== 文本预处理工具 ====================

def clean_text(text):
    """
    清洗文本：转小写、移除HTML标签、保留字母数字和基本标点
    参数：
        text: 原始文本字符串
    返回：
        清洗后的文本字符串
    """
    text = text.lower()
    # 移除HTML标签
    text = re.sub(r'<br\s*/?>', ' ', text)
    text = re.sub(r'<[^>]+>', '', text)
    # 保留字母数字和基本标点，其余替换为空格
    text = re.sub(r'[^a-z0-9\s.,!?\'\"()-]', ' ', text)
    # 合并多余空格
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def tokenize(text):
    """
    简单分词：按空格切分，保留非空token
    参数：
        text: 清洗后的文本字符串
    返回：
        单词列表
    """
    return [t for t in text.split() if t]


def text_to_indices(text, word2idx, max_len):
    """
    将文本转换为索引序列
    参数：
        text: 原始文本
        word2idx: 词汇表字典 {word: index}
        max_len: 最大序列长度
    返回：
        索引列表（长度 = max_len）
    """
    text = clean_text(text)
    tokens = tokenize(text)
    unk_idx = word2idx.get('<unk>', 1)
    pad_idx = word2idx.get('<pad>', 0)
    indices = [word2idx.get(t, unk_idx) for t in tokens]
    # 截断或填充
    if len(indices) > max_len:
        indices = indices[:max_len]
    else:
        indices = indices + [pad_idx] * (max_len - len(indices))
    return indices


# ==================== 决策定型点检测 ====================

def detect_decision_point(probs, threshold=0.8, consecutive_steps=3):
    """
    检测决策定型点：置信度超过阈值且连续N步稳定时，判定模型已完成决策
    参数：
        probs: 列表或数组，每个时间步的正面概率 (shape: [seq_len])
        threshold: 置信度阈值，默认0.8
        consecutive_steps: 连续稳定步数要求，默认3
    返回：
        decision_step: 首次达到稳定决策的时间步索引（0-based），未检测到返回-1
        decision_type: 'positive' / 'negative'
    """
    if len(probs) < consecutive_steps:
        return -1, None

    probs = np.array(probs)
    for i in range(len(probs) - consecutive_steps + 1):
        window = probs[i:i + consecutive_steps]
        if np.all(window >= threshold):
            return i, 'positive'
        if np.all(window <= 1 - threshold):
            return i, 'negative'
    return -1, None


# ==================== 可视化辅助函数 ====================

# 配置matplotlib中文字体回退与全局样式
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10


def _auto_tick_strategy(token_count):
    """
    根据token数量自动计算最佳刻度步长，避免标签拥挤
    参数：
        token_count: token总数
    返回：
        tick_step: 每隔多少个token显示一个刻度标签
        rotation: 标签旋转角度
        fontsize: 标签字体大小
    """
    if token_count <= 20:
        return 1, 60, 7
    elif token_count <= 50:
        return 2, 60, 6.5
    elif token_count <= 100:
        return 5, 65, 6
    elif token_count <= 200:
        return 10, 65, 5.5
    else:
        return max(1, token_count // 25), 70, 5


def plot_training_curves(history, save_path):
    """
    绘制训练损失和验证准确率曲线（优化版：防标签重叠）
    参数：
        history: 字典，包含 'train_loss', 'val_loss', 'val_acc'
        save_path: 图片保存路径
    """
    epochs = list(range(1, len(history['train_loss']) + 1))
    n_epochs = len(epochs)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.subplots_adjust(wspace=0.3, left=0.08, right=0.96, top=0.88, bottom=0.15)

    # ----- 损失曲线 -----
    ax1.plot(epochs, history['train_loss'], 'b-o', label='Train Loss',
             markersize=5, linewidth=1.8, markerfacecolor='white')
    ax1.plot(epochs, history['val_loss'], 'r-s', label='Val Loss',
             markersize=5, linewidth=1.8, markerfacecolor='white')
    ax1.set_xlabel('Epoch', fontsize=11, labelpad=6)
    ax1.set_ylabel('Loss', fontsize=11, labelpad=6)
    ax1.set_title('Training and Validation Loss', fontsize=12, fontweight='bold', pad=10)
    ax1.legend(loc='upper right', fontsize=9, framealpha=0.9)
    ax1.grid(True, alpha=0.3, linestyle='--')
    # x轴刻度：epoch较少时全部显示，较多时间隔显示
    if n_epochs <= 15:
        ax1.set_xticks(epochs)
    else:
        step = max(1, n_epochs // 12)
        ax1.set_xticks(epochs[::step])
    ax1.tick_params(axis='both', labelsize=9)

    # ----- 准确率曲线 -----
    ax2.plot(epochs, history['val_acc'], 'g-D', label='Val Accuracy',
             markersize=5, linewidth=1.8, markerfacecolor='white')
    ax2.set_xlabel('Epoch', fontsize=11, labelpad=6)
    ax2.set_ylabel('Accuracy', fontsize=11, labelpad=6)
    ax2.set_title('Validation Accuracy', fontsize=12, fontweight='bold', pad=10)
    ax2.legend(loc='lower right', fontsize=9, framealpha=0.9)
    ax2.grid(True, alpha=0.3, linestyle='--')
    if n_epochs <= 15:
        ax2.set_xticks(epochs)
    else:
        step = max(1, n_epochs // 12)
        ax2.set_xticks(epochs[::step])
    ax2.tick_params(axis='both', labelsize=9)
    # y轴显示百分比格式
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))

    fig.suptitle('BiLSTM Training Report', fontsize=14, fontweight='bold', y=0.98)
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"[可视化] 训练曲线已保存至: {save_path}")


def _setup_token_xaxis(ax, tokens, max_steps):
    """
    通用函数：将token文本设置为x轴刻度标签，自动处理间距与旋转
    参数：
        ax: matplotlib Axes对象
        tokens: 单词列表
        max_steps: 最大时间步数
    """
    n = len(tokens)
    tick_step, rotation, fontsize = _auto_tick_strategy(n)

    # 生成刻度位置与标签
    tick_positions = list(range(1, n + 1, tick_step))
    tick_labels = []
    for i in range(0, n, tick_step):
        label = tokens[i]
        # 截断过长单词
        if len(label) > 12:
            label = label[:10] + '..'
        tick_labels.append(label)

    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels, rotation=rotation, ha='right',
                       fontsize=fontsize, color='#444444')

    # 动态调整底部边距，确保旋转标签不被裁切
    max_label_len = max((len(t) for t in tick_labels), default=5)
    bottom_margin = 0.12 + max_label_len * 0.002
    plt.subplots_adjust(bottom=bottom_margin)

    # 设置x轴范围，留出少许边距
    ax.set_xlim(0.5, max_steps + 0.5)


def plot_probe_trajectory(tokens, pos_probs, decision_step, decision_type, save_path):
    """
    绘制Logit Lens时序推理轨迹图（优化版：x轴token标签防重叠）
    参数：
        tokens: 单词列表
        pos_probs: 每个时间步的正面概率列表
        decision_step: 决策定型点索引
        decision_type: 决策类型 'positive' / 'negative'
        save_path: 图片保存路径
    """
    n = len(pos_probs)
    steps = list(range(1, n + 1))
    fig, ax = plt.subplots(figsize=(16, 6))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.90, bottom=0.20)

    # 绘制概率曲线
    ax.plot(steps, pos_probs, 'b-', linewidth=1.5, alpha=0.85, zorder=2)
    # 仅对采样点绘制标记，避免过多标记重叠
    marker_step = _auto_tick_strategy(n)[0]
    marker_indices = list(range(0, n, marker_step))
    ax.scatter([i + 1 for i in marker_indices],
               [pos_probs[i] for i in marker_indices],
               color='#1890ff', s=18, zorder=3, edgecolors='white', linewidth=0.5)

    # 决策边界线
    ax.axhline(y=0.5, color='#999999', linestyle='--', linewidth=1.2, alpha=0.8,
               label='Decision Boundary (0.5)')

    # 标注决策定型点
    if decision_step >= 0 and decision_step < n:
        ax.axvline(x=decision_step + 1, color='#ff4d4f', linestyle='--',
                   linewidth=1.8, alpha=0.8,
                   label=f'Decision Point (step {decision_step + 1}, {decision_type})')
        ax.scatter([decision_step + 1], [pos_probs[decision_step]],
                   color='#ff4d4f', s=120, zorder=10, edgecolors='white',
                   linewidth=1.5, marker='D')

    # ----- 使用x轴刻度显示token -----
    _setup_token_xaxis(ax, tokens, n)

    ax.set_ylabel('Positive Probability', fontsize=11, labelpad=8)
    ax.set_ylim(-0.05, 1.05)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))
    ax.tick_params(axis='y', labelsize=9)

    # 图例
    ax.legend(loc='upper left', fontsize=9, framealpha=0.92, ncol=1)

    # 图表标题
    title_parts = ['Logit Lens: Temporal Reasoning Trajectory']
    if decision_step >= 0:
        title_parts.append(f'(Decision at step {decision_step + 1})')
    ax.set_title(' | '.join(title_parts), fontsize=13, fontweight='bold', pad=12)

    ax.grid(True, alpha=0.25, linestyle='--', axis='y')

    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"[可视化] 推理轨迹图已保存至: {save_path}")


def plot_intervention_comparison(original_probs, intervened_probs, tokens, save_path):
    """
    绘制干预前后对比图（优化版：x轴token标签防重叠）
    参数：
        original_probs: 原始正面概率列表
        intervened_probs: 干预后正面概率列表
        tokens: 单词列表
        save_path: 图片保存路径
    """
    n = len(original_probs)
    steps = list(range(1, n + 1))
    fig, ax = plt.subplots(figsize=(16, 6))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.90, bottom=0.20)

    # 原始曲线
    ax.plot(steps, original_probs, 'b-', linewidth=1.5, alpha=0.8,
            label='Original', zorder=2)
    # 干预后曲线
    ax.plot(steps, intervened_probs, 'r--', linewidth=1.5, alpha=0.8,
            label='After Intervention', zorder=3)

    # 采样标记点
    marker_step = _auto_tick_strategy(n)[0]
    marker_indices = list(range(0, n, marker_step))
    ax.scatter([i + 1 for i in marker_indices],
               [original_probs[i] for i in marker_indices],
               color='#1890ff', s=16, zorder=4, edgecolors='white', linewidth=0.3)
    ax.scatter([i + 1 for i in marker_indices],
               [intervened_probs[i] for i in marker_indices],
               color='#ff4d4f', s=16, zorder=4, marker='s',
               edgecolors='white', linewidth=0.3)

    # 决策边界
    ax.axhline(y=0.5, color='#999999', linestyle='--', linewidth=1.2, alpha=0.7)

    # ----- 使用x轴刻度显示token -----
    _setup_token_xaxis(ax, tokens, n)

    ax.set_ylabel('Positive Probability', fontsize=11, labelpad=8)
    ax.set_ylim(-0.05, 1.05)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))
    ax.tick_params(axis='y', labelsize=9)

    ax.legend(loc='upper left', fontsize=10, framealpha=0.92, ncol=2)
    ax.set_title('Causal Intervention: Before vs After', fontsize=13,
                 fontweight='bold', pad=12)
    ax.grid(True, alpha=0.25, linestyle='--', axis='y')

    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"[可视化] 干预对比图已保存至: {save_path}")


# ==================== 通用工具 ====================

def ensure_dir(dir_path):
    """确保目录存在，不存在则自动创建"""
    os.makedirs(dir_path, exist_ok=True)


def save_json(data, file_path):
    """将数据保存为JSON文件"""
    ensure_dir(os.path.dirname(file_path))
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"[保存] JSON已保存至: {file_path}")


def load_json(file_path):
    """从JSON文件加载数据"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def tensor_to_list(tensor):
    """将PyTorch张量转换为Python列表（用于JSON序列化）"""
    if hasattr(tensor, 'detach'):
        tensor = tensor.detach()
    if hasattr(tensor, 'cpu'):
        tensor = tensor.cpu()
    if hasattr(tensor, 'numpy'):
        tensor = tensor.numpy()
    if isinstance(tensor, np.ndarray):
        tensor = tensor.tolist()
    return tensor
