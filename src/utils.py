"""
utils.py —— 工具函数集合
=========================
- 文本预处理工具
- 决策定型点检测
- 可视化辅助函数（训练曲线、推理轨迹、干预对比）
- 通用工具（目录创建、JSON 保存、张量格式转换）
"""

import os
import json
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")  # 非交互后端，适配服务器/无 GUI 环境
import matplotlib.pyplot as plt

# 统一中文字体设置
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ──────────────────────────────────────────────
# 文本预处理工具
# ──────────────────────────────────────────────

def clean_single(text: str) -> str:
    """清洗单条文本：HTML标签→空格，小写，去多余空白。"""
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def text_to_indices(text: str, word2idx: dict, max_len: int = 256) -> list:
    """单句文本转索引序列（截断+补齐）。"""
    tokens = clean_single(text).split()
    unk_id = word2idx.get("<unk>", 1)
    pad_id = word2idx.get("<pad>", 0)
    indices = [word2idx.get(t, unk_id) for t in tokens]
    if len(indices) > max_len:
        indices = indices[:max_len]
    else:
        indices += [pad_id] * (max_len - len(indices))
    return indices


# ──────────────────────────────────────────────
# 决策定型点检测
# ──────────────────────────────────────────────

def detect_decision_point(probs, threshold=0.85, stable_steps=5):
    """
    决策定型点检测：连续 N 步置信度超阈值 → 决策稳定。
    返回首次满足条件的索引，未找到返回 None。
    """
    if len(probs) < stable_steps:
        return None
    for i in range(len(probs) - stable_steps + 1):
        window = probs[i:i + stable_steps]
        if all(p > threshold for p in window):
            return i
        if all(p < (1 - threshold) for p in window):
            return i
    return None


# ──────────────────────────────────────────────
# 可视化：训练曲线
# ──────────────────────────────────────────────

def plot_training_curves(history: dict, save_path: str = "experiments_output/training_curves.png"):
    """
    绘制训练损失 + 验证损失 + 验证准确率曲线。
    所有数据来自 history 字典（运行时真实值），不硬编码任何数值。
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # 左：损失曲线
    ax1.plot(epochs, history["train_loss"], "b-o", markersize=4, label="Train Loss")
    ax1.plot(epochs, history["val_loss"], "r-s", markersize=4, label="Val Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training & Validation Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 右：验证准确率
    ax2.plot(epochs, history["val_acc"], "g-^", markersize=4, label="Val Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Validation Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.suptitle("BiLSTM Sentiment Classification - Training Progress", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[图表] 训练曲线已保存至 {save_path}")
    return save_path


# ──────────────────────────────────────────────
# 可视化：Logit Lens 推理轨迹
# ──────────────────────────────────────────────

def plot_logit_lens_trajectory(tokens, step_probs, decision_point=None,
                                save_path="experiments_output/logit_lens_trajectory.png",
                                title="Logit Lens - Step-wise Confidence"):
    """
    绘制 Logit Lens 时序推理轨迹折线图。
    横轴：词元序列，纵轴：正面概率。
    标注决策定型点（如有）。

    所有数据来自 probe 模块的真实计算值。
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    n = len(tokens)
    if n == 0:
        print("[警告] 词元序列为空，跳过绘图")
        return None

    x_pos = range(n)
    fig, ax = plt.subplots(figsize=(max(12, n * 0.3), 6))

    # 折线图
    ax.plot(x_pos, step_probs, "b-o", markersize=5, linewidth=1.5, label="P(positive)")

    # 决策边界线 (0.5)
    ax.axhline(y=0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.7, label="Decision Boundary")

    # 置信度阈值 (±0.85)
    ax.axhline(y=0.85, color="orange", linestyle=":", linewidth=0.8, alpha=0.5, label="Threshold 0.85")
    ax.axhline(y=0.15, color="orange", linestyle=":", linewidth=0.8, alpha=0.5, label="Threshold 0.15")

    # 决策定型点
    if decision_point is not None and 0 <= decision_point < n:
        ax.axvline(x=decision_point, color="red", linestyle="--", linewidth=1.5, alpha=0.8,
                   label=f"Decision Point (token {decision_point}: '{tokens[decision_point]}')")
        ax.scatter(decision_point, step_probs[decision_point],
                   color="red", s=100, zorder=5)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(tokens, rotation=45, ha="right", fontsize=8)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Token Sequence")
    ax.set_ylabel("P(Positive)")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=7)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[图表] Logit Lens 轨迹已保存至 {save_path}")
    return save_path


# ──────────────────────────────────────────────
# 可视化：干预对比
# ──────────────────────────────────────────────

def plot_intervention_comparison(original_prob, intervened_results: list,
                                  save_path="experiments_output/intervention_comparison.png"):
    """
    绘制干预前后概率对比柱状图。
    intervened_results: list[dict]，每项含 "ablated_steps" 和 "intervened_prob"
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    labels = ["Original"]
    probs = [original_prob]

    for r in intervened_results:
        steps_str = ",".join(str(s) for s in r.get("ablated_steps", []))
        labels.append(f"Ablate [{steps_str}]")
        probs.append(r["intervened_prob"])

    x_pos = range(len(labels))
    colors = ["steelblue"] + ["tomato"] * (len(labels) - 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(x_pos, probs, color=colors, edgecolor="white", linewidth=0.8)

    # 标注数值
    for bar, prob in zip(bars, probs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{prob:.3f}", ha="center", va="bottom", fontsize=9)

    ax.axhline(y=0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.7, label="Decision Boundary")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("P(Positive)")
    ax.set_title("Intervention Effect - Ablation Comparison")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[图表] 干预对比图已保存至 {save_path}")
    return save_path


# ──────────────────────────────────────────────
# 通用工具
# ──────────────────────────────────────────────

def ensure_dir(path: str):
    """确保目录存在，不存在则递归创建。"""
    os.makedirs(path, exist_ok=True)


def save_json(data, filepath: str):
    """保存数据为 JSON 文件，自动创建父目录。"""
    ensure_dir(os.path.dirname(filepath))
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(filepath: str):
    """加载 JSON 文件。"""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"文件不存在: {filepath}")
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def tensor_to_list(tensor):
    """张量转 Python 列表（浮点型保留精度）。"""
    if hasattr(tensor, "tolist"):
        return tensor.tolist()
    return list(tensor)


def get_device():
    """自动选择可用设备：CUDA > MPS > CPU。"""
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


if __name__ == "__main__":
    print("utils.py —— 工具函数模块已加载。")
    print(f"可用设备: {get_device()}")
