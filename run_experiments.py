"""
run_experiments.py —— 一键实验主入口
=====================================
全自动无交互执行：
1. 数据加载 → 2. 模型训练 → 3. 测试集评估 → 4. 生成全部基线图表

产出（保存至 experiments_output/）：
- training_curves.png     训练曲线图
- logit_lens_samples.png  Logit Lens 推理轨迹图（多条样例）
- intervention_comparison.png  干预实验对比图

所有图表完全基于真实运行数据绘制，不硬编码任何数值。
"""

import os
import sys
import json
import torch
import random
import numpy as np

# 确保 src 可导入
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from dataset import prepare_data, text_to_indices, tokenize, clean_text
from model import create_model
from train import train, evaluate
from probe import full_logit_lens_analysis
from intervention import batch_ablation_scan
from utils import (
    get_device, ensure_dir, save_json,
    plot_training_curves, plot_logit_lens_trajectory, plot_intervention_comparison,
)


def set_seed(seed=42):
    """固定随机种子，保证实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    print("\n" + "█" * 60)
    print("█  BiLSTM Logit Lens —— 一键实验流水线")
    print("█" * 60 + "\n")

    set_seed(42)
    device = get_device()
    ensure_dir("checkpoints")
    ensure_dir("experiments_output")

    # ── Step 1: 数据准备 ──
    print("\n[Step 1/4] 数据准备...")
    train_loader, val_loader, test_loader, word2idx = prepare_data()

    # ── Step 2: 模型训练 ──
    print("\n[Step 2/4] 模型训练...")
    model = create_model(vocab_size=len(word2idx))
    model.to(device)

    history = train(
        model, train_loader, val_loader, device,
        epochs=50, lr=1e-3, weight_decay=1e-4, patience=8,
    )

    # ── Step 3: 测试集评估 ──
    print("\n[Step 3/4] 测试集评估...")
    criterion = torch.nn.BCEWithLogitsLoss()
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"测试集 Loss: {test_loss:.4f} | Accuracy: {test_acc:.4f}")

    # 保存测试结果
    test_result = {"test_loss": test_loss, "test_accuracy": test_acc}
    save_json(test_result, "experiments_output/test_results.json")
    save_json(history, "experiments_output/training_history.json")

    # ── Step 4: 生成实验图表 ──
    print("\n[Step 4/4] 生成实验图表...")

    # 4.1 训练曲线
    plot_training_curves(history, "experiments_output/training_curves.png")

    # 4.2 Logit Lens 推理轨迹 —— 从测试集中选典型样例
    model.eval()
    all_test_texts, all_test_labels = test_loader.dataset.texts, test_loader.dataset.labels

    # 选取正/负/中性样例各1条（选中等长度，确保可读性）
    def select_samples(texts, labels, n_per_class=2, max_len_words=80, min_len_words=10):
        """从测试集选取合适长度的样例。"""
        pos_texts, neg_texts = [], []
        for t, l in zip(texts, labels):
            word_count = len(tokenize(clean_text(t)))
            if word_count < min_len_words or word_count > max_len_words:
                continue
            if l == 1 and len(pos_texts) < n_per_class:
                pos_texts.append(t)
            elif l == 0 and len(neg_texts) < n_per_class:
                neg_texts.append(t)
            if len(pos_texts) >= n_per_class and len(neg_texts) >= n_per_class:
                break
        return pos_texts + neg_texts, [1]*len(pos_texts) + [0]*len(neg_texts)

    sample_texts, sample_labels = select_samples(all_test_texts, all_test_labels)

    for i, (text, label) in enumerate(zip(sample_texts, sample_labels)):
        indices = text_to_indices(text, word2idx)
        x = torch.tensor(indices, dtype=torch.long).to(device)
        result = full_logit_lens_analysis(model, x, word2idx)

        label_name = "pos" if label == 1 else "neg"
        save_path = f"experiments_output/logit_lens_sample_{i+1}_{label_name}.png"
        plot_logit_lens_trajectory(
            result["tokens"], result["step_probs"],
            decision_point=result["decision_point"],
            save_path=save_path,
            title=f"Logit Lens — Sample {i+1} (Label: {label_name}, Pred: {result['final_label']})"
        )

    # 4.3 干预实验对比图 —— 取第一条样例做消融
    if len(sample_texts) > 0:
        indices = text_to_indices(sample_texts[0], word2idx)
        x = torch.tensor(indices, dtype=torch.long).to(device)

        model.eval()
        with torch.no_grad():
            logits_orig, _ = model(x.unsqueeze(0))
            prob_orig = torch.sigmoid(logits_orig[0, 0]).item()

        # 消融前三步、中间步、最后三步
        n_tokens_real = len([i for i in indices if i != 0])
        step_groups = []
        if n_tokens_real >= 3:
            step_groups.append(list(range(0, min(3, n_tokens_real))))  # 前3步
        if n_tokens_real >= 5:
            mid = n_tokens_real // 2
            step_groups.append(list(range(mid, min(mid+3, n_tokens_real))))  # 中间3步
        if n_tokens_real >= 6:
            step_groups.append(list(range(max(0, n_tokens_real-3), n_tokens_real)))  # 末3步

        intervention_results = batch_ablation_scan(model, x, word2idx, step_groups)

        plot_intervention_comparison(
            prob_orig, intervention_results,
            "experiments_output/intervention_comparison.png"
        )

    # ── 汇总 ──
    print("\n" + "=" * 60)
    print("  实验完成！产出文件：")
    print("  - checkpoints/bilstm_best.pt")
    print("  - checkpoints/bilstm_final.pt")
    print("  - checkpoints/bilstm_history.json")
    print("  - experiments_output/training_curves.png")
    print("  - experiments_output/logit_lens_sample_*.png")
    print("  - experiments_output/intervention_comparison.png")
    print("  - experiments_output/test_results.json")
    print("  - experiments_output/training_history.json")
    print("=" * 60)
    print("  下一步: python app_flask.py  启动可视化演示服务")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
