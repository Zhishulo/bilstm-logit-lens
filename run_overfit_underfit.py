"""
run_overfit_underfit.py —— 过拟合 vs 欠拟合 对比实验
=====================================================
目的：生成两张训练曲线图，直观展示过拟合与欠拟合的典型特征。
早停机制已禁用（patience 设为极大值），确保训练跑满全部 epoch。

实验设计：
┌────────────┬──────────────────────────┬──────────────────────────┐
│            │  过拟合 (Overfitting)     │  欠拟合 (Underfitting)    │
├────────────┼──────────────────────────┼──────────────────────────┤
│ 核心思路   │ 去正则 + 大模型 + 多轮   │ 极小模型 + 极低lr + 少轮 │
│ hidden_dim │ 256 (大容量，足够记忆)    │ 16  (极小，表达力不足)    │
│ num_layers │ 2                        │ 1   (浅层，特征抽象弱)   │
│ dropout    │ 0.0 (完全关闭，放纵过拟合)│ 0.5 (保留，但不是主因)    │
│ lr         │ 3e-3 (高学习率，快速收敛) │ 1e-5 (极低，几乎学不动)  │
│ weight_decay│ 0.0 (无L2约束)          │ 1e-2 (过强正则，压制学习) │
│ epochs     │ 60 (充足时间让过拟合显现) │ 15  (不够时间充分学习)    │
│ patience   │ 999 (禁用早停)            │ 999 (禁用早停)            │
│ batch_size │ 64                       │ 64                       │
│ seed       │ 42 (固定，可复现)         │ 42 (固定，可复现)         │
└────────────┴──────────────────────────┴──────────────────────────┘

预期现象：
- 过拟合：train_loss 持续下降(→0)，val_loss 第N轮后开始上升，
         两条线明显"背离"——训练集越来越好，验证集越来越差。
- 欠拟合：train_loss 和 val_loss 均高居不下(>0.4)，val_acc 接近随机(≈50%)，
         两条线"平坦"在高位——模型根本没学到东西。

产出目录：experiments_output/
- overfitting_curves.png  过拟合训练曲线
- underfitting_curves.png 欠拟合训练曲线
- overfitting_history.json
- underfitting_history.json
"""

import os
import sys
import json
import torch
import random
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from dataset import prepare_data
from model import BiLSTMSentiment
from train import train_epoch, evaluate
from utils import get_device, ensure_dir, plot_training_curves, save_json


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_no_early_stop(model, train_loader, val_loader, device,
                         epochs=30, lr=1e-3, weight_decay=1e-4,
                         checkpoint_dir="checkpoints", save_prefix="bilstm",
                         verbose=True):
    """
    训练流程 —— 早停已禁用版本。
    与 src/train.py 的 train() 功能相同，但移除了早停逻辑。
    训练历史完整记录所有 epoch（不提前截断）。
    """
    os.makedirs(checkpoint_dir, exist_ok=True)

    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
    }

    best_val_loss = float("inf")
    best_epoch = 0

    if verbose:
        print(f"\n{'='*60}")
        print(f"[训练] 设备: {device} | Epochs: {epochs} | LR: {lr} | Weight Decay: {weight_decay}")
        print(f"[训练] 早停: 已禁用（跑满 {epochs} epoch）")
        print(f"{'='*60}")

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # 仍保存最佳模型（但不提前停止）
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(),
                       os.path.join(checkpoint_dir, f"{save_prefix}_best.pt"))

        if verbose:
            print(f"Epoch {epoch:2d}/{epochs} | "
                  f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                  f"Val Acc: {val_acc:.4f} | "
                  f"LR: {optimizer.param_groups[0]['lr']:.2e}")

    # 保存最终模型与历史
    torch.save(model.state_dict(),
               os.path.join(checkpoint_dir, f"{save_prefix}_final.pt"))

    if verbose:
        print(f"[完成] 共 {epochs} epoch | 最佳 epoch: {best_epoch} | 最佳 val_loss: {best_val_loss:.4f}")

    return history, best_epoch, best_val_loss


def run_overfitting(device, train_loader, val_loader, word2idx):
    """
    过拟合实验。

    超参数设计思路：
    - hidden_dim=256：大容量模型，足够"记住"训练集噪声和细节
    - dropout=0.0：完全关闭 Dropout，去除所有随机正则化
    - weight_decay=0.0：无 L2 惩罚，权重可以任意增长
    - lr=3e-3：较高学习率，加速拟合训练集
    - epochs=60：给足时间让过拟合充分暴露
    - 早停已禁用：不会提前终止
    """
    print("\n" + "█" * 60)
    print("█  实验一：过拟合 (Overfitting)")
    print("█" * 60)

    model = BiLSTMSentiment(
        vocab_size=len(word2idx),
        embed_dim=200,
        hidden_dim=256,       # ★ 大容量
        num_layers=2,
        bidirectional=True,
        dropout=0.0,           # ★ 无 Dropout
        fc_hidden_dim=64,
    )
    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"[过拟合] 模型参数: {total_params:,}")

    history, best_epoch, best_val_loss = train_no_early_stop(
        model, train_loader, val_loader, device,
        epochs=60,             # ★ 多轮训练
        lr=3e-3,               # ★ 高学习率
        weight_decay=0.0,      # ★ 无 L2 正则
        save_prefix="overfit",
    )

    # 保存
    ensure_dir("experiments_output")
    save_json(history, "experiments_output/overfitting_history.json")
    plot_training_curves(history, "experiments_output/overfitting_curves.png")

    # 打印关键诊断指标
    print(f"\n[过拟合诊断]")
    print(f"  最终 train_loss: {history['train_loss'][-1]:.4f}")
    print(f"  最终 val_loss:   {history['val_loss'][-1]:.4f}")
    print(f"  最佳 val_loss:   {best_val_loss:.4f} (epoch {best_epoch})")
    print(f"  val_loss 升幅:   {history['val_loss'][-1] - best_val_loss:.4f} (最佳→最终)")
    print(f"  val_acc 变化:    {history['val_acc'][best_epoch-1]:.4f} → {history['val_acc'][-1]:.4f}")

    return history


def run_underfitting(device, train_loader, val_loader, word2idx):
    """
    欠拟合实验。

    超参数设计思路：
    - hidden_dim=16：极小隐藏层，模型容量严重不足
    - num_layers=1：单层 LSTM，无法学习深层语义
    - lr=1e-5：极低学习率，参数几乎不更新
    - weight_decay=1e-2：过强的 L2 正则，压制权重增长
    - epochs=15：训练轮数不足
    - 早停已禁用：虽然无关紧要（模型基本学不动）
    """
    print("\n" + "█" * 60)
    print("█  实验二：欠拟合 (Underfitting)")
    print("█" * 60)

    model = BiLSTMSentiment(
        vocab_size=len(word2idx),
        embed_dim=200,
        hidden_dim=16,         # ★ 极小容量
        num_layers=1,          # ★ 单层
        bidirectional=True,
        dropout=0.5,
        fc_hidden_dim=64,
    )
    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"[欠拟合] 模型参数: {total_params:,}")

    history, best_epoch, best_val_loss = train_no_early_stop(
        model, train_loader, val_loader, device,
        epochs=15,             # ★ 训练不足
        lr=1e-5,               # ★ 极低学习率
        weight_decay=1e-2,     # ★ 过强正则
        save_prefix="underfit",
    )

    # 保存
    ensure_dir("experiments_output")
    save_json(history, "experiments_output/underfitting_history.json")
    plot_training_curves(history, "experiments_output/underfitting_curves.png")

    # 打印关键诊断指标
    print(f"\n[欠拟合诊断]")
    print(f"  最终 train_loss: {history['train_loss'][-1]:.4f}")
    print(f"  最终 val_loss:   {history['val_loss'][-1]:.4f}")
    print(f"  最终 val_acc:    {history['val_acc'][-1]:.4f}")
    if len(history['train_loss']) > 1:
        print(f"  train_loss 降幅: {history['train_loss'][0] - history['train_loss'][-1]:.4f} (首→末)")

    return history


def main():
    print("\n" + "█" * 60)
    print("█  过拟合 vs 欠拟合 —— 对比实验")
    print("█  早停机制：已禁用（跑满全部 epoch）")
    print("█" * 60)

    set_seed(42)
    device = get_device()
    print(f"\n设备: {device}")

    # ── 数据准备（只做一次）──
    print("\n[数据] 准备数据...")
    train_loader, val_loader, test_loader, word2idx = prepare_data()
    print(f"[数据] 词表大小: {len(word2idx)}")

    # ── 实验一：过拟合 ──
    overfit_history = run_overfitting(device, train_loader, val_loader, word2idx)

    # ── 实验二：欠拟合 ──
    underfit_history = run_underfitting(device, train_loader, val_loader, word2idx)

    # ── 汇总 ──
    print("\n" + "=" * 60)
    print("  实验完成！对比总结：")
    print("=" * 60)
    print(f"""
  ┌─────────────────┬─────────────────────┬─────────────────────┐
  │                 │  过拟合实验          │  欠拟合实验          │
  ├─────────────────┼─────────────────────┼─────────────────────┤
  │ hidden_dim      │  256                │  16                 │
  │ num_layers      │  2                  │  1                  │
  │ dropout         │  0.0 (关闭)          │  0.5                │
  │ lr              │  3e-3               │  1e-5               │
  │ weight_decay    │  0.0                │  1e-2               │
  │ epochs          │  60                 │  15                 │
  │ 早停            │  禁用                │  禁用               │
  ├─────────────────┼─────────────────────┼─────────────────────┤
  │ 最终 train_loss │  {overfit_history['train_loss'][-1]:.4f}            │  {underfit_history['train_loss'][-1]:.4f}            │
  │ 最终 val_loss   │  {overfit_history['val_loss'][-1]:.4f}            │  {underfit_history['val_loss'][-1]:.4f}            │
  │ 最终 val_acc    │  {overfit_history['val_acc'][-1]:.4f}            │  {underfit_history['val_acc'][-1]:.4f}            │
  └─────────────────┴─────────────────────┴─────────────────────┘
""")

    print("  产出文件：")
    print("  - experiments_output/overfitting_curves.png")
    print("  - experiments_output/overfitting_history.json")
    print("  - experiments_output/underfitting_curves.png")
    print("  - experiments_output/underfitting_history.json")
    print("=" * 60)
    print("\n  答辩使用提示：")
    print('  过拟合图 -> 展示 train_loss 降 val_loss 升的「背离」现象')
    print('  欠拟合图 -> 展示两条 loss 均高居不下的「平坦」现象')
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
