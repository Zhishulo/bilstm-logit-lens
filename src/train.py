"""
train.py —— 训练与评估流水线
=============================
包含：
- 单 epoch 训练函数（梯度裁剪 + 进度条）
- 通用评估函数
- 早停机制 + 最佳模型保存
- 训练历史记录（JSON）

答辩硬性要求：
- 完整实现 Dropout、L2 权重衰减、早停三类过拟合解决方案
- 注释说明过拟合/欠拟合判断标准
- 注释说明选择交叉熵损失的原因
"""

import os
import json
import time
import torch
import torch.nn as nn
from tqdm import tqdm


# ──────────────────────────────────────────────
# 损失函数选择说明
# ──────────────────────────────────────────────
# 使用 BCEWithLogitsLoss —— 二分类交叉熵损失（内置sigmoid，数值更稳定）。
# 【选择原因】二分类情感分析本质上是对数几率回归问题：
#   L = -[y·log(ŷ) + (1-y)·log(1-ŷ)]
# 交叉熵损失在二分类中有良好的理论性质：
# 1. 凸函数，配合梯度下降收敛稳定；
# 2. 梯度与预测误差线性相关，远离真值时梯度大（加速学习），接近时梯度小（精细调整）；
# 3. 与 sigmoid 激活组合时，梯度形式简单（ŷ-y），避免输出层梯度消失问题。
# 对应答辩硬性问题："为什么选交叉熵损失" —— 上述 1/2/3 即为标准答案框架。


def train_epoch(model, dataloader, optimizer, criterion, device, clip_grad=1.0):
    """
    单 epoch 训练。

    参数:
        clip_grad=1.0: 梯度裁剪阈值，防止梯度爆炸
                       【设计原因】LSTM 在长序列上回传时梯度可能呈指数增长，
                       裁剪至 1.0 保证训练稳定性而不显著影响收敛速度。
    """
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    pbar = tqdm(dataloader, desc="Training", leave=False)
    for x, y in pbar:
        x, y = x.to(device), y.to(device).unsqueeze(1)   # (B,) → (B,1)

        optimizer.zero_grad()
        logits, _ = model(x)                              # logits: (B,1)
        loss = criterion(logits, y)
        loss.backward()

        # 梯度裁剪，防止 LSTM 梯度爆炸
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)

        optimizer.step()

        # 统计
        batch_size = x.size(0)
        total_loss += loss.item() * batch_size
        preds = (torch.sigmoid(logits) >= 0.5).float()
        total_correct += (preds == y).sum().item()
        total_samples += batch_size

        pbar.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples
    return avg_loss, accuracy


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    """通用评估：返回平均损失与准确率。"""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for x, y in dataloader:
        x, y = x.to(device), y.to(device).unsqueeze(1)
        logits, _ = model(x)
        loss = criterion(logits, y)

        batch_size = x.size(0)
        total_loss += loss.item() * batch_size
        preds = (torch.sigmoid(logits) >= 0.5).float()
        total_correct += (preds == y).sum().item()
        total_samples += batch_size

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples
    return avg_loss, accuracy


# ──────────────────────────────────────────────
# 过拟合/欠拟合 判断标准说明
# ──────────────────────────────────────────────
#
# 【过拟合判断标准】
# 训练损失持续下降 但 验证损失开始上升（或验证准确率先升后降）→ 模型正在"记忆"训练集。
# 具体表征：train_loss ↓, val_loss ↑（或 val_acc ↓）——此两类指标背离即为过拟合信号。
#
# 【欠拟合判断标准】
# 训练损失和验证损失下降幅度均很小且最终精度远低于同类任务基线（如 IMDB ~85-90%）。
# 具体表征：train_loss 仍然偏高且不再下降，val_loss 同样不下降 → 模型容量不够或学习率设置不当。
#
# 【本代码实现的三种解决方案】
# 1. Dropout 正则：嵌入层后 + 全连接层前各设 Dropout(p=0.5)，每次前向随机丢弃神经元，
#    等效于训练多个子网络集成，有效抑制过拟合。
# 2. L2 权重衰减：优化器的 weight_decay 参数给所有权重施加 L2 惩罚，约束权重大小，
#    使决策边界更平滑，降低对训练样本的过度适配。
# 3. 早停机制：监控验证损失，若连续 patience 个 epoch 未改善则恢复最佳权重并退出训练。
#    防止模型在验证集性能不再提升后继续"死记"训练集。
#
# 对应答辩硬性问题："怎么发现过拟合/欠拟合？如何解决？" —— 上述内容即为标准回答框架。
# ──────────────────────────────────────────────


class EarlyStopping:
    """
    早停机制。
    【设计原因】模型在训练后期可能仅在训练集上提升而对验证集无益甚至有害，
    早停在验证性能不再提升时终止训练并恢复最佳参数，既防过拟合又节省训练时间。
    """

    def __init__(self, patience=5, min_delta=1e-4, mode="min"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_score = None
        self.counter = 0
        self.early_stop = False
        self.best_state = None

    def __call__(self, score, model):
        if self.mode == "min":
            score_eval = -score
        else:
            score_eval = score  # accuracy 时为正，越大越好

        if self.best_score is None:
            self.best_score = score_eval
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        elif score_eval < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score_eval
            self.counter = 0
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    def load_best(self, model):
        """恢复验证集最佳权重。"""
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


def train(model, train_loader, val_loader, device,
          epochs=30, lr=1e-3, weight_decay=1e-4,
          patience=5, checkpoint_dir="checkpoints", save_prefix="bilstm"):
    """
    完整训练流程。

    参数:
        epochs=30: 最大训练轮数，设较大值配合早停自动终止
        lr=1e-3: Adam 默认学习率，适合大多数文本分类任务
        weight_decay=1e-4: L2 正则系数，抑制过拟合
        【设计原因】Adam 自适应学习率 + L2 权重衰减 = AdamW 等价效果，
        在文本分类中训练稳定且对学习率不敏感。
        patience=5: 早停耐心值，~5 epoch 无提升认为收敛
    """
    os.makedirs(checkpoint_dir, exist_ok=True)

    # 损失函数与优化器
    criterion = nn.BCEWithLogitsLoss()  # 集成 sigmoid + BCE，数值更稳定
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )
    early_stopper = EarlyStopping(patience=patience, mode="min")

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
    }
    best_epoch = 0

    print(f"\n{'='*60}")
    print(f"[训练] 设备: {device} | Epochs: {epochs} | LR: {lr} | Weight Decay: {weight_decay}")
    print(f"{'='*60}")

    for epoch in range(1, epochs + 1):
        start_time = time.time()

        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        scheduler.step(val_loss)
        early_stopper(val_loss, model)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        elapsed = time.time() - start_time
        print(f"Epoch {epoch:2d}/{epochs} | "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"Val Acc: {val_acc:.4f} | Time: {elapsed:.1f}s | "
              f"LR: {optimizer.param_groups[0]['lr']:.2e}")

        # 每轮验证损失改善时保存最佳权重
        if early_stopper.counter == 0:
            best_epoch = epoch
            torch.save(model.state_dict(),
                       os.path.join(checkpoint_dir, f"{save_prefix}_best.pt"))

        # 早停：连续 patience 轮未改善即终止训练
        if early_stopper.early_stop:
            print(f"[早停] epoch {epoch} 触发早停，最佳 epoch: {best_epoch}")
            break

    # 恢复最佳权重
    early_stopper.load_best(model)

    # 保存最终模型与训练历史
    torch.save(model.state_dict(),
               os.path.join(checkpoint_dir, f"{save_prefix}_final.pt"))
    with open(os.path.join(checkpoint_dir, f"{save_prefix}_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    print(f"[完成] 最佳 epoch: {best_epoch} | 训练历史已保存")
    return history
