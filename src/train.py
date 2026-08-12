"""
训练与评估模块
包含：单epoch训练、评估函数、早停机制、模型保存、训练历史记录
"""

import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from src.utils import ensure_dir, save_json


def train_epoch(model, dataloader, optimizer, criterion, device, clip_grad=1.0):
    """
    单epoch训练函数
    参数：
        model: BiLSTM模型
        dataloader: 训练数据加载器
        optimizer: 优化器
        criterion: 损失函数
        device: 计算设备
        clip_grad: 梯度裁剪阈值
    返回：
        avg_loss: 平均训练损失
    """
    model.train()
    total_loss = 0.0
    num_batches = len(dataloader)

    pbar = tqdm(dataloader, desc='Training', leave=False)
    for batch_idx, (indices, labels, lengths) in enumerate(pbar):
        indices = indices.to(device)
        labels = labels.to(device)
        lengths = lengths.to(device)

        # 前向传播
        logits, _ = model(indices, lengths)
        loss = criterion(logits, labels)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        # 梯度裁剪
        nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        optimizer.step()

        total_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    avg_loss = total_loss / num_batches
    return avg_loss


def evaluate(model, dataloader, criterion, device):
    """
    通用评估函数，返回平均损失与准确率
    参数：
        model: BiLSTM模型
        dataloader: 数据加载器
        criterion: 损失函数
        device: 计算设备
    返回：
        avg_loss: 平均损失
        accuracy: 准确率
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for indices, labels, lengths in tqdm(dataloader, desc='Evaluating', leave=False):
            indices = indices.to(device)
            labels = labels.to(device)
            lengths = lengths.to(device)

            logits, _ = model(indices, lengths)
            loss = criterion(logits, labels)

            total_loss += loss.item()
            _, predicted = torch.max(logits, dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    avg_loss = total_loss / len(dataloader)
    accuracy = correct / total
    return avg_loss, accuracy


def train_model(model, train_loader, val_loader, epochs=20, lr=0.001,
                weight_decay=1e-5, patience=5, device='cpu',
                save_dir='checkpoints', output_dir='experiments_output'):
    """
    完整训练流水线：训练 + 早停 + 保存最佳模型 + 记录历史
    参数：
        model: BiLSTM模型
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        epochs: 最大训练轮数
        lr: 学习率
        weight_decay: L2正则化系数
        patience: 早停耐心值
        device: 计算设备
        save_dir: 模型保存目录
        output_dir: 训练历史保存目录
    返回：
        model: 训练好的模型
        history: 训练历史字典
    """
    ensure_dir(save_dir)
    ensure_dir(output_dir)

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # 训练历史记录
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_acc': []
    }

    best_val_acc = 0.0
    best_epoch = 0
    patience_counter = 0
    best_model_path = os.path.join(save_dir, 'best_model.pt')

    print(f"\n{'='*50}")
    print(f"开始训练: {epochs} epochs, lr={lr}, patience={patience}")
    print(f"设备: {device}")
    print(f"{'='*50}\n")

    for epoch in range(1, epochs + 1):
        print(f"--- Epoch {epoch}/{epochs} ---")

        # 训练
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        # 验证
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        # 记录
        history['train_loss'].append(round(train_loss, 6))
        history['val_loss'].append(round(val_loss, 6))
        history['val_acc'].append(round(val_acc, 6))

        print(f"  Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

        # 早停逻辑
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            patience_counter = 0
            # 保存最佳模型
            torch.save(model.state_dict(), best_model_path)
            print(f"  [保存] 最佳模型已保存 (Val Acc: {val_acc:.4f})")
        else:
            patience_counter += 1
            print(f"  [早停] 未提升 ({patience_counter}/{patience})")

        if patience_counter >= patience:
            print(f"\n早停触发！最佳epoch: {best_epoch}, 最佳Val Acc: {best_val_acc:.4f}")
            break

    # 加载最佳模型
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    print(f"\n训练完成，已加载最佳模型 (epoch {best_epoch})")

    # 保存训练历史
    history_path = os.path.join(output_dir, 'training_history.json')
    save_json(history, history_path)

    return model, history
