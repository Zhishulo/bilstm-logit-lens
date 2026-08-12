"""
模型定义模块
实现：Embedding → 2层BiLSTM → 全局最大池化 → 双层全连接分类头
前向传播返回最终预测logits + 所有时间步隐藏状态张量
"""

import torch
import torch.nn as nn
import numpy as np
import os


class BiLSTMSentimentClassifier(nn.Module):
    """
    2层双向LSTM情感分类模型

    结构：
        Embedding (可选GloVe预训练) → 2层BiLSTM → 全局最大池化 → FC+ReLU+Dropout → FC

    前向返回：
        logits: [batch_size, num_classes]  最终分类logits
        all_hidden: [batch_size, seq_len, hidden_dim*2]  所有时间步隐藏状态（用于Logit Lens探针）
    """

    def __init__(self, vocab_size, embedding_dim=300, hidden_dim=256,
                 num_layers=2, num_classes=2, dropout=0.5,
                 pretrained_embeddings=None, freeze_embeddings=False):
        """
        参数：
            vocab_size: 词汇表大小
            embedding_dim: 词嵌入维度
            hidden_dim: LSTM隐藏层维度
            num_layers: LSTM层数
            num_classes: 分类类别数
            dropout: Dropout概率
            pretrained_embeddings: 预训练词嵌入权重 (numpy数组或None)
            freeze_embeddings: 是否冻结嵌入层
        """
        super(BiLSTMSentimentClassifier, self).__init__()

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.bidirectional = True
        # BiLSTM输出维度 = hidden_dim * 2（双向拼接）
        self.lstm_output_dim = hidden_dim * 2

        # ---------- Embedding层 ----------
        # 输入: [batch, seq_len] → 输出: [batch, seq_len, embedding_dim]
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)

        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(torch.from_numpy(pretrained_embeddings))
            print(f"[模型] 已加载预训练词嵌入，形状: {pretrained_embeddings.shape}")
        else:
            print("[模型] 未找到预训练词嵌入，使用随机初始化")

        if freeze_embeddings:
            self.embedding.weight.requires_grad = False
            print("[模型] 嵌入层已冻结")

        # ---------- 2层BiLSTM ----------
        # 输入: [batch, seq_len, embedding_dim]
        # 输出: [batch, seq_len, hidden_dim*2]（双向拼接）
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )

        # ---------- 全局最大池化 ----------
        # 对时间维度做max pooling
        # 输入: [batch, seq_len, hidden_dim*2] → 输出: [batch, hidden_dim*2]

        # ---------- 分类头（双层全连接） ----------
        # 第一层: hidden_dim*2 → hidden_dim
        self.fc1 = nn.Linear(self.lstm_output_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        # 第二层: hidden_dim → num_classes
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, lengths=None):
        """
        前向传播
        参数：
            x: 输入索引张量 [batch_size, seq_len]
            lengths: 实际序列长度 [batch_size]（可选，用于pack_padded处理）
        返回：
            logits: [batch_size, num_classes]
            all_hidden: [batch_size, seq_len, hidden_dim*2] 所有时间步隐藏状态
        """
        batch_size, seq_len = x.shape

        # Step 1: Embedding
        # [batch, seq_len] → [batch, seq_len, embedding_dim]
        embedded = self.embedding(x)  # (B, S, E)

        # Step 2: BiLSTM
        # 如果提供了lengths，使用pack_padded_sequence提升效率
        if lengths is not None:
            # 按长度降序排列
            lengths_sorted, perm_idx = lengths.sort(0, descending=True)
            embedded_sorted = embedded[perm_idx]
            packed = nn.utils.rnn.pack_padded_sequence(
                embedded_sorted, lengths_sorted.cpu(), batch_first=True
            )
            lstm_out_packed, _ = self.lstm(packed)
            lstm_out, _ = nn.utils.rnn.pad_packed_sequence(
                lstm_out_packed, batch_first=True, total_length=seq_len
            )
            # 恢复原始顺序
            _, unperm_idx = perm_idx.sort(0)
            lstm_out = lstm_out[unperm_idx]
        else:
            lstm_out, _ = self.lstm(embedded)
        # lstm_out shape: [batch_size, seq_len, hidden_dim*2]

        # 保存所有时间步隐藏状态（供Logit Lens使用）
        all_hidden = lstm_out  # (B, S, H*2)

        # Step 3: 全局最大池化（沿时间维度）
        # [batch, seq_len, H*2] → [batch, H*2]
        pooled, _ = torch.max(lstm_out, dim=1)  # (B, H*2)

        # Step 4: 分类头
        # [batch, H*2] → [batch, H] → ReLU → Dropout → [batch, num_classes]
        out = self.fc1(pooled)          # (B, H)
        out = self.relu(out)
        out = self.dropout(out)
        logits = self.fc2(out)          # (B, num_classes)

        return logits, all_hidden


def load_glove_embeddings(glove_path, word2idx, embedding_dim=300):
    """
    加载GloVe预训练词嵌入
    参数：
        glove_path: GloVe文件路径（如 glove.6B.300d.txt）
        word2idx: 词汇表字典
        embedding_dim: 词嵌入维度
    返回：
        embedding_matrix: numpy数组 [vocab_size, embedding_dim]
    """
    if not os.path.exists(glove_path):
        print(f"[嵌入] GloVe文件不存在: {glove_path}，将随机初始化")
        return None

    vocab_size = len(word2idx)
    embedding_matrix = np.random.uniform(-0.25, 0.25, (vocab_size, embedding_dim)).astype(np.float32)
    # <pad> 初始化为零向量
    embedding_matrix[0] = np.zeros(embedding_dim, dtype=np.float32)

    found_count = 0
    with open(glove_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != embedding_dim + 1:
                continue
            word = parts[0]
            if word in word2idx:
                idx = word2idx[word]
                vector = np.array(parts[1:], dtype=np.float32)
                embedding_matrix[idx] = vector
                found_count += 1

    coverage = found_count / vocab_size * 100
    print(f"[嵌入] GloVe加载完成: {found_count}/{vocab_size} ({coverage:.1f}%) 词被覆盖")
    return embedding_matrix
