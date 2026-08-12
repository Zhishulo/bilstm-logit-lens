"""
数据加载与预处理模块
负责：加载IMDB数据集、读取/构建词汇表、分层抽样划分数据集、封装DataLoader
"""

import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from collections import Counter

from src.utils import clean_text, tokenize, ensure_dir


# ==================== 配置常量 ====================

# 数据集路径（相对于项目根目录）
DATA_DIR = os.path.join('data', 'aclImdb')
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
TEST_DIR = os.path.join(DATA_DIR, 'test')
WORD2IDX_PATH = os.path.join('data', 'word2idx.json')

# 词汇表与序列配置
MAX_VOCAB_SIZE = 25000      # 最大词汇量
MAX_SEQ_LEN = 500           # 最大序列长度
SPECIAL_TOKENS = ['<pad>', '<unk>']


# ==================== 数据读取函数 ====================

def read_imdb_split(data_dir):
    """
    读取IMDB数据集的一个划分（train或test）
    从pos/和neg/子目录中读取所有文本文件
    参数：
        data_dir: 数据目录路径（如 data/aclImdb/train）
    返回：
        texts: 文本列表
        labels: 标签列表（1=正面, 0=负面）
    """
    texts = []
    labels = []

    pos_dir = os.path.join(data_dir, 'pos')
    neg_dir = os.path.join(data_dir, 'neg')

    for dir_path, label in [(pos_dir, 1), (neg_dir, 0)]:
        if not os.path.exists(dir_path):
            print(f"[警告] 目录不存在: {dir_path}")
            continue
        for fname in os.listdir(dir_path):
            if fname.endswith('.txt'):
                fpath = os.path.join(dir_path, fname)
                try:
                    with open(fpath, 'r', encoding='utf-8') as f:
                        text = f.read()
                    texts.append(clean_text(text))
                    labels.append(label)
                except Exception as e:
                    print(f"[警告] 读取文件失败 {fpath}: {e}")

    print(f"[数据] 从 {data_dir} 读取 {len(texts)} 条样本 (正:{labels.count(1)}, 负:{labels.count(0)})")
    return texts, labels


def load_all_data():
    """
    加载全部训练集和测试集数据
    返回：
        train_texts, train_labels, test_texts, test_labels
    """
    if not os.path.exists(TRAIN_DIR):
        raise FileNotFoundError(f"训练集目录不存在: {TRAIN_DIR}")
    if not os.path.exists(TEST_DIR):
        raise FileNotFoundError(f"测试集目录不存在: {TEST_DIR}")

    train_texts, train_labels = read_imdb_split(TRAIN_DIR)
    test_texts, test_labels = read_imdb_split(TEST_DIR)
    return train_texts, train_labels, test_texts, test_labels


# ==================== 词汇表管理 ====================

def build_vocab(texts, max_size=MAX_VOCAB_SIZE):
    """
    基于训练集文本构建词汇表
    参数：
        texts: 文本列表
        max_size: 最大词汇量
    返回：
        word2idx: {word: index} 字典
    """
    counter = Counter()
    for text in texts:
        tokens = tokenize(text)
        counter.update(tokens)

    # 按词频降序排列，取前max_size个词（预留特殊token位置）
    most_common = counter.most_common(max_size - len(SPECIAL_TOKENS))
    word2idx = {}
    # 先添加特殊token
    for i, token in enumerate(SPECIAL_TOKENS):
        word2idx[token] = i
    for word, _ in most_common:
        word2idx[word] = len(word2idx)

    print(f"[词汇表] 构建完成，共 {len(word2idx)} 个词")
    return word2idx


def load_or_build_vocab(texts):
    """
    优先加载已有词汇表，不存在则基于文本构建并保存
    参数：
        texts: 用于构建词汇表的文本列表
    返回：
        word2idx: 词汇表字典
    """
    if os.path.exists(WORD2IDX_PATH):
        print(f"[词汇表] 加载已有词汇表: {WORD2IDX_PATH}")
        with open(WORD2IDX_PATH, 'r', encoding='utf-8') as f:
            data = json.load(f)
        # 兼容不同存储格式
        if 'word2idx' in data:
            return data['word2idx']
        return data
    else:
        print("[词汇表] 词汇表文件不存在，基于训练集重新构建...")
        word2idx = build_vocab(texts)
        ensure_dir(os.path.dirname(WORD2IDX_PATH))
        with open(WORD2IDX_PATH, 'w', encoding='utf-8') as f:
            json.dump({'word2idx': word2idx}, f, ensure_ascii=False, indent=2)
        print(f"[词汇表] 已保存至: {WORD2IDX_PATH}")
        return word2idx


# ==================== 文本→索引转换 ====================

def text_to_indices(text, word2idx):
    """
    将单条文本转换为索引序列，自动截断/填充至MAX_SEQ_LEN
    参数：
        text: 清洗后的文本
        word2idx: 词汇表
    返回：
        indices: 索引列表（长度=MAX_SEQ_LEN）
    """
    tokens = tokenize(text)
    unk_idx = word2idx.get('<unk>', 1)
    pad_idx = word2idx.get('<pad>', 0)
    indices = [word2idx.get(t, unk_idx) for t in tokens]

    if len(indices) > MAX_SEQ_LEN:
        indices = indices[:MAX_SEQ_LEN]
    else:
        indices = indices + [pad_idx] * (MAX_SEQ_LEN - len(indices))
    return indices


# ==================== PyTorch Dataset ====================

class IMDBDataset(Dataset):
    """
    IMDB影评自定义Dataset
    自动将文本转换为索引序列，返回 (indices, label, length) 三元组
    """

    def __init__(self, texts, labels, word2idx):
        """
        参数：
            texts: 文本列表（已清洗）
            labels: 标签列表
            word2idx: 词汇表字典
        """
        self.texts = texts
        self.labels = labels
        self.word2idx = word2idx
        self.unk_idx = word2idx.get('<unk>', 1)
        self.pad_idx = word2idx.get('<pad>', 0)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        tokens = tokenize(text)
        # 转换为索引
        indices = [self.word2idx.get(t, self.unk_idx) for t in tokens]
        length = min(len(indices), MAX_SEQ_LEN)

        # 截断或填充
        if len(indices) > MAX_SEQ_LEN:
            indices = indices[:MAX_SEQ_LEN]
        else:
            indices = indices + [self.pad_idx] * (MAX_SEQ_LEN - len(indices))

        return (
            torch.tensor(indices, dtype=torch.long),
            torch.tensor(label, dtype=torch.long),
            torch.tensor(length, dtype=torch.long)
        )


def collate_fn(batch):
    """
    自定义collate函数，处理变长序列的批处理
    返回：indices, labels, lengths
    """
    indices, labels, lengths = zip(*batch)
    indices = torch.stack(indices)      # [batch_size, max_seq_len]
    labels = torch.stack(labels)        # [batch_size]
    lengths = torch.stack(lengths)      # [batch_size]
    return indices, labels, lengths


# ==================== 数据划分与DataLoader创建 ====================

def split_dataset(train_texts, train_labels, val_ratio=0.1, test_ratio=0.1, random_seed=42):
    """
    按8:1:1比例分层抽样划分训练/验证/测试集
    参数：
        train_texts: 全部训练文本
        train_labels: 全部训练标签
        val_ratio: 验证集比例
        test_ratio: 测试集比例
        random_seed: 随机种子
    返回：
        (train_texts, train_labels), (val_texts, val_labels), (test_texts, test_labels)
    """
    # 第一步：分出test
    X_temp, X_test, y_temp, y_test = train_test_split(
        train_texts, train_labels,
        test_size=test_ratio,
        random_state=random_seed,
        stratify=train_labels
    )
    # 第二步：从剩余中分出val
    val_ratio_adjusted = val_ratio / (1 - test_ratio)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_ratio_adjusted,
        random_state=random_seed,
        stratify=y_temp
    )

    print(f"[划分] 训练集: {len(X_train)} | 验证集: {len(X_val)} | 测试集: {len(X_test)}")
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def create_dataloaders(word2idx, batch_size=64):
    """
    一站式函数：加载数据 → 构建词汇表 → 划分 → 创建DataLoader
    参数：
        word2idx: 词汇表（已加载或构建）
        batch_size: 批大小
    返回：
        train_loader, val_loader, test_loader, word2idx
    """
    # 加载全部训练数据
    train_texts, train_labels = read_imdb_split(TRAIN_DIR)
    # 加载原始测试集数据（用于最终评估）
    orig_test_texts, orig_test_labels = read_imdb_split(TEST_DIR)

    # 从训练集中划分训练/验证/测试（8:1:1）
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_dataset(
        train_texts, train_labels
    )

    # 创建Dataset
    train_dataset = IMDBDataset(X_train, y_train, word2idx)
    val_dataset = IMDBDataset(X_val, y_val, word2idx)
    test_dataset = IMDBDataset(X_test, y_test, word2idx)

    # 创建DataLoader
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=0, pin_memory=False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=0, pin_memory=False
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=0, pin_memory=False
    )

    # 保留原始测试集文本（用于可视化样例提取）
    return train_loader, val_loader, test_loader, word2idx, \
           (orig_test_texts, orig_test_labels), (X_test, y_test)
