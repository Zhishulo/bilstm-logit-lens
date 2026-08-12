"""
dataset.py —— 数据加载与预处理模块
=====================================
负责：
1. 读取本地 IMDB 数据集文本与标签
2. 加载/构建词汇表 word2idx
3. 按 8:1:1 分层抽样拆分训练/验证/测试集
4. 封装 PyTorch Dataset 与 DataLoader（自动 padding）
5. 提供单句文本转索引工具函数

答辩硬性要求：每个预处理步骤均标注"为什么做该预处理"的设计原因。
"""

import os
import json
import re
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split


# ──────────────────────────────────────────────
# 0. 全局常量
# ──────────────────────────────────────────────
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
MAX_SEQ_LEN = 256       # 最大序列长度，与 word2idx.json 中的 max_len 保持一致
VOCAB_SIZE = 25000      # 词表上限，平衡覆盖度与嵌入层参数量


def clean_text(text: str) -> str:
    """
    文本清洗：将 HTML 标签、标点替换为空格，转小写，去除多余空白。
    【设计原因】HTML 标签（如 <br />）不携带语义信息，标点在词袋/嵌入层面
    贡献微弱且增加词表稀疏性；统一小写减少词汇冗余；多余空白干扰分词一致性。
    """
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)          # 去除 HTML 标签
    text = re.sub(r"[^a-z\s]", " ", text)          # 只保留字母与空格（英文评论场景）
    text = re.sub(r"\s+", " ", text).strip()       # 合并空白
    return text


def tokenize(text: str) -> list:
    """
    简单按空格分词。
    【设计原因】英文评论以空格为天然分隔，简单 split 即可获得合理的 token 序列；
    不需要 BPE/WordPiece 等子词切分，因 IMDB 词表规模可控且 BiLSTM 对 OOV 通过 <unk> 处理。
    """
    return text.split()


def build_word2idx(texts, vocab_size=VOCAB_SIZE) -> dict:
    """
    基于训练文本构建 word2idx 词汇表，按词频排序，截断至 vocab_size。
    【设计原因】词表限制大小可控制嵌入层参数量（vocab_size × embed_dim）；
    高频词覆盖率最高，低频词统一映射为 <unk> 避免过拟合噪声词。
    """
    freq = {}
    for t in texts:
        for w in tokenize(clean_text(t)):
            freq[w] = freq.get(w, 0) + 1
    # 按频率降序，保留前 vocab_size-2 个（预留 <pad>/<unk>）
    sorted_words = sorted(freq.items(), key=lambda x: x[1], reverse=True)[:vocab_size - 2]
    word2idx = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for i, (w, _) in enumerate(sorted_words, 2):
        word2idx[w] = i
    return word2idx


# ──────────────────────────────────────────────
# 1. 数据读取
# ──────────────────────────────────────────────

def load_imdb(data_dir="data/aclImdb"):
    """
    从本地 aclImdb 目录读取训练/测试文本与标签。
    目录结构（标准 IMDB）：train/pos, train/neg, test/pos, test/neg
    【设计原因】本地读取避免下载延迟，保证离线可用；同时兼容标准 IMDB 目录结构。
    """
    data_dir = os.path.abspath(data_dir)
    texts, labels = [], []

    for split in ["train", "test"]:
        for sentiment_str, sentiment_val in [("pos", 1), ("neg", 0)]:
            folder = os.path.join(data_dir, split, sentiment_str)
            if not os.path.isdir(folder):
                print(f"[警告] 目录不存在: {folder}")
                continue
            for fname in os.listdir(folder):
                if fname.endswith(".txt"):
                    with open(os.path.join(folder, fname), "r", encoding="utf-8") as f:
                        texts.append(f.read())
                        labels.append(sentiment_val)

    print(f"[数据加载] 共读取 {len(texts)} 条评论，正样本 {sum(labels)} 条，负样本 {len(labels)-sum(labels)} 条")
    return texts, labels


def load_or_build_word2idx(texts, word2idx_path="data/word2idx.json"):
    """
    优先加载已有 word2idx.json，不存在则基于传入文本构建并保存。
    【设计原因】复用已有词表保证预处理一致性；不存在时自动构建避免流程中断。
    """
    word2idx_path = os.path.abspath(word2idx_path)
    if os.path.exists(word2idx_path):
        with open(word2idx_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        # 兼容两种格式：直接dict，或嵌套在 "word2idx" 键下的config格式
        if isinstance(raw, dict) and "word2idx" in raw:
            word2idx = raw["word2idx"]
            print(f"[词表] 检测到嵌套格式（含vocab_size={raw.get('vocab_size')}, max_len={raw.get('max_len')}）")
        else:
            word2idx = raw
        print(f"[词表] 已加载现有词表，大小 {len(word2idx)}")
    else:
        word2idx = build_word2idx(texts)
        os.makedirs(os.path.dirname(word2idx_path), exist_ok=True)
        with open(word2idx_path, "w", encoding="utf-8") as f:
            json.dump(word2idx, f, ensure_ascii=False)
        print(f"[词表] 新建词表并保存至 {word2idx_path}，大小 {len(word2idx)}")
    return word2idx


# ──────────────────────────────────────────────
# 2. 文本转索引
# ──────────────────────────────────────────────

def text_to_indices(text: str, word2idx: dict, max_len=MAX_SEQ_LEN) -> list:
    """
    将单句文本转换为索引序列，末尾截断/补齐至 max_len。
    【设计原因--截断】BiLSTM 的计算/显存开销与序列长度成线性关系；
    截断至 max_len 保证 batch 内形状一致且训练可承受。
    【设计原因--补齐】DataLoader 要求 batch 内等长，pad 填充保证矩阵运算。
    """
    tokens = tokenize(clean_text(text))
    indices = [word2idx.get(t, word2idx[UNK_TOKEN]) for t in tokens]
    # 截断
    if len(indices) > max_len:
        indices = indices[:max_len]
    # 补齐
    else:
        indices += [word2idx[PAD_TOKEN]] * (max_len - len(indices))
    return indices


def indices_to_text(indices: list, idx2word: dict) -> str:
    """索引序列还原为文本（调试用），跳过 pad。"""
    return " ".join(idx2word.get(i, UNK_TOKEN) for i in indices if i != 0)


# ──────────────────────────────────────────────
# 3. PyTorch Dataset
# ──────────────────────────────────────────────

class IMDBDataset(Dataset):
    """IMDB 情感分类 Dataset，返回 (indices, label) 对。"""

    def __init__(self, texts, labels, word2idx, max_len=MAX_SEQ_LEN):
        self.word2idx = word2idx
        self.max_len = max_len
        self.texts = texts
        self.labels = labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        indices = text_to_indices(self.texts[idx], self.word2idx, self.max_len)
        return torch.tensor(indices, dtype=torch.long), torch.tensor(self.labels[idx], dtype=torch.float32)


# ──────────────────────────────────────────────
# 4. 分层拆分与 DataLoader
# ──────────────────────────────────────────────

def split_dataset(texts, labels, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, random_state=42):
    """
    分层抽样拆分训练/验证/测试集。
    - 先按 8:2 拆 train_temp / test
    - 再按 1:1 拆 val / test (相对全部 0.1:0.1)
    【设计原因】分层抽样保证正负样本比例在各子集中一致（~50:50），
    避免验证/测试集标签偏移导致评估失真。
    """
    # 第一步：train_temp (80%) + test_pool (20%)
    train_texts, pool_texts, train_labels, pool_labels = train_test_split(
        texts, labels, test_size=(val_ratio + test_ratio), random_state=random_state, stratify=labels
    )
    # 第二步：val (50% of pool) + test (50% of pool) ，即各 10%
    val_texts, test_texts, val_labels, test_labels = train_test_split(
        pool_texts, pool_labels, test_size=0.5, random_state=random_state, stratify=pool_labels
    )
    print(f"[拆分] 训练集 {len(train_texts)} | 验证集 {len(val_texts)} | 测试集 {len(test_texts)}")
    return (train_texts, train_labels), (val_texts, val_labels), (test_texts, test_labels)


def create_dataloaders(train_data, val_data, test_data, word2idx, batch_size=64, max_len=MAX_SEQ_LEN):
    """
    创建三个 DataLoader，自动处理 padding。
    【设计原因】batch_size=64 在显存与梯度稳定性间折中；
    shuffle 仅训练集开启——验证/测试集保持顺序以复现评估结果。
    """
    train_ds = IMDBDataset(train_data[0], train_data[1], word2idx, max_len)
    val_ds   = IMDBDataset(val_data[0],   val_data[1],   word2idx, max_len)
    test_ds  = IMDBDataset(test_data[0],  test_data[1],  word2idx, max_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False)

    print(f"[DataLoader] 训练批次 {len(train_loader)} | 验证批次 {len(val_loader)} | 测试批次 {len(test_loader)}")
    return train_loader, val_loader, test_loader


# ──────────────────────────────────────────────
# 5. 预训练嵌入加载（选中逻辑，在 model.py 中使用）
# ──────────────────────────────────────────────

def load_glove_embeddings(glove_path: str, word2idx: dict, embed_dim: int):
    """
    加载 GloVe 预训练词向量矩阵。
    返回形状为 (vocab_size, embed_dim) 的权重张量。
    文件不存在则返回 None，由模型层随机初始化。
    【设计原因】预训练嵌入提供先验语义知识，加速收敛尤其在数据量不足时；
    文件缺失时随机初始化保证流程不中断。
    """
    if not os.path.exists(glove_path):
        print(f"[嵌入] GloVe 文件 {glove_path} 不存在，将随机初始化嵌入层")
        return None
    vocab_size = len(word2idx)
    embed_matrix = torch.randn(vocab_size, embed_dim) * 0.01  # 默认随机
    found = 0
    with open(glove_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != embed_dim + 1:
                continue
            word, vec = parts[0], parts[1:]
            if word in word2idx:
                embed_matrix[word2idx[word]] = torch.tensor([float(v) for v in vec])
                found += 1
    print(f"[嵌入] 加载 GloVe，匹配 {found}/{vocab_size} 词")
    return embed_matrix


# ──────────────────────────────────────────────
# 6. 主流程入口（供 run_experiments.py 调用）
# ──────────────────────────────────────────────

def prepare_data(data_dir="data/aclImdb", word2idx_path="data/word2idx.json",
                 batch_size=64, max_len=MAX_SEQ_LEN):
    """
    一站式数据准备：读取 → 构建词表 → 拆分 → DataLoader。
    返回 (train_loader, val_loader, test_loader, word2idx)
    """
    texts, labels = load_imdb(data_dir)
    word2idx = load_or_build_word2idx(texts, word2idx_path)
    (train_t, train_l), (val_t, val_l), (test_t, test_l) = split_dataset(texts, labels)
    train_loader, val_loader, test_loader = create_dataloaders(
        (train_t, train_l), (val_t, val_l), (test_t, test_l),
        word2idx, batch_size, max_len
    )
    return train_loader, val_loader, test_loader, word2idx


if __name__ == "__main__":
    # 简单自测
    train_loader, val_loader, test_loader, w2i = prepare_data()
    print(f"词表大小: {len(w2i)}")
    for x, y in train_loader:
        print(f"Batch: {x.shape}, labels: {y.shape}")
        break
