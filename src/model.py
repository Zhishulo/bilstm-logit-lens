"""
model.py —— BiLSTM 情感分类模型
================================
架构：Embedding → 2层BiLSTM → 全局最大池化 → 双层全连接分类头
前向传播返回 (final_logits, all_hidden_states)

答辩硬性要求：每个核心超参数注释"选取该值的原因与依据"。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BiLSTMSentiment(nn.Module):
    """
    2层双向LSTM情感分类器。

    核心超参数及选取依据：
    - embed_dim=200：
      选取依据：GloVe 预训练向量常用 200d，在语义表达力与参数量间取得平衡；
      中小规模数据集（~25k条评论）200d 足以捕获情感语义且不易过拟合。
    - hidden_dim=128：
      选取依据：LSTM隐藏层维度。128 为文本分类常用值，与 embed_dim 匹配；
      过小（64）表达能力不足，过大（256+）在 BiLSTM × 2层下参数量快速膨胀。
    - num_layers=2：
      选取依据：单层 LSTM 仅捕获浅层语义；2层可在不同抽象层次学习特征
      （低层学习词法句法，高层学习语义情感），3层及以上在小数据集易过拟合。
    - bidirectional=True：
      选取依据：情感分析依赖上下文，单向 LSTM 仅见左侧，BiLSTM 同时利用
      前后文信息（如否定词前置、强调词后置），是情感分类任务的标准做法。
    - dropout=0.5：
      选取依据：在嵌入层后与全连接层前各设 Dropout，0.5 为经验常用值；
      对中等规模数据集显著抑制过拟合，同时不过度削弱模型容量。
    - pool_method="max"：
      选取依据：全局最大池化突出每个维度最显著激活的特征，对于情感分析中
      关键情感词（如"excellent"/"terrible"）的捕获，比平均池化更具判别力。
    - fc_hidden_dim=64：
      选取依据：分类头隐藏维度，形成 400→64→1 的漏斗结构，逐层压缩特征
      并配合 Dropout 防止全连接层过拟合。
    """

    def __init__(self, vocab_size, embed_dim=200, hidden_dim=128, num_layers=2,
                 bidirectional=True, dropout=0.5, fc_hidden_dim=64,
                 pretrained_embed=None, freeze_embed=False):
        super().__init__()
        

        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        # --- 嵌入层 ---
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        if pretrained_embed is not None:
            self.embedding.weight.data.copy_(pretrained_embed)
            if freeze_embed:
                self.embedding.weight.requires_grad = False
                # 冻结嵌入：保留预训练语义，减少可训参数 → 降低过拟合风险
        self.embed_dropout = nn.Dropout(dropout)

        # --- BiLSTM ---
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0  # PyTorch 要求 num_layers>1 时有效
        )

        # --- 分类头：双层全连接 ---
        lstm_output_dim = hidden_dim * self.num_directions
        self.fc1 = nn.Linear(lstm_output_dim, fc_hidden_dim)
        self.fc_dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(fc_hidden_dim, 1)

        self._init_weights()

    def _init_weights(self):
        """
        初始化全连接层权重。
        【注意】LSTM层和Embedding层保留PyTorch默认初始化——
        LSTM默认使用基于hidden_size的uniform分布，适合门控结构；
        Embedding默认使用N(0,1)分布。
        仅对全连接分类头使用Xavier初始化 + 偏置置零。
        """
        for name, param in self.named_parameters():
            # 仅初始化全连接层（名称含 fc 的层）
            if "fc" in name:
                if "weight" in name and param.dim() > 1:
                    nn.init.xavier_uniform_(param)
                elif "bias" in name:
                    nn.init.zeros_(param)

    def forward(self, x):
        """
        全局模型结构
        前向传播。
        参数:
            x: (batch_size, seq_len) 索引序列

        返回:
            logits: (batch_size, 1) 最终分类 logits（未经 sigmoid）
            all_hidden: (batch_size, seq_len, lstm_output_dim) 全部时间步隐藏状态
                        供 Logit Lens 探针使用

        张量形状变换流程:
            x: (B, L)
            → embed: (B, L, E)            # Embedding 查表
            → lstm_out: (B, L, H*D)       # BiLSTM 输出所有时间步
            → pooled: (B, H*D)            # 全局最大池化
            → fc_out: (B, 1)              # 双层全连接 → logits
            all_hidden: (B, L, H*D)       # 时序隐藏状态（不做池化）
        """
        B, L = x.shape

        # Step 1: 嵌入 + Dropout
        embed = self.embedding(x)                     # (B, L, E=200)
        embed = self.embed_dropout(embed)             # (B, L, 200)

        # Step 2: BiLSTM
        lstm_out, _ = self.lstm(embed)                # (B, L, H*D=256)
        # lstm_out 包含所有时间步的输出，供 Logit Lens 分析每一步的隐状态

        # Step 3: 全局最大池化 → 用于最终分类
        pooled = torch.max(lstm_out, dim=1).values    # (B, 256)

        # Step 4: 双层全连接分类头
        fc1_out = F.relu(self.fc1(pooled))            # (B, 64)
        fc1_out = self.fc_dropout(fc1_out)            # (B, 64)
        logits = self.fc2(fc1_out)                    # (B, 1)

        return logits, lstm_out                       # (B,1), (B,L,256)

    def forward_posthoc_intervene(self, x, intervene_steps=None,
                                   intervene_mode="ablate", intervene_strength=0.0):
        """
        事后特征干预 —— 先完整前向传播，再修改目标步隐藏状态，最后分类。

        【设计原因】BiLSTM 的反向层需要未来上下文才能正确计算隐状态。
        如果逐时间步传入单个 token（forward_stepwise），反向层只能看到
        当前 1 个 token，完全没有未来信息，导致逐步推理结果与一次性全序列
        推理结果不一致——即使在无干预的情况下也是如此。

        事后干预策略完美解决了这个问题：
        1. 先完整跑 BiLSTM → all_hidden 包含完整双向上下文
        2. 在 all_hidden 上修改目标步的特征（消融/增强）
        3. 重新走分类头（池化 + 全连接）得到干预后预测

        由于全局最大池化会选取每个维度在全部时间步上的最大值，消融掉
        某步的特征后，池化层会"看向"其他时间步——这自然模拟了"移除该步
        信息后模型依赖什么做决策"的因果问题。

        适用场景：回答"第 t 步的最终表示对分类头决策的贡献有多大？"
        ——这正是 Logit Lens 因果干预的核心目的。

        参数:
            x: (B, L) 输入索引
            intervene_steps: set/list 干预时间步集合，None 表示不干预
            intervene_mode: "ablate" | "amplify"
            intervene_strength: float。
                ablate 时直接乘以此值（0.0 = 完全置零，0.5 = 减半）
                amplify 时乘以 (1 + strength)（1.0 = 翻倍）

        返回:
            logits: (B, 1) 干预后分类 logits
            intervened_hidden: (B, L, H*D) 干预后全部时间步隐藏状态
        """
        if intervene_steps is None:
            intervene_steps = set()
        elif not isinstance(intervene_steps, set):
            intervene_steps = set(intervene_steps)

        # ── 1. 完整 BiLSTM 前向传播（双向上下文完整）──
        _, all_hidden = self.forward(x)                    # (B, L, H*D)
        if not intervene_steps:
            # 无干预 → 直接计算分类结果返回
            pooled = torch.max(all_hidden, dim=1).values
            fc1_out = F.relu(self.fc1(pooled))
            fc1_out = self.fc_dropout(fc1_out)
            logits = self.fc2(fc1_out)
            return logits, all_hidden

        # ── 2. 复制隐藏状态，在目标步上施加干预 ──
        intervened_hidden = all_hidden.clone()
        if intervene_mode == "ablate":
            factor = intervene_strength
        elif intervene_mode == "amplify":
            factor = 1.0 + intervene_strength
        else:
            raise ValueError(f"未知干预模式: {intervene_mode}")
        L = intervened_hidden.shape[1]
        for t in intervene_steps:
            if 0 <= t < L:
                intervened_hidden[:, t, :] = intervened_hidden[:, t, :] * factor

        # ── 3. 干预后的 hidden 重新走分类头 ──
        pooled = torch.max(intervened_hidden, dim=1).values  # (B, H*D)
        fc1_out = F.relu(self.fc1(pooled))                   # (B, 64)
        fc1_out = self.fc_dropout(fc1_out)                   # (B, 64)
        logits = self.fc2(fc1_out)                           # (B, 1)
        return logits, intervened_hidden

    # ══════════════════════════════════════════════════════════
    # 以下为旧版 forward_stepwise（已弃用，保留供参考）
    # ══════════════════════════════════════════════════════════
    # 问题：逐时间步处理时 BiLSTM 反向层无法访问未来上下文，
    # 导致 stepwise 输出与 full forward 输出不一致（即使无干预）。
    # 现由 forward_posthoc_intervene 替代，干预模块中不再调用此方法。

    def forward_stepwise(self, x, intervene_steps=None, intervene_mode="ablate", intervene_strength=0.0):
        """
        [已弃用] 逐时间步LSTM前向传播。

        ⚠ 此方法存在固有缺陷：双向 LSTM 逐时间步处理时，反向层仅能
        看到当前 token，无法获取未来上下文，导致与标准 forward 输出不一致。
        请使用 forward_posthoc_intervene() 进行因果干预实验。

        保留此方法仅用于代码完整性/对比实验，不在 Web 演示中使用。
        """
        if intervene_steps is None:
            intervene_steps = set()
        elif not isinstance(intervene_steps, set):
            intervene_steps = set(intervene_steps)

        B, L = x.shape
        embed = self.embedding(x)
        embed = self.embed_dropout(embed)
        D = self.num_directions
        h = torch.zeros(self.num_layers * D, B, self.hidden_dim, device=x.device)
        c = torch.zeros(self.num_layers * D, B, self.hidden_dim, device=x.device)
        outputs = []
        for t in range(L):
            inp = embed[:, t:t+1, :]
            lstm_out, (h, c) = self.lstm(inp, (h, c))
            if t in intervene_steps:
                if intervene_mode == "ablate":
                    h = h * intervene_strength
                    c = c * intervene_strength
                elif intervene_mode == "amplify":
                    h = h * (1.0 + intervene_strength)
                    c = c * (1.0 + intervene_strength)
            outputs.append(lstm_out[:, 0, :])
        all_hidden = torch.stack(outputs, dim=1)
        pooled = torch.max(all_hidden, dim=1).values
        fc1_out = F.relu(self.fc1(pooled))
        fc1_out = self.fc_dropout(fc1_out)
        logits = self.fc2(fc1_out)
        return logits, all_hidden


# ──────────────────────────────────────────────
# 工厂函数
# ──────────────────────────────────────────────

def create_model(vocab_size, embed_dim=200, hidden_dim=128, num_layers=2,
                 bidirectional=True, dropout=0.5, fc_hidden_dim=64,
                 pretrained_embed=None, freeze_embed=False):
    """创建 BiLSTM 模型实例的工厂函数。"""
    model = BiLSTMSentiment(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        bidirectional=bidirectional,
        dropout=dropout,
        fc_hidden_dim=fc_hidden_dim,
        pretrained_embed=pretrained_embed,
        freeze_embed=freeze_embed,
    )
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[模型] BiLSTM 创建完成，总参数 {total_params:,}，可训练参数 {trainable_params:,}")
    return model
