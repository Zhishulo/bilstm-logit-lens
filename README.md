# BiLSTM Logit Lens

**可解释性情感分析系统 | Interpretable Sentiment Analysis with Logit Lens**

基于 2 层双向 LSTM（BiLSTM）的电影评论情感分类模型，结合 **Logit Lens** 技术可视化"模型逐词阅读输入、逐步形成判断"的完整推理过程，并通过 **v3 事后特征干预**（Post-hoc Feature Intervention）与全局位置扫描验证中间状态的因果作用。

A 2-layer BiLSTM sentiment classifier for movie reviews, using **Logit Lens** to visualize token-by-token reasoning, plus **v3 post-hoc feature interventions** and a global position scan to verify which hidden states actually drive the prediction.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-1.12%2B-orange)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 核心功能 | Features

- **Logit Lens 时序探针**：复用模型分类头，将每个时间步的隐藏状态映射为分类置信度，绘制逐词推理轨迹并自动标注决策定型点
- **v3 事后特征干预**：先完整跑 BiLSTM 获取含双向上下文的 `all_hidden`，再修改目标步特征后重走分类头——解决逐时间步传播中反向层缺失未来上下文的问题
- **全局位置扫描**：一次 BiLSTM 前向 + O(n) 分类头，逐位置消融并计算概率偏移 ΔP 柱状图
- **过拟合/欠拟合对照实验**：通过 Dropout、L2 权重衰减、早停三种正则手段，以及两组对照实验直观展示训练曲线"背离/平坦"的典型特征
- **Web 三图交互**：Flask + 本地 ECharts，主轨迹折线图、干预双线对比图、ΔP 柱状图可折叠展开、一键重置
- **一键实验**：`run_experiments.py` 自动完成数据加载、训练、评估与全部图表生成

## 目录结构 | Project Structure

```
├── app_flask.py                  # Flask 后端服务（5 个核心 API）
├── run_experiments.py            # 一键实验：训练 + 评估 + 图表
├── run_overfit_underfit.py       # 过拟合 vs 欠拟合对照实验
├── regenerate_intervention.py    # 基于 Logit Lens 的精准消融对比图
├── verify_intervention_data.py   # 干预数据真实性核验脚本
├── requirements.txt              # 依赖清单
├── scripts/
│   └── download_data.py          # IMDB 数据集下载脚本
├── src/
│   ├── dataset.py                # 数据加载、预处理、词表、DataLoader
│   ├── model.py                  # 2 层 BiLSTM + 事后特征干预前向
│   ├── train.py                  # 训练/评估/早停/过拟合解决方案
│   ├── probe.py                  # Logit Lens 探针：时序置信度 + 决策定型点
│   ├── intervention.py           # 因果干预（v3 事后特征干预）+ 全局扫描
│   └── utils.py                  # 工具函数：可视化、文本处理
├── docs/
│   ├── 答辩PPT大纲.md            # 演示文稿结构与讲稿要点
│   ├── 答辩核心问答.md           # 高频问题与应答思路
│   └── 实验报告模板.md           # 完整实验报告框架（含真实运行数据）
├── templates/
│   └── index.html                # 前端三图交互页面（ECharts）
├── static/
│   └── echarts.min.js            # ECharts 本地托管（零 CDN 依赖）
└── data/                         # （下载后）IMDB 数据集 + word2idx.json
```

## 快速开始 | Quick Start

### 1. 环境安装 | Install dependencies

```bash
pip install -r requirements.txt
```

> 若需 GPU 加速，请安装 CUDA 版 PyTorch：`pip install torch --index-url https://download.pytorch.org/whl/cu124`

### 2. 下载数据集 | Download the dataset

本项目使用 [IMDB Large Movie Review Dataset v1.0](https://ai.stanford.edu/~amaas/data/sentiment/)（50k 条英文影评，二分类情感标注）：

```bash
python scripts/download_data.py
```

数据集约 80MB，将自动下载并解压至 `data/aclImdb/`。

### 3. 一键运行实验 | Run experiments

```bash
python run_experiments.py
```

自动完成：数据加载 → 词表构建 → BiLSTM 训练（含早停）→ 测试集评估 → 生成全部图表，产物输出到 `checkpoints/` 与 `experiments_output/`。

### 4. 过拟合/欠拟合对照实验 | Overfitting vs underfitting

```bash
python run_overfit_underfit.py
```

两组对照实验均禁用早停并跑满全部 epoch，直观展示训练曲线背离（过拟合）与平坦停滞（欠拟合）的典型特征。

### 5. 启动 Web 可视化 | Launch the web UI

```bash
python app_flask.py
```

浏览器访问 <http://localhost:5000>，界面提供三大功能：Logit Lens 逐词推理轨迹、因果干预双线对比、全局位置消融 ΔP 柱状图。

## API 概览 | API Reference

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/presets` | 预设样例句列表 |
| POST | `/api/analyze` | Logit Lens 完整分析（时序置信度、决策定型点、OOV 统计） |
| POST | `/api/intervene` | 因果干预（ablate / amplify，返回原始与干预后双轨迹） |
| POST | `/api/scan_all_step` | 全局逐位消融扫描，返回每位置 ΔP |
| POST | `/api/line_chart` | 多样例轨迹对比（最多 5 条） |

## 实验结果 | Results

在 IMDB 测试集（5k 条）上，训练好的模型达到约 **89.06% 准确率**（最佳验证准确率 90.40%，第 7 轮，早停于第 15 轮）。详细数据与逐词分析见 [docs/实验报告模板.md](docs/实验报告模板.md)。

`experiments_output/` 中包含：

- `training_curves.png`：训练/验证损失与准确率曲线
- `logit_lens_sample_*.png`：典型样例（强正/强负/转折句）的逐词推理轨迹
- `intervention_comparison*.png`：消融/增强干预前后对比
- `overfitting_curves.png` / `underfitting_curves.png`：过拟合与欠拟合对照曲线

## 致谢 | Acknowledgements

- Logit Lens 方法灵感来自 [nostalgebraist's Logit Lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens)
- [IMDB Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/)，Maas et al., ACL 2011
- [GloVe: Global Vectors for Word Representation](https://nlp.stanford.edu/projects/glove/)，Pennington et al., EMNLP 2014

## 开源协议 | License

本项目基于 [MIT License](LICENSE) 开源。
