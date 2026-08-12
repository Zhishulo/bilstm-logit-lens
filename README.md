# BiLSTM Logit Lens

**可解释性情感分析系统 | Interpretable Sentiment Analysis with Logit Lens**

基于 2 层双向 LSTM（BiLSTM）的电影评论情感分类模型，结合 **Logit Lens** 技术，可视化"模型在逐词阅读输入时如何逐步形成判断"的完整推理过程，并提供因果干预实验来验证关键语义维度的影响。

A 2-layer BiLSTM sentiment classifier for movie reviews, combined with the **Logit Lens** technique to visualize how the model reaches its decision token-by-token, plus causal intervention experiments to probe which hidden dimensions drive the prediction.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-1.9%2B-orange)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 核心功能 | Features

- **Logit Lens 时序探针**：复用模型分类头，将每个时间步的隐藏状态映射为分类置信度，绘制逐词推理轨迹
- **决策定型点检测**：自动定位模型置信度首次稳定越过阈值的"决策定型点"
- **因果干预实验**：维度消融（置零）与定向增强（缩放）两种干预方式，验证语义维度与预测的因果关系
- **Web 交互式可视化**：Flask + ECharts 提供浏览器端交互界面，支持自定义文本、参数与干预
- **一键实验**：`run_experiments.py` 自动完成数据加载、训练、评估与全部图表生成

## 目录结构 | Project Structure

```
├── app_flask.py              # Flask 后端服务（4 个核心 API）
├── run_experiments.py        # 一键实验入口：训练 + 评估 + 图表
├── requirements.txt          # 依赖清单
├── scripts/
│   └── download_data.py      # IMDB 数据集下载脚本
├── src/
│   ├── dataset.py            # 数据加载、预处理、词汇表、DataLoader
│   ├── model.py              # 2 层 BiLSTM 情感分类模型
│   ├── train.py              # 训练 + 评估 + 早停 + 模型保存
│   ├── probe.py              # Logit Lens 探针：时序隐藏态 + 置信度映射
│   ├── intervention.py       # 因果干预：维度消融 + 定向增强
│   └── utils.py              # 文本处理、决策检测、可视化工具
├── templates/
│   └── index.html            # 前端交互页面（ECharts）
├── static/
│   └── echarts.min.js        # ECharts 本地托管
└── data/                     # （下载后）IMDB 数据集 + word2idx.json
```

## 快速开始 | Quick Start

### 1. 环境安装 | Install dependencies

```bash
pip install -r requirements.txt
```

> 若需 GPU 加速，请安装 CUDA 版 PyTorch：`pip install torch --index-url https://download.pytorch.org/whl/cu124`

### 2. 下载数据集 | Download the dataset

本项目使用 [IMDB Large Movie Review Dataset v1.0](https://ai.stanford.edu/~amaas/data/sentiment/)（25k 训练 + 25k 测试影评，二分类情感标注）：

```bash
python scripts/download_data.py
```

数据集约 80MB，将自动下载并解压至 `data/aclImdb/`。

### 3. 一键运行实验 | Run experiments

```bash
python run_experiments.py
```

该命令自动完成：数据加载 → 词汇表构建 → 模型训练 → 测试集评估 → 生成实验图表，全部产物输出到 `experiments_output/`。

### 4. 启动 Web 可视化 | Launch the web UI

```bash
python app_flask.py
```

浏览器访问 <http://127.0.0.1:5000> 即可交互式分析任意英文影评。

## API 概览 | API Reference

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/presets` | 预设样例句列表 |
| POST | `/api/analyze` | Logit Lens 完整分析（含时序置信度与决策定型点） |
| POST | `/api/intervene` | 因果干预实验（ablation / enhance） |
| POST | `/api/line_chart` | 仅返回折线图时序数据 |
| GET | `/api/status` | 系统与模型状态 |

## 实验结果 | Results

在 IMDB 测试集上，训练好的模型达到约 **85.96% 准确率**。`experiments_output/` 中包含：

- `training_curves.png`：训练/验证损失与准确率曲线
- `probe_trajectory_*.png`：典型样例的逐词推理轨迹
- `intervention_*.png`：消融/增强干预前后对比

## 致谢 | Acknowledgements

- Logit Lens 方法灵感来自 [nostalgebraist's Logit Lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens)
- [IMDB Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/)，Maas et al., ACL 2011

## 开源协议 | License

本项目基于 [MIT License](LICENSE) 开源。
