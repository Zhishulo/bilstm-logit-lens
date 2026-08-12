"""
一键实验主入口
全自动无交互执行：数据加载 → 模型训练 → 测试集评估 → 生成全部基线实验图表
"""

import os
import sys
import torch
import torch.nn as nn

# 将项目根目录加入路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils import (
    ensure_dir, save_json, load_json,
    plot_training_curves, plot_probe_trajectory, plot_intervention_comparison,
)
from src.dataset import (
    read_imdb_split, load_or_build_vocab, create_dataloaders,
    TRAIN_DIR, MAX_SEQ_LEN
)
from src.model import BiLSTMSentimentClassifier, load_glove_embeddings
from src.train import train_model, evaluate
from src.probe import logit_lens_probe
from src.intervention import run_intervention_experiment


def main():
    """一键实验主函数"""
    print("\n" + "=" * 60)
    print("  BiLSTM Logit Lens 可解释性实验 - 一键运行")
    print("=" * 60 + "\n")

    # 配置目录
    OUTPUT_DIR = 'experiments_output'
    CHECKPOINT_DIR = 'checkpoints'
    ensure_dir(OUTPUT_DIR)
    ensure_dir(CHECKPOINT_DIR)

    # 设备选择
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"[设备] GPU: {torch.cuda.get_device_name(0)}")
        print(f"[设备] 显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB\n")
    else:
        device = torch.device('cpu')
        print("[设备] 使用: CPU")
        print("=" * 60)
        print("[警告] 未检测到 CUDA，当前使用的是 PyTorch CPU 版本")
        print("[警告] 当前为 CPU 环境。如需 GPU 加速，请安装 CUDA 版 PyTorch：")
        print("        pip uninstall torch torchvision torchaudio -y")
        print("        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124")
        print("=" * 60 + "\n")

    # ==================== 第一步：数据加载 ====================
    print("=" * 50)
    print("  第一步：加载数据")
    print("=" * 50)

    train_texts, train_labels = read_imdb_split(TRAIN_DIR)
    word2idx = load_or_build_vocab(train_texts)
    vocab_size = len(word2idx)

    train_loader, val_loader, test_loader, word2idx, orig_test_data, split_test_data = \
        create_dataloaders(word2idx, batch_size=64)
    orig_test_texts, orig_test_labels = orig_test_data

    # ==================== 第二步：模型初始化 ====================
    print("\n" + "=" * 50)
    print("  第二步：初始化模型")
    print("=" * 50)

    # 尝试加载GloVe
    glove_path = None
    for p in [os.path.join('data', 'glove.6B.300d.txt'), os.path.join('data', 'glove.6B.100d.txt')]:
        if os.path.exists(p):
            glove_path = p
            break

    pretrained = None
    if glove_path:
        pretrained = load_glove_embeddings(glove_path, word2idx, embedding_dim=300)

    model = BiLSTMSentimentClassifier(
        vocab_size=vocab_size, embedding_dim=300, hidden_dim=256,
        num_layers=2, num_classes=2, dropout=0.5,
        pretrained_embeddings=pretrained, freeze_embeddings=False,
    )

    checkpoint_path = os.path.join(CHECKPOINT_DIR, 'best_model.pt')
    if os.path.exists(checkpoint_path):
        print(f"\n[检查点] 发现已有模型权重: {checkpoint_path}")
        print("[检查点] 跳过训练，直接评估")
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        model = model.to(device)
        model.eval()
    else:
        # ==================== 第三步：训练 ====================
        print("\n" + "=" * 50)
        print("  第三步：训练模型")
        print("=" * 50)
        model, history = train_model(
            model=model, train_loader=train_loader, val_loader=val_loader,
            epochs=20, lr=0.001, patience=3, device=device,
            save_dir=CHECKPOINT_DIR, output_dir=OUTPUT_DIR,
        )

    # ==================== 第四步：测试集评估 ====================
    print("\n" + "=" * 50)
    print("  第四步：测试集评估")
    print("=" * 50)

    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"\n测试集 -> Loss: {test_loss:.4f} | Accuracy: {test_acc:.4f}")

    test_result = {
        'test_loss': round(test_loss, 6),
        'test_accuracy': round(test_acc, 6),
    }
    save_json(test_result, os.path.join(OUTPUT_DIR, 'test_results.json'))

    # ==================== 第五步：生成实验图表 ====================
    print("\n" + "=" * 50)
    print("  第五步：生成实验图表")
    print("=" * 50)

    model.eval()
    model = model.to(device)

    # ---- 图表1：训练曲线 ----
    history_path = os.path.join(OUTPUT_DIR, 'training_history.json')
    if os.path.exists(history_path):
        history = load_json(history_path)
        plot_training_curves(history, os.path.join(OUTPUT_DIR, 'training_curves.png'))

    # ---- 图表2：典型样例推理轨迹 ----
    sample_indices = [0, 10, 50, 100, 200]
    sample_texts = []
    for idx in sample_indices:
        if idx < len(orig_test_texts):
            sample_texts.append((orig_test_texts[idx], orig_test_labels[idx], f'orig_test_{idx}'))

    for i, (text, label, name) in enumerate(sample_texts):
        try:
            result = logit_lens_probe(
                model, text, word2idx, max_len=MAX_SEQ_LEN, device=device
            )
            plot_probe_trajectory(
                tokens=result['tokens'],
                pos_probs=result['timestep_probs']['positive'],
                decision_step=result['decision_point']['step'],
                decision_type=result['decision_point']['type'],
                save_path=os.path.join(OUTPUT_DIR, f'probe_trajectory_{name}.png')
            )
            save_json(result, os.path.join(OUTPUT_DIR, f'probe_data_{name}.json'))
        except Exception as e:
            print(f"[警告] 样例 {name} 分析失败: {e}")

    # ---- 图表3：干预实验对比图 ----
    if len(sample_texts) > 0:
        sample_text = sample_texts[0][0]
        # 消融实验
        try:
            ablation = run_intervention_experiment(
                model, sample_text, word2idx,
                intervention_type='ablation', dim_indices=list(range(10)),
                max_len=MAX_SEQ_LEN, device=device
            )
            plot_intervention_comparison(
                ablation['original']['timestep_pos_probs'],
                ablation['intervened']['timestep_pos_probs'],
                ablation['tokens'],
                os.path.join(OUTPUT_DIR, 'intervention_ablation.png')
            )
            save_json(ablation, os.path.join(OUTPUT_DIR, 'intervention_ablation.json'))
        except Exception as e:
            print(f"[警告] 消融实验失败: {e}")

        # 增强实验
        try:
            enhance = run_intervention_experiment(
                model, sample_text, word2idx,
                intervention_type='enhance', dim_indices=list(range(10)),
                strength=2.0, max_len=MAX_SEQ_LEN, device=device
            )
            plot_intervention_comparison(
                enhance['original']['timestep_pos_probs'],
                enhance['intervened']['timestep_pos_probs'],
                enhance['tokens'],
                os.path.join(OUTPUT_DIR, 'intervention_enhance.png')
            )
            save_json(enhance, os.path.join(OUTPUT_DIR, 'intervention_enhance.json'))
        except Exception as e:
            print(f"[警告] 增强实验失败: {e}")

    # ==================== 完成 ====================
    print("\n" + "=" * 60)
    print("  实验完成！所有结果已保存至 experiments_output/ 目录")
    print("=" * 60)
    print("\n生成的文件：")
    for f in os.listdir(OUTPUT_DIR):
        print(f"  - experiments_output/{f}")
    print(f"\n模型权重: checkpoints/best_model.pt\n")


if __name__ == '__main__':
    main()
