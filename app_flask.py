"""
Flask后端服务
提供4个核心API接口：预置样例、Logit Lens分析、因果干预、增量折线图数据
服务启动时全局加载一次模型，禁止每次请求重复加载
"""

import os
import sys
import json
import traceback
import torch
import numpy as np
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS

# 将项目根目录加入路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils import clean_text, tokenize, load_json, ensure_dir
from src.model import BiLSTMSentimentClassifier
from src.probe import logit_lens_probe, format_probe_for_line_chart
from src.intervention import run_intervention_experiment

# ==================== Flask应用初始化 ====================

app = Flask(__name__)
CORS(app)  # 全局开启跨域

# 全局模型变量，启动时加载一次
GLOBAL_MODEL = None
GLOBAL_WORD2IDX = None
GLOBAL_DEVICE = None
GLOBAL_CONFIG = {
    'max_seq_len': 500,
    'embedding_dim': 300,
    'hidden_dim': 256,
    'num_layers': 2,
    'num_classes': 2,
}


# ==================== 辅助函数 ====================

def check_gpu_status():
    """检测GPU状态并返回提示信息"""
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        print(f"[GPU] 检测到: {gpu_name}")
        print(f"[GPU] 显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        return True
    else:
        print("[警告] torch.cuda.is_available() = False")
        print("[警告] 你当前安装的是 PyTorch CPU 版本，无法使用 GPU 加速")
        print("[警告] 请执行以下命令安装 CUDA 版 PyTorch：")
        print("        pip uninstall torch torchvision torchaudio -y")
        print("        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124")
        return False


def load_model_once():
    """启动时全局加载模型和词汇表"""
    global GLOBAL_MODEL, GLOBAL_WORD2IDX, GLOBAL_DEVICE

    # 检测GPU状态
    has_gpu = check_gpu_status()

    # 确定设备
    GLOBAL_DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[服务] 使用设备: {GLOBAL_DEVICE}")

    # 加载词汇表
    word2idx_path = os.path.join('data', 'word2idx.json')
    if not os.path.exists(word2idx_path):
        raise FileNotFoundError(f"词汇表文件不存在: {word2idx_path}")
    word2idx_data = load_json(word2idx_path)
    GLOBAL_WORD2IDX = word2idx_data['word2idx'] if 'word2idx' in word2idx_data else word2idx_data
    print(f"[服务] 词汇表已加载，词数: {len(GLOBAL_WORD2IDX)}")

    # 初始化模型
    vocab_size = len(GLOBAL_WORD2IDX)
    GLOBAL_MODEL = BiLSTMSentimentClassifier(
        vocab_size=vocab_size,
        embedding_dim=GLOBAL_CONFIG['embedding_dim'],
        hidden_dim=GLOBAL_CONFIG['hidden_dim'],
        num_layers=GLOBAL_CONFIG['num_layers'],
        num_classes=GLOBAL_CONFIG['num_classes'],
        dropout=0.5,
    )

    # 加载训练好的权重
    checkpoint_path = os.path.join('checkpoints', 'best_model.pt')
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=GLOBAL_DEVICE)
        GLOBAL_MODEL.load_state_dict(checkpoint)
        # 获取权重文件大小和时间戳用于日志
        file_size_mb = os.path.getsize(checkpoint_path) / (1024 * 1024)
        import time
        mtime = time.strftime('%Y-%m-%d %H:%M:%S',
                              time.localtime(os.path.getmtime(checkpoint_path)))
        print(f"[服务] 模型权重已加载: {checkpoint_path}")
        print(f"[服务] 权重文件大小: {file_size_mb:.1f} MB | 更新时间: {mtime}")
    else:
        print("[服务] 未找到预训练权重，使用随机初始化模型")

    GLOBAL_MODEL = GLOBAL_MODEL.to(GLOBAL_DEVICE)
    GLOBAL_MODEL.eval()

    # 验证模型参数数量
    total_params = sum(p.numel() for p in GLOBAL_MODEL.parameters())
    trainable_params = sum(p.numel() for p in GLOBAL_MODEL.parameters() if p.requires_grad)
    print(f"[服务] 模型参数: 总计 {total_params:,} | 可训练 {trainable_params:,}")

    # 尝试验证实验输出数据一致性
    test_results_path = os.path.join('experiments_output', 'test_results.json')
    if os.path.exists(test_results_path):
        test_data = load_json(test_results_path)
        print(f"[服务] 实验数据已同步: 测试准确率 = {test_data.get('test_accuracy', 'N/A')}")
    else:
        print("[服务] 未找到实验测试结果文件，请先运行 run_experiments.py")

    print("[服务] 模型初始化完成")


def get_presets():
    """返回预设样例列表"""
    presets = [
        {
            'id': 1,
            'category': 'positive',
            'label': '正面影评',
            'text': 'This movie was absolutely fantastic. The acting was superb and the story kept me engaged from start to finish. I highly recommend it to everyone.',
        },
        {
            'id': 2,
            'category': 'negative',
            'label': '负面影评',
            'text': 'This film was a complete waste of time. The plot made no sense and the acting was terrible. I would not recommend it to anyone.',
        },
        {
            'id': 3,
            'category': 'mixed',
            'label': '转折句（先扬后抑）',
            'text': 'The movie started off strong with great cinematography and interesting characters. However, the second half completely fell apart with a nonsensical plot and disappointing ending.',
        },
        {
            'id': 4,
            'category': 'mixed',
            'label': '转折句（先抑后扬）',
            'text': 'The beginning was slow and boring, and I almost walked out of the theater. But as the story unfolded, it became one of the most touching and well-crafted films I have ever seen.',
        },
        {
            'id': 5,
            'category': 'positive',
            'label': '简短好评',
            'text': 'Great movie, loved every minute of it.',
        },
        {
            'id': 6,
            'category': 'negative',
            'label': '简短差评',
            'text': 'Terrible film, do not watch this garbage.',
        },
    ]
    return presets


# ==================== API接口 ====================

@app.route('/')
def index():
    """前端页面入口"""
    return render_template('index.html')


@app.route('/api/presets', methods=['GET'])
def api_presets():
    """
    GET /api/presets
    返回预设样例句列表
    """
    try:
        presets = get_presets()
        return jsonify({'success': True, 'data': presets})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/analyze', methods=['POST'])
def api_analyze():
    """
    POST /api/analyze
    核心分析接口：输入句子返回完整Logit Lens结果
    请求参数：
        - text: 输入的影评文本（必填）
        - threshold: 决策阈值（可选，默认0.8）
        - consecutive_steps: 连续稳定步数（可选，默认3）
    返回：完整时序推理分析结果
    """
    try:
        if GLOBAL_MODEL is None:
            return jsonify({'success': False, 'error': '模型尚未加载'}), 500

        data = request.get_json(force=True)
        if not data or 'text' not in data:
            return jsonify({'success': False, 'error': '缺少必要参数: text'}), 400

        text = data['text'].strip()
        if not text:
            return jsonify({'success': False, 'error': '文本不能为空'}), 400

        # 用户可选参数
        threshold = float(data.get('threshold', 0.8))
        consecutive_steps = int(data.get('consecutive_steps', 3))

        # 参数校验
        if not (0.5 < threshold <= 1.0):
            threshold = 0.8
        if consecutive_steps < 1:
            consecutive_steps = 3

        # 运行Logit Lens探针
        result = logit_lens_probe(
            model=GLOBAL_MODEL,
            text=text,
            word2idx=GLOBAL_WORD2IDX,
            max_len=GLOBAL_CONFIG['max_seq_len'],
            device=GLOBAL_DEVICE,
            decision_threshold=threshold,
            consecutive_steps=consecutive_steps,
        )

        # 附带折线图格式数据
        line_chart_data = format_probe_for_line_chart(result)

        return jsonify({
            'success': True,
            'data': result,
            'line_chart': line_chart_data,
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False, 'error': f'分析失败: {str(e)}'}), 500


@app.route('/api/intervene', methods=['POST'])
def api_intervene():
    """
    POST /api/intervene
    因果干预接口：接收干预类型和参数，返回干预前后预测对比
    请求参数：
        - text: 输入文本（必填）
        - intervention_type: 'ablation' 或 'enhance'（必填）
        - dim_indices: 目标维度索引列表（必填）
        - timesteps: 目标时间步列表（可选，默认全部）
        - strength: 增强强度（可选，仅enhance模式，默认1.5）
    返回：干预前后对比结果
    """
    try:
        if GLOBAL_MODEL is None:
            return jsonify({'success': False, 'error': '模型尚未加载'}), 500

        data = request.get_json(force=True)
        if not data or 'text' not in data:
            return jsonify({'success': False, 'error': '缺少必要参数: text'}), 400
        if 'intervention_type' not in data:
            return jsonify({'success': False, 'error': '缺少必要参数: intervention_type'}), 400
        if 'dim_indices' not in data:
            return jsonify({'success': False, 'error': '缺少必要参数: dim_indices'}), 400

        text = data['text'].strip()
        intervention_type = data['intervention_type']
        dim_indices = [int(d) for d in data['dim_indices']]
        timesteps = data.get('timesteps', None)
        if timesteps is not None:
            timesteps = [int(t) for t in timesteps]
        strength = float(data.get('strength', 1.5))

        if intervention_type not in ('ablation', 'enhance'):
            return jsonify({'success': False, 'error': '干预类型仅支持 ablation 或 enhance'}), 400

        # 运行干预实验
        result = run_intervention_experiment(
            model=GLOBAL_MODEL,
            text=text,
            word2idx=GLOBAL_WORD2IDX,
            intervention_type=intervention_type,
            dim_indices=dim_indices,
            timesteps=timesteps,
            strength=strength,
            max_len=GLOBAL_CONFIG['max_seq_len'],
            device=GLOBAL_DEVICE,
        )

        return jsonify({
            'success': True,
            'data': result,
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False, 'error': f'干预实验失败: {str(e)}'}), 500


@app.route('/api/line_chart', methods=['POST'])
def api_line_chart():
    """
    POST /api/line_chart
    增量折线图数据接口，仅返回时序数据无需重跑完整分析
    请求参数：
        - text: 输入文本（必填）
    返回：折线图格式的时序数据
    """
    try:
        if GLOBAL_MODEL is None:
            return jsonify({'success': False, 'error': '模型尚未加载'}), 500

        data = request.get_json(force=True)
        if not data or 'text' not in data:
            return jsonify({'success': False, 'error': '缺少必要参数: text'}), 400

        text = data['text'].strip()
        if not text:
            return jsonify({'success': False, 'error': '文本不能为空'}), 400

        # 运行探针获取数据
        result = logit_lens_probe(
            model=GLOBAL_MODEL,
            text=text,
            word2idx=GLOBAL_WORD2IDX,
            max_len=GLOBAL_CONFIG['max_seq_len'],
            device=GLOBAL_DEVICE,
        )
        line_chart_data = format_probe_for_line_chart(result)

        return jsonify({
            'success': True,
            'data': line_chart_data,
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False, 'error': f'获取折线图数据失败: {str(e)}'}), 500


@app.route('/api/status', methods=['GET'])
def api_status():
    """
    GET /api/status
    返回系统运行状态，包括模型信息、实验数据版本等
    """
    try:
        status = {
            'model_loaded': GLOBAL_MODEL is not None,
            'device': str(GLOBAL_DEVICE) if GLOBAL_DEVICE else 'unknown',
            'vocab_size': len(GLOBAL_WORD2IDX) if GLOBAL_WORD2IDX else 0,
        }

        if GLOBAL_MODEL:
            total_params = sum(p.numel() for p in GLOBAL_MODEL.parameters())
            status['model_params'] = total_params
            status['config'] = GLOBAL_CONFIG

        # 附带最新的实验数据
        test_results_path = os.path.join('experiments_output', 'test_results.json')
        if os.path.exists(test_results_path):
            status['experiment_data'] = load_json(test_results_path)

        history_path = os.path.join('experiments_output', 'training_history.json')
        if os.path.exists(history_path):
            hist = load_json(history_path)
            status['training_epochs'] = len(hist.get('train_loss', []))
            if hist.get('val_acc'):
                status['best_val_acc'] = max(hist['val_acc'])

        # 模型权重文件信息
        checkpoint_path = os.path.join('checkpoints', 'best_model.pt')
        if os.path.exists(checkpoint_path):
            import time
            status['checkpoint'] = {
                'exists': True,
                'size_mb': round(os.path.getsize(checkpoint_path) / (1024 * 1024), 2),
                'updated': time.strftime(
                    '%Y-%m-%d %H:%M:%S',
                    time.localtime(os.path.getmtime(checkpoint_path))
                ),
            }
        else:
            status['checkpoint'] = {'exists': False}

        return jsonify({'success': True, 'data': status})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.errorhandler(404)
def not_found(e):
    return jsonify({'success': False, 'error': '接口不存在'}), 404


@app.errorhandler(500)
def server_error(e):
    return jsonify({'success': False, 'error': '服务器内部错误'}), 500


# ==================== 启动入口 ====================

if __name__ == '__main__':
    print("\n" + "=" * 50)
    print("BiLSTM Logit Lens 可解释性可视化系统")
    print("=" * 50 + "\n")

    # 启动时加载模型
    load_model_once()

    print("\n" + "-" * 50)
    print("Flask服务启动中...")
    print("访问地址: http://127.0.0.1:5000")
    print("-" * 50 + "\n")

    app.run(host='127.0.0.1', port=5000, debug=False)
