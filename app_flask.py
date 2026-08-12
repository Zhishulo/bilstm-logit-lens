"""
app_flask.py —— Flask 后端服务
===============================
提供全部 API 接口，全局加载模型保障演示响应速度。

启动方式：python app_flask.py
服务地址：http://localhost:5000
演示入口：http://localhost:5000/ （Web 界面）
"""

import os
import sys
import re
import json
import time
import torch
import traceback
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS

# 将 src 加入模块搜索路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from dataset import text_to_indices
from model import create_model
from probe import full_logit_lens_analysis, format_probe_result
from intervention import intervention_analysis, scan_all_positions
from utils import get_device, clean_single


# ──────────────────────────────────────────────
# 应用初始化
# ──────────────────────────────────────────────
app = Flask(__name__, template_folder="templates")
CORS(app)  # 全局跨域

# 全局变量：服务启动时加载一次
MODEL = None
WORD2IDX = None
DEVICE = None
MODEL_LOADED = False  # 加载完成标记，防止并发重复加载


def _preclean_text(text: str) -> str:
    """
    文本预清洗：移除 HTML 标签、控制字符、不可打印字符。
    【设计原因】用户可能粘贴含 HTML/特殊字符的文本，提前清洗
    避免 tokenize 阶段出现空 token 或异常字符导致崩溃。
    """
    text = re.sub(r"<[^>]+>", " ", text)           # HTML 标签
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)  # 控制字符（保留\n\t）
    text = re.sub(r"\s+", " ", text).strip()        # 合并空白
    return text


# ──────────────────────────────────────────────
# 全局模型加载
# ──────────────────────────────────────────────

def load_global_model():
    """
    服务启动时全局加载模型。
    【设计原因】避免每次请求重复加载模型（~数百ms延迟），
    保障答辩现场演示的响应速度在 1 秒以内。
    """
    global MODEL, WORD2IDX, DEVICE, MODEL_LOADED

    DEVICE = get_device()
    print(f"[服务] 使用设备: {DEVICE}")

    # 加载词汇表
    w2i_path = os.path.join(os.path.dirname(__file__), "data", "word2idx.json")
    if not os.path.exists(w2i_path):
        raise FileNotFoundError(f"词汇表不存在: {w2i_path}，请先运行 run_experiments.py 训练模型")
    with open(w2i_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict) and "word2idx" in raw:
        WORD2IDX = raw["word2idx"]
        print(f"[服务] 检测到嵌套格式词表（vocab_size={raw.get('vocab_size')}）")
    else:
        WORD2IDX = raw
    print(f"[服务] 词汇表已加载，大小 {len(WORD2IDX)}")

    # 创建模型并加载权重
    MODEL = create_model(vocab_size=len(WORD2IDX))
    ckpt_path = os.path.join(os.path.dirname(__file__), "checkpoints", "bilstm_best.pt")
    if os.path.exists(ckpt_path):
        MODEL.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
        print(f"[服务] 已加载最佳模型权重: {ckpt_path}")
    else:
        print(f"[警告] 未找到最佳模型权重 {ckpt_path}，使用随机初始化权重")

    MODEL.to(DEVICE)
    MODEL.eval()
    MODEL_LOADED = True
    print("[服务] 模型已就绪，全局单例加载完成 ✓")


# ──────────────────────────────────────────────
# 预设例句
# ──────────────────────────────────────────────

PRESET_SAMPLES = [
    {
        "label": "positive",
        "text": "This movie was absolutely wonderful! The acting was superb and the story kept me engaged."
    },
    {
        "label": "negative",
        "text": "Terrible movie. A complete waste of time. The plot made no sense and the acting was wooden."
    },
    {
        "label": "转折",
        "text": "The movie started off great with stunning visuals, but the story fell apart in the second half and the ending was a huge disappointment."
    },
    {
        "label": "转折",
        "text": "At first I thought it would be boring and predictable, but the unexpected twist changed everything and made it one of the best films I have seen."
    },
    {
        "label": "positive",
        "text": "A heartfelt and beautifully crafted film. Every scene was emotionally resonant and the soundtrack was perfect."
    },
    {
        "label": "negative",
        "text": "I cannot believe how bad this was. The direction was aimless, the dialogue cringeworthy, and the special effects laughable."
    },
    {
        "label": "易混淆",
        "text": "The acting was good but the script needed work. Some scenes were brilliant while others fell flat completely."
    },
]


# ══════════════════════════════════════════════
# API 路由
# ══════════════════════════════════════════════

@app.route("/")
def index():
    """返回演示主页面。"""
    return render_template("index.html")


@app.route("/static/<path:filename>")
def static_files(filename):
    """本地静态文件服务（ECharts等）。"""
    static_dir = os.path.join(os.path.dirname(__file__), "static")
    return send_from_directory(static_dir, filename)


@app.route("/api/presets", methods=["GET"])
def api_presets():
    """返回预设样例句列表。"""
    return jsonify({"presets": PRESET_SAMPLES})


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    """
    核心分析接口 —— 完整 Logit Lens 分析（稳定性强化版）。

    请求体:
        { "text": "英文评论文本" }

    返回:
        {
            "tokens": [...],           # 词元序列
            "step_probs": [...],       # 每步正面概率
            "decision_point": int|null,# 决策定型点
            "decision_word": str|null, # 定型词汇
            "final_logits": float,     # 最终 logits
            "final_pred": int,         # 0/1
            "final_prob": float,       # 最终概率
            "final_label": str,        # "positive"|"negative"
            "oov_count": int,          # 未登录词数量
            "total_tokens": int,       # 有效词元总数
        }
    """
    t_start = time.time()
    try:
        # ── 1. 模型就绪检查 ──
        if not MODEL_LOADED or MODEL is None:
            return jsonify({"error": "模型尚未加载完成，请稍后重试", "code": "MODEL_NOT_READY"}), 503

        # ── 2. 请求体解析 ──
        try:
            data = request.get_json(force=True)
        except Exception:
            return jsonify({"error": "请求体格式错误，需要 JSON", "code": "INVALID_JSON"}), 400

        text = data.get("text", "").strip()
        if not text:
            return jsonify({"error": "文本不能为空", "code": "EMPTY_TEXT"}), 400
        if len(text) > 10000:
            return jsonify({"error": "文本过长（>10000字符）", "code": "TEXT_TOO_LONG"}), 400

        # ── 3. 文本预清洗（去除HTML/控制字符，防崩溃）──
        text = _preclean_text(text)
        if not text:
            return jsonify({"error": "文本清洗后为空（可能全是特殊字符）", "code": "EMPTY_AFTER_CLEAN"}), 400

        print(f"[分析] 收到请求，文本长度={len(text)}，预览={text[:60]}...")

        # ── 4. 文本转索引（独立异常捕获）──
        try:
            indices = text_to_indices(text, WORD2IDX)
        except Exception as e_idx:
            traceback.print_exc()
            return jsonify({"error": "文本预处理失败，请检查输入内容", "code": "PREPROCESS_ERROR"}), 400

        # ── 5. 张量创建 ──
        try:
            x = torch.tensor(indices, dtype=torch.long).to(DEVICE)
        except Exception as e_tensor:
            traceback.print_exc()
            return jsonify({"error": "张量创建失败", "code": "TENSOR_ERROR"}), 500

        # ── 6. 模型推理（独立 try + no_grad）──
        try:
            with torch.no_grad():
                result = full_logit_lens_analysis(MODEL, x, WORD2IDX)
        except Exception as e_infer:
            traceback.print_exc()
            return jsonify({"error": "模型推理失败，请重试", "code": "INFERENCE_ERROR"}), 500

        # ── 7. 格式化返回 ──
        formatted = format_probe_result(result)

        elapsed = (time.time() - t_start) * 1000
        print(f"[分析] 成功，耗时={elapsed:.0f}ms，token数={formatted.get('total_tokens')}，"
              f"OOV={formatted.get('oov_count')}，预测={formatted['final_label']}")

        return jsonify(formatted)

    except Exception as e:
        elapsed = (time.time() - t_start) * 1000
        print(f"[分析] 未预期异常 耗时={elapsed:.0f}ms: {type(e).__name__}: {e}")
        traceback.print_exc()
        return jsonify({"error": "分析失败，请重试", "code": "UNKNOWN_ERROR"}), 500


@app.route("/api/intervene", methods=["POST"])
def api_intervene():
    """
    因果干预接口（v3 事后特征干预）—— 返回原始与干预后的完整时序轨迹。

    干预原理：
    1. 先完整跑 BiLSTM → all_hidden 含完整双向上下文
    2. 在 all_hidden 上修改目标步特征（消融/增强）
    3. 重新走分类头（池化+FC）→ 干预效果通过池化层传播

    请求体:
        {
            "text": "评论文本",
            "step_indices": [0, 1, 2],   # 干预的时间步
            "mode": "ablate"|"amplify",
            "strength": 0.0              # 强度
        }

    返回:
        {
            "original_pred": int,
            "original_prob": float,
            "intervened_pred": int,
            "intervened_prob": float,
            "prob_shift": float,
            "flipped": bool,
            "tokens": [...],
            "original_step_probs": [...],     # 原始全时序轨迹（双向上下文完整）
            "intervened_step_probs": [...],   # 干预后全时序轨迹
        }
    """
    try:
        data = request.get_json(force=True)
        text = data.get("text", "").strip()
        step_indices = data.get("step_indices", [])
        mode = data.get("mode", "ablate")
        strength = float(data.get("strength", 0.0))

        if not text:
            return jsonify({"error": "文本不能为空"}), 400
        if not isinstance(step_indices, list) or len(step_indices) == 0:
            return jsonify({"error": "step_indices 必须是非空列表"}), 400
        if mode not in ("ablate", "amplify"):
            return jsonify({"error": "mode 必须为 'ablate' 或 'amplify'"}), 400

        indices = text_to_indices(text, WORD2IDX)
        x = torch.tensor(indices, dtype=torch.long).to(DEVICE)

        result = intervention_analysis(
            MODEL, x, WORD2IDX,
            step_indices=step_indices,
            mode=mode,
            strength=strength,
        )
        return jsonify(result)

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"干预失败: {str(e)}"}), 500


@app.route("/api/scan_all_step", methods=["POST"])
def api_scan_all_step():
    """
    全局位置扫描接口（v3 优化版）—— 逐位置单步消融，计算 ΔP。

    优化：只需一次完整 BiLSTM 前向传播（而非每位置一次），
    大幅降低答辩现场演示的响应延迟。

    请求体:
        { "text": "英文评论文本" }

    返回:
        {
            "tokens": [...],
            "scan_results": [
                {"position": int, "token": str, "original_prob": float,
                 "intervened_prob": float, "prob_shift": float},
                ...
            ]
        }

    【设计原因】独立的扫描接口，不与 /api/analyze 和 /api/intervene
    共用数据流。前端「扫描全部位置」按钮仅更新柱状图，不影响折线图。
    """
    try:
        data = request.get_json(force=True)
        text = data.get("text", "").strip()
        if not text:
            return jsonify({"error": "文本不能为空"}), 400
        if len(text) > 10000:
            return jsonify({"error": "文本过长（>10000字符）"}), 400

        indices = text_to_indices(text, WORD2IDX)
        x = torch.tensor(indices, dtype=torch.long).to(DEVICE)

        results = scan_all_positions(MODEL, x, WORD2IDX)

        # 构建 token 列表（与 analyze 返回格式一致）
        idx2word = {v: k for k, v in WORD2IDX.items()}
        pad_idx = WORD2IDX.get("<pad>", 0)
        tokens = []
        for idx in indices:
            if idx != pad_idx:
                tokens.append(idx2word.get(idx, "<unk>"))

        return jsonify({
            "tokens": tokens,
            "scan_results": results,
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"扫描失败: {str(e)}"}), 500


@app.route("/api/line_chart", methods=["POST"])
def api_line_chart():
    """
    增量折线图数据接口。
    支持传入多句文本，返回每句的时序轨迹，用于对比展示。
    """
    try:
        data = request.get_json(force=True)
        texts = data.get("texts", [])
        if not texts:
            return jsonify({"error": "texts 不能为空"}), 400
        if len(texts) > 5:
            return jsonify({"error": "最多支持5条文本对比"}), 400

        results = []
        for text in texts:
            indices = text_to_indices(text, WORD2IDX)
            x = torch.tensor(indices, dtype=torch.long).to(DEVICE)
            result = full_logit_lens_analysis(MODEL, x, WORD2IDX)
            results.append({
                "text_preview": text[:100],
                "tokens": result["tokens"],
                "step_probs": result["step_probs"],
                "final_label": result["final_label"],
            })

        return jsonify({"trajectories": results})

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"请求失败: {str(e)}"}), 500


# ──────────────────────────────────────────────
# 启动入口
# ──────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  BiLSTM + Logit Lens 情感分类可解释性演示服务")
    print("=" * 60)

    load_global_model()

    print("\n" + "=" * 60)
    print("  服务启动中...")
    print("  演示界面: http://localhost:5000/")
    print("  预设例句: http://localhost:5000/api/presets")
    print("  分析接口: POST http://localhost:5000/api/analyze")
    print("  干预接口: POST http://localhost:5000/api/intervene")
    print("  扫描接口: POST http://localhost:5000/api/scan_all_step")
    print("  " + "=" * 60)
    print("  现场演示操作指引：")
    print("  1. 打开浏览器访问 http://localhost:5000/")
    print("  2. 输入英文评论或点击预设例句")
    print("  3. 点击「分析」查看 Logit Lens 推理轨迹")
    print("  4. 在因果干预面板设置参数，执行干预对比")
    print("  5. Ctrl+C 停止服务")
    print("=" * 60 + "\n")

    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
