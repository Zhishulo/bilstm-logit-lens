"""
regenerate_intervention.py —— 重新生成干预对比图
===============================================
改进策略：
1. 先用 Logit Lens 分析每条样例句，找到决策定型点和高置信度区间
2. 消融策略对比：
   - 消融「高置信度区间」（Logit Lens认为模型最依赖的词）
   - 消融「低置信度区间」（模型还没形成判断的早期词）
   - 消融「全部有效位置」（作为上界对照）
3. 使用同一样例句确保对比公平

预期规律：
- 消融高置信度区间 → ΔP 最大（这些词因果作用最强）
- 消融低置信度区间 → ΔP 最小（这些词对决策几乎无影响）
- 消融全部位置 → ΔP 最大（上界，通常导致预测翻转）
"""

import os, sys, json, torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 中文字体
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from dataset import text_to_indices, clean_text, tokenize
from model import create_model
from probe import full_logit_lens_analysis
from intervention import intervention_analysis, scan_all_positions
from utils import get_device, ensure_dir

# 预设样例句（与 app_flask.py 一致，含多种类型）
SAMPLES = [
    ("Strong Positive", "This movie was absolutely wonderful! The acting was superb and the story kept me engaged from start to finish."),
    ("Strong Negative", "Terrible movie. A complete waste of time. The plot made no sense and the acting was wooden."),
    ("转折 (pos->neg)", "The movie started off great with stunning visuals, but the story fell apart in the second half and the ending was a huge disappointment."),
    ("转折 (neg->pos)", "At first I thought it would be boring and predictable, but the unexpected twist changed everything and made it one of the best films I have seen."),
    ("Mixed", "The acting was good but the script needed work. Some scenes were brilliant while others fell flat completely."),
]


def find_confidence_regions(probs, tokens):
    """
    基于 Logit Lens 轨迹，将位置分为高/低置信度区间。

    高置信度：|prob - 0.5| > 0.25（即 prob > 0.75 或 prob < 0.25）
    低置信度：|prob - 0.5| < 0.15（即 prob 在 0.35~0.65 之间）

    返回: (high_conf_steps, low_conf_steps)
    """
    high = []
    low = []
    for i, p in enumerate(probs):
        if abs(p - 0.5) > 0.25:
            high.append(i)
        elif abs(p - 0.5) < 0.15:
            low.append(i)
    return high, low


def plot_improved_intervention(sample_name, prob_orig, ablation_results, save_path):
    """
    改进版干预对比图：双面板展示。
    左：概率柱状图（原始 vs 各消融组）
    右：ΔP 偏移量（正=消融后概率上升，负=下降）
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    labels = ["原始(无干预)"]
    probs = [prob_orig]
    deltas = [0.0]
    colors_prob = ["#2d3436"]
    colors_delta = ["#b0bec5"]

    palette = ["#00b894", "#0984e3", "#e17055", "#6c5ce7", "#fdcb6e"]
    for i, r in enumerate(ablation_results):
        label = r["label"]
        labels.append(label)
        probs.append(r["intervened_prob"])
        d = r["prob_shift"]
        deltas.append(d)
        c = palette[i % len(palette)]
        colors_prob.append(c)
        colors_delta.append(c)

    # ── 左图：概率对比 ──
    x = range(len(labels))
    bars1 = ax1.bar(x, probs, color=colors_prob, edgecolor="white", linewidth=0.8, width=0.6)
    ax1.axhline(y=0.5, color="gray", linestyle="--", linewidth=1, alpha=0.7, label="决策边界")
    ax1.axhline(y=prob_orig, color="#2d3436", linestyle=":", linewidth=0.8, alpha=0.5, label=f"原始 P={prob_orig:.3f}")

    # 标注数值
    for bar, prob in zip(bars1, probs):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.025,
                 f"{prob:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax1.set_xticks(list(x))
    ax1.set_xticklabels(labels, rotation=25, ha="right", fontsize=9)
    ax1.set_ylim(0, 1.15)
    ax1.set_ylabel("P(Positive)", fontsize=11)
    ax1.set_title(f"干预效果对比 — {sample_name}", fontsize=12, fontweight="bold")
    ax1.legend(fontsize=8, loc="upper right")
    ax1.grid(axis="y", alpha=0.3)

    # ── 右图：ΔP 偏移量 ──
    delta_labels = labels[1:]  # 去掉原始
    delta_values = deltas[1:]
    delta_colors = colors_delta[1:]

    x2 = range(len(delta_labels))
    bars2 = ax2.bar(x2, delta_values, color=delta_colors, edgecolor="white", linewidth=0.8, width=0.5)
    ax2.axhline(y=0, color="gray", linestyle="-", linewidth=1, alpha=0.7)

    for bar, d in zip(bars2, delta_values):
        y_pos = bar.get_height() + (0.01 if d >= 0 else -0.04)
        va = "bottom" if d >= 0 else "top"
        ax2.text(bar.get_x() + bar.get_width() / 2, y_pos,
                 f"{d:+.4f}", ha="center", va=va, fontsize=10, fontweight="bold",
                 color="#00b894" if d > 0 else "#e17055" if d < 0 else "#636e72")

    ax2.set_xticks(list(x2))
    ax2.set_xticklabels(delta_labels, rotation=25, ha="right", fontsize=9)
    ax2.set_ylabel("ΔP (概率偏移)", fontsize=11)
    ax2.set_title("消融概率偏移量 ΔP", fontsize=12, fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)

    # 自动调整 y 轴范围以突出差异
    max_abs = max(abs(min(delta_values)), abs(max(delta_values)), 0.05)
    ax2.set_ylim(-max_abs * 1.4, max_abs * 1.4)

    fig.suptitle("因果干预实验 —— 不同置信度区间的消融效果对比",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[图表] 已保存至 {save_path}")


def main():
    print("\n" + "=" * 60)
    print("  重新生成干预对比图 — 基于 Logit Lens 精准消融")
    print("=" * 60)

    device = get_device()
    print(f"设备: {device}")

    # 加载模型
    w2i_path = os.path.join(os.path.dirname(__file__), "data", "word2idx.json")
    with open(w2i_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    word2idx = raw if isinstance(raw, dict) and "word2idx" not in raw else raw["word2idx"]

    model = create_model(vocab_size=len(word2idx))
    ckpt = os.path.join(os.path.dirname(__file__), "checkpoints", "bilstm_best.pt")
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    print(f"模型已加载，词表大小: {len(word2idx)}")

    ensure_dir("experiments_output")

    # 对每条样例生成干预对比图
    for idx, (name, text) in enumerate(SAMPLES):
        print(f"\n{'─'*50}")
        print(f"样例 {idx+1}: {name}")
        print(f"文本: {text[:80]}...")

        indices = text_to_indices(text, word2idx)
        x = torch.tensor(indices, dtype=torch.long).to(device)

        # 1. Logit Lens 分析 → 找高低置信度区间
        result = full_logit_lens_analysis(model, x.unsqueeze(0), word2idx)
        prob_orig = result["final_prob"]
        tokens = result["tokens"]
        probs = result["step_probs"]
        dec_pt = result["decision_point"]

        print(f"  原始预测: {result['final_label']}, P={prob_orig:.4f}")
        print(f"  决策定型点: {dec_pt}, 词元数: {len(tokens)}")

        high_steps, low_steps = find_confidence_regions(probs, tokens)
        print(f"  高置信度步: {high_steps[:10]}{'...' if len(high_steps)>10 else ''} (共{len(high_steps)})")
        print(f"  低置信度步: {low_steps[:10]}{'...' if len(low_steps)>10 else ''} (共{len(low_steps)})")

        # 2. 构建消融方案
        ablation_plan = []

        # A. 消融高置信度区间（最核心的因果区域）
        if len(high_steps) >= 2:
            ablation_plan.append(("消融高置信区间", high_steps))

        # B. 消融低置信度区间；若无低置信度步，退化用「前1/3位置」
        if len(low_steps) >= 2:
            ablation_plan.append(("消融低置信区间", low_steps))
        else:
            # 退而求其次：取前1/3位置（模型尚未充分阅读的早期位置）
            early_cut = max(2, len(tokens) // 3)
            ablation_plan.append(("消融早期位置(前1/3)", list(range(0, early_cut))))

        # C. 消融决策定型点 ±2 步
        if dec_pt is not None:
            dec_region_steps = list(range(max(0, dec_pt-2), min(len(tokens), dec_pt+3)))
            if len(dec_region_steps) >= 2:
                ablation_plan.append(("消融决策点附近±2", dec_region_steps))

        # D. 消融全部有效位置（上界对照）
        all_valid = list(range(len(tokens)))
        ablation_plan.append(("消融全部位置(上界)", all_valid))

        # 3. 执行消融
        ablation_results = []
        for label, steps in ablation_plan:
            r = intervention_analysis(model, x, word2idx, step_indices=steps,
                                       mode="ablate", strength=0.0)
            r["label"] = label
            r["num_steps"] = len(steps)
            ablation_results.append(r)
            print(f"  [{label}] {len(steps)}步 → P: {prob_orig:.4f}→{r['intervened_prob']:.4f} "
                  f"(Δ={r['prob_shift']:+.4f}){' ⚡翻转!' if r['flipped'] else ''}")

        # 4. 生成图表
        safe_name = name.replace(' ', '_').replace('(', '').replace(')', '').replace('->', '_to_')
        save_path = f"experiments_output/intervention_comparison_{idx+1}_{safe_name}.png"
        plot_improved_intervention(name, prob_orig, ablation_results, save_path)

    # ── 汇总 ──
    print(f"\n{'='*60}")
    print("  全部干预对比图已重新生成！")
    print(f"  产出目录: experiments_output/")
    print("  共生成 5 张图（每种样例类型一张）")
    print("=" * 60)


if __name__ == "__main__":
    main()
