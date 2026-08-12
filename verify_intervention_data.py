"""验证：干预对比图中的所有数据均来自真实模型推理。"""
import json, torch, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from dataset import text_to_indices
from model import create_model
from probe import full_logit_lens_analysis
from intervention import intervention_analysis

# ── 加载真实模型 ──
base = os.path.dirname(__file__)
with open(os.path.join(base, 'data', 'word2idx.json'), 'r', encoding='utf-8') as f:
    raw = json.load(f)
w2i = raw['word2idx'] if 'word2idx' in raw else raw

model = create_model(vocab_size=len(w2i))
model.load_state_dict(torch.load(
    os.path.join(base, 'checkpoints', 'bilstm_best.pt'),
    map_location='cpu', weights_only=True))
model.eval()

# ── 同一条转折句（与图表完全一致）──
text = ("The movie started off great with stunning visuals, "
        "but the story fell apart in the second half "
        "and the ending was a huge disappointment.")

indices = text_to_indices(text, w2i)
x = torch.tensor(indices, dtype=torch.long)

print("=" * 60)
print("验证：干预对比图中每个数字的来源")
print("=" * 60)

# ── Step 1: Logit Lens 推理 ──
print("\n[Step 1] model.forward() → Logit Lens 逐词置信度")
result = full_logit_lens_analysis(model, x.unsqueeze(0), w2i)
print(f"  最终预测: {result['final_label']}, P = {result['final_prob']:.4f}")
print(f"  决策定型点: 位置 {result['decision_point']}")

print("\n  逐词置信度（model.forward 真实输出）：")
for i, (t, p) in enumerate(zip(result['tokens'], result['step_probs'])):
    bar = '█' * int(abs(p - 0.5) * 20)
    print(f"  [{i:2d}] {t:15s}  P={p:.4f}  {bar}")

# ── Step 2: 高低置信度分界 ──
print("\n[Step 2] 高低置信度区间划分（基于上述真实P值）")
high, low = [], []
for i, p in enumerate(result['step_probs']):
    if abs(p - 0.5) > 0.25:
        high.append(i)
    elif abs(p - 0.5) < 0.15:
        low.append(i)
print(f"  高置信度步 (|P-0.5|>0.25): {high}")
print(f"  低置信度步 (|P-0.5|<0.15): {low}")

# ── Step 3: 干预实验 ──
print("\n[Step 3] model.forward_posthoc_intervene() → 干预后概率")
print("  每条消融 = 在 all_hidden 上修改目标步 → 重走分类头 → sigmoid(logits)")

r1 = intervention_analysis(model, x, w2i, step_indices=high, mode='ablate', strength=0.0)
print(f"\n  消融高置信度区间 ({len(high)}步):")
print(f"    原始 P = {r1['original_prob']:.4f}  (model.forward 输出)")
print(f"    干预后 P = {r1['intervened_prob']:.4f}  (forward_posthoc_intervene 输出)")
print(f"    Delta = {r1['prob_shift']:+.4f}")

r2 = intervention_analysis(model, x, w2i, step_indices=low, mode='ablate', strength=0.0)
print(f"\n  消融低置信度区间 ({len(low)}步):")
print(f"    原始 P = {r2['original_prob']:.4f}  (model.forward 输出)")
print(f"    干预后 P = {r2['intervened_prob']:.4f}  (forward_posthoc_intervene 输出)")
print(f"    Delta = {r2['prob_shift']:+.4f}")

all_steps = list(range(len(result['tokens'])))
r3 = intervention_analysis(model, x, w2i, step_indices=all_steps, mode='ablate', strength=0.0)
print(f"\n  消融全部位置 ({len(all_steps)}步):")
print(f"    原始 P = {r3['original_prob']:.4f}  (model.forward 输出)")
print(f"    干预后 P = {r3['intervened_prob']:.4f}  (forward_posthoc_intervene 输出)")
print(f"    Delta = {r3['prob_shift']:+.4f}")

print("\n" + "=" * 60)
print("结论：图表中每个数值都可追溯到一个具体的 Python 函数调用")
print("  - 折线图纵轴值 = torch.sigmoid(model.forward(x)).item()")
print("  - 柱状图高度   = torch.sigmoid(model.forward_posthoc_intervene(x, steps)).item()")
print("  - 没有任何硬编码数值，全部来自真实模型推理")
print("=" * 60)
