"""
Per-layer detection analysis for the quality AGN.

Loads the trained AGN and cross-arch dataset, then computes detection at
each injection layer for good vs flawed texts. Reveals which layers
contribute most to quality separation.

Injection layers: [0, 6, 12, 18, 23]
  - Layer 0:  early (embedding → first transformer block)
  - Layer 6:  early-mid
  - Layer 12: mid (middle of the model)
  - Layer 18: late-mid
  - Layer 23: last layer (pre-output)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
from __init__ import load_agn

torch.manual_seed(42)

VIEWPORT_DIM = 1024
INJECT_LAYERS = [0, 6, 12, 18, 23]

# ── Helpers ──────────────────────────────────────────────────────────

@torch.no_grad()
def per_layer_detections(model, agn, tokenizer, text, device):
    """Compute detection strength at each injection layer for a text."""
    ids = tokenizer(text, return_tensors="pt", truncation=True,
                    max_length=256).input_ids.to(device)
    out = model(ids, output_hidden_states=True)
    hidden_states = list(out.hidden_states)

    detections = {}
    for i, layer_idx in enumerate(INJECT_LAYERS):
        if layer_idx < len(hidden_states):
            h = hidden_states[layer_idx]
            _, info = agn.agn.glial_layers[i](h, None)
            detections[layer_idx] = info['detection_strength'].mean().item()
    return detections


def main():
    print("=" * 72)
    print("PER-LAYER DETECTION ANALYSIS")
    print(f"  Viewport: {VIEWPORT_DIM}, Injection layers: {INJECT_LAYERS}")
    print("=" * 72)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── Step 1: Load dataset ────────────────────────────────────────
    ds = torch.load("/tmp/cross_arch_dataset.pt", map_location='cpu')
    prompts = ds['prompts']
    cats = ds['metadata']['categories']
    prompts_per_cat = len(prompts) // len(cats)

    # ── Step 2: Load MiniCPM and trained AGN ────────────────────────
    print(f"\n[1] Loading MiniCPM5-1B...")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(
        "openbmb/MiniCPM5-1B", trust_remote_code=True,
        torch_dtype=torch.bfloat16, device_map="auto",
        low_cpu_mem_usage=True,
    )
    tok = AutoTokenizer.from_pretrained("openbmb/MiniCPM5-1B", trust_remote_code=True)
    model.eval()
    print(f"    hidden_dim={model.config.hidden_size}")

    print(f"\n[2] Loading trained quality AGN...")
    agn_path = "/tmp/agn_quality_qwen_on_minicpm.pt"
    agn = load_agn(agn_path, model, viewport_dim=VIEWPORT_DIM)
    print(f"    Loaded from {agn_path}")

    # Remove hooks to prevent feedback loop (hooks modify hidden states,
    # which would distort the per-layer measurement)
    agn.remove_hooks()
    print(f"    Hooks removed — measuring raw hidden states")

    # ── Step 3: Per-layer analysis ──────────────────────────────────
    print(f"\n[3] Per-layer detection analysis on ALL {len(prompts)} prompts...")
    print(f"\n    GAP = det(good) − det(flawed)  (positive = AGN detects quality)")
    print()

    # Header
    header = f"    {'Prompt':<6s}  {'Category':<10s}"
    for layer in INJECT_LAYERS:
        header += f"  {'L'+str(layer)+' gap':>10s}"
    header += f"  {'Mean Gap':>10s}  {'Status':>8s}"
    print(header)
    print(f"    {'─' * 6}  {'─' * 10}" + "  " + "  ".join("─" * 10 for _ in INJECT_LAYERS) + f"  {'─' * 10}  {'─' * 8}")

    # Per-layer accumulation
    layer_gaps = {layer: {"gaps": [], "good_dets": [], "flawed_dets": []}
                  for layer in INJECT_LAYERS}
    cat_layer_gaps = {cat: {layer: [] for layer in INJECT_LAYERS} for cat in cats}

    for idx in range(len(prompts)):
        cat_idx = idx // prompts_per_cat
        cat_name = cats[cat_idx] if cat_idx < len(cats) else "?"
        good_text = ds['model_data']['qwen']['text'][idx]
        flawed_text = ds['model_data']['mini_cpm']['text'][idx]

        # Get per-layer good and flawed detections
        good_dets = per_layer_detections(model, agn, tok, good_text, device)
        flawed_dets = per_layer_detections(model, agn, tok, flawed_text, device)

        # Record
        per_layer_gaps_str = ""
        for layer in INJECT_LAYERS:
            g = good_dets.get(layer, 0)
            f = flawed_dets.get(layer, 0)
            gap = g - f
            layer_gaps[layer]["gaps"].append(gap)
            layer_gaps[layer]["good_dets"].append(g)
            layer_gaps[layer]["flawed_dets"].append(f)
            cat_layer_gaps[cat_name][layer].append(gap)
            per_layer_gaps_str += f"  {gap:+10.4f}"

        mean_gap = sum(good_dets.get(l, 0) - flawed_dets.get(l, 0) for l in INJECT_LAYERS) / len(INJECT_LAYERS)
        status = "✅" if mean_gap > 0 else "⚠️"
        print(f"    {idx:<6d}  {cat_name:<10s}{per_layer_gaps_str}  {mean_gap:+10.4f}  {status:>8s}")

    # ── Step 4: Aggregate by layer ──────────────────────────────────
    print(f"\n[4] Aggregate per-layer statistics:")
    print(f"    {'Layer':>8s}  {'Norm.Pos':>18s}  {'Mean Good Det':>15s}  {'Mean Flawed':>15s}  {'Mean Gap':>10s}  {'Importance':>12s}")
    print(f"    {'─' * 8}  {'─' * 18}  {'─' * 15}  {'─' * 15}  {'─' * 10}  {'─' * 12}")

    total_abs_gap = sum(abs(sum(layer_gaps[l]["gaps"]) / len(layer_gaps[l]["gaps"])) for l in INJECT_LAYERS)
    for layer in INJECT_LAYERS:
        gaps = layer_gaps[layer]["gaps"]
        good_vals = layer_gaps[layer]["good_dets"]
        flawed_vals = layer_gaps[layer]["flawed_dets"]
        mean_gap = sum(gaps) / len(gaps)
        mean_good = sum(good_vals) / len(good_vals)
        mean_flawed = sum(flawed_vals) / len(flawed_vals)
        pos_frac = sum(1 for g in gaps if g > 0) / len(gaps)
        abs_gap = abs(mean_gap)
        importance = abs_gap / total_abs_gap if total_abs_gap > 0 else 0
        bar = "█" * int(importance * 40) + "░" * int((1 - importance) * 40)
        print(f"    L{layer:<2d} (idx {layer:<2d})  {pos_frac:>5.0%} ({sum(1 for g in gaps if g>0):>2d}/{len(gaps):<2d})  "
              f"{mean_good:+13.4f}  {mean_flawed:+13.4f}  {mean_gap:+9.4f}  "
              f"{importance:>9.1%}  {bar}")

    # ── Step 5: Aggregate by category × layer ───────────────────────
    print(f"\n[5] Per-category × Per-layer gaps:")
    print(f"    {'Category':<10s}  {'L0 gap':>10s}  {'L6 gap':>10s}  {'L12 gap':>10s}  "
          f"{'L18 gap':>10s}  {'L23 gap':>10s}  {'Mean':>10s}")
    print(f"    {'─' * 10}  {'─' * 10}  {'─' * 10}  {'─' * 10}  {'─' * 10}  {'─' * 10}  {'─' * 10}")

    for cat in cats:
        row = f"    {cat:<10s}"
        cat_means = []
        for layer in INJECT_LAYERS:
            vals = cat_layer_gaps[cat][layer]
            m = sum(vals) / len(vals) if vals else 0
            cat_means.append(m)
            row += f"  {m:+9.4f}"
        row += f"  {sum(cat_means)/len(cat_means):+9.4f}"
        print(row)

    # ── Step 6: Summary ─────────────────────────────────────────────
    print(f"\n{'=' * 72}")
    print("SUMMARY")

    best_layer = max(INJECT_LAYERS, key=lambda l: abs(sum(layer_gaps[l]["gaps"]) / len(layer_gaps[l]["gaps"])))
    worst_layer = min(INJECT_LAYERS, key=lambda l: abs(sum(layer_gaps[l]["gaps"]) / len(layer_gaps[l]["gaps"])))

    print(f"  Most important:  Layer {best_layer} "
          f"(gap={sum(layer_gaps[best_layer]['gaps'])/len(layer_gaps[best_layer]['gaps']):+.4f})")
    print(f"  Least important: Layer {worst_layer} "
          f"(gap={sum(layer_gaps[worst_layer]['gaps'])/len(layer_gaps[worst_layer]['gaps']):+.4f})")

    # Layer ordering by importance
    ranked = sorted(INJECT_LAYERS,
                    key=lambda l: abs(sum(layer_gaps[l]["gaps"]) / len(layer_gaps[l]["gaps"])),
                    reverse=True)
    print(f"  Ranking (most→least important): {ranked}")
    print(f"  Early layers  (0,6):   {'✅ strong' if ranked.index(0) < 2 or ranked.index(6) < 2 else '⚠️ weak'}")
    print(f"  Late layers   (18,23): {'✅ strong' if ranked.index(18) < 2 or ranked.index(23) < 2 else '⚠️ weak'}")
    print(f"  Middle layer  (12):    {'✅ strong' if ranked.index(12) < 2 else '⚠️ weak'}")

    print(f"\n  Interpretation:")
    early_idx = min(ranked.index(0), ranked.index(6))
    late_idx = min(ranked.index(18), ranked.index(23))
    if early_idx < late_idx:
        print(f"    → Early layers (L{INJECT_LAYERS[0]}, L{INJECT_LAYERS[1]}) dominate. "
              f"The AGN detects quality near the input — pattern separation happens early.")
    else:
        print(f"    → Late layers (L{INJECT_LAYERS[3]}, L{INJECT_LAYERS[4]}) dominate. "
              f"The AGN detects quality near the output — pattern separation needs deep processing.")
    print(f"  {best_layer} has the largest quality gap ({sum(layer_gaps[best_layer]['gaps'])/len(layer_gaps[best_layer]['gaps']):+.4f}), "
          f"contributing {abs(sum(layer_gaps[best_layer]['gaps'])/len(layer_gaps[best_layer]['gaps']))/total_abs_gap:.0%} of total separation.")


if __name__ == "__main__":
    main()
