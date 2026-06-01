"""
Repulsion Accuracy Test: Do orthogonal patterns detect quality better than collapsed ones?

Compares the AGN's ability to distinguish "good" (Qwen-generated) from "flawed"
(MiniCPM-generated) text after Hebbian adaptation with and without repulsion.

Measures:
  1. Detection gap: det(good) − det(flawed) — higher is better
  2. Positive rate: fraction of pairs where gap > 0
  3. Gap reliability: standard deviation of gap across prompts
  4. Per-layer breakdown: which layers benefit most from repulsion?

Usage:
  python test_repulsion_accuracy.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
import time
from transformers import AutoModelForCausalLM, AutoTokenizer
from glial_layer import AGNWrapper
from glial_layer_fused import FusedPatternDetector

# ── Config ──────────────────────────────────────────────────────────
INJECT_LAYERS = [0, 6, 12, 18, 23]
VIEWPORT_DIM = 2048
NUM_PATTERNS = 4
ADAPT_STEPS = 60
HEBBIAN_LR = 0.005
REPULSION_STRENGTHS = [0.0, 0.3]  # Collapse vs Orthogonal

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ── Detection helpers ───────────────────────────────────────────────
def compute_detections(agn_wrapper, input_ids):
    """Per-layer detection strengths. Returns list of floats (one per inject layer)."""
    agn_wrapper._sync_agn_device()
    with torch.no_grad():
        out = agn_wrapper.base_model(input_ids, output_hidden_states=True)
        hidden_states = list(out.hidden_states)
        detections = []
        for i, layer_idx in enumerate(agn_wrapper.inject_at_layers):
            if layer_idx < len(hidden_states):
                h = hidden_states[layer_idx]
                _, info = agn_wrapper.agn.glial_layers[i](h, None)
                detections.append(info['detection_strength'].mean().item())
        return detections


def measure_gap(agn, tok, good_text, flawed_text):
    """
    Measure detection gap: mean_det(good) - mean_det(flawed).
    Returns (gap, mean_good, mean_flawed, per-layer good dets, per-layer flawed dets).
    """
    agn.eval()
    good_ids = tok(good_text, return_tensors="pt", truncation=True,
                   max_length=256).input_ids.to(DEVICE)
    flawed_ids = tok(flawed_text, return_tensors="pt", truncation=True,
                     max_length=256).input_ids.to(DEVICE)
    g_dets = compute_detections(agn, good_ids)
    f_dets = compute_detections(agn, flawed_ids)
    mean_g = sum(g_dets) / len(g_dets)
    mean_f = sum(f_dets) / len(f_dets)
    return mean_g - mean_f, mean_g, mean_f, g_dets, f_dets


def compute_self_similarity(patterns):
    """Mean pairwise cosine similarity among pattern vectors."""
    p_norm = torch.nn.functional.normalize(patterns, dim=-1)
    sim_matrix = torch.mm(p_norm, p_norm.t())
    n = sim_matrix.shape[0]
    vals = []
    for i in range(n):
        for j in range(i + 1, n):
            vals.append(sim_matrix[i, j].item())
    return sum(vals) / len(vals) if vals else 0.0


def reinitialize_patterns(agn):
    """Reset pattern vectors to random initialization (same seed each time)."""
    for glial_layer in agn.agn.glial_layers:
        nn_mod = glial_layer.pattern_detector
        nn_mod.pattern_vectors.data = torch.randn_like(nn_mod.pattern_vectors) * 0.02
        nn_mod.pattern_vectors.data = torch.nn.functional.normalize(
            nn_mod.pattern_vectors.data, dim=-1)
    agn._sync_agn_device()


def run_detection_test(repulsion_strength, model, tok, all_indices, prompts_per_cat,
                       cats, ds, seed=42):
    """Run Hebbian adaptation then evaluate detection gap on all paired texts."""

    label = "NO REPULSION (collapse)" if repulsion_strength == 0.0 else \
            f"REPULSION={repulsion_strength} (orthogonal)"

    print(f"\n{'=' * 72}")
    print(f"  {label}")
    print(f"{'=' * 72}")

    torch.manual_seed(seed)

    # ── Create AGN ─────────────────────────────────────────────
    agn = AGNWrapper(model, num_patterns=NUM_PATTERNS,
                     inject_at_layers=INJECT_LAYERS,
                     viewport_dim=VIEWPORT_DIM)
    agn._sync_agn_device()
    reinitialize_patterns(agn)

    # Save pre-adaptation self-similarity (random init)
    pre_self_sims = {}
    for li, layer_idx in enumerate(INJECT_LAYERS):
        p = agn.agn.glial_layers[li].pattern_detector.pattern_vectors.data
        pre_self_sims[f"L{layer_idx}"] = compute_self_similarity(p)

    # ── Hebbian adaptation ─────────────────────────────────────
    print(f"\n  Adapting patterns ({ADAPT_STEPS} steps)...")
    agn.enable_online_learning(lr=HEBBIAN_LR,
                                repulsion_strength=repulsion_strength)
    t0 = time.perf_counter()
    for step in range(ADAPT_STEPS):
        prompt = ds['prompts'][step % len(ds['prompts'])]
        # Use Qwen text as the adaptation input (random text from dataset)
        input_ids = tok(prompt, return_tensors="pt",
                        truncation=True, max_length=128).input_ids
        if input_ids.device != DEVICE:
            input_ids = input_ids.to(DEVICE)
        agn.hebbian_adapt_step(input_ids, lr=HEBBIAN_LR,
                                repulsion_strength=repulsion_strength)
    print(f"    Adapted in {time.perf_counter() - t0:.1f}s")

    # Measure post-adaptation self-similarity
    post_self_sims = {}
    for li, layer_idx in enumerate(INJECT_LAYERS):
        p = agn.agn.glial_layers[li].pattern_detector.pattern_vectors.data
        post_self_sims[f"L{layer_idx}"] = compute_self_similarity(p)

    print(f"\n  Pattern self-similarity (random init: ~0.01):")
    for li, layer_idx in enumerate(INJECT_LAYERS):
        pre = pre_self_sims[f"L{layer_idx}"]
        post = post_self_sims[f"L{layer_idx}"]
        state = "COLLAPSED" if post > 0.8 else "orthogonal"
        print(f"    L{layer_idx}: {pre:.4f} -> {post:.4f} ({state})")

    # ── Quality gap evaluation ─────────────────────────────────
    print(f"\n  Quality detection gap on ALL {len(all_indices)} paired texts:")
    print(f"    {'Pair':<6s}  {'Category':<10s}  {'Flawed->det':>10s}  "
          f"{'Good->det':>10s}  {'Gap':>10s}  {'p0.p1':>10s}")
    print(f"    {'-' * 6}  {'-' * 10}  {'-' * 10}  "
          f"{'-' * 10}  {'-' * 10}  {'-' * 10}")

    rows = []
    for idx in all_indices:
        good_text = ds['model_data']['qwen']['text'][idx]
        flawed_text = ds['model_data']['mini_cpm']['text'][idx]
        cat_idx = idx // prompts_per_cat
        cat_name = cats[cat_idx] if cat_idx < len(cats) else "?"

        gap, mean_g, mean_f, g_dets, f_dets = measure_gap(
            agn, tok, good_text, flawed_text)

        # Also measure self-similarity after this forward pass
        current_self_sim = 0.0
        layer_key = f"L{12}"
        li_12 = INJECT_LAYERS.index(12)
        p12 = agn.agn.glial_layers[li_12].pattern_detector.pattern_vectors.data
        current_self_sim = compute_self_similarity(p12)

        rows.append({
            'idx': idx,
            'cat': cat_name,
            'gap': gap,
            'mean_g': mean_g,
            'mean_f': mean_f,
            'g_dets': g_dets,
            'f_dets': f_dets,
            'self_sim': current_self_sim,
        })

        status = "+" if gap > 0 else " "
        print(f"    {idx:<6d}  {cat_name:<10s}  {mean_f:+9.4f}  {mean_g:+9.4f}  "
              f"{gap:+9.4f}  {current_self_sim:+9.4f}  {status}")

    # ── Analysis ───────────────────────────────────────────────
    gaps = [r['gap'] for r in rows]
    mean_gap = sum(gaps) / len(gaps)
    pos_count = sum(1 for g in gaps if g > 0)
    gap_std = torch.tensor(gaps).std().item()
    gap_min = min(gaps)
    gap_max = max(gaps)

    # Per-layer analysis
    layer_gaps = {l: [] for l in INJECT_LAYERS}
    for r in rows:
        for li, layer in enumerate(INJECT_LAYERS):
            lg = r['g_dets'][li] - r['f_dets'][li]
            layer_gaps[layer].append(lg)

    print(f"\n  Summary:")
    print(f"    Mean gap:     {mean_gap:+.6f}")
    print(f"    Positive:     {pos_count}/{len(gaps)} ({100*pos_count/len(gaps):.0f}%)")
    print(f"    Std:          {gap_std:.6f}")
    print(f"    Range:        [{gap_min:+.6f}, {gap_max:+.6f}]")
    print(f"    Mean self-sim:{sum(r['self_sim'] for r in rows)/len(rows):.4f}")

    # Per-layer gap analysis
    print(f"\n  Per-layer gaps:")
    for layer in INJECT_LAYERS:
        lg = layer_gaps[layer]
        lg_mean = sum(lg) / len(lg)
        lg_pos = sum(1 for g in lg if g > 0)
        print(f"    L{layer:<2d}: mean={lg_mean:+.6f}  pos={lg_pos}/{len(lg)}")

    return {
        'mean_gap': mean_gap,
        'pos_count': pos_count,
        'total_count': len(gaps),
        'gap_std': gap_std,
        'gaps': gaps,
        'layer_gaps': {k: sum(v)/len(v) for k, v in layer_gaps.items()},
        'layer_pos': {k: sum(1 for g in v if g > 0) for k, v in layer_gaps.items()},
        'final_self_sims': post_self_sims,
    }


def main():
    print("=" * 72)
    print("REPULSION ACCURACY TEST")
    print("Collapsed vs Orthogonal Pattern Detection Quality")
    print("=" * 72)

    print(f"\n  Device: {DEVICE}")
    print(f"  Adaptation steps: {ADAPT_STEPS}")
    print(f"  Hebbian LR: {HEBBIAN_LR}")

    # ── Load dataset ───────────────────────────────────────────
    print(f"\n[0] Loading cross-architecture dataset...")
    ds_path = "/tmp/cross_arch_dataset.pt"
    ds = torch.load(ds_path, map_location='cpu')
    cats = ds['metadata']['categories']
    prompts_per_cat = len(ds['prompts']) // len(cats)
    all_indices = list(range(len(ds['prompts'])))
    print(f"    {len(all_indices)} prompts across {len(cats)} categories: {cats}")
    print(f"    Prompts per category: {prompts_per_cat}")

    # ── Load model ─────────────────────────────────────────────
    print(f"\n[0] Loading MiniCPM5-1B...")
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(
        "openbmb/MiniCPM5-1B", trust_remote_code=True, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(
        "openbmb/MiniCPM5-1B", trust_remote_code=True,
        low_cpu_mem_usage=True, device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    print(f"    Loaded in {time.perf_counter() - t0:.1f}s (hidden={model.config.hidden_size})")

    # ── Run both repulsion conditions ──────────────────────────
    results = {}
    for repul in REPULSION_STRENGTHS:
        r = run_detection_test(repul, model, tok, all_indices,
                                prompts_per_cat, cats, ds)
        results[repul] = r

    # ── Cross-comparison ───────────────────────────────────────
    print(f"\n{'=' * 72}")
    print("CROSS-COMPARISON: COLLAPSED vs ORTHOGONAL")
    print(f"{'=' * 72}")

    base = results[0.0]
    orth = results[0.3]

    print(f"\n  {'Metric':<35s}  {'Collapsed':>14s}  {'Orthogonal':>14s}  "
          f"{'Change':>12s}")
    print(f"  {'-' * 35}  {'-' * 14}  {'-' * 14}  {'-' * 12}")

    metrics = [
        ('Mean gap', base['mean_gap'], orth['mean_gap'],
         orth['mean_gap'] - base['mean_gap']),
        ('Positive count', base['pos_count'], orth['pos_count'],
         orth['pos_count'] - base['pos_count']),
        ('Gap std', base['gap_std'], orth['gap_std'],
         orth['gap_std'] - base['gap_std']),
    ]

    for name, b, o, c in metrics:
        arrow = "↑ better" if c > 0 and name != 'Gap std' else \
                "↓ worse" if c > 0 and name == 'Gap std' else \
                "↓ worse" if c < 0 and name != 'Gap std' else \
                "↑ better"
        print(f"  {name:<35s}  {str(b):>14s}  {str(o):>14s}  {c:+11.4f} {arrow}")

    # Per-layer comparison
    print(f"\n  Per-layer gap comparison:")
    print(f"  {'Layer':<10s}  {'Collapsed gap':>14s}  {'Orthogonal gap':>14s}  "
          f"{'Change':>12s}  {'Pos diff':>10s}")
    print(f"  {'-' * 10}  {'-' * 14}  {'-' * 14}  {'-' * 12}  {'-' * 10}")

    for layer in INJECT_LAYERS:
        b_gap = base['layer_gaps'].get(layer, 0)
        o_gap = orth['layer_gaps'].get(layer, 0)
        b_pos = base['layer_pos'].get(layer, 0)
        o_pos = orth['layer_pos'].get(layer, 0)
        change = o_gap - b_gap
        pos_diff = o_pos - b_pos
        print(f"  L{layer:<2d}         {b_gap:>+13.6f}  {o_gap:>+13.6f}  "
              f"{change:>+11.6f}  {pos_diff:+9d}")

    # Self-similarity comparison
    print(f"\n  Self-similarity (final, across layers):")
    for layer in INJECT_LAYERS:
        b_ss = base['final_self_sims'].get(f"L{layer}", 0)
        o_ss = orth['final_self_sims'].get(f"L{layer}", 0)
        print(f"    L{layer}: Collapsed={b_ss:.4f}  Orthogonal={o_ss:.4f}")

    # ── Verdict ────────────────────────────────────────────────
    print(f"\n{'=' * 72}")
    print("VERDICT")
    print(f"{'=' * 72}")

    gap_improved = orth['mean_gap'] > base['mean_gap']
    pos_improved = orth['pos_count'] > base['pos_count']
    reliability_improved = orth['gap_std'] < base['gap_std']

    print(f"\n  Does orthogonal patterns improve detection?")
    print(f"    Gap:      {orth['mean_gap']:+.6f} vs {base['mean_gap']:+.6f} "
          f"({'UP' if gap_improved else 'DOWN'})")
    print(f"    Positive: {orth['pos_count']}/{orth['total_count']} vs "
          f"{base['pos_count']}/{base['total_count']} "
          f"({'UP' if pos_improved else 'DOWN'})")
    print(f"    Std:      {orth['gap_std']:.6f} vs {base['gap_std']:.6f} "
          f"({'LOWER (more reliable)' if reliability_improved else 'HIGHER (less reliable)'})")

    if gap_improved and pos_improved:
        print(f"\n  ✓ VERDICT: Orthogonal patterns improve detection quality.")
    elif gap_improved or pos_improved:
        print(f"\n  ⚠ VERDICT: Orthogonal patterns show mixed improvement.")
    else:
        print(f"\n  ❌ VERDICT: Orthogonal patterns do NOT improve detection.")
        print(f"     Pattern collapse may not harm detection for this task.")

    print(f"\n{'=' * 72}")
    print("Done.")
    print("=" * 72)


if __name__ == "__main__":
    main()
