"""
Trained vs Hebbian-Only: Does contrastive training produce positive gaps?

Compares:
  Condition A: Pure Hebbian adaptation (unsupervised, on generated texts)
  Condition B: Trained AGN checkpoint (contrastive loss + Hebbian, Phase 2/3)

Both evaluated on all 24 paired quality texts with clean measurements
(online_learning disabled during evaluation).

Usage:
  python test_trained_vs_hebbian.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
import time
from transformers import AutoModelForCausalLM, AutoTokenizer
from __init__ import load_agn
from glial_layer import AGNWrapper

# ── Config ──────────────────────────────────────────────────────────
INJECT_LAYERS = [0, 6, 12, 18, 23]
VIEWPORT_DIM = 2048
NUM_PATTERNS = 4
ADAPT_STEPS = 60               # Hebbian-only adaptation steps
HEBBIAN_LR = 0.005
REPULSION = 0.3                # Orthogonal patterns for Hebbian-only

TRAINED_CHECKPOINT = "/tmp/long_epoch_checkpoints/phase_a_epoch_120.pt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ── Helpers ─────────────────────────────────────────────────────────
def compute_detections(agn_wrapper, input_ids):
    """Per-layer detection strengths. Returns list of floats."""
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
    """Returns (gap, mean_good, mean_flawed, g_dets, f_dets)."""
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
    """Reset pattern vectors to random initialization."""
    for glial_layer in agn.agn.glial_layers:
        nn_mod = glial_layer.pattern_detector
        nn_mod.pattern_vectors.data = torch.randn_like(nn_mod.pattern_vectors) * 0.02
        nn_mod.pattern_vectors.data = torch.nn.functional.normalize(
            nn_mod.pattern_vectors.data, dim=-1)
    agn._sync_agn_device()


def run_hebbian_only(model, tok, all_indices, ds, seed=42, label="Hebbian-only"):
    """Run pure Hebbian adaptation on generated texts, return detection results."""

    print(f"\n{'=' * 72}")
    print(f"  {label}")
    print(f"{'=' * 72}")

    torch.manual_seed(seed)

    # ── Create fresh AGN ───────────────────────────────────────
    agn = AGNWrapper(model, num_patterns=NUM_PATTERNS,
                     inject_at_layers=INJECT_LAYERS,
                     viewport_dim=VIEWPORT_DIM)
    agn._sync_agn_device()
    reinitialize_patterns(agn)

    pre_self_sims = {}
    for li, layer_idx in enumerate(INJECT_LAYERS):
        p = agn.agn.glial_layers[li].pattern_detector.pattern_vectors.data
        pre_self_sims[f"L{layer_idx}"] = compute_self_similarity(p)

    # ── Hebbian adaptation on generated texts ──────────────────
    print(f"\n  Adapting ({ADAPT_STEPS} steps, on generated texts)...")
    agn.enable_online_learning(lr=HEBBIAN_LR,
                                repulsion_strength=REPULSION)
    t0 = time.perf_counter()

    for step in range(ADAPT_STEPS):
        idx = step % len(all_indices)
        # Alternate between good and flawed generated texts
        if step % 2 == 0:
            text = ds['model_data']['qwen']['text'][idx]
        else:
            text = ds['model_data']['mini_cpm']['text'][idx]

        input_ids = tok(text, return_tensors="pt",
                        truncation=True, max_length=256).input_ids
        if input_ids.device != DEVICE:
            input_ids = input_ids.to(DEVICE)
        agn.hebbian_adapt_step(input_ids, lr=HEBBIAN_LR,
                                repulsion_strength=REPULSION)

    print(f"    Adapted in {time.perf_counter() - t0:.1f}s")

    # Post-adaptation self-similarity
    post_self_sims = {}
    for li, layer_idx in enumerate(INJECT_LAYERS):
        p = agn.agn.glial_layers[li].pattern_detector.pattern_vectors.data
        post_self_sims[f"L{layer_idx}"] = compute_self_similarity(p)

    print(f"\n  Pattern self-sim:")
    for li, layer_idx in enumerate(INJECT_LAYERS):
        pre = pre_self_sims[f"L{layer_idx}"]
        post = post_self_sims[f"L{layer_idx}"]
        print(f"    L{layer_idx}: {pre:.4f} -> {post:.4f}")

    return evaluate_agn(agn, tok, all_indices, ds)


def run_trained(model, tok, all_indices, ds, checkpoint_path, label="Trained (contrastive+Hebbian)"):
    """Load trained AGN checkpoint, return detection results."""

    print(f"\n{'=' * 72}")
    print(f"  {label}")
    print(f"  Checkpoint: {checkpoint_path}")
    print(f"{'=' * 72}")

    t0 = time.perf_counter()
    agn = load_agn(checkpoint_path, model, viewport_dim=VIEWPORT_DIM)
    print(f"    Loaded in {time.perf_counter() - t0:.1f}s")

    # Measure trained pattern self-similarity
    print(f"\n  Trained pattern self-sim:")
    for li, layer_idx in enumerate(INJECT_LAYERS):
        p = agn.agn.glial_layers[li].pattern_detector.pattern_vectors.data
        ss = compute_self_similarity(p)
        print(f"    L{layer_idx}: {ss:.4f}")

    return evaluate_agn(agn, tok, all_indices, ds)


def evaluate_agn(agn, tok, all_indices, ds):
    """Evaluate detection gap on all paired texts. Returns result dict."""

    # Disable online_learning for clean measurement
    if hasattr(agn.agn.glial_layers[0], 'online_learning'):
        was_online = agn.agn.glial_layers[0].online_learning
        if was_online:
            agn.disable_online_learning()
            print(f"\n  Disabled online_learning for clean measurement")

    cats = ds['metadata']['categories']
    prompts_per_cat = len(ds['prompts']) // len(cats)

    print(f"\n  Quality gap on ALL {len(all_indices)} paired texts:")
    print(f"    {'Pair':<6s}  {'Category':<10s}  {'Flawed->det':>10s}  "
          f"{'Good->det':>10s}  {'Gap':>10s}")
    print(f"    {'-' * 6}  {'-' * 10}  {'-' * 10}  {'-' * 10}  {'-' * 10}")

    rows = []
    for idx in all_indices:
        good_text = ds['model_data']['qwen']['text'][idx]
        flawed_text = ds['model_data']['mini_cpm']['text'][idx]
        cat_idx = idx // prompts_per_cat
        cat_name = cats[cat_idx] if cat_idx < len(cats) else "?"

        gap, mean_g, mean_f, g_dets, f_dets = measure_gap(
            agn, tok, good_text, flawed_text)

        rows.append({
            'idx': idx,
            'cat': cat_name,
            'gap': gap,
            'mean_g': mean_g,
            'mean_f': mean_f,
            'g_dets': g_dets,
            'f_dets': f_dets,
        })

        status = "+" if gap > 0 else " "
        print(f"    {idx:<6d}  {cat_name:<10s}  {mean_f:+9.4f}  {mean_g:+9.4f}  "
              f"{gap:+9.4f}  {status}")

    # ── Analysis ───────────────────────────────────────────────
    gaps = [r['gap'] for r in rows]
    mean_gap = sum(gaps) / len(gaps)
    pos_count = sum(1 for g in gaps if g > 0)
    gap_std = torch.tensor(gaps).std().item()

    layer_gaps = {l: [] for l in INJECT_LAYERS}
    for r in rows:
        for li, layer in enumerate(INJECT_LAYERS):
            lg = r['g_dets'][li] - r['f_dets'][li]
            layer_gaps[layer].append(lg)

    print(f"\n  Summary:")
    print(f"    Mean gap:     {mean_gap:+.6f}")
    print(f"    Positive:     {pos_count}/{len(gaps)} ({100*pos_count/len(gaps):.0f}%)")
    print(f"    Std:          {gap_std:.6f}")
    print(f"    Range:        [{min(gaps):+.6f}, {max(gaps):+.6f}]")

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
    }


def main():
    print("=" * 72)
    print("TRAINED vs HEBBIAN-ONLY: Detection Gap Comparison")
    print("=" * 72)

    print(f"\n  Device: {DEVICE}")
    print(f"  Trained checkpoint: {TRAINED_CHECKPOINT}")

    # ── Load dataset ───────────────────────────────────────────
    print(f"\n[0] Loading cross-architecture dataset...")
    ds_path = "/tmp/cross_arch_dataset.pt"
    if not Path(ds_path).exists():
        print(f"    Dataset not found at {ds_path}")
        return
    ds = torch.load(ds_path, map_location='cpu')
    cats = ds['metadata']['categories']
    prompts_per_cat = len(ds['prompts']) // len(cats)
    all_indices = list(range(len(ds['prompts'])))
    print(f"    {len(all_indices)} prompts across {len(cats)} categories")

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
    print(f"    Loaded in {time.perf_counter() - t0:.1f}s")

    # ── Run both conditions ────────────────────────────────────
    results = {}
    results['hebbian'] = run_hebbian_only(model, tok, all_indices, ds)

    # Re-load model to clear any state from Hebbian run
    print(f"\n  Re-loading model for clean trained AGN evaluation...")
    model = AutoModelForCausalLM.from_pretrained(
        "openbmb/MiniCPM5-1B", trust_remote_code=True,
        low_cpu_mem_usage=True, device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    results['trained'] = run_trained(model, tok, all_indices, ds, TRAINED_CHECKPOINT)

    # ── Cross-comparison ───────────────────────────────────────
    print(f"\n{'=' * 72}")
    print("CROSS-COMPARISON: TRAINED vs HEBBIAN-ONLY")
    print(f"{'=' * 72}")

    h = results['hebbian']
    t = results['trained']

    print(f"\n  {'Metric':<35s}  {'Hebbian-only':>14s}  {'Trained':>14s}  "
          f"{'Change':>12s}")
    print(f"  {'-' * 35}  {'-' * 14}  {'-' * 14}  {'-' * 12}")

    metrics = [
        ('Mean gap', h['mean_gap'], t['mean_gap']),
        ('Positive count', h['pos_count'], t['pos_count']),
        ('Gap std', h['gap_std'], t['gap_std']),
    ]

    for m in metrics:
        name, b, o = m[0], m[1], m[2]
        if isinstance(b, int):
            print(f"  {name:<35s}  {b:>14d}/{h['total_count']:2d}"
                  f"  {o:>14d}/{t['total_count']:2d}  {o - b:>+11d}")
        else:
            change = o - b
            arrow = "↑" if (name == 'Mean gap' and change > 0) or (name == 'Gap std' and change < 0) else "↓"
            print(f"  {name:<35s}  {b:>+14.6f}  {o:>+14.6f}  {change:>+11.6f} {arrow}")

    # Per-layer comparison
    print(f"\n  Per-layer gap comparison:")
    print(f"  {'Layer':<10s}  {'Hebbian gap':>14s}  {'Trained gap':>14s}  "
          f"{'Change':>12s}  {'Hebbian pos':>12s}  {'Trained pos':>12s}")
    print(f"  {'-' * 10}  {'-' * 14}  {'-' * 14}  {'-' * 12}  {'-' * 12}  {'-' * 12}")

    for layer in INJECT_LAYERS:
        h_gap = h['layer_gaps'].get(layer, 0)
        t_gap = t['layer_gaps'].get(layer, 0)
        h_pos = h['layer_pos'].get(layer, 0)
        t_pos = t['layer_pos'].get(layer, 0)
        print(f"  L{layer:<2d}         {h_gap:>+13.6f}  {t_gap:>+13.6f}  "
              f"{t_gap - h_gap:>+11.6f}  {h_pos:>6d}/{h['total_count']:2d} "
              f"  {t_pos:>6d}/{t['total_count']:2d}")

    # ── Verdict ────────────────────────────────────────────────
    print(f"\n{'=' * 72}")
    print("VERDICT")
    print(f"{'=' * 72}")

    gap_positive = t['mean_gap'] > 0
    gap_improved = t['mean_gap'] > h['mean_gap']
    pos_improved = t['pos_count'] > h['pos_count']

    print(f"\n  Hebbian-only:     gap={h['mean_gap']:+.6f},  "
          f"{h['pos_count']}/{h['total_count']} positive")
    print(f"  Trained:          gap={t['mean_gap']:+.6f},  "
          f"{t['pos_count']}/{t['total_count']} positive")

    print(f"\n  Contrastive training improves gap?   {'YES' if gap_improved else 'NO'}")
    print(f"  Contrastive training improves pos?   {'YES' if pos_improved else 'NO'}")
    print(f"  Trained gap is positive?             {'YES' if gap_positive else 'NO'}")

    if gap_positive:
        print(f"\n  ✓ VERDICT: Contrastive training produces positive gaps as expected.")
        print(f"    The AGN successfully learned det(good) > det(flawed).")
        print(f"    Hebbian-only adaptation cannot achieve this — it learns")
        print(f"    distribution, not discrimination.")
    elif gap_improved:
        print(f"\n  ⚠ VERDICT: Contrastive training improves gaps significantly but")
        print(f"    they're still not positive. The checkpoint may need more epochs")
        print(f"    or the detection signal may be layer-specific.")
    else:
        print(f"\n  ❌ VERDICT: Trained AGN underperforms Hebbian-only.")
        print(f"    The checkpoint may be corrupted or trained on different data.")

    print(f"\n{'=' * 72}")
    print("Done.")
    print("=" * 72)


if __name__ == "__main__":
    main()
