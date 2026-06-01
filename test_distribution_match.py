"""
Distribution Match Test: Adapt on prompts vs adapt on generated texts.

Previously, Hebbian adaptation used short prompt texts but evaluation measured
detection gaps on full generated outputs — a distribution mismatch.

This test compares:
  Condition A: Adapt on prompts → evaluate on generated texts (mismatched)
  Condition B: Adapt on generated texts → evaluate on generated texts (matched)

Both use repulsion=0.3 for orthogonal patterns. Online_learning is disabled
during evaluation to prevent measurement artifact.

Usage:
  python test_distribution_match.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
import time
from transformers import AutoModelForCausalLM, AutoTokenizer
from glial_layer import AGNWrapper

# ── Config ──────────────────────────────────────────────────────────
INJECT_LAYERS = [0, 6, 12, 18, 23]
VIEWPORT_DIM = 2048
NUM_PATTERNS = 4
ADAPT_STEPS = 60
HEBBIAN_LR = 0.005
REPULSION = 0.3  # Orthogonal patterns for both conditions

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


def run_condition(label, adapt_on_what, model, tok, all_indices,
                  prompts_per_cat, cats, ds, seed=42):
    """
    Run Hebbian adaptation then evaluate detection gap.

    Args:
        adapt_on_what: 'prompts' or 'generated'
            'prompts': adapt on short prompt texts (mismatched distribution)
            'generated': adapt on the same good/flawed generated texts that
                         are used for evaluation (matched distribution)
    """
    print(f"\n{'=' * 72}")
    print(f"  ADAPT ON {adapt_on_what.upper()} {label}")
    print(f"{'=' * 72}")

    torch.manual_seed(seed)

    # ── Create AGN ─────────────────────────────────────────────
    agn = AGNWrapper(model, num_patterns=NUM_PATTERNS,
                     inject_at_layers=INJECT_LAYERS,
                     viewport_dim=VIEWPORT_DIM)
    agn._sync_agn_device()
    reinitialize_patterns(agn)

    # Pre-adaptation self-similarity
    pre_self_sims = {}
    for li, layer_idx in enumerate(INJECT_LAYERS):
        p = agn.agn.glial_layers[li].pattern_detector.pattern_vectors.data
        pre_self_sims[f"L{layer_idx}"] = compute_self_similarity(p)

    # ── Hebbian adaptation ─────────────────────────────────────
    print(f"\n  Adapting ({ADAPT_STEPS} steps, repulsion={REPULSION})...")
    agn.enable_online_learning(lr=HEBBIAN_LR,
                                repulsion_strength=REPULSION)
    t0 = time.perf_counter()

    for step in range(ADAPT_STEPS):
        if adapt_on_what == 'prompts':
            # Old: adapt on short prompt texts
            text = ds['prompts'][step % len(ds['prompts'])]
        else:
            # New: adapt on generated texts (alternate good/flawed)
            idx = step % len(all_indices)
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

    print(f"\n  Pattern self-sim (init ~0.01, target < 0.01 with repulsion):")
    for li, layer_idx in enumerate(INJECT_LAYERS):
        pre = pre_self_sims[f"L{layer_idx}"]
        post = post_self_sims[f"L{layer_idx}"]
        state = "orthogonal" if post < 0.01 else "collapsed"
        print(f"    L{layer_idx}: {pre:.4f} -> {post:.4f} ({state})")

    # ── EVALUATION (disable online_learning to avoid measurement artifact) ──
    print(f"\n  Disabling online_learning for clean measurement...")
    agn.disable_online_learning()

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

    # Per-layer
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

    # Per-layer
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
    print("DISTRIBUTION MATCH TEST")
    print("Adapt on prompts vs adapt on generated texts")
    print("=" * 72)

    print(f"\n  Device: {DEVICE}")
    print(f"  Repulsion: {REPULSION}")
    print(f"  Adaptation steps: {ADAPT_STEPS}")

    # ── Load dataset ───────────────────────────────────────────
    print(f"\n[0] Loading cross-architecture dataset...")
    ds_path = "/tmp/cross_arch_dataset.pt"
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
    for adapt_on in ['prompts', 'generated']:
        r = run_condition(f"(repul={REPULSION})", adapt_on, model, tok,
                           all_indices, prompts_per_cat, cats, ds)
        results[adapt_on] = r

    # ── Cross-comparison ───────────────────────────────────────
    print(f"\n{'=' * 72}")
    print("CROSS-COMPARISON: PROMPTS vs GENERATED TEXT ADAPTATION")
    print(f"{'=' * 72}")

    old = results['prompts']
    new = results['generated']

    print(f"\n  {'Metric':<35s}  {'On Prompts':>14s}  {'On Generated':>14s}  "
          f"{'Change':>12s}")
    print(f"  {'-' * 35}  {'-' * 14}  {'-' * 14}  {'-' * 12}")

    metrics = [
        ('Mean gap', old['mean_gap'], new['mean_gap']),
        ('Positive count', f"{old['pos_count']}/{old['total_count']}",
         f"{new['pos_count']}/{new['total_count']}", new['pos_count'] - old['pos_count']),
        ('Gap std', old['gap_std'], new['gap_std']),
    ]

    for m in metrics:
        name = m[0]
        if name == 'Positive count':
            print(f"  {name:<35s}  {m[1]:>14s}  {m[2]:>14s}  {m[3]:+11d}")
        else:
            b, o = m[1], m[2]
            change = o - b
            arrow = "↑ better" if change > 0 and name == 'Mean gap' else \
                    "↓ worse" if change < 0 and name == 'Mean gap' else \
                    "↑ better" if change < 0 and name == 'Gap std' else \
                    "↓ worse"
            print(f"  {name:<35s}  {b:>+14.6f}  {o:>+14.6f}  {change:>+11.6f} {arrow}")

    # Per-layer comparison
    print(f"\n  Per-layer gap comparison:")
    print(f"  {'Layer':<10s}  {'Prompts gap':>14s}  {'Generated gap':>14s}  "
          f"{'Change':>12s}")
    print(f"  {'-' * 10}  {'-' * 14}  {'-' * 14}  {'-' * 12}")

    for layer in INJECT_LAYERS:
        b_gap = old['layer_gaps'].get(layer, 0)
        o_gap = new['layer_gaps'].get(layer, 0)
        print(f"  L{layer:<2d}         {b_gap:>+13.6f}  {o_gap:>+13.6f}  "
              f"{o_gap - b_gap:>+11.6f}")

    # ── Verdict ────────────────────────────────────────────────
    print(f"\n{'=' * 72}")
    print("VERDICT")
    print(f"{'=' * 72}")

    gap_improved = new['mean_gap'] > old['mean_gap']
    pos_improved = new['pos_count'] > old['pos_count']
    absolute_positive = new['mean_gap'] > 0

    print(f"\n  Does adapting on generated text improve detection?")
    print(f"    Mean gap:  {new['mean_gap']:+.6f} vs {old['mean_gap']:+.6f} "
          f"({'IMPROVED' if gap_improved else 'DEGRADED'})")
    print(f"    Positive:  {new['pos_count']}/{new['total_count']} vs "
          f"{old['pos_count']}/{old['total_count']} "
          f"({'IMPROVED' if pos_improved else 'DEGRADED'})")

    if gap_improved and absolute_positive:
        print(f"\n  ✓ VERDICT: Adapting on generated texts produces POSITIVE gaps.")
        print(f"    The distribution match was critical — the AGN learns quality")
        print(f"    detection only when it sees the same type of text it evaluates on.")
    elif gap_improved and not absolute_positive:
        print(f"\n  ⚠ VERDICT: Adapting on generated texts improves gaps but")
        print(f"    they're still negative. More adaptation or contrastive")
        print(f"    training may be needed to flip the sign.")
    else:
        print(f"\n  ❌ VERDICT: Adapting on generated texts does NOT improve gaps.")
        print(f"    The distribution mismatch was not the limiting factor.")

    print(f"\n  Online_learning was disabled during evaluation — these are")
    print(f"  clean post-adaptation measurements without artifact.")

    print(f"\n{'=' * 72}")
    print("Done.")
    print("=" * 72)


if __name__ == "__main__":
    main()
