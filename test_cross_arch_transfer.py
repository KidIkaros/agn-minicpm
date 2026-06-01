"""
Phase 3: Test cross-architecture AGN transfer — MiniCPM (trained) → Qwen (target).

Loads the vp=2048 quality-detection AGN (trained on MiniCPM hidden states to
distinguish Qwen's "good" from MiniCPM's "flawed" patterns) and evaluates
whether the detection generalizes to Qwen's hidden states.

Tests 4 scenarios per prompt:
  A: Qwen text → MiniCPM forward  (source: known "good" from training)
  B: MiniCPM text → MiniCPM forward (source: known "flawed" from training)
  ── Architecture transfer ──
  C: Qwen text → Qwen forward     (cross-arch: does "good" detection transfer?)
  D: MiniCPM text → Qwen forward   (cross-arch: does "flawed" detection transfer?)

If the pattern vectors encode abstract quality features (not architecture-specific
hidden state artifacts), gaps should remain positive for C > D.

Usage:
  python test_cross_arch_transfer.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
import time
from transformers import AutoModelForCausalLM, AutoTokenizer
from __init__ import load_agn

torch.manual_seed(42)

# ── Config ──────────────────────────────────────────────────────────
AGN_CHECKPOINT = "/tmp/long_epoch_checkpoints/phase_a_epoch_120.pt"
VIEWPORT_DIM = 2048
INJECT_LAYERS = [0, 6, 12, 18, 23]


# ── Helpers ─────────────────────────────────────────────────────────
def compute_detections(agn_wrapper, input_ids):
    """Per-layer detection strengths. Returns list of floats (one per inject layer)."""
    agn_wrapper._sync_agn_device()
    agn_wrapper.agn.detection_history.clear()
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


def measure_gap(agn, tok, good_text, flawed_text, device):
    """Measure detection gap: mean_det(good) - mean_det(flawed).
    Returns (gap, mean_good_det, mean_flawed_det, good_layer_dets, flawed_layer_dets)."""
    agn.eval()
    good_ids = tok(good_text, return_tensors="pt", truncation=True,
                   max_length=256).input_ids.to(device)
    flawed_ids = tok(flawed_text, return_tensors="pt", truncation=True,
                     max_length=256).input_ids.to(device)
    g_dets = compute_detections(agn, good_ids)
    f_dets = compute_detections(agn, flawed_ids)
    mean_g = sum(g_dets) / len(g_dets)
    mean_f = sum(f_dets) / len(f_dets)
    return mean_g - mean_f, mean_g, mean_f, g_dets, f_dets


# ── Main ────────────────────────────────────────────────────────────
def main():
    print("=" * 72)
    print("PHASE 3: CROSS-ARCHITECTURE AGN TRANSFER")
    print(f"  AGN: {AGN_CHECKPOINT}")
    print(f"  Viewport: {VIEWPORT_DIM}")
    print("=" * 72)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── 1. Load dataset ─────────────────────────────────────────────
    print(f"\n[1] Loading cross-architecture dataset...")
    ds = torch.load("/tmp/cross_arch_dataset.pt", map_location='cpu')
    cats = ds['metadata']['categories']
    prompts_per_cat = len(ds['prompts']) // len(cats)
    all_indices = list(range(len(ds['prompts'])))
    print(f"    {len(all_indices)} prompts across {len(cats)} categories")

    # ── 2. Load MiniCPM + trained AGN (baseline) ────────────────────
    print(f"\n[2] Loading MiniCPM5-1B...")
    t0 = time.perf_counter()
    minicpm_tok = AutoTokenizer.from_pretrained(
        "openbmb/MiniCPM5-1B", trust_remote_code=True)
    minicpm_model = AutoModelForCausalLM.from_pretrained(
        "openbmb/MiniCPM5-1B", trust_remote_code=True,
        low_cpu_mem_usage=True, device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    print(f"    Loaded in {time.perf_counter() - t0:.1f}s (hidden={minicpm_model.config.hidden_size})")

    print(f"    Loading trained AGN onto MiniCPM (viewport={VIEWPORT_DIM})...")
    t0 = time.perf_counter()
    agn_minicpm = load_agn(AGN_CHECKPOINT, minicpm_model, viewport_dim=VIEWPORT_DIM)
    print(f"    Loaded in {time.perf_counter() - t0:.1f}s")

    # ── 3. Load Qwen + same AGN (cross-arch transfer) ──────────────
    print(f"\n[3] Loading Qwen3.5-4B...")
    t0 = time.perf_counter()
    qwen_tok = AutoTokenizer.from_pretrained(
        "Qwen/Qwen3.5-4B", trust_remote_code=True)
    qwen_model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3.5-4B", trust_remote_code=True,
        low_cpu_mem_usage=True, device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    print(f"    Loaded in {time.perf_counter() - t0:.1f}s (hidden={qwen_model.config.hidden_size})")

    print(f"    Loading SAME AGN onto Qwen (viewport={VIEWPORT_DIM})...")
    t0 = time.perf_counter()
    agn_qwen = load_agn(AGN_CHECKPOINT, qwen_model, viewport_dim=VIEWPORT_DIM)
    print(f"    Loaded in {time.perf_counter() - t0:.1f}s")

    # ── 4. Full evaluation ──────────────────────────────────────────
    print(f"\n[4] Cross-architecture evaluation ({len(all_indices)} prompts)")
    print(f"\n    {'Prompt':<6s}  {'Category':<10s}  {'MC→det (src)':>12s}  {'QW→det (src)':>12s}  "
          f"{'MC→det (trg)':>12s}  {'QW→det (trg)':>12s}  {'Src gap':>10s}  {'Trg gap':>10s}  "
          f"{'Transfer':>8s}")
    print(f"    {'─' * 6}  {'─' * 10}  {'─' * 12}  {'─' * 12}  "
          f"{'─' * 12}  {'─' * 12}  {'─' * 10}  {'─' * 10}  {'─' * 8}")

    per_layer_src = []
    per_layer_trg = []
    rows = []

    for idx in all_indices:
        good_text = ds['model_data']['qwen']['text'][idx]
        flawed_text = ds['model_data']['mini_cpm']['text'][idx]
        cat_idx = idx // prompts_per_cat
        cat_name = cats[cat_idx] if cat_idx < len(cats) else "?"

        # Baseline: MiniCPM architecture
        gap_src, mg_src, mf_src, gd_src, fd_src = measure_gap(
            agn_minicpm, minicpm_tok, good_text, flawed_text, device)

        # Transfer: Qwen architecture
        gap_trg, mg_trg, mf_trg, gd_trg, fd_trg = measure_gap(
            agn_qwen, qwen_tok, good_text, flawed_text, device)

        per_layer_src.append((gd_src, fd_src))
        per_layer_trg.append((gd_trg, fd_trg))

        transfer_ok = "✅" if gap_trg > 0 else "⚠️"
        rows.append((idx, cat_name, mf_src, mg_src, mf_trg, mg_trg, gap_src, gap_trg, transfer_ok))

        if len(rows) % 3 == 0 or idx == all_indices[-1]:
            for r in rows[-3:]:
                print(f"    {r[0]:<6d}  {r[1]:<10s}  {r[2]:+10.4f}  {r[3]:+10.4f}  "
                      f"{r[4]:+10.4f}  {r[5]:+10.4f}  {r[6]:+10.4f}  {r[7]:+10.4f}  {r[8]:>8s}")

    # ── 5. Aggregate analysis ──────────────────────────────────────
    print(f"\n{'─' * 72}")
    print("AGGREGATE ANALYSIS")
    print(f"{'─' * 72}")

    src_gaps = [r[6] for r in rows]
    trg_gaps = [r[7] for r in rows]
    src_pos = sum(1 for g in src_gaps if g > 0)
    trg_pos = sum(1 for g in trg_gaps if g > 0)

    mean_src = sum(src_gaps) / len(src_gaps)
    mean_trg = sum(trg_gaps) / len(trg_gaps)

    print(f"\n  Per-category transfer:")
    print(f"    {'Category':<12s}  {'Src mean':>10s}  {'Src pos':>8s}  {'Trg mean':>10s}  "
          f"{'Trg pos':>8s}  {'Change':>10s}")
    print(f"    {'─' * 12}  {'─' * 10}  {'─' * 8}  {'─' * 10}  {'─' * 8}  {'─' * 10}")

    for cat_idx, cat_name in enumerate(cats):
        start = cat_idx * prompts_per_cat
        end = start + prompts_per_cat
        cat_src_gaps = [r[6] for r in rows[start:end]]
        cat_trg_gaps = [r[7] for r in rows[start:end]]

        cat_src_mean = sum(cat_src_gaps) / len(cat_src_gaps)
        cat_trg_mean = sum(cat_trg_gaps) / len(cat_trg_gaps)
        cat_src_pos = sum(1 for g in cat_src_gaps if g > 0)
        cat_trg_pos = sum(1 for g in cat_trg_gaps if g > 0)
        change = cat_trg_mean - cat_src_mean

        print(f"    {cat_name:<12s}  {cat_src_mean:+9.4f}  {cat_src_pos}/{len(cat_src_gaps):>4d}  "
              f"{cat_trg_mean:+9.4f}  {cat_trg_pos}/{len(cat_trg_gaps):>4d}  {change:+9.4f}")

    transfer_ratio = mean_trg / mean_src if abs(mean_src) > 1e-8 else 0
    print(f"\n  Overall:")
    print(f"    Source (MiniCPM arch): mean_gap={mean_src:+.4f}  ({src_pos}/{len(src_gaps)} positive)")
    print(f"    Target (Qwen arch):    mean_gap={mean_trg:+.4f}  ({trg_pos}/{len(trg_gaps)} positive)")
    print(f"    Transfer ratio: {transfer_ratio:.3f}x")

    if transfer_ratio > 0.5:
        print(f"    ✅ VERDICT: Quality detection transfers well across architectures")
    elif transfer_ratio > 0.2:
        print(f"    ⚠ VERDICT: Quality detection partially transfers (moderate degradation)")
    elif transfer_ratio > 0:
        print(f"    ⚠ VERDICT: Quality detection transfers poorly — strong architecture-specific bias")
    else:
        print(f"    ❌ VERDICT: Quality detection does NOT transfer — negative gap on target")

    # ── 6. Per-layer transfer analysis ──────────────────────────────
    print(f"\n{'─' * 72}")
    print("PER-LAYER CROSS-ARCHITECTURE ANALYSIS")
    print(f"{'─' * 72}")
    print(f"\n    {'Layer':<10s}  {'Src mean gap':>12s}  {'Trg mean gap':>12s}  "
          f"{'Transfer':>10s}  {'Importance(src)':>14s}")
    print(f"    {'─' * 10}  {'─' * 12}  {'─' * 12}  {'─' * 10}  {'─' * 14}")

    layer_gaps_src = {l: [] for l in INJECT_LAYERS}
    layer_gaps_trg = {l: [] for l in INJECT_LAYERS}

    for idx in range(len(all_indices)):
        gd_src, fd_src = per_layer_src[idx]
        gd_trg, fd_trg = per_layer_trg[idx]
        for li, layer in enumerate(INJECT_LAYERS):
            layer_gaps_src[layer].append(gd_src[li] - fd_src[li])
            layer_gaps_trg[layer].append(gd_trg[li] - fd_trg[li])

    total_abs_src = sum(abs(sum(layer_gaps_src[l]) / len(layer_gaps_src[l])) for l in INJECT_LAYERS)
    total_abs_trg = sum(abs(sum(layer_gaps_trg[l]) / len(layer_gaps_trg[l])) for l in INJECT_LAYERS)

    for layer in INJECT_LAYERS:
        src_lg = sum(layer_gaps_src[layer]) / len(layer_gaps_src[layer])
        trg_lg = sum(layer_gaps_trg[layer]) / len(layer_gaps_trg[layer])
        src_imp = abs(src_lg) / total_abs_src if total_abs_src > 0 else 0
        layer_transfer = trg_lg / src_lg if abs(src_lg) > 1e-8 else 0
        print(f"    L{layer:<2d} (idx {layer:<2d})  {src_lg:+11.4f}  {trg_lg:+11.4f}  "
              f"{layer_transfer:>+9.3f}x  {src_imp:>12.1%}")

    # ── 7. Best/worst transfer prompts ─────────────────────────────
    print(f"\n{'─' * 72}")
    print("BEST AND WORST TRANSFERRING PROMPTS")
    print(f"{'─' * 72}")

    transfer_quality = [(r[0], r[7] - r[6], r[1], ds['prompts'][r[0]][:80])
                        for r in rows]
    transfer_quality.sort(key=lambda x: x[1], reverse=True)

    print(f"\n  Top 3 best transferring (largest improvement on Qwen):")
    for idx, delta, cat, prompt in transfer_quality[:3]:
        print(f"    [{cat}] Prompt {idx}: Δ{delta:+.4f} — \"{prompt}...\"")

    print(f"\n  Bottom 3 worst transferring (largest degradation on Qwen):")
    for idx, delta, cat, prompt in transfer_quality[-3:]:
        print(f"    [{cat}] Prompt {idx}: Δ{delta:+.4f} — \"{prompt}...\"")

    print(f"\n{'=' * 72}")
    print("PHASE 3 COMPLETE")
    print("=" * 72)


if __name__ == "__main__":
    main()
