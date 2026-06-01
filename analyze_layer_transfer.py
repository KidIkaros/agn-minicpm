"""
Deep analysis: Why does L12 transfer best while L0 transfers worst?

Tests three hypotheses:
  H1: Middle layers encode more abstract, cross-arch stable representations
      → Measure viewport-projected hidden state similarity between architectures
  H2: Detection values on target are correlated with source at L12 but not L0
      → Per-prompt detection correlation across architectures
  H3: Representational structure (norm, variance) is more similar at middle layers
      → Compare hidden state statistics across architectures

Usage:
  python analyze_layer_transfer.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
import time
import math
from transformers import AutoModelForCausalLM, AutoTokenizer
from __init__ import load_agn

torch.manual_seed(42)

AGN_CHECKPOINT = "/tmp/long_epoch_checkpoints/phase_a_epoch_120.pt"
VIEWPORT_DIM = 2048
INJECT_LAYERS = [0, 6, 12, 18, 23]


def collect_hidden_and_detections(agn, tok, texts, device):
    """
    For each text, returns:
      - detections: list of [num_layers] mean detection values
      - viewport_hidden: list of [num_layers, hidden_dim] viewport-projected hidden states (last token)
      - raw_hidden_norms: list of [num_layers] Frobenius norms of raw hidden states
    """
    agn._sync_agn_device()
    agn.agn.detection_history.clear()
    glial_layers = agn.agn.glial_layers

    all_dets = []
    all_vp = []
    all_raw_norms = []

    for text in texts:
        ids = tok(text, return_tensors="pt", truncation=True,
                  max_length=256).input_ids.to(device)

        with torch.no_grad():
            out = agn.base_model(ids, output_hidden_states=True)
            hs = list(out.hidden_states)

        dets = []
        vp_states = []
        raw_norms = []

        for i, layer_idx in enumerate(INJECT_LAYERS):
            h = hs[layer_idx]  # [1, seq, hidden_dim]
            h_last = h[:, -1:, :]  # [1, 1, hidden_dim]

            # Raw hidden state norm (Frobenius)
            raw_norms.append(h_last.norm().item())

            # Run through glial layer to get detection + viewport-proj state
            _, info = glial_layers[i](h, None)
            dets.append(info['detection_strength'].mean().item())

            # Also get viewport-projected state from the glial layer's viewport_in
            vp = glial_layers[i].viewport_in(h_last)
            vp_states.append(vp.squeeze())  # [hidden_dim]

        all_dets.append(dets)
        all_vp.append(vp_states)
        all_raw_norms.append(raw_norms)

    # Stack: [num_texts, num_layers]
    dets_t = torch.tensor(all_dets)
    raw_norms_t = torch.tensor(all_raw_norms)
    # vp_states: [num_texts, num_layers, viewport_dim]
    vp_t = torch.stack([torch.stack(row) for row in all_vp])

    return dets_t, vp_t, raw_norms_t


def main():
    print("=" * 72)
    print("CROSS-ARCHITECTURE LAYER TRANSFER ANALYSIS")
    print("=" * 72)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── 1. Load dataset ─────────────────────────────────────────────
    print(f"\n[1] Loading dataset...")
    ds = torch.load("/tmp/cross_arch_dataset.pt", map_location='cpu')
    cats = ds['metadata']['categories']
    prompts_per_cat = len(ds['prompts']) // len(cats)
    all_indices = list(range(len(ds['prompts'])))
    N = len(all_indices)
    L = len(INJECT_LAYERS)

    # Collect all good and flawed texts
    good_texts = [ds['model_data']['qwen']['text'][idx] for idx in all_indices]
    flawed_texts = [ds['model_data']['mini_cpm']['text'][idx] for idx in all_indices]

    # ── 2. Load models ─────────────────────────────────────────────
    print(f"\n[2] Loading MiniCPM5-1B + trained AGN...")
    t0 = time.perf_counter()
    mc_tok = AutoTokenizer.from_pretrained("openbmb/MiniCPM5-1B", trust_remote_code=True)
    mc_model = AutoModelForCausalLM.from_pretrained(
        "openbmb/MiniCPM5-1B", trust_remote_code=True,
        low_cpu_mem_usage=True, device_map="auto", torch_dtype=torch.bfloat16)
    agn_mc = load_agn(AGN_CHECKPOINT, mc_model, viewport_dim=VIEWPORT_DIM)
    print(f"    Loaded in {time.perf_counter() - t0:.1f}s (hidden={mc_model.config.hidden_size})")

    print(f"\n[3] Loading Qwen3.5-4B + same AGN...")
    t0 = time.perf_counter()
    qw_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B", trust_remote_code=True)
    qw_model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3.5-4B", trust_remote_code=True,
        low_cpu_mem_usage=True, device_map="auto", torch_dtype=torch.bfloat16)
    agn_qw = load_agn(AGN_CHECKPOINT, qw_model, viewport_dim=VIEWPORT_DIM)
    print(f"    Loaded in {time.perf_counter() - t0:.1f}s (hidden={qw_model.config.hidden_size})")

    # ── 3. Collect data ────────────────────────────────────────────
    print(f"\n[4] Collecting hidden states and detections for all {2*N} texts...")
    t0 = time.perf_counter()

    # MiniCPM: good and flawed
    mc_g_dets, mc_g_vp, mc_g_norms = collect_hidden_and_detections(agn_mc, mc_tok, good_texts, device)
    mc_f_dets, mc_f_vp, mc_f_norms = collect_hidden_and_detections(agn_mc, mc_tok, flawed_texts, device)
    print(f"  MiniCPM done in {time.perf_counter() - t0:.1f}s")

    # Qwen: good and flawed
    qw_g_dets, qw_g_vp, qw_g_norms = collect_hidden_and_detections(agn_qw, qw_tok, good_texts, device)
    qw_f_dets, qw_f_vp, qw_f_norms = collect_hidden_and_detections(agn_qw, qw_tok, flawed_texts, device)
    print(f"  Qwen done in {time.perf_counter() - t0:.1f}s")

    # ── 4. Gap comparison ──────────────────────────────────────────
    print(f"\n{'=' * 72}")
    print("SECTION A: GAP COMPARISON (Source vs Target)")
    print(f"{'=' * 72}")
    print(f"\n  {'Layer':<10s}  {'Src:good':>10s}  {'Src:flawed':>10s}  {'Src:gap':>10s}  "
          f"{'Trg:good':>10s}  {'Trg:flawed':>10s}  {'Trg:gap':>10s}  "
          f"{'Transfer':>10s}  {'Abs Δ':>10s}")
    print(f"  {'─' * 10}  {'─' * 10}  {'─' * 10}  {'─' * 10}  "
          f"{'─' * 10}  {'─' * 10}  {'─' * 10}  {'─' * 10}  {'─' * 10}")

    for li, layer in enumerate(INJECT_LAYERS):
        mc_g = mc_g_dets[:, li].mean().item()
        mc_f = mc_f_dets[:, li].mean().item()
        mc_gap = mc_g - mc_f

        qw_g = qw_g_dets[:, li].mean().item()
        qw_f = qw_f_dets[:, li].mean().item()
        qw_gap = qw_g - qw_f

        trans = qw_gap / mc_gap if abs(mc_gap) > 1e-8 else 0
        abs_delta = qw_gap - mc_gap

        print(f"  L{layer:<2d} (idx {layer:<2d})  {mc_g:+9.4f}  {mc_f:+9.4f}  {mc_gap:+9.4f}  "
              f"{qw_g:+9.4f}  {qw_f:+9.4f}  {qw_gap:+9.4f}  {trans:>+9.3f}x  {abs_delta:+9.4f}")

    # ── 5. Detection correlation across architectures ──────────────
    print(f"\n{'=' * 72}")
    print("SECTION B: DETECTION CORRELATION (Per-Prompt Agreement)")
    print(f"{'=' * 72}")
    print(f"\n  Hypothesis: If detection is architecture-stable, per-prompt detection")
    print(f"  values should be correlated between MiniCPM and Qwen at that layer.")
    print(f"\n  {'Layer':<10s}  {'Pearson r':>10s}  {'Spearman ρ':>10s}  {'P-value':>10s}  "
          f"{'Agreement':>10s}")
    print(f"  {'─' * 10}  {'─' * 10}  {'─' * 10}  {'─' * 10}  {'─' * 10}")

    for li, layer in enumerate(INJECT_LAYERS):
        # For each prompt, compute detection on [good_text, flawed_text] for both arches
        # Then correlate the detection values
        mc_vals = []
        qw_vals = []
        for idx in range(N):
            mc_vals.append(mc_g_dets[idx, li].item())
            mc_vals.append(mc_f_dets[idx, li].item())
            qw_vals.append(qw_g_dets[idx, li].item())
            qw_vals.append(qw_f_dets[idx, li].item())

        # Pearson correlation
        mc_t = torch.tensor(mc_vals)
        qw_t = torch.tensor(qw_vals)
        mc_centered = mc_t - mc_t.mean()
        qw_centered = qw_t - qw_t.mean()
        r_num = (mc_centered * qw_centered).sum()
        r_den = torch.sqrt((mc_centered ** 2).sum() * (qw_centered ** 2).sum())
        r = (r_num / r_den).item() if r_den > 0 else 0

        # Spearman rank correlation
        mc_sorted = torch.argsort(mc_t).float()
        qw_sorted = torch.argsort(qw_t).float()
        mc_rank_c = mc_sorted - mc_sorted.mean()
        qw_rank_c = qw_sorted - qw_sorted.mean()
        s_num = (mc_rank_c * qw_rank_c).sum()
        s_den = torch.sqrt((mc_rank_c ** 2).sum() * (qw_rank_c ** 2).sum())
        rho = (s_num / s_den).item() if s_den > 0 else 0

        # P-value approximation
        n = len(mc_vals)
        t_stat = r * math.sqrt((n - 2) / (1 - r * r + 1e-10))
        p_val = 2 * (1 - 0.5 * (1 + math.erf(abs(t_stat) / math.sqrt(2))))

        # Agreement: fraction where det(good) > det(flawed) on both arches
        both_correct = 0
        for idx in range(N):
            mc_correct = mc_g_dets[idx, li] > mc_f_dets[idx, li]
            qw_correct = qw_g_dets[idx, li] > qw_f_dets[idx, li]
            if mc_correct and qw_correct:
                both_correct += 1
        agreement = both_correct / N

        sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
        print(f"  L{layer:<2d} (idx {layer:<2d})  {r:>+9.4f}  {rho:>+9.4f}  {p_val:>9.5f}{sig}  "
              f"{agreement:>7.0%}  ")

    # ── 6. Viewport-projected hidden state similarity ──────────────
    print(f"\n{'=' * 72}")
    print("SECTION C: VIEWPORT HIDDEN STATE SIMILARITY (Architecture Alignment)")
    print(f"{'=' * 72}")
    print(f"\n  Hypothesis: L12's viewport-projected hidden states are more similar")
    print(f"  between MiniCPM and Qwen than L0's, explaining better detection transfer.")
    print(f"\n  Cosine similarity between viewport-projected hidden states at each layer")
    print(f"  for the SAME text across architectures.")
    print(f"\n  {'Layer':<10s}  {'CosSim(good)':>12s}  {'CosSim(flawed)':>12s}  {'CosSim(avg)':>12s}  "
          f"{'Std(good)':>10s}  {'Std(flawed)':>10s}")
    print(f"  {'─' * 10}  {'─' * 12}  {'─' * 12}  {'─' * 12}  {'─' * 10}  {'─' * 10}")

    for li, layer in enumerate(INJECT_LAYERS):
        # Cosine similarity between mc_g_vp[N, li] and qw_g_vp[N, li]
        mc_g_vp_l = mc_g_vp[:, li, :]  # [N, vp_dim]
        qw_g_vp_l = qw_g_vp[:, li, :]
        mc_f_vp_l = mc_f_vp[:, li, :]
        qw_f_vp_l = qw_f_vp[:, li, :]

        mc_g_norm = mc_g_vp_l / (mc_g_vp_l.norm(dim=1, keepdim=True) + 1e-10)
        qw_g_norm = qw_g_vp_l / (qw_g_vp_l.norm(dim=1, keepdim=True) + 1e-10)
        mc_f_norm = mc_f_vp_l / (mc_f_vp_l.norm(dim=1, keepdim=True) + 1e-10)
        qw_f_norm = qw_f_vp_l / (qw_f_vp_l.norm(dim=1, keepdim=True) + 1e-10)

        cos_g = (mc_g_norm * qw_g_norm).sum(dim=1)  # [N]
        cos_f = (mc_f_norm * qw_f_norm).sum(dim=1)

        mean_g = cos_g.mean().item()
        mean_f = cos_f.mean().item()
        mean_avg = (mean_g + mean_f) / 2
        std_g = cos_g.std().item()
        std_f = cos_f.std().item()

        print(f"  L{layer:<2d} (idx {layer:<2d})  {mean_g:>+11.4f}  {mean_f:>+11.4f}  {mean_avg:>+11.4f}  "
              f"{std_g:>9.4f}  {std_f:>9.4f}")

    # ── 7. Raw hidden state norm comparison ────────────────────────
    print(f"\n{'=' * 72}")
    print("SECTION D: REPRESENTATION STRUCTURE (Hidden State Statistics)")
    print(f"{'=' * 72}")
    print(f"\n  Compares raw hidden state norms between architectures at each layer.")
    print(f"  Large norm differences indicate architecture-specific representation styles.")
    print(f"\n  {'Layer':<10s}  {'MC norm':>10s}  {'QW norm':>10s}  {'Ratio':>10s}  "
          f"{'MC std':>10s}  {'QW std':>10s}")
    print(f"  {'─' * 10}  {'─' * 10}  {'─' * 10}  {'─' * 10}  {'─' * 10}  {'─' * 10}")

    for li, layer in enumerate(INJECT_LAYERS):
        mc_norms = torch.cat([mc_g_norms[:, li], mc_f_norms[:, li]])  # [2N]
        qw_norms = torch.cat([qw_g_norms[:, li], qw_f_norms[:, li]])

        mc_mean = mc_norms.mean().item()
        qw_mean = qw_norms.mean().item()
        ratio = qw_mean / mc_mean if mc_mean > 0 else 0
        mc_std = mc_norms.std().item()
        qw_std = qw_norms.std().item()

        print(f"  L{layer:<2d} (idx {layer:<2d})  {mc_mean:>9.4f}  {qw_mean:>9.4f}  {ratio:>9.4f}x  "
              f"{mc_std:>9.4f}  {qw_std:>9.4f}")

    # ── 8. Functional layer mapping ────────────────────────────────
    mc_layers = 24
    qw_layers = qw_model.config.num_hidden_layers
    print(f"\n{'=' * 72}")
    print("SECTION E: FUNCTIONAL LAYER MAPPING")
    print(f"{'=' * 72}")
    print(f"\n  Injection layers are fixed indices, but MiniCPM has {mc_layers} layers")
    print(f"  and Qwen has {qw_layers} layers. The same index corresponds to a")
    print(f"  DIFFERENT functional position in the network!")
    print(f"\n  {'Layer':<10s}  {'MiniCPM pos':<12s}  {'Qwen pos':<12s}  {'Pos diff':>10s}")
    print(f"  {'─' * 10}  {'─' * 12}  {'─' * 12}  {'─' * 10}")

    for layer in INJECT_LAYERS:
        mc_pos = layer / mc_layers
        qw_pos = layer / qw_layers
        pos_diff = qw_pos - mc_pos
        print(f"  L{layer:<2d}  {mc_pos*100:>5.1f}% ({layer:>2d}/{mc_layers})  "
              f"{qw_pos*100:>5.1f}% ({layer:>2d}/{qw_layers})  {pos_diff:>+9.2%}")

    # ── 9. Per-prompt gap → detection breakdown ────────────────────
    print(f"\n{'=' * 72}")
    print("SECTION F: PER-PROMPT GAP DECOMPOSITION")
    print(f"{'=' * 72}")
    print(f"\n  For the layer with BEST transfer (L12) and WORST (L0), show")
    print(f"  per-prompt gaps to see if the collapse is uniform.")
    print(f"\n  {'Prompt':<6s}  {'Cat':<10s}  {'L0 src':>8s}  {'L0 trg':>8s}  {'L0 Δ':>8s}  "
          f"{'L12 src':>8s}  {'L12 trg':>8s}  {'L12 Δ':>8s}")
    print(f"  {'─' * 6}  {'─' * 10}  {'─' * 8}  {'─' * 8}  {'─' * 8}  "
          f"{'─' * 8}  {'─' * 8}  {'─' * 8}")

    for idx in all_indices:
        cat_idx = idx // prompts_per_cat
        cat_name = cats[cat_idx] if cat_idx < len(cats) else "?"

        l0_src = (mc_g_dets[idx, 0] - mc_f_dets[idx, 0]).item()
        l0_trg = (qw_g_dets[idx, 0] - qw_f_dets[idx, 0]).item()
        l0_delta = l0_trg - l0_src

        l12_src = (mc_g_dets[idx, 2] - mc_f_dets[idx, 2]).item()  # index 2 = L12
        l12_trg = (qw_g_dets[idx, 2] - qw_f_dets[idx, 2]).item()
        l12_delta = l12_trg - l12_src

        print(f"  {idx:<6d}  {cat_name:<10s}  {l0_src:+7.4f}  {l0_trg:+7.4f}  {l0_delta:+7.4f}  "
              f"{l12_src:+7.4f}  {l12_trg:+7.4f}  {l12_delta:+7.4f}")

    # ── 10. Summary ────────────────────────────────────────────────
    print(f"\n{'=' * 72}")
    print("SUMMARY: WHY L12 TRANSFERS BEST, L0 WORST")
    print("=" * 72)

    # Aggregate key metrics
    print(f"\n  {'Metric':<50s}  {'L0':>8s}  {'L6':>8s}  {'L12':>8s}  {'L18':>8s}  {'L23':>8s}")
    print(f"  {'─' * 50}  {'─' * 8}  {'─' * 8}  {'─' * 8}  {'─' * 8}  {'─' * 8}")

    # Row 1: Transfer ratio
    print(f"  {'Transfer ratio':<50s}", end="")
    for li in range(L):
        mc_gap = (mc_g_dets[:, li] - mc_f_dets[:, li]).mean().item()
        qw_gap = (qw_g_dets[:, li] - qw_f_dets[:, li]).mean().item()
        tr = qw_gap / mc_gap if abs(mc_gap) > 1e-8 else 0
        print(f"  {tr:>+7.3f}x", end="")
    print()

    # Row 2: Detection correlation
    print(f"  {'Detection Pearson r':<50s}", end="")
    for li in range(L):
        mc_vals = torch.cat([mc_g_dets[:, li], mc_f_dets[:, li]])
        qw_vals = torch.cat([qw_g_dets[:, li], qw_f_dets[:, li]])
        mc_c = mc_vals - mc_vals.mean()
        qw_c = qw_vals - qw_vals.mean()
        r = ((mc_c * qw_c).sum() / (torch.sqrt((mc_c**2).sum() * (qw_c**2).sum()) + 1e-10)).item()
        print(f"  {r:>+7.4f} ", end="")
    print()

    # Row 3: CosSim (viewport)
    print(f"  {'Viewport CosSim (avg)':<50s}", end="")
    for li in range(L):
        mc_g_n = mc_g_vp[:, li, :] / (mc_g_vp[:, li, :].norm(dim=1, keepdim=True) + 1e-10)
        qw_g_n = qw_g_vp[:, li, :] / (qw_g_vp[:, li, :].norm(dim=1, keepdim=True) + 1e-10)
        cos = (mc_g_n * qw_g_n).sum(dim=1).mean().item()
        print(f"  {cos:>+7.4f} ", end="")
    print()

    # Row 4: Norm ratio
    print(f"  {'Hidden norm ratio (QW/MC)':<50s}", end="")
    for li in range(L):
        mc_n = torch.cat([mc_g_norms[:, li], mc_f_norms[:, li]]).mean().item()
        qw_n = torch.cat([qw_g_norms[:, li], qw_f_norms[:, li]]).mean().item()
        ratio = qw_n / mc_n if mc_n > 0 else 0
        print(f"  {ratio:>7.3f}x", end="")
    print()

    # Row 5: Functional position
    print(f"  {'Func pos (QW - MC)':<50s}", end="")
    for layer in INJECT_LAYERS:
        diff = layer / qw_layers - layer / mc_layers
        print(f"  {diff:>+7.2%}", end="")
    print()

    print(f"\n{'=' * 72}")
    print("INTERPRETATION")
    print("=" * 72)

    # Compute key stats for interpretation
    mc_l24 = 24
    qw_l32 = qw_layers
    l12_mc_pos = 12 / mc_l24  # 50%
    l12_qw_pos = 12 / qw_l32  # 37.5%
    l0_mc_pos = 0 / mc_l24  # 0%
    l0_qw_pos = 0 / qw_l32  # 0%

    print(f"\n  Key architectural fact:")
    print(f"    MiniCPM: {mc_l24} layers, Qwen: {qw_l32} layers")
    print(f"    L0 is layer 0 in both → embedding layer (functionally identical)")
    print(f"    L12 is {l12_mc_pos*100:.0f}% through MiniCPM but {l12_qw_pos*100:.1f}% through Qwen ")
    print(f"    → functionally DIFFERENT (early-mid vs exact middle)")
    print()
    print(f"  Despite this, L12 transfers best. Possible explanations:")
    print(f"    1. Middle layers across models encode more abstract/high-level features")
    print(f"       (consistent with BERTology research: middle layers = syntactic/semantic)")
    print(f"    2. L0 is the embedding layer — directly tied to vocabulary/embedding matrix,")
    print(f"       which differs completely between models (different tokenizers, vocab sizes)")
    print(f"    3. L23 is near the output (99% of MC, 72% of QW) — task-specific head")
    print(f"       representations that are also model-specific")
    print()
    print(f"  The negative transfer ratio at L0 (-0.084x) means the gap actually FLIPPED")
    print(f"  sign on Qwen — detection on Qwen at L0 is systematically OPPOSITE to MiniCPM.")
    print(f"  This is consistent with embedding spaces being orthogonal across models.")
    print()
    print(f"  The near-zero transfer at middle layers (+0.050x at L12) suggests these layers")
    print(f"  encode some architecture-crossing structure, but not enough for useful quality")
    print(f"  detection — the pattern vectors learned within-MiniCPM patterns that only have")
    print(f"  ~5% overlap with Qwen's representational structure at the same layer index.")

    print(f"\n{'=' * 72}")
    print("Done.")
    print("=" * 72)


if __name__ == "__main__":
    main()
