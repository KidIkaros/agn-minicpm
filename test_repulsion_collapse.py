"""
Repulsion Term Test: Does it prevent pattern collapse?

Runs Hebbian adaptation with and without repulsion on real MiniCPM hidden states,
comparing the final self-similarity of pattern vectors.

Without repulsion (baseline): all patterns converge to same mode -> self-sim ~1.0
With repulsion: patterns spread out -> self-sim << 1.0

Usage:
  python test_repulsion_collapse.py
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
ADAPT_STEPS = 60  # Hebbian steps (each = ~40 tokens of model output)
HEBBIAN_LR = 0.005
REPULSION_STRENGTHS = [0.0, 0.3, 1.0]  # None, moderate, strong

PROMPTS = [
    "The theory of evolution by natural selection explains",
    "To solve this math problem, let's think step by step:\nIf x + 5 = 12",
    "A black hole forms when a massive star collapses",
    "In Python, a decorator is a function that",
    "The Renaissance period in European history began",
    "In machine learning, overfitting occurs when",
    "The moral philosophy of utilitarianism argues that",
    "The process of cellular respiration converts",
    "The function f(x) = x^2 + 3x - 4 has roots at",
    "The key difference between causation and correlation is",
]


def compute_self_similarity(patterns):
    """Compute mean pairwise cosine similarity among pattern vectors."""
    p_norm = torch.nn.functional.normalize(patterns, dim=-1)
    sim_matrix = torch.mm(p_norm, p_norm.t())
    n = sim_matrix.shape[0]
    vals = []
    for i in range(n):
        for j in range(i + 1, n):
            vals.append(sim_matrix[i, j].item())
    return sum(vals) / len(vals) if vals else 0.0


def run_repulsion_test(repulsion_strength, model, tok, model_device, seed=42):
    """Run Hebbian adaptation with given repulsion strength, return final self-sim."""
    torch.manual_seed(seed)

    agn = AGNWrapper(model, num_patterns=NUM_PATTERNS,
                     inject_at_layers=INJECT_LAYERS,
                     viewport_dim=VIEWPORT_DIM)
    agn._sync_agn_device()

    # Re-initialize patterns to be the same across all runs
    for glial_layer in agn.agn.glial_layers:
        nn_mod = glial_layer.pattern_detector
        nn_mod.pattern_vectors.data = torch.randn_like(nn_mod.pattern_vectors) * 0.02
        nn_mod.pattern_vectors.data = torch.nn.functional.normalize(
            nn_mod.pattern_vectors.data, dim=-1)

    # Save initial self-similarity (keys use actual layer indices: L0, L6, etc.)
    init_self_sims = {}
    for li, layer_idx in enumerate(INJECT_LAYERS):
        p = agn.agn.glial_layers[li].pattern_detector.pattern_vectors.data
        init_self_sims[f"L{layer_idx}"] = compute_self_similarity(p)

    # Enable online learning with repulsion (or without)
    agn.enable_online_learning(lr=HEBBIAN_LR,
                                repulsion_strength=repulsion_strength)

    # Run adaptation steps
    for step in range(ADAPT_STEPS):
        prompt = PROMPTS[step % len(PROMPTS)]
        input_ids = tok(prompt, return_tensors="pt",
                        truncation=True, max_length=128).input_ids
        if input_ids.device != model_device:
            input_ids = input_ids.to(model_device)

        pre_metrics = agn.hebbian_adapt_step(
            input_ids, lr=HEBBIAN_LR,
            repulsion_strength=repulsion_strength)

    # Measure final self-similarity (keys use actual layer indices)
    final_self_sims = {}
    for li, layer_idx in enumerate(INJECT_LAYERS):
        p = agn.agn.glial_layers[li].pattern_detector.pattern_vectors.data
        final_self_sims[f"L{layer_idx}"] = {
            'self_sim': compute_self_similarity(p),
            'norms': [p[i].norm().item() for i in range(NUM_PATTERNS)],
        }

    # Get final pairwise sim from last hebbian metrics
    pair_sims = {}
    for li, layer_idx in enumerate(INJECT_LAYERS):
        pm = agn.agn.glial_layers[li]._last_hebbian_metrics
        pair_sims[f"L{layer_idx}"] = pm.get('mean_pairwise_sim', 0.0)

    # Clean up hooks to avoid stale hook accumulation across test runs
    agn.remove_hooks()

    return {
        'repulsion_strength': repulsion_strength,
        'init_self_sims': init_self_sims,
        'final_self_sims': final_self_sims,
        'pair_sims': pair_sims,
    }


def main():
    print("=" * 72)
    print("REPULSION TEST: Does repulsion prevent pattern collapse?")
    print("=" * 72)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n  Device: {device}")
    print(f"  Hebbian LR: {HEBBIAN_LR}")
    print(f"  Adaptation steps: {ADAPT_STEPS}")
    print(f"  Repulsion strengths to test: {REPULSION_STRENGTHS}")

    # Load model once
    print(f"\n[0] Loading MiniCPM5-1B...")
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(
        "openbmb/MiniCPM5-1B", trust_remote_code=True, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(
        "openbmb/MiniCPM5-1B", trust_remote_code=True,
        low_cpu_mem_usage=True, device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model_device = next(model.parameters()).device
    print(f"    Loaded in {time.perf_counter() - t0:.1f}s")

    # Run for each repulsion strength
    results = {}
    for repul in REPULSION_STRENGTHS:
        label = "NO REPULSION" if repul == 0.0 else f"REPULSION={repul}"
        print(f"\n{'=' * 72}")
        print(f"  {label}")
        print(f"{'=' * 72}")

        r = run_repulsion_test(repul, model, tok, model_device, seed=42)
        results[repul] = r

        # Print final self-similarities
        print(f"\n  {'Layer':<10s}  {'Init Self-Sim':>15s}  {'Final Self-Sim':>17s}  "
              f"{'Pairwise Sim':>15s}  {'Norms':>20s}")
        print(f"  {'-' * 10}  {'-' * 15}  {'-' * 17}  {'-' * 15}  {'-' * 20}")

        for li, layer_idx in enumerate(INJECT_LAYERS):
            key = f"L{layer_idx}"
            init_s = r['init_self_sims'][key]
            final_s = r['final_self_sims'][key]['self_sim']
            pair_s = r['pair_sims'][key]
            norms = r['final_self_sims'][key]['norms']
            norm_str = f"[{norms[0]:.3f},..,{norms[-1]:.3f}]"
            print(f"  {key:<10s}  {init_s:>13.6f}  {final_s:>15.6f}  "
                  f"{pair_s:>13.6f}  {norm_str:>20s}")

        # Verdict for this run (use actual layer index keys)
        layer_keys_local = [f"L{idx}" for idx in INJECT_LAYERS]
        mean_final = sum(r['final_self_sims'][k]['self_sim']
                        for k in layer_keys_local) / len(layer_keys_local)
        if repul == 0.0:
            print(f"\n  → Baseline: mean final self-sim = {mean_final:.4f}")
            print(f"    {'Collapsed' if mean_final > 0.8 else 'Not collapsed'}")
        else:
            print(f"\n  → Repulsion={repul}: mean final self-sim = {mean_final:.4f}")
            print(f"    {'Prevented collapse' if mean_final < 0.8 else 'Still collapsed'}")

    # ── Cross-repulsion comparison ──────────────────────────────
    print(f"\n{'=' * 72}")
    print("CROSS-REPULSION COMPARISON")
    print(f"{'=' * 72}")

    print(f"\n  {'Repulsion':<14s}  ", end="")
    for repul in REPULSION_STRENGTHS:
        if repul == 0.0:
            print(f"{'None':>16s}", end=" ")
        else:
            print(f"{f'Repul={repul}':>16s}", end=" ")
    print()

    print(f"  {'-' * 14}  ", end="")
    for _ in REPULSION_STRENGTHS:
        print(f"{'-' * 16} ", end="")
    print()

    for li, layer_idx in enumerate(INJECT_LAYERS):
        key = f"L{layer_idx}"
        print(f"  {key:<14s}  ", end="")
        for repul in REPULSION_STRENGTHS:
            val = results[repul]['final_self_sims'][key]['self_sim']
            print(f"{val:>14.4f}    ", end="")
        print()

    # Overall summary
    layer_keys = [f"L{idx}" for idx in INJECT_LAYERS]

    print(f"\n{'─' * 72}")
    print(f"  MEAN across all layers:")
    print(f"  {'Repulsion':<14s}  ", end="")
    for repul in REPULSION_STRENGTHS:
        if repul == 0.0:
            print(f"{'None':>16s}", end=" ")
        else:
            print(f"{f'Repul={repul}':>16s}", end=" ")
    print()

    print(f"  {'─' * 14}  ", end="")
    for _ in REPULSION_STRENGTHS:
        print(f"{'-' * 16} ", end="")
    print()

    print(f"  {'Mean Self-Sim':<14s}  ", end="")
    for repul in REPULSION_STRENGTHS:
        vals = [results[repul]['final_self_sims'][k]['self_sim']
                for k in layer_keys]
        mean_v = sum(vals) / len(vals)
        print(f"{mean_v:>14.4f}    ", end="")
    print()

    print(f"  {'Pairwise Sim':<14s}  ", end="")
    for repul in REPULSION_STRENGTHS:
        vals = [results[repul]['pair_sims'][k]
                for k in layer_keys]
        mean_v = sum(vals) / len(vals)
        print(f"{mean_v:>14.4f}    ", end="")
    print()

    # ── Verdict ─────────────────────────────────────────────────
    print(f"\n{'=' * 72}")
    print("VERDICT")
    print(f"{'=' * 72}")

    base_vals = [results[0.0]['final_self_sims'][k]['self_sim']
                 for k in layer_keys]
    base_mean = sum(base_vals) / len(base_vals)

    for repul in [r for r in REPULSION_STRENGTHS if r > 0.0]:
        rep_vals = [results[repul]['final_self_sims'][k]['self_sim']
                    for k in layer_keys]
        rep_mean = sum(rep_vals) / len(rep_vals)

        collapse_prevented = rep_mean < base_mean * 0.5  # At least 50% reduction
        print(f"\n  Repulsion={repul}:")
        print(f"    No repulsion mean:     {base_mean:.4f}")
        print(f"    With repulsion mean:   {rep_mean:.4f}")
        print(f"    Reduction:             {((base_mean - rep_mean) / max(base_mean, 0.001) * 100):.1f}%")
        print(f"    Collapse prevented:    {'YES' if collapse_prevented else 'NO'}")

    # Final verdict
    best_repul = None
    best_reduction = 0.0
    for repul in [r for r in REPULSION_STRENGTHS if r > 0.0]:
        rep_vals = [results[repul]['final_self_sims'][k]['self_sim']
                    for k in layer_keys]
        rep_mean = sum(rep_vals) / len(rep_vals)
        reduction = (base_mean - rep_mean) / max(base_mean, 0.001)
        if reduction > best_reduction:
            best_reduction = reduction
            best_repul = repul

    print(f"\n  {'─' * 72}")
    print(f"  Best repulsion strength: {best_repul}")
    print(f"  Best self-sim reduction: {best_reduction * 100:.1f}%")
    if best_reduction > 0.5:
        print(f"  ✓ Repulsion successfully prevents pattern collapse.")
    else:
        print(f"  ⚠ Repulsion reduces but does not fully prevent collapse.")
        print(f"    Consider higher repulsion strength or a different formulation.")

    print(f"\n{'=' * 72}")
    print("Done.")
    print("=" * 72)


if __name__ == "__main__":
    main()
