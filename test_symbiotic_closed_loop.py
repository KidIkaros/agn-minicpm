"""
Full Closed-Loop Symbiotic Test: Online Hebbian Adaptation + Suppression Simultaneously.

The AGN both ADAPTS to MiniCPM's hidden state distribution (via Hebbian learning)
and STEERS it (via suppression) in the same generation step. This creates a
co-adaptive closed loop:

  forward pass -> detect patterns -> suppress -> adapt to suppressed state -> next step

Key questions:
  1. Does suppression still work when pattern vectors are moving?
  2. Does Hebbian adaptation converge when suppression keeps changing the distribution?
  3. Does the system stabilize (steady-state) or oscillate?
  4. Is the combined loop stronger than either alone?

Usage:
  python test_symbiotic_closed_loop.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
import time
from transformers import AutoModelForCausalLM, AutoTokenizer
from __init__ import load_agn
from glial_layer import AGNWrapper, SuppressionConfig

# ── Config ──────────────────────────────────────────────────────────
INJECT_LAYERS = [0, 6, 12, 18, 23]
VIEWPORT_DIM = 2048
NUM_GENERATIONS = 20
MAX_TOKENS = 40
HEBBIAN_LR = 0.005
SUPPRESSION_STRENGTH = 0.3
TEMPERATURE = 0.8
TOP_P = 0.9

PROMPTS = [
    "The theory of evolution by natural selection explains",
    "To solve this math problem, let's think step by step:\nIf x + 5 = 12",
    "The key difference between causation and correlation is",
    "In Python, a decorator is a function that",
    "The moral philosophy of utilitarianism argues that",
    "A black hole forms when a massive star collapses",
    "The Renaissance period in European history began",
    "In machine learning, overfitting occurs when",
    "The process of cellular respiration converts",
    "The function f(x) = x^2 + 3x - 4 has roots at",
]


def cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    a_n = a / (a.norm() + 1e-10)
    b_n = b / (b.norm() + 1e-10)
    return (a_n * b_n).sum().item()


def compute_pattern_convergence(agn, before_patterns):
    """Measure how much pattern vectors changed from before_patterns."""
    deltas = {}
    for i, glial_layer in enumerate(agn.agn.glial_layers):
        layer_idx = agn.inject_at_layers[i]
        patterns_now = glial_layer.pattern_detector.pattern_vectors.data.clone()
        patterns_before = before_patterns[i]
        sims = []
        for p in range(patterns_now.shape[0]):
            sims.append(cosine_similarity(patterns_now[p], patterns_before[p]))
        deltas[f"L{layer_idx}"] = {
            "mean_cossim": sum(sims) / len(sims),
            "min_cossim": min(sims),
            "max_cossim": max(sims),
        }
    return deltas


def measure_current_metrics(agn, input_ids):
    """Run a single AGN forward pass to sample current detection/suppression levels.

    This is needed because generate_with_agn() applies suppression via hooks
    but does NOT populate agn.agn.detection_history or suppression_history -
    those are only populated by the agn() call path.

    Temporarily disables online_learning during measurement to avoid Hebbian
    updates from the measurement pass itself (measurement artifact).
    """
    # Suspend Hebbian to avoid measurement artifact
    was_online = False
    if len(agn.agn.glial_layers) > 0:
        was_online = agn.agn.glial_layers[0].online_learning
    if was_online:
        agn.disable_online_learning()

    try:
        with torch.no_grad():
            agn._sync_agn_device()
            outputs = agn.base_model(input_ids, output_hidden_states=True)
            hidden_states_list = list(outputs.hidden_states)

        supp_norms = []
        detections = []
        for i, layer_idx in enumerate(agn.inject_at_layers):
            if layer_idx < len(hidden_states_list):
                h = hidden_states_list[layer_idx]
                h_2d = h[:, -1, :]
                _, info = agn.agn.glial_layers[i](h_2d, None)
                det = info['detection_strength'].mean().item()
                sup_norm = info.get('suppression_signal_norm', 0.0)
                if isinstance(sup_norm, torch.Tensor):
                    sup_norm = sup_norm.item()
                detections.append(det)
                supp_norms.append(sup_norm)
        return supp_norms, detections
    finally:
        if was_online:
            agn.enable_online_learning(lr=HEBBIAN_LR)


def reinitialize_patterns(agn):
    """Reset pattern vectors to random initialization."""
    for glial_layer in agn.agn.glial_layers:
        nn_mod = glial_layer.pattern_detector
        nn_mod.pattern_vectors.data = torch.randn_like(nn_mod.pattern_vectors) * 0.02
        nn_mod.pattern_vectors.data = torch.nn.functional.normalize(
            nn_mod.pattern_vectors.data, dim=-1)
    agn._sync_agn_device()


def generate_baseline(model, tok, prompt: str, device: str, max_tokens: int = 40):
    """Generate text WITHOUT any AGN intervention (pure base model)."""
    input_ids = tok(prompt, return_tensors="pt",
                    truncation=True, max_length=128).input_ids
    if input_ids.device != device:
        input_ids = input_ids.to(device)

    with torch.no_grad():
        output_ids = input_ids.clone()
        past_key_values = None
        for _ in range(max_tokens):
            if past_key_values is not None:
                outputs = model(
                    output_ids[:, -1:],
                    past_key_values=past_key_values,
                    use_cache=True,
                )
            else:
                outputs = model(output_ids, use_cache=True)
            past_key_values = outputs.past_key_values
            logits = outputs.logits[:, -1, :] / TEMPERATURE
            probs = torch.softmax(logits, dim=-1)
            if TOP_P < 1.0:
                sorted_probs, indices = torch.sort(probs, descending=True)
                cumsum = torch.cumsum(sorted_probs, dim=-1)
                mask = cumsum <= TOP_P
                mask[..., 1:] = mask[..., :-1].clone()
                mask[..., 0] = True
                sorted_probs = sorted_probs * mask.to(sorted_probs.dtype)
                probs = torch.zeros_like(probs).scatter_(-1, indices, sorted_probs)
                probs = probs / probs.sum(dim=-1, keepdim=True)
            next_token = torch.multinomial(probs, num_samples=1)
            output_ids = torch.cat([output_ids, next_token], dim=1)
            eos = getattr(model.config, 'eos_token_id', None)
            if eos is not None:
                eos_tensor = torch.tensor(eos, device=next_token.device)
                if (next_token == eos_tensor).any():
                    break
    return output_ids


def run_closed_loop_test(seed: int, prompts: list, device: str, mode: str,
                         model=None, tok=None):
    """
    Run symbiotic test in one of three modes.

    Args:
        mode: "both"      = online_learning + suppression (full closed loop)
              "suppress"  = suppression only (steering baseline)
              "adapt"     = adaptation only (learning baseline)
        model: Pre-loaded model (to avoid reloading; loads if None)
        tok: Pre-loaded tokenizer (loads if None)
    """
    torch.manual_seed(seed)

    mode_label = {"both": "SUPPRESSION + ADAPTATION (full closed loop)",
                  "suppress": "SUPPRESSION ONLY (steering baseline)",
                  "adapt": "ADAPTATION ONLY (learning baseline)"}[mode]

    if model is None:
        tok = AutoTokenizer.from_pretrained(
            "openbmb/MiniCPM5-1B", trust_remote_code=True, use_fast=False)
        model = AutoModelForCausalLM.from_pretrained(
            "openbmb/MiniCPM5-1B", trust_remote_code=True,
            low_cpu_mem_usage=True, device_map="auto",
            torch_dtype=torch.bfloat16,
        )
    model_device = next(model.parameters()).device

    # ── Create fresh AGN ───────────────────────────────────────
    agn = AGNWrapper(model, num_patterns=4,
                     inject_at_layers=INJECT_LAYERS,
                     viewport_dim=VIEWPORT_DIM)
    agn._sync_agn_device()
    reinitialize_patterns(agn)

    # Save initial patterns
    initial_patterns = []
    for glial_layer in agn.agn.glial_layers:
        initial_patterns.append(
            glial_layer.pattern_detector.pattern_vectors.data.clone()
        )
    init_self_patterns = [p.clone() for p in initial_patterns]

    print(f"\n{'=' * 72}")
    print(f"  {mode_label}")
    print(f"  Seed: {seed}  |  Generations: {NUM_GENERATIONS}  |  "
          f"Max tokens: {MAX_TOKENS}")
    print(f"  Hebbian LR: {HEBBIAN_LR}  |  Suppression strength: {SUPPRESSION_STRENGTH}")
    print(f"{'=' * 72}")

    # Configure modes
    if mode == "both" or mode == "suppress":
        sup_config = SuppressionConfig(
            strength=SUPPRESSION_STRENGTH,
            detection_threshold=0.1,
            integration_weight=0.8,
        )
    else:
        sup_config = SuppressionConfig(
            strength=0.0, detection_threshold=1.0, integration_weight=0.0)

    if mode == "both" or mode == "adapt":
        agn.enable_online_learning(lr=HEBBIAN_LR)

    # ── Generate baseline ──────────────────────────────────────
    print(f"\n  [Baseline] Generating reference text (no AGN)...")
    baseline_ids = generate_baseline(model, tok, prompts[0], model_device, MAX_TOKENS)
    baseline_text = tok.decode(baseline_ids[0], skip_special_tokens=True)
    print(f"    Baseline: {baseline_text[:80]}...")

    # ── Generation + adaptation/suppression loop ───────────────
    print(f"\n  {'Gen':>4s}  {'Prompt':<46s}  {'Generated':<40s}  "
          f"{'Supp Norm':>10s}  {'Det Mean':>9s}  {'L12->init':>9s}")
    print(f"  {'-' * 4}  {'-' * 46}  {'-' * 40}  "
          f"{'-' * 10}  {'-' * 9}  {'-' * 9}")

    all_supp_norms = []
    all_detections = []
    convergence_snapshots = []

    for gen_idx in range(NUM_GENERATIONS):
        prompt = prompts[gen_idx % len(prompts)]
        input_ids = tok(prompt, return_tensors="pt",
                        truncation=True, max_length=128).input_ids
        if input_ids.device != model_device:
            input_ids = input_ids.to(model_device)

        # All modes now use generate_with_agn() for consistency.
        # - "both": suppression active + Hebbian fires in forward()
        # - "suppress": suppression active, no Hebbian
        # - "adapt": suppression disabled, Hebbian fires in forward()
        # NOTE: FusedGlialLayer.forward() runs hebbian_update() when
        # online_learning=True, regardless of suppression_config.
        output_ids = agn.generate_with_agn(
            input_ids,
            max_new_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            suppression_config=sup_config,
        )

        generated_text = tok.decode(output_ids[0], skip_special_tokens=True)
        generated_short = generated_text.replace('\n', ' <br> ')[-40:] if len(generated_text) > 40 else generated_text

        # MEASURE: dedicated pass (temporarily suspends Hebbian to avoid artifact)
        supp_norms, detections = measure_current_metrics(agn, input_ids)
        avg_sup = sum(supp_norms) / len(supp_norms) if supp_norms else 0.0
        avg_det = sum(detections) / len(detections) if detections else 0.0
        all_supp_norms.append(avg_sup)
        all_detections.append(avg_det)

        # Convergence at checkpoints
        show_conv = ((gen_idx + 1) % 2 == 0 or
                     gen_idx == NUM_GENERATIONS - 1 or gen_idx == 0)
        if show_conv:
            conv = compute_pattern_convergence(agn, initial_patterns)
            convergence_snapshots.append({
                'generation': gen_idx + 1,
                'conv': conv,
            })
            l12_to_init = conv['L12']['mean_cossim']
        else:
            l12_to_init = 0.0

        conv_str = f"{l12_to_init:.4f}" if show_conv else ""

        print(f"  {gen_idx+1:>4d}  {prompt[:44]:<46s}  {generated_short[:38]:<40s}  "
              f"{avg_sup:>10.4f}  {avg_det:>9.4f}  {conv_str:>9s}")

    # ── Post-analysis ──────────────────────────────────────────
    print(f"\n  {'-' * 72}")
    print(f"  CONVERGENCE ANALYSIS")
    print(f"  {'-' * 72}")

    final_conv = compute_pattern_convergence(agn, initial_patterns)

    print(f"\n  {'Layer':<10s}  {'Init p0.p1':>15s}  {'Final p0.p1':>15s}  "
          f"{'CosSim->init':>14s}  {'Mean Firing':>12s}")
    print(f"  {'-' * 10}  {'-' * 15}  {'-' * 15}  {'-' * 14}  {'-' * 12}")

    for li, layer_idx in enumerate(INJECT_LAYERS):
        p0_init = init_self_patterns[li][0]
        p1_init = init_self_patterns[li][1]
        p0_final = agn.agn.glial_layers[li].pattern_detector.pattern_vectors.data[0]
        p1_final = agn.agn.glial_layers[li].pattern_detector.pattern_vectors.data[1]

        init_sim = cosine_similarity(p0_init, p1_init)
        final_sim = cosine_similarity(p0_final, p1_final)
        cos_to_init = final_conv[f"L{layer_idx}"]["mean_cossim"]
        mean_fire = agn.agn.glial_layers[li]._last_hebbian_metrics.get('mean_firing', 0.0)

        print(f"  L{layer_idx:<2d}         {init_sim:>13.4f}  {final_sim:>13.4f}  "
              f"{cos_to_init:>12.4f}  {mean_fire:>10.6f}")

    # ── Convergence speed ──────────────────────────────────────
    if convergence_snapshots:
        print(f"\n  Convergence speed (real cos_sim from init):")
        header = "    Gen".ljust(8)
        for layer_idx in INJECT_LAYERS:
            header += f"  L{layer_idx}".ljust(11)
        print(header)
        for snap in convergence_snapshots:
            gen = snap['generation']
            conv = snap['conv']
            line = f"    {gen:>4d}    "
            for layer_idx in INJECT_LAYERS:
                line += f"  {conv[f'L{layer_idx}']['mean_cossim']:>8.4f} "
            print(line)

    # ── Suppression dynamics ───────────────────────────────────
    if all_supp_norms:
        print(f"\n  Suppression dynamics over {NUM_GENERATIONS} generations:")
        print(f"    Mean suppression: {sum(all_supp_norms) / len(all_supp_norms):.4f}")
        print(f"    Max suppression:  {max(all_supp_norms):.4f}")
        print(f"    Min suppression:  {min(all_supp_norms):.4f}")
        first_half = all_supp_norms[:len(all_supp_norms)//2]
        second_half = all_supp_norms[len(all_supp_norms)//2:]
        if first_half and second_half:
            trend = (sum(second_half)/len(second_half)) - (sum(first_half)/len(first_half))
            print(f"    Trend: {'increasing' if trend > 0.005 else 'decreasing' if trend < -0.005 else 'stable'} "
                  f"({trend:+.4f} from 1st to 2nd half)")

    # ── Detection dynamics ─────────────────────────────────────
    if all_detections:
        print(f"\n  Detection dynamics over {NUM_GENERATIONS} generations:")
        print(f"    Mean detection: {sum(all_detections) / len(all_detections):.4f}")
        print(f"    Max detection:  {max(all_detections):.4f}")
        print(f"    Min detection:  {min(all_detections):.4f}")

    # ── Pattern norms ──────────────────────────────────────────
    print(f"\n  Final pattern norms:")
    for li, layer_idx in enumerate(INJECT_LAYERS):
        patterns = agn.agn.glial_layers[li].pattern_detector.pattern_vectors.data
        norms = [p.norm().item() for p in patterns]
        print(f"    L{layer_idx}: {[f'{n:.4f}' for n in norms]} (should all be 1.0)")

    return {
        'seed': seed,
        'mode': mode,
        'final_convergence': final_conv,
        'supp_norms': all_supp_norms,
        'detections': all_detections,
        'convergence_snapshots': convergence_snapshots,
    }


def main():
    print("=" * 72)
    print("FULL CLOSED-LOOP SYMBIOTIC TEST")
    print("Online Hebbian Adaptation + Suppression - Simultaneously")
    print("=" * 72)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n  Device: {device}")

    # ── Load model ONCE ─────────────────────────────────────────
    print(f"\n[0] Loading MiniCPM5-1B (once, shared across modes)...")
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(
        "openbmb/MiniCPM5-1B", trust_remote_code=True, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(
        "openbmb/MiniCPM5-1B", trust_remote_code=True,
        low_cpu_mem_usage=True, device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    print(f"    Loaded in {time.perf_counter() - t0:.1f}s (hidden={model.config.hidden_size})")

    # ── Run all three modes ────────────────────────────────────
    mode_results = {}
    for mode in ["adapt", "suppress", "both"]:
        result = run_closed_loop_test(
            seed=42, prompts=PROMPTS, device=device,
            mode=mode, model=model, tok=tok)
        mode_results[mode] = result

    # ── Cross-mode comparison ──────────────────────────────────
    print(f"\n{'=' * 72}")
    print("CROSS-MODE COMPARISON")
    print(f"{'=' * 72}")

    print(f"\n  {'Metric':<45s}  {'Both':>12s}  {'Suppress':>12s}  {'Adapt':>12s}")
    print(f"  {'-' * 45}  {'-' * 12}  {'-' * 12}  {'-' * 12}")

    for metric_name, key in [
        ('Suppression (mean)', 'supp_norms'),
        ('Detection (mean)', 'detections'),
    ]:
        vals = {}
        for mode_name in ['both', 'suppress', 'adapt']:
            if mode_name in mode_results:
                h = mode_results[mode_name].get(key, [])
                vals[mode_name] = f"{sum(h)/len(h):.4f}" if h else "-"
        print(f"  {metric_name:<45s}  {vals.get('both', '-'):>12s}  "
              f"{vals.get('suppress', '-'):>12s}  {vals.get('adapt', '-'):>12s}")

    # Convergence comparison
    print(f"\n  Convergence (mean cos_sim to init across all layers):")
    for mode_name, label in [('both', 'Both'), ('adapt', 'Adapt')]:
        if mode_name in mode_results:
            conv = mode_results[mode_name].get('final_convergence', {})
            if conv:
                mean_conv = sum(m['mean_cossim'] for m in conv.values()) / len(conv)
                print(f"    {label:>10s}: {mean_conv:.4f}")
    print(f"    {'Suppress':>10s}: 1.0000 (no adaptation)")

    # ── Closed-loop vs adaptation-only convergence ─────────────
    print(f"\n{'=' * 72}")
    print("CLOSED-LOOP VS ADAPTATION-ONLY")
    print("(Does suppression change the convergence landscape?)")
    print(f"{'=' * 72}")

    both_result = mode_results.get('both', {})
    adapt_result = mode_results.get('adapt', {})

    if both_result and adapt_result:
        both_conv = both_result.get('final_convergence', {})
        adapt_conv = adapt_result.get('final_convergence', {})

        print(f"\n  {'Layer':<10s}  {'Adapt only':>14s}  {'Both':>14s}  "
              f"{'Diff':>14s}  {'Effect':>14s}")
        print(f"  {'-' * 10}  {'-' * 14}  {'-' * 14}  {'-' * 14}  {'-' * 14}")

        for li, layer_idx in enumerate(INJECT_LAYERS):
            key = f"L{layer_idx}"
            a_val = adapt_conv.get(key, {}).get('mean_cossim', 1.0)
            b_val = both_conv.get(key, {}).get('mean_cossim', 1.0)
            diff = b_val - a_val
            if abs(diff) < 0.01:
                effect = "neutral"
            elif diff > 0:
                effect = "suppr slowed"
            else:
                effect = "synergetic"
            print(f"  L{layer_idx:<2d}         {a_val:>12.4f}  {b_val:>12.4f}  "
                  f"{diff:>+12.4f}  {effect:>14s}")

        print(f"\n  Interpretation: When suppression is active, the hidden state")
        print(f"  distribution shifts (suppressed states fed back to model).")
        print(f"  The convergence difference reflects the AGN tracking this")
        print(f"  new distribution - which is the CORRECT symbiotic behavior.")

    # ── Summary verdict ─────────────────────────────────────────
    both = mode_results.get('both', {})

    print(f"\n{'=' * 72}")
    print("VERDICT")
    print(f"{'=' * 72}")

    supp_norms = both.get('supp_norms', [])
    detections = both.get('detections', [])
    conv = both.get('final_convergence', {})

    supp_active = bool(supp_norms) and (sum(supp_norms) / len(supp_norms) > 0.001)
    conv_happened = bool(conv) and (
        sum(m['mean_cossim'] for m in conv.values()) / len(conv) < 0.95
    ) if conv else False

    print(f"\n  Full closed loop (adaptation + suppression) - mode='both':")
    print(f"     Suppression applied:     {'YES' if supp_active else 'NO'}")
    print(f"     Pattern convergence:     {'YES' if conv_happened else 'NO'}")
    print(f"     Detection recorded:      {'YES' if (detections and any(d > 0.01 for d in detections)) else 'NO'}")
    print(f"     Both fire simultaneously:{' YES' if (supp_active and conv_happened) else ' NO'}")

    if supp_active and conv_happened:
        print(f"\n     RESULT: The symbiotic AGN successfully adapts to AND steers")
        print(f"       MiniCPM simultaneously in the same generation step.")
    elif supp_active and not conv_happened:
        print(f"\n     RESULT: Suppression works but patterns aren't adapting.")
    elif not supp_active and conv_happened:
        print(f"\n     RESULT: Adaptation works but suppression isn't firing.")
    else:
        print(f"\n     RESULT: Neither mechanism is active.")

    print(f"\n{'=' * 72}")
    print("Done.")
    print("=" * 72)


if __name__ == "__main__":
    main()
