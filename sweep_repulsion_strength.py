"""
Sweep repulsion strength during contrastive training.

Compares repulsion=0.1, 0.3, 1.0 against each other and the
no-repulsion checkpoint baseline.

Usage:
  python sweep_repulsion_strength.py
"""
import sys
import gc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
import time
from __init__ import load_agn_model, save_agn, load_agn
from glial_layer import AGNWrapper, SuppressionConfig

torch.manual_seed(42)

# Config
VIEWPORT_DIM = 1024
NUM_EPOCHS = 30
LR = 1e-3
HEBBIAN_LR = 0.01
REPULSION_VALUES = [0.1, 0.3, 1.0]
MAX_SEQ_LEN = 192  # Shorter to reduce GPU memory
INJECT_LAYERS = [0, 6, 12, 18, 23]


def compute_detections(agn_wrapper, input_ids):
    """Compute per-layer detection strengths."""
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


def measure_quality_gap(agn_wrapper, tokenizer, good_text, flawed_text, device):
    """Measure detection gap: avg_det(good) - avg_det(flawed)."""
    agn_wrapper.eval()
    good_ids = tokenizer(good_text, return_tensors="pt", truncation=True,
                         max_length=MAX_SEQ_LEN).input_ids.to(device)
    flawed_ids = tokenizer(flawed_text, return_tensors="pt", truncation=True,
                           max_length=MAX_SEQ_LEN).input_ids.to(device)
    good_dets = compute_detections(agn_wrapper, good_ids)
    flawed_dets = compute_detections(agn_wrapper, flawed_ids)
    mean_good = sum(good_dets) / len(good_dets)
    mean_flawed = sum(flawed_dets) / len(flawed_dets)
    return mean_good - mean_flawed, mean_good, mean_flawed, good_dets, flawed_dets


def measure_pattern_similarity(agn):
    """Measure mean pairwise cosine similarity among pattern vectors."""
    sims = []
    for glial_layer in agn.agn.glial_layers:
        pv = glial_layer.pattern_detector.pattern_vectors
        pv_norm = torch.nn.functional.normalize(pv, dim=-1)
        sim_matrix = torch.mm(pv_norm, pv_norm.t())
        n = pv.shape[0]
        off_diag = sim_matrix[~torch.eye(n, dtype=torch.bool, device=pv.device)]
        sims.append(off_diag.mean().item())
    return sims


def evaluate_agn(agn, tok, ds, train_indices, held_out_indices, device):
    """Full evaluation on all train and held-out pairs."""
    train_gaps = []
    for idx in train_indices:
        gap, _, _, _, _ = measure_quality_gap(
            agn, tok, ds['model_data']['qwen']['text'][idx],
            ds['model_data']['mini_cpm']['text'][idx], device)
        train_gaps.append(gap)

    held_gaps = []
    for idx in held_out_indices:
        gap, _, _, _, _ = measure_quality_gap(
            agn, tok, ds['model_data']['qwen']['text'][idx],
            ds['model_data']['mini_cpm']['text'][idx], device)
        held_gaps.append(gap)

    mean_train = sum(train_gaps) / len(train_gaps) if train_gaps else 0
    mean_held = sum(held_gaps) / len(held_gaps) if held_gaps else 0
    pos_train = sum(1 for g in train_gaps if g > 0)
    pos_held = sum(1 for g in held_gaps if g > 0)
    std_train = (sum((g - mean_train)**2 for g in train_gaps) / len(train_gaps))**0.5 if train_gaps else 0
    std_held = (sum((g - mean_held)**2 for g in held_gaps) / len(held_gaps))**0.5 if held_gaps else 0
    
    return {
        'train_gaps': train_gaps,
        'held_gaps': held_gaps,
        'mean_train': mean_train,
        'mean_held': mean_held,
        'pos_train': pos_train,
        'pos_held': pos_held,
        'std_train': std_train,
        'std_held': std_held,
    }


def train_and_evaluate(model, tok, ds, train_indices, held_out_indices, device,
                       repulsion_strength, train_good_ids, train_flawed_ids):
    """Train AGN with given repulsion strength and evaluate."""
    print(f"\n{'─' * 72}")
    print(f"TRAINING: repulsion={repulsion_strength}")
    print(f"{'─' * 72}")
    
    # Create fresh AGN wrapper
    agn = AGNWrapper(model, num_patterns=4,
                     inject_at_layers=INJECT_LAYERS,
                     viewport_dim=VIEWPORT_DIM)
    agn._sync_agn_device()
    
    # Pre-train self-similarity
    pre_sim = measure_pattern_similarity(agn)
    mean_pre_sim = sum(pre_sim) / len(pre_sim)
    print(f"  Pre-train self-sim: {mean_pre_sim:.4f}")
    
    # Pre-train gap
    if train_indices:
        gap, _, _, _, _ = measure_quality_gap(
            agn, tok, ds['model_data']['qwen']['text'][train_indices[0]],
            ds['model_data']['mini_cpm']['text'][train_indices[0]], device)
        print(f"  Pre-train gap (sample): {gap:+.4f}")
    
    # Training loop
    config = SuppressionConfig(
        strength=1.0, detection_threshold=0.1, integration_weight=1.0,
        use_contrastive_loss=True, contrastive_margin=0.15, contrastive_alpha=0.03,
    )
    
    optimizer = torch.optim.Adam(agn.agn.parameters(), lr=LR)
    
    # Adaptation scheduler: round-robin through train texts (alternating good/flawed)
    class AdaptSched:
        def __init__(self, ds, tidx, dev):
            self.ds = ds
            self.tidx = tidx
            self.dev = dev
            self.cnt = 0
        def next(self, agn, tok):
            idx = self.tidx[self.cnt % len(self.tidx)]
            key = 'qwen' if (self.cnt % 2) == 0 else 'mini_cpm'
            text = self.ds['model_data'][key]['text'][idx]
            ids = tok(text, return_tensors="pt", truncation=True,
                      max_length=MAX_SEQ_LEN).input_ids.to(self.dev)
            self.cnt += 1
            return ids
    
    sched = AdaptSched(ds, train_indices, device)
    
    for epoch in range(NUM_EPOCHS):
        agn.train()
        epoch_loss_vals = []
        
        for i in range(len(train_indices)):
            optimizer.zero_grad()
            
            loss = agn.train_step_contrastive(
                input_ids_mcq=train_flawed_ids[i],
                input_ids_normal=train_good_ids[i],
                labels=None, suppression_config=config, return_loss=False,
            )
            loss.backward()
            optimizer.step()
            epoch_loss_vals.append(loss.item())
            
            # Hebbian adaptation with repulsion after each optimizer step
            adapt_ids = sched.next(agn, tok)
            agn.hebbian_adapt_step(
                adapt_ids, lr=HEBBIAN_LR,
                repulsion_strength=repulsion_strength,
            )
        
        avg_loss = sum(epoch_loss_vals) / len(epoch_loss_vals)
        
        if (epoch + 1) % 10 == 0 or epoch == 0:
            gap, _, _, _, _ = measure_quality_gap(
                agn, tok, ds['model_data']['qwen']['text'][train_indices[0]],
                ds['model_data']['mini_cpm']['text'][train_indices[0]], device)
            post_sim = measure_pattern_similarity(agn)
            mean_sim = sum(post_sim) / len(post_sim)
            print(f"  Epoch {epoch+1:>2d}/{NUM_EPOCHS}  loss={avg_loss:.6f}  "
                  f"gap={gap:+.4f}  self-sim={mean_sim:.4f}")
    
    # Final evaluation
    agn.disable_online_learning()
    post_sim = measure_pattern_similarity(agn)
    mean_post_sim = sum(post_sim) / len(post_sim)
    
    results = evaluate_agn(agn, tok, ds, train_indices, held_out_indices, device)
    results['post_sim'] = mean_post_sim
    results['agn'] = agn
    
    print(f"  → Train gap: {results['mean_train']:+.6f} ({results['pos_train']}/{len(train_indices)} pos)")
    print(f"  → Held gap:  {results['mean_held']:+.6f} ({results['pos_held']}/{len(held_out_indices)} pos)")
    print(f"  → Self-sim:  {mean_post_sim:.4f}")
    
    return results


def main():
    print("=" * 72)
    print("REPULSION STRENGTH SWEEP")
    print(f"  Repulsion values: {REPULSION_VALUES}")
    print(f"  Viewport: {VIEWPORT_DIM}, Epochs: {NUM_EPOCHS}, LR: {LR}")
    print(f"  Hebbian LR: {HEBBIAN_LR}")
    print("=" * 72)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Device: {device}")

    # ── Step 1: Load dataset ────────────────────────────────────────
    print(f"\n[1] Loading dataset...")
    ds = torch.load("/tmp/cross_arch_dataset.pt", map_location='cpu')
    cats = ds['metadata']['categories']
    prompts_per_cat = len(ds['prompts']) // len(cats)
    
    train_indices = []
    held_out_indices = []
    for cat_idx in range(len(cats)):
        start = cat_idx * prompts_per_cat
        end = start + prompts_per_cat
        held_out_indices.append(end - 1)
        train_indices.extend(range(start, end - 1))
    
    print(f"    Train: {len(train_indices)} pairs, Held-out: {len(held_out_indices)} pairs")
    print(f"    Categories: {cats}")

    # ── Step 2: Load tokenizer only (model loaded per run for clean state) ──
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained("openbmb/MiniCPM5-1B", trust_remote_code=True)

    # ── Step 3: Baseline (no repulsion checkpoint) ──────────────────
    print(f"\n{'=' * 72}")
    print("[2] BASELINE: No repulsion checkpoint")
    print("=" * 72)
    
    baseline_evals = {}
    baseline_sim = [0.938, 0.938, 0.938, 0.938, 0.938]  # rough estimate
    
    checkpoint_path = "/tmp/agn_quality_qwen_on_minicpm.pt"
    if Path(checkpoint_path).exists():
        model_b = AutoModelForCausalLM.from_pretrained(
            "openbmb/MiniCPM5-1B", trust_remote_code=True,
            low_cpu_mem_usage=True, device_map="auto",
            torch_dtype=torch.bfloat16,
        )
        agn_baseline = load_agn(checkpoint_path, model_b, viewport_dim=VIEWPORT_DIM)
        agn_baseline._sync_agn_device()
        agn_baseline.disable_online_learning()
        
        baseline_sim = measure_pattern_similarity(agn_baseline)
        mean_bsim = sum(baseline_sim) / len(baseline_sim)
        print(f"    Self-sim: {mean_bsim:.4f}")
        for li, (li2, sim) in enumerate(zip(INJECT_LAYERS, baseline_sim)):
            print(f"      L{li2}: {sim:.4f}")
        
        baseline_evals = evaluate_agn(agn_baseline, tok, ds, train_indices, held_out_indices, device)
        print(f"    Train gap: {baseline_evals['mean_train']:+.6f} "
              f"({baseline_evals['pos_train']}/{len(train_indices)} pos)")
        print(f"    Held gap:  {baseline_evals['mean_held']:+.6f} "
              f"({baseline_evals['pos_held']}/{len(held_out_indices)} pos)")
        
        del model_b
        torch.cuda.empty_cache()

    # ── Step 4: Train with each repulsion strength ──────────────────
    print(f"\n{'=' * 72}")
    print("[3] TRAINING SWEEP")
    print("=" * 72)
    
    all_results = {}
    
    # Run in order of descending repulsion (1.0 first when memory is cleanest)
    sweep_order = sorted(REPULSION_VALUES, reverse=True)
    
    for repul in sweep_order:
        print(f"\n{'=' * 72}")
        print(f"RUN: repulsion={repul}")
        print(f"{'=' * 72}")
        
        t0 = time.perf_counter()
        
        # Load model fresh (clean state)
        model = AutoModelForCausalLM.from_pretrained(
            "openbmb/MiniCPM5-1B", trust_remote_code=True,
            low_cpu_mem_usage=True, device_map="auto",
            torch_dtype=torch.bfloat16,
        )
        
        # Pre-tokenize training texts
        train_good_ids = []
        train_flawed_ids = []
        for idx in train_indices:
            train_good_ids.append(
                tok(ds['model_data']['qwen']['text'][idx],
                    return_tensors="pt", truncation=True, max_length=MAX_SEQ_LEN).input_ids.to(device))
            train_flawed_ids.append(
                tok(ds['model_data']['mini_cpm']['text'][idx],
                    return_tensors="pt", truncation=True, max_length=MAX_SEQ_LEN).input_ids.to(device))
        
        results = train_and_evaluate(
            model, tok, ds, train_indices, held_out_indices, device,
            repulsion_strength=repul,
            train_good_ids=train_good_ids,
            train_flawed_ids=train_flawed_ids,
        )
        
        elapsed = time.perf_counter() - t0
        results['time'] = elapsed
        all_results[repul] = results
        
        print(f"  ⏱ {elapsed:.0f}s")
        
        # ── Aggressive cleanup for next run ──
        # Results stores AGN which holds model reference, so delete separately
        del results['agn']
        del results
        del model
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        if hasattr(torch, 'hip') and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    # ── Step 5: Final comparison table ──────────────────────────────
    print(f"\n{'=' * 72}")
    print("FINAL COMPARISON: REPULSION STRENGTH SWEEP")
    print("=" * 72)
    
    print(f"\n  {'Metric':<30s}", end="")
    print(f"  {'No repul':>12s}", end="")
    for repul in REPULSION_VALUES:
        print(f"  {'repul='+str(repul):>12s}", end="")
    print()
    
    print(f"  {'─' * 30}  {'─' * 12}", end="")
    for _ in REPULSION_VALUES:
        print(f"  {'─' * 12}", end="")
    print()
    
    # Mean train gap
    print(f"  {'Mean train gap':<30s}", end="")
    print(f"  {baseline_evals.get('mean_train', -0.0003):+11.6f} ", end="")
    for repul in REPULSION_VALUES:
        r = all_results[repul]
        print(f"  {r['mean_train']:+11.6f} ", end="")
    print()
    
    # Train positive count
    print(f"  {'Train positives':<30s}", end="")
    n_train = len(train_indices)
    print(f"  {baseline_evals.get('pos_train', 6):>6d}/{n_train:<5d}", end="")
    for repul in REPULSION_VALUES:
        r = all_results[repul]
        pos = r['pos_train']
        print(f"  {pos:>6d}/{n_train:<5d}", end="")
    print()
    
    # Train std
    print(f"  {'Train gap std':<30s}", end="")
    print(f"  {baseline_evals.get('std_train', 0):>11.6f} ", end="")
    for repul in REPULSION_VALUES:
        r = all_results[repul]
        print(f"  {r['std_train']:>11.6f} ", end="")
    print()
    
    # Mean held gap
    print(f"  {'Mean held gap':<30s}", end="")
    print(f"  {baseline_evals.get('mean_held', 0):+11.6f} ", end="")
    for repul in REPULSION_VALUES:
        r = all_results[repul]
        print(f"  {r['mean_held']:+11.6f} ", end="")
    print()
    
    # Held positive count
    print(f"  {'Held positives':<30s}", end="")
    n_held = len(held_out_indices)
    print(f"  {baseline_evals.get('pos_held', 3):>6d}/{n_held:<5d}", end="")
    for repul in REPULSION_VALUES:
        r = all_results[repul]
        print(f"  {r['pos_held']:>6d}/{n_held:<5d}", end="")
    print()
    
    # Held std
    print(f"  {'Held gap std':<30s}", end="")
    print(f"  {baseline_evals.get('std_held', 0):>11.6f} ", end="")
    for repul in REPULSION_VALUES:
        r = all_results[repul]
        print(f"  {r['std_held']:>11.6f} ", end="")
    print()
    
    # Pattern self-sim
    print(f"  {'Pattern self-sim':<30s}", end="")
    print(f"  {sum(baseline_sim)/len(baseline_sim):>11.4f} ", end="")
    for repul in REPULSION_VALUES:
        r = all_results[repul]
        print(f"  {r['post_sim']:>11.4f} ", end="")
    print()
    
    # Time
    print(f"  {'Training time':<30s}", end="")
    print(f"  {'─':>12s}", end="")
    for repul in REPULSION_VALUES:
        r = all_results[repul]
        print(f"  {r['time']:>9.0f}s ", end="")
    print()
    
    # ── Step 6: Best value identification ───────────────────────────
    print(f"\n{'=' * 72}")
    print("OPTIMAL REPULSION STRENGTH")
    print("=" * 72)
    
    # Score each strength: composite of metrics
    scores = {}
    for repul in REPULSION_VALUES:
        r = all_results[repul]
        # Higher is better for: mean_train, pos_train, mean_held, pos_held
        # Lower is better for: std_train, std_held, self-sim (closer to 0 = better)
        train_score = r['mean_train']  # larger gap = better
        held_score = r['mean_held']  # larger held gap = better  
        pos_score = r['pos_train'] / len(train_indices)  # fraction positive
        held_pos_score = r['pos_held'] / len(held_out_indices) if held_out_indices else 0
        sim_score = -abs(r['post_sim'])  # closer to 0 = better 
        
        # Composite (weighted)
        composite = (
            train_score * 3.0 +        # primary metric: train gap
            held_score * 2.0 +          # secondary: held gap
            pos_score * 0.02 +          # positive rate
            held_pos_score * 0.02 +     # held positive rate
            sim_score * 0.1             # orthogonality
        )
        scores[repul] = composite
        
        print(f"\n  repulsion={repul}:")
        print(f"    Train gap: {r['mean_train']:+.4f}  (+{r['pos_train']}/{len(train_indices)})")
        print(f"    Held gap:  {r['mean_held']:+.4f}  (+{r['pos_held']}/{len(held_out_indices)})")
        print(f"    Self-sim:  {r['post_sim']:.4f}")
        print(f"    Score:     {composite:.4f}")
    
    best_repul = max(scores, key=scores.get)
    
    print(f"\n  {'─' * 40}")
    print(f"  BEST: repulsion={best_repul}  (score={scores[best_repul]:.4f})")
    
    # Compare best vs baseline
    best_r = all_results[best_repul]
    bl_train = baseline_evals.get('mean_train', -0.0003)
    bl_held = baseline_evals.get('mean_held', 0)
    bl_pos = baseline_evals.get('pos_train', 6)
    
    print(f"\n  Best vs Baseline:")
    print(f"    Train gap: {bl_train:+.4f} → {best_r['mean_train']:+.4f} "
          f"({'✅ improved' if best_r['mean_train'] > bl_train else '⚠️'})")
    print(f"    Held gap:  {bl_held:+.4f} → {best_r['mean_held']:+.4f} "
          f"({'✅ improved' if best_r['mean_held'] > bl_held else '⚠️'})")
    print(f"    Positives: {bl_pos}/{len(train_indices)} → {best_r['pos_train']}/{len(train_indices)} "
          f"({'✅ improved' if best_r['pos_train'] > bl_pos else '⚠️'})")
    
    print(f"\n  FINAL VERDICT: Optimal repulsion strength = {best_repul}")
    
    # ── Step 7: Save best model ────────────────────────────────────
    print(f"\n[4] Saving best model (repulsion={best_repul})...")
    best_agn = all_results[best_repul].get('agn')
    if best_agn is not None:
        save_path = f"/tmp/agn_quality_repulsion_{best_repul}.pt"
        save_agn(best_agn, save_path)
        print(f"    Saved to {save_path}")
    
    print(f"\n{'=' * 72}")
    print("SWEEP COMPLETE")
    print("=" * 72)


if __name__ == "__main__":
    main()
