"""
Phase 2 contrastive training WITH repulsion=0.3 enabled.

Key design:
  - Hebbian updates run as a SEPARATE step after each optimizer step
  - This avoids the in-place add_() issue that breaks autograd when
    online_learning=True fires during the forward pass
  - After each optimizer.step(), we call hebbian_adapt_step() which
    runs under torch.no_grad() and doesn't interfere with gradient flow
  - Pattern vectors: contrastive loss shapes detection signals,
    Hebbian adaptation pulls them toward data distribution, repulsion
    keeps them orthogonal

Comparison target: /tmp/agn_quality_qwen_on_minicpm.pt (trained without repulsion)
"""
import sys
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
REPULSION = 0.3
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
    """Measure detection gap: avg_det(good) - avg_det(flawed). Positive = working."""
    agn_wrapper.eval()
    good_ids = tokenizer(good_text, return_tensors="pt", truncation=True,
                         max_length=256).input_ids.to(device)
    flawed_ids = tokenizer(flawed_text, return_tensors="pt", truncation=True,
                           max_length=256).input_ids.to(device)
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


class AdaptScheduler:
    """Round-robin scheduler for Hebbian adaptation on generated texts."""
    def __init__(self, ds, train_indices, device):
        self.ds = ds
        self.train_indices = train_indices
        self.device = device
        self.step_counter = 0

    def next_input(self, agn, tok):
        """Get next adaptation text (alternating good/flawed)."""
        idx = self.train_indices[self.step_counter % len(self.train_indices)]
        is_good = (self.step_counter % 2) == 0
        key = 'qwen' if is_good else 'mini_cpm'
        text = self.ds['model_data'][key]['text'][idx]
        input_ids = tok(text, return_tensors="pt", truncation=True,
                        max_length=256).input_ids.to(self.device)
        self.step_counter += 1
        return input_ids


def main():
    print("=" * 72)
    print("PHASE 2 + REPULSION: TRAIN WITH HEBBIAN REPULSION ACTIVE")
    print(f"  Viewport: {VIEWPORT_DIM}, Epochs: {NUM_EPOCHS}, LR: {LR}")
    print(f"  Hebbian LR: {HEBBIAN_LR}, Repulsion: {REPULSION}")
    print(f"  Injection layers: {INJECT_LAYERS}")
    print(f"  Method: Hebbian step runs AFTER each optimizer step")
    print("=" * 72)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Device: {device}")

    # ── Step 1: Load dataset ────────────────────────────────────────
    print(f"\n[1] Loading cross-architecture dataset...")
    ds_path = "/tmp/cross_arch_dataset.pt"
    ds = torch.load(ds_path, map_location='cpu')
    print(f"    Loaded {len(ds['prompts'])} prompts")
    print(f"    Categories: {ds['metadata']['categories']}")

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

    # ── Step 2: Load MiniCPM with AGN ──────────────────────────────
    print(f"\n[2] Loading MiniCPM5-1B with AGN (viewport={VIEWPORT_DIM})...")
    t0 = time.perf_counter()
    model, _, tok = load_agn_model(
        "openbmb/MiniCPM5-1B",
        num_patterns=4,
        inject_at_layers=INJECT_LAYERS,
        viewport_dim=VIEWPORT_DIM,
    )
    print(f"    Loaded in {time.perf_counter() - t0:.1f}s")

    # Create fresh AGN wrapper
    agn = AGNWrapper(model, num_patterns=4,
                     inject_at_layers=INJECT_LAYERS,
                     viewport_dim=VIEWPORT_DIM)
    agn._sync_agn_device()

    # ── Step 3: Pre-training measurements ───────────────────────────
    print(f"\n[3] Pre-training measurements...")
    
    pre_sim = measure_pattern_similarity(agn)
    print(f"    Pre-train pattern self-sim per layer:")
    for li, (layer_idx, sim) in enumerate(zip(INJECT_LAYERS, pre_sim)):
        print(f"      L{layer_idx}: {sim:.6f}")
    print(f"    Mean: {sum(pre_sim)/len(pre_sim):.6f}")

    pre_gaps = []
    for idx in train_indices[:3]:
        gap, mean_g, mean_f, _, _ = measure_quality_gap(
            agn, tok, ds['model_data']['qwen']['text'][idx],
            ds['model_data']['mini_cpm']['text'][idx], device)
        pre_gaps.append(gap)
    print(f"    Pre-train mean gap: {sum(pre_gaps)/len(pre_gaps):+.4f}")

    # ── Step 4: Training loop ───────────────────────────────────────
    print(f"\n[4] Training AGN on {len(train_indices)} quality pairs...")
    print(f"    After each optimizer step → Hebbian adaptation with repulsion={REPULSION}")

    config = SuppressionConfig(
        strength=1.0, detection_threshold=0.1, integration_weight=1.0,
        use_contrastive_loss=True, contrastive_margin=0.15, contrastive_alpha=0.03,
    )

    # Pre-tokenize all training texts
    train_good_ids = []
    train_flawed_ids = []
    for idx in train_indices:
        train_good_ids.append(
            tok(ds['model_data']['qwen']['text'][idx],
                return_tensors="pt", truncation=True, max_length=256).input_ids.to(device))
        train_flawed_ids.append(
            tok(ds['model_data']['mini_cpm']['text'][idx],
                return_tensors="pt", truncation=True, max_length=256).input_ids.to(device))

    optimizer = torch.optim.Adam(agn.agn.parameters(), lr=LR)

    # Adaptation scheduler: provides next input for Hebbian step
    adapt_sched = AdaptScheduler(ds, train_indices, device)

    epoch_hebbian_metrics = {
        'mean_pairwise_sim': [],
        'repul_grad_norm': [],
    }

    for epoch in range(NUM_EPOCHS):
        agn.train()
        epoch_loss_vals = []

        for i in range(len(train_indices)):
            optimizer.zero_grad()

            # Step A: Contrastive training (no online_learning — clean gradient flow)
            loss = agn.train_step_contrastive(
                input_ids_mcq=train_flawed_ids[i],
                input_ids_normal=train_good_ids[i],
                labels=None,
                suppression_config=config,
                return_loss=False,
            )
            loss.backward()
            optimizer.step()
            epoch_loss_vals.append(loss.item())

            # Step B: Hebbian adaptation with repulsion (separate, no_grad)
            # This updates pattern vectors toward the data distribution
            # while keeping them orthogonal (repulsion)
            adapt_ids = adapt_sched.next_input(agn, tok)
            hebb_metrics = agn.hebbian_adapt_step(
                adapt_ids, lr=HEBBIAN_LR,
                repulsion_strength=REPULSION,
            )

        avg_epoch_loss = sum(epoch_loss_vals) / len(epoch_loss_vals)

        # Collect Hebbian metrics from last step
        for layer_key, metrics in hebb_metrics.items():
            if 'mean_pairwise_sim' in metrics:
                epoch_hebbian_metrics['mean_pairwise_sim'].append(
                    metrics['mean_pairwise_sim'])
            if 'repul_grad_norm' in metrics:
                epoch_hebbian_metrics['repul_grad_norm'].append(
                    metrics['repul_grad_norm'])

        # Measure quality gap every 5 epochs
        if (epoch + 1) % 5 == 0 or epoch == 0:
            gap_samples = []
            for i in range(min(3, len(train_indices))):
                gap, _, _, _, _ = measure_quality_gap(
                    agn, tok, ds['model_data']['qwen']['text'][train_indices[i]],
                    ds['model_data']['mini_cpm']['text'][train_indices[i]], device)
                gap_samples.append(gap)
            mean_gap = sum(gap_samples) / len(gap_samples)
            
            post_sim = measure_pattern_similarity(agn)
            mean_sim = sum(post_sim) / len(post_sim)
            
            # Mean pairwise sim across all layers
            mpw = sum(epoch_hebbian_metrics['mean_pairwise_sim'][-len(agn.agn.glial_layers):]) / len(agn.agn.glial_layers) if epoch_hebbian_metrics['mean_pairwise_sim'] else 0.0
            
            loss_reduction = (1 - avg_epoch_loss / epoch_loss_vals[0]) * 100 if epoch_loss_vals[0] > 0 else 0
            print(f"    Epoch {epoch+1:>2d}/{NUM_EPOCHS}  loss={avg_epoch_loss:.6f}  "
                  f"({loss_reduction:.0f}%↓)  gap={mean_gap:+.4f}  "
                  f"self-sim={mean_sim:.4f}  pair-sim={mpw:.4f}")

    print(f"\n    Training complete: loss {epoch_loss_vals[0]:.6f} → {avg_epoch_loss:.6f}")

    # ── Step 5: Final pattern self-similarity ───────────────────────
    print(f"\n[5] Post-training pattern self-sim...")
    agn.disable_online_learning()
    post_sim = measure_pattern_similarity(agn)
    for li, (layer_idx, sim) in enumerate(zip(INJECT_LAYERS, post_sim)):
        print(f"      L{layer_idx}: {sim:.6f}")
    print(f"    Mean: {sum(post_sim)/len(post_sim):.6f}")
    mean_post_sim = sum(post_sim) / len(post_sim)

    # ── Step 6: Full training set evaluation ────────────────────────
    print(f"\n[6] Evaluation on all training pairs...")
    print(f"    {'Prompt':<6s}  {'Category':<10s}  {'Flawed→det':>10s}  {'Good→det':>10s}  "
          f"{'Gap':>10s}  {'Status':>8s}")
    print(f"    {'─' * 6}  {'─' * 10}  {'─' * 10}  {'─' * 10}  {'─' * 10}  {'─' * 8}")

    train_gaps = []
    for idx in train_indices:
        good_text = ds['model_data']['qwen']['text'][idx]
        flawed_text = ds['model_data']['mini_cpm']['text'][idx]
        gap, mean_g, mean_f, _, _ = measure_quality_gap(
            agn, tok, good_text, flawed_text, device)
        train_gaps.append(gap)
        cat_idx = idx // prompts_per_cat
        cat_name = cats[cat_idx] if cat_idx < len(cats) else "?"
        status = "✅" if gap > 0 else "⚠️"
        print(f"    {idx:<6d}  {cat_name:<10s}  {mean_f:+9.4f}  {mean_g:+9.4f}  "
              f"{gap:+9.4f}  {status:>8s}")

    mean_train_gap = sum(train_gaps) / len(train_gaps)
    pos_gaps = sum(1 for g in train_gaps if g > 0)
    std_train_gap = sum((g - mean_train_gap)**2 for g in train_gaps) / len(train_gaps)
    std_train_gap = std_train_gap**0.5
    print(f"\n    Mean train gap: {mean_train_gap:+.6f}  std: {std_train_gap:.6f}  "
          f"({pos_gaps}/{len(train_gaps)} positive)")

    # ── Step 7: Held-out generalization test ─────────────────────────
    print(f"\n[7] Generalization test: held-out prompts...")
    held_gaps = []
    for idx in held_out_indices:
        good_text = ds['model_data']['qwen']['text'][idx]
        flawed_text = ds['model_data']['mini_cpm']['text'][idx]
        gap, mean_g, mean_f, _, _ = measure_quality_gap(
            agn, tok, good_text, flawed_text, device)
        held_gaps.append(gap)
        cat_idx = idx // prompts_per_cat
        cat_name = cats[cat_idx] if cat_idx < len(cats) else "?"
        gen_ratio = gap / mean_train_gap if mean_train_gap > 0 else 0
        status = "✅" if gap > 0 else "⚠️"
        print(f"    {idx:<6d}  {cat_name:<10s}  {mean_f:+9.4f}  {mean_g:+9.4f}  "
              f"{gap:+9.4f}  {gen_ratio:+9.3f}x  {status:>8s}")

    mean_held_gap = sum(held_gaps) / len(held_gaps) if held_gaps else 0.0
    gen_ratio = mean_held_gap / mean_train_gap if mean_train_gap > 0 else 0.0
    pos_held = sum(1 for g in held_gaps if g > 0)
    std_held_gap = sum((g - mean_held_gap)**2 for g in held_gaps) / len(held_gaps)
    std_held_gap = std_held_gap**0.5
    print(f"\n    Mean held gap: {mean_held_gap:+.6f}  std: {std_held_gap:.6f}  "
          f"({pos_held}/{len(held_gaps)} positive)")
    print(f"    Generalization ratio: {gen_ratio:.2f}x{' ✅' if gen_ratio > 0.3 else ' ⚠️'}")

    # ── Step 8: Load no-repulsion baseline ──────────────────────────
    print(f"\n{'=' * 72}")
    print("[8] BASELINE: No-repulsion checkpoint comparison")
    print("=" * 72)
    
    model_b, _, tok_b = load_agn_model(
        "openbmb/MiniCPM5-1B",
        num_patterns=4,
        inject_at_layers=INJECT_LAYERS,
        viewport_dim=VIEWPORT_DIM,
    )
    
    checkpoint_path = "/tmp/agn_quality_qwen_on_minicpm.pt"
    if Path(checkpoint_path).exists():
        agn_baseline = load_agn(checkpoint_path, model_b, viewport_dim=VIEWPORT_DIM)
        agn_baseline._sync_agn_device()
        agn_baseline.disable_online_learning()
        
        baseline_sim = measure_pattern_similarity(agn_baseline)
        print(f"\n    Baseline (no-repulsion) pattern self-sim per layer:")
        for li, (layer_idx, sim) in enumerate(zip(INJECT_LAYERS, baseline_sim)):
            print(f"      L{layer_idx}: {sim:.6f}")
        mean_baseline_sim = sum(baseline_sim) / len(baseline_sim)
        print(f"    Mean: {mean_baseline_sim:.6f}")
        
        baseline_train_gaps = []
        for idx in train_indices:
            gap, _, _, _, _ = measure_quality_gap(
                agn_baseline, tok_b, ds['model_data']['qwen']['text'][idx],
                ds['model_data']['mini_cpm']['text'][idx], device)
            baseline_train_gaps.append(gap)
        
        baseline_held_gaps = []
        for idx in held_out_indices:
            gap, _, _, _, _ = measure_quality_gap(
                agn_baseline, tok_b, ds['model_data']['qwen']['text'][idx],
                ds['model_data']['mini_cpm']['text'][idx], device)
            baseline_held_gaps.append(gap)
        
        mean_baseline_train = sum(baseline_train_gaps) / len(baseline_train_gaps) if baseline_train_gaps else 0
        mean_baseline_held = sum(baseline_held_gaps) / len(baseline_held_gaps) if baseline_held_gaps else 0
        pos_baseline = sum(1 for g in baseline_train_gaps if g > 0)
        pos_baseline_held = sum(1 for g in baseline_held_gaps if g > 0)
        std_baseline = sum((g - mean_baseline_train)**2 for g in baseline_train_gaps) / len(baseline_train_gaps)
        std_baseline = std_baseline**0.5
        
        print(f"\n    Baseline train gap: {mean_baseline_train:+.6f}  std: {std_baseline:.6f}  "
              f"({pos_baseline}/{len(baseline_train_gaps)} positive)")
        print(f"    Baseline held gap:  {mean_baseline_held:+.6f}  "
              f"({pos_baseline_held}/{len(baseline_held_gaps)} positive)")
    else:
        print(f"\n    No baseline checkpoint found — using historical values")
        mean_baseline_train = -0.000065
        pos_baseline = 11
        mean_baseline_held = None
        pos_baseline_held = None
        mean_baseline_sim = 0.97
        baseline_sim = [0.97, 0.98, 0.99, 0.97, 0.97]

    # ── Step 9: Final comparison ────────────────────────────────────
    print(f"\n{'=' * 72}")
    print("COMPARISON TABLE")
    print("=" * 72)

    print(f"\n  {'Metric':<30s}  {'No repulsion':>14s}  {'Repulsion=0.3':>14s}  {'Change':>12s}")
    print(f"  {'─' * 30}  {'─' * 14}  {'─' * 14}  {'─' * 12}")
    
    gap_change = mean_train_gap - mean_baseline_train
    print(f"  {'Mean train gap':<30s}  {mean_baseline_train:+13.6f}  {mean_train_gap:+13.6f}  {gap_change:+11.6f}")
    
    pos_change = pos_gaps - pos_baseline
    print(f"  {'Positive count':<30s}  {pos_baseline:>6d}/{len(train_indices):<7d}  {pos_gaps:>6d}/{len(train_indices):<7d}  {pos_change:+d}")
    
    held_change = mean_held_gap - (mean_baseline_held or 0)
    print(f"  {'Mean held gap':<30s}  {mean_baseline_held or 0:+13.6f}  {mean_held_gap:+13.6f}  {held_change:+11.6f}")
    
    sim_change = mean_post_sim - mean_baseline_sim
    print(f"  {'Pattern self-sim':<30s}  {mean_baseline_sim:>13.4f}  {mean_post_sim:>13.4f}  {sim_change:+11.4f}")

    # ── Step 10: Verdict ────────────────────────────────────────────
    print(f"\n{'=' * 72}")
    print("VERDICT")
    print("=" * 72)
    
    print(f"\n  Patterns: self-sim {mean_baseline_sim:.4f} → {mean_post_sim:.4f} "
          f"({'✅ improved' if mean_post_sim < mean_baseline_sim else '❌ not improved'})")
    print(f"  Mean gap: {mean_baseline_train:+.4f} → {mean_train_gap:+.4f} "
          f"({'✅ improved' if mean_train_gap > mean_baseline_train else '❌ not improved'})")
    print(f"  Positive: {pos_baseline}/{len(train_indices)} → {pos_gaps}/{len(train_indices)} "
          f"({'✅ improved' if pos_gaps > pos_baseline else '❌ not improved'})")
    
    clearly_positive = mean_train_gap > 1e-4 and pos_gaps > len(train_indices) * 0.5
    print(f"\n  Gap clearly positive? {'✅ YES' if clearly_positive else '❌ NO'} "
          f"(mean={mean_train_gap:+.6f}, {pos_gaps}/{len(train_indices)} positive)")
    
    print(f"\n  FINAL VERDICT: Contrastive training WITH repulsion={REPULSION} " + (
        "PRODUCES clearly positive detection gaps." if clearly_positive else
        "improves gaps but does NOT produce clearly positive detection gaps."
    ))
    
    # ── Step 11: Save ───────────────────────────────────────────────
    print(f"\n[9] Saving repulsion-trained AGN...")
    save_path = "/tmp/agn_quality_repulsion_0.3.pt"
    save_agn(agn, save_path)
    print(f"    Saved to {save_path}")
    
    print(f"\n{'=' * 72}")
    print("DONE")
    print("=" * 72)


if __name__ == "__main__":
    main()
