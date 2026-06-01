"""
Phase 2: Train viewport AGN to distinguish "good" (Qwen) vs "flawed" (MiniCPM) patterns.

Trains an AGN on MiniCPM's hidden states using contrastive loss:
  detection(good) > detection(flawed) + margin

After training:
  - Tests generalization on held-out prompts
  - Saves the trained AGN for cross-architecture transfer to Qwen

Usage:
  python train_quality_agn.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
import time
from __init__ import load_agn_model, save_agn
from glial_layer import AGNWrapper, SuppressionConfig

torch.manual_seed(42)

# Config
VIEWPORT_DIM = 1024
NUM_EPOCHS = 30
LR = 1e-3
HELD_OUT_PER_CAT = 1  # Hold out 1 prompt per category
BATCH_LOG_INTERVAL = 5  # Log every N batches

# Injection layers for MiniCPM (24 layers)
INJECT_LAYERS = [0, 6, 12, 18, 23]

# ── Helpers ──────────────────────────────────────────────────────────

def compute_detections(agn_wrapper, input_ids):
    """Compute per-layer detection strengths for a given input."""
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


def main():
    print("=" * 72)
    print("PHASE 2: TRAIN QUALITY-DETECTION AGN")
    print(f"  Viewport: {VIEWPORT_DIM}, Epochs: {NUM_EPOCHS}, LR: {LR}")
    print("=" * 72)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── Step 1: Load dataset ────────────────────────────────────────
    print(f"\n[1] Loading cross-architecture dataset...")
    ds_path = "/tmp/cross_arch_dataset.pt"
    ds = torch.load(ds_path, map_location='cpu')
    print(f"    Loaded {len(ds['prompts'])} prompts from {ds_path}")
    print(f"    Categories: {ds['metadata']['categories']}")

    # Split into train / held-out (hold out 1 prompt per category)
    cats = ds['metadata']['categories']
    prompts_per_cat = len(ds['prompts']) // len(cats)  # 24 / 4 = 6
    train_indices = []
    held_out_indices = []
    for cat_idx in range(len(cats)):
        start = cat_idx * prompts_per_cat
        end = start + prompts_per_cat
        # Hold out the last prompt in each category
        held_out_indices.append(end - 1)
        train_indices.extend(range(start, end - 1))

    print(f"    Train: {len(train_indices)} pairs, Held-out: {len(held_out_indices)} pairs")
    for idx in held_out_indices:
        print(f"      Held-out: [{ds['prompts'][idx][:60]}...]")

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
    print(f"    hidden_dim={model.config.hidden_size}, viewport={VIEWPORT_DIM}")

    # ── Step 3: Pre-training quality gap ────────────────────────────
    print(f"\n[3] Pre-training quality gap (random init AGN)...")
    agn = AGNWrapper(model, num_patterns=4,
                     inject_at_layers=INJECT_LAYERS,
                     viewport_dim=VIEWPORT_DIM)
    agn._sync_agn_device()

    print(f"    {'Pair':<6s}  {'Flawed→det':>10s}  {'Good→det':>10s}  {'Gap':>10s}  {'Layers (good)':<30s}")
    print(f"    {'─' * 6}  {'─' * 10}  {'─' * 10}  {'─' * 10}  {'─' * 30}")

    pre_gaps = []
    for idx in train_indices[:3]:  # Sample first 3 train pairs
        good_text = ds['model_data']['qwen']['text'][idx]
        flawed_text = ds['model_data']['mini_cpm']['text'][idx]
        gap, mean_g, mean_f, g_dets, f_dets = measure_quality_gap(
            agn, tok, good_text, flawed_text, device)
        pre_gaps.append(gap)
        det_str = " ".join(f"{d:.3f}" for d in g_dets)
        print(f"    {idx:<6d}  {mean_f:+9.4f}  {mean_g:+9.4f}  {gap:+9.4f}  [{det_str}]")

    print(f"\n    Mean pre-training gap: {sum(pre_gaps)/len(pre_gaps):+.4f} "
          f"(should be ~0 for random init)")

    # ── Step 4: Training loop ───────────────────────────────────────
    print(f"\n[4] Training AGN on {len(train_indices)} quality pairs...")
    print(f"    Contrastive loss: det(good) > det(flawed) + margin")

    config = SuppressionConfig(
        strength=1.0, detection_threshold=0.1, integration_weight=1.0,
        use_contrastive_loss=True, contrastive_margin=0.15, contrastive_alpha=0.03,
    )

    # Pre-tokenize all training texts
    train_good_ids = []
    train_flawed_ids = []
    for idx in train_indices:
        good_text = ds['model_data']['qwen']['text'][idx]
        flawed_text = ds['model_data']['mini_cpm']['text'][idx]
        train_good_ids.append(
            tok(good_text, return_tensors="pt", truncation=True,
                max_length=256).input_ids.to(device))
        train_flawed_ids.append(
            tok(flawed_text, return_tensors="pt", truncation=True,
                max_length=256).input_ids.to(device))

    optimizer = torch.optim.Adam(agn.agn.parameters(), lr=LR)

    epoch_losses = []
    epoch_gaps = []

    for epoch in range(NUM_EPOCHS):
        agn.train()
        epoch_loss_vals = []

        for i in range(len(train_indices)):
            optimizer.zero_grad()

            # flawed = mcq (pattern), good = normal (contrastive pushes normal > pattern)
            loss = agn.train_step_contrastive(
                input_ids_mcq=train_flawed_ids[i],   # "pattern" input
                input_ids_normal=train_good_ids[i],   # "normal" input
                labels=None,
                suppression_config=config,
                return_loss=False,
            )
            loss.backward()
            optimizer.step()
            epoch_loss_vals.append(loss.item())

        avg_epoch_loss = sum(epoch_loss_vals) / len(epoch_loss_vals)
        epoch_losses.append(avg_epoch_loss)

        # Measure quality gap on training set every 5 epochs
        if (epoch + 1) % 5 == 0 or epoch == 0:
            gap_samples = []
            for i in range(min(3, len(train_indices))):
                gap, _, _, _, _ = measure_quality_gap(
                    agn, tok, ds['model_data']['qwen']['text'][train_indices[i]],
                    ds['model_data']['mini_cpm']['text'][train_indices[i]], device)
                gap_samples.append(gap)
            mean_gap = sum(gap_samples) / len(gap_samples)
            epoch_gaps.append(mean_gap)
            loss_reduction = (1 - avg_epoch_loss / epoch_losses[0]) * 100 if epoch_losses[0] > 0 else 0
            print(f"    Epoch {epoch+1:>2d}/{NUM_EPOCHS}  loss={avg_epoch_loss:.6f}  "
                  f"({loss_reduction:.0f}%↓)  train_gap={mean_gap:+.4f}")

    print(f"\n    Training complete: loss {epoch_losses[0]:.6f} → {epoch_losses[-1]:.6f} "
          f"({(1-epoch_losses[-1]/epoch_losses[0])*100:.0f}% reduction)")

    # ── Step 5: Full training set evaluation ────────────────────────
    print(f"\n[5] Evaluation on all training pairs...")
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
    print(f"\n    Mean train gap: {mean_train_gap:+.4f}  ({pos_gaps}/{len(train_gaps)} positive)")

    # ── Step 6: Held-out generalization test ─────────────────────────
    print(f"\n[6] Generalization test: held-out prompts...")
    print(f"    {'Prompt':<6s}  {'Category':<10s}  {'Flawed→det':>10s}  {'Good→det':>10s}  "
          f"{'Gap':>10s}  {'Gen Ratio':>10s}  {'Status':>8s}")
    print(f"    {'─' * 6}  {'─' * 10}  {'─' * 10}  {'─' * 10}  {'─' * 10}  {'─' * 10}  {'─' * 8}")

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
    print(f"\n    Mean held-out gap: {mean_held_gap:+.4f}  "
          f"Generalization ratio: {gen_ratio:.2f}x")
    print(f"    {'✅ Generalizes' if gen_ratio > 0.3 else '⚠️ Weak generalization'}: "
          f"quality detection {'works' if gen_ratio > 0.3 else 'struggles'} on unseen prompts")

    # ── Step 7: Save trained AGN ────────────────────────────────────
    print(f"\n[7] Saving quality-detection AGN...")
    save_path = "/tmp/agn_quality_qwen_on_minicpm.pt"
    save_agn(agn, save_path)
    print(f"    Saved to {save_path}")
    print(f"    Ready for cross-architecture transfer to Qwen")

    # Print usage instructions
    print(f"\n{'=' * 72}")
    print("TRAINING COMPLETE")
    print("=" * 72)
    print(f"\nTransfer to Qwen:")
    print(f"  from __init__ import load_agn_model, load_agn")
    print(f"  model_b, _, tok_b = load_agn_model(")
    print(f"      'Qwen/Qwen3.5-4B', viewport_dim={VIEWPORT_DIM})")
    print(f"  agn_b = load_agn('{save_path}', model_b, viewport_dim={VIEWPORT_DIM})")
    print(f"\nTest cross-arch quality detection:")
    print(f"  gap, _, _, _, _ = measure_quality_gap(agn_b, tok_b, good_text, flawed_text, device)")
    print(f"  print(f'Cross-arch gap: {{gap:+.4f}}')")


if __name__ == "__main__":
    main()
