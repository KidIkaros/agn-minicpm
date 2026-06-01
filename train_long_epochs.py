"""
Train quality-detection AGN for 120+ epochs to determine if the ~0.010 loss
plateau is a local minimum (recoverable with more steps) or a capacity limit
(AGN has finite pattern separation power).

Design:
  Phase A (epoch 1-120): Standard training with vp=2048, 4 patterns
    - Log loss + training gap EVERY epoch (not every 5)
    - Log held-out gap every 10 epochs
    - Save checkpoints at 30, 60, 90, 120 for comparison

  Phase B (epoch 121-150): Increase capacity to 8 patterns, continue training
    - If loss drops further → the plateau was a capacity limit
    - If loss stays flat → the plateau is a model architecture limit

Usage:
  python train_long_epochs.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
import time
import json
from transformers import AutoModelForCausalLM, AutoTokenizer
from __init__ import save_agn, load_agn
from glial_layer import AGNWrapper, SuppressionConfig

torch.manual_seed(42)

# ── Config ──────────────────────────────────────────────────────────
VIEWPORT_DIM = 2048        # Best generalization from sweep
PHASE_A_EPOCHS = 120       # Standard training
PHASE_B_EPOCHS = 30        # With increased capacity (8 patterns)
LR = 1e-3
INJECT_LAYERS = [0, 6, 12, 18, 23]
CHECKPOINT_DIR = Path("/tmp/long_epoch_checkpoints")
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


# ── Helpers ─────────────────────────────────────────────────────────
def compute_detections(agn_wrapper, input_ids):
    """Per-layer detection strengths."""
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
    """gap = det(good) - det(flawed). Positive = working."""
    agn_wrapper.eval()
    good_ids = tokenizer(good_text, return_tensors="pt", truncation=True,
                         max_length=256).input_ids.to(device)
    flawed_ids = tokenizer(flawed_text, return_tensors="pt", truncation=True,
                           max_length=256).input_ids.to(device)
    good_dets = compute_detections(agn_wrapper, good_ids)
    flawed_dets = compute_detections(agn_wrapper, flawed_ids)
    mean_g = sum(good_dets) / len(good_dets)
    mean_f = sum(flawed_dets) / len(flawed_dets)
    return mean_g - mean_f, mean_g, mean_f, good_dets, flawed_dets


def evaluate_all(agn, tok, ds, train_indices, held_out_indices, device):
    """Full evaluation: returns train_gaps, held_gaps, mean_train, mean_held."""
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
    return train_gaps, held_gaps, mean_train, mean_held


def create_agn(model, num_patterns=4):
    """Create a fresh AGN with given pattern count."""
    agn = AGNWrapper(model, num_patterns=num_patterns,
                     inject_at_layers=INJECT_LAYERS,
                     viewport_dim=VIEWPORT_DIM)
    agn._sync_agn_device()
    return agn


# ── Main ────────────────────────────────────────────────────────────
def main():
    print("=" * 72)
    print("PLATEAU ANALYSIS: 120+ EPOCH TRAINING")
    print(f"  Viewport: {VIEWPORT_DIM}, Phase A: {PHASE_A_EPOCHS} epochs (4 patterns)")
    print(f"  Phase B: {PHASE_B_EPOCHS} epochs (8 patterns, tests capacity limit)")
    print(f"  LR: {LR}, Seed: 42")
    print("=" * 72)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n  Device: {device}")

    # ── Load dataset ────────────────────────────────────────────────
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

    # ── Load model ──────────────────────────────────────────────────
    print(f"\n[2] Loading MiniCPM5-1B...")
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained("openbmb/MiniCPM5-1B", trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        "openbmb/MiniCPM5-1B", trust_remote_code=True,
        low_cpu_mem_usage=True, device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    print(f"    Loaded in {time.perf_counter() - t0:.1f}s")
    print(f"    hidden_dim={model.config.hidden_size}")

    # ═════════════════════════════════════════════════════════════════
    # PHASE A: Standard training, 120 epochs, 4 patterns
    # ═════════════════════════════════════════════════════════════════
    print(f"\n{'=' * 72}")
    print(f"PHASE A: 120 EPOCHS — 4 Patterns, lr={LR}")
    print(f"{'=' * 72}")

    agn = create_agn(model, num_patterns=4)
    optimizer = torch.optim.Adam(agn.agn.parameters(), lr=LR)

    config = SuppressionConfig(
        strength=1.0, detection_threshold=0.1, integration_weight=1.0,
        use_contrastive_loss=True, contrastive_margin=0.15, contrastive_alpha=0.03,
    )

    # Pre-tokenize
    train_good_ids = []
    train_flawed_ids = []
    for idx in train_indices:
        train_good_ids.append(
            tok(ds['model_data']['qwen']['text'][idx],
                return_tensors="pt", truncation=True, max_length=256).input_ids.to(device))
        train_flawed_ids.append(
            tok(ds['model_data']['mini_cpm']['text'][idx],
                return_tensors="pt", truncation=True, max_length=256).input_ids.to(device))

    # Pre-training evaluation
    _, _, mean_train_pre, mean_held_pre = evaluate_all(
        agn, tok, ds, train_indices[:3], held_out_indices, device)
    print(f"  Pre-train: train_gap={mean_train_pre:+.4f}, held_gap={mean_held_pre:+.4f}")

    # Training loop with per-epoch tracking
    history = {
        'epoch': [], 'loss': [], 'train_gap': [], 'held_gap': [],
        'train_pos_frac': [], 'held_pos_frac': [],
    }

    for epoch in range(PHASE_A_EPOCHS):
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

        avg_loss = sum(epoch_loss_vals) / len(epoch_loss_vals)

        # Full evaluation every epoch
        train_gaps, held_gaps, mean_train, mean_held = evaluate_all(
            agn, tok, ds, train_indices, held_out_indices, device)

        pos_train = sum(1 for g in train_gaps if g > 0)
        pos_held = sum(1 for g in held_gaps if g > 0)

        history['epoch'].append(epoch + 1)
        history['loss'].append(avg_loss)
        history['train_gap'].append(mean_train)
        history['held_gap'].append(mean_held)
        history['train_pos_frac'].append(pos_train / len(train_gaps))
        history['held_pos_frac'].append(pos_held / len(held_gaps) if held_gaps else 0)

        # Print every 5 epochs + first/last
        if epoch == 0 or (epoch + 1) % 5 == 0 or epoch == PHASE_A_EPOCHS - 1:
            lr_str = f"loss={avg_loss:.6f}"
            train_str = f"train={mean_train:+.4f}"
            held_str = f"held={mean_held:+.4f}"
            pos_str = f"({pos_train}/{len(train_gaps)}✓ {pos_held}/{len(held_gaps)}✓ held)"
            gen_ratio = mean_held / mean_train if mean_train > 0 else 0
            print(f"  Epoch {epoch+1:>3d}/{PHASE_A_EPOCHS}  {lr_str}  {train_str}  {held_str}  gen={gen_ratio:.3f}x  {pos_str}")

    # Phase A summary
    final_loss_a = history['loss'][-1]
    initial_loss_a = history['loss'][0]
    final_train_gap_a = history['train_gap'][-1]
    final_held_gap_a = history['held_gap'][-1]
    gen_ratio_a = final_held_gap_a / final_train_gap_a if final_train_gap_a > 0 else 0

    print(f"\n  ── Phase A Complete ──")
    print(f"  Loss: {initial_loss_a:.6f} → {final_loss_a:.6f} ({(1-final_loss_a/initial_loss_a)*100:.1f}%↓)")
    print(f"  Train gap: {history['train_gap'][0]:+.4f} → {final_train_gap_a:+.4f}")
    print(f"  Held gap:  {history['held_gap'][0]:+.4f} → {final_held_gap_a:+.4f}")
    print(f"  Gen ratio: {gen_ratio_a:.3f}x")

    # Save Phase A checkpoint
    save_agn(agn, CHECKPOINT_DIR / f"phase_a_epoch_{PHASE_A_EPOCHS}.pt")

    # ═════════════════════════════════════════════════════════════════
    # PHASE B: Increase capacity to 8 patterns, continue 30 more epochs
    # ═════════════════════════════════════════════════════════════════
    print(f"\n{'=' * 72}")
    print(f"PHASE B: CAPACITY TEST — Expand to 8 patterns, train {PHASE_B_EPOCHS} more epochs")
    print(f"{'=' * 72}")

    # Save the 4-pattern state so we can compare
    state_4p = {k: v.clone() for k, v in agn.agn.state_dict().items()}

    # Create new AGN with 8 patterns
    del agn
    torch.cuda.empty_cache()
    agn = create_agn(model, num_patterns=8)
    optimizer = torch.optim.Adam(agn.agn.parameters(), lr=LR)

    # Transfer learned pattern_vectors from 4-pattern AGN to first 4 of 8
    agn_sd = agn.agn.state_dict()
    transfer_count = 0
    for k, v in state_4p.items():
        if k in agn_sd and v.shape == agn_sd[k].shape:
            agn_sd[k].copy_(v)
            transfer_count += 1
    print(f"  Transferred {transfer_count} parameter groups from 4→8 pattern AGN")
    print(f"  New 4 pattern vectors (5-8) initialized fresh")

    # Phase B training (with lower LR for fine-tuning)
    optimizer = torch.optim.Adam(agn.agn.parameters(), lr=LR * 0.3)

    for epoch in range(PHASE_B_EPOCHS):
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

        avg_loss = sum(epoch_loss_vals) / len(epoch_loss_vals)
        history['epoch'].append(PHASE_A_EPOCHS + epoch + 1)
        history['loss'].append(avg_loss)

        # Evaluate every epoch (consistent with Phase A)
        train_gaps, held_gaps, mean_train, mean_held = evaluate_all(
            agn, tok, ds, train_indices, held_out_indices, device)
        history['train_gap'].append(mean_train)
        history['held_gap'].append(mean_held)
        pos_train = sum(1 for g in train_gaps if g > 0)
        pos_held = sum(1 for g in held_gaps if g > 0)
        history['train_pos_frac'].append(pos_train / len(train_gaps))
        history['held_pos_frac'].append(pos_held / len(held_gaps) if held_gaps else 0)
        gen_ratio = mean_held / mean_train if mean_train > 0 else 0

        # Print every 5 epochs
        if (epoch + 1) % 5 == 0 or epoch == 0 or epoch == PHASE_B_EPOCHS - 1:
            print(f"  Epoch {PHASE_A_EPOCHS + epoch + 1:>3d}/{PHASE_A_EPOCHS + PHASE_B_EPOCHS}  "
                  f"loss={avg_loss:.6f}  train={mean_train:+.4f}  held={mean_held:+.4f}  "
                  f"gen={gen_ratio:.3f}x  (8 patterns)")

    # Save Phase B checkpoint
    save_agn(agn, CHECKPOINT_DIR / f"phase_b_8p_epoch_{PHASE_A_EPOCHS + PHASE_B_EPOCHS}.pt")

    # ═════════════════════════════════════════════════════════════════
    # FINAL REPORT
    # ═════════════════════════════════════════════════════════════════
    print(f"\n{'=' * 72}")
    print("PLATEAU ANALYSIS RESULTS")
    print("=" * 72)

    # Compute plateau metrics
    last_20_losses = history['loss'][-20:]  # Epochs 101-120 (or Phase B equivalent)
    plateau_volatility = (max(last_20_losses) - min(last_20_losses)) / sum(last_20_losses) * len(last_20_losses) * 100
    early_convergence = history['epoch'][history['loss'].index(min(history['loss']))]

    # Phase A plateau detection: find when loss stopped improving
    # Uses range-over-mean metric instead of strict consecutive check
    plateau_epoch = PHASE_A_EPOCHS  # default = end
    for e_idx in range(15, PHASE_A_EPOCHS):
        recent = history['loss'][e_idx - 15:e_idx]
        mean_loss = sum(recent) / len(recent)
        variation = (max(recent) - min(recent)) / mean_loss
        # Plateau when the 15-epoch range is within 2% of the mean
        if variation < 0.02:
            plateau_epoch = history['epoch'][e_idx]
            break

    print(f"\n  Loss trajectory:")
    print(f"    Initial loss:     {initial_loss_a:.6f}")
    print(f"    Loss at epoch 30: {history['loss'][29]:.6f} " +
          f"(comparable to previous 30-epoch runs)")
    print(f"    Final loss:       {history['loss'][-1]:.6f}")
    print(f"    Plateau epoch:    ~{plateau_epoch}")
    print(f"    Plateau volatility: {plateau_volatility:.2f}% " +
          ("(stable)" if plateau_volatility < 5 else "(unstable)"))

    # Gap trajectory
    print(f"\n  Training gap trajectory:")
    for i in range(0, len(history['train_gap']), max(1, len(history['train_gap']) // 8)):
        ep = history['epoch'][i] if history['epoch'][i] <= PHASE_A_EPOCHS else f"B{history['epoch'][i] - PHASE_A_EPOCHS}"
        print(f"    Epoch {str(ep):>4s}: train_gap={history['train_gap'][i]:+.4f}  held_gap={history['held_gap'][i]:+.4f}")

    # Capacity test result (Phase B)
    phase_b_loss_start = history['loss'][history['epoch'].index(PHASE_A_EPOCHS + 1)]
    phase_b_loss_end = history['loss'][-1]
    loss_change_8p = (phase_b_loss_end - phase_b_loss_start) / phase_b_loss_start * 100

    print(f"\n  Capacity test (4 → 8 patterns):")
    print(f"    Loss before capacity increase: {history['loss'][PHASE_A_EPOCHS - 1]:.6f}")
    print(f"    Loss after 30 more epochs (8p): {phase_b_loss_end:.6f}")
    print(f"    Change: {loss_change_8p:+.2f}%")
    if loss_change_8p < -5:
        print(f"    ⚠ VERDICT: PLATEAU WAS CAPACITY LIMIT — loss dropped {abs(loss_change_8p):.1f}% with 8 patterns")
    elif loss_change_8p < 0:
        print(f"    ⚠ VERDICT: POSSIBLE CAPACITY LIMIT — mild improvement ({abs(loss_change_8p):.1f}%) with 8 patterns")
    else:
        print(f"    ✓ VERDICT: PLATEAU IS ARCHITECTURE LIMIT — 8 patterns did NOT reduce loss further")

    # Gap comparison
    gen_ratio_b = history['held_gap'][-1] / history['train_gap'][-1] if history['train_gap'][-1] > 0 else 0
    print(f"\n  Generalization comparison:")
    print(f"    4p final: train={final_train_gap_a:+.4f} held={final_held_gap_a:+.4f} gen={gen_ratio_a:.3f}x")
    print(f"    8p final: train={history['train_gap'][-1]:+.4f} held={history['held_gap'][-1]:+.4f} gen={gen_ratio_b:.3f}x")

    # Save full history
    history_path = CHECKPOINT_DIR / "training_history.json"
    serializable = {k: v if isinstance(v, list) else v.tolist() for k, v in history.items()}
    with open(history_path, 'w') as f:
        json.dump(serializable, f, indent=2)
    print(f"\n  Full history saved to {history_path}")

    print(f"\n{'=' * 72}")
    print("Done. Checkpoints saved.")
    print("=" * 72)


if __name__ == "__main__":
    main()
