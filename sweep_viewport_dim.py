"""
Sweep viewport dimensions to compare how canonical space size affects
quality detection performance.

Trains quality-detection AGNs at vp=512, 1024, 2048 and compares:
- Loss reduction
- Training gap (mean + positive fraction)
- Held-out generalization gap + ratio
- Per-layer importance distribution

Usage:
  python sweep_viewport_dim.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
import time
from transformers import AutoModelForCausalLM, AutoTokenizer
from __init__ import save_agn
from glial_layer import AGNWrapper, SuppressionConfig

torch.manual_seed(42)

# Config
VIEWPORT_DIMS = [512, 1024, 2048]
NUM_EPOCHS = 30
LR = 1e-3
INJECT_LAYERS = [0, 6, 12, 18, 23]

# ── Helpers ──────────────────────────────────────────────────────────

def compute_detections(agn_wrapper, input_ids):
    """Per-layer detection strengths."""
    agn_wrapper._sync_agn_device()
    agn_wrapper.agn.detection_history.clear()
    agn_wrapper.remove_hooks()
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


def train_one_vp(vp_dim, ds, train_indices, held_out_indices,
                 tokenizer, device, model):
    """Train AGN at a given viewport dimension. Returns metrics dict."""
    print(f"\n{'═' * 72}")
    print(f"TRAINING: viewport_dim = {vp_dim}  "
          f"(MiniCPM hidden = {model.config.hidden_size})")
    print(f"{'═' * 72}")

    # Create fresh AGN
    agn = AGNWrapper(model, num_patterns=4,
                     inject_at_layers=INJECT_LAYERS,
                     viewport_dim=vp_dim)
    agn._sync_agn_device()

    # Pre-tokenize
    train_good_ids = []
    train_flawed_ids = []
    for idx in train_indices:
        train_good_ids.append(
            tokenizer(ds['model_data']['qwen']['text'][idx],
                      return_tensors="pt", truncation=True, max_length=256).input_ids.to(device))
        train_flawed_ids.append(
            tokenizer(ds['model_data']['mini_cpm']['text'][idx],
                      return_tensors="pt", truncation=True, max_length=256).input_ids.to(device))

    config = SuppressionConfig(
        strength=1.0, detection_threshold=0.1, integration_weight=1.0,
        use_contrastive_loss=True, contrastive_margin=0.15, contrastive_alpha=0.03,
    )
    optimizer = torch.optim.Adam(agn.agn.parameters(), lr=LR)

    # Pre-training gap
    pre_gaps = []
    for i in range(min(3, len(train_indices))):
        g, _, _, _, _ = measure_quality_gap(
            agn, tokenizer,
            ds['model_data']['qwen']['text'][train_indices[i]],
            ds['model_data']['mini_cpm']['text'][train_indices[i]], device)
        pre_gaps.append(g)
    print(f"  Pre-training gap (sample): {sum(pre_gaps)/len(pre_gaps):+.4f}")

    # Training loop
    epoch_metrics = []  # [(epoch, loss, train_gap_sample)]
    for epoch in range(NUM_EPOCHS):
        agn.train()
        epoch_loss = []
        for i in range(len(train_indices)):
            optimizer.zero_grad()
            loss = agn.train_step_contrastive(
                input_ids_mcq=train_flawed_ids[i],
                input_ids_normal=train_good_ids[i],
                labels=None, suppression_config=config, return_loss=False,
            )
            loss.backward()
            optimizer.step()
            epoch_loss.append(loss.item())

        avg_loss = sum(epoch_loss) / len(epoch_loss)

        # Sample train gap every 5 epochs
        if (epoch + 1) % 5 == 0 or epoch == 0:
            gap_samples = []
            for i in range(min(3, len(train_indices))):
                g, _, _, _, _ = measure_quality_gap(
                    agn, tokenizer,
                    ds['model_data']['qwen']['text'][train_indices[i]],
                    ds['model_data']['mini_cpm']['text'][train_indices[i]], device)
                gap_samples.append(g)
            sample_gap = sum(gap_samples) / len(gap_samples)
            epoch_metrics.append((epoch + 1, avg_loss, sample_gap))
            print(f"    Epoch {epoch+1:>2d}/{NUM_EPOCHS}  loss={avg_loss:.6f}  "
                  f"train_gap={sample_gap:+.4f}")

    # Final evaluation on ALL training pairs
    print(f"\n  Evaluating on all {len(train_indices)} training pairs...")
    train_gaps = []
    for idx in train_indices:
        g, _, _, _, _ = measure_quality_gap(
            agn, tokenizer,
            ds['model_data']['qwen']['text'][idx],
            ds['model_data']['mini_cpm']['text'][idx], device)
        train_gaps.append(g)

    mean_train_gap = sum(train_gaps) / len(train_gaps)
    pos_train = sum(1 for g in train_gaps if g > 0)

    # Held-out evaluation
    print(f"  Evaluating on {len(held_out_indices)} held-out pairs...")
    held_gaps = []
    for idx in held_out_indices:
        g, _, _, _, _ = measure_quality_gap(
            agn, tokenizer,
            ds['model_data']['qwen']['text'][idx],
            ds['model_data']['mini_cpm']['text'][idx], device)
        held_gaps.append(g)

    mean_held_gap = sum(held_gaps) / len(held_gaps) if held_gaps else 0
    pos_held = sum(1 for g in held_gaps if g > 0)
    gen_ratio = mean_held_gap / mean_train_gap if mean_train_gap > 0 else 0

    # Per-layer analysis on training data
    print(f"  Per-layer analysis (train set, mean gap by layer)...")
    layer_gaps = {l: [] for l in INJECT_LAYERS}
    for idx in train_indices:
        good_text = ds['model_data']['qwen']['text'][idx]
        flawed_text = ds['model_data']['mini_cpm']['text'][idx]
        g_good_ids = tokenizer(good_text, return_tensors="pt", truncation=True,
                                max_length=256).input_ids.to(device)
        g_flawed_ids = tokenizer(flawed_text, return_tensors="pt", truncation=True,
                                  max_length=256).input_ids.to(device)
        good_dets = compute_detections(agn, g_good_ids)
        flawed_dets = compute_detections(agn, g_flawed_ids)
        for li, layer in enumerate(INJECT_LAYERS):
            layer_gaps[layer].append(good_dets[li] - flawed_dets[li])

    total_abs = sum(abs(sum(layer_gaps[l]) / len(layer_gaps[l])) for l in INJECT_LAYERS)
    layer_importance = {}
    for layer in INJECT_LAYERS:
        lg = sum(layer_gaps[layer]) / len(layer_gaps[layer])
        layer_importance[layer] = abs(lg) / total_abs if total_abs > 0 else 0

    # Save AGN
    save_path = f"/tmp/agn_quality_vp{vp_dim}.pt"
    save_agn(agn, save_path)
    print(f"  Saved to {save_path}")

    del agn
    torch.cuda.empty_cache()

    return {
        "viewport_dim": vp_dim,
        "initial_loss": epoch_metrics[0][1] if epoch_metrics else 0,
        "final_loss": epoch_metrics[-1][1] if epoch_metrics else 0,
        "loss_reduction_pct": (1 - epoch_metrics[-1][1] / epoch_metrics[0][1]) * 100 if epoch_metrics and epoch_metrics[0][1] > 0 else 0,
        "mean_train_gap": mean_train_gap,
        "pos_train_frac": pos_train / len(train_gaps),
        "mean_held_gap": mean_held_gap,
        "pos_held_frac": pos_held / len(held_gaps) if held_gaps else 0,
        "gen_ratio": gen_ratio,
        "layer_importance": layer_importance,
        "epoch_metrics": epoch_metrics,
        "save_path": save_path,
    }


def main():
    print("=" * 72)
    print("VIEWPORT DIMENSION SWEEP")
    print(f"  Dimensions: {VIEWPORT_DIMS}")
    print(f"  Epochs: {NUM_EPOCHS}, LR: {LR}, Seed: 42")
    print("=" * 72)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load dataset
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

    print(f"\n  Train: {len(train_indices)} pairs, Held-out: {len(held_out_indices)} pairs")

    # Load model ONCE (shared across all vp dims) — no AGN attached
    # We use direct AutoModel loading (not load_agn_model) to avoid
    # persistent hooks interfering with fresh AGNs created per run.
    print(f"\n  Loading MiniCPM5-1B...")
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained("openbmb/MiniCPM5-1B", trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        "openbmb/MiniCPM5-1B",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    print(f"  Model loaded in {time.perf_counter() - t0:.1f}s")
    print(f"  hidden_dim={model.config.hidden_size}\n")

    # Train at each viewport dimension
    results = []
    for vp_dim in VIEWPORT_DIMS:
        result = train_one_vp(vp_dim, ds, train_indices, held_out_indices,
                              tok, device, model)
        results.append(result)

    # ── Comparison table ────────────────────────────────────────────
    print(f"\n{'=' * 72}")
    print("COMPARISON: Viewport Dimension vs Quality Detection")
    print(f"{'=' * 72}")

    print(f"\n{'Metric':<30s}  {'vp=512':>12s}  {'vp=1024':>12s}  {'vp=2048':>12s}")
    print(f"{'─' * 30}  {'─' * 12}  {'─' * 12}  {'─' * 12}")

    vp_labels = [f"vp={r['viewport_dim']}" for r in results]

    # Loss
    print(f"{'Initial loss':<30s}", end="")
    for r in results:
        print(f"  {r['initial_loss']:>9.4f} ", end="")
    print()

    print(f"{'Final loss':<30s}", end="")
    for r in results:
        print(f"  {r['final_loss']:>9.4f} ", end="")
    print()

    print(f"{'Loss reduction %':<30s}", end="")
    for r in results:
        print(f"  {r['loss_reduction_pct']:>8.0f}%  ", end="")
    print()

    # Training
    print(f"{'Train mean gap':<30s}", end="")
    for r in results:
        print(f"  {r['mean_train_gap']:>+10.4f} ", end="")
    print()

    print(f"{'Train positive fraction':<30s}", end="")
    for r in results:
        print(f"  {r['pos_train_frac']:>8.0%}   ", end="")
    print()

    # Held-out
    print(f"{'Held-out mean gap':<30s}", end="")
    for r in results:
        print(f"  {r['mean_held_gap']:>+10.4f} ", end="")
    print()

    print(f"{'Held-out positive fraction':<30s}", end="")
    for r in results:
        print(f"  {r['pos_held_frac']:>8.0%}   ", end="")
    print()

    print(f"{'Generalization ratio':<30s}", end="")
    for r in results:
        print(f"  {r['gen_ratio']:>9.3f}x ", end="")
    print()

    # Layer importance
    print(f"\n{'─' * 72}")
    print(f"Per-layer importance by viewport:")
    print(f"{'Layer':<10s}", end="")
    for r in results:
        print(f"  vp={r['viewport_dim']:<12d}", end="")
    print()
    print(f"{'─' * 10}", end="")
    for _ in results:
        print(f"  {'─' * 14}", end="")
    print()

    for layer in INJECT_LAYERS:
        print(f"L{layer:<2d} (idx {layer:<2d})  ", end="")
        for r in results:
            imp = r['layer_importance'].get(layer, 0)
            print(f"  {imp:>10.1%}    ", end="")
        print()

    # Best viewport
    best_vp = max(results, key=lambda r: r['gen_ratio'])
    best_train = max(results, key=lambda r: r['mean_train_gap'])
    print(f"\n{'─' * 72}")
    print(f"  Best generalization: vp={best_vp['viewport_dim']} "
          f"(gen_ratio={best_vp['gen_ratio']:.3f}x, held_gap={best_vp['mean_held_gap']:+.4f})")
    print(f"  Best training:      vp={best_train['viewport_dim']} "
          f"(train_gap={best_train['mean_train_gap']:+.4f}, "
          f"{best_train['pos_train_frac']:.0%} positive)")
    print(f"{'=' * 72}")


if __name__ == "__main__":
    main()
