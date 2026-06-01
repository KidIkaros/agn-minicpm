#!/usr/bin/env python3
"""
Real MiniCPM + AGN Integration Demo
====================================

This script demonstrates the Artificial Glial Network working with a real
MiniCPM5-1B model loaded from local cache. It shows:

1. Model loading and AGN wrapping
2. Text generation with AGN suppression
3. Text generation WITHOUT AGN suppression (baseline)
4. Training step with contrastive loss
5. Suppression metrics monitoring

Requirements:
    - MiniCPM5-1B model cached locally (pip install transformers)
    - Torch with accelerate

Usage:
    python demo_real.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
try:
    from agn_minicpm import load_agn_model, SuppressionConfig, gpu_info, auto_detect_device, auto_dtype
except ImportError:
    from __init__ import load_agn_model, SuppressionConfig, gpu_info, auto_detect_device, auto_dtype


def separator(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def main():
    separator("Real MiniCPM5-1B + AGN Integration Demo")

    # ---------------------------------------------------------------
    # Step 1: Load model with AGN
    # ---------------------------------------------------------------
    separator("Step 1: Loading Model + AGN")

    # Show GPU/device info
    gi = gpu_info()
    print(f"\n  PyTorch: {gi['pytorch_version']}")
    backend = "ROCm" if gi['hip_version'] else ("CUDA" if gi['cuda_available'] else "CPU")
    print(f"  Backend: {backend} {'v'+gi['hip_version'] if gi['hip_version'] else ''}")
    print(f"  Device: {gi['device']} (GPU count: {gi['gpu_count']})")
    if gi['gpu_name']:
        print(f"  GPU: {gi['gpu_name']}")

    model, agn, tokenizer = load_agn_model(
        model_name_or_path="openbmb/MiniCPM5-1B",
        num_patterns=4,
        suppression_strength=1.0,
    )

    print(f"\n  Base model: {type(model).__name__}")
    print(f"  Hidden size: {model.config.hidden_size}")
    print(f"  Layers: {model.config.num_hidden_layers}")
    print(f"  Vocab size: {model.config.vocab_size}")
    print(f"  Device: {next(model.parameters()).device}")
    print(f"  Dtype: {next(model.parameters()).dtype}")
    print(f"  AGN glial layers: {len(agn.agn.glial_layers)}")
    print(f"  AGN inject layers: {len(agn.inject_at_layers)}")

    # ---------------------------------------------------------------
    # Step 2: Generation test - math question (should be clean)
    # ---------------------------------------------------------------
    separator("Step 2: Generation Test (Math)")

    prompts = [
        "What is 15 + 27? The answer is",
        "Solve: 100 - 37 =",
        "What is the capital of France?",
    ]

    for prompt in prompts:
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids

        # Generate WITH AGN suppression
        output_agn = agn.generate_with_agn(
            input_ids,
            max_new_tokens=20,
            temperature=0.0,
            top_p=1.0,
            suppression_config=SuppressionConfig(
                strength=0.5,
                detection_threshold=0.3,
                integration_weight=0.5
            )
        )
        decoded_agn = tokenizer.decode(output_agn[0], skip_special_tokens=True)

        print(f"\n  Prompt: {prompt}")
        print(f"  AGN:    {decoded_agn}")

    # ---------------------------------------------------------------
    # Step 3: Generation WITHOUT AGN (baseline)
    # ---------------------------------------------------------------
    separator("Step 3: Generation WITHOUT AGN (Baseline)")

    for prompt in prompts[:2]:
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids
        # Move to model device for GPU inference
        input_ids = input_ids.to(next(model.parameters()).device)

        with torch.no_grad():
            for _ in range(20):
                outputs = model(input_ids)
                next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                input_ids = torch.cat([input_ids, next_token], dim=1)
                eos = getattr(model.config, 'eos_token_id', None)
                if eos is not None and next_token.item() == eos:
                    break

        decoded_baseline = tokenizer.decode(input_ids[0].cpu(), skip_special_tokens=True)
        print(f"\n  Prompt:    {prompt}")
        print(f"  Baseline:  {decoded_baseline}")

    # ---------------------------------------------------------------
    # Step 4: Training step demo
    # ---------------------------------------------------------------
    separator("Step 4: Training Step Demo")

    train_texts = [
        "Hello, how are you doing today?",
        "The weather is beautiful outside.",
        "Machine learning is a subset of artificial intelligence.",
    ]

    total_loss = 0.0
    model_device = next(model.parameters()).device
    for text in train_texts:
        tokens = tokenizer(text, return_tensors="pt")
        input_ids = tokens.input_ids.to(model_device)
        labels = input_ids.clone()

        loss = agn.train_step(
            input_ids, labels=labels,
            suppression_config=SuppressionConfig(
                strength=0.5,
                detection_threshold=0.3,
                integration_weight=0.5
            )
        )
        total_loss += loss.item()

    avg_loss = total_loss / len(train_texts)
    print(f"\n  Trained on {len(train_texts)} examples")
    print(f"  Average loss: {avg_loss:.4f}")

    # ---------------------------------------------------------------
    # Step 5: Suppression metrics
    # ---------------------------------------------------------------
    separator("Step 5: Suppression Metrics")

    metrics = agn.get_suppression_metrics()
    print(f"  Injected layers: {metrics['layer_count']}")

    if metrics['detection_stats']:
        ds = metrics['detection_stats']
        print(f"  Detection - mean: {ds['mean']:.4f}, samples: {ds['count']}")

    if metrics['suppression_stats']:
        ss = metrics['suppression_stats']
        print(f"  Suppression - mean: {ss['mean']:.4f}, samples: {ss['count']}")

    # ---------------------------------------------------------------
    # Step 6: Parameter stats
    # ---------------------------------------------------------------
    separator("Step 6: Training Configuration")

    param_groups = agn.get_trainable_parameters(lr=1e-5, agn_lr=1e-4)
    print(f"  Parameter groups: {len(param_groups)}")
    print(f"  Base model params: {len(param_groups[0]['params'])} (lr={param_groups[0]['lr']})")
    print(f"  AGN params: {len(param_groups[1]['params'])} (lr={param_groups[1]['lr']})")

    # Count total AGN parameters
    agn_total = sum(p.numel() for p in param_groups[1]['params'])
    base_total = sum(p.numel() for p in param_groups[0]['params'])
    print(f"\n  Base model total params: {base_total:,}")
    print(f"  AGN total params: {agn_total:,}")
    print(f"  AGN/Baseline ratio: {agn_total/base_total*100:.2f}%")

    # ---------------------------------------------------------------
    # Summary
    # ---------------------------------------------------------------
    separator("Demo Complete!")
    print(f"\n  ✅ Model loads and wraps with AGN successfully")
    print(f"  ✅ Generation with AGN suppression works")
    print(f"  ✅ Training step with contrastive loss works")
    print(f"  ✅ Suppression metrics available")
    print(f"  ✅ Training configuration ready")
    print(f"\n  Next steps:")
    print(f"    - Train AGN on MCQ data for pattern suppression")
    print(f"    - Run benchmarks: python benchmark_agn.py")
    print(f"    - Compare behaviors: python train_compare.py")
    print()


if __name__ == "__main__":
    main()
