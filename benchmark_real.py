"""
Real-Model AGN Benchmark (GPU, bfloat16)
========================================

Loads MiniCPM5-1B via load_agn_model() on GPU with bfloat16 and benchmarks:
- train_step latency
- generate_with_agn throughput (tokens/sec)

Usage:
    python benchmark_real.py
"""

import torch
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from __init__ import load_agn_model, auto_detect_device, auto_dtype, gpu_info
from glial_layer import SuppressionConfig

NUM_WARMUP = 3
NUM_RUNS = 10
MAX_NEW_TOKENS = 20


def benchmark(name, func, warmup=NUM_WARMUP, runs=NUM_RUNS):
    """Benchmark a function, returning (mean_ms, min_ms, max_ms)."""
    for _ in range(warmup):
        func()

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    times = []
    for _ in range(runs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        func()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)

    mean_ms = sum(times) / len(times) * 1000
    min_ms = min(times) * 1000
    max_ms = max(times) * 1000
    print(f"  {name}: {mean_ms:.1f} ms (min={min_ms:.1f}, max={max_ms:.1f}, n={runs})")
    return mean_ms, min_ms, max_ms


def main():
    print("=" * 60)
    print("REAL-MODEL AGN BENCHMARK (GPU, bfloat16)")
    print("=" * 60)

    # Show GPU info
    info = gpu_info()
    print(f"  Device:    {info['device']}")
    print(f"  GPU:       {info['gpu_name']}")
    print(f"  Dtype:     {info['dtype']}")
    print(f"  PyTorch:   {info['pytorch_version']}")
    print(f"  HIP:       {info['hip_version']}")

    # Load model
    print(f"\nLoading MiniCPM5-1B with AGN (GPU + bfloat16)...")
    t0 = time.perf_counter()
    model, agn_wrapper, tokenizer = load_agn_model(
        "openbmb/MiniCPM5-1B",
        num_patterns=4,
    )
    load_time = time.perf_counter() - t0
    print(f"  Loaded in {load_time:.1f}s")

    # Model info
    total_params = sum(p.numel() for p in model.parameters())
    agn_params = sum(p.numel() for p in agn_wrapper.agn.parameters())
    model_device = next(model.parameters()).device
    model_dtype = next(model.parameters()).dtype
    print(f"  Base params:  {total_params / 1e6:.0f}M")
    print(f"  AGN params:   {agn_params / 1e6:.0f}M")
    print(f"  Device:       {model_device}")
    print(f"  Dtype:        {model_dtype}")

    # --- Benchmark: train_step ---
    print(f"\n{'─' * 60}")
    print("train_step (batch=1, seq=16)")

    text = "What is the capital of France? The capital of France is Paris."
    tokens = tokenizer(text, return_tensors="pt")
    input_ids = tokens.input_ids.to(model_device)
    labels = input_ids.clone()

    config = SuppressionConfig(strength=0.5, detection_threshold=0.3, integration_weight=0.5)

    def run_train():
        loss = agn_wrapper.train_step(input_ids, labels=labels, suppression_config=config)
        return loss

    benchmark("train_step", run_train)

    # Report GPU memory if available
    if torch.cuda.is_available():
        mem_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
        print(f"  GPU memory peak: {mem_mb:.0f} MB")

    # --- Benchmark: generate_with_agn ---
    print(f"\n{'─' * 60}")
    print(f"generate_with_agn (batch=1, max_new={MAX_NEW_TOKENS})")

    prompt = "What is 15 + 27?"
    gen_tokens = tokenizer(prompt, return_tensors="pt")
    gen_input_ids = gen_tokens.input_ids.to(model_device)

    def run_generate():
        return agn_wrapper.generate_with_agn(
            gen_input_ids,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=0.7,
            suppression_config=config,
        )

    mean_ms, _, _ = benchmark("generate_with_agn", run_generate, warmup=2, runs=5)
    tokens_per_sec = MAX_NEW_TOKENS / (mean_ms / 1000)
    print(f"  Throughput: {tokens_per_sec:.1f} tokens/sec")

    # Show sample output
    with torch.no_grad():
        output_ids = run_generate()
        output_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        print(f"  Output: \"{output_text}\"")

    # --- Benchmark: Baseline generate (no AGN) ---
    print(f"\n{'─' * 60}")
    print(f"Baseline (no AGN) generate (batch=1, max_new={MAX_NEW_TOKENS})")

    def run_baseline():
        return model.generate(
            gen_input_ids,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )

    mean_ms, _, _ = benchmark("baseline generate", run_baseline, warmup=2, runs=5)
    tokens_per_sec = MAX_NEW_TOKENS / (mean_ms / 1000)
    print(f"  Throughput: {tokens_per_sec:.1f} tokens/sec")

    with torch.no_grad():
        output_ids = run_baseline()
        output_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        print(f"  Output: \"{output_text}\"")

    print(f"\n{'=' * 60}")
    print("Benchmark complete!")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
