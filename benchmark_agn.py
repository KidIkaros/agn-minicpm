"""
AGN Performance Benchmark Script
================================

Measures the performance of the Artificial Glial Network including:
- GlialLayer.forward latency
- GlialNetwork.forward latency
- AGNWrapper.train_step latency
- AGNWrapper.generate_with_agn latency

Usage:
    python benchmark_agn.py
"""

import torch
import torch.nn as nn
import time
import argparse
from pathlib import Path

# Add project root to path
import sys
sys.path.insert(0, str(Path(__file__).parent))

from glial_layer import GlialLayer, GlialNetwork, AGNWrapper, SuppressionConfig
from unittest.mock import MagicMock


def benchmark_function(func, num_runs=20, warmup=5):
    """Benchmark a function's execution time."""
    # Warmup
    for _ in range(warmup):
        func()
    
    # Benchmark
    times = []
    for _ in range(num_runs):
        start = time.perf_counter()
        func()
        times.append(time.perf_counter() - start)
    
    return {
        'mean_ms': sum(times) / len(times) * 1000,
        'min_ms': min(times) * 1000,
        'max_ms': max(times) * 1000,
        'std_ms': (sum((t - sum(times)/len(times))**2 for t in times) / len(times))**0.5 * 1000
    }


def create_mock_model(num_layers=4, hidden_dim=128, vocab_size=1000):
    """Create a mock base model for benchmarking."""
    base_model = MagicMock()
    base_model.config.hidden_size = hidden_dim
    base_model.config.num_hidden_layers = num_layers
    base_model.config.vocab_size = vocab_size
    
    # Use actual nn.Module so lm_head works correctly
    base_model.model = nn.Module()
    base_model.model.layers = nn.ModuleList([nn.Identity() for _ in range(num_layers)])
    base_model.model.lm_head = nn.Linear(hidden_dim, vocab_size)
    base_model.model.norm = nn.LayerNorm(hidden_dim)
    
    def mock_forward(input_ids, output_hidden_states=False):
        batch, seq_len = input_ids.shape
        hidden_states = [torch.randn(batch, seq_len, hidden_dim) for _ in range(num_layers)]
        result = MagicMock()
        result.hidden_states = hidden_states
        result.logits = torch.randn(batch, seq_len, vocab_size)
        return result
    
    base_model.side_effect = mock_forward
    return base_model


def benchmark_glial_layer(batch=2, seq=8, hidden_dim=128, num_layers=4):
    """Benchmark GlialLayer.forward performance."""
    print(f"\n{'='*60}")
    print("GlialLayer.forward Benchmark")
    print(f"  Config: batch={batch}, seq={seq}, hidden={hidden_dim}, layers={num_layers}")
    print(f"{'='*60}")
    
    layer = GlialLayer(hidden_dim, num_layers, layer_idx=1)
    h = torch.randn(batch, seq, hidden_dim)
    
    result = benchmark_function(lambda: layer(h, None, detach_info=True))
    
    print(f"  Mean:   {result['mean_ms']:.3f} ms")
    print(f"  Min:    {result['min_ms']:.3f} ms")
    print(f"  Max:    {result['max_ms']:.3f} ms")
    print(f"  Std:    {result['std_ms']:.3f} ms")
    
    return result


def benchmark_glial_network(batch=2, seq=8, hidden_dim=128, num_layers=4):
    """Benchmark GlialNetwork.forward performance."""
    print(f"\n{'='*60}")
    print("GlialNetwork.forward Benchmark")
    print(f"  Config: batch={batch}, seq={seq}, hidden={hidden_dim}, layers={num_layers}")
    print(f"{'='*60}")
    
    network = GlialNetwork(hidden_dim, num_layers)
    hidden_states = [torch.randn(batch, seq, hidden_dim) for _ in range(num_layers)]
    
    result = benchmark_function(lambda: network(hidden_states, return_intermediate=True), 
                                num_runs=10, warmup=3)
    
    print(f"  Mean:   {result['mean_ms']:.3f} ms")
    print(f"  Min:    {result['min_ms']:.3f} ms")
    print(f"  Max:    {result['max_ms']:.3f} ms")
    print(f"  Std:    {result['std_ms']:.3f} ms")
    
    return result


def benchmark_train_step(batch=2, seq=8, hidden_dim=128, num_layers=4):
    """Benchmark AGNWrapper.train_step performance."""
    print(f"\n{'='*60}")
    print("AGNWrapper.train_step Benchmark")
    print(f"  Config: batch={batch}, seq={seq}, hidden={hidden_dim}, layers={num_layers}")
    print(f"{'='*60}")
    
    base_model = create_mock_model(num_layers, hidden_dim)
    # Delete base_model.lm_head if exists (MagicMock auto-creates attributes)
    if hasattr(base_model, 'lm_head'):
        delattr(base_model, 'lm_head')
    
    agn = AGNWrapper(base_model, inject_at_layers=list(range(num_layers)))
    
    input_ids = torch.randint(0, 1000, (batch, seq))
    labels = torch.randint(0, 1000, (batch, seq))
    
    result = benchmark_function(lambda: agn.train_step(input_ids, labels=labels),
                                num_runs=10, warmup=3)
    
    print(f"  Mean:   {result['mean_ms']:.3f} ms")
    print(f"  Min:    {result['min_ms']:.3f} ms")
    print(f"  Max:    {result['max_ms']:.3f} ms")
    print(f"  Std:    {result['std_ms']:.3f} ms")
    
    return result


def benchmark_generate_with_agn(batch=1, seq=5, hidden_dim=128, num_layers=4, max_new_tokens=10):
    """Benchmark AGNWrapper.generate_with_agn performance."""
    print(f"\n{'='*60}")
    print("AGNWrapper.generate_with_agn Benchmark")
    print(f"  Config: batch={batch}, seq={seq}, max_new={max_new_tokens}")
    print(f"{'='*60}")
    
    base_model = create_mock_model(num_layers, hidden_dim)
    # Delete base_model.lm_head if exists
    if hasattr(base_model, 'lm_head'):
        delattr(base_model, 'lm_head')
    
    agn = AGNWrapper(base_model, inject_at_layers=list(range(num_layers)))
    agn.register_hooks()
    
    input_ids = torch.randint(0, 1000, (batch, seq))
    
    def run_generate():
        # Reset state for each run
        agn._generation_mode = False
        agn._suppression_cache = {}
        return agn.generate_with_agn(input_ids, max_new_tokens=max_new_tokens, 
                                     temperature=0.7, suppression_config=SuppressionConfig())
    
    result = benchmark_function(run_generate, num_runs=5, warmup=2)
    
    print(f"  Mean:   {result['mean_ms']:.3f} ms")
    print(f"  Min:    {result['min_ms']:.3f} ms")
    print(f"  Max:    {result['max_ms']:.3f} ms")
    print(f"  Std:    {result['std_ms']:.3f} ms")
    
    return result


def compare_suppression_configs(batch=2, seq=8, hidden_dim=128, num_layers=4):
    """Compare performance with different SuppressionConfig settings."""
    print(f"\n{'='*60}")
    print("SuppressionConfig Comparison")
    print(f"{'='*60}")
    
    configs = [
        ("Default (0.5, 0.3, 0.5)", SuppressionConfig()),
        ("High suppression (0.9, 0.2, 0.8)", SuppressionConfig(strength=0.9, detection_threshold=0.2, integration_weight=0.8)),
        ("Low suppression (0.1, 0.5, 0.2)", SuppressionConfig(strength=0.1, detection_threshold=0.5, integration_weight=0.2)),
        ("Disabled (0.0, 1.0, 0.0)", SuppressionConfig(strength=0.0, detection_threshold=1.0, integration_weight=0.0)),
    ]
    
    results = []
    for name, config in configs:
        base_model = create_mock_model(num_layers, hidden_dim)
        if hasattr(base_model, 'lm_head'):
            delattr(base_model, 'lm_head')
        
        agn = AGNWrapper(base_model, inject_at_layers=list(range(num_layers)))
        input_ids = torch.randint(0, 1000, (batch, seq))
        labels = torch.randint(0, 1000, (batch, seq))
        
        def run_with_config(cfg=config):
            return agn.train_step(input_ids, labels=labels, suppression_config=cfg)
        
        timing = benchmark_function(run_with_config, num_runs=10, warmup=3)
        print(f"  {name}: {timing['mean_ms']:.3f} ms (mean)")
        results.append((name, timing))
    
    return results


def main():
    parser = argparse.ArgumentParser(description="AGN Performance Benchmark")
    parser.add_argument('--batch', type=int, default=2, help='Batch size')
    parser.add_argument('--seq', type=int, default=8, help='Sequence length')
    parser.add_argument('--hidden', type=int, default=128, help='Hidden dimension')
    parser.add_argument('--layers', type=int, default=4, help='Number of layers')
    parser.add_argument('--skip-train', action='store_true', help='Skip train_step benchmark')
    parser.add_argument('--skip-generate', action='store_true', help='Skip generate benchmark')
    parser.add_argument('--compare-configs', action='store_true', help='Compare different SuppressionConfig settings')
    
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("AGN PERFORMANCE BENCHMARK")
    print("="*60)
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    
    # Run benchmarks
    benchmark_glial_layer(args.batch, args.seq, args.hidden, args.layers)
    benchmark_glial_network(args.batch, args.seq, args.hidden, args.layers)
    
    if not args.skip_train:
        benchmark_train_step(args.batch, args.seq, args.hidden, args.layers)
    
    if not args.skip_generate:
        benchmark_generate_with_agn(1, args.seq, args.hidden, args.layers)
    
    if args.compare_configs:
        compare_suppression_configs(args.batch, args.seq, args.hidden, args.layers)
    
    print("\n" + "="*60)
    print("Benchmark complete!")
    print("="*60)


if __name__ == "__main__":
    main()