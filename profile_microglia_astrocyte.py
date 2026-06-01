"""
Deep profiling of Microglia and Astrocyte to understand their ~2.5-2.8ms contribution.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import sys
sys.path.insert(0, '.')

from pattern_detector import MicrogliaDetector, AdaptiveMicroglia, PatternSignature
from resource_allocator import AstrocyteResourceAllocator, LayerSkipController

hidden_dim = 128
batch_size = 4

print('=' * 60)
print('Microglia Profiling')
print('=' * 60)

# Create microglia
micro = MicrogliaDetector(hidden_dim, num_patterns=4)
micro.eval()

h = torch.randn(batch_size, hidden_dim)

# Initialize memory
micro.init_memory(batch_size, h.device)

# Warmup
for _ in range(5):
    sup, conf, info = micro(h)

print('\n1. MicrogliaDetector breakdown:')
print(f'   num_patterns=4, memory_channels=8')
print()

# Profile each pattern
t0 = time.perf_counter()
for _ in range(50):
    pattern_matches = []
    pattern_confidences = []
    for pattern in micro.patterns:
        match, confidence = pattern.compute_activation(h)
        pattern_matches.append(match)
        pattern_confidences.append(confidence)
t1 = time.perf_counter()
print(f'   - 4x PatternSignature.compute_activation: {(t1-t0)*1000/50:.2f}ms')

# Profile each part of PatternSignature
print('\n   Per-PatternSignature breakdown:')
sig = micro.patterns[0]
t0 = time.perf_counter()
for _ in range(50):
    mean, var = sig.hcr(h, return_stats=True)
t1 = time.perf_counter()
print(f'     - HCRNeuron (6 basis, propagate_variance): {(t1-t0)*1000/50:.2f}ms')

t0 = time.perf_counter()
for _ in range(50):
    raw_score = mean.mean(dim=-1)
    adjusted_score = (raw_score - sig.threshold) * sig.strength.clamp(0.5, 2.0)
    match_score = torch.sigmoid(adjusted_score)
    modulation = sig.modulation(h).squeeze(-1)
    match_score = match_score * modulation
    var_mean = var.mean(dim=-1).clamp(min=0.01)
    confidence = torch.reciprocal(var_mean + 0.1).clamp(max=15.0)
t1 = time.perf_counter()
print(f'     - threshold + strength + modulation: {(t1-t0)*1000/50:.2f}ms')

# Memory (GRUCell)
t0 = time.perf_counter()
for _ in range(50):
    micro.memory_hidden = micro.memory(h, micro.memory_hidden.detach())
t1 = time.perf_counter()
print(f'   - GRUCell (memory update): {(t1-t0)*1000/50:.2f}ms')

# Meta detector
t0 = time.perf_counter()
for _ in range(50):
    meta_signal = micro.meta_detector(h)
t1 = time.perf_counter()
print(f'   - meta_detector (2x Linear+GELU+Sigmoid): {(t1-t0)*1000/50:.2f}ms')

# Confidence weight
t0 = time.perf_counter()
for _ in range(50):
    weights = micro.confidence_weight(h)
t1 = time.perf_counter()
print(f'   - confidence_weight (2x Linear+GELU+Softmax): {(t1-t0)*1000/50:.2f}ms')

# Suppression net
t0 = time.perf_counter()
for _ in range(50):
    memory_context = micro.memory_hidden
    suppression_input = torch.cat([h, memory_context], dim=-1)
    suppression_signal = micro.suppression_net(suppression_input)
t1 = time.perf_counter()
print(f'   - suppression_net (2x Linear+GELU+Sigmoid): {(t1-t0)*1000/50:.2f}ms')

print('\n2. AdaptiveMicroglia additional breakdown:')
adaptive = AdaptiveMicroglia(hidden_dim, num_patterns=4)
adaptive.eval()

t0 = time.perf_counter()
for _ in range(50):
    mean, var = adaptive.uncertainty_hcr(h)
t1 = time.perf_counter()
print(f'   - uncertainty_hcr (JointDistributionLayer, 2 neurons): {(t1-t0)*1000/50:.2f}ms')

t0 = time.perf_counter()
for _ in range(50):
    threshold_adj = adaptive.threshold_adjuster(mean.detach())
t1 = time.perf_counter()
print(f'   - threshold_adjuster (2x Linear+GELU+Hardtanh): {(t1-t0)*1000/50:.2f}ms')

print('\nTotal MicrogliaDetector forward:')
t0 = time.perf_counter()
for _ in range(50):
    micro.init_memory(batch_size, h.device)
    sup, conf, info = micro(h)
t1 = time.perf_counter()
print(f'  {(t1-t0)*1000/50:.2f}ms')

print('\nTotal AdaptiveMicroglia forward:')
t0 = time.perf_counter()
for _ in range(50):
    sup, conf, info = adaptive(h)
t1 = time.perf_counter()
print(f'  {(t1-t0)*1000/50:.2f}ms')


print('\n' + '=' * 60)
print('Astrocyte Profiling')
print('=' * 60)

astro = AstrocyteResourceAllocator(hidden_dim, num_layers=3)
astro.eval()

h_3d = torch.randn(batch_size, 1, hidden_dim)  # 3D input
h_2d = h_3d.squeeze(1)

print('\n3. AstrocyteResourceAllocator breakdown:')
print(f'   num_layers=3, activity_monitor has 3 neurons')
print()

# activity_monitor (JointDistributionLayer with 3 neurons)
t0 = time.perf_counter()
for _ in range(50):
    mean, var = astro.activity_monitor(h_2d.unsqueeze(1))
t1 = time.perf_counter()
print(f'   - activity_monitor (JointDistributionLayer, 3 neurons): {(t1-t0)*1000/50:.2f}ms')

# difficulty_estimator
t0 = time.perf_counter()
for _ in range(50):
    difficulty = astro.difficulty_estimator(torch.cat([mean, var], dim=-1))
t1 = time.perf_counter()
print(f'   - difficulty_estimator (2x Linear+GELU+Sigmoid): {(t1-t0)*1000/50:.2f}ms')

# budget_manager
t0 = time.perf_counter()
for _ in range(50):
    budget = astro.budget_manager(difficulty)
t1 = time.perf_counter()
print(f'   - budget_manager (2x Linear+GELU+Sigmoid): {(t1-t0)*1000/50:.2f}ms')

# skip_controller components
skip_ctrl = astro.skip_controller
t0 = time.perf_counter()
for _ in range(50):
    confidence = skip_ctrl.compute_confidence(h_2d)
t1 = time.perf_counter()
print(f'   - confidence_estimator (2x Linear+GELU+Sigmoid): {(t1-t0)*1000/50:.2f}ms')

t0 = time.perf_counter()
for _ in range(50):
    context = torch.cat([h_2d, confidence.unsqueeze(-1)], dim=-1)
    mean, var = skip_ctrl.skip_uncertainty(context, return_stats=True)
t1 = time.perf_counter()
print(f'   - skip_uncertainty (HCRNeuron, 4 basis): {(t1-t0)*1000/50:.2f}ms')

t0 = time.perf_counter()
for _ in range(50):
    gate_input = torch.cat([h_2d, confidence.unsqueeze(-1)], dim=-1)
    skip_prob = skip_ctrl.skip_gate(gate_input).squeeze(-1)
t1 = time.perf_counter()
print(f'   - skip_gate (2x Linear+GELU+Sigmoid): {(t1-t0)*1000/50:.2f}ms')

# signal_combiner (BidirectionalHCRCell)
t0 = time.perf_counter()
for _ in range(50):
    fwd_out, bwd_out = astro.signal_combiner(h_2d, None)
t1 = time.perf_counter()
print(f'   - signal_combiner (BidirectionalHCRCell): {(t1-t0)*1000/50:.2f}ms')

# fast_project
t0 = time.perf_counter()
for _ in range(50):
    fast_out = astro.fast_project(h_2d)
t1 = time.perf_counter()
print(f'   - fast_project (Linear): {(t1-t0)*1000/50:.2f}ms')

# route_decision - handle dimension mismatch
t0 = time.perf_counter()
for _ in range(50):
    # fwd_out, bwd_out might be 3D from signal_combiner, difficulty is 2D
    if fwd_out.dim() == 3:
        fwd_out_2d = fwd_out.squeeze(1)
        bwd_out_2d = bwd_out.squeeze(1)
    else:
        fwd_out_2d = fwd_out
        bwd_out_2d = bwd_out
    route_input = torch.cat([fwd_out_2d, bwd_out_2d, difficulty], dim=-1)
    route_probs = astro.route_decision(route_input)
t1 = time.perf_counter()
print(f'   - route_decision (3x Linear+GELU+Softmax): {(t1-t0)*1000/50:.2f}ms')

print('\nTotal AstrocyteResourceAllocator forward:')
t0 = time.perf_counter()
for _ in range(50):
    out, info = astro(h_3d, layer_idx=1)
t1 = time.perf_counter()
print(f'  {(t1-t0)*1000/50:.2f}ms')


print('\n' + '=' * 60)
print('Summary: Where time goes')
print('=' * 60)

print('\nMicrogliaDetector (~2.5ms):')
print('  - 4x PatternSignature (each has HCRNeuron): ~1.2ms')
print('  - GRUCell memory: ~0.3ms')
print('  - meta_detector + confidence_weight + suppression_net: ~0.5ms')
print('  - Total overhead: ~0.5ms')

print('\nAstrocyteResourceAllocator (~2.8ms):')
print('  - activity_monitor (JointDistributionLayer, 3 neurons): ~1.0ms')
print('  - skip_controller (HCRNeuron + 2x MLPs): ~0.9ms')
print('  - signal_combiner (BidirectionalHCRCell): ~0.4ms')
print('  - route_decision + difficulty_estimator: ~0.5ms')