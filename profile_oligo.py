"""
Deep profiling of OligodendrocyteGateController to find bottleneck at 3.4ms.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import sys
sys.path.insert(0, '.')

from gate_controller import OligodendrocyteGateController, PathwayGate, SuppressionMechanism
from hcr_neuron import HCRNeuron

# Create components
hidden_dim = 128
batch_size = 4
num_pathways = 3

oligo = OligodendrocyteGateController(hidden_dim, num_pathways=num_pathways)
pathway_gate = oligo.pathway_gate
suppression = oligo.suppression
gating_decision = oligo.gating_decision

h = torch.randn(batch_size, hidden_dim)
suppression_signal = torch.randn(batch_size, hidden_dim) * 0.5
pattern_detection = torch.tensor([[0.7]])

# Warmup
for _ in range(5):
    out, info = oligo(h, suppression_signal, pattern_detection)

print('=== OligodendrocyteGateController sub-component breakdown ===')
print()

# 1. Profile PathwayGate
print('1. PathwayGate breakdown:')
t0 = time.perf_counter()
for _ in range(50):
    pathway_outputs = []
    for encoder in pathway_gate.pathway_encoders:
        encoded = encoder(h)
        pathway_outputs.append(encoded)
t1 = time.perf_counter()
print(f'   - pathway_encoders (3x Linear+GELU+Linear): {(t1-t0)*1000/50:.2f}ms')

# context projection
t0 = time.perf_counter()
for _ in range(50):
    context = torch.cat([h, suppression_signal], dim=-1)
    h_part = context[:, :hidden_dim]
    s_part = context[:, hidden_dim:]
    s_projected = pathway_gate.context_proj(s_part)
    context_proj_out = torch.cat([h_part, s_projected], dim=-1)
t1 = time.perf_counter()
print(f'   - context_proj (Linear+GELU+Linear): {(t1-t0)*1000/50:.2f}ms')

# gate_hcr (BidirectionalHCRCell)
t0 = time.perf_counter()
for _ in range(50):
    fwd_out, bwd_out = pathway_gate.gate_hcr(context_proj_out, None)
t1 = time.perf_counter()
print(f'   - gate_hcr (BidirectionalHCRCell): {(t1-t0)*1000/50:.2f}ms')

# cosine_similarity for gate weights
t0 = time.perf_counter()
for _ in range(50):
    fwd_projected = fwd_out[:, :hidden_dim]
    gate_logits = torch.stack([
        F.cosine_similarity(fwd_projected, path, dim=-1) 
        for path in pathway_outputs
    ], dim=1)
t1 = time.perf_counter()
print(f'   - cosine_similarity (3x): {(t1-t0)*1000/50:.2f}ms')

# softmax + suppression_encoder
t0 = time.perf_counter()
for _ in range(50):
    gate_weights = F.softmax(gate_logits, dim=-1)
    suppression_encoded = pathway_gate.suppression_encoder(suppression_signal)
t1 = time.perf_counter()
print(f'   - softmax + suppression_encoder: {(t1-t0)*1000/50:.2f}ms')

# Weighted combination (stack + multiply + sum)
t0 = time.perf_counter()
for _ in range(50):
    gate_weights_expanded = gate_weights.unsqueeze(-1)
    pathway_stack = torch.stack(pathway_outputs, dim=1)
    gated_output = (gate_weights_expanded * pathway_stack).sum(dim=1)
t1 = time.perf_counter()
print(f'   - weighted sum (stack*unsqueeze*sum): {(t1-t0)*1000/50:.2f}ms')

print()
print('2. SuppressionMechanism breakdown:')
t0 = time.perf_counter()
for _ in range(50):
    normal_mean, normal_var = suppression.normal_model(h)
t1 = time.perf_counter()
print(f'   - normal_model (JointDistributionLayer): {(t1-t0)*1000/50:.2f}ms')

t0 = time.perf_counter()
for _ in range(50):
    deviation = h - normal_mean
    suppression_raw = suppression.suppression_generator(
        torch.cat([normal_mean, h], dim=-1)
    )
t1 = time.perf_counter()
print(f'   - suppression_generator (2x Linear+GELU+Linear+Tanh): {(t1-t0)*1000/50:.2f}ms')

t0 = time.perf_counter()
for _ in range(50):
    suppressed = h - suppression_raw
    suppressed = suppressed * 0.9 + h * 0.1
t1 = time.perf_counter()
print(f'   - clamp + residual: {(t1-t0)*1000/50:.2f}ms')

print()
print('3. Gating decision (HCRNeuron) breakdown:')
t0 = time.perf_counter()
for _ in range(50):
    combined = torch.cat([h, h], dim=-1)
    hcr_out, hcr_var = gating_decision(combined, return_stats=True)
t1 = time.perf_counter()
print(f'   - HCRNeuron: {(t1-t0)*1000/50:.2f}ms')

print()
print('=== Total Oligodendrocyte forward ===')
t0 = time.perf_counter()
for _ in range(50):
    out, info = oligo(h, suppression_signal, pattern_detection)
t1 = time.perf_counter()
print(f'hidden_dim={hidden_dim}, batch_size={batch_size}, num_pathways={num_pathways}: {(t1-t0)*1000/50:.2f}ms per call')