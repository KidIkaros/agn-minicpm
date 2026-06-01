"""
Deep profiling of JointDistributionLayer which is the bottleneck (1.38ms).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import sys
sys.path.insert(0, '.')

from hcr_neuron import JointDistributionLayer, HCRNeuron

hidden_dim = 128
batch_size = 4

# Create JointDistributionLayer like SuppressionMechanism does
jdl = JointDistributionLayer(hidden_dim, num_neurons=4)

h = torch.randn(batch_size, hidden_dim)

# Warmup
for _ in range(5):
    mean, var = jdl(h)

print('=== JointDistributionLayer breakdown ===')
print(f'num_neurons=4, each with num_basis=6, propagate_variance=True')
print()

# Profile each HCRNeuron individually
print('Per-HCRNeuron breakdown (each with 6 basis functions):')
for i, neuron in enumerate(jdl.neurons):
    t0 = time.perf_counter()
    for _ in range(50):
        mean, var = neuron(h, return_stats=True)
    t1 = time.perf_counter()
    print(f'  Neuron {i}: {(t1-t0)*1000/50:.2f}ms')
    
    # Break down RBF computation inside the neuron
    widths = F.softplus(neuron.log_widths) + 0.01
    
    t0 = time.perf_counter()
    for _ in range(50):
        diff = h.unsqueeze(1) - neuron.centers.unsqueeze(0)
        dist_sq = (diff ** 2).sum(dim=-1)
        basis_act = torch.exp(-dist_sq / (2 * widths.unsqueeze(0) ** 2))
        basis_act = basis_act / (basis_act.sum(dim=-1, keepdim=True) + 1e-8)
    t1 = time.perf_counter()
    print(f'    - RBF basis (exp + sum): {(t1-t0)*1000/50:.2f}ms')
    
    t0 = time.perf_counter()
    for _ in range(50):
        correlated_basis = torch.matmul(basis_act, neuron.correlation)
        mean_out = torch.matmul(correlated_basis, neuron.a_j)
        mean_out = F.gelu(mean_out)
    t1 = time.perf_counter()
    print(f'    - correlation + matmul + gelu: {(t1-t0)*1000/50:.2f}ms')
    
    t0 = time.perf_counter()
    for _ in range(50):
        var_input = neuron.var_net(h)
        var_out = torch.sigmoid(var_input) * 0.5 + 0.1
        var_out = var_out * mean_out.abs().detach()
    t1 = time.perf_counter()
    print(f'    - var_net (2x Linear+GELU+Sigmoid): {(t1-t0)*1000/50:.2f}ms')
    print()

# Profile full JointDistributionLayer
print('=== Full JointDistributionLayer ===')
t0 = time.perf_counter()
for _ in range(100):
    mean, var = jdl(h)
t1 = time.perf_counter()
print(f'JointDistributionLayer: {(t1-t0)*1000/100:.2f}ms per call')
print(f'  - 4 neurons x ~0.35ms each = ~1.4ms expected')
print()

# Now test with different configurations
print('=== Sensitivity analysis ===')
for num_neurons in [1, 2, 4, 8]:
    jdl_test = JointDistributionLayer(hidden_dim, num_neurons=num_neurons)
    t0 = time.perf_counter()
    for _ in range(50):
        mean, var = jdl_test(h)
    t1 = time.perf_counter()
    print(f'num_neurons={num_neurons}: {(t1-t0)*1000/50:.2f}ms')

print()
print('=== Key insight ===')
print('JointDistributionLayer has 4 neurons x (RBF exp + matmul + var_net)')
print('The exp() operation in RBF basis is expensive, especially for high dim inputs')
print('Each neuron computes 6 basis functions with full distance matrix')