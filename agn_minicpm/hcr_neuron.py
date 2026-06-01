"""
HCR Neuron - Hierarchical Correlation Reconstruction Neuron
Based on arXiv:2405.05097 by Jarek Duda

Biological neurons propagate joint distributions (mean + variance),
not just point estimates. HCR neurons model local joint distributions
and allow bidirectional information flow.

This implementation provides the core "glial cell" functionality:
- Models p(x) as sum of basis functions with correlation structure
- Propagates both expected value and variance (uncertainty)
- Allows multiple training methods beyond backpropagation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class HCRNeuron(nn.Module):
    """
    Hierarchical Correlation Reconstruction Neuron
    
    Models local joint distribution: p(x) = sum_{j in B} a_j * f_j(x)
    where B is a basis set of functions with correlation structure.
    
    Key properties from the paper:
    1. Bidirectional propagation (unlike standard neurons)
    2. Propagates distributions (mean, variance) not just values
    3. Local training beyond backpropagation possible
    """
    
    def __init__(
        self, 
        input_dim: int, 
        hidden_dim: int, 
        num_basis: int = 8,
        propagate_variance: bool = True
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_basis = num_basis
        self.propagate_variance = propagate_variance
        
        # Track current dtype for sync efficiency
        self._current_dtype = None
        
        # Basis function coefficients - learned parameters
        # These model the joint distribution structure
        self.a_j = nn.Parameter(torch.randn(num_basis, hidden_dim) * 0.02)
        
        # Basis function transformation - maps input to basis space
        # Using RBF-like basis functions for smooth distribution modeling
        # Initialize centers in same range as input data (typically N(0,1) normalized)
        self.centers = nn.Parameter(torch.randn(num_basis, input_dim) * 0.5)
        # For high-dimensional inputs, need very wide bases to avoid numerical underflow
        # softplus(3.0) ≈ 10.0, so exp(-160/(2*100)) = exp(-0.8) ≈ 0.45 (good activation)
        self.log_widths = nn.Parameter(torch.ones(num_basis) * 3.0)
        
        # Correlation matrix for hierarchical structure
        self.correlation = nn.Parameter(torch.eye(num_basis) * 0.1)
        
        # Variance propagation layers
        if propagate_variance:
            self.var_net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, hidden_dim)
            )
    
    def _sync_dtype(self, dtype: torch.dtype, device: torch.device = None):
        """Sync all parameters to target dtype and device (called once when dtype changes)."""
        if self._current_dtype == dtype:
            return
        self._current_dtype = dtype
        # Use device parameter if provided, otherwise keep existing device
        if device is None:
            device = self.a_j.device
        self.a_j = nn.Parameter(self.a_j.to(device=device, dtype=dtype), requires_grad=self.a_j.requires_grad)
        self.centers = nn.Parameter(self.centers.to(device=device, dtype=dtype), requires_grad=self.centers.requires_grad)
        self.log_widths = nn.Parameter(self.log_widths.to(device=device, dtype=dtype), requires_grad=self.log_widths.requires_grad)
        self.correlation = nn.Parameter(self.correlation.to(device=device, dtype=dtype), requires_grad=self.correlation.requires_grad)
        if self.propagate_variance:
            self.var_net = self.var_net.to(device=device, dtype=dtype)
    
    def forward(self, x: torch.Tensor, return_stats: bool = False) -> torch.Tensor:
        """
        Forward pass with distribution propagation.
        
        Args:
            x: Input tensor [batch, input_dim] or [batch, seq, input_dim]
            return_stats: If True, return (mean, variance) tuple
            
        Returns:
            Output tensor [batch, hidden_dim] or [batch, seq, hidden_dim]
            If return_stats=True, returns ((mean, variance), ...)

        """
        # Sync to match input dtype AND device (handles AMD ROCm bfloat16 issue)
        # Use input as source of truth for both dtype and device
        target_dtype = x.dtype
        self._sync_dtype(target_dtype, device=x.device)
        
        # Ensure input dtype matches for matmul compatibility
        if x.dtype != target_dtype:
            x = x.to(target_dtype)
        
        # Handle sequence dimension
        is_3d = x.dim() == 3
        if is_3d:
            batch, seq_len, _ = x.shape
            x_flat = x.reshape(-1, self.input_dim)  # Use reshape() instead of view() for non-contiguous tensors
        else:
            batch = x.shape[0]
            x_flat = x
        
        # Compute basis activations (RBF-like)
        # phi_j(x) = exp(-||x - c_j||^2 / (2 * w_j^2))
        widths = F.softplus(self.log_widths) + 0.01  # Already on correct dtype from _sync_dtype
        diff = x_flat.unsqueeze(1) - self.centers.unsqueeze(0)  # [B, K, D]
        dist_sq = (diff ** 2).sum(dim=-1)  # [B, K]
        basis_act = torch.exp(-dist_sq / (2 * widths.unsqueeze(0) ** 2))  # [B, K]
        
        # Normalize basis activations
        basis_act = basis_act / (basis_act.sum(dim=-1, keepdim=True) + 1e-8)
        
        # Compute correlation-adjusted output
        # Apply hierarchical correlation structure
        correlated_basis = torch.matmul(basis_act, self.correlation)  # [B, K]
        mean_out = torch.matmul(correlated_basis, self.a_j)  # [B, H]
        
        # Apply GELU non-linearity (like KAN)
        mean_out = F.gelu(mean_out)
        
        if return_stats and self.propagate_variance:
            # Compute variance estimate for uncertainty propagation
            var_input = self.var_net(x_flat)  # [B, H] - var_net already synced to target_dtype
            # Variance is higher when input is near decision boundaries
            var_out = torch.sigmoid(var_input) * 0.5 + 0.1
            var_out = var_out * mean_out.abs().detach()  # Scale by magnitude
            
            if is_3d:
                mean_out = mean_out.reshape(batch, seq_len, -1)
                var_out = var_out.reshape(batch, seq_len, -1)
            
            return mean_out, var_out
        
        if is_3d:
            mean_out = mean_out.reshape(batch, seq_len, -1)
        
        return mean_out


class JointDistributionLayer(nn.Module):
    """
    A layer that propagates joint distributions using HCR neurons.
    
    This is the key innovation from the paper - instead of just 
    propagating point estimates, we propagate mean + variance pairs
    which capture uncertainty and correlation structure.
    """
    
    def __init__(self, dim: int, num_neurons: int = 4, propagate_variance: bool = True):
        super().__init__()
        self.dim = dim
        self.neurons = nn.ModuleList([
            HCRNeuron(dim, dim, num_basis=6, propagate_variance=propagate_variance)
            for _ in range(num_neurons)
        ])
        self.propagate_variance = propagate_variance
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass returning mean and variance.
        
        Returns:
            mean: Output mean [batch, ..., dim]
            variance: Output variance [batch, ..., dim] or None
        """
        if self.propagate_variance:
            means = []
            variances = []
            for neuron in self.neurons:
                mean, var = neuron(x, return_stats=True)
                means.append(mean)
                variances.append(var)
            
            # Aggregate across neurons - weighted average of distributions
            mean_out = torch.stack(means, dim=0).mean(dim=0)
            var_out = torch.stack(variances, dim=0).mean(dim=0)
            
            return mean_out, var_out
        else:
            means = [neuron(x, return_stats=False) for neuron in self.neurons]
            mean_out = torch.stack(means, dim=0).mean(dim=0)
            return mean_out, None


class BidirectionalHCRCell(nn.Module):
    """
    HCR Cell with bidirectional propagation capability.
    
    From the paper: "biological axons propagate in both directions"
    This cell can process information forward AND backward,
    enabling context-aware modulation.
    """
    
    def __init__(self, hidden_dim: int, num_basis: int = 8):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # Forward processing (standard direction)
        self.forward_hcr = HCRNeuron(hidden_dim, hidden_dim, num_basis, propagate_variance=True)
        
        # Backward processing (reverse direction for feedback)
        self.backward_hcr = HCRNeuron(hidden_dim, hidden_dim, num_basis, propagate_variance=True)
        
        # Integration gate - decides how to combine forward/backward signals
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid()
        )
    
    def forward(self, h: torch.Tensor, backward_signal: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Process with bidirectional flow.
        
        Args:
            h: Forward hidden state [batch, hidden_dim]
            backward_signal: Optional signal from downstream [batch, hidden_dim]
            
        Returns:
            forward_out: Processed forward signal
            backward_out: Processed backward signal (for propagation)
        """
        # Forward pass
        fwd_mean, fwd_var = self.forward_hcr(h, return_stats=True)
        
        if backward_signal is not None:
            # Backward pass - process feedback
            bwd_mean, bwd_var = self.backward_hcr(backward_signal, return_stats=True)
            
            # Combine forward and backward information
            combined = torch.cat([fwd_mean, bwd_mean], dim=-1)
            gate_val = self.gate(combined)
            
            # Modulate forward output by backward influence
            forward_out = fwd_mean * (1 + gate_val * 0.5)
            backward_out = bwd_mean * gate_val
        else:
            forward_out = fwd_mean
            backward_out = torch.zeros_like(h)
        
        return forward_out, backward_out


class HCRStackLayer(nn.Module):
    """
    A single HCR stack layer that properly handles tuple output from JointDistributionLayer.
    
    JointDistributionLayer returns (mean, var) tuples, but we only need mean for
    the next layer, so this wraps the combination properly.
    """
    def __init__(self, dim: int, num_neurons: int = 4):
        super().__init__()
        # We only need mean output, so disable variance propagation for efficiency
        self.joint_layer = JointDistributionLayer(dim, num_neurons, propagate_variance=False)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean, _ = self.joint_layer(x)
        return mean


def create_hcr_stack(input_dim: int, hidden_dim: int, num_layers: int, num_neurons: int = 4) -> nn.Module:
    """
    Create a stack of HCR layers for the glial network.
    
    Args:
        input_dim: Input dimension
        hidden_dim: Hidden dimension (typically same as model hidden size)
        num_layers: Number of HCR layers
        num_neurons: Number of HCR neurons per layer
        
    Returns:
        nn.Module: HCR stack that outputs mean tensor (not tuple)
    """
    layers = []
    dim = input_dim
    
    for i in range(num_layers):
        # Use HCRStackLayer which properly extracts mean from JointDistributionLayer output
        layers.append(HCRStackLayer(dim, num_neurons))
        if i < num_layers - 1:
            # Projection to maintain dimension
            if dim != hidden_dim:
                layers.append(nn.Linear(dim, hidden_dim))
                dim = hidden_dim
    
    return nn.Sequential(*layers)


if __name__ == "__main__":
    # Test HCR neuron
    print("Testing HCR Neuron...")
    
    batch_size = 4
    input_dim = 128
    hidden_dim = 128
    
    neuron = HCRNeuron(input_dim, hidden_dim, num_basis=8)
    x = torch.randn(batch_size, input_dim)
    
    # Test standard forward
    out = neuron(x, return_stats=False)
    print(f"Standard output shape: {out.shape}")
    
    # Test with statistics
    mean, var = neuron(x, return_stats=True)
    print(f"Mean shape: {mean.shape}, Variance shape: {var.shape}")
    
    # Test joint distribution layer
    layer = JointDistributionLayer(hidden_dim, num_neurons=4)
    mean, var = layer(x)
    print(f"Joint layer mean shape: {mean.shape}, var shape: {var.shape}")
    
    # Test bidirectional cell
    cell = BidirectionalHCRCell(hidden_dim)
    h = torch.randn(batch_size, hidden_dim)
    fwd_out, bwd_out = cell(h, torch.randn(batch_size, hidden_dim))
    print(f"Bidirectional forward: {fwd_out.shape}, backward: {bwd_out.shape}")
    
    print("\n✅ HCR Neuron tests passed!")