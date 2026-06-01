"""
Resource Allocator - Astrocyte Component
Dynamically manages compute resource allocation between model layers.
Biological inspiration: Astrocytes regulate neural signaling and metabolic support.

Based on the HCR framework, this module propagates both mean (expected load)
and variance (uncertainty about load) to make informed routing decisions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, List
from .hcr_neuron import HCRNeuron, JointDistributionLayer, BidirectionalHCRCell


class ComputeBudget(nn.Module):
    """
    Manages the compute budget for different model regions.
    
    Biological analogy: Astrocytes manage metabolic resources,
    allocating more energy to active synapses.
    """
    
    def __init__(self, num_layers: int, base_budget: float = 1.0):
        super().__init__()
        self.num_layers = num_layers
        self.base_budget = base_budget
        
        # Layer-specific budget multipliers
        self.layer_budgets = nn.Parameter(torch.ones(num_layers))
        
        # Budget adjustment network
        self.budget_adjuster = nn.Sequential(
            nn.Linear(num_layers, num_layers * 2),
            nn.GELU(),
            nn.Linear(num_layers * 2, num_layers),
            nn.Sigmoid()
        )
        
    def forward(self, difficulty_signal: torch.Tensor) -> torch.Tensor:
        """
        Compute per-layer budget based on task difficulty.
        
        Args:
            difficulty_signal: [batch, 1] tensor indicating task difficulty
            
        Returns:
            budget_multipliers: [num_layers] per-layer budget scales
        """
        # Normalize layer budgets
        normalized = F.softmax(self.layer_budgets, dim=0)
        
        # Adjust based on difficulty
        # Higher difficulty -> more evenly distribute budget
        # Lower difficulty -> concentrate on important layers
        difficulty_factor = difficulty_signal.mean().item()
        adjust = self.budget_adjuster(normalized.unsqueeze(0).expand(difficulty_signal.shape[0], -1))
        
        budgets = normalized.unsqueeze(0) * (1 + adjust * (difficulty_factor - 0.5))
        return budgets.mean(dim=0) * self.base_budget


class LayerSkipController(nn.Module):
    """
    Controls which layers to skip for faster inference.
    
    Biological analogy: Oligodendrocytes create myelin sheaths that
    speed up signal transmission by allowing action potentials to
    "jump" between nodes (saltatory conduction).
    
    Here, we implement "computational myelin" that can skip layers
    when confidence is high enough.
    """
    
    def __init__(self, hidden_dim: int, num_layers: int, skip_threshold: float = 0.8):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.skip_threshold = skip_threshold
        
        # Confidence estimator per layer
        self.confidence_estimator = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
        # Skip gate - learns when to skip
        self.skip_gate = nn.Sequential(
            nn.Linear(hidden_dim + 1, hidden_dim // 2),  # +1 for confidence input
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
        # Fast path weights (bypass layers)
        self.fast_path_weights = nn.Parameter(torch.randn(hidden_dim, hidden_dim) * 0.02)
        
        # HCR cell for uncertainty-aware skipping
        self.skip_uncertainty = HCRNeuron(hidden_dim + 1, hidden_dim, num_basis=4, propagate_variance=True)
        
    def compute_confidence(self, hidden_state: torch.Tensor) -> torch.Tensor:
        """Estimate confidence that we can skip remaining layers."""
        return self.confidence_estimator(hidden_state).squeeze(-1)  # [batch]
    
    def should_skip(
        self, 
        hidden_state: torch.Tensor, 
        layer_idx: int,
        detection_strength: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Decide whether to skip remaining layers.
        
        Args:
            hidden_state: Current hidden state [batch, hidden_dim] or [batch, seq, hidden_dim]
            layer_idx: Current layer index
            detection_strength: Optional signal about pattern detection
            
        Returns:
            (skip_probability, uncertainty) - skip_probability is probability of skipping,
            uncertainty indicates confidence in this decision
        """
        # Handle 3D input - extract last token to get 2D tensor
        # This ensures consistent processing throughout the method
        if hidden_state.dim() == 3:
            hidden_state = hidden_state[:, -1, :]  # [batch, hidden_dim]
        
        # Compute confidence that we can skip remaining layers
        confidence = self.compute_confidence(hidden_state)
        
        # If pattern detected, reduce skip probability (need full compute)
        if detection_strength is not None:
            # detection_strength might be [batch, 1] - squeeze to [batch] for correct broadcasting
            ds = detection_strength.squeeze(-1) if detection_strength.dim() > 1 else detection_strength
            confidence = confidence * (1 - ds * 0.5)
        
        # Incorporate layer position (deeper layers more likely to skip if confident)
        layer_progress = layer_idx / max(self.num_layers - 1, 1)
        
        # HCR-based uncertainty estimation
        context = torch.cat([hidden_state, confidence.unsqueeze(-1)], dim=-1)  # [batch, hidden_dim+1]
        mean, var = self.skip_uncertainty(context, return_stats=True)
        
        # Decision gate - combines hidden state and confidence to decide skip probability
        gate_input = torch.cat([hidden_state, confidence.unsqueeze(-1)], dim=-1)
        skip_prob = self.skip_gate(gate_input).squeeze(-1)  # [batch]
        
        # Factor in layer progress and clamp to valid probability range [0, 0.95]
        skip_prob = (skip_prob * (0.5 + layer_progress * 0.5)).clamp(0.0, 0.95)  # Max 95% skip
        
        return skip_prob, var.mean(dim=-1)


class AstrocyteResourceAllocator(nn.Module):
    """
    Main resource allocation module.
    
    Combines:
    - Compute budget management
    - Layer skipping decisions
    - Uncertainty-aware routing using HCR
    
    Biological analogy: Astrocytes that:
    - Monitor neural activity
    - Regulate blood flow / metabolic support
    - Determine signal routing
    """
    
    def __init__(
        self,
        hidden_dim: int,
        num_layers: int,
        use_adaptive_budget: bool = True,
        use_layer_skipping: bool = True
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # HCR-based activity monitor
        self.activity_monitor = JointDistributionLayer(hidden_dim, num_neurons=3)
        
        # Difficulty estimator using HCR
        self.difficulty_estimator = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),  # *2 for mean+var
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        
        # Budget management
        if use_adaptive_budget:
            self.budget_manager = ComputeBudget(num_layers)
        else:
            self.budget_manager = None
            
        # Layer skipping
        if use_layer_skipping:
            self.skip_controller = LayerSkipController(hidden_dim, num_layers)
        else:
            self.skip_controller = None
        
        # Signal combination using bidirectional HCR
        self.signal_combiner = BidirectionalHCRCell(hidden_dim)
        
        # Fast path projection
        self.fast_project = nn.Linear(hidden_dim, hidden_dim)
        
        # Route decision network
        self.route_decision = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 1, hidden_dim),  # hidden*2 for combined signal + budget
            nn.GELU(),
            nn.Linear(hidden_dim, 3),  # 3 possible routes: normal, fast, minimal
            nn.Softmax(dim=-1)
        )
        
    def estimate_difficulty(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Estimate how difficult the current task is based on hidden states.
        
        Args:
            hidden_states: [batch, hidden_dim] - 2D tensor of last token's hidden state
            
        Returns:
            (difficulty, uncertainty) - difficulty is [batch, 1], uncertainty is [batch, hidden_dim]
        """
        # Ensure 2D input for consistent processing
        if hidden_states.dim() == 3:
            h = hidden_states[:, -1, :]  # Extract last token
        else:
            h = hidden_states
            
        # Activity monitor expects 3D, so add sequence dim then flatten result back to 2D
        mean, var = self.activity_monitor(h.unsqueeze(1))
        
        # Flatten mean and var back to 2D if they became 3D (from seq_len=1)
        if mean.dim() == 3:
            mean = mean.view(mean.size(0), -1)
        if var.dim() == 3:
            var = var.view(var.size(0), -1)
        
        # Difficulty based on variance (high variance = uncertain = hard)
        difficulty = self.difficulty_estimator(torch.cat([mean, var], dim=-1))
        
        # High variance indicates harder task
        var_score = var.mean(dim=-1, keepdim=True)
        difficulty = difficulty * 0.7 + torch.sigmoid(var_score * 2) * 0.3
        
        return difficulty, var
        
    def forward(
        self,
        hidden_states: torch.Tensor,
        layer_idx: int,
        pattern_detection: Optional[torch.Tensor] = None,
        return_route: bool = False
    ) -> Tuple[torch.Tensor, dict]:
        """
        Allocate resources for current forward pass.
        
        Args:
            hidden_states: Current hidden states [batch, seq, hidden] or [batch, hidden]
            layer_idx: Current layer index
            pattern_detection: Optional signal from microglia about detected patterns
            return_route: If True, also return routing decision
            
        Returns:
            (modified_hidden, info_dict) if return_route=False
            (modified_hidden, route_probs, info_dict) if return_route=True
        """
        # Sync device and dtype for AMD ROCm compatibility
        target_dtype = hidden_states.dtype
        target_device = hidden_states.device
        if not hasattr(self, '_current_dtype') or self._current_dtype != target_dtype:
            self._current_dtype = target_dtype
            # Sync all submodules that might be on CPU - use direct .to() for simplicity
            self.activity_monitor = self.activity_monitor.to(device=target_device, dtype=target_dtype)
            self.difficulty_estimator = self.difficulty_estimator.to(device=target_device, dtype=target_dtype)
            self.signal_combiner = self.signal_combiner.to(device=target_device, dtype=target_dtype)
            self.fast_project = self.fast_project.to(device=target_device, dtype=target_dtype)
            self.route_decision = self.route_decision.to(device=target_device, dtype=target_dtype)
            if self.budget_manager is not None:
                self.budget_manager = self.budget_manager.to(device=target_device, dtype=target_dtype)
            if self.skip_controller is not None:
                self.skip_controller = self.skip_controller.to(device=target_device, dtype=target_dtype)
        
        # Handle 3D input
        if hidden_states.dim() == 3:
            h = hidden_states[:, -1, :]
            original_shape = hidden_states.shape
        else:
            h = hidden_states
            original_shape = None
            
        batch_size = h.shape[0]
        
        # Monitor activity and estimate difficulty
        # Pass h (2D: last token) for consistent processing throughout
        difficulty, uncertainty = self.estimate_difficulty(h)
        
        # Compute budget
        if self.budget_manager is not None:
            budget = self.budget_manager(difficulty)
        else:
            budget = torch.ones(self.num_layers, device=h.device)
            
        # Layer skipping decision
        skip_prob = None
        if self.skip_controller is not None:
            skip_prob, skip_uncertainty = self.skip_controller.should_skip(
                h, layer_idx, pattern_detection
            )
            
            # If skipping, apply fast path
            if skip_prob.mean() > self.skip_controller.skip_threshold:
                # Apply fast path projection
                fast_out = self.fast_project(h)
                # Combine with residual
                h = h * 0.3 + fast_out * 0.7
                
        # Combine signals via HCR bidirectional cell
        fwd_out, bwd_out = self.signal_combiner(h, None)
        
        # Final route decision
        route_input = torch.cat([
            fwd_out,
            bwd_out,
            difficulty
        ], dim=-1)
        route_probs = self.route_decision(route_input)
        
        # Apply route
        route_idx = route_probs.argmax(dim=-1)  # [batch]
        
        # Normal route (0): use combined signal
        # Fast route (1): use fast project
        # Minimal route (2): use original + light modulation
        outputs = []
        for i in range(3):
            mask = (route_idx == i).float().unsqueeze(-1)
            if i == 0:
                outputs.append(fwd_out * mask)
            elif i == 1:
                outputs.append(self.fast_project(h) * mask)
            else:
                outputs.append(h * mask)
                
        final_out = sum(outputs)
        
        # Restore shape if needed
        if original_shape is not None:
            final_out = final_out.unsqueeze(1).expand(-1, original_shape[1], -1)
            
        info = {
            'difficulty': difficulty,
            'uncertainty': uncertainty,
            'budget': budget,
            'skip_prob': skip_prob,
            'route_probs': route_probs,
            'route_idx': route_idx
        }
        
        if return_route:
            return final_out, route_probs, info
        else:
            return final_out, info


if __name__ == "__main__":
    print("Testing Astrocyte Resource Allocator...")
    
    batch_size = 4
    hidden_dim = 1536
    num_layers = 24  # MiniCPM5-1B has 24 layers
    
    allocator = AstrocyteResourceAllocator(hidden_dim, num_layers)
    
    # Simulate hidden states
    h = torch.randn(batch_size, hidden_dim)
    
    # Test difficulty estimation
    difficulty, uncertainty = allocator.estimate_difficulty(h)
    print(f"Estimated difficulty: {difficulty.mean().item():.4f}")
    
    # Test full forward
    out, info = allocator(h.unsqueeze(1), layer_idx=12)
    print(f"Output shape: {out.shape}")
    print(f"Route probabilities: {info['route_probs'].mean(dim=0)}")
    print(f"Skip probability: {info['skip_prob'].mean().item() if info['skip_prob'] is not None else 'N/A'}")
    
    print("\n✅ Astrocyte tests passed!")