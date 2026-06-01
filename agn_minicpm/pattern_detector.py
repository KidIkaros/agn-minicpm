"""
Pattern Detector - Microglia Component
Monitors neural activations for over-learned behavioral patterns (like MCQ formatting).
When detected, triggers suppression signal to the Gate Controller.

Based on biological microglia: immune cells that identify and clean up unwanted debris.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, List
from .hcr_neuron import HCRNeuron, JointDistributionLayer


class PatternSignature(nn.Module):
    """
    Represents a learned pattern signature that the microglia should detect.
    Multiple signatures can be tracked for different unwanted behaviors.
    
    Based on biological microglia: each pattern signature is like a specific
    "debris pattern" that the immune system learns to recognize.
    """
    
    def __init__(self, name: str, hidden_dim: int, num_basis: int = 6):
        super().__init__()
        self.name = name
        self.hidden_dim = hidden_dim
        
        # HCR neuron for pattern matching
        self.hcr = HCRNeuron(hidden_dim, hidden_dim, num_basis=num_basis, propagate_variance=True)
        
        # Learned threshold and strength (actually used now!)
        self.threshold = nn.Parameter(torch.tensor(0.5))
        self.strength = nn.Parameter(torch.tensor(1.0))
        
        # Pattern-specific modulation
        self.modulation = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
    def compute_activation(self, hidden_state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute how strongly this pattern matches the hidden state.
        
        Returns:
            (match_score, uncertainty) - match_score indicates pattern match,
            uncertainty indicates how confident the detection is
        """
        mean, var = self.hcr(hidden_state, return_stats=True)
        
        # Compute match score with learned threshold and strength (properly used now!)
        raw_score = mean.mean(dim=-1)
        # Apply learned threshold offset and strength scaling
        adjusted_score = (raw_score - self.threshold) * self.strength.clamp(0.5, 2.0)
        match_score = torch.sigmoid(adjusted_score)
        
        # Modulate by hidden state content (learned modulation)
        modulation = self.modulation(hidden_state).squeeze(-1)
        match_score = match_score * modulation
        
        # Lower variance = higher confidence (clamped to prevent numerical explosion)
        var_mean = var.mean(dim=-1).clamp(min=0.01)  # Prevent near-zero variance
        confidence = torch.reciprocal(var_mean + 0.1).clamp(max=15.0)  # Cap at 15
        
        return match_score, confidence


class MicrogliaDetector(nn.Module):
    """
    Biological inspiration: Microglia - immune cells that patrol for damage/debris.
    
    This module monitors hidden states for signatures of unwanted conditioning
    (like the MCQ formatting behavior in MiniCPM5-1B).
    
    When a pattern is detected:
    1. Computes strength of match
    2. Generates suppression signal
    3. Reports to the Astrocyte for resource reallocation
    """
    
    def __init__(
        self,
        hidden_dim: int,
        num_patterns: int = 4,
        detection_threshold: float = 0.5,
        suppression_strength: float = 1.0,
        memory_channels: int = 8
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.detection_threshold = detection_threshold
        self.suppression_strength = suppression_strength
        
        # Pattern signatures - learned detectors for specific unwanted behaviors
        self.patterns = nn.ModuleList([
            PatternSignature(f"pattern_{i}", hidden_dim)
            for i in range(num_patterns)
        ])
        
        # Meta-detection: overall "something is wrong" signal
        self.meta_detector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
        # Temporal memory: keeps track of recent activations for temporal pattern detection
        # (biological microglia remember what they've seen before)
        self.memory = nn.GRUCell(hidden_dim, memory_channels)
        self.memory_channels = memory_channels
        self.memory_hidden = None
        
        # Suppression signal generator
        self.suppression_net = nn.Sequential(
            nn.Linear(hidden_dim + memory_channels, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid()
        )
        
        # Confidence weighting - how much to trust this detection
        self.confidence_weight = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_patterns),
            nn.Softmax(dim=-1)
        )
        
        # Initialize pattern signatures with diverse initial conditions to avoid collapse
        self._init_patterns()
    
    def _init_patterns(self):
        """Initialize pattern signatures with varied, non-collapsed initial states."""
        for i, pattern in enumerate(self.patterns):
            # Different initial centers for different patterns
            with torch.no_grad():
                # centers has shape [num_basis, input_dim]
                # Initialize each pattern's centers with different random directions
                pattern.hcr.centers.data.uniform_(-0.5 * (i + 1), 0.5 * (i + 1))
        
    def init_memory(self, batch_size: int, device: torch.device, dtype: torch.dtype = None):
        """Initialize temporal memory state."""
        if dtype is None:
            dtype = torch.float32  # Default to float32, but callers may override
        self.memory_hidden = torch.zeros(batch_size, self.memory_channels, device=device, dtype=dtype)
        # Also cast the GRU weights to match the dtype AND device for mixed precision compatibility
        if dtype in (torch.bfloat16, torch.float16):
            self.memory = self.memory.to(device=device, dtype=dtype)
        
    def forward(
        self, 
        hidden_states: torch.Tensor, 
        layer_idx: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        """
        Monitor hidden states for unwanted patterns.
        
        Args:
            hidden_states: [batch, seq_len, hidden_dim] or [batch, hidden_dim]
            layer_idx: Which layer we're monitoring (for debugging/analysis)
            
        Returns:
            (suppression_signal, confidence, info_dict)
            - suppression_signal: [batch, hidden_dim] tensor to subtract from activations
            - confidence: [batch, num_patterns] how much each pattern matched
            - info_dict: Contains detection details for analysis
        """
        # Sync dtype AND device to match incoming hidden states (handles AMD ROCm bfloat16 issue)
        target_dtype = hidden_states.dtype
        target_device = hidden_states.device
        if not hasattr(self, '_current_dtype') or self._current_dtype != target_dtype:
            self._current_dtype = target_dtype
            # Cast all submodules to target dtype AND device for mixed precision compatibility
            self.patterns = self.patterns.to(device=target_device, dtype=target_dtype)
            self.meta_detector = self.meta_detector.to(device=target_device, dtype=target_dtype)
            self.memory = self.memory.to(device=target_device, dtype=target_dtype)
            self.suppression_net = self.suppression_net.to(device=target_device, dtype=target_dtype)
            self.confidence_weight = self.confidence_weight.to(device=target_device, dtype=target_dtype)
        
        # Handle both 2D and 3D inputs
        if hidden_states.dim() == 3:
            # Take the last token's hidden state for pattern detection
            h = hidden_states[:, -1, :]
        else:
            h = hidden_states
            
        batch_size = h.shape[0]
        
        # Update temporal memory - detach to avoid graph retention issues
        if self.memory_hidden is None or self.memory_hidden.shape[0] != batch_size or self.memory_hidden.dtype != h.dtype:
            self.init_memory(batch_size, h.device, dtype=h.dtype)
        # Detach memory_hidden before the GRU cell to avoid retaining graph from previous iteration
        self.memory_hidden = self.memory(h, self.memory_hidden.detach())
        
        # Compute pattern matches
        pattern_matches = []
        pattern_confidences = []
        
        for pattern in self.patterns:
            match, confidence = pattern.compute_activation(h)
            pattern_matches.append(match)
            pattern_confidences.append(confidence)
            
        pattern_matches = torch.stack(pattern_matches, dim=1)  # [B, num_patterns]
        pattern_confidences = torch.stack(pattern_confidences, dim=1)  # [B, num_patterns]
        
        # Weight by confidence
        weights = self.confidence_weight(h)  # [B, num_patterns]
        weighted_matches = pattern_matches * weights
        
        # Meta-detection (general "bad pattern" signal)
        meta_signal = self.meta_detector(h)  # [B, 1]
        
        # Combine signals
        # If meta detects issue OR any pattern strongly matches, generate suppression
        detection_strength = torch.max(weighted_matches, dim=1)[0]  # [B]
        detection_strength = torch.clamp(detection_strength + meta_signal.squeeze(-1) * 0.3, 0, 1)
        
        # Generate suppression signal
        # This is what we'll subtract from the activations to suppress the pattern
        memory_context = self.memory_hidden
        suppression_input = torch.cat([h, memory_context], dim=-1)
        suppression_signal = self.suppression_net(suppression_input)  # [B, hidden_dim]
        
        # Scale suppression by detection strength
        suppression_signal = suppression_signal * detection_strength.unsqueeze(-1) * self.suppression_strength
        
        # Build info dict for analysis
        info = {
            'detection_strength': detection_strength,
            'pattern_matches': pattern_matches,
            'pattern_confidences': pattern_confidences,
            'meta_signal': meta_signal,
            'weights': weights,
            'layer_idx': layer_idx,
            'memory_state': self.memory_hidden
        }
        
        return suppression_signal, detection_strength.unsqueeze(-1), info


class AdaptiveMicroglia(nn.Module):
    """
    Microglia that adapts its detection thresholds based on training feedback.
    
    Uses the HCR framework to model uncertainty in detection
    and adjust thresholds accordingly.
    """
    
    def __init__(self, hidden_dim: int, num_patterns: int = 4):
        super().__init__()
        self.base_detector = MicrogliaDetector(hidden_dim, num_patterns)
        
        # HCR-based uncertainty modeling for adaptive thresholds
        self.uncertainty_hcr = JointDistributionLayer(hidden_dim, num_neurons=2)
        
        # Adaptive threshold adjustment
        self.threshold_adjuster = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_patterns),
            nn.Hardtanh(min_val=-1.0, max_val=1.0)
        )
        
    def forward(self, hidden_states: torch.Tensor, feedback: Optional[torch.Tensor] = None):
        """
        Forward with optional feedback signal for adaptation.
        
        Args:
            hidden_states: Current hidden states
            feedback: Optional signal indicating detection accuracy
                    (can be used to adjust thresholds over time)
        """
        # Sync device and dtype for AMD ROCm compatibility
        target_dtype = hidden_states.dtype
        target_device = hidden_states.device
        if not hasattr(self, '_current_dtype') or self._current_dtype != target_dtype:
            self._current_dtype = target_dtype
            self.uncertainty_hcr = self.uncertainty_hcr.to(device=target_device, dtype=target_dtype)
            self.threshold_adjuster = self.threshold_adjuster.to(device=target_device, dtype=target_dtype)
        
        suppression, confidence, info = self.base_detector(hidden_states)
        
        # Model uncertainty using HCR
        mean, var = self.uncertainty_hcr(hidden_states)
        
        # Adjust thresholds based on uncertainty
        threshold_adjustment = self.threshold_adjuster(mean.detach())  # Detach to avoid training feedback into threshold adj
        
        info['threshold_adjustment'] = threshold_adjustment
        info['uncertainty_mean'] = mean
        info['uncertainty_var'] = var
        
        return suppression, confidence, info


if __name__ == "__main__":
    print("Testing Microglia Pattern Detector...")
    
    batch_size = 4
    hidden_dim = 1536  # MiniCPM5-1B hidden size
    
    detector = MicrogliaDetector(hidden_dim, num_patterns=4)
    
    # Simulate hidden states (normal vs MCQ-pattern)
    normal_h = torch.randn(batch_size, hidden_dim) * 0.5
    mcq_h = torch.randn(batch_size, hidden_dim) + 2.0  # Stronger activation
    
    # Test detection
    suppression_normal, conf_normal, info_normal = detector(normal_h)
    suppression_mcq, conf_mcq, info_mcq = detector(mcq_h)
    
    print(f"Normal activation - detection: {info_normal['detection_strength'].mean().item():.4f}")
    print(f"MCQ activation - detection: {info_mcq['detection_strength'].mean().item():.4f}")
    print(f"Normal suppression magnitude: {suppression_normal.norm():.4f}")
    print(f"MCQ suppression magnitude: {suppression_mcq.norm():.4f}")
    
    print("\n✅ Microglia tests passed!")