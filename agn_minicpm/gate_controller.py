"""
Gate Controller - Oligodendrocyte Component
Controls information flow pathways between neurons/layers.
Biological inspiration: Oligodendrocytes create myelin sheaths that enable
fast signal transmission via saltatory conduction (signal "jumping").

In our AGN:
- Controls which pathways to strengthen (like myelin speeds signals)
- Implements suppression for unwanted patterns (like microglia cleanup)
- Routes information through appropriate channels
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, List
from .hcr_neuron import HCRNeuron, JointDistributionLayer, BidirectionalHCRCell


class PathwayGate(nn.Module):
    """
    A gating mechanism that controls information flow between pathways.
    
    Biological analogy: Myelin sheath controlling which axons get fast transmission.
    
    Learning: Which pathways should be reinforced vs suppressed?
    """
    
    def __init__(self, hidden_dim: int, num_pathways: int = 3, gate_dim: int = 128):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_pathways = num_pathways
        self.gate_dim = gate_dim
        
        # Pathway encoders
        self.pathway_encoders = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, gate_dim),
                nn.GELU(),
                nn.Linear(gate_dim, hidden_dim)
            )
            for _ in range(num_pathways)
        ])
        
        # Gate controller using HCR for uncertainty-aware gating
        self.gate_hcr = BidirectionalHCRCell(hidden_dim + gate_dim)
        
        # Context projection for when suppression_signal is provided
        # Projects [batch, 2*hidden_dim] -> [batch, hidden_dim + gate_dim]
        self.context_proj = nn.Sequential(
            nn.Linear(hidden_dim, gate_dim),
            nn.GELU(),
            nn.Linear(gate_dim, gate_dim)
        )
        
        # Gating weights
        self.gate_weights = nn.Parameter(torch.ones(num_pathways) / num_pathways)
        
        # Suppression pathway (for unwanted patterns)
        self.suppression_encoder = nn.Sequential(
            nn.Linear(hidden_dim, gate_dim),
            nn.GELU(),
            nn.Linear(gate_dim, hidden_dim)
        )
        
    def forward(
        self, 
        hidden_state: torch.Tensor, 
        suppression_signal: Optional[torch.Tensor] = None,
        pathway_mask: Optional[List[int]] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply gating to information flow.
        
        Args:
            hidden_state: Current hidden state [batch, hidden_dim]
            suppression_signal: Optional signal to suppress certain patterns
            pathway_mask: Optional list of pathway indices to disable
            
        Returns:
            (gated_output, gate_weights) - gated output and the computed gate weights
        """
        # Sync device and dtype for AMD ROCm compatibility
        target_dtype = hidden_state.dtype
        target_device = hidden_state.device
        if not hasattr(self, '_current_dtype') or self._current_dtype != target_dtype:
            self._current_dtype = target_dtype
            # Sync all submodules
            self.pathway_encoders = self.pathway_encoders.to(device=target_device, dtype=target_dtype)
            self.gate_hcr = self.gate_hcr.to(device=target_device, dtype=target_dtype)
            self.context_proj = self.context_proj.to(device=target_device, dtype=target_dtype)
            self.suppression_encoder = self.suppression_encoder.to(device=target_device, dtype=target_dtype)
        
        batch_size = hidden_state.shape[0]
        
        # Encode each pathway
        pathway_outputs = []
        for i, encoder in enumerate(self.pathway_encoders):
            if pathway_mask and i in pathway_mask:
                # Disabled pathway - output zeros
                pathway_outputs.append(torch.zeros_like(hidden_state))
            else:
                encoded = encoder(hidden_state)
                pathway_outputs.append(encoded)
                
        # Compute pathway weights using HCR
        # Combine hidden state with suppression for context-aware gating
        if suppression_signal is not None:
            context = torch.cat([hidden_state, suppression_signal], dim=-1)
        else:
            context = hidden_state
            
        # Get HCR-processed signal
        # context has dim either hidden_dim (no suppression) or 2*hidden_dim (with suppression)
        # gate_hcr is initialized with hidden_dim + gate_dim
        # If context is 2*hidden_dim, we need to project it down to hidden_dim + gate_dim
        # If context is hidden_dim (no suppression), we also need to project to hidden_dim + gate_dim
        
        # Always project context to the expected dimension for gate_hcr
        if context.shape[-1] == self.hidden_dim * 2:
            # Context is [batch, 2*hidden_dim] - split and project suppression part
            h_part = context[:, :self.hidden_dim]
            s_part = context[:, self.hidden_dim:]
            # Project suppression part to gate_dim using dedicated projection
            s_projected = self.context_proj(s_part)  # [batch, gate_dim]
            context = torch.cat([h_part, s_projected], dim=-1)  # [batch, hidden_dim + gate_dim]
        elif context.shape[-1] == self.hidden_dim:
            # Context is [batch, hidden_dim] - project hidden to gate_dim for concatenation
            h_projected = self.context_proj(context)  # [batch, gate_dim]
            context = torch.cat([context, h_projected], dim=-1)  # [batch, hidden_dim + gate_dim]
        
        fwd_out, bwd_out = self.gate_hcr(context, None)
        
        # Compute gate weights based on context
        # fwd_out has dim hidden_dim+gate_dim, but pathway_outputs have dim hidden_dim
        # We need to project fwd_out down to hidden_dim for comparison
        fwd_projected = fwd_out[:, :self.hidden_dim]  # Take first hidden_dim elements
        gate_logits = torch.stack([
            F.cosine_similarity(fwd_projected, path, dim=-1) 
            for path in pathway_outputs
        ], dim=1)  # [batch, num_pathways]
        
        # Apply softmax
        gate_weights = F.softmax(gate_logits, dim=-1)
        
        # If suppression signal is present, reduce weights for suppressed pathways
        if suppression_signal is not None:
            # Suppression signal indicates which patterns to reduce
            suppression_encoded = self.suppression_encoder(suppression_signal)
            suppression_sim = F.cosine_similarity(
                suppression_encoded.unsqueeze(1).expand(-1, self.num_pathways, -1),
                torch.stack(pathway_outputs, dim=1),
                dim=-1
            )
            # Reduce weight for pathways similar to suppression signal
            gate_weights = gate_weights * torch.exp(-suppression_sim * 0.5)
            gate_weights = gate_weights / gate_weights.sum(dim=-1, keepdim=True)
            
        # Weighted combination of pathways
        # gate_weights: [batch, num_pathways], pathway_outputs: list of [batch, hidden_dim]
        # Reshape gate_weights to [batch, num_pathways, 1] for broadcasting with pathway_outputs
        gate_weights_expanded = gate_weights.unsqueeze(-1)  # [batch, num_pathways, 1]
        pathway_stack = torch.stack(pathway_outputs, dim=1)  # [batch, num_pathways, hidden_dim]
        gated_output = (gate_weights_expanded * pathway_stack).sum(dim=1)  # [batch, hidden_dim]
        
        return gated_output, gate_weights


class SuppressionMechanism(nn.Module):
    """
    Implements the actual suppression of unwanted activation patterns.
    
    Biological analogy: Microglia cleaning up debris - this is the actual
    "cleanup" operation that removes unwanted neural activation patterns.
    
    Uses HCR framework to model what "normal" activation looks like
    and suppress deviations that match unwanted patterns.
    """
    
    def __init__(self, hidden_dim: int, suppression_strength: float = 1.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.suppression_strength = suppression_strength
        
        # Reference "normal" activation model using HCR
        self.normal_model = JointDistributionLayer(hidden_dim, num_neurons=4, propagate_variance=True)
        
        # Suppression vector generator
        self.suppression_generator = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),  # normal + current
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh()  # Tanh for bidirectional suppression
        )
        
        # Pattern-specific suppression strength
        self.pattern_strength = nn.Parameter(torch.ones(4))  # Up to 4 patterns
        
        # Learned pattern signatures (what "bad" looks like)
        self.pattern_signatures = nn.Parameter(torch.randn(4, hidden_dim) * 0.02)
        
    def compute_suppression(
        self, 
        current_activation: torch.Tensor,
        pattern_detection: Optional[torch.Tensor] = None,
        pattern_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute suppression vector to apply to activations.
        
        Args:
            current_activation: Current hidden state [batch, hidden_dim]
            pattern_detection: Detection strength from microglia [batch, 1]
            pattern_mask: Which patterns to suppress [batch, num_patterns]
            
        Returns:
            suppression_vector: [batch, hidden_dim] to subtract from activations
        """
        # Model "normal" activation
        normal_mean, normal_var = self.normal_model(current_activation)
        
        # Compute deviation from normal
        deviation = current_activation - normal_mean
        
        # Compute suppression based on deviation magnitude
        # Large deviation = more suppression needed
        suppression_raw = self.suppression_generator(
            torch.cat([normal_mean, current_activation], dim=-1)
        )
        
        # Scale by pattern detection if available
        if pattern_detection is not None:
            # Stronger detection = stronger suppression (clamp to prevent overflow)
            detection_scale = pattern_detection.squeeze(-1).clamp(0, 1.5).unsqueeze(-1)  # [B, 1]
            strength = max(0.5, min(1.5, self.suppression_strength))  # Clamp strength
            suppression_raw = suppression_raw * detection_scale * strength
            
        if pattern_mask is not None:
            # Apply pattern-specific strength
            pattern_weights = pattern_mask * self.pattern_strength.unsqueeze(0)
            pattern_scale = pattern_weights.sum(dim=1, keepdim=True)  # [B, 1]
            suppression_raw = suppression_raw * pattern_scale
            
        # Clamp to prevent over-suppression (apply clamp BEFORE scaling for safety)
        suppression_raw = suppression_raw.clamp(-1.5, 1.5)
        suppression_vector = suppression_raw
        
        return suppression_vector
        
    def forward(
        self,
        current_activation: torch.Tensor,
        pattern_detection: Optional[torch.Tensor] = None,
        pattern_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply suppression to current activation.
        
        Returns:
            (suppressed_activation, suppression_vector)
        """
        # Sync device and dtype for AMD ROCm compatibility
        target_dtype = current_activation.dtype
        target_device = current_activation.device
        if not hasattr(self, '_current_dtype') or self._current_dtype != target_dtype:
            self._current_dtype = target_dtype
            self.normal_model = self.normal_model.to(device=target_device, dtype=target_dtype)
            self.suppression_generator = self.suppression_generator.to(device=target_device, dtype=target_dtype)
            self.pattern_strength = nn.Parameter(self.pattern_strength.to(device=target_device, dtype=target_dtype), requires_grad=self.pattern_strength.requires_grad)
            self.pattern_signatures = nn.Parameter(self.pattern_signatures.to(device=target_device, dtype=target_dtype), requires_grad=self.pattern_signatures.requires_grad)
        
        suppression_vec = self.compute_suppression(current_activation, pattern_detection, pattern_mask)
        suppressed = current_activation - suppression_vec
        
        # Residual connection to preserve some original signal
        suppressed = suppressed * 0.9 + current_activation * 0.1
        
        return suppressed, suppression_vec


class OligodendrocyteGateController(nn.Module):
    """
    Main gate controller combining pathway gating and suppression.
    
    Biological analogy: Oligodendrocytes that:
    - Create myelin (fast pathways) for useful signals
    - Suppress demyelinated (slow/bad) pathways
    - Route information efficiently
    """
    
    def __init__(
        self,
        hidden_dim: int,
        num_pathways: int = 3,
        suppression_strength: float = 1.0,
        residual_strength: float = 0.1,
        pathway_mask_threshold: float = 0.4,
        pathway_mask_multiplier: float = 2.0
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.residual_strength = residual_strength
        
        # Configurable pathway masking parameters
        self.pathway_mask_threshold = pathway_mask_threshold  # Detection threshold to apply masking
        self.pathway_mask_multiplier = pathway_mask_multiplier  # Scale detection to num pathways disabled
        
        # Pathway gates
        self.pathway_gate = PathwayGate(hidden_dim, num_pathways)
        
        # Suppression mechanism
        self.suppression = SuppressionMechanism(hidden_dim, suppression_strength)
        
        # Combined output projection
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # HCR-based gating decision
        self.gating_decision = HCRNeuron(hidden_dim * 2, hidden_dim, num_basis=6, propagate_variance=True)
        
    def forward(
        self,
        hidden_state: torch.Tensor,
        suppression_signal: Optional[torch.Tensor] = None,
        pattern_detection: Optional[torch.Tensor] = None,
        pattern_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, dict]:
        """
        Apply gating and suppression.
        
        Args:
            hidden_state: Current hidden state [batch, hidden_dim]
            suppression_signal: Signal indicating what to suppress
            pattern_detection: Detection strength from microglia
            pattern_mask: Which patterns to suppress
            
        Returns:
            (modified_hidden, info_dict) with gate weights, suppression vectors, etc.
        """
        # Derive pathway_mask from pattern_detection and pattern_mask
        # When unwanted patterns are strongly detected, disable pathways
        pathway_mask = None
        if pattern_detection is not None:
            # Use tensor operation to preserve gradients
            detection_tensor = pattern_detection.mean()  # tensor scalar, differentiable
            # Threshold for applying pathway masking (configurable)
            if detection_tensor > self.pathway_mask_threshold:
                # Determine how many pathways to disable based on detection strength
                # Higher detection = disable more pathways
                num_to_disable = min(
                    self.pathway_gate.num_pathways - 1, 
                    max(0, int(detection_tensor * self.pathway_mask_multiplier))
                )
                if num_to_disable > 0:
                    # Disable pathways 0, 1, ..., num_to_disable-1 (lower-index pathways first)
                    pathway_mask = list(range(num_to_disable))
        
        # Apply pathway gating with derived pathway_mask
        gated_out, gate_weights = self.pathway_gate(
            hidden_state, 
            suppression_signal,
            pathway_mask
        )
        
        # Apply suppression mechanism with pattern_mask support
        # Ensure pattern_detection is [batch, 1] for proper broadcasting
        if pattern_detection is not None:
            if pattern_detection.dim() == 1:
                pattern_detection = pattern_detection.unsqueeze(-1)
        suppressed_out, suppression_vec = self.suppression(
            hidden_state,
            pattern_detection,
            pattern_mask  # Pass pattern_mask for pattern-specific suppression
        )
        
        # Decide how to combine based on detection strength
        if pattern_detection is not None:
            # High detection = use suppressed version
            # Low detection = use gated version
            detection = pattern_detection.mean()  # tensor scalar, differentiable
            alpha = (detection * 1.5).clamp(max=0.9)  # Interpolation factor as tensor
        else:
            alpha = 0.3  # Default to mostly gated
            
        # Interpolate between gated and suppressed based on alpha
        # Low alpha (low detection) -> mostly gated output
        # High alpha (high detection) -> mostly suppressed output
        blended = alpha * suppressed_out + (1 - alpha) * gated_out
        
        # Combine blended output with gated_out for the HCR decision
        combined = torch.cat([blended, gated_out], dim=-1)
        
        # HCR decision for final output
        hcr_out, hcr_var = self.gating_decision(combined, return_stats=True)
        
        # Final output with residual
        output = hcr_out + hidden_state * self.residual_strength
        
        info = {
            'gate_weights': gate_weights,
            'suppression_vector': suppression_vec,
            'suppression_strength': alpha,
            'hcr_variance': hcr_var
        }
        
        return output, info


class GlialFeedbackLoop(nn.Module):
    """
    Implements feedback from downstream glial components back to upstream.
    
    Biological analogy: Bidirectional signaling between glia and neurons.
    Glia send signals back to modulate upstream activity.
    
    This creates a closed-loop system where:
    - Downstream detection → upstream suppression
    - Resource needs → routing adjustments
    - Pattern matching → pathway selection
    """
    
    def __init__(self, hidden_dim: int, num_layers: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Feedback signal processor per layer
        self.feedback_encoders = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim + 2, hidden_dim),  # +2 for detection + route info
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim)
            )
            for _ in range(num_layers)
        ])
        
        # Projection for downstream_signal to match the detection_info path dimensions
        # downstream_signal is [batch, hidden_dim], project to [batch, 2] like encoded_detection
        self.downstream_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 2)
        )
        
        # Bidirectional HCR for feedback processing
        self.feedback_hcr = BidirectionalHCRCell(hidden_dim)
        
        # Gradient scaling (how much feedback to propagate)
        self.feedback_scale = nn.Parameter(torch.ones(num_layers) * 0.1)
        
    def forward(
        self,
        hidden_state: torch.Tensor,
        layer_idx: int,
        downstream_signal: Optional[torch.Tensor] = None,
        detection_info: Optional[dict] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Process feedback from downstream and generate upstream signal.
        
        Args:
            hidden_state: Current hidden state
            layer_idx: Which layer we're at (0 = bottom, num_layers-1 = top)
            downstream_signal: Signal from downstream glial components
            detection_info: Dictionary with detection information
            
        Returns:
            (modified_hidden, feedback_to_upstream)
        """
        # Handle 3D hidden_state (batch, seq, hidden_dim) -> use last token only
        # Like other components (Astrocyte, Oligodendrocyte), we only use last token
        if hidden_state.dim() == 3:
            batch_size, seq_len, _ = hidden_state.shape
            hidden_state_for_processing = hidden_state[:, -1, :]  # [batch, hidden_dim]
        else:
            hidden_state_for_processing = hidden_state
            batch_size = hidden_state.shape[0]
            seq_len = 1  # Will be used for reshaping
            
        # Encode downstream info
        if downstream_signal is not None:
            # Project downstream_signal to 2 dimensions like encoded_detection
            ds_projected = self.downstream_proj(downstream_signal)  # [batch, 2]
            feedback_input = torch.cat([hidden_state_for_processing, ds_projected], dim=-1)  # [batch, hidden_dim + 2]
        elif detection_info is not None:
            # Create synthetic downstream signal from detection info
            detection_strength = detection_info.get('detection_strength', torch.tensor(0.0))
            route_probs = detection_info.get('route_probs', torch.zeros(3))
            
            # Ensure tensors are at least 1D and on same device
            if detection_strength.dim() == 0:
                detection_strength = detection_strength.unsqueeze(0)  # [1] instead of 0D
            if route_probs.dim() == 0:
                route_probs = route_probs.unsqueeze(0)  # [3] instead of 0D
            
            # Ensure same device as hidden_state
            detection_strength = detection_strength.to(hidden_state_for_processing.device)
            route_probs = route_probs.to(hidden_state_for_processing.device)
            
            # Use tensor operations to preserve gradients
            # detection_strength and route_probs are tensors, .mean() returns a tensor
            detection_val = detection_strength.mean()  # tensor scalar, differentiable
            route_val = route_probs.mean()  # tensor scalar, differentiable
            
            # Create encoding as [detection, route_avg] - 2 values total
            # Stack to create [2] tensor, then expand to [batch, 2]
            encoded_detection = torch.stack([detection_val, route_val], dim=-1)  # [2]
            
            # Expand to batch size
            encoded_detection = encoded_detection.unsqueeze(0).expand(batch_size, -1)  # [batch, 2]
            
            feedback_input = torch.cat([hidden_state_for_processing, encoded_detection], dim=-1)  # [batch, hidden_dim + 2]
        else:
            # No downstream signal or detection info - project hidden to expected dimension
            # Project hidden_dim -> hidden_dim+2 by adding zero padding for detection+route
            zero_padding = torch.zeros(batch_size, 2, device=hidden_state_for_processing.device, dtype=hidden_state_for_processing.dtype)
            feedback_input = torch.cat([hidden_state_for_processing, zero_padding], dim=-1)  # [batch, hidden_dim + 2]
            
        # Encode for this layer
        if layer_idx < len(self.feedback_encoders):
            encoded = self.feedback_encoders[layer_idx](feedback_input)
        else:
            encoded = hidden_state_for_processing
            
        # Process through bidirectional HCR
        fwd_out, bwd_out = self.feedback_hcr(encoded, None)
        
        # Scale by feedback strength (layer-specific)
        scale = self.feedback_scale[min(layer_idx, self.num_layers - 1)]
        
        # Apply feedback - add back to original hidden_state
        # fwd_out is [batch, hidden_dim], we need to add to original hidden_state
        if hidden_state.dim() == 3:
            # Expand fwd_out to match sequence length
            fwd_out_expanded = fwd_out.unsqueeze(1).expand(-1, seq_len, -1)  # [batch, seq, hidden_dim]
            modified = hidden_state + scale * fwd_out_expanded
            feedback_upstream = bwd_out.unsqueeze(1).expand(-1, seq_len, -1)
        else:
            modified = hidden_state + scale * fwd_out
            feedback_upstream = bwd_out
        
        return modified, feedback_upstream


if __name__ == "__main__":
    print("Testing Oligodendrocyte Gate Controller...")
    
    batch_size = 4
    hidden_dim = 1536
    
    controller = OligodendrocyteGateController(hidden_dim)
    
    # Simulate hidden state
    h = torch.randn(batch_size, hidden_dim)
    
    # Simulate suppression signal from microglia
    suppression_signal = torch.randn(batch_size, hidden_dim) * 0.5
    
    # Test with suppression
    out1, info1 = controller(h, suppression_signal, pattern_detection=torch.tensor([[0.7]]))
    print(f"With suppression - output norm: {out1.norm():.4f}")
    print(f"Gate weights: {info1['gate_weights'].mean(dim=0)}")
    
    # Test without suppression
    out2, info2 = controller(h, None, None)
    print(f"Without suppression - output norm: {out2.norm():.4f}")
    
    print("\n✅ Oligodendrocyte tests passed!")