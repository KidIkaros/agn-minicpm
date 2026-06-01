"""
HCR for RL - Adapted HCR Neurons for Reinforcement Learning Observation Spaces

This module adapts the HCR (Hierarchical Correlation Reconstruction) neurons from
agn-minicpm for use with RL environments like DeepMind Control Suite, Gymnasium, and Atari.

Key adaptations:
1. CNN encoder for image observations (84x84, 64x64, etc.)
2. MLP encoder for state vector observations
3. Unified latent space output for HCR processing
4. Variance propagation for uncertainty-aware planning
5. Integration points for stable-worldmodel's World/Solver interface

Based on research:
- Atari: 84x84 grayscale, 4-frame stacking
- DM Control: State vectors (6-50+ dims) or pixels (64x64)
- Gymnasium: Dict observations with pixels + sensors
- World models: CNN/MLP encoders merged into unified latent space
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Union, List
from dataclasses import dataclass


class RLHCFNeuron(nn.Module):
    """
    Reinforcement Learning HCR Feedforward Neuron.
    
    Adapts the original HCRNeuron for RL observation spaces by:
    1. Supporting higher-dimensional inputs (images flattened or raw)
    2. Using wider RBF basis functions to avoid numerical underflow
    3. Maintaining variance propagation for planning uncertainty
    
    Input: observation features (either encoded image or state vector)
    Output: latent representation with uncertainty
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_basis: int = 8,
        propagate_variance: bool = True,
        use_wide_bases: bool = True  # Key for high-dimensional RL inputs
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_basis = num_basis
        self.propagate_variance = propagate_variance
        
        # Track current dtype for sync efficiency
        self._current_dtype = None
        
        # Basis function coefficients
        self.a_j = nn.Parameter(torch.randn(num_basis, hidden_dim) * 0.02)
        
        # Basis centers - initialize with wider spread for high-dim inputs
        spread = 2.0 if use_wide_bases else 0.5
        self.centers = nn.Parameter(torch.randn(num_basis, input_dim) * spread)
        
        # Wider bases to avoid numerical underflow on high-dim inputs
        # softplus(5.0) ≈ 150, so exp(-160/(2*150)) = exp(-0.53) ≈ 0.59 (good activation)
        self.log_widths = nn.Parameter(torch.ones(num_basis) * 5.0)
        
        # Correlation matrix for hierarchical structure
        self.correlation = nn.Parameter(torch.eye(num_basis) * 0.1)
        
        # Variance propagation network
        if propagate_variance:
            self.var_net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, hidden_dim),
                nn.Sigmoid()  # Output in [0, 1] for variance scaling
            )
    
    def _sync_dtype(self, dtype: torch.dtype, device: torch.device = None):
        """Sync all parameters to target dtype and device."""
        if self._current_dtype == dtype:
            return
        self._current_dtype = dtype
        if device is None:
            device = self.a_j.device
        self.a_j = nn.Parameter(self.a_j.to(device=device, dtype=dtype), requires_grad=self.a_j.requires_grad)
        self.centers = nn.Parameter(self.centers.to(device=device, dtype=dtype), requires_grad=self.centers.requires_grad)
        self.log_widths = nn.Parameter(self.log_widths.to(device=device, dtype=dtype), requires_grad=self.log_widths.requires_grad)
        self.correlation = nn.Parameter(self.correlation.to(device=device, dtype=dtype), requires_grad=self.correlation.requires_grad)
        if self.propagate_variance:
            self.var_net = self.var_net.to(device=device, dtype=dtype)
    
    def forward(
        self,
        x: torch.Tensor,
        return_stats: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass with distribution propagation.
        
        Args:
            x: Input tensor [batch, input_dim] - could be encoded image or state vector
            return_stats: If True, return (mean, variance) tuple
            
        Returns:
            Output tensor [batch, hidden_dim] or (mean, variance) tuple
        """
        # Sync to match input dtype AND device
        target_dtype = x.dtype
        self._sync_dtype(target_dtype, device=x.device)
        
        if x.dtype != target_dtype:
            x = x.to(target_dtype)
        
        batch = x.shape[0]
        
        # Compute basis activations (RBF-like)
        # For high-dim inputs, we need wider bases to avoid numerical underflow
        widths = F.softplus(self.log_widths) + 0.1
        diff = x.unsqueeze(1) - self.centers.unsqueeze(0)  # [B, K, D]
        dist_sq = (diff ** 2).sum(dim=-1)  # [B, K]
        
        # Normalize distance by input dimension to prevent underflow
        dist_sq_normalized = dist_sq / (self.input_dim + 1e-8)
        basis_act = torch.exp(-dist_sq_normalized / (2 * widths.unsqueeze(0) ** 2))
        
        # Normalize basis activations
        basis_act = basis_act / (basis_act.sum(dim=-1, keepdim=True) + 1e-8)
        
        # Apply correlation structure
        correlated_basis = torch.matmul(basis_act, self.correlation)  # [B, K]
        mean_out = torch.matmul(correlated_basis, self.a_j)  # [B, H]
        
        # Apply GELU non-linearity
        mean_out = F.gelu(mean_out)
        
        if return_stats and self.propagate_variance:
            var_input = self.var_net(x)
            # Variance indicates uncertainty in prediction
            var_out = var_input * 0.5 + 0.1  # Scale to [0.05, 0.6]
            var_out = var_out * mean_out.abs().detach()  # Scale by magnitude
            return mean_out, var_out
        
        return mean_out


class ImageEncoder(nn.Module):
    """
    CNN encoder for image observations in RL environments.
    
    Supports:
    - Atari-style 84x84 grayscale images
    - DM Control-style 64x64 RGB images
    - Variable frame stacking (1-4 frames)
    
    Outputs fixed-size latent representation for HCR processing.
    """
    
    def __init__(
        self,
        image_shape: Tuple[int, int, int] = (4, 84, 84),  # channels, height, width
        output_dim: int = 128,
        base_channels: int = 32
    ):
        super().__init__()
        self.image_shape = image_shape
        self.output_dim = output_dim
        
        channels, height, width = image_shape
        
        # CNN encoder following Dreamer/SimPLe architecture
        self.encoder = nn.Sequential(
            # Layer 1: 84x84 -> 42x42
            nn.Conv2d(channels, base_channels, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.GELU(),
            
            # Layer 2: 42x42 -> 21x21
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.GELU(),
            
            # Layer 3: 21x21 -> 10x10
            nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(base_channels * 4),
            nn.GELU(),
            
            # Layer 4: 10x10 -> 5x5
            nn.Conv2d(base_channels * 4, base_channels * 8, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(base_channels * 8),
            nn.GELU(),
            
            # Flatten and project
            nn.Flatten(),
            nn.Linear(base_channels * 8 * 5 * 5, output_dim),
            nn.GELU()
        )
        
        self._output_dim = output_dim
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode image observation to latent space.
        
        Args:
            x: Image tensor [batch, channels, height, width]
            
        Returns:
            Latent representation [batch, output_dim]
        """
        return self.encoder(x)
    
    @property
    def output_shape(self) -> int:
        return self._output_dim


class StateVectorEncoder(nn.Module):
    """
    MLP encoder for state vector observations in RL environments.
    
    Supports:
    - DM Control proprioceptive states (joint angles, velocities, etc.)
    - Gymnasium Box spaces
    - Variable dimensionality (6 to 50+)
    
    Outputs fixed-size latent representation for HCR processing.
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int = 128,
        hidden_dims: Optional[List[int]] = None
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        if hidden_dims is None:
            hidden_dims = [64, 128]
        
        # Build MLP encoder
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU()
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.encoder = nn.Sequential(*layers)
        self._output_dim = output_dim
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode state vector to latent space.
        
        Args:
            x: State tensor [batch, input_dim]
            
        Returns:
            Latent representation [batch, output_dim]
        """
        return self.encoder(x)
    
    @property
    def output_shape(self) -> int:
        return self._output_dim


class MultiModalEncoder(nn.Module):
    """
    Unified encoder for RL observations that handles both images and state vectors.
    
    This allows AGN to work with:
    - Atari (image-only)
    - DM Control (state-only or image-only)
    - Gymnasium dict observations (image + sensors)
    
    Outputs:
    - latent: Fixed-size latent for HCR processing
    - uncertainty: Variance estimate for planning
    """
    
    def __init__(
        self,
        image_shape: Optional[Tuple[int, int, int]] = (4, 84, 84),
        state_dim: Optional[int] = None,
        latent_dim: int = 128
    ):
        super().__init__()
        self.image_shape = image_shape
        self.state_dim = state_dim
        self.latent_dim = latent_dim
        
        # Image encoder
        if image_shape is not None:
            self.image_encoder = ImageEncoder(image_shape, latent_dim)
        else:
            self.image_encoder = None
            
        # State vector encoder
        if state_dim is not None:
            self.state_encoder = StateVectorEncoder(state_dim, latent_dim)
        else:
            self.state_encoder = None
        
        # Fusion layer for combined observations
        if image_shape is not None and state_dim is not None:
            # Both modalities - need fusion
            self.fusion = nn.Sequential(
                nn.Linear(latent_dim * 2, latent_dim),
                nn.GELU()
            )
        else:
            self.fusion = None
    
    def forward(
        self,
        observation: Union[torch.Tensor, dict]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode observation to latent space with uncertainty.
        
        Args:
            observation: Either:
                - Tensor [batch, ...] for single modality
                - Dict with 'image' and/or 'state' keys
                
        Returns:
            (latent, uncertainty) - both [batch, latent_dim]
        """
        latent_list = []
        uncertainty_list = []
        
        # Handle dict observation (Gymnasium style)
        if isinstance(observation, dict):
            if 'image' in observation and self.image_encoder is not None:
                img_latent = self.image_encoder(observation['image'])
                img_uncertainty = torch.ones_like(img_latent) * 0.2
                latent_list.append(img_latent)
                uncertainty_list.append(img_uncertainty)
            
            if 'state' in observation and self.state_encoder is not None:
                state_latent = self.state_encoder(observation['state'])
                state_uncertainty = torch.ones_like(state_latent) * 0.15
                latent_list.append(state_latent)
                uncertainty_list.append(state_uncertainty)
        
        # Handle tensor observation (single modality)
        elif isinstance(observation, torch.Tensor):
            if observation.dim() == 4 and self.image_encoder is not None:
                # Image tensor [batch, channels, height, width]
                latent = self.image_encoder(observation)
                uncertainty = torch.ones_like(latent) * 0.2
                return latent, uncertainty
            elif observation.dim() == 2 and self.state_encoder is not None:
                # State vector [batch, state_dim]
                latent = self.state_encoder(observation)
                uncertainty = torch.ones_like(latent) * 0.15
                return latent, uncertainty
            else:
                raise ValueError(f"Cannot infer encoder type for tensor shape {observation.shape}")
        else:
            raise TypeError(f"Unsupported observation type: {type(observation)}")
        
        # Fuse multiple modalities
        if len(latent_list) == 0:
            raise ValueError("No valid observation modality found")
        elif len(latent_list) == 1:
            return latent_list[0], uncertainty_list[0]
        elif len(latent_list) > 1 and self.fusion is not None:
            combined = torch.cat(latent_list, dim=-1)
            fused = self.fusion(combined)
            combined_uncertainty = torch.stack(uncertainty_list, dim=0).mean(dim=0)
            return fused, combined_uncertainty
        else:
            # Multiple modalities but no fusion - return first
            return latent_list[0], uncertainty_list[0]
    
    @property
    def output_shape(self) -> int:
        return self.latent_dim


class RLGlialLayer(nn.Module):
    """
    RL-adapted Glial Layer for world model observations.
    
    Combines:
    - Multi-modal encoding (image + state)
    - HCR-based pattern detection with uncertainty
    - Suppression mechanism for unwanted activation patterns
    - Gating for adaptive information flow
    
    Designed for integration with stable-worldmodel's MPC solvers.
    """
    
    def __init__(
        self,
        latent_dim: int = 128,
        num_patterns: int = 4,
        suppression_strength: float = 1.0
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_patterns = num_patterns
        
        # HCR neuron for pattern detection with uncertainty
        self.hcr_pattern = RLHCFNeuron(
            input_dim=latent_dim,
            hidden_dim=latent_dim,
            num_basis=8,
            propagate_variance=True
        )
        
        # Variance network for uncertainty propagation
        self.variance_net = nn.Sequential(
            nn.Linear(latent_dim, latent_dim // 2),
            nn.GELU(),
            nn.Linear(latent_dim // 2, latent_dim),
            nn.Sigmoid()
        )
        
        # Pattern signatures (detectable states)
        self.pattern_signatures = nn.Parameter(torch.randn(num_patterns, latent_dim) * 0.02)
        
        # Suppression mechanism
        self.suppression_net = nn.Sequential(
            nn.Linear(latent_dim * 2, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
            nn.Tanh()
        )
        
        # Gate controller (simplified from original)
        self.gate_net = nn.Sequential(
            nn.Linear(latent_dim * 2, latent_dim // 2),
            nn.GELU(),
            nn.Linear(latent_dim // 2, 1),
            nn.Sigmoid()
        )
        
        self.suppression_strength = suppression_strength
        self.residual_weight = 0.1
        
    def forward(
        self,
        latent: torch.Tensor,
        uncertainty: Optional[torch.Tensor] = None,
        return_info: bool = False
    ) -> Tuple[torch.Tensor, dict]:
        """
        Process latent observation through glial layer.
        
        Args:
            latent: Encoded observation [batch, latent_dim]
            uncertainty: Optional uncertainty from encoder [batch, latent_dim]
            return_info: If True, return detailed info dict
            
        Returns:
            (modified_latent, info_dict)
        """
        batch = latent.shape[0]
        
        # Compute pattern matches
        patterns_norm = F.normalize(self.pattern_signatures, dim=-1)
        latent_norm = F.normalize(latent, dim=-1)
        pattern_matches = torch.mm(latent_norm, patterns_norm.t())  # [batch, num_patterns]
        
        # Detection strength based on pattern matches
        detection_strength = pattern_matches.mean(dim=-1, keepdim=True)  # [batch, 1]
        
        # Compute HCR output with variance
        hcr_out, var = self.hcr_pattern(latent, return_stats=True)
        
        # Use provided uncertainty or compute from variance
        if uncertainty is None:
            uncertainty = var.mean(dim=-1, keepdim=True) * hcr_out.abs().detach()
        
        # Suppression signal generation
        normal_ref = torch.tanh(latent) * 0.5
        sup_input = torch.cat([normal_ref, latent], dim=-1)
        suppression_vec = self.suppression_net(sup_input)
        
        # Scale suppression by detection and uncertainty
        sup_scale = detection_strength * (1 + uncertainty.mean(dim=-1, keepdim=True))
        suppression_vec = suppression_vec * sup_scale * self.suppression_strength
        
        # Gate computation - decide how much suppression to apply
        gate_input = torch.cat([latent, suppression_vec], dim=-1)
        gate_val = self.gate_net(gate_input)  # [batch, 1]
        
        # Apply suppression with gating
        suppressed = latent - suppression_vec * gate_val
        
        # Residual connection
        output = suppressed + latent * self.residual_weight
        
        info = {
            'detection_strength': detection_strength,
            'pattern_matches': pattern_matches,
            'uncertainty': uncertainty,
            'variance': var,
            'suppression_scale': sup_scale,
            'gate_val': gate_val
        }
        
        return output, info


class RLGlialNetwork(nn.Module):
    """
    RL-adapted Glial Network for world model processing.
    
    Processes sequence of latent observations through multiple glial layers,
    propagating uncertainty for MPC planning confidence.
    
    Integration with stable-worldmodel:
    - Input: Observations from environment (encoded by MultiModalEncoder)
    - Output: Modified latents with uncertainty info for solver
    """
    
    def __init__(
        self,
        latent_dim: int = 128,
        num_layers: int = 3,
        num_patterns: int = 4,
        suppression_strength: float = 1.0
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_layers = num_layers
        
        self.glial_layers = nn.ModuleList([
            RLGlialLayer(latent_dim, num_patterns, suppression_strength)
            for _ in range(num_layers)
        ])
        
        self.max_history = 100
        self.detection_history = []
        self.uncertainty_history = []
        
    def forward(
        self,
        latents: List[torch.Tensor],
        uncertainties: Optional[List[torch.Tensor]] = None,
        return_intermediate: bool = False
    ) -> Tuple[torch.Tensor, List[dict]]:
        """
        Process sequence of latents through glial network.
        
        Args:
            latents: List of latent tensors [batch, latent_dim], one per "layer" or timestep
            uncertainties: Optional list of uncertainty tensors
            return_intermediate: If True, return info for each layer
            
        Returns:
            (final_latent, info_list)
        """
        if uncertainties is None:
            uncertainties = [None] * len(latents)
        
        current_latents = latents
        info_list = []
        
        for i, (glial_layer, latent, uncertainty) in enumerate(zip(
            self.glial_layers, current_latents, uncertainties
        )):
            modified, info = glial_layer(latent, uncertainty, return_info=True)
            current_latents[i] = modified
            info_list.append(info)
            
            # Record history
            self.detection_history.append(
                info['detection_strength'].detach().mean().item()
            )
            self.uncertainty_history.append(
                info['uncertainty'].detach().mean().item()
            )
            
            if len(self.detection_history) > self.max_history:
                self.detection_history = self.detection_history[-self.max_history:]
                self.uncertainty_history = self.uncertainty_history[-self.max_history:]
        
        final_latent = current_latents[-1]
        
        return final_latent, info_list
    
    def get_uncertainty_summary(self) -> dict:
        """Get summary of recent uncertainty measurements for planning."""
        if not self.uncertainty_history:
            return {'mean': 0.0, 'recent_mean': 0.0, 'count': 0}
        
        recent = self.uncertainty_history[-10:]
        return {
            'mean': sum(self.uncertainty_history) / len(self.uncertainty_history),
            'recent_mean': sum(recent) / len(recent),
            'count': len(self.uncertainty_history)
        }
    
    def get_detection_summary(self) -> dict:
        """Get summary of recent pattern detections."""
        if not self.detection_history:
            return {'mean': 0.0, 'recent_mean': 0.0, 'count': 0}
        
        recent = self.detection_history[-10:]
        return {
            'mean': sum(self.detection_history) / len(self.detection_history),
            'recent_mean': sum(recent) / len(recent),
            'count': len(self.detection_history)
        }


@dataclass
class RLGlialConfig:
    """
    Configuration for RL-adapted Glial Network.
    
    Args:
        latent_dim: Dimension of encoded latent observations
        num_layers: Number of glial layers (typically matches world model depth)
        num_patterns: Number of detectable patterns (states to suppress/enhance)
        suppression_strength: How strongly to suppress detected patterns
        image_shape: Shape of image observations (channels, height, width) or None
        state_dim: Dimension of state vector observations or None
    """
    latent_dim: int = 128
    num_layers: int = 3
    num_patterns: int = 4
    suppression_strength: float = 1.0
    image_shape: Optional[Tuple[int, int, int]] = (4, 84, 84)
    state_dim: Optional[int] = None


class AGNWorldModelWrapper(nn.Module):
    """
    Wrapper that integrates RL-adapted AGN with a world model for stable-worldmodel.
    
    This wrapper:
    1. Encodes observations (image or state) using MultiModalEncoder
    2. Processes through RLGlialNetwork for pattern detection and suppression
    3. Feeds modified latents to the world model's dynamics model
    4. Propagates uncertainty to the MPC solver
    
    Usage with stable-worldmodel:
        world_model = YourWorldModel(...)
        agn_wrapper = AGNWorldModelWrapper(world_model, config)
        
        # During planning:
        latent, uncertainty = agn_wrapper.encode_observation(observation)
        modified_latent, info = agn_wrapper.process_latent(latent, uncertainty)
        
        # Use modified_latent for world model predictions
        # Use uncertainty for solver confidence weighting
    """
    
    def __init__(
        self,
        world_model: nn.Module,
        config: Optional[RLGlialConfig] = None
    ):
        super().__init__()
        self.world_model = world_model
        self.config = config or RLGlialConfig()
        
        # Multi-modal encoder
        self.encoder = MultiModalEncoder(
            image_shape=self.config.image_shape,
            state_dim=self.config.state_dim,
            latent_dim=self.config.latent_dim
        )
        
        # RL Glial Network
        self.agn = RLGlialNetwork(
            latent_dim=self.config.latent_dim,
            num_layers=self.config.num_layers,
            num_patterns=self.config.num_patterns,
            suppression_strength=self.config.suppression_strength
        )
        
        # Projection from AGN output to world model input
        self.to_world_model = nn.Linear(self.config.latent_dim, world_model.input_dim)
        
    def encode_observation(
        self,
        observation: Union[torch.Tensor, dict]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode observation to latent space with uncertainty.
        
        Args:
            observation: Image tensor, state vector, or dict with both
            
        Returns:
            (latent, uncertainty) - both [batch, latent_dim]
        """
        return self.encoder(observation)
    
    def process_latent(
        self,
        latent: torch.Tensor,
        uncertainty: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, dict]:
        """
        Process latent through AGN.
        
        Args:
            latent: Encoded observation [batch, latent_dim]
            uncertainty: Optional uncertainty from encoding
            
        Returns:
            (modified_latent, info_dict) with detection and uncertainty info
        """
        # Wrap as list for multi-layer processing
        latents = [latent]
        uncertainties = [uncertainty] if uncertainty is not None else [None]
        
        modified, info_list = self.agn(latents, uncertainties, return_intermediate=True)
        
        # Return first (and typically only) modified latent
        modified_latent = modified[0]
        info = info_list[0] if info_list else {}
        
        # Add AGN-level summaries
        info['agn_uncertainty'] = self.agn.get_uncertainty_summary()
        info['agn_detection'] = self.agn.get_detection_summary()
        
        return modified_latent, info
    
    def forward(
        self,
        observation: Union[torch.Tensor, dict],
        action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        """
        Full forward pass: encode -> AGN -> world model prediction.
        
        Args:
            observation: Current observation
            action: Action to predict next state for
            
        Returns:
            (next_latent, reward, info_dict)
            - next_latent: Predicted next latent state
            - reward: Predicted reward
            - info_dict: Contains uncertainty for planning
        """
        # Encode observation
        latent, uncertainty = self.encode_observation(observation)
        
        # Process through AGN
        modified_latent, info = self.process_latent(latent, uncertainty)
        
        # Project to world model input space
        wm_input = self.to_world_model(modified_latent)
        
        # World model prediction
        if hasattr(self.world_model, 'predict'):
            next_latent, reward = self.world_model.predict(wm_input, action)
        else:
            # Assume world model takes combined input
            combined = torch.cat([wm_input, action], dim=-1)
            output = self.world_model(combined)
            if isinstance(output, tuple):
                next_latent, reward = output
            else:
                next_latent = output
                reward = torch.zeros_like(next_latent[:, :1])
        
        return next_latent, reward, info


if __name__ == "__main__":
    print("Testing RL-Adapted HCR Neurons...")
    
    batch_size = 4
    latent_dim = 128
    
    # Test 1: Image observation (Atari-style)
    print("\n1. Testing image encoding (84x84 grayscale, 4 frames)...")
    image_encoder = ImageEncoder(image_shape=(4, 84, 84), output_dim=latent_dim)
    test_image = torch.randn(batch_size, 4, 84, 84)
    img_latent = image_encoder(test_image)
    print(f"   Image encoder output: {img_latent.shape}")
    
    # Test 2: State vector observation (DM Control-style)
    print("\n2. Testing state vector encoding (20-dim state)...")
    state_encoder = StateVectorEncoder(input_dim=20, output_dim=latent_dim)
    test_state = torch.randn(batch_size, 20)
    state_latent = state_encoder(test_state)
    print(f"   State encoder output: {state_latent.shape}")
    
    # Test 3: Multi-modal encoder
    print("\n3. Testing multi-modal encoder...")
    multi_encoder = MultiModalEncoder(
        image_shape=(4, 84, 84),
        state_dim=20,
        latent_dim=latent_dim
    )
    test_obs = {'image': test_image, 'state': test_state}
    multi_latent, multi_uncertainty = multi_encoder(test_obs)
    print(f"   Multi-modal latent: {multi_latent.shape}, uncertainty: {multi_uncertainty.shape}")
    
    # Test 4: RL Glial Layer
    print("\n4. Testing RL Glial Layer...")
    glial_layer = RLGlialLayer(latent_dim=latent_dim, num_patterns=4)
    test_latent = torch.randn(batch_size, latent_dim)
    test_uncertainty = torch.ones(batch_size, latent_dim) * 0.2
    modified, info = glial_layer(test_latent, test_uncertainty, return_info=True)
    print(f"   Modified latent shape: {modified.shape}")
    print(f"   Detection strength: {info['detection_strength'].mean().item():.4f}")
    print(f"   Uncertainty mean: {info['uncertainty'].mean().item():.4f}")
    
    # Test 5: Full RL Glial Network
    print("\n5. Testing RL Glial Network (3 layers)...")
    agn = RLGlialNetwork(latent_dim=latent_dim, num_layers=3)
    latents = [torch.randn(batch_size, latent_dim) for _ in range(3)]
    final_latent, info_list = agn(latents, return_intermediate=True)
    print(f"   Final latent shape: {final_latent.shape}")
    print(f"   Number of layer infos: {len(info_list)}")
    
    # Test 6: Uncertainty summary
    print("\n6. Testing uncertainty summary...")
    uncertainty_summary = agn.get_uncertainty_summary()
    detection_summary = agn.get_detection_summary()
    print(f"   Uncertainty: {uncertainty_summary}")
    print(f"   Detection: {detection_summary}")
    
    print("\n✅ All RL-Adapted HCR tests passed!")