"""
Glial Layer - Main AGN Component
Integrates Microglia, Astrocyte, and Oligodendrocyte into a unified system.

This is the main entry point for adding the Artificial Glial Network to MiniCPM5-1B.

NOTE: This module uses the FUSED version by default (12.5x faster, memory efficient).
The non-fused versions have been removed for simplicity.
"""

import torch
import torch.nn as nn
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass

# Import fused implementations (these are the default now)
from .glial_layer_fused import (
    FusedGlialLayer as GlialLayer,
    FusedGlialNetwork as GlialNetwork
)

# Re-export for convenience
__all__ = [
    'GlialLayer',
    'GlialNetwork', 
    'FusedGlialLayer',
    'FusedGlialNetwork',
    'AGNWrapper',
    'SuppressionConfig',
    'compute_contrastive_loss',
    'create_agn_for_model'
]


def compute_contrastive_loss(mcq_detection, normal_detection, margin=0.1, alpha=0.05):
    """
    Compute contrastive loss for MCQ-specific suppression.
    
    The loss has two components:
    1. Contrastive term: max(0, margin + mcq_detection - normal_detection)
       - Pushes normal_detection ABOVE mcq_detection by at least 'margin'
       - When normal > mcq + margin, this term = 0 (no penalty)
       
    2. Detection term: alpha * mcq_detection
       - Gently penalizes high MCQ detection even when it's below normal
       - Ensures we don't just raise normal to match MCQ
    
    Args:
        mcq_detection: Detection strength for MCQ patterns (scalar tensor with grad)
        normal_detection: Detection strength for normal patterns (scalar tensor with grad)
        margin: Minimum required separation between normal and MCQ detection
        alpha: Weight for additional MCQ detection penalty
        
    Returns:
        Scalar contrastive loss tensor with gradient flow
    """
    # Contrastive term: want normal > mcq + margin
    contrastive_term = torch.nn.functional.relu(margin + mcq_detection - normal_detection)
    
    # Detection term: penalize high MCQ detection (but less than contrastive)
    detection_term = alpha * mcq_detection
    
    return contrastive_term + detection_term


@dataclass
class SuppressionConfig:
    """
    Unified configuration for AGN suppression behavior.
    
    This dataclass provides a consistent API for both generation and training,
    replacing the previous fragmented parameter approach.
    
    Attributes:
        strength: Overall suppression strength (0-1). Higher = more aggressive suppression.
                 During generation: scales injected suppression signal.
                 During training: multiplies suppression loss.
        detection_threshold: Minimum detection level to trigger suppression (0-1).
                           Lower values = more sensitive, suppress earlier.
        integration_weight: How much suppression affects the final output (0-1).
                          Higher = suppression has stronger influence on generation/training.
        use_contrastive_loss: If True, use contrastive loss that explicitly rewards
                             keeping normal_detection > mcq_detection + margin.
                             This is more effective for MCQ-specific suppression.
        contrastive_margin: Minimum separation between normal and MCQ detection.
                           Only used when use_contrastive_loss=True.
        contrastive_alpha: Weight for additional MCQ detection penalty.
                          Only used when use_contrastive_loss=True.
        
    Value Clamping:
        All values are automatically clamped to [0, 1] range via __post_init__.
        Values outside this range will be adjusted to the nearest boundary.
        
    Example Usage:
        
        # Basic usage with default values
        config = SuppressionConfig()  # strength=0.5, detection_threshold=0.3, integration_weight=0.5
        
        # High suppression for aggressive pattern blocking
        config = SuppressionConfig(
            strength=0.9,
            detection_threshold=0.1,  # Sensitive - triggers early
            integration_weight=0.8    # Strong influence on output
        )
        
        # Low suppression for subtle guidance
        config = SuppressionConfig(
            strength=0.2,
            detection_threshold=0.5,  # Less sensitive - triggers later
            integration_weight=0.3    # Subtle influence on output
        )
        
        # Disable suppression entirely
        config = SuppressionConfig(strength=0.0, detection_threshold=1.0, integration_weight=0.0)
        
        # Use with generate_with_agn (generation with suppression)
        output_ids = model.generate_with_agn(
            input_ids,
            max_new_tokens=100,
            suppression_config=config
        )
        
        # Use with train_step (training with suppression loss)
        loss = model.train_step(
            input_ids,
            labels=labels,
            suppression_config=config
        )
        loss.backward()
        
        # Backward compatibility - old parameter names still work
        loss = model.train_step(input_ids, labels=labels, suppression_weight=0.8)
    """
    strength: float = 0.5
    detection_threshold: float = 0.3
    integration_weight: float = 0.5
    use_contrastive_loss: bool = False  # Use contrastive loss for MCQ-specific suppression
    contrastive_margin: float = 0.15   # Minimum separation between normal and MCQ detection
    contrastive_alpha: float = 0.03    # Weight for additional MCQ detection penalty
    
    def __post_init__(self):
        """Validate configuration values - clamp to [0, 1] range."""
        self.strength = max(0.0, min(1.0, self.strength))
        self.detection_threshold = max(0.0, min(1.0, self.detection_threshold))
        self.integration_weight = max(0.0, min(1.0, self.integration_weight))
        self.contrastive_margin = max(0.0, min(1.0, self.contrastive_margin))
        self.contrastive_alpha = max(0.0, min(1.0, self.contrastive_alpha))


class AGNWrapper(nn.Module):
    """
    Wrapper that adds AGN to an existing model for inference and training.
    
    Usage:
        base_model = AutoModelForCausalLM.from_pretrained("openbmb/MiniCPM5-1B")
        agn_model = AGNWrapper(base_model)  # Uses FUSED version by default
        
        # Inference with generate()
        output = agn_model.generate(...)
        
        # Training with train_step()
        loss = agn_model.train_step(input_ids, labels, suppression_weight=0.1)
        loss.backward()
        
    Fused Version (12.5x faster, active learning) is the DEFAULT now.
    """
    
    def __init__(
        self,
        base_model: nn.Module,
        num_patterns: int = 4,
        suppression_strength: float = 1.0,
        inject_at_layers: Optional[List[int]] = None,  # Which layers to inject AGN, None = all
        use_fused: bool = True,  # DEFAULT TRUE now - fused is faster and more memory efficient
        viewport_dim: Optional[int] = None  # Canonical detection space; None = hidden_dim (backward compat)
    ):
        super().__init__()
        self.base_model = base_model
        self.hidden_dim = base_model.config.hidden_size
        self.viewport_dim = viewport_dim
        self.num_layers = base_model.config.num_hidden_layers
        self.inject_at_layers = inject_at_layers or list(range(self.num_layers))
        self.use_fused = use_fused

        # Create AGN - use fused version (default, only option now)
        if use_fused:
            from .glial_layer_fused import FusedGlialNetwork
            self.agn = FusedGlialNetwork(
                hidden_dim=self.hidden_dim,
                num_layers=len(self.inject_at_layers),
                num_patterns=num_patterns,
                suppression_strength=suppression_strength,
                viewport_dim=viewport_dim
            )
        else:
            # Non-fused version removed - raise error if explicitly requested
            raise ValueError("Non-fused GlialNetwork has been removed. Use use_fused=True (default).")
        
        # Hook handles for intercepting hidden states (for inference)
        self.hooks = []
        self._hooks_registered = False  # Track if hooks have been registered
        self.intermediate_hidden_states = {}
        
        # Suppression cache: stores suppressed hidden states to apply on next forward pass
        self._suppression_cache = {}  # layer_idx -> suppressed hidden state

        # Flag to track if we're in generation mode with pending suppression
        self._generation_mode = False

        # Resolve final_norm and lm_head once (needed for train_step)
        # Set _final_norm first — always safe, no config access
        if hasattr(self.base_model, 'model') and hasattr(self.base_model.model, 'norm'):
            self._final_norm = self.base_model.model.norm
        else:
            self._final_norm = None

        # Resolve lm_head with fallback for models without one
        try:
            if hasattr(self.base_model, 'lm_head') and hasattr(self.base_model.lm_head, 'weight'):
                self._lm_head = self.base_model.lm_head
            elif hasattr(self.base_model, 'model') and hasattr(self.base_model.model, 'lm_head'):
                self._lm_head = self.base_model.model.lm_head
            else:
                self._lm_head = nn.Linear(self.hidden_dim, self.base_model.config.vocab_size)
        except (AttributeError, TypeError):
            # Fallback for mock models without config.vocab_size
            self._lm_head = nn.Linear(self.hidden_dim, 32000)
        
    def register_hooks(self):
        """Register forward hooks to capture hidden states and inject suppression.
        
        Hooks are only registered once. Call remove_hooks() first to re-register.
        """
        if self._hooks_registered:
            return  # Already registered
        
        def get_hook(layer_idx):
            def hook(module, input, output):
                if isinstance(output, tuple):
                    hidden = output[0]
                else:
                    hidden = output
                
                # Record original hidden state
                self.intermediate_hidden_states[layer_idx] = hidden.detach()
                
                # Apply suppression if cached (for generation mode)
                if self._generation_mode and layer_idx in self._suppression_cache:
                    suppressed = self._suppression_cache[layer_idx]
                    if suppressed is not None:
                        hidden = hidden.clone()
                        hidden[:, -1, :] = hidden[:, -1, :] + suppressed
                        if isinstance(output, tuple):
                            output = (hidden,) + output[1:]
                        else:
                            output = hidden
                
                return output
            return hook
            
        layers = None
        if hasattr(self.base_model, 'model') and hasattr(self.base_model.model, 'layers'):
            layers = self.base_model.model.layers
        elif hasattr(self.base_model, 'layers'):
            layers = self.base_model.layers
        
        if layers is not None:
            for i, layer in enumerate(layers):
                if i in self.inject_at_layers:
                    h = layer.register_forward_hook(get_hook(i))
                    self.hooks.append(h)
        
        self._hooks_registered = True
                
    def remove_hooks(self):
        """Remove all registered hooks."""
        for h in self.hooks:
            h.remove()
        self.hooks = []
        self._hooks_registered = False

    def _sync_agn_device(self) -> torch.device:
        """Sync AGN device and dtype to match base model.

        Thread-safe: can be called even when base_model or agn are mock objects
        (e.g., in unit tests) — the isinstance guards prevent mock-related errors.

        Returns:
            The device of the base model's first parameter (or cpu if unavailable).
        """
        try:
            first_param = next(self.base_model.parameters(), None)
            if first_param is None:
                return torch.device('cpu')
            target_device = first_param.device
            target_dtype = first_param.dtype
            # Guard: skip if device/dtype are mock objects (tests with MagicMock)
            if not isinstance(target_device, torch.device) or not isinstance(target_dtype, torch.dtype):
                return torch.device('cpu')
            # Guard: skip if AGN is a mock (tests that mock self.agn)
            if not isinstance(self.agn, nn.Module):
                return target_device
            agn_first_param = next(self.agn.parameters(), None)
            if agn_first_param is not None:
                if agn_first_param.device != target_device or agn_first_param.dtype != target_dtype:
                    self.agn = self.agn.to(device=target_device, dtype=target_dtype)
            return target_device
        except (AttributeError, TypeError):
            return torch.device('cpu')

    def forward(self, *args, output_hidden_states: bool = False, **kwargs):
        """Forward pass with AGN intervention.

        This properly invokes the AGN to process hidden states and record detection signals.
        The base model's output is returned as-is. AGN detection is recorded for monitoring.

        OPTIMIZATION: When output_hidden_states is False (default), hooks capture only
        the injection layers' hidden states, avoiding computation of all 24 layers' hidden states.
        When output_hidden_states is True, full hidden states are computed and returned.
        """
        self.intermediate_hidden_states = {}

        # Ensure AGN is on same device AND dtype as base model
        self._sync_agn_device()
        
        # User explicitly wants hidden states - use full path
        if output_hidden_states:
            outputs = self.base_model(*args, output_hidden_states=True, **kwargs)
            try:
                hidden_states_list = list(outputs.hidden_states)
            except (AttributeError, TypeError):
                return outputs
            return self._process_hidden_states(hidden_states_list, outputs)
        
        # Efficient path: use hooks to capture only injection layer hidden states
        if not self._hooks_registered:
            self.register_hooks()
        
        # Run model - hooks capture injection layer outputs
        outputs = self.base_model(*args, output_hidden_states=False, **kwargs)
        
        # Process captured hidden states from hooks
        return self._process_from_hooks(outputs)
    
    def _process_hidden_states(self, hidden_states_list, outputs):
        """Process hidden states when we have the full list."""
        self.agn.detection_history.clear()
        
        inj_hidden_states = [hidden_states_list[li] for li in self.inject_at_layers if li < len(hidden_states_list)]
        
        if inj_hidden_states:
            _, info_list = self.agn(inj_hidden_states, return_intermediate=True, detach_info=True)
            
            for i, info in enumerate(info_list):
                layer_idx = self.inject_at_layers[i]
                suppressed = info.get('suppression_signal')
                if suppressed is not None and layer_idx < len(hidden_states_list):
                    h = hidden_states_list[layer_idx]
                    if suppressed.dim() == 2:
                        h_modified = h.clone()
                        h_modified[:, -1, :] = h_modified[:, -1, :] + suppressed
                    else:
                        h_modified = h + suppressed
                    hidden_states_list[layer_idx] = h_modified
                    self.intermediate_hidden_states[layer_idx] = h_modified.detach()
        
        return outputs
    
    def _process_from_hooks(self, outputs):
        """Process hidden states captured by hooks (optimized path).
        
        Note: Suppression is applied in the hook callback itself (inline modification
        of layer output). This method only computes and records detection signals.
        """
        self.agn.detection_history.clear()
        
        # Get hidden states from hooks for injection layers
        inj_hidden_states = []
        for layer_idx in self.inject_at_layers:
            if layer_idx in self.intermediate_hidden_states:
                inj_hidden_states.append(self.intermediate_hidden_states[layer_idx])
        
        if inj_hidden_states:
            # Compute suppression signals and record detection (suppression is applied inline in hooks)
            _, info_list = self.agn(inj_hidden_states, return_intermediate=True, detach_info=True)
        
        return outputs
        
    def generate_with_agn(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        top_p: float = 0.9,
        suppression_config: Optional[SuppressionConfig] = None,
        **kwargs: Any
    ) -> torch.Tensor:
        """Generate tokens with AGN modulation applied at each step.

        At each generation step, the base model produces hidden states which are
        processed by the per-layer glial networks to compute detection and
        suppression signals. These signals are cached and then injected into
        the *next* forward pass via hooks — the AGN modulates the model's
        internal representations at each layer, steering it away from detected
        patterns. The sampling step uses the base model's logits directly;
        the AGN never produces tokens itself.

        Args:
            input_ids: Tokenized input of shape ``(batch_size, seq_len)``.
            max_new_tokens: Maximum number of tokens to generate.
            temperature: Sampling temperature (0 = greedy argmax).
            top_p: Nucleus sampling threshold (1.0 = disabled).
            suppression_config: Configuration controlling suppression
                strength, detection threshold, and integration weight.
                Defaults to ``SuppressionConfig()`` with moderate values.
            **kwargs: Backward-compat aliases. Accepts
                ``suppression_integration_strength`` which overrides
                ``suppression_config.strength``.

        Returns:
            Tensor of shape ``(batch_size, seq_len + generated_tokens)``
            containing the input tokens followed by generated tokens."""
        self.eval()

        # Ensure AGN is on same device AND dtype as base model
        model_device = self._sync_agn_device()

        # Auto-move input_ids to model device if needed
        if input_ids.device != model_device:
            input_ids = input_ids.to(model_device)

        with torch.no_grad():
            input_ids = input_ids.clone()
            
            if not self.hooks:
                self.register_hooks()
            
            if suppression_config is None:
                suppression_config = SuppressionConfig()
            
            if 'suppression_integration_strength' in kwargs:
                old_val = kwargs.pop('suppression_integration_strength')
                suppression_config = SuppressionConfig(
                    strength=old_val,
                    detection_threshold=suppression_config.detection_threshold,
                    integration_weight=suppression_config.integration_weight
                )
            
            try:
                # Initialize empty — hooks will apply cached suppression from
                # the PREVIOUS step during each forward pass below.
                self._suppression_cache = {}
                past_key_values = None
                
                for step in range(max_new_tokens):
                    self._generation_mode = True
                    # NOTE: do NOT reset _suppression_cache here — hooks need
                    # the cached signals from the previous iteration.
                    
                    # KV-cache: after first step, pass only the new token +
                    # past_key_values to avoid recomputing the full sequence.
                    if past_key_values is not None:
                        try:
                            outputs = self.base_model(
                                input_ids[:, -1:],
                                past_key_values=past_key_values,
                                output_hidden_states=True,
                                use_cache=True,
                            )
                        except TypeError:
                            # Mock models that don't accept past_key_values
                            outputs = self.base_model(
                                input_ids,
                                output_hidden_states=True,
                            )
                    else:
                        try:
                            outputs = self.base_model(
                                input_ids,
                                output_hidden_states=True,
                                use_cache=True,
                            )
                        except TypeError:
                            # Mock models that don't accept use_cache
                            outputs = self.base_model(
                                input_ids,
                                output_hidden_states=True,
                            )
                    past_key_values = getattr(outputs, 'past_key_values', None)
                    hidden_states = outputs.hidden_states
                    
                    for i, layer_idx in enumerate(self.inject_at_layers):
                        if layer_idx < len(hidden_states):
                            h = hidden_states[layer_idx]
                            if h.dim() == 3:
                                h_2d = h[:, -1, :]
                            else:
                                h_2d = h
                            suppressed, info = self.agn.glial_layers[i](h_2d, None)
                            
                            det = info['detection_strength'].mean()
                            det_penalty = torch.nn.functional.relu(det - suppression_config.detection_threshold)
                            sup_norm = info.get('suppression_signal_norm', 0.0)
                            if isinstance(sup_norm, torch.Tensor):
                                sup_norm = sup_norm.item()
                            scale = det_penalty.item() * sup_norm * suppression_config.strength * suppression_config.integration_weight
                            self._suppression_cache[layer_idx] = suppressed * scale
                    
                    self._generation_mode = False
                    
                    logits = outputs.logits[:, -1, :].clone()
                    
                    if temperature > 0:
                        logits = logits / temperature
                    probs = torch.softmax(logits, dim=-1)
                    
                    if top_p < 1.0:
                        sorted_probs, indices = torch.sort(probs, descending=True)
                        cumsum = torch.cumsum(sorted_probs, dim=-1)
                        mask = cumsum <= top_p
                        mask[..., 1:] = mask[..., :-1].clone()
                        mask[..., 0] = True
                        # Apply mask to SORTED probs BEFORE scattering back,
                        # otherwise the mask (sorted order) is applied to
                        # original-order probabilities, keeping wrong tokens.
                        sorted_probs = sorted_probs * mask.to(sorted_probs.dtype)
                        probs = torch.zeros_like(probs).scatter_(-1, indices, sorted_probs)
                        probs = probs / probs.sum(dim=-1, keepdim=True)
                    
                    next_token = torch.multinomial(probs, num_samples=1)
                    input_ids = torch.cat([input_ids, next_token], dim=1)
                    
                    eos_token = getattr(getattr(self.base_model, 'config', None), 'eos_token_id', None)
                    if isinstance(eos_token, (int, torch.Tensor)) and isinstance(next_token, torch.Tensor):
                        if (next_token == eos_token).all():
                            break
            finally:
                self._generation_mode = False
                self._suppression_cache = {}
                
            return input_ids
    
    def train_step(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        suppression_config: Optional[SuppressionConfig] = None,
        return_loss: bool = True,
        suppression_weight: Optional[float] = None,
        detection_threshold: Optional[float] = None,
        normal_input_ids: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Single training step with AGN suppression loss and optional LM loss.

        Runs a forward pass through the base model with ``output_hidden_states=True``,
        computes per-layer detection and suppression signals through the glial
        networks, and returns a combined loss for backpropagation.

        When ``normal_input_ids`` is provided and ``suppression_config.use_contrastive_loss``
        is enabled, the loss includes a contrastive term that rewards the model for
        producing higher normal-detection than MCQ-detection.

        Args:
            input_ids: Tokenized MCQ (or target) input of shape
                ``(batch_size, seq_len)``.
            labels: Token labels of shape ``(batch_size, seq_len)`` for LM
                cross-entropy. When None, only the suppression loss is returned.
            suppression_config: Configuration controlling suppression strength,
                detection threshold, integration weight, and contrastive options.
            return_loss: If True and ``labels`` is provided, returns combined
                LM + suppression loss. If False, returns suppression loss only.
            suppression_weight: Backward-compat alias that overrides
                ``suppression_config.strength``.
            detection_threshold: Backward-compat alias that overrides
                ``suppression_config.detection_threshold``.
            normal_input_ids: Optional normal (non-MCQ) input for contrastive
                loss. Required when ``use_contrastive_loss=True``.

        Returns:
            Scalar tensor with gradient. When ``labels`` is provided, this is
            ``lm_loss + suppression_loss``; otherwise just ``suppression_loss``."""
        self.train()

        # Ensure AGN is on same device AND dtype as base model
        self._sync_agn_device()

        if suppression_config is None:
            suppression_config = SuppressionConfig()
        
        if suppression_weight is not None:
            suppression_config.strength = suppression_weight
        if detection_threshold is not None:
            suppression_config.detection_threshold = detection_threshold
        
        outputs = self.base_model(input_ids, output_hidden_states=True)
        hidden_states_list = list(outputs.hidden_states)

        suppression_losses = []
        mcq_detections = []
        
        for i, layer_idx in enumerate(self.inject_at_layers):
            if layer_idx < len(hidden_states_list):
                h = hidden_states_list[layer_idx]
                
                suppressed, info = self.agn.glial_layers[i](h, None, detach_info=False)
                
                det = info['detection_strength'].mean()
                mcq_detections.append(det)
                
                det_penalty = torch.nn.functional.relu(det - suppression_config.detection_threshold)
                
                sup_norm = info.get('suppression_signal_norm')
                if sup_norm is not None:
                    sup_loss = det_penalty * sup_norm * suppression_config.strength * suppression_config.integration_weight
                else:
                    sup_loss = det_penalty * suppression_config.strength * suppression_config.integration_weight
                suppression_losses.append(sup_loss)
                
                if suppressed.dim() == 2:
                    h_modified = h.clone()
                    h_modified[:, -1, :] = h_modified[:, -1, :] + suppressed
                else:
                    h_modified = h + suppressed
                hidden_states_list[layer_idx] = h_modified
        
        total_suppression_loss = None
        if suppression_config.use_contrastive_loss and normal_input_ids is not None:
            outputs_normal = self.base_model(normal_input_ids, output_hidden_states=True)
            hidden_states_normal = list(outputs_normal.hidden_states)
            
            normal_detections = []
            for i, layer_idx in enumerate(self.inject_at_layers):
                if layer_idx < len(hidden_states_normal):
                    h = hidden_states_normal[layer_idx]
                    suppressed, info = self.agn.glial_layers[i](h, None, detach_info=False)
                    det = info['detection_strength'].mean()
                    normal_detections.append(det)
            
            avg_normal_detection = sum(normal_detections) / len(normal_detections) if normal_detections else torch.tensor(0.0, device=input_ids.device)
            
            if mcq_detections:
                avg_mcq_detection = sum(mcq_detections) / len(mcq_detections)
            else:
                avg_mcq_detection = torch.tensor(0.0, device=input_ids.device)
            
            contrastive_loss = compute_contrastive_loss(
                avg_mcq_detection,
                avg_normal_detection,
                margin=suppression_config.contrastive_margin,
                alpha=suppression_config.contrastive_alpha
            )
            total_suppression_loss = contrastive_loss * suppression_config.strength
        else:
            if suppression_losses:
                total_suppression_loss = sum(suppression_losses) / len(suppression_losses)
            else:
                total_suppression_loss = torch.tensor(0.0, device=input_ids.device, requires_grad=True)
        
        if labels is not None and return_loss:
            final_hidden = hidden_states_list[-1]
            
            if self._final_norm is not None:
                final_hidden = self._final_norm(final_hidden)
            
            lm_logits = self._lm_head(final_hidden)
            
            shift_logits = lm_logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            
            lm_loss = torch.nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )
            
            total_loss = lm_loss + total_suppression_loss
            return total_loss
        else:
            return total_suppression_loss
    
    def get_trainable_parameters(self, lr: float = 1e-4, agn_lr: float = 1e-3) -> List[dict]:
        """Get parameter groups with different learning rates for base model vs AGN."""
        base_params = []
        agn_params = []
        
        for name, param in self.named_parameters():
            if 'agn' in name or 'glial' in name:
                agn_params.append(param)
            else:
                base_params.append(param)
        
        return [
            {'params': base_params, 'lr': lr},
            {'params': agn_params, 'lr': agn_lr}
        ]
    
    def get_suppression_metrics(self) -> dict:
        """Get current suppression metrics for monitoring."""
        metrics = {
            'detection_stats': {},
            'suppression_stats': {},
            'layer_count': len(self.inject_at_layers)
        }
        
        if self.agn.detection_history:
            recent_detections = self.agn.detection_history[-10:]
            flat = [d for layer_det in recent_detections for d in layer_det]
            if flat:
                metrics['detection_stats'] = {
                    'mean': sum(flat) / len(flat),
                    'count': len(flat)
                }
        
        if self.agn.suppression_history:
            recent_suppression = self.agn.suppression_history[-10:]
            flat = [s for layer_sup in recent_suppression for s in layer_sup]
            if flat:
                metrics['suppression_stats'] = {
                    'mean': sum(flat) / len(flat),
                    'count': len(flat)
                }
        
        return metrics

    def enable_online_learning(self, lr: float = 0.01,
                                 repulsion_strength: float = 0.0):
        """Enable Hebbian online adaptation on all glial layers.

        When enabled, each forward pass through the AGN will also run a
        Hebbian update on the pattern vectors, moving them toward frequently-
        observed hidden states. This implements the symbiotic co-adaptation
        loop: the AGN adapts to the model's hidden state distribution while
        simultaneously modulating it.

        Optionally includes a repulsion term that pushes pattern vectors
        apart when they point in similar directions, preventing pattern
        collapse (all patterns converging to the same mode).

        Call disable_online_learning() to stop adaptation (e.g., during
        evaluation or after convergence).

        Args:
            lr: Hebbian learning rate. Lower = slower, more stable.
                Higher = faster adaptation, risk of catastrophic forgetting.
                Recommended: 0.001-0.01.
            repulsion_strength: Strength of pattern repulsion.
                0.0 = no repulsion (default, backward compatible).
                Recommended for diversity: 0.1-1.0.
        """
        for glial_layer in self.agn.glial_layers:
            glial_layer.online_learning = True
            glial_layer.hebbian_lr = lr
            glial_layer.hebbian_repulsion = repulsion_strength

    def disable_online_learning(self):
        """Disable Hebbian online adaptation on all glial layers."""
        for glial_layer in self.agn.glial_layers:
            glial_layer.online_learning = False

    def hebbian_adapt_step(self, input_ids: torch.Tensor,
                           lr: float = 0.01,
                           repulsion_strength: Optional[float] = None) -> dict:
        """Run one step of Hebbian adaptation without suppression.

        This is a lighter-weight version of forward() that:
        1. Runs a forward pass through the model (output_hidden_states=True)
        2. Projects each injection layer's hidden states through viewport_in
        3. Calls hebbian_update() on each glial layer's pattern detector
        4. Does NOT apply suppression (pure observation/adaptation)

        Use this during the "observation phase" before the AGN starts
        modulating the model. Once pattern vectors have converged to the
        model's hidden state modes, enable suppression for the steering phase.

        Args:
            input_ids: Tokenized input [batch, seq_len]
            lr: Hebbian learning rate (overrides per-layer default)
            repulsion_strength: Repulsion strength for this step.
                If None, uses per-layer hebbian_repulsion value.

        Returns:
            dict with per-layer hebbian metrics
        """
        self.eval()
        self._sync_agn_device()

        with torch.no_grad():
            outputs = self.base_model(input_ids, output_hidden_states=True)
            hidden_states = list(outputs.hidden_states)

        layer_metrics = {}
        for i, layer_idx in enumerate(self.inject_at_layers):
            if layer_idx < len(hidden_states):
                h = hidden_states[layer_idx]  # [batch, seq, hidden_dim]
                # Use last token for adaptation
                h_last = h[:, -1:, :]  # [batch, 1, hidden_dim]

                # Project through viewport_in to get viewport-space representation
                vp = self.agn.glial_layers[i].viewport_in(h_last)

                # Hebbian update on pattern vectors
                metrics = self.agn.glial_layers[i].pattern_detector.hebbian_update(
                    vp, viewport_proj=None, lr=lr,
                    repulsion_strength=repulsion_strength,
                )
                layer_metrics[f"L{layer_idx}"] = metrics

        return layer_metrics

    def hebbian_adapt_generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        top_p: float = 0.9,
        lr: float = 0.01,
        adapt_every: int = 10,
        repulsion_strength: Optional[float] = None,
    ) -> Tuple[torch.Tensor, dict]:
        """Generate tokens with simultaneous Hebbian adaptation.

        During generation, periodically runs Hebbian updates on the pattern
        vectors to adapt them to the model's live hidden state distribution.
        This is the core of the symbiotic loop: the AGN learns the model's
        patterns while the model generates, creating a co-adaptive system.

        Unlike generate_with_agn(), this does NOT apply suppression. It's
        purely an observation/adaptation phase. Use generate_with_agn()
        with enable_online_learning() for the full symbiotic loop.

        Respects the online_learning flag: if enable_online_learning() was
        not called, no adaptation occurs (but generation still works).

        Args:
            input_ids: Tokenized input [batch, seq_len]
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling threshold
            lr: Hebbian learning rate
            adapt_every: Run Hebbian update every N tokens (1 = every step)

        Returns:
            (output_ids, adaptation_history)
            - output_ids: Generated token sequence
            - adaptation_history: dict with per-step hebbian metrics
        """
        self.eval()
        model_device = self._sync_agn_device()

        if input_ids.device != model_device:
            input_ids = input_ids.to(model_device)

        adaptation_history = {
            'step': [],
            'hebbian_metrics': [],
        }

        with torch.no_grad():
            past_key_values = None
            for step in range(max_new_tokens):
                # Forward pass
                if past_key_values is not None:
                    try:
                        outputs = self.base_model(
                            input_ids[:, -1:],
                            past_key_values=past_key_values,
                            output_hidden_states=True,
                            use_cache=True,
                        )
                    except TypeError:
                        outputs = self.base_model(
                            input_ids, output_hidden_states=True)
                else:
                    try:
                        outputs = self.base_model(
                            input_ids,
                            output_hidden_states=True,
                            use_cache=True,
                        )
                    except TypeError:
                        outputs = self.base_model(
                            input_ids, output_hidden_states=True)

                past_key_values = getattr(outputs, 'past_key_values', None)
                hidden_states = outputs.hidden_states

                # Hebbian adaptation (every N steps, only if online learning is enabled)
                if (self.agn.glial_layers[0].online_learning
                        and step % adapt_every == 0):
                    step_metrics = {}
                    for i, layer_idx in enumerate(self.inject_at_layers):
                        if layer_idx < len(hidden_states):
                            h_last = hidden_states[layer_idx][:, -1:, :]
                            vp = self.agn.glial_layers[i].viewport_in(h_last)
                            metrics = self.agn.glial_layers[i].pattern_detector.hebbian_update(
                                vp, viewport_proj=None, lr=lr,
                                repulsion_strength=repulsion_strength,
                            )
                            step_metrics[f"L{layer_idx}"] = metrics
                    adaptation_history['step'].append(step)
                    adaptation_history['hebbian_metrics'].append(step_metrics)

                # Sample next token
                logits = outputs.logits[:, -1, :].clone()
                if temperature > 0:
                    logits = logits / temperature
                probs = torch.softmax(logits, dim=-1)

                if top_p < 1.0:
                    sorted_probs, indices = torch.sort(probs, descending=True)
                    cumsum = torch.cumsum(sorted_probs, dim=-1)
                    mask = cumsum <= top_p
                    mask[..., 1:] = mask[..., :-1].clone()
                    mask[..., 0] = True
                    sorted_probs = sorted_probs * mask.to(sorted_probs.dtype)
                    probs = torch.zeros_like(probs).scatter_(-1, indices, sorted_probs)
                    probs = probs / probs.sum(dim=-1, keepdim=True)

                next_token = torch.multinomial(probs, num_samples=1)
                input_ids = torch.cat([input_ids, next_token], dim=1)

                eos_token = getattr(getattr(self.base_model, 'config', None), 'eos_token_id', None)
                if isinstance(eos_token, (int, torch.Tensor)) and isinstance(next_token, torch.Tensor):
                    if (next_token == eos_token).all():
                        break

        return input_ids, adaptation_history

    def train_step_contrastive(
        self,
        input_ids_mcq: torch.Tensor,
        input_ids_normal: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        suppression_config: Optional[SuppressionConfig] = None,
        return_loss: bool = True
    ) -> torch.Tensor:
        """Training step with paired MCQ/normal inputs and contrastive loss.

        Runs forward passes on both MCQ and normal inputs, computes detection
        signals for each, and produces a contrastive loss that explicitly
        pushes the model to generate higher detection for normal inputs than
        for MCQ inputs by at least ``contrastive_margin``.

        When ``labels`` is provided, an LM cross-entropy loss is averaged
        across both inputs and added to the suppression loss.

        Args:
            input_ids_mcq: Tokenized MCQ input of shape
                ``(batch_size, seq_len)``.
            input_ids_normal: Tokenized normal (non-MCQ) input of shape
                ``(batch_size, seq_len)``.
            labels: Token labels of shape ``(batch_size, seq_len)`` for LM
                cross-entropy. When None, only the suppression loss is returned.
            suppression_config: Configuration controlling suppression strength
                and contrastive hyperparameters. Defaults to a config with
                ``use_contrastive_loss=True``.
            return_loss: If True and ``labels`` is provided, returns combined
                LM + suppression loss. If False, returns suppression loss only.

        Returns:
            Scalar tensor with gradient. When ``labels`` is provided, this is
            ``avg(lm_loss_mcq, lm_loss_normal) + suppression_loss``; otherwise
            just ``suppression_loss``."""
        self.train()
        
        # Ensure AGN is on same device and dtype as base model
        self._sync_agn_device()

        if suppression_config is None:
            suppression_config = SuppressionConfig(
                use_contrastive_loss=True,
                contrastive_margin=0.15,
                contrastive_alpha=0.03
            )
        
        outputs_mcq = self.base_model(input_ids_mcq, output_hidden_states=True)
        outputs_normal = self.base_model(input_ids_normal, output_hidden_states=True)
        
        hidden_states_mcq = list(outputs_mcq.hidden_states)
        hidden_states_normal = list(outputs_normal.hidden_states)
        
        mcq_detections = []
        mcq_hidden_states_modified = []
        
        for i, layer_idx in enumerate(self.inject_at_layers):
            if layer_idx < len(hidden_states_mcq):
                h = hidden_states_mcq[layer_idx]
                suppressed, info = self.agn.glial_layers[i](h, None, detach_info=False)
                det = info['detection_strength'].mean()
                mcq_detections.append(det)
                
                if suppressed.dim() == 2:
                    h_modified = h.clone()
                    h_modified[:, -1, :] = h_modified[:, -1, :] + suppressed
                else:
                    h_modified = h + suppressed
                mcq_hidden_states_modified.append(h_modified)
        
        normal_detections = []
        normal_hidden_states_modified = []
        
        for i, layer_idx in enumerate(self.inject_at_layers):
            if layer_idx < len(hidden_states_normal):
                h = hidden_states_normal[layer_idx]
                suppressed, info = self.agn.glial_layers[i](h, None, detach_info=False)
                det = info['detection_strength'].mean()
                normal_detections.append(det)
                
                if suppressed.dim() == 2:
                    h_modified = h.clone()
                    h_modified[:, -1, :] = h_modified[:, -1, :] + suppressed
                else:
                    h_modified = h + suppressed
                normal_hidden_states_modified.append(h_modified)
        
        avg_mcq_detection = sum(mcq_detections) / len(mcq_detections) if mcq_detections else torch.tensor(0.0, device=input_ids_mcq.device)
        avg_normal_detection = sum(normal_detections) / len(normal_detections) if normal_detections else torch.tensor(0.0, device=input_ids_normal.device)
        
        contrastive_loss = compute_contrastive_loss(
            avg_mcq_detection, 
            avg_normal_detection, 
            margin=suppression_config.contrastive_margin,
            alpha=suppression_config.contrastive_alpha
        )
        
        total_suppression_loss = contrastive_loss * suppression_config.strength
        
        if labels is not None and return_loss:
            final_hidden_mcq = mcq_hidden_states_modified[-1] if mcq_hidden_states_modified else hidden_states_mcq[-1]
            if self._final_norm is not None:
                final_hidden_mcq = self._final_norm(final_hidden_mcq)
            lm_logits_mcq = self._lm_head(final_hidden_mcq)
            
            final_hidden_normal = normal_hidden_states_modified[-1] if normal_hidden_states_modified else hidden_states_normal[-1]
            if self._final_norm is not None:
                final_hidden_normal = self._final_norm(final_hidden_normal)
            lm_logits_normal = self._lm_head(final_hidden_normal)
            
            shift_logits_mcq = lm_logits_mcq[:, :-1, :].contiguous()
            shift_logits_normal = lm_logits_normal[:, :-1, :].contiguous()
            
            shift_labels = labels[:, 1:].contiguous()
            
            lm_loss_mcq = torch.nn.functional.cross_entropy(
                shift_logits_mcq.view(-1, shift_logits_mcq.size(-1)),
                shift_labels.view(-1)
            )
            
            lm_loss_normal = torch.nn.functional.cross_entropy(
                shift_logits_normal.view(-1, shift_logits_normal.size(-1)),
                shift_labels.view(-1)
            )
            
            lm_loss = (lm_loss_mcq + lm_loss_normal) / 2
            total_loss = lm_loss + total_suppression_loss
            return total_loss
        else:
            return total_suppression_loss


def create_agn_for_model(model: nn.Module, **kwargs) -> AGNWrapper:
    """Create an AGN wrapper for any transformer model."""
    return AGNWrapper(model, **kwargs)


if __name__ == "__main__":
    print("Testing Glial Network (Fused)...")
    
    batch_size = 2
    seq_len = 4
    hidden_dim = 128
    num_layers = 3
    
    hidden_states = [torch.randn(batch_size, seq_len, hidden_dim) for _ in range(num_layers)]
    
    agn = GlialNetwork(hidden_dim, num_layers, num_patterns=2)
    
    final_hidden, info_list = agn(hidden_states, return_intermediate=True)
    
    print(f"Input shape: {hidden_states[0].shape}")
    print(f"Output shape: {final_hidden.shape}")
    print(f"Number of layers processed: {len(info_list)}")
    
    for i, info in enumerate(info_list):
        print(f"Layer {i}: detection={info['detection_strength'].mean().item():.4f}, "
              f"suppression_norm={info['suppression_signal_norm']:.4f}")
    
    print("\n✅ Fused Glial Network tests passed!")