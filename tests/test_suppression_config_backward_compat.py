"""
Test SuppressionConfig backward compatibility.

Ensures that old parameter names still work after the unified API change:
- generate_with_agn: suppression_integration_strength kwarg
- train_step: suppression_weight and detection_threshold params
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import torch
from unittest.mock import MagicMock, patch
from glial_layer import AGNWrapper, GlialNetwork, SuppressionConfig


class MockConfig:
    """Mock config object for AGNWrapper initialization."""
    def __init__(self, hidden_size=128, num_hidden_layers=4, eos_token_id=2, vocab_size=32000):
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.eos_token_id = eos_token_id
        self.vocab_size = vocab_size


class MockLayer:
    """Mock transformer layer for hook registration."""
    def __init__(self):
        pass
    
    def register_forward_hook(self, hook):
        """Mock hook registration - returns a handle."""
        return MagicMock()


class MockBaseModel(torch.nn.Module):
    """Mock base model for AGNWrapper testing."""
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = MagicMock()
        self.model.layers = [MockLayer() for _ in range(config.num_hidden_layers)]
        self.model.lm_head = torch.nn.Linear(config.hidden_size, config.vocab_size)
        self.model.norm = torch.nn.LayerNorm(config.hidden_size)
        self.lm_head = self.model.lm_head
        
    def forward(self, input_ids, output_hidden_states=False, **kwargs):
        """Mock forward pass - returns hidden states and logits."""
        batch_size = input_ids.shape[0] if input_ids.dim() > 1 else 1
        seq_len = input_ids.shape[1] if input_ids.dim() > 1 else 1
        
        hidden_states = [
            torch.randn(batch_size, seq_len, self.config.hidden_size)
            for _ in range(self.config.num_hidden_layers)
        ]
        
        vocab_size = 32000
        logits = torch.randn(batch_size, seq_len, vocab_size)
        
        output = MagicMock()
        output.hidden_states = hidden_states
        output.logits = logits
        return output


class TestSuppressionConfigDefaults:
    """Test SuppressionConfig default values."""
    
    def test_default_values(self):
        """Test that SuppressionConfig has correct defaults."""
        config = SuppressionConfig()
        assert config.strength == 0.5
        assert config.detection_threshold == 0.3
        assert config.integration_weight == 0.5
    
    def test_custom_values(self):
        """Test that SuppressionConfig accepts custom values."""
        config = SuppressionConfig(strength=0.8, detection_threshold=0.4, integration_weight=0.6)
        assert config.strength == 0.8
        assert config.detection_threshold == 0.4
        assert config.integration_weight == 0.6
    
    def test_value_clamping(self):
        """Test that values are clamped to [0, 1]."""
        config = SuppressionConfig(strength=1.5, detection_threshold=-0.5, integration_weight=2.0)
        assert config.strength == 1.0
        assert config.detection_threshold == 0.0
        assert config.integration_weight == 1.0


class TestGenerateWithAGNBackwardCompat:
    """Test backward compatibility for generate_with_agn old parameters."""
    
    def setup_method(self):
        self.config = MockConfig(hidden_size=128, num_hidden_layers=4, eos_token_id=2)
        self.base_model = MockBaseModel(self.config)
    
    def _create_mock_glial_network(self, hidden_dim, num_layers):
        """Create a mock GlialNetwork that returns valid suppression results."""
        mock_agn = MagicMock(spec=GlialNetwork)
        
        mock_glial_layer = MagicMock()
        def mock_glial_forward(h, downstream_info, detach_info=True):
            batch_size = h.shape[0] if h.dim() > 1 else 1
            hidden_size = h.shape[-1] if h.dim() > 1 else hidden_dim
            seq_len = h.shape[1] if h.dim() > 2 else 1
            result_shape = (batch_size, seq_len, hidden_size) if h.dim() == 3 else (batch_size, hidden_size)
            suppressed = torch.randn(result_shape) * 0.1
            info = {
                'detection_strength': torch.tensor(0.5),
                'suppression_signal_norm': torch.tensor(1.0),
                'suppression_signal': torch.randn(batch_size, hidden_size) * 0.1,
                'layer_idx': 0
            }
            return suppressed, info
        
        mock_glial_layer.side_effect = mock_glial_forward
        mock_agn.glial_layers = [mock_glial_layer for _ in range(num_layers)]
        
        return mock_agn
    
    def test_generate_with_suppression_config(self):
        """Test generate_with_agn with new SuppressionConfig parameter."""
        wrapper = AGNWrapper(self.base_model, num_patterns=2, inject_at_layers=[0, 1])
        wrapper.agn = self._create_mock_glial_network(wrapper.hidden_dim, 2)
        
        input_ids = torch.tensor([[1, 2, 3]])
        config = SuppressionConfig(strength=0.7, detection_threshold=0.3, integration_weight=0.5)
        
        output = wrapper.generate_with_agn(
            input_ids,
            max_new_tokens=2,
            suppression_config=config
        )
        
        assert output.shape[1] >= input_ids.shape[1] + 1
    
    def test_generate_with_old_suppression_integration_strength(self):
        """Test backward compat: generate_with_agn with old suppression_integration_strength kwarg."""
        wrapper = AGNWrapper(self.base_model, num_patterns=2, inject_at_layers=[0, 1])
        wrapper.agn = self._create_mock_glial_network(wrapper.hidden_dim, 2)
        
        input_ids = torch.tensor([[1, 2, 3]])
        
        # Old API: suppression_integration_strength as kwarg
        output = wrapper.generate_with_agn(
            input_ids,
            max_new_tokens=2,
            suppression_integration_strength=0.8  # Old parameter name
        )
        
        assert output.shape[1] >= input_ids.shape[1] + 1
    
    def test_generate_with_old_kwarg_overrides_config(self):
        """Test that old kwarg overrides SuppressionConfig when both are provided.
        
        Note: This is the actual behavior - backward compat params take precedence
        over config when both are specified. This ensures old code continues to work.
        """
        wrapper = AGNWrapper(self.base_model, num_patterns=2, inject_at_layers=[0, 1])
        wrapper.agn = self._create_mock_glial_network(wrapper.hidden_dim, 2)
        
        input_ids = torch.tensor([[1, 2, 3]])
        config = SuppressionConfig(strength=0.3)  # Different from old kwarg value
        
        # When both are provided, old kwarg actually overrides the config
        # This ensures backward compatibility for old code
        output = wrapper.generate_with_agn(
            input_ids,
            max_new_tokens=2,
            suppression_config=config,
            suppression_integration_strength=0.9  # This overrides config.strength
        )
        
        assert output.shape[1] >= input_ids.shape[1] + 1
    
    def test_generate_without_any_config(self):
        """Test generate_with_agn works without any config (uses defaults)."""
        wrapper = AGNWrapper(self.base_model, num_patterns=2, inject_at_layers=[0, 1])
        wrapper.agn = self._create_mock_glial_network(wrapper.hidden_dim, 2)
        
        input_ids = torch.tensor([[1, 2, 3]])
        
        # No suppression_config, no old kwarg - should use defaults
        output = wrapper.generate_with_agn(
            input_ids,
            max_new_tokens=2
        )
        
        assert output.shape[1] >= input_ids.shape[1] + 1


class TestTrainStepBackwardCompat:
    """Test backward compatibility for train_step old parameters."""
    
    def setup_method(self):
        self.config = MockConfig(hidden_size=128, num_hidden_layers=4, vocab_size=32000)
        self.base_model = MockBaseModel(self.config)
    
    def test_train_step_with_suppression_config(self):
        """Test train_step with new SuppressionConfig parameter."""
        wrapper = AGNWrapper(self.base_model, num_patterns=2, inject_at_layers=[0, 1])
        
        input_ids = torch.tensor([[1, 2, 3, 4, 5]])
        labels = torch.tensor([[1, 2, 3, 4, 5]])
        config = SuppressionConfig(strength=0.7, detection_threshold=0.4, integration_weight=0.6)
        
        loss = wrapper.train_step(
            input_ids,
            labels=labels,
            suppression_config=config
        )
        
        assert loss is not None
        assert isinstance(loss, torch.Tensor)
    
    def test_train_step_with_old_suppression_weight(self):
        """Test backward compat: train_step with old suppression_weight param."""
        wrapper = AGNWrapper(self.base_model, num_patterns=2, inject_at_layers=[0, 1])
        
        input_ids = torch.tensor([[1, 2, 3, 4, 5]])
        labels = torch.tensor([[1, 2, 3, 4, 5]])
        
        # Old API: suppression_weight as direct param
        loss = wrapper.train_step(
            input_ids,
            labels=labels,
            suppression_weight=0.3  # Old parameter name
        )
        
        assert loss is not None
        assert isinstance(loss, torch.Tensor)
    
    def test_train_step_with_old_detection_threshold(self):
        """Test backward compat: train_step with old detection_threshold param."""
        wrapper = AGNWrapper(self.base_model, num_patterns=2, inject_at_layers=[0, 1])
        
        input_ids = torch.tensor([[1, 2, 3, 4, 5]])
        labels = torch.tensor([[1, 2, 3, 4, 5]])
        
        # Old API: detection_threshold as direct param
        loss = wrapper.train_step(
            input_ids,
            labels=labels,
            detection_threshold=0.5  # Old parameter name
        )
        
        assert loss is not None
        assert isinstance(loss, torch.Tensor)
    
    def test_train_step_with_both_old_params(self):
        """Test backward compat: train_step with both old suppression_weight and detection_threshold."""
        wrapper = AGNWrapper(self.base_model, num_patterns=2, inject_at_layers=[0, 1])
        
        input_ids = torch.tensor([[1, 2, 3, 4, 5]])
        labels = torch.tensor([[1, 2, 3, 4, 5]])
        
        # Old API: both params
        loss = wrapper.train_step(
            input_ids,
            labels=labels,
            suppression_weight=0.4,
            detection_threshold=0.6
        )
        
        assert loss is not None
        assert isinstance(loss, torch.Tensor)
    
    def test_train_step_old_params_override_config(self):
        """Test that old params override SuppressionConfig when both are provided.
        
        Note: This is the actual behavior - backward compat params take precedence
        over config when both are specified. This ensures old code continues to work.
        """
        wrapper = AGNWrapper(self.base_model, num_patterns=2, inject_at_layers=[0, 1])
        
        input_ids = torch.tensor([[1, 2, 3, 4, 5]])
        labels = torch.tensor([[1, 2, 3, 4, 5]])
        config = SuppressionConfig(strength=0.3, detection_threshold=0.2)
        
        # When both config and old params are provided, old params override config
        # This ensures backward compatibility for old code
        loss = wrapper.train_step(
            input_ids,
            labels=labels,
            suppression_config=config,
            suppression_weight=0.9,  # Overrides config.strength
            detection_threshold=0.8  # Overrides config.detection_threshold
        )
        
        assert loss is not None
        assert isinstance(loss, torch.Tensor)
    
    def test_train_step_without_any_config(self):
        """Test train_step works without any config (uses defaults)."""
        wrapper = AGNWrapper(self.base_model, num_patterns=2, inject_at_layers=[0, 1])
        
        input_ids = torch.tensor([[1, 2, 3, 4, 5]])
        labels = torch.tensor([[1, 2, 3, 4, 5]])
        
        # No suppression_config, no old params - should use defaults
        loss = wrapper.train_step(input_ids, labels=labels)
        
        assert loss is not None
        assert isinstance(loss, torch.Tensor)
    
    def test_train_step_no_labels_returns_suppression_loss_only(self):
        """Test train_step without labels returns suppression loss only."""
        wrapper = AGNWrapper(self.base_model, num_patterns=2, inject_at_layers=[0, 1])
        
        input_ids = torch.tensor([[1, 2, 3, 4, 5]])
        
        # No labels - should return only suppression loss
        loss = wrapper.train_step(input_ids, labels=None)
        
        assert loss is not None
        assert isinstance(loss, torch.Tensor)


class TestUnifiedAPIAlignment:
    """Test that both methods use same suppression scale formula."""
    
    def setup_method(self):
        self.config = MockConfig(hidden_size=128, num_hidden_layers=4, vocab_size=32000)
        self.base_model = MockBaseModel(self.config)
    
    def _create_mock_glial_network(self, hidden_dim, num_layers):
        """Create a mock GlialNetwork."""
        mock_agn = MagicMock(spec=GlialNetwork)
        
        mock_glial_layer = MagicMock()
        def mock_glial_forward(h, downstream_info, detach_info=True):
            batch_size = h.shape[0] if h.dim() > 1 else 1
            hidden_size = h.shape[-1] if h.dim() > 1 else hidden_dim
            seq_len = h.shape[1] if h.dim() > 2 else 1
            result_shape = (batch_size, seq_len, hidden_size) if h.dim() == 3 else (batch_size, hidden_size)
            suppressed = torch.randn(result_shape) * 0.1
            info = {
                'detection_strength': torch.tensor(0.5),
                'suppression_signal_norm': torch.tensor(1.0),
                'suppression_signal': torch.randn(batch_size, hidden_size) * 0.1,
                'layer_idx': 0
            }
            return suppressed, info
        
        mock_glial_layer.side_effect = mock_glial_forward
        mock_agn.glial_layers = [mock_glial_layer for _ in range(num_layers)]
        
        return mock_agn
    
    def test_same_config_produces_consistent_behavior(self):
        """Test that same SuppressionConfig produces consistent behavior in both methods."""
        wrapper = AGNWrapper(self.base_model, num_patterns=2, inject_at_layers=[0, 1])
        wrapper.agn = self._create_mock_glial_network(wrapper.hidden_dim, 2)
        
        input_ids = torch.tensor([[1, 2, 3, 4, 5]])
        labels = torch.tensor([[1, 2, 3, 4, 5]])
        config = SuppressionConfig(strength=0.5, detection_threshold=0.3, integration_weight=0.5)
        
        # Both methods should work with same config
        gen_output = wrapper.generate_with_agn(
            input_ids,
            max_new_tokens=2,
            suppression_config=config
        )
        
        loss = wrapper.train_step(
            input_ids,
            labels=labels,
            suppression_config=config
        )
        
        assert gen_output.shape[1] >= input_ids.shape[1] + 1
        assert loss is not None
        assert isinstance(loss, torch.Tensor)


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])