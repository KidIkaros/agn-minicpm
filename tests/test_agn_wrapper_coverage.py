"""
Targeted tests for AGNWrapper coverage (lines 442-468 in glial_layer.py).
Simplified to focus on testable paths without deep model integration issues.
"""
import torch
import torch.nn as nn
import pytest
from glial_layer import AGNWrapper, GlialNetwork


class TestAGNWrapperInit:
    """Test AGNWrapper initialization and hook registration."""
    
    def setup_method(self):
        self.hidden_dim = 64
        self.num_layers = 3
        
    def _create_mock_model(self):
        """Create a mock model with proper config for AGNWrapper."""
        hidden_dim = self.hidden_dim
        num_layers = self.num_layers
        
        class MockModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = type('Config', (), {
                    'hidden_size': hidden_dim,
                    'num_hidden_layers': num_layers,
                    'vocab_size': 32000
                })()
                self.model = type('Model', (), {
                    'layers': nn.ModuleList([
                        nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)
                    ])
                })()
                
            def forward(self, *args, **kwargs):
                return type('Output', (), {'logits': torch.randn(1, 10, 32000)})()
        
        return MockModel()
    
    def test_agn_wrapper_default_layers(self):
        """Test AGNWrapper with inject_at_layers=None (all layers)."""
        model = self._create_mock_model()
        wrapper = AGNWrapper(model, num_patterns=2)
        
        # Default should inject at all layers
        assert len(wrapper.inject_at_layers) == self.num_layers
        assert wrapper.inject_at_layers == [0, 1, 2]
        
    def test_agn_wrapper_partial_layers(self):
        """Test AGNWrapper with selective layer injection."""
        model = self._create_mock_model()
        wrapper = AGNWrapper(model, inject_at_layers=[0, 2])
        
        assert len(wrapper.inject_at_layers) == 2
        assert wrapper.inject_at_layers == [0, 2]
        
    def test_agn_wrapper_suppression_strength(self):
        """Test AGNWrapper with custom suppression strength."""
        model = self._create_mock_model()
        wrapper = AGNWrapper(model, suppression_strength=2.0)
        
        assert wrapper.agn is not None
        
    def test_agn_wrapper_register_hooks(self):
        """Test AGNWrapper hook registration."""
        model = self._create_mock_model()
        wrapper = AGNWrapper(model, inject_at_layers=[0, 1])
        
        # Register hooks
        wrapper.register_hooks()
        
        assert len(wrapper.hooks) == 2
        
        # Remove hooks
        wrapper.remove_hooks()
        
        assert len(wrapper.hooks) == 0
        
    def test_agn_wrapper_forward(self):
        """Test AGNWrapper forward pass."""
        model = self._create_mock_model()
        wrapper = AGNWrapper(model, inject_at_layers=[0])
        
        # Forward pass should work with basic input
        input_ids = torch.tensor([[1, 2, 3]])
        output = wrapper(input_ids)
        
        assert output is not None


class TestGlialNetworkIntegration:
    """Test GlialNetwork integration paths."""
    
    def setup_method(self):
        self.hidden_dim = 64
        self.num_layers = 3
        
    def test_glial_network_full_forward(self):
        """Test GlialNetwork full forward pass with all layers."""
        agn = GlialNetwork(self.hidden_dim, self.num_layers, num_patterns=2)
        
        # Create hidden states for each layer (3D tensors)
        hidden_states = [torch.randn(2, 4, self.hidden_dim) for _ in range(self.num_layers)]
        
        # Process through AGN
        final_hidden, layer_info = agn(hidden_states, return_intermediate=True)
        
        assert final_hidden.shape == (2, 4, self.hidden_dim)
        assert len(layer_info) == self.num_layers
        
    def test_glial_network_without_intermediate(self):
        """Test GlialNetwork with return_intermediate=False."""
        agn = GlialNetwork(self.hidden_dim, self.num_layers, num_patterns=2)
        
        hidden_states = [torch.randn(2, 4, self.hidden_dim) for _ in range(self.num_layers)]
        
        final_hidden, info = agn(hidden_states, return_intermediate=False)
        
        assert final_hidden.shape == (2, 4, self.hidden_dim)
        assert info == {}  # Should be empty when return_intermediate=False
        
    def test_glial_network_layer_count_mismatch(self):
        """Test that GlialNetwork raises error with wrong number of layers."""
        agn = GlialNetwork(self.hidden_dim, self.num_layers, num_patterns=2)
        
        # Provide wrong number of hidden states
        hidden_states = [torch.randn(2, 4, self.hidden_dim) for _ in range(self.num_layers + 1)]
        
        with pytest.raises(AssertionError):
            agn(hidden_states, return_intermediate=False)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])