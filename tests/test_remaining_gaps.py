"""
Targeted tests for remaining coverage gaps (hcr_neuron.py, glial_layer.py).
These tests specifically target uncovered lines to push coverage from 94% to 95%+.
"""
import torch
import torch.nn as nn
import pytest
from hcr_neuron import HCRNeuron, JointDistributionLayer, BidirectionalHCRCell, create_hcr_stack
from glial_layer import GlialLayer, GlialNetwork, AGNWrapper


class TestBidirectionalHCRBackwardPaths:
    """Target lines 279-307 in hcr_neuron.py - BidirectionalHCRCell backward signal handling."""
    
    def setup_method(self):
        self.hidden_dim = 64
        
    def test_backward_signal_modulates_forward(self):
        """Test that backward signal modulates forward output through gate mechanism."""
        cell = BidirectionalHCRCell(self.hidden_dim)
        h = torch.randn(2, self.hidden_dim)
        backward_signal = torch.randn(2, self.hidden_dim)
        
        # With backward signal - gate should modulate output
        fwd_out, bwd_out = cell(h, backward_signal)
        
        # Both outputs should be non-zero
        assert fwd_out.shape == (2, self.hidden_dim)
        assert bwd_out.shape == (2, self.hidden_dim)
        assert fwd_out.abs().sum() > 0
        assert bwd_out.abs().sum() > 0
        
    def test_backward_none_returns_zero_bwd_out(self):
        """Test that when backward_signal is None, backward_out is zeros."""
        cell = BidirectionalHCRCell(self.hidden_dim)
        h = torch.randn(2, self.hidden_dim)
        
        fwd_out, bwd_out = cell(h, None)
        
        # When no backward signal, backward_out should be zeros
        assert torch.allclose(bwd_out, torch.zeros_like(bwd_out))
        
    def test_backward_with_large_signal(self):
        """Test backward processing with large magnitude signal."""
        cell = BidirectionalHCRCell(self.hidden_dim)
        h = torch.randn(2, self.hidden_dim)
        large_backward = torch.randn(2, self.hidden_dim) * 5.0  # Large signal
        
        fwd_out, bwd_out = cell(h, large_backward)
        
        # Large backward signal should produce non-trivial backward output
        assert bwd_out.abs().sum() > 0
        
    def test_backward_gradient_flow(self):
        """Test that gradients flow properly through backward path."""
        cell = BidirectionalHCRCell(self.hidden_dim)
        h = torch.randn(2, self.hidden_dim, requires_grad=True)
        backward_signal = torch.randn(2, self.hidden_dim, requires_grad=True)
        
        fwd_out, bwd_out = cell(h, backward_signal)
        
        # Compute gradients
        loss = fwd_out.sum() + bwd_out.sum()
        loss.backward()
        
        # Gradients should exist
        assert h.grad is not None
        assert backward_signal.grad is not None


class TestGlialLayerIntegration:
    """Target GlialLayer integration paths in glial_layer.py."""
    
    def setup_method(self):
        self.hidden_dim = 64
        self.num_layers = 3
        
    def test_glial_layer_3d_input(self):
        """Test GlialLayer with 3D hidden states (batch, seq, hidden)."""
        layer = GlialLayer(self.hidden_dim, self.num_layers, layer_idx=0)
        hidden_states = torch.randn(2, 4, self.hidden_dim)
        
        output, info = layer(hidden_states, None)
        
        assert output.shape == hidden_states.shape
        assert 'detection_strength' in info
        
    def test_glial_layer_2d_input(self):
        """Test GlialLayer with 2D hidden states (batch, hidden)."""
        layer = GlialLayer(self.hidden_dim, self.num_layers, layer_idx=0)
        hidden_states = torch.randn(2, self.hidden_dim)
        
        output, info = layer(hidden_states, None)
        
        assert output.shape == hidden_states.shape
        
    def test_glial_layer_with_downstream_info(self):
        """Test GlialLayer with downstream info for feedback."""
        layer = GlialLayer(self.hidden_dim, self.num_layers, layer_idx=0)
        hidden_states = torch.randn(2, 4, self.hidden_dim)
        
        # Provide proper downstream info with compatible shapes
        downstream_info = {
            'feedback_signal': torch.randn(2, self.hidden_dim),  # 2D for compatibility
            'detection_strength': torch.tensor([[0.5]])  # Scalar detection
        }
        
        output, info = layer(hidden_states, downstream_info)
        
        assert output.shape == hidden_states.shape


class TestGlialNetworkGetSuppressionSignal:
    """Target line 362 - get_suppression_signal method."""
    
    def setup_method(self):
        self.hidden_dim = 64
        self.num_layers = 3
        
    def test_get_suppression_signal_valid_layer(self):
        """Test get_suppression_signal for valid layer index."""
        agn = GlialNetwork(self.hidden_dim, self.num_layers)
        hidden_states = torch.randn(2, 4, self.hidden_dim)
        
        signal = agn.get_suppression_signal(hidden_states, layer_idx=0)
        
        # Should return a tensor
        assert isinstance(signal, torch.Tensor)
        
    def test_get_suppression_signal_out_of_range(self):
        """Test get_suppression_signal for out of range layer index."""
        agn = GlialNetwork(self.hidden_dim, self.num_layers)
        hidden_states = torch.randn(2, 4, self.hidden_dim)
        
        signal = agn.get_suppression_signal(hidden_states, layer_idx=99)
        
        # Should return scalar tensor (0.0)
        assert isinstance(signal, torch.Tensor)
        assert signal.item() == 0.0


class TestGlialNetworkHistoryTracking:
    """Target history tracking paths in GlialNetwork.forward."""
    
    def setup_method(self):
        self.hidden_dim = 64
        self.num_layers = 3
        
    def test_history_accumulation(self):
        """Test that detection/suppression history is accumulated over multiple forward passes."""
        agn = GlialNetwork(self.hidden_dim, self.num_layers)
        hidden_states = [torch.randn(2, 4, self.hidden_dim) for _ in range(self.num_layers)]
        
        # Multiple forward passes
        for _ in range(5):
            agn(hidden_states, return_intermediate=True)
        
        # History should be accumulated
        assert len(agn.detection_history) == 5
        assert len(agn.suppression_history) == 5
        
    def test_history_bounded(self):
        """Test that history is bounded to max_history."""
        agn = GlialNetwork(self.hidden_dim, self.num_layers)
        agn.max_history = 5  # Small bound for testing
        
        hidden_states = [torch.randn(2, 4, self.hidden_dim) for _ in range(self.num_layers)]
        
        # Many forward passes
        for _ in range(10):
            agn(hidden_states, return_intermediate=True)
        
        # History should be bounded
        assert len(agn.detection_history) <= agn.max_history


class TestAGNWrapperForward:
    """Target AGNWrapper forward paths."""
    
    def setup_method(self):
        self.hidden_dim = 64
        self.num_layers = 3
        
    def _create_mock_model(self):
        """Create a mock model with config."""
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
                
            def forward(self, input_ids, **kwargs):
                return type('Output', (), {
                    'logits': torch.randn(1, input_ids.shape[1], 32000)
                })()
        
        return MockModel()
    
    def test_agn_wrapper_init(self):
        """Test AGNWrapper initialization."""
        model = self._create_mock_model()
        
        wrapper = AGNWrapper(model, num_patterns=2, inject_at_layers=[0, 1])
        
        assert wrapper.hidden_dim == self.hidden_dim
        assert wrapper.num_layers == self.num_layers
        assert wrapper.inject_at_layers == [0, 1]
        
    def test_agn_wrapper_register_hooks(self):
        """Test AGNWrapper hook registration."""
        model = self._create_mock_model()
        wrapper = AGNWrapper(model, inject_at_layers=[0])
        
        # Register hooks
        wrapper.register_hooks()
        
        assert len(wrapper.hooks) == 1
        
        # Remove hooks
        wrapper.remove_hooks()
        
        assert len(wrapper.hooks) == 0


class TestJointDistributionLayerStats:
    """Test JointDistributionLayer with return_stats paths."""
    
    def setup_method(self):
        self.dim = 64
        
    def test_joint_layer_with_variance_propagation(self):
        """Test JointDistributionLayer returns mean and variance when propagate_variance=True."""
        layer = JointDistributionLayer(self.dim, num_neurons=2, propagate_variance=True)
        x = torch.randn(4, self.dim)
        
        mean, var = layer(x)
        
        assert mean.shape == (4, self.dim)
        assert var is not None
        assert var.shape == (4, self.dim)
        
    def test_joint_layer_without_variance_propagation(self):
        """Test JointDistributionLayer returns only mean when propagate_variance=False."""
        layer = JointDistributionLayer(self.dim, num_neurons=2, propagate_variance=False)
        x = torch.randn(4, self.dim)
        
        mean, var = layer(x)
        
        assert mean.shape == (4, self.dim)
        assert var is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])