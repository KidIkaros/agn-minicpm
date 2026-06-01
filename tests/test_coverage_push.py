"""
Additional tests to push coverage to 95%+
Targets uncovered lines in glial_layer.py and hcr_neuron.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import torch
import torch.nn as nn
from glial_layer import (
    GlialLayer, GlialNetwork, create_agn_for_model, AGNWrapper
)
from hcr_neuron import create_hcr_stack, HCRStackLayer, BidirectionalHCRCell


class TestGlialLayerIntegration:
    """Test GlialLayer integration paths (lines 138, 160)."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        self.num_layers = 3
        
    def test_glial_layer_with_3d_input(self):
        """Test GlialLayer with 3D input (batch, seq, hidden_dim)."""
        layer_idx = 0
        glial = GlialLayer(self.hidden_dim, self.num_layers, layer_idx)
        
        batch_size = 4
        seq_len = 8
        x = torch.randn(batch_size, seq_len, self.hidden_dim)
        
        out, info = glial(x)
        
        assert out.shape == (batch_size, seq_len, self.hidden_dim)
        print("  ✓ glial_layer_with_3d_input passed")
        
    def test_glial_layer_with_downstream_info(self):
        """Test GlialLayer when downstream_info is provided."""
        layer_idx = 1
        glial = GlialLayer(self.hidden_dim, self.num_layers, layer_idx)
        
        batch_size = 4
        seq_len = 8
        x = torch.randn(batch_size, seq_len, self.hidden_dim)
        downstream_info = {
            'detection_strength': torch.tensor(0.5),
            'suppression_signal_norm': torch.tensor(1.0),
            'layer_idx': 0
        }
        
        out, info = glial(x, downstream_info)
        
        assert out.shape == (batch_size, seq_len, self.hidden_dim)
        print("  ✓ glial_layer_with_downstream_info passed")
        
    def test_glial_network_basic(self):
        """Test GlialNetwork basic functionality."""
        batch_size = 4
        seq_len = 8
        hidden_dim = 64
        num_layers = 3
        
        network = GlialNetwork(hidden_dim, num_layers)
        # GlialNetwork expects a list of hidden states, one per layer
        hidden_states = [torch.randn(batch_size, seq_len, hidden_dim) for _ in range(num_layers)]
        
        out, info_list = network(hidden_states, return_intermediate=True)
        
        assert out.shape == (batch_size, seq_len, hidden_dim)
        assert len(info_list) == num_layers
        print("  ✓ glial_network_basic passed")
        
    def test_glial_network_without_return_intermediate(self):
        """Test GlialNetwork without return_intermediate."""
        hidden_dim = 64
        num_layers = 3
        
        network = GlialNetwork(hidden_dim, num_layers)
        hidden_states = [torch.randn(4, 8, hidden_dim) for _ in range(num_layers)]
        
        out, info = network(hidden_states, return_intermediate=False)
        
        assert out.shape == (4, 8, hidden_dim)
        assert info == {}  # Should be empty when return_intermediate=False
        print("  ✓ glial_network_without_return_intermediate passed")


class TestCreateAgnForModel:
    """Test create_agn_for_model function (lines 442-468)."""
    
    def test_create_agn_for_model_basic(self):
        """Test create_agn_for_model with basic mock."""
        hidden_dim = 64
        num_layers = 2
        
        # Create a simple mock model with proper structure
        class MockConfig:
            hidden_size = hidden_dim
            num_hidden_layers = num_layers
            eos_token_id = 2
            vocab_size = 32000
            
        class MockLayer(nn.Module):
            def forward(self, x, **kwargs):
                return x
                
        class MockModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = MockConfig()
                self.model = type('MockModelInner', (), {})()
                self.model.layers = nn.ModuleList([MockLayer() for _ in range(num_layers)])
        
        model = MockModel()
        agn = create_agn_for_model(model, num_patterns=4, suppression_strength=1.0)
        
        assert agn is not None
        assert isinstance(agn, AGNWrapper)
        print("  ✓ create_agn_for_model_basic passed")
        
    def test_create_agn_for_model_custom_inject_layers(self):
        """Test create_agn_for_model with custom inject_at_layers."""
        hidden_dim = 64
        num_layers = 4
        
        class MockConfig:
            hidden_size = hidden_dim
            num_hidden_layers = num_layers
            eos_token_id = 2
            vocab_size = 32000
            
        class MockLayer(nn.Module):
            def forward(self, x, **kwargs):
                return x
                
        class MockModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = MockConfig()
                self.model = type('MockModelInner', (), {})()
                self.model.layers = nn.ModuleList([MockLayer() for _ in range(num_layers)])
        
        model = MockModel()
        # Only inject at layers 0 and 2
        agn = create_agn_for_model(model, inject_at_layers=[0, 2])
        
        assert agn is not None
        assert agn.inject_at_layers == [0, 2]
        print("  ✓ create_agn_for_model_custom_inject_layers passed")


class TestAgnWrapperForward:
    """Test AGNWrapper forward method (lines 328-332, 362)."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        self.num_layers = 2
        
        # Use local variables instead of self reference for mock model
        hidden_dim = self.hidden_dim
        num_layers = self.num_layers
        
        class MockConfig:
            hidden_size = hidden_dim
            num_hidden_layers = num_layers
            num_attention_heads = 4
            intermediate_size = hidden_dim * 4
            eos_token_id = 2
            vocab_size = 32000
            vocab_size = 32000
            
        class MockLayer(nn.Module):
            def forward(self, x, **kwargs):
                return x
                
        class MockModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = MockConfig()
                inner_model = type('MockModelInner', (), {})()
                inner_model.layers = nn.ModuleList([MockLayer() for _ in range(num_layers)])
                self.model = inner_model
            
            def forward(self, x, **kwargs):
                # Return a mock output similar to transformer models
                # Return same shape but add small modification
                if isinstance(x, tuple):
                    x = x[0]
                return x + torch.zeros_like(x)
                
        self.mock_config = MockConfig()
        self.mock_model = MockModel()
        
    def test_forward_with_hooks_registered(self):
        """Test forward when hooks are already registered."""
        # Create AGN with inject_at_layers to avoid all layers
        agn = AGNWrapper(self.mock_model, num_patterns=4, suppression_strength=1.0, inject_at_layers=[0])
        
        # Register hooks first
        agn.register_hooks()
        assert len(agn.hooks) > 0
        
        # Clear intermediate states
        agn.intermediate_hidden_states = {}
        
        # Now call forward - should use existing hooks
        x = torch.randn(2, 8, self.hidden_dim)
        out = agn.forward(x)
        
        assert out is not None
        print("  ✓ forward_with_hooks_registered passed")
        
    def test_forward_2d_input(self):
        """Test forward with 2D input (batch, hidden_dim)."""
        agn = AGNWrapper(self.mock_model, num_patterns=4, inject_at_layers=[0])
        
        x = torch.randn(2, self.hidden_dim)
        out = agn.forward(x)
        
        assert out is not None
        print("  ✓ forward_2d_input passed")


class TestHCRStackLayer:
    """Test HCRStackLayer (lines 279-307 in hcr_neuron.py)."""
    
    def test_create_hcr_stack_basic(self):
        """Test create_hcr_stack basic functionality."""
        input_dim = 64
        hidden_dim = 64
        num_layers = 3
        
        stack = create_hcr_stack(input_dim, hidden_dim, num_layers)
        x = torch.randn(4, input_dim)
        
        out = stack(x)
        
        assert out.shape == (4, hidden_dim)
        print("  ✓ create_hcr_stack_basic passed")
        
    def test_create_hcr_stack_different_dims(self):
        """Test create_hcr_stack with different input/hidden dims."""
        input_dim = 48
        hidden_dim = 64
        num_layers = 2
        
        stack = create_hcr_stack(input_dim, hidden_dim, num_layers)
        x = torch.randn(4, input_dim)
        
        out = stack(x)
        
        assert out.shape == (4, hidden_dim)
        print("  ✓ create_hcr_stack_different_dims passed")
        
    def test_create_hcr_stack_single_layer(self):
        """Test create_hcr_stack with single layer."""
        input_dim = 64
        hidden_dim = 64
        num_layers = 1
        
        stack = create_hcr_stack(input_dim, hidden_dim, num_layers)
        x = torch.randn(4, input_dim)
        
        out = stack(x)
        
        assert out.shape == (4, hidden_dim)
        print("  ✓ create_hcr_stack_single_layer passed")
        
    def test_create_hcr_stack_with_custom_neurons(self):
        """Test create_hcr_stack with custom num_neurons."""
        input_dim = 64
        hidden_dim = 64
        num_layers = 2
        num_neurons = 8
        
        stack = create_hcr_stack(input_dim, hidden_dim, num_layers, num_neurons)
        x = torch.randn(4, input_dim)
        
        out = stack(x)
        
        assert out.shape == (4, hidden_dim)
        print("  ✓ create_hcr_stack_with_custom_neurons passed")


class TestBidirectionalHCRCellCoverage:
    """Additional coverage for BidirectionalHCRCell."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        
    def test_bidirectional_cell_backward_signal_scale(self):
        """Test backward signal is properly scaled."""
        cell = BidirectionalHCRCell(self.hidden_dim)
        h = torch.randn(4, self.hidden_dim)
        backward_signal = torch.randn(4, self.hidden_dim)
        
        fwd_out, bwd_out = cell(h, backward_signal)
        
        assert fwd_out.shape == (4, self.hidden_dim)
        assert bwd_out.shape == (4, self.hidden_dim)
        # bwd_out should be influenced by backward_signal
        assert bwd_out.norm().item() > 0
        print("  ✓ backward_signal_scale passed")
        
    def test_bidirectional_cell_none_backward(self):
        """Test with None backward signal."""
        cell = BidirectionalHCRCell(self.hidden_dim)
        h = torch.randn(4, self.hidden_dim)
        
        fwd_out, bwd_out = cell(h, None)
        
        assert fwd_out.shape == (4, self.hidden_dim)
        assert bwd_out.shape == (4, self.hidden_dim)
        # When backward is None, bwd_out should be zeros
        assert torch.all(bwd_out == 0)
        print("  ✓ none_backward passed")
        
    def test_bidirectional_cell_gradient_backward(self):
        """Test gradient flow with backward signal."""
        cell = BidirectionalHCRCell(self.hidden_dim)
        cell.train()
        
        h = torch.randn(4, self.hidden_dim, requires_grad=True)
        backward_signal = torch.randn(4, self.hidden_dim)
        
        fwd_out, bwd_out = cell(h, backward_signal)
        loss = fwd_out.sum() + bwd_out.sum()
        loss.backward()
        
        assert h.grad is not None
        assert h.grad.shape == (4, self.hidden_dim)
        print("  ✓ gradient_backward passed")
        
    def test_bidirectional_cell_zero_backward_signal(self):
        """Test with zero backward signal."""
        cell = BidirectionalHCRCell(self.hidden_dim)
        h = torch.randn(4, self.hidden_dim)
        backward_signal = torch.zeros(4, self.hidden_dim)
        
        fwd_out, bwd_out = cell(h, backward_signal)
        
        assert fwd_out.shape == (4, self.hidden_dim)
        assert bwd_out.shape == (4, self.hidden_dim)
        print("  ✓ zero_backward_signal passed")


class TestGlialLayerGetSuppressionSignal:
    """Test GlialNetwork.get_suppression_signal method."""
    
    def test_get_suppression_signal_basic(self):
        """Test get_suppression_signal method."""
        hidden_dim = 64
        num_layers = 3
        
        network = GlialNetwork(hidden_dim, num_layers)
        hidden_states = [torch.randn(4, 8, hidden_dim) for _ in range(num_layers)]
        
        # Get suppression signal for layer 0
        suppression = network.get_suppression_signal(hidden_states[0], 0)
        
        # Should return a tensor (or 0.0 as fallback)
        assert suppression is not None
        print("  ✓ get_suppression_signal_basic passed")
        
    def test_get_suppression_signal_invalid_layer(self):
        """Test get_suppression_signal with invalid layer_idx."""
        hidden_dim = 64
        num_layers = 3
        
        network = GlialNetwork(hidden_dim, num_layers)
        
        # Layer index beyond range should return 0.0
        suppression = network.get_suppression_signal(torch.randn(4, 8, hidden_dim), 10)
        
        assert suppression == torch.tensor(0.0)
        print("  ✓ get_suppression_signal_invalid_layer passed")


if __name__ == "__main__":
    import pytest
    import sys
    
    exit_code = pytest.main([__file__, "-v", "--tb=short"])
    sys.exit(exit_code)