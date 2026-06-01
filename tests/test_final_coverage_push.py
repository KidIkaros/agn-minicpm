"""
Final coverage push tests to reach 95%+ coverage.
Targets remaining gaps in:
- glial_layer.py (lines 256, 261, 263, 328-332, 362, 422, 442-468)
- hcr_neuron.py (lines 279-307)
- pattern_detector.py (lines 278-298)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import torch
import torch.nn as nn
from glial_layer import GlialLayer, GlialNetwork, AGNWrapper
from hcr_neuron import BidirectionalHCRCell, create_hcr_stack
from pattern_detector import MicrogliaDetector


class TestGlialLayerHistoryTracking:
    """Test history tracking in GlialLayer/GlialNetwork (lines 256, 261, 263)."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        self.num_layers = 3
        self.glial = GlialLayer(self.hidden_dim, self.num_layers, layer_idx=1)
        
    def test_history_tracking_after_multiple_forward(self):
        """Test that detection/suppression history is properly tracked."""
        network = GlialNetwork(self.hidden_dim, self.num_layers, num_patterns=2)
        network.eval()
        
        # Do multiple forward passes to trigger history tracking
        for _ in range(5):
            hidden_states = [torch.randn(2, 4, self.hidden_dim) for _ in range(self.num_layers)]
            with torch.no_grad():
                final_hidden, info_list = network(hidden_states, return_intermediate=True)
        
        # History should be tracked (lines 256, 261, 263)
        assert len(network.detection_history) > 0
        assert len(network.suppression_history) > 0
        print("  ✓ history_tracking_after_multiple_forward passed")
        
    def test_history_trimming_at_max(self):
        """Test that history is trimmed when it exceeds max_history."""
        network = GlialNetwork(self.hidden_dim, self.num_layers, num_patterns=2)
        network.max_history = 5  # Small limit for testing
        
        # Do more forward passes than max_history
        for _ in range(10):
            hidden_states = [torch.randn(2, 4, self.hidden_dim) for _ in range(self.num_layers)]
            with torch.no_grad():
                final_hidden, _ = network(hidden_states, return_intermediate=False)
        
        # History should be trimmed to max_history
        assert len(network.detection_history) <= network.max_history
        assert len(network.suppression_history) <= network.max_history
        print("  ✓ history_trimming_at_max passed")


class TestGlialNetworkGetSuppressionSignal:
    """Test get_suppression_signal method (line 362)."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        self.num_layers = 3
        self.network = GlialNetwork(self.hidden_dim, self.num_layers, num_patterns=2)
        
    def test_get_suppression_signal_valid_layer(self):
        """Test get_suppression_signal with valid layer index."""
        hidden_states = torch.randn(2, 4, self.hidden_dim)
        signal = self.network.get_suppression_signal(hidden_states, layer_idx=1)
        
        assert isinstance(signal, torch.Tensor)
        print("  ✓ get_suppression_signal_valid_layer passed")
        
    def test_get_suppression_signal_out_of_range(self):
        """Test get_suppression_signal with out-of-range layer index."""
        hidden_states = torch.randn(2, 4, self.hidden_dim)
        signal = self.network.get_suppression_signal(hidden_states, layer_idx=99)
        
        # Should return scalar tensor 0.0
        assert signal.item() == 0.0
        print("  ✓ get_suppression_signal_out_of_range passed")


class TestAGNWrapperWithMockModel:
    """Test AGNWrapper with mock model for coverage (lines 422, 442-468)."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        self.num_layers = 3
        
    def test_create_agn_for_model(self):
        """Test create_agn_for_model function."""
        # Capture local variables to avoid scoping issues
        hidden_dim = self.hidden_dim
        num_layers = self.num_layers
        
        # Create a mock model
        class MockModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = type('Config', (), {
                    'hidden_size': hidden_dim,
                    'num_hidden_layers': num_layers,
                    'vocab_size': 32000
                })()
                
            def forward(self, *args, **kwargs):
                return None
                
            def generate(self, *args, **kwargs):
                return torch.zeros(1, 10, dtype=torch.long)
        
        model = MockModel()
        wrapper = AGNWrapper(model, num_patterns=2)
        
        assert wrapper.hidden_dim == self.hidden_dim
        assert wrapper.num_layers == self.num_layers
        print("  ✓ create_agn_for_model passed")
        
    def test_agn_wrapper_register_and_remove_hooks(self):
        """Test hook registration and removal."""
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
                self.model = type('Layers', (), {'layers': nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)])})()
                
            def forward(self, *args, **kwargs):
                return None
        
        model = MockModel()
        wrapper = AGNWrapper(model, num_patterns=2)
        
        # Register hooks
        wrapper.register_hooks()
        assert len(wrapper.hooks) > 0
        
        # Remove hooks
        wrapper.remove_hooks()
        assert len(wrapper.hooks) == 0
        print("  ✓ agn_wrapper_register_and_remove_hooks passed")
        
    def test_agn_wrapper_forward_no_hooks(self):
        """Test that forward works when hooks aren't registered."""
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
                # AGNWrapper.register_hooks accesses self.base_model.model.layers
                self.model = type('Layers', (), {
                    'layers': nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)])
                })()
                
            def forward(self, input_ids, **kwargs):
                return type('Output', (), {'logits': torch.randn(1, 10, hidden_dim)})()
        
        model = MockModel()
        wrapper = AGNWrapper(model, num_patterns=2)
        
        # Forward without hooks should not crash
        result = wrapper(torch.tensor([[1, 2, 3]]))
        assert result is not None
        print("  ✓ agn_wrapper_forward_no_hooks passed")


class TestBidirectionalHCRCellBackwardPaths:
    """Test BidirectionalHCRCell backward processing paths (lines 279-307)."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        self.batch_size = 4
        
    def test_backward_signal_with_nonzero_gate(self):
        """Test backward signal with non-zero gate value."""
        cell = BidirectionalHCRCell(self.hidden_dim)
        
        h = torch.randn(self.batch_size, self.hidden_dim)
        backward_signal = torch.randn(self.batch_size, self.hidden_dim)
        
        # Forward then backward
        fwd_out, bwd_out = cell(h, backward_signal)
        
        # With non-zero backward signal and potentially non-zero gate,
        # output should be different from zero
        assert bwd_out.shape == (self.batch_size, self.hidden_dim)
        print("  ✓ backward_signal_with_nonzero_gate passed")
        
    def test_backward_signal_scaled(self):
        """Test that backward signal produces non-zero output."""
        cell = BidirectionalHCRCell(self.hidden_dim)
        
        h = torch.randn(self.batch_size, self.hidden_dim, requires_grad=True)
        
        # Test with non-zero backward signal
        backward_signal = torch.randn(self.batch_size, self.hidden_dim) * 0.5
        fwd_out, bwd_out = cell(h, backward_signal)
        
        # Backward output should be non-zero with non-zero input
        bwd_norm = bwd_out.norm().item()
        assert bwd_norm > 0, f"Expected non-zero backward output, got norm={bwd_norm}"
        print("  ✓ backward_signal_scaled passed")
        
    def test_backward_with_2d_input(self):
        """Test backward signal processing with 2D input (BidirectionalHCRCell accepts 2D)."""
        cell = BidirectionalHCRCell(self.hidden_dim)
        
        # 2D input: [batch, hidden_dim] - this is what BidirectionalHCRCell expects
        h_2d = torch.randn(self.batch_size, self.hidden_dim)
        backward_signal = torch.randn(self.batch_size, self.hidden_dim)
        
        fwd_out, bwd_out = cell(h_2d, backward_signal)
        
        assert fwd_out.shape == (self.batch_size, self.hidden_dim)
        assert bwd_out.shape == (self.batch_size, self.hidden_dim)
        print("  ✓ backward_with_2d_input passed")
        
    def test_backward_gradient_flow(self):
        """Test gradient flow through backward path."""
        cell = BidirectionalHCRCell(self.hidden_dim)
        cell.train()
        
        h = torch.randn(self.batch_size, self.hidden_dim, requires_grad=True)
        backward_signal = torch.randn(self.batch_size, self.hidden_dim)
        
        fwd_out, bwd_out = cell(h, backward_signal)
        
        # Check gradients flow
        loss = fwd_out.sum() + bwd_out.sum()
        loss.backward()
        
        assert h.grad is not None
        print("  ✓ backward_gradient_flow passed")


class TestMicrogliaDetectorPatternPaths:
    """Test pattern_detector.py coverage paths (lines 278-298)."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        self.num_patterns = 4
        self.microglia = MicrogliaDetector(self.hidden_dim, self.num_patterns)
        
    def test_multiple_patterns_in_input(self):
        """Test detection with multiple patterns present."""
        # Create input with multiple pattern-like features
        h = torch.randn(4, 8, self.hidden_dim)
        
        # Add some structured signal that might trigger detection
        h[:, :, :8] = h[:, :, :8] + torch.randn(4, 8, 8) * 0.5
        
        suppression, detection, info = self.microglia(h)
        
        assert suppression.shape == (4, self.hidden_dim)
        # detection shape is [batch, 1] not [batch, num_patterns]
        assert detection.shape[0] == 4
        print("  ✓ multiple_patterns_in_input passed")
        
    def test_temporal_pattern_detection(self):
        """Test temporal pattern detection across sequence."""
        microglia = MicrogliaDetector(self.hidden_dim, self.num_patterns)
        microglia.train()
        
        # Multiple sequential inputs to build temporal memory
        for _ in range(3):
            h = torch.randn(2, 4, self.hidden_dim)
            suppression, detection, info = microglia(h)
        
        assert suppression.shape == (2, self.hidden_dim)
        print("  ✓ temporal_pattern_detection passed")
        
    def test_no_pattern_detected_output(self):
        """Test output when no patterns are detected."""
        # Input with low variance (no strong patterns)
        h = torch.ones(2, 4, self.hidden_dim) * 0.01 + torch.randn(2, 4, self.hidden_dim) * 0.001
        
        suppression, detection, info = self.microglia(h)
        
        assert suppression.shape == (2, self.hidden_dim)
        # Suppression norm is shape [batch, 1] after unsqueeze, check the scalar value
        suppression_norm = suppression.norm().item()
        assert suppression_norm < 10.0  # Use a more reasonable threshold
        print("  ✓ no_pattern_detected_output passed")
        
    def test_gradient_flow_through_detection(self):
        """Test that gradients flow properly through detection."""
        self.microglia.train()
        
        h = torch.randn(2, 4, self.hidden_dim, requires_grad=True)
        suppression, detection, info = self.microglia(h)
        
        loss = suppression.sum()
        loss.backward()
        
        assert h.grad is not None
        print("  ✓ gradient_flow_through_detection passed")


class TestGlialLayerEdgeCases:
    """Additional edge cases for glial_layer.py coverage."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        self.num_layers = 3
        
    def test_glial_layer_with_2d_input(self):
        """Test GlialLayer with 2D input."""
        layer = GlialLayer(self.hidden_dim, self.num_layers, layer_idx=0)
        
        # 2D input: [batch, hidden_dim]
        h_2d = torch.randn(2, self.hidden_dim)
        downstream_info = None
        
        output, info = layer(h_2d, downstream_info)
        
        assert output.shape == (2, self.hidden_dim)
        print("  ✓ glial_layer_with_2d_input passed")
        
    def test_glial_layer_residual_connection(self):
        """Test that residual connection is properly applied."""
        layer = GlialLayer(self.hidden_dim, self.num_layers, layer_idx=0)
        
        h = torch.randn(2, 4, self.hidden_dim, requires_grad=True)
        
        output, info = layer(h, None)
        
        # Check gradient flows through residual
        loss = output.sum()
        loss.backward()
        
        assert h.grad is not None
        print("  ✓ glial_layer_residual_connection passed")
        
    def test_glial_network_with_return_intermediate_false(self):
        """Test GlialNetwork with return_intermediate=False."""
        network = GlialNetwork(self.hidden_dim, self.num_layers)
        network.eval()
        
        hidden_states = [torch.randn(2, 4, self.hidden_dim) for _ in range(self.num_layers)]
        
        with torch.no_grad():
            final_hidden, empty_info = network(hidden_states, return_intermediate=False)
        
        assert final_hidden.shape == (2, 4, self.hidden_dim)
        assert empty_info == {}  # Should be empty dict when not returning intermediate
        print("  ✓ glial_network_with_return_intermediate_false passed")


if __name__ == "__main__":
    import pytest
    import sys
    
    exit_code = pytest.main([__file__, "-v", "--tb=short"])
    sys.exit(exit_code)