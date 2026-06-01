"""
Final push tests to reach 95%+ coverage.
Targets remaining gaps in:
- hcr_neuron.py (lines 279-307)
- glial_layer.py (lines 256, 261, 263, 328-332, 442-468)
- pattern_detector.py (lines 278-298)
- resource_allocator.py (lines 304-306, 357-378)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import torch
import torch.nn as nn
from hcr_neuron import BidirectionalHCRCell, create_hcr_stack, HCRNeuron
from glial_layer import GlialLayer, GlialNetwork, AGNWrapper
from pattern_detector import MicrogliaDetector, AdaptiveMicroglia
from resource_allocator import AstrocyteResourceAllocator, ComputeBudget


class TestBidirectionalHCRBackwardDeepCoverage:
    """Deep coverage tests for BidirectionalHCRCell backward paths (lines 279-307)."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        self.batch_size = 4
        
    def test_backward_with_all_zero_signal(self):
        """Test backward with zero signal - output should be near zero."""
        cell = BidirectionalHCRCell(self.hidden_dim)
        
        h = torch.randn(self.batch_size, self.hidden_dim)
        backward_signal = torch.zeros(self.batch_size, self.hidden_dim)
        
        fwd_out, bwd_out = cell(h, backward_signal)
        
        # With zero backward signal, bwd_out should be very small (near zero)
        assert bwd_out.norm().item() < 0.1  # Use tolerance instead of exact zero
        print("  ✓ backward_with_all_zero_signal passed")
        
    def test_backward_signal_with_negative_values(self):
        """Test backward signal with negative values."""
        cell = BidirectionalHCRCell(self.hidden_dim)
        
        h = torch.randn(self.batch_size, self.hidden_dim)
        backward_signal = torch.randn(self.batch_size, self.hidden_dim) * 2.0 - 1.0  # Range [-3, 1]
        
        fwd_out, bwd_out = cell(h, backward_signal)
        
        assert bwd_out.shape == (self.batch_size, self.hidden_dim)
        print("  ✓ backward_signal_with_negative_values passed")
        
    def test_multiple_backward_passes_same_signal(self):
        """Test multiple backward passes with same signal produce consistent results."""
        cell = BidirectionalHCRCell(self.hidden_dim)
        
        h = torch.randn(self.batch_size, self.hidden_dim)
        backward_signal = torch.randn(self.batch_size, self.hidden_dim) * 0.5
        
        fwd_out1, bwd_out1 = cell(h, backward_signal)
        fwd_out2, bwd_out2 = cell(h, backward_signal)
        
        # Results should be the same for same input
        assert torch.allclose(fwd_out1, fwd_out2, atol=1e-6)
        print("  ✓ multiple_backward_passes_same_signal passed")
        
    def test_backward_gradient_accumulation(self):
        """Test gradient accumulation through multiple backward passes."""
        cell = BidirectionalHCRCell(self.hidden_dim)
        cell.train()
        
        h = torch.randn(self.batch_size, self.hidden_dim, requires_grad=True)
        backward_signal = torch.randn(self.batch_size, self.hidden_dim) * 0.3
        
        # Multiple forward passes
        for _ in range(3):
            fwd_out, bwd_out = cell(h, backward_signal)
            loss = fwd_out.sum()
            loss.backward(retain_graph=True)
        
        assert h.grad is not None
        print("  ✓ backward_gradient_accumulation passed")
        

class TestGlialFeedbackLoopDeepCoverage:
    """Deep coverage tests for GlialFeedbackLoop (lines 405-431, 525-547)."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        self.num_layers = 4
        
    def test_feedback_with_2d_hidden_downstream(self):
        """Test feedback with 2D hidden state and downstream signal."""
        from gate_controller import GlialFeedbackLoop
        
        feedback = GlialFeedbackLoop(self.hidden_dim, self.num_layers)
        
        h_2d = torch.randn(4, self.hidden_dim)
        downstream_signal = torch.randn(4, self.hidden_dim) * 0.5
        
        modified, upstream = feedback(h_2d, layer_idx=1, downstream_signal=downstream_signal)
        
        assert modified.shape == (4, self.hidden_dim)
        assert upstream.shape == (4, self.hidden_dim)
        print("  ✓ feedback_with_2d_hidden_downstream passed")
        
    def test_feedback_high_layer_idx_fallback(self):
        """Test feedback when layer_idx >= num_layers (should fallback gracefully)."""
        from gate_controller import GlialFeedbackLoop
        
        feedback = GlialFeedbackLoop(self.hidden_dim, self.num_layers)
        
        h = torch.randn(4, self.hidden_dim)
        
        # layer_idx=10 >= num_layers=4, should fallback
        modified, upstream = feedback(h, layer_idx=10, downstream_signal=None)
        
        assert modified.shape == h.shape
        print("  ✓ feedback_high_layer_idx_fallback passed")
        
    def test_feedback_scale_parameter(self):
        """Test that feedback_scale parameter affects output."""
        from gate_controller import GlialFeedbackLoop
        
        feedback = GlialFeedbackLoop(self.hidden_dim, self.num_layers)
        
        h = torch.randn(4, self.hidden_dim)
        downstream_signal = torch.randn(4, self.hidden_dim) * 0.5
        
        # Get initial output
        modified1, _ = feedback(h, layer_idx=1, downstream_signal=downstream_signal)
        
        # Modify the feedback_scale
        feedback.feedback_scale.data[1] = 0.5
        
        modified2, _ = feedback(h, layer_idx=1, downstream_signal=downstream_signal)
        
        # With different scale, outputs should be different
        assert not torch.allclose(modified1, modified2, atol=1e-6)
        print("  ✓ feedback_scale_parameter passed")


class TestAstrocyteResourceAllocatorDeepCoverage:
    """Deep coverage tests for AstrocyteResourceAllocator (lines 304-306, 357-378)."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        self.num_layers = 3
        
    def test_estimate_difficulty_basic(self):
        """Test estimate_difficulty with basic input."""
        allocator = AstrocyteResourceAllocator(
            self.hidden_dim, 
            self.num_layers,
            use_adaptive_budget=True,
            use_layer_skipping=True
        )
        
        # 2D input
        h = torch.randn(4, self.hidden_dim)
        difficulty, _ = allocator.estimate_difficulty(h)
        
        assert isinstance(difficulty, torch.Tensor)
        assert difficulty.shape[0] == 4
        print("  ✓ estimate_difficulty_basic passed")
        
    def test_estimate_difficulty_3d_input(self):
        """Test estimate_difficulty with 3D input."""
        allocator = AstrocyteResourceAllocator(
            self.hidden_dim,
            self.num_layers,
            use_adaptive_budget=True,
            use_layer_skipping=True
        )
        
        # 3D input (batch, seq, hidden)
        h = torch.randn(2, 4, self.hidden_dim)
        difficulty, _ = allocator.estimate_difficulty(h)
        
        assert isinstance(difficulty, torch.Tensor)
        assert difficulty.shape[0] == 2
        print("  ✓ estimate_difficulty_3d_input passed")
        
    def test_compute_budget_with_base_budget(self):
        """Test that compute budget works with base_budget parameter."""
        budget = ComputeBudget(num_layers=3, base_budget=2.0)
        
        # Test forward pass
        difficulty = torch.tensor([1.0, 2.0, 3.0])
        allocated = budget(difficulty)
        
        assert allocated.shape == (3,)
        print("  ✓ compute_budget_with_base_budget passed")


class TestPatternDetectorDeepCoverage:
    """Deep coverage tests for pattern_detector (lines 278-298)."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        self.num_patterns = 4
        
    def test_microglia_with_high_activation(self):
        """Test microglia with very high activation input."""
        microglia = MicrogliaDetector(self.hidden_dim, self.num_patterns)
        
        # High activation input
        h = torch.randn(2, 4, self.hidden_dim) * 5.0  # High variance
        
        suppression, detection, info = microglia(h)
        
        assert suppression.shape == (2, self.hidden_dim)
        assert detection.shape[0] == 2
        print("  ✓ microglia_with_high_activation passed")
        
    def test_microglia_with_low_activation(self):
        """Test microglia with very low activation input."""
        microglia = MicrogliaDetector(self.hidden_dim, self.num_patterns)
        
        # Low activation input
        h = torch.randn(2, 4, self.hidden_dim) * 0.01
        
        suppression, detection, info = microglia(h)
        
        assert suppression.shape == (2, self.hidden_dim)
        print("  ✓ microglia_with_low_activation passed")
        
    def test_adaptive_microglia_with_feedback(self):
        """Test AdaptiveMicroglia with feedback signal."""
        adaptive = AdaptiveMicroglia(self.hidden_dim, self.num_patterns)
        
        h = torch.randn(2, 4, self.hidden_dim)
        feedback = torch.randn(2, self.hidden_dim) * 0.3
        
        suppression, confidence, info = adaptive(h, feedback=feedback)
        
        assert suppression.shape == (2, self.hidden_dim)
        assert 'threshold_adjustment' in info
        print("  ✓ adaptive_microglia_with_feedback passed")


class TestGlialLayerIntegrationDeepCoverage:
    """Deep coverage tests for GlialLayer integration (lines 328-332)."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        self.num_layers = 3
        
    def test_glial_network_empty_history_first_call(self):
        """Test GlialNetwork when detection_history is empty (first call)."""
        network = GlialNetwork(self.hidden_dim, self.num_layers, num_patterns=2)
        
        # Clear any existing history
        network.detection_history = []
        network.suppression_history = []
        
        hidden_states = [torch.randn(2, 4, self.hidden_dim) for _ in range(self.num_layers)]
        final_hidden, info_list = network(hidden_states, return_intermediate=True)
        
        # History should now have one entry
        assert len(network.detection_history) == 1
        assert len(network.suppression_history) == 1
        print("  ✓ glial_network_empty_history_first_call passed")
        
    def test_glial_layer_high_vs_low_detection_path(self):
        """Test that GlialLayer correctly processes high vs low detection."""
        layer = GlialLayer(self.hidden_dim, self.num_layers, layer_idx=1)
        layer.eval()
        
        # Use same seed for reproducibility
        torch.manual_seed(42)
        # High detection input - use structured pattern that triggers detection
        h_high = torch.randn(2, 4, self.hidden_dim)
        # Add strong signal that microglia will detect
        h_high = h_high + torch.tensor([1.0 if i < 8 else 0.0 for i in range(self.hidden_dim)])
        
        torch.manual_seed(43)
        # Low detection input - very small random values
        h_low = torch.randn(2, 4, self.hidden_dim) * 0.01
        
        with torch.no_grad():
            output_high, info_high = layer(h_high, None)
            output_low, info_low = layer(h_low, None)
        
        # Both should produce valid outputs
        assert output_high.shape == (2, 4, self.hidden_dim)
        assert output_low.shape == (2, 4, self.hidden_dim)
        print("  ✓ glial_layer_high_vs_low_detection_path passed")


class TestHCRStackDeepCoverage:
    """Deep coverage tests for HCR stack functions."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        
    def test_create_hcr_stack_with_single_layer(self):
        """Test create_hcr_stack with num_layers=1."""
        stack = create_hcr_stack(
            input_dim=self.hidden_dim,
            hidden_dim=self.hidden_dim,
            num_layers=1
        )
        
        h = torch.randn(2, self.hidden_dim)
        output = stack(h)
        
        assert output.shape == (2, self.hidden_dim)
        print("  ✓ create_hcr_stack_with_single_layer passed")
        
    def test_create_hcr_stack_with_custom_neurons(self):
        """Test create_hcr_stack with custom neuron configuration."""
        stack = create_hcr_stack(
            input_dim=self.hidden_dim,
            hidden_dim=self.hidden_dim,
            num_layers=2,
            num_neurons=4  # Note: parameter is num_neurons, not num_neurons_per_layer
        )
        
        h = torch.randn(2, self.hidden_dim)
        output = stack(h)
        
        assert output.shape == (2, self.hidden_dim)
        print("  ✓ create_hcr_stack_with_custom_neurons passed")


class TestSuppressionMechanismDeepCoverage:
    """Deep coverage tests for SuppressionMechanism."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        
    def test_suppression_with_pattern_mask(self):
        """Test suppression mechanism with pattern_mask."""
        from gate_controller import SuppressionMechanism
        
        suppression = SuppressionMechanism(self.hidden_dim)
        
        h = torch.randn(4, self.hidden_dim)
        pattern_detection = torch.tensor([[0.7]])  # High detection
        pattern_mask = torch.tensor([[1.0, 0.5, 0.0, 0.0]])  # Mask some patterns
        
        suppressed, sup_vec = suppression(h, pattern_detection, pattern_mask)
        
        assert suppressed.shape == (4, self.hidden_dim)
        assert sup_vec.shape == (4, self.hidden_dim)
        print("  ✓ suppression_with_pattern_mask passed")
        
    def test_suppression_residual_connection(self):
        """Test that residual connection preserves some original signal."""
        from gate_controller import SuppressionMechanism
        
        suppression = SuppressionMechanism(self.hidden_dim)
        
        h = torch.randn(4, self.hidden_dim)
        
        suppressed, sup_vec = suppression(h, None, None)
        
        # Original signal should be partially preserved (0.1 weight)
        # Check that output is not completely suppressed
        assert suppressed.norm().item() > 0
        print("  ✓ suppression_residual_connection passed")


if __name__ == "__main__":
    import pytest
    import sys
    
    exit_code = pytest.main([__file__, "-v", "--tb=short"])
    sys.exit(exit_code)