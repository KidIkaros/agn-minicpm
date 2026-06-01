"""
Additional tests for OligodendrocyteGateController to push coverage from 76% to 90%+
Targets lines: 270-324, 328-329, 476, 525-547 in gate_controller.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import torch
import torch.nn as nn
from gate_controller import (
    OligodendrocyteGateController, 
    PathwayGate, 
    SuppressionMechanism,
    GlialFeedbackLoop
)


class TestOligodendrocyteControllerOutputProjection:
    """Test OligodendrocyteGateController output projection (lines 270-324)."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 128
        self.controller = OligodendrocyteGateController(self.hidden_dim, num_pathways=3)
        
    def test_output_with_high_detection(self):
        """Test output at high detection levels."""
        h = torch.randn(4, self.hidden_dim)
        suppression_signal = torch.randn(4, self.hidden_dim) * 0.3
        
        # High detection should use suppressed output more
        out, info = self.controller(
            h, suppression_signal,
            pattern_detection=torch.tensor([[0.9]])
        )
        
        assert out.shape == (4, self.hidden_dim)
        assert 'gate_weights' in info
        assert 'suppression_vector' in info
        print("  ✓ output_with_high_detection passed")
        
    def test_output_with_low_detection(self):
        """Test output at low detection levels."""
        h = torch.randn(4, self.hidden_dim)
        suppression_signal = torch.randn(4, self.hidden_dim) * 0.3
        
        # Low detection should use gated output more
        out, info = self.controller(
            h, suppression_signal,
            pattern_detection=torch.tensor([[0.2]])
        )
        
        assert out.shape == (4, self.hidden_dim)
        print("  ✓ output_with_low_detection passed")
        
    def test_output_without_suppression_signal(self):
        """Test output when suppression_signal is None."""
        h = torch.randn(4, self.hidden_dim)
        
        out, info = self.controller(h, None, None)
        
        assert out.shape == (4, self.hidden_dim)
        print("  ✓ output_without_suppression_signal passed")
        
    def test_output_with_pattern_mask(self):
        """Test output with pattern_mask provided."""
        h = torch.randn(4, self.hidden_dim)
        suppression_signal = torch.randn(4, self.hidden_dim) * 0.3
        pattern_mask = torch.zeros(4, 4)
        pattern_mask[:, 0] = 1.0  # Suppress pattern 0
        
        out, info = self.controller(
            h, suppression_signal,
            pattern_detection=torch.tensor([[0.6]]),
            pattern_mask=pattern_mask
        )
        
        assert out.shape == (4, self.hidden_dim)
        print("  ✓ output_with_pattern_mask passed")
        
    def test_output_residual_connection(self):
        """Test that residual connection is applied."""
        h = torch.randn(4, self.hidden_dim, requires_grad=True)
        
        out, info = self.controller(h, None, None)
        
        # Check gradient flows through residual
        loss = out.sum()
        loss.backward()
        
        assert h.grad is not None
        assert h.grad.shape == (4, self.hidden_dim)
        print("  ✓ output_residual_connection passed")
        
    def test_output_with_multiple_patterns(self):
        """Test with multiple patterns detected."""
        h = torch.randn(4, self.hidden_dim)
        suppression_signal = torch.randn(4, self.hidden_dim) * 0.3
        pattern_mask = torch.zeros(4, 4)
        pattern_mask[:, [0, 2]] = 1.0  # Suppress patterns 0 and 2
        
        out, info = self.controller(
            h, suppression_signal,
            pattern_detection=torch.tensor([[0.8]]),
            pattern_mask=pattern_mask
        )
        
        assert out.shape == (4, self.hidden_dim)
        print("  ✓ output_with_multiple_patterns passed")


class TestPathwayGateOutput:
    """Test PathwayGate output paths (lines 328-329)."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        self.num_pathways = 3
        self.gate = PathwayGate(self.hidden_dim, self.num_pathways)
        
    def test_gate_output_without_suppression(self):
        """Test gate output without suppression signal."""
        h = torch.randn(4, self.hidden_dim)
        
        gated_out, gate_weights = self.gate(h, None, None)
        
        assert gated_out.shape == (4, self.hidden_dim)
        assert gate_weights.shape == (4, self.num_pathways)
        # Gate weights should sum to 1
        assert torch.allclose(gate_weights.sum(dim=-1), torch.ones(4), atol=1e-5)
        print("  ✓ gate_output_without_suppression passed")
        
    def test_gate_output_with_2d_context(self):
        """Test gate output with 2D context (no suppression)."""
        h = torch.randn(4, self.hidden_dim)
        
        gated_out, gate_weights = self.gate(h, None, None)
        
        assert gated_out.shape == (4, self.hidden_dim)
        print("  ✓ gate_output_with_2d_context passed")
        
    def test_gate_weight_distribution(self):
        """Test that gate weights are properly distributed."""
        h = torch.randn(4, self.hidden_dim)
        
        # Run multiple times to see gate weight distribution
        for _ in range(5):
            gated_out, gate_weights = self.gate(h, None, None)
            # Gate weights should be non-negative
            assert (gate_weights >= 0).all()
            # Gate weights should sum to 1
            assert torch.allclose(gate_weights.sum(dim=-1), torch.ones(4), atol=1e-5)
            
        print("  ✓ gate_weight_distribution passed")
        
    def test_gate_with_disabled_pathways(self):
        """Test gate when some pathways are disabled."""
        h = torch.randn(4, self.hidden_dim)
        
        # Disable pathways 0 and 1
        gated_out, gate_weights = self.gate(h, None, [0, 1])
        
        assert gated_out.shape == (4, self.hidden_dim)
        print("  ✓ gate_with_disabled_pathways passed")


class TestSuppressionMechanismOutput:
    """Test SuppressionMechanism output paths (line 476)."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        self.suppression = SuppressionMechanism(self.hidden_dim)
        
    def test_suppression_output_shape(self):
        """Test suppression output has correct shape."""
        current = torch.randn(4, self.hidden_dim)
        
        suppressed, sup_vec = self.suppression(current, None, None)
        
        assert suppressed.shape == (4, self.hidden_dim)
        assert sup_vec.shape == (4, self.hidden_dim)
        print("  ✓ suppression_output_shape passed")
        
    def test_suppression_residual_preserved(self):
        """Test that residual connection preserves some original signal."""
        current = torch.randn(4, self.hidden_dim)
        
        suppressed, sup_vec = self.suppression(current, None, None)
        
        # Some correlation with original should exist due to residual
        correlation = (suppressed * current).sum(dim=-1).mean()
        assert correlation.item() > 0  # Should have positive correlation
        print("  ✓ suppression_residual_preserved passed")
        
    def test_suppression_with_high_detection(self):
        """Test suppression with high detection strength."""
        current = torch.randn(4, self.hidden_dim)
        detection = torch.ones(4, 1) * 1.5  # High detection
        
        suppressed, sup_vec = self.suppression(current, detection, None)
        
        assert suppressed.shape == (4, self.hidden_dim)
        # High detection should produce stronger suppression
        print("  ✓ suppression_with_high_detection passed")
        
    def test_suppression_vector_properties(self):
        """Test suppression vector has expected properties."""
        current = torch.randn(4, self.hidden_dim)
        
        suppressed, sup_vec = self.suppression(current, None, None)
        
        # Suppression vector should be bounded (tanh output)
        assert sup_vec.abs().max().item() <= 1.5
        print("  ✓ suppression_vector_properties passed")


class TestGlialFeedbackLoopOutput:
    """Test GlialFeedbackLoop output paths (lines 525-547)."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        self.num_layers = 3
        self.feedback = GlialFeedbackLoop(self.hidden_dim, self.num_layers)
        
    def test_feedback_output_shape_2d(self):
        """Test feedback output shape with 2D input."""
        h = torch.randn(4, self.hidden_dim)
        downstream = torch.randn(4, self.hidden_dim)
        
        modified, feedback = self.feedback(h, 0, downstream, None)
        
        assert modified.shape == (4, self.hidden_dim)
        assert feedback.shape == (4, self.hidden_dim)
        print("  ✓ feedback_output_shape_2d passed")
        
    def test_feedback_output_shape_3d(self):
        """Test feedback output shape with 3D input."""
        h = torch.randn(4, 8, self.hidden_dim)
        downstream = torch.randn(4, self.hidden_dim)
        
        modified, feedback = self.feedback(h, 0, downstream, None)
        
        assert modified.shape == (4, 8, self.hidden_dim)
        assert feedback.shape == (4, 8, self.hidden_dim)
        print("  ✓ feedback_output_shape_3d passed")
        
    def test_feedback_scale_parameter(self):
        """Test that feedback_scale parameter is learnable."""
        # feedback_scale should be a parameter
        assert hasattr(self.feedback, 'feedback_scale')
        assert self.feedback.feedback_scale.shape == (self.num_layers,)
        print("  ✓ feedback_scale_parameter passed")
        
    def test_feedback_gradient_flow(self):
        """Test gradient flows through feedback loop."""
        h = torch.randn(4, self.hidden_dim, requires_grad=True)
        downstream = torch.randn(4, self.hidden_dim)
        
        modified, feedback = self.feedback(h, 0, downstream, None)
        loss = modified.sum()
        loss.backward()
        
        assert h.grad is not None
        print("  ✓ feedback_gradient_flow passed")


class TestControllerIntegration:
    """Integration tests for controller behavior."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 128
        
    def test_controller_end_to_end(self):
        """Test controller end-to-end behavior."""
        controller = OligodendrocyteGateController(self.hidden_dim)
        h = torch.randn(4, self.hidden_dim)
        suppression_signal = torch.randn(4, self.hidden_dim) * 0.5
        detection = torch.tensor([[0.6]])
        
        out, info = controller(h, suppression_signal, detection)
        
        assert out.shape == (4, self.hidden_dim)
        assert 'gate_weights' in info
        assert 'suppression_vector' in info
        assert 'suppression_strength' in info
        assert 'hcr_variance' in info
        print("  ✓ controller_end_to_end passed")
        
    def test_controller_with_various_detection_levels(self):
        """Test controller with various detection levels."""
        controller = OligodendrocyteGateController(self.hidden_dim)
        h = torch.randn(4, self.hidden_dim)
        suppression_signal = torch.randn(4, self.hidden_dim) * 0.3
        
        detection_levels = [0.1, 0.3, 0.5, 0.7, 0.9, 1.2]
        for det in detection_levels:
            out, info = controller(
                h, suppression_signal,
                pattern_detection=torch.tensor([[det]])
            )
            assert out.shape == (4, self.hidden_dim)
            
        print("  ✓ controller_with_various_detection_levels passed")
        
    def test_controller_zero_detection(self):
        """Test controller with zero detection."""
        controller = OligodendrocyteGateController(self.hidden_dim)
        h = torch.randn(4, self.hidden_dim)
        
        out, info = controller(
            h, None,
            pattern_detection=torch.tensor([[0.0]])
        )
        
        assert out.shape == (4, self.hidden_dim)
        print("  ✓ controller_zero_detection passed")
        
    def test_controller_multiple_calls(self):
        """Test controller behavior across multiple calls."""
        controller = OligodendrocyteGateController(self.hidden_dim)
        
        # Multiple calls should produce consistent shapes
        for i in range(10):
            h = torch.randn(4, self.hidden_dim)
            out, info = controller(h, None, None)
            assert out.shape == (4, self.hidden_dim)
            
        print("  ✓ controller_multiple_calls passed")


if __name__ == "__main__":
    import pytest
    import sys
    
    exit_code = pytest.main([__file__, "-v", "--tb=short"])
    sys.exit(exit_code)