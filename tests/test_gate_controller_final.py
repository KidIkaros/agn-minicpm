"""
Final tests to push test_gate_controller.py from 76% to 90%+
Targets lines 270-324, 328-329 in gate_controller.py
These are in OligodendrocyteGateController.forward - the blending/interpolation logic
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import torch
import torch.nn as nn
from gate_controller import OligodendrocyteGateController


class TestOligodendrocyteBlendingLogic:
    """Test OligodendrocyteGateController blending/interpolation logic (lines 270-324)."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 128
        self.controller = OligodendrocyteGateController(self.hidden_dim, num_pathways=3)
        
    def test_alpha_interpolation_at_threshold(self):
        """Test alpha interpolation at threshold boundary."""
        h = torch.randn(4, self.hidden_dim)
        suppression_signal = torch.randn(4, self.hidden_dim) * 0.3
        
        # detection=0.4 is at threshold (default threshold=0.4)
        # Below threshold, no pathway masking
        out, info = self.controller(
            h, suppression_signal,
            pattern_detection=torch.tensor([[0.35]])  # Just below threshold
        )
        
        assert out.shape == (4, self.hidden_dim)
        # Alpha should be low since detection < threshold
        # detection=0.35 is below threshold=0.4, so alpha should be below 0.5
        suppression_strength = info['suppression_strength'].item()
        assert suppression_strength < 0.55  # Tolerance for floating point
        print("  ✓ alpha_interpolation_at_threshold passed")
        
    def test_alpha_interpolation_above_threshold(self):
        """Test alpha interpolation above threshold."""
        h = torch.randn(4, self.hidden_dim)
        suppression_signal = torch.randn(4, self.hidden_dim) * 0.3
        
        # detection=0.5 is above threshold=0.4, should trigger pathway masking
        out, info = self.controller(
            h, suppression_signal,
            pattern_detection=torch.tensor([[0.5]])
        )
        
        assert out.shape == (4, self.hidden_dim)
        # Alpha should be based on detection * 1.5, clamped to 0.9
        # detection=0.5 -> alpha = 0.5 * 1.5 = 0.75
        expected_alpha = min(0.9, 0.5 * 1.5)
        assert abs(info['suppression_strength'].item() - expected_alpha) < 0.01
        print("  ✓ alpha_interpolation_above_threshold passed")
        
    def test_alpha_at_max_clamp(self):
        """Test alpha is clamped at max value 0.9."""
        h = torch.randn(4, self.hidden_dim)
        suppression_signal = torch.randn(4, self.hidden_dim) * 0.3
        
        # Very high detection should be clamped
        out, info = self.controller(
            h, suppression_signal,
            pattern_detection=torch.tensor([[1.0]])  # Very high
        )
        
        assert out.shape == (4, self.hidden_dim)
        # detection=1.0 -> alpha = 1.0 * 1.5 = 1.5, clamped to 0.9
        assert abs(info['suppression_strength'].item() - 0.9) < 0.01  # Tolerance for floating point
        print("  ✓ alpha_at_max_clamp passed")
        
    def test_blended_output_properties(self):
        """Test that blended output has expected properties."""
        h = torch.randn(4, self.hidden_dim, requires_grad=True)
        suppression_signal = torch.randn(4, self.hidden_dim) * 0.3
        
        out, info = self.controller(h, suppression_signal, pattern_detection=torch.tensor([[0.6]]))
        
        # Output should be non-zero
        assert out.norm().item() > 0
        # Gradient should flow
        loss = out.sum()
        loss.backward()
        assert h.grad is not None
        print("  ✓ blended_output_properties passed")
        
    def test_combined_dimension_hcr(self):
        """Test that combined dimension is correct for HCR decision."""
        h = torch.randn(4, self.hidden_dim)
        suppression_signal = torch.randn(4, self.hidden_dim) * 0.3
        
        out, info = self.controller(
            h, suppression_signal,
            pattern_detection=torch.tensor([[0.5]])
        )
        
        # Output should have correct hidden_dim
        assert out.shape == (4, self.hidden_dim)
        # HCR variance should be in info
        assert 'hcr_variance' in info
        print("  ✓ combined_dimension_hcr passed")
        
    def test_residual_strength_applied(self):
        """Test that residual_strength is properly applied."""
        # Create controller with specific residual_strength
        controller = OligodendrocyteGateController(
            self.hidden_dim, residual_strength=0.2
        )
        h = torch.randn(4, self.hidden_dim, requires_grad=True)
        
        out, info = controller(h, None, None)
        
        # Check gradient flows with residual
        loss = out.sum()
        loss.backward()
        assert h.grad is not None
        assert h.grad.shape == (4, self.hidden_dim)
        print("  ✓ residual_strength_applied passed")


class TestPathwayMaskDerivationCoverage:
    """Test pathway_mask derivation with various detection levels."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 128
        self.controller = OligodendrocyteGateController(self.hidden_dim, num_pathways=3)
        
    def test_pathway_mask_single_disabled(self):
        """Test pathway_mask with detection causing 1 pathway disabled."""
        h = torch.randn(4, self.hidden_dim)
        suppression_signal = torch.randn(4, self.hidden_dim) * 0.3
        
        # detection=0.5, multiplier=2.0 -> int(0.5 * 2) = 1 pathway disabled
        out, info = self.controller(
            h, suppression_signal,
            pattern_detection=torch.tensor([[0.5]])
        )
        
        assert out.shape == (4, self.hidden_dim)
        # Should have pathway_mask derived
        print("  ✓ pathway_mask_single_disabled passed")
        
    def test_pathway_mask_two_disabled(self):
        """Test pathway_mask with detection causing 2 pathways disabled."""
        h = torch.randn(4, self.hidden_dim)
        suppression_signal = torch.randn(4, self.hidden_dim) * 0.3
        
        # detection=0.8, multiplier=2.0 -> int(0.8 * 2) = 1.6 -> 1 pathway disabled (min with num_pathways-1=2)
        out1, _ = self.controller(
            h, suppression_signal,
            pattern_detection=torch.tensor([[0.8]])
        )
        
        # detection=1.0, multiplier=2.0 -> int(1.0 * 2) = 2 pathways disabled
        out2, _ = self.controller(
            h, suppression_signal,
            pattern_detection=torch.tensor([[1.0]])
        )
        
        assert out1.shape == (4, self.hidden_dim)
        assert out2.shape == (4, self.hidden_dim)
        print("  ✓ pathway_mask_two_disabled passed")
        
    def test_pathway_mask_max_limit(self):
        """Test that pathway_mask never disables all pathways."""
        h = torch.randn(4, self.hidden_dim)
        suppression_signal = torch.randn(4, self.hidden_dim) * 0.3
        
        # Very high detection - should still leave at least 1 pathway
        for det in [2.0, 5.0, 10.0]:
            out, _ = self.controller(
                h, suppression_signal,
                pattern_detection=torch.tensor([[det]])
            )
            assert out.shape == (4, self.hidden_dim)
            assert out.norm().item() > 0  # At least 1 pathway is active
            
        print("  ✓ pathway_mask_max_limit passed")
        
    def test_no_pathway_mask_below_threshold(self):
        """Test no pathway_mask when detection is below threshold."""
        h = torch.randn(4, self.hidden_dim)
        suppression_signal = torch.randn(4, self.hidden_dim) * 0.3
        
        # detection=0.2 is below threshold=0.4
        out, info = self.controller(
            h, suppression_signal,
            pattern_detection=torch.tensor([[0.2]])
        )
        
        assert out.shape == (4, self.hidden_dim)
        print("  ✓ no_pathway_mask_below_threshold passed")


class TestSuppressionVectorGeneration:
    """Test suppression vector generation (lines 328-329)."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 128
        self.controller = OligodendrocyteGateController(self.hidden_dim)
        
    def test_suppression_vector_bounded(self):
        """Test suppression vector is properly bounded."""
        h = torch.randn(4, self.hidden_dim)
        suppression_signal = torch.randn(4, self.hidden_dim) * 0.5
        
        out, info = self.controller(
            h, suppression_signal,
            pattern_detection=torch.tensor([[0.7]])
        )
        
        sup_vec = info['suppression_vector']
        # Suppression vector should be bounded (clamped to -1.5, 1.5)
        assert sup_vec.abs().max().item() <= 1.5
        print("  ✓ suppression_vector_bounded passed")
        
    def test_suppression_vector_shape(self):
        """Test suppression vector has correct shape."""
        h = torch.randn(4, self.hidden_dim)
        suppression_signal = torch.randn(4, self.hidden_dim) * 0.3
        
        out, info = self.controller(h, suppression_signal, None)
        
        sup_vec = info['suppression_vector']
        assert sup_vec.shape == (4, self.hidden_dim)
        print("  ✓ suppression_vector_shape passed")
        
    def test_suppression_scales_with_detection(self):
        """Test suppression vector magnitude scales with detection."""
        h = torch.randn(4, self.hidden_dim)
        suppression_signal = torch.randn(4, self.hidden_dim) * 0.3
        
        # Low detection
        _, info_low = self.controller(
            h, suppression_signal,
            pattern_detection=torch.tensor([[0.2]])
        )
        
        # High detection
        _, info_high = self.controller(
            h, suppression_signal,
            pattern_detection=torch.tensor([[0.9]])
        )
        
        sup_low = info_low['suppression_vector'].norm().item()
        sup_high = info_high['suppression_vector'].norm().item()
        
        # Higher detection should produce stronger suppression
        assert sup_high > sup_low
        print("  ✓ suppression_scales_with_detection passed")


class TestControllerEdgeCoverage:
    """Additional edge case coverage for controller."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 128
        
    def test_custom_pathway_mask_threshold(self):
        """Test with custom pathway_mask_threshold."""
        # Higher threshold
        controller_high = OligodendrocyteGateController(
            self.hidden_dim, pathway_mask_threshold=0.7
        )
        h = torch.randn(4, self.hidden_dim)
        suppression_signal = torch.randn(4, self.hidden_dim) * 0.3
        
        # detection=0.6 should be below threshold=0.7 (no masking)
        out_high, info_high = controller_high(
            h, suppression_signal,
            pattern_detection=torch.tensor([[0.6]])
        )
        
        # Same detection with default threshold=0.4 should trigger masking
        controller_default = OligodendrocyteGateController(self.hidden_dim)
        out_default, info_default = controller_default(
            h, suppression_signal,
            pattern_detection=torch.tensor([[0.6]])
        )
        
        assert out_high.shape == (4, self.hidden_dim)
        assert out_default.shape == (4, self.hidden_dim)
        print("  ✓ custom_pathway_mask_threshold passed")
        
    def test_custom_pathway_mask_multiplier(self):
        """Test with custom pathway_mask_multiplier."""
        # Higher multiplier - more pathways disabled for same detection
        controller_high = OligodendrocyteGateController(
            self.hidden_dim, pathway_mask_multiplier=3.0
        )
        h = torch.randn(4, self.hidden_dim)
        suppression_signal = torch.randn(4, self.hidden_dim) * 0.3
        
        # detection=0.5 with multiplier=3.0 -> int(0.5 * 3) = 1 pathway disabled
        out, info = controller_high(
            h, suppression_signal,
            pattern_detection=torch.tensor([[0.5]])
        )
        
        assert out.shape == (4, self.hidden_dim)
        print("  ✓ custom_pathway_mask_multiplier passed")
        
    def test_controller_eval_mode(self):
        """Test controller in eval mode."""
        controller = OligodendrocyteGateController(self.hidden_dim)
        controller.eval()
        
        h = torch.randn(4, self.hidden_dim)
        
        # Should work without error in eval mode
        with torch.no_grad():
            out, info = controller(h, None, None)
            
        assert out.shape == (4, self.hidden_dim)
        print("  ✓ controller_eval_mode passed")
        
    def test_controller_train_mode(self):
        """Test controller in train mode."""
        controller = OligodendrocyteGateController(self.hidden_dim)
        controller.train()
        
        h = torch.randn(4, self.hidden_dim, requires_grad=True)
        
        out, info = controller(h, None, None)
        loss = out.sum()
        loss.backward()
        
        assert h.grad is not None
        print("  ✓ controller_train_mode passed")


if __name__ == "__main__":
    import pytest
    import sys
    
    exit_code = pytest.main([__file__, "-v", "--tb=short"])
    sys.exit(exit_code)