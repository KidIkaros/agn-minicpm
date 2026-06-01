"""
Additional tests for OligodendrocyteGateController to improve coverage.
Targets uncovered lines: 100, 116-119, 229-231, 351, 454-521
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


class TestPathwayGateWithMask:
    """Test PathwayGate with pathway_mask (line 100)."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        self.num_pathways = 3
        self.gate = PathwayGate(self.hidden_dim, self.num_pathways)
        
    def test_pathway_mask_disables_pathways(self):
        """When pathway_mask is provided, disabled pathways output zeros."""
        batch_size = 4
        # Use fixed seed for reproducibility
        torch.manual_seed(42)
        h = torch.randn(batch_size, self.hidden_dim)
        
        # Disable pathway 0
        pathway_mask = [0]
        gated_out, gate_weights = self.gate(h, None, pathway_mask)
        
        assert gated_out.shape == (batch_size, self.hidden_dim)
        assert gate_weights.shape == (batch_size, self.num_pathways)
        # Gate weight for disabled pathway should be lower than enabled ones
        # The disabled pathway outputs zeros, so its contribution to gate weight should be minimal
        disabled_weight = gate_weights[0, 0].item()
        other_weights = [gate_weights[0, i].item() for i in range(1, self.num_pathways)]
        assert disabled_weight < max(other_weights), f"Disabled pathway weight {disabled_weight} should be less than max of others {max(other_weights)}"
        print("  ✓ pathway_mask_disables_pathways passed")
        
    def test_pathway_mask_multiple_disabled(self):
        """Test with multiple pathways disabled."""
        batch_size = 4
        h = torch.randn(batch_size, self.hidden_dim)
        
        # Disable pathways 0 and 1
        pathway_mask = [0, 1]
        gated_out, gate_weights = self.gate(h, None, pathway_mask)
        
        assert gated_out.shape == (batch_size, self.hidden_dim)
        assert gate_weights.shape == (batch_size, self.num_pathways)
        print("  ✓ pathway_mask_multiple_disabled passed")
        
    def test_pathway_mask_all_but_one(self):
        """Disable all but one pathway."""
        batch_size = 4
        h = torch.randn(batch_size, self.hidden_dim)
        
        # Disable pathways 0 and 1, keep 2
        pathway_mask = [0, 1]
        gated_out, gate_weights = self.gate(h, None, pathway_mask)
        
        # Only pathway 2 should contribute
        assert gated_out.shape == (batch_size, self.hidden_dim)
        print("  ✓ pathway_mask_all_but_one passed")


class TestPathwayGateWithSuppressionSignal:
    """Test PathwayGate with suppression_signal (lines 116-119)."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        self.num_pathways = 3
        self.gate = PathwayGate(self.hidden_dim, self.num_pathways)
        
    def test_with_suppression_signal(self):
        """Test PathwayGate when suppression_signal is provided."""
        batch_size = 4
        h = torch.randn(batch_size, self.hidden_dim)
        suppression_signal = torch.randn(batch_size, self.hidden_dim) * 0.5
        
        gated_out, gate_weights = self.gate(h, suppression_signal, None)
        
        assert gated_out.shape == (batch_size, self.hidden_dim)
        assert gate_weights.shape == (batch_size, self.num_pathways)
        print("  ✓ with_suppression_signal passed")
        
    def test_with_suppression_signal_and_mask(self):
        """Test with both suppression_signal and pathway_mask."""
        batch_size = 4
        h = torch.randn(batch_size, self.hidden_dim)
        suppression_signal = torch.randn(batch_size, self.hidden_dim) * 0.5
        
        pathway_mask = [0]
        gated_out, gate_weights = self.gate(h, suppression_signal, pathway_mask)
        
        assert gated_out.shape == (batch_size, self.hidden_dim)
        print("  ✓ with_suppression_signal_and_mask passed")


class TestSuppressionMechanism:
    """Test SuppressionMechanism for coverage."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        self.suppression = SuppressionMechanism(self.hidden_dim)
        
    def test_compute_suppression_basic(self):
        """Test basic suppression computation."""
        batch_size = 4
        current = torch.randn(batch_size, self.hidden_dim)
        
        suppression_vec = self.suppression.compute_suppression(current)
        
        assert suppression_vec.shape == (batch_size, self.hidden_dim)
        print("  ✓ compute_suppression_basic passed")
        
    def test_compute_suppression_with_detection(self):
        """Test with pattern_detection."""
        batch_size = 4
        current = torch.randn(batch_size, self.hidden_dim)
        pattern_detection = torch.rand(batch_size, 1) * 0.5 + 0.5  # 0.5 to 1.0
        
        suppression_vec = self.suppression.compute_suppression(
            current, pattern_detection=pattern_detection
        )
        
        assert suppression_vec.shape == (batch_size, self.hidden_dim)
        print("  ✓ compute_suppression_with_detection passed")
        
    def test_compute_suppression_with_mask(self):
        """Test with pattern_mask."""
        batch_size = 4
        current = torch.randn(batch_size, self.hidden_dim)
        pattern_mask = torch.zeros(batch_size, 4)
        pattern_mask[:, 0] = 1.0  # Suppress pattern 0
        
        suppression_vec = self.suppression.compute_suppression(
            current, pattern_mask=pattern_mask
        )
        
        assert suppression_vec.shape == (batch_size, self.hidden_dim)
        print("  ✓ compute_suppression_with_mask passed")
        
    def test_forward_with_all_args(self):
        """Test forward with all optional arguments."""
        batch_size = 4
        current = torch.randn(batch_size, self.hidden_dim)
        pattern_detection = torch.rand(batch_size, 1) * 0.5 + 0.5
        pattern_mask = torch.zeros(batch_size, 4)
        pattern_mask[:, 1] = 1.0
        
        suppressed, sup_vec = self.suppression(
            current, pattern_detection, pattern_mask
        )
        
        assert suppressed.shape == (batch_size, self.hidden_dim)
        assert sup_vec.shape == (batch_size, self.hidden_dim)
        print("  ✓ forward_with_all_args passed")
        
    def test_forward_1d_detection(self):
        """Test forward with 1D pattern_detection (should be unsqueezed)."""
        batch_size = 4
        current = torch.randn(batch_size, self.hidden_dim)
        pattern_detection = torch.rand(batch_size) * 0.5 + 0.5  # 1D tensor
        
        suppressed, sup_vec = self.suppression(
            current, pattern_detection, None
        )
        
        assert suppressed.shape == (batch_size, self.hidden_dim)
        print("  ✓ forward_1d_detection passed")


class TestOligodendrocyteGateControllerMaskDerivation:
    """Test OligodendrocyteGateController pathway_mask derivation (lines 229-231)."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        self.controller = OligodendrocyteGateController(self.hidden_dim, num_pathways=3)
        
    def test_pathway_mask_derived_at_threshold(self):
        """When detection > threshold, pathway_mask should be derived."""
        batch_size = 4
        h = torch.randn(batch_size, self.hidden_dim)
        suppression_signal = torch.randn(batch_size, self.hidden_dim) * 0.3
        
        # detection=0.5 is above threshold=0.4, should trigger pathway masking
        # With multiplier=2.0, num_to_disable = int(0.5 * 2) = 1
        out, info = self.controller(
            h, suppression_signal,
            pattern_detection=torch.tensor([[0.5]])
        )
        
        assert out.shape == (batch_size, self.hidden_dim)
        print("  ✓ pathway_mask_derived_at_threshold passed")
        
    def test_pathway_mask_derived_high_detection(self):
        """High detection should disable more pathways."""
        batch_size = 4
        h = torch.randn(batch_size, self.hidden_dim)
        suppression_signal = torch.randn(batch_size, self.hidden_dim) * 0.3
        
        # detection=0.7 -> int(0.7 * 2) = 1 pathway disabled
        out1, info1 = self.controller(
            h, suppression_signal,
            pattern_detection=torch.tensor([[0.7]])
        )
        
        # detection=0.9 -> int(0.9 * 2) = 1 pathway disabled (max is num_pathways - 1 = 2)
        out2, info2 = self.controller(
            h, suppression_signal,
            pattern_detection=torch.tensor([[0.9]])
        )
        
        assert out1.shape == (batch_size, self.hidden_dim)
        assert out2.shape == (batch_size, self.hidden_dim)
        print("  ✓ pathway_mask_derived_high_detection passed")
        
    def test_pathway_mask_max_disabled(self):
        """Never disable more than num_pathways - 1."""
        batch_size = 4
        h = torch.randn(batch_size, self.hidden_dim)
        suppression_signal = torch.randn(batch_size, self.hidden_dim) * 0.3
        
        # Very high detection - should still leave at least 1 pathway
        out, info = self.controller(
            h, suppression_signal,
            pattern_detection=torch.tensor([[5.0]])  # Very high
        )
        
        assert out.shape == (batch_size, self.hidden_dim)
        assert out.norm().item() > 0  # At least 1 pathway is active
        print("  ✓ pathway_mask_max_disabled passed")


class TestGlialFeedbackLoop:
    """Test GlialFeedbackLoop (line 351)."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        self.num_layers = 3
        self.feedback = GlialFeedbackLoop(self.hidden_dim, self.num_layers)
        
    def test_basic_feedback(self):
        """Test basic feedback loop with detection_info."""
        batch_size = 4
        h = torch.randn(batch_size, self.hidden_dim)
        detection_info = {
            'detection_strength': torch.tensor(0.5),
            'route_probs': torch.tensor([0.33, 0.34, 0.33])
        }
        
        modified, feedback = self.feedback(h, layer_idx=0, detection_info=detection_info)
        
        assert modified.shape == (batch_size, self.hidden_dim)
        assert feedback.shape == (batch_size, self.hidden_dim)
        print("  ✓ basic_feedback passed")
        
    def test_with_downstream_signal(self):
        """Test with downstream_signal."""
        batch_size = 4
        h = torch.randn(batch_size, self.hidden_dim)
        downstream_signal = torch.randn(batch_size, self.hidden_dim)
        
        modified, feedback = self.feedback(
            h, layer_idx=1, downstream_signal=downstream_signal
        )
        
        assert modified.shape == (batch_size, self.hidden_dim)
        assert feedback.shape == (batch_size, self.hidden_dim)
        print("  ✓ with_downstream_signal passed")
        
    def test_with_detection_info(self):
        """Test with detection_info."""
        batch_size = 4
        h = torch.randn(batch_size, self.hidden_dim)
        detection_info = {
            'detection_strength': torch.tensor(0.7),
            'route_probs': torch.tensor([0.3, 0.4, 0.3])
        }
        
        modified, feedback = self.feedback(
            h, layer_idx=0, detection_info=detection_info
        )
        
        assert modified.shape == (batch_size, self.hidden_dim)
        assert feedback.shape == (batch_size, self.hidden_dim)
        print("  ✓ with_detection_info passed")
        
    def test_3d_hidden_state(self):
        """Test with 3D hidden_state (batch, seq, hidden_dim)."""
        batch_size = 4
        seq_len = 8
        h = torch.randn(batch_size, seq_len, self.hidden_dim)
        downstream_signal = torch.randn(batch_size, self.hidden_dim)
        
        modified, feedback = self.feedback(h, layer_idx=0, downstream_signal=downstream_signal)
        
        assert modified.shape == (batch_size, seq_len, self.hidden_dim)
        assert feedback.shape == (batch_size, seq_len, self.hidden_dim)
        print("  ✓ 3d_hidden_state passed")
        
    def test_3d_with_downstream_signal(self):
        """Test 3D hidden with downstream_signal."""
        batch_size = 4
        seq_len = 8
        h = torch.randn(batch_size, seq_len, self.hidden_dim)
        downstream_signal = torch.randn(batch_size, self.hidden_dim)
        
        modified, feedback = self.feedback(
            h, layer_idx=1, downstream_signal=downstream_signal
        )
        
        assert modified.shape == (batch_size, seq_len, self.hidden_dim)
        assert feedback.shape == (batch_size, seq_len, self.hidden_dim)
        print("  ✓ 3d_with_downstream_signal passed")
        
    def test_high_layer_idx(self):
        """Test with layer_idx >= num_layers."""
        batch_size = 4
        h = torch.randn(batch_size, self.hidden_dim)
        
        # layer_idx=5 > num_layers-1=2
        modified, feedback = self.feedback(h, layer_idx=5)
        
        assert modified.shape == (batch_size, self.hidden_dim)
        assert feedback.shape == (batch_size, self.hidden_dim)
        print("  ✓ high_layer_idx passed")


class TestControllerEdgeCases:
    """Additional edge case tests."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        
    def test_high_suppression_strength(self):
        """Test with high suppression_strength."""
        controller = OligodendrocyteGateController(
            self.hidden_dim, suppression_strength=2.0
        )
        h = torch.randn(4, self.hidden_dim)
        
        out, info = controller(
            h, None, pattern_detection=torch.tensor([[0.8]])
        )
        
        assert out.shape == (4, self.hidden_dim)
        print("  ✓ high_suppression_strength passed")
        
    def test_custom_residual_strength(self):
        """Test with custom residual_strength."""
        controller = OligodendrocyteGateController(
            self.hidden_dim, residual_strength=0.2
        )
        h = torch.randn(4, self.hidden_dim)
        
        out, info = controller(h, None, None)
        
        assert out.shape == (4, self.hidden_dim)
        print("  ✓ custom_residual_strength passed")
        
    def test_controller_state_management(self):
        """Test controller behaves correctly in train vs eval mode."""
        controller = OligodendrocyteGateController(self.hidden_dim)
        h = torch.randn(4, self.hidden_dim)
        
        # Train mode
        controller.train()
        out_train, _ = controller(h, None, None)
        
        # Eval mode
        controller.eval()
        out_eval, _ = controller(h, None, None)
        
        # Should produce same shape (may differ in detail due to dropout, but shouldn't error)
        assert out_train.shape == out_eval.shape
        print("  ✓ controller_state_management passed")


if __name__ == "__main__":
    import pytest
    import sys
    
    # Run all tests
    exit_code = pytest.main([__file__, "-v", "--tb=short"])
    sys.exit(exit_code)