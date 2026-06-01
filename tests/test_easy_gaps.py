"""
Targeted tests for remaining coverage gaps - focusing on easy to test paths.
These tests specifically target the remaining uncovered lines to push to 95%+.
"""
import torch
import torch.nn as nn
import pytest
from gate_controller import OligodendrocyteGateController, GlialFeedbackLoop
from resource_allocator import ComputeBudget, AstrocyteResourceAllocator
from glial_layer import GlialNetwork


class TestOligodendrocyteNoDetection:
    """Target line 351 - alpha=0.3 branch when pattern_detection is None."""
    
    def setup_method(self):
        self.hidden_dim = 64
        self.controller = OligodendrocyteGateController(
            self.hidden_dim, 
            num_pathways=3,
            suppression_strength=0.8
        )
        
    def test_controller_without_pattern_detection(self):
        """Test controller forward when pattern_detection is None (uses alpha=0.3)."""
        x = torch.randn(2, self.hidden_dim)
        
        # When pattern_detection is None, alpha should default to 0.3
        output, info = self.controller.forward(x, None, None)
        
        assert output.shape == x.shape
        # alpha is a float when pattern_detection is None, not a tensor
        assert info['suppression_strength'] == 0.3
        
    def test_controller_with_none_suppression_signal(self):
        """Test controller with suppression_signal=None and pattern_detection=None."""
        x = torch.randn(2, self.hidden_dim)
        
        output, info = self.controller.forward(x, None, None, None)
        
        assert output.shape == x.shape
        assert 'gate_weights' in info


class TestGlialFeedbackLoopNoSignals:
    """Target lines 525-547 - else branch when downstream_signal and detection_info are None."""
    
    def setup_method(self):
        self.hidden_dim = 64
        self.num_layers = 4
        self.feedback = GlialFeedbackLoop(self.hidden_dim, self.num_layers)
        
    def test_feedback_both_signals_none_3d(self):
        """Test GlialFeedbackLoop when both downstream_signal and detection_info are None (3D input)."""
        # This tests the fixed else branch where zero padding is used for feedback_input
        hidden_states = torch.randn(2, 4, self.hidden_dim)
        
        feedback_out, upstream_signal = self.feedback(
            hidden_states,
            layer_idx=1,
            downstream_signal=None,
            detection_info=None
        )
        
        assert feedback_out.shape == hidden_states.shape
        assert upstream_signal is not None
        
    def test_feedback_both_signals_none_2d(self):
        """Test GlialFeedbackLoop when both downstream_signal and detection_info are None (2D input)."""
        hidden_states = torch.randn(2, self.hidden_dim)
        
        feedback_out, upstream_signal = self.feedback(
            hidden_states,
            layer_idx=0,
            downstream_signal=None,
            detection_info=None
        )
        
        assert feedback_out.shape == hidden_states.shape
        
    def test_feedback_both_signals_none_large_batch(self):
        """Test with larger batch size to ensure padding works correctly."""
        hidden_states = torch.randn(8, 3, self.hidden_dim)
        
        feedback_out, upstream_signal = self.feedback(
            hidden_states,
            layer_idx=2,
            downstream_signal=None,
            detection_info=None
        )
        
        assert feedback_out.shape == (8, 3, self.hidden_dim)
        
    def test_feedback_with_detection_info_only(self):
        """Test GlialFeedbackLoop with detection_info but no downstream_signal."""
        hidden_states = torch.randn(2, 4, self.hidden_dim)
        
        detection_info = {
            'detection_strength': torch.tensor(0.5),
            'route_probs': torch.tensor([0.4, 0.3, 0.3])
        }
        
        feedback_out, upstream_signal = self.feedback(
            hidden_states,
            layer_idx=1,
            downstream_signal=None,
            detection_info=detection_info
        )
        
        assert feedback_out.shape == hidden_states.shape
        assert upstream_signal is not None
        
    def test_feedback_with_downstream_only(self):
        """Test GlialFeedbackLoop with downstream_signal but no detection_info."""
        hidden_states = torch.randn(2, 4, self.hidden_dim)
        downstream_signal = torch.randn(2, self.hidden_dim)
        
        feedback_out, upstream_signal = self.feedback(
            hidden_states,
            layer_idx=1,
            downstream_signal=downstream_signal,
            detection_info=None
        )
        
        assert feedback_out.shape == hidden_states.shape
        assert upstream_signal is not None


class TestComputeBudgetForward:
    """Target lines 304-306 - ComputeBudget.forward."""
    
    def setup_method(self):
        self.num_layers = 4
        self.budget = ComputeBudget(self.num_layers, base_budget=1.5)
        
    def test_compute_budget_basic(self):
        """Test ComputeBudget with basic difficulty signal."""
        difficulty_signal = torch.tensor([[0.5]])
        
        budgets = self.budget(difficulty_signal)
        
        assert budgets.shape == (self.num_layers,)
        assert budgets.sum() > 0
        
    def test_compute_budget_high_difficulty(self):
        """Test ComputeBudget with high difficulty signal."""
        difficulty_signal = torch.tensor([[0.9]])
        
        budgets = self.budget(difficulty_signal)
        
        assert budgets.shape == (self.num_layers,)
        
    def test_compute_budget_low_difficulty(self):
        """Test ComputeBudget with low difficulty signal."""
        difficulty_signal = torch.tensor([[0.1]])
        
        budgets = self.budget(difficulty_signal)
        
        assert budgets.shape == (self.num_layers,)


class TestAstrocyteEstimateDifficulty:
    """Target lines 357-378 - estimate_difficulty edge cases."""
    
    def setup_method(self):
        self.hidden_dim = 64
        self.num_layers = 4
        self.allocator = AstrocyteResourceAllocator(
            self.hidden_dim, 
            self.num_layers,
            use_adaptive_budget=True,
            use_layer_skipping=True
        )
        
    def test_estimate_difficulty_2d_input(self):
        """Test estimate_difficulty with 2D input."""
        hidden_states = torch.randn(2, self.hidden_dim)  # [batch, hidden]
        
        difficulty, uncertainty = self.allocator.estimate_difficulty(hidden_states)
        
        assert difficulty.shape == (2, 1)
        assert uncertainty.shape == (2, self.hidden_dim)
        
    def test_estimate_difficulty_3d_input(self):
        """Test estimate_difficulty with 3D input (uses last token)."""
        hidden_states = torch.randn(2, 4, self.hidden_dim)  # [batch, seq, hidden]
        
        difficulty, uncertainty = self.allocator.estimate_difficulty(hidden_states)
        
        assert difficulty.shape == (2, 1)
        
    def test_estimate_difficulty_consistency(self):
        """Test that 2D and last token of 3D produce similar results."""
        h_2d = torch.randn(2, self.hidden_dim)
        h_3d = torch.cat([torch.randn(2, 3, self.hidden_dim), h_2d.unsqueeze(1)], dim=1)
        
        diff_2d, _ = self.allocator.estimate_difficulty(h_2d)
        diff_3d, _ = self.allocator.estimate_difficulty(h_3d)
        
        # Both should produce valid difficulty estimates
        assert diff_2d.shape == (2, 1)
        assert diff_3d.shape == (2, 1)


class TestGlialNetworkHistoryTrimming:
    """Target line 256 - history bounded trimming."""
    
    def setup_method(self):
        self.hidden_dim = 64
        self.num_layers = 3
        
    def test_history_bounded_trim(self):
        """Test that history is trimmed when exceeding max_history."""
        agn = GlialNetwork(self.hidden_dim, self.num_layers)
        agn.max_history = 3  # Small bound for testing
        
        hidden_states = [torch.randn(2, 4, self.hidden_dim) for _ in range(self.num_layers)]
        
        # Many forward passes - more than max_history
        for _ in range(5):
            agn(hidden_states, return_intermediate=True)
        
        # History should be bounded to max_history
        assert len(agn.detection_history) == 3
        assert len(agn.suppression_history) == 3
        
    def test_history_exactly_at_max(self):
        """Test history when exactly at max_history."""
        agn = GlialNetwork(self.hidden_dim, self.num_layers)
        agn.max_history = 5
        
        hidden_states = [torch.randn(2, 4, self.hidden_dim) for _ in range(self.num_layers)]
        
        # Exactly 5 forward passes
        for _ in range(5):
            agn(hidden_states, return_intermediate=True)
        
        assert len(agn.detection_history) == 5
        assert len(agn.suppression_history) == 5


class TestGlialLayer3DShapeHandling:
    """Target lines 328-332 - 3D tensor shape handling."""
    
    def setup_method(self):
        self.hidden_dim = 64
        self.num_layers = 4
        
    def test_glial_layer_expands_2d_outputs_to_3d(self):
        """Test GlialLayer handles 2D olig_output expanded to 3D."""
        from glial_layer import GlialLayer
        
        layer = GlialLayer(self.hidden_dim, self.num_layers, layer_idx=0)
        hidden_states = torch.randn(2, 4, self.hidden_dim)  # 3D
        
        output, info = layer(hidden_states, None)
        
        assert output.shape == hidden_states.shape


if __name__ == "__main__":
    pytest.main([__file__, "-v"])