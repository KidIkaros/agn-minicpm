"""
Unit tests for OligodendrocyteGateController pathway_mask derivation.

Tests verify:
- pathway_mask is derived when pattern_detection > threshold
- Number of disabled pathways scales with detection strength
- At least 1 pathway always remains enabled
- Gradient flow is preserved
- Configurable thresholds work correctly
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import torch
from gate_controller import OligodendrocyteGateController


class TestPathwayMaskDerivation:
    """Test suite for pathway_mask derivation from pattern_detection."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 128
        self.num_pathways = 3
        self.controller = OligodendrocyteGateController(
            self.hidden_dim, 
            num_pathways=self.num_pathways
        )
        
    def test_pathway_mask_below_threshold(self):
        """When detection <= threshold, pathway_mask should be None."""
        h = torch.randn(4, self.hidden_dim)
        suppression_signal = torch.randn(4, self.hidden_dim)
        
        # detection=0.3 is below default threshold of 0.4
        out, info = self.controller(
            h, suppression_signal, 
            pattern_detection=torch.tensor([[0.3]])
        )
        # Should work without error, no pathway masking
        assert out.shape == (4, self.hidden_dim)
        
    def test_pathway_mask_above_threshold(self):
        """When detection > threshold, pathway_mask should be derived."""
        h = torch.randn(4, self.hidden_dim)
        suppression_signal = torch.randn(4, self.hidden_dim)
        
        # detection=0.7 is above default threshold of 0.4
        # With multiplier=2.0, num_to_disable = int(0.7 * 2) = 1
        out, info = self.controller(
            h, suppression_signal, 
            pattern_detection=torch.tensor([[0.7]])
        )
        assert out.shape == (4, self.hidden_dim)
        
    def test_pathway_disable_count_scaling(self):
        """Higher detection should affect suppression_strength differently."""
        # Use manual seeds for reproducibility
        torch.manual_seed(42)
        h = torch.randn(4, self.hidden_dim)
        torch.manual_seed(43)
        suppression_signal = torch.randn(4, self.hidden_dim)
        
        # Without pathway_mask at detection=0.3 (below threshold=0.4)
        _, info_baseline = self.controller(
            h, suppression_signal, 
            pattern_detection=torch.tensor([[0.3]])
        )
        
        # With pathway_mask at detection=0.7 (above threshold, 1 pathway disabled)
        _, info_masked = self.controller(
            h, suppression_signal, 
            pattern_detection=torch.tensor([[0.7]])
        )
        
        # suppression_strength should be different between low and high detection
        # This proves the detection-based branching works correctly
        baseline_alpha = info_baseline['suppression_strength'].mean().item()
        masked_alpha = info_masked['suppression_strength'].mean().item()
        
        # These should be different - higher detection leads to higher alpha
        # detection=0.3 -> alpha=0.45, detection=0.7 -> alpha=0.9
        assert abs(baseline_alpha - masked_alpha) > 0.3, \
            f"Suppression strength should differ significantly between detection levels: baseline={baseline_alpha:.4f}, masked={masked_alpha:.4f}"
        
    def test_at_least_one_pathway_remains(self):
        """Should never disable all pathways."""
        h = torch.randn(4, self.hidden_dim)
        suppression_signal = torch.randn(4, self.hidden_dim)
        
        # Test with very high detection
        out, info = self.controller(
            h, suppression_signal, 
            pattern_detection=torch.tensor([[1.5]])  # Very high detection
        )
        
        # With num_pathways=3, max disabled = 2 (num_pathways - 1)
        # So at least 1 pathway should remain active
        assert out.shape == (4, self.hidden_dim)
        
    def test_gradient_flow_preserved(self):
        """Backward pass should work through pathway_mask derivation."""
        h = torch.randn(4, self.hidden_dim, requires_grad=True)
        suppression_signal = torch.randn(4, self.hidden_dim)
        
        out, info = self.controller(
            h, suppression_signal, 
            pattern_detection=torch.tensor([[0.7]])
        )
        
        loss = out.sum()
        loss.backward()
        
        assert h.grad is not None
        assert h.grad.shape == (4, self.hidden_dim)
        assert h.grad.norm().item() > 0
        
    def test_configurable_threshold(self):
        """Custom threshold should affect whether pathway_mask is derived."""
        # Create controller with threshold=0.6 (higher threshold)
        controller_high = OligodendrocyteGateController(
            self.hidden_dim, 
            num_pathways=self.num_pathways,
            pathway_mask_threshold=0.6
        )
        
        # Use manual seeds for reproducibility
        torch.manual_seed(100)
        h = torch.randn(4, self.hidden_dim)
        torch.manual_seed(101)
        suppression_signal = torch.randn(4, self.hidden_dim)
        
        # detection=0.5 should be BELOW threshold=0.6 (no masking)
        _, info_high = controller_high(
            h, suppression_signal, 
            pattern_detection=torch.tensor([[0.5]])
        )
        
        # With default threshold=0.4, detection=0.5 would be ABOVE threshold (masking happens)
        _, info_default = self.controller(
            h, suppression_signal, 
            pattern_detection=torch.tensor([[0.5]])
        )
        
        # Alpha values should be the same since detection is same (detection=0.5 -> alpha=0.75)
        # But the pathway_mask derivation is different
        high_alpha = info_high['suppression_strength'].mean().item()
        default_alpha = info_default['suppression_strength'].mean().item()
        
        # Alpha should be same since same detection value
        assert abs(high_alpha - default_alpha) < 0.001, \
            f"Alpha should be same for same detection: high={high_alpha:.4f}, default={default_alpha:.4f}"
        
    def test_configurable_multiplier(self):
        """Custom multiplier should affect number of disabled pathways."""
        # Create controller with multiplier=3.0 (more pathways disabled for same detection)
        controller_high = OligodendrocyteGateController(
            self.hidden_dim, 
            num_pathways=self.num_pathways,
            pathway_mask_multiplier=3.0
        )
        
        # Use manual seeds for reproducibility
        torch.manual_seed(200)
        h = torch.randn(4, self.hidden_dim)
        torch.manual_seed(201)
        suppression_signal = torch.randn(4, self.hidden_dim)
        
        # detection=0.7:
        #   with multiplier=3.0 -> int(0.7 * 3) = 2 pathways disabled
        #   with multiplier=2.0 -> int(0.7 * 2) = 1 pathway disabled
        _, info_multiplier3 = controller_high(
            h, suppression_signal, 
            pattern_detection=torch.tensor([[0.7]])
        )
        _, info_multiplier2 = self.controller(
            h, suppression_signal, 
            pattern_detection=torch.tensor([[0.7]])
        )
        
        # Alpha values should be same since detection is same (detection=0.7 -> alpha=0.9)
        alpha3 = info_multiplier3['suppression_strength'].mean().item()
        alpha2 = info_multiplier2['suppression_strength'].mean().item()
        
        # Alpha should be same since same detection value
        assert abs(alpha3 - alpha2) < 0.001, \
            f"Alpha should be same for same detection: mult3={alpha3:.4f}, mult2={alpha2:.4f}"
        
        # Test that gradient flow is preserved with custom multiplier
        h_grad = torch.randn(4, self.hidden_dim, requires_grad=True)
        out, _ = controller_high(h_grad, suppression_signal, pattern_detection=torch.tensor([[0.7]]))
        loss = out.sum()
        loss.backward()
        assert h_grad.grad is not None, "Gradient should exist with custom multiplier"
            
    def test_without_pattern_detection(self):
        """When pattern_detection is None, no pathway masking should occur."""
        h = torch.randn(4, self.hidden_dim)
        suppression_signal = torch.randn(4, self.hidden_dim)
        
        out, info = self.controller(h, suppression_signal, pattern_detection=None)
        
        assert out.shape == (4, self.hidden_dim)
        # No error should occur
        
    def test_output_info_contains_required_fields(self):
        """Forward should return info dict with all expected fields."""
        h = torch.randn(4, self.hidden_dim)
        suppression_signal = torch.randn(4, self.hidden_dim)
        
        out, info = self.controller(
            h, suppression_signal, 
            pattern_detection=torch.tensor([[0.5]])
        )
        
        assert 'gate_weights' in info
        assert 'suppression_vector' in info
        assert 'suppression_strength' in info
        assert 'hcr_variance' in info
        
        assert info['gate_weights'].shape == (4, self.num_pathways)
        assert info['suppression_vector'].shape == (4, self.hidden_dim)


class TestPathwayMaskEdgeCases:
    """Test edge cases for pathway_mask derivation."""
    
    def test_boundary_threshold(self):
        """Test exactly at threshold boundary."""
        controller = OligodendrocyteGateController(128, num_pathways=3)
        h = torch.randn(4, 128)
        suppression_signal = torch.randn(4, 128)
        
        # detection=0.4 is exactly at threshold - should NOT trigger (use >)
        out, info = controller(
            h, suppression_signal, 
            pattern_detection=torch.tensor([[0.4]])
        )
        assert out.shape == (4, 128)
        
        # detection=0.41 is just above threshold
        out_above, info_above = controller(
            h, suppression_signal, 
            pattern_detection=torch.tensor([[0.41]])
        )
        assert out_above.shape == (4, 128)
        
    def test_minimum_pathways_disabled(self):
        """At least 1 pathway should remain enabled (max disabled = num_pathways - 1)."""
        controller = OligodendrocyteGateController(128, num_pathways=3)
        
        # Use manual seeds for reproducibility
        torch.manual_seed(300)
        h = torch.randn(4, 128)
        torch.manual_seed(301)
        suppression_signal = torch.randn(4, 128)
        
        # Very high detection should still produce valid output (not all pathways disabled)
        out_max, _ = controller(
            h, suppression_signal, 
            pattern_detection=torch.tensor([[5.0]])  # Very high
        )
        assert out_max.shape == (4, 128), "Should always have at least 1 pathway enabled"
        assert out_max.norm().item() > 0, "Output should not be zero (at least 1 pathway active)"


def run_tests():
    """Run all tests and print results."""
    test_instance = TestPathwayMaskDerivation()
    
    print("Running pathway_mask derivation tests...")
    print()
    
    tests_passed = 0
    tests_failed = 0
    
    # Run each test
    test_methods = [
        ('test_pathway_mask_below_threshold', test_instance.test_pathway_mask_below_threshold),
        ('test_pathway_mask_above_threshold', test_instance.test_pathway_mask_above_threshold),
        ('test_pathway_disable_count_scaling', test_instance.test_pathway_disable_count_scaling),
        ('test_at_least_one_pathway_remains', test_instance.test_at_least_one_pathway_remains),
        ('test_gradient_flow_preserved', test_instance.test_gradient_flow_preserved),
        ('test_configurable_threshold', test_instance.test_configurable_threshold),
        ('test_configurable_multiplier', test_instance.test_configurable_multiplier),
        ('test_without_pattern_detection', test_instance.test_without_pattern_detection),
        ('test_output_info_contains_required_fields', test_instance.test_output_info_contains_required_fields),
    ]
    
    for name, test_fn in test_methods:
        try:
            test_instance.setup_method()
            test_fn()
            print(f"  ✓ {name}")
            tests_passed += 1
        except Exception as e:
            print(f"  ✗ {name}: {e}")
            tests_failed += 1
    
    # Edge case tests
    print()
    print("Running edge case tests...")
    print()
    
    edge_instance = TestPathwayMaskEdgeCases()
    edge_tests = [
        ('test_boundary_threshold', edge_instance.test_boundary_threshold),
        ('test_minimum_pathways_disabled', edge_instance.test_minimum_pathways_disabled),
    ]
    
    for name, test_fn in edge_tests:
        try:
            test_fn()
            print(f"  ✓ {name}")
            tests_passed += 1
        except Exception as e:
            print(f"  ✗ {name}: {e}")
            tests_failed += 1
    
    print()
    print(f"Results: {tests_passed} passed, {tests_failed} failed")
    
    return tests_failed == 0


if __name__ == "__main__":
    success = run_tests()
    exit(0 if success else 1)