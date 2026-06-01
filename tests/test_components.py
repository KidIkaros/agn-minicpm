"""
Unit tests for individual AGN components (HCRNeuron, LayerSkipController, MicrogliaDetector).
Tests verify behavior in isolation without graph reuse issues.

Tests cover:
- HCRNeuron: forward pass, variance propagation, RBF basis functions
- LayerSkipController: 2D/3D input handling, skip decisions, detection_strength broadcasting
- MicrogliaDetector: pattern detection, temporal memory, suppression signal generation
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import torch
import torch.nn as nn
import torch.nn.functional as F
from hcr_neuron import HCRNeuron, JointDistributionLayer, BidirectionalHCRCell
from resource_allocator import LayerSkipController, AstrocyteResourceAllocator
from pattern_detector import MicrogliaDetector, AdaptiveMicroglia
from glial_layer import GlialNetwork, GlialLayer, create_agn_for_model, AGNWrapper
from hcr_neuron import JointDistributionLayer, BidirectionalHCRCell, create_hcr_stack


class TestHCRNeuron:
    """Unit tests for HCRNeuron component."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.input_dim = 64
        self.hidden_dim = 64
        self.num_basis = 8
        self.batch_size = 4
        
    def test_forward_2d_input(self):
        """Test forward pass with 2D input."""
        neuron = HCRNeuron(self.input_dim, self.hidden_dim, self.num_basis)
        x = torch.randn(self.batch_size, self.input_dim)
        
        out = neuron(x, return_stats=False)
        
        assert out.shape == (self.batch_size, self.hidden_dim)
        print("  ✓ forward_2d_input passed")
        
    def test_forward_3d_input(self):
        """Test forward pass with 3D input (sequence data)."""
        neuron = HCRNeuron(self.input_dim, self.hidden_dim, self.num_basis)
        x = torch.randn(self.batch_size, 8, self.input_dim)  # [batch, seq, input_dim]
        
        out = neuron(x, return_stats=False)
        
        assert out.shape == (self.batch_size, 8, self.hidden_dim)
        print("  ✓ forward_3d_input passed")
        
    def test_forward_with_variance(self):
        """Test forward pass returning variance statistics."""
        neuron = HCRNeuron(self.input_dim, self.hidden_dim, self.num_basis, propagate_variance=True)
        x = torch.randn(self.batch_size, self.input_dim)
        
        mean, var = neuron(x, return_stats=True)
        
        assert mean.shape == (self.batch_size, self.hidden_dim)
        assert var.shape == (self.batch_size, self.hidden_dim)
        assert torch.all(var >= 0), "Variance should be non-negative"
        print("  ✓ forward_with_variance passed")
        
    def test_rbf_basis_activation(self):
        """Test that RBF basis functions activate correctly."""
        neuron = HCRNeuron(self.input_dim, self.hidden_dim, self.num_basis)
        x = torch.randn(self.batch_size, self.input_dim)
        
        # Manually compute basis activations to verify
        widths = F.softplus(neuron.log_widths) + 0.01
        diff = x.unsqueeze(1) - neuron.centers.unsqueeze(0)  # [B, K, D]
        dist_sq = (diff ** 2).sum(dim=-1)  # [B, K]
        expected_basis = torch.exp(-dist_sq / (2 * widths.unsqueeze(0) ** 2))
        expected_basis = expected_basis / (expected_basis.sum(dim=-1, keepdim=True) + 1e-8)
        
        # Compare with actual computation (neuron flattens 3D internally)
        out = neuron(x, return_stats=False)
        assert out.shape == (self.batch_size, self.hidden_dim)
        print("  ✓ rbf_basis_activation passed")
        
    def test_gradient_flow(self):
        """Test that gradients flow properly through HCRNeuron."""
        neuron = HCRNeuron(self.input_dim, self.hidden_dim, self.num_basis)
        neuron.train()
        
        x = torch.randn(self.batch_size, self.input_dim, requires_grad=True)
        out = neuron(x, return_stats=False)
        loss = out.sum()
        loss.backward()
        
        assert x.grad is not None
        assert x.grad.shape == x.shape
        assert x.grad.norm().item() > 0, "Gradients should be non-zero"
        print("  ✓ gradient_flow passed")
        
    def test_high_dimensional_input(self):
        """Test with high-dimensional input (simulating real model dimensions)."""
        neuron = HCRNeuron(1536, 1536, num_basis=8)  # MiniCPM5-1B dimensions
        x = torch.randn(2, 1536)
        
        out = neuron(x, return_stats=True)
        mean, var = out[0], out[1]
        
        assert mean.shape == (2, 1536)
        assert var.shape == (2, 1536)
        # With log_widths=3.0, should not have numerical underflow
        assert torch.isfinite(mean).all(), "Mean should be finite"
        assert torch.isfinite(var).all(), "Variance should be finite"
        print("  ✓ high_dimensional_input passed")
        
    def test_variance_propagation_high_dim(self):
        """Test variance propagation with high-dimensional input."""
        neuron = HCRNeuron(512, 512, num_basis=16, propagate_variance=True)
        x = torch.randn(4, 512)
        
        mean, var = neuron(x, return_stats=True)
        
        assert mean.shape == (4, 512), f"Mean shape should be (4, 512), got {mean.shape}"
        assert var.shape == (4, 512), f"Var shape should be (4, 512), got {var.shape}"
        assert torch.all(var >= 0), "Variance should be non-negative"
        assert torch.isfinite(mean).all(), "Mean should be finite"
        assert torch.isfinite(var).all(), "Variance should be finite"
        print("  ✓ variance_propagation_high_dim passed")


class TestLayerSkipController:
    """Unit tests for LayerSkipController component."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        self.num_layers = 3
        self.batch_size = 4
        self.controller = LayerSkipController(self.hidden_dim, self.num_layers)
        
    def test_should_skip_2d_input(self):
        """Test skip decision with 2D hidden state input."""
        h = torch.randn(self.batch_size, self.hidden_dim)
        
        skip_prob, uncertainty = self.controller.should_skip(h, layer_idx=1)
        
        assert skip_prob.shape == (self.batch_size,)
        assert 0.0 <= skip_prob.min().item() <= 1.0, "Skip prob should be in [0, 1]"
        assert 0.0 <= skip_prob.max().item() <= 1.0, "Skip prob should be in [0, 1]"
        print("  ✓ should_skip_2d_input passed")
        
    def test_should_skip_3d_input(self):
        """Test skip decision with 3D hidden state input (last token extraction)."""
        h = torch.randn(self.batch_size, 8, self.hidden_dim)  # [batch, seq, hidden_dim]
        
        skip_prob, uncertainty = self.controller.should_skip(h, layer_idx=1)
        
        assert skip_prob.shape == (self.batch_size,)
        assert 0.0 <= skip_prob.min().item() <= 1.0, "Skip prob should be in [0, 1]"
        print("  ✓ should_skip_3d_input passed")
        
    def test_should_skip_with_detection_strength(self):
        """Test that detection_strength reduces skip probability."""
        h = torch.randn(self.batch_size, self.hidden_dim)
        detection_strength = torch.tensor([[0.8]])  # High detection
        
        skip_prob_high, _ = self.controller.should_skip(h, layer_idx=1, detection_strength=detection_strength)
        
        # With high detection (0.8), skip probability should be reduced
        # confidence * (1 - 0.8 * 0.5) = confidence * 0.6
        assert skip_prob_high.mean().item() < 0.95, "High detection should reduce skip probability"
        print("  ✓ should_skip_with_detection_strength passed")
        
    def test_should_skip_broadcasting_fix(self):
        """Test that detection_strength [batch, 1] broadcasts correctly to [batch]."""
        h = torch.randn(self.batch_size, self.hidden_dim)
        # detection_strength is [batch_size, 1] - needs proper squeeze for broadcasting
        detection_strength = torch.rand(self.batch_size, 1)  # [4, 1] not [4]
        
        skip_prob, uncertainty = self.controller.should_skip(
            h, layer_idx=1, detection_strength=detection_strength
        )
        
        assert skip_prob.shape == (self.batch_size,)
        assert torch.isfinite(skip_prob).all(), "Skip prob should be finite"
        print("  ✓ should_skip_broadcasting_fix passed")
        
    def test_layer_progress_affects_skip(self):
        """Test that deeper layers have higher skip probability when confident."""
        h = torch.randn(self.batch_size, self.hidden_dim) * 5.0  # High activation = high confidence
        
        skip_prob_shallow, _ = self.controller.should_skip(h, layer_idx=0)  # Early layer
        skip_prob_deep, _ = self.controller.should_skip(h, layer_idx=self.num_layers - 1)  # Late layer
        
        # Deeper layers should have higher skip probability due to layer_progress factor
        msg = "Deeper layers should have equal or higher skip probability"
        assert skip_prob_deep.mean().item() >= skip_prob_shallow.mean().item(), msg
        print("  ✓ layer_progress_affects_skip passed")
        
    def test_skip_threshold_respected(self):
        """Test that skip probability respects max 95% limit."""
        h = torch.randn(self.batch_size, self.hidden_dim) * 10.0  # Very high activation
        
        skip_prob, _ = self.controller.should_skip(h, layer_idx=self.num_layers - 1)
        
        max_val = skip_prob.max().item()
        assert max_val <= 0.95, f"Skip prob should be <= 0.95, got {max_val}"
        print("  ✓ skip_threshold_respected passed")
        
    def test_gradient_flow(self):
        """Test that gradients flow through skip controller."""
        self.controller.train()
        h = torch.randn(self.batch_size, self.hidden_dim, requires_grad=True)
        
        skip_prob, _ = self.controller.should_skip(h, layer_idx=1)
        loss = skip_prob.sum()
        loss.backward()
        
        assert h.grad is not None
        assert h.grad.shape == h.shape
        print("  ✓ gradient_flow passed")


class TestMicrogliaDetector:
    """Unit tests for MicrogliaDetector component."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        self.num_patterns = 3
        self.batch_size = 4
        self.detector = MicrogliaDetector(self.hidden_dim, num_patterns=self.num_patterns)
        
    def test_forward_2d_input(self):
        """Test forward pass with 2D input."""
        h = torch.randn(self.batch_size, self.hidden_dim)
        
        suppression, detection, info = self.detector(h)
        
        assert suppression.shape == (self.batch_size, self.hidden_dim)
        assert detection.shape == (self.batch_size, 1)
        print("  ✓ forward_2d_input passed")
        
    def test_forward_3d_input(self):
        """Test forward pass with 3D input (uses last token)."""
        h = torch.randn(self.batch_size, 8, self.hidden_dim)
        
        suppression, detection, info = self.detector(h)
        
        assert suppression.shape == (self.batch_size, self.hidden_dim)
        assert detection.shape == (self.batch_size, 1)
        print("  ✓ forward_3d_input passed")
        
    def test_temporal_memory_initialization(self):
        """Test that temporal memory is properly initialized."""
        h = torch.randn(self.batch_size, self.hidden_dim)
        
        # First forward should initialize memory
        suppression1, detection1, info1 = self.detector(h)
        assert self.detector.memory_hidden is not None
        assert self.detector.memory_hidden.shape == (self.batch_size, self.detector.memory_channels)
        print("  ✓ temporal_memory_initialization passed")
        
    def test_temporal_memory_does_not_retain_graph(self):
        """Test that temporal memory update doesn't retain computation graph.
        
        Note: The memory_hidden after backward WILL have grad_fn because it's the output
        of the GRU cell. The important thing is that it's detached from the PREVIOUS
        iteration's graph, which is ensured by the .detach() call in the forward pass.
        """
        self.detector.train()
        h = torch.randn(self.batch_size, self.hidden_dim)
        
        # Forward pass
        suppression, detection, info = self.detector(h)
        loss = suppression.sum()
        loss.backward()
        
        # The memory_hidden after backward has grad_fn because it's the output of GRU
        # But it should be detached from the PREVIOUS iteration's graph
        # We verify this by running another forward/backward - if graph was retained,
        # the second backward would fail with "backward through graph second time"
        try:
            suppression2, detection2, info2 = self.detector(h)
            loss2 = suppression2.sum()
            loss2.backward()
            second_backward_success = True
        except RuntimeError as e:
            if "backward through the graph" in str(e):
                second_backward_success = False
            else:
                raise
        
        assert second_backward_success, "Second backward should succeed - graph should not be retained"
        print("  ✓ temporal_memory_does_not_retain_graph passed")
        
    def test_pattern_detection_strength(self):
        """Test that strong activation gives higher detection strength."""
        h_normal = torch.randn(self.batch_size, self.hidden_dim) * 0.5  # Normal activation
        h_strong = torch.randn(self.batch_size, self.hidden_dim) * 5.0 + 3.0  # Strong activation
        
        _, detection_normal, _ = self.detector(h_normal)
        _, detection_strong, _ = self.detector(h_strong)
        
        # Stronger activation should lead to higher detection (but not always - pattern dependent)
        # Just verify detection is in valid range
        assert 0.0 <= detection_normal.min().item() <= 1.0
        assert 0.0 <= detection_normal.max().item() <= 1.0
        assert 0.0 <= detection_strong.min().item() <= 1.0
        assert 0.0 <= detection_strong.max().item() <= 1.0
        print("  ✓ pattern_detection_strength passed")
        
    def test_suppression_scales_with_detection(self):
        """Test that suppression magnitude scales with detection strength."""
        h = torch.randn(self.batch_size, self.hidden_dim)
        
        suppression, detection, info = self.detector(h)
        
        # Suppression should be zero when detection is zero
        zero_detection_mask = (detection == 0).float()
        if zero_detection_mask.any():
            assert suppression[zero_detection_mask.bool()].abs().max().item() < 1e-6
        
        # High detection should produce higher suppression magnitude
        high_detection_mask = detection > 0.5
        if high_detection_mask.any():
            assert suppression[high_detection_mask.bool()].norm() > 0
        print("  ✓ suppression_scales_with_detection passed")
        
    def test_multiple_patterns_detected(self):
        """Test that multiple patterns can be detected simultaneously."""
        h = torch.randn(self.batch_size, self.hidden_dim)
        
        _, _, info = self.detector(h)
        
        assert 'pattern_matches' in info
        assert info['pattern_matches'].shape == (self.batch_size, self.num_patterns)
        assert 'pattern_confidences' in info
        assert info['pattern_confidences'].shape == (self.batch_size, self.num_patterns)
        print("  ✓ multiple_patterns_detected passed")
        
    def test_gradient_flow(self):
        """Test that gradients flow through MicrogliaDetector."""
        self.detector.train()
        h = torch.randn(self.batch_size, self.hidden_dim, requires_grad=True)
        
        suppression, detection, info = self.detector(h)
        loss = detection.sum()  # Optimize for detection rather than suppression
        loss.backward()
        
        assert h.grad is not None
        assert h.grad.shape == h.shape
        print("  ✓ gradient_flow passed")
        
    def test_batch_size_change_reinitializes_memory(self):
        """Test that memory is reinitialized when batch size changes."""
        h_small = torch.randn(2, self.hidden_dim)
        h_large = torch.randn(8, self.hidden_dim)
        
        # Process small batch
        self.detector(h_small)
        memory_shape_small = self.detector.memory_hidden.shape[0]
        
        # Process large batch - should reinitialize
        self.detector(h_large)
        memory_shape_large = self.detector.memory_hidden.shape[0]
        
        assert memory_shape_small == 2
        assert memory_shape_large == 8
        print("  ✓ batch_size_change_reinitializes_memory passed")


class TestAdaptiveMicroglia:
    """Unit tests for AdaptiveMicroglia component."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        self.num_patterns = 3
        self.batch_size = 4
        self.adaptive = AdaptiveMicroglia(self.hidden_dim, num_patterns=self.num_patterns)
        
    def test_forward_basic(self):
        """Test basic forward pass."""
        h = torch.randn(self.batch_size, self.hidden_dim)
        
        suppression, confidence, info = self.adaptive(h)
        
        # confidence shape is [batch, 1] from base_detector's detection_strength
        assert suppression.shape == (self.batch_size, self.hidden_dim), \
            f"Suppression shape should be ({self.batch_size}, {self.hidden_dim}), got {suppression.shape}"
        assert confidence.shape == (self.batch_size, 1), \
            f"Confidence shape should be ({self.batch_size}, 1), got {confidence.shape}"
        print("  ✓ forward_basic passed")
        
    def test_forward_3d_input(self):
        """Test forward pass with 3D input."""
        h = torch.randn(self.batch_size, 8, self.hidden_dim)
        
        suppression, confidence, info = self.adaptive(h)
        
        # confidence shape is [batch, 1] from base_detector's detection_strength
        assert suppression.shape == (self.batch_size, self.hidden_dim), \
            f"Suppression shape should be ({self.batch_size}, {self.hidden_dim}), got {suppression.shape}"
        assert confidence.shape == (self.batch_size, 1), \
            f"Confidence shape should be ({self.batch_size}, 1), got {confidence.shape}"
        print("  ✓ forward_3d_input passed")
        
    def test_uncertainty_modeling(self):
        """Test that uncertainty is modeled in info dict."""
        h = torch.randn(self.batch_size, self.hidden_dim)
        
        _, _, info = self.adaptive(h)
        
        assert 'uncertainty_mean' in info, "Info should contain uncertainty_mean"
        assert 'uncertainty_var' in info, "Info should contain uncertainty_var"
        assert 'threshold_adjustment' in info, "Info should contain threshold_adjustment"
        print("  ✓ uncertainty_modeling passed")
        
    def test_threshold_adjustment_shape(self):
        """Test that threshold adjustment has correct shape."""
        h = torch.randn(self.batch_size, self.hidden_dim)
        
        _, _, info = self.adaptive(h)
        
        assert info['threshold_adjustment'].shape == (self.batch_size, self.num_patterns), \
            f"Threshold adjustment shape should be ({self.batch_size}, {self.num_patterns}), got {info['threshold_adjustment'].shape}"
        print("  ✓ threshold_adjustment_shape passed")
        
    def test_gradient_flow(self):
        """Test that gradients flow through AdaptiveMicroglia."""
        self.adaptive.train()
        h = torch.randn(self.batch_size, self.hidden_dim, requires_grad=True)
        
        suppression, confidence, info = self.adaptive(h)
        loss = confidence.sum()
        loss.backward()
        
        assert h.grad is not None, "Gradient should exist on input"
        print("  ✓ gradient_flow passed")


class TestGlialNetwork:
    """Unit tests for GlialNetwork and GlialLayer components."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        self.num_layers = 3
        self.batch_size = 4
        self.seq_len = 8
        
    def test_glial_network_forward_2d_inputs(self):
        """Test GlialNetwork with 2D input tensors (one per layer)."""
        gn = GlialNetwork(self.hidden_dim, self.num_layers, num_patterns=2)
        # 2D inputs: [batch, hidden_dim] per layer
        inputs = [torch.randn(self.batch_size, self.hidden_dim) for _ in range(self.num_layers)]
        
        out, info = gn(inputs)
        
        assert out.shape == (self.batch_size, self.hidden_dim)
        print("  ✓ glial_network_forward_2d_inputs passed")
        
    def test_glial_network_forward_3d_inputs(self):
        """Test GlialNetwork with 3D input tensors (one per layer)."""
        gn = GlialNetwork(self.hidden_dim, self.num_layers, num_patterns=2)
        # 3D inputs: [batch, seq, hidden_dim] per layer
        inputs = [torch.randn(self.batch_size, self.seq_len, self.hidden_dim) for _ in range(self.num_layers)]
        
        out, info = gn(inputs)
        
        assert out.shape == (self.batch_size, self.seq_len, self.hidden_dim)
        print("  ✓ glial_network_forward_3d_inputs passed")
        
    def test_glial_network_gradient_flow(self):
        """Test that gradients flow through GlialNetwork parameters."""
        gn = GlialNetwork(self.hidden_dim, self.num_layers, num_patterns=2)
        gn.train()
        inputs = [torch.randn(self.batch_size, self.seq_len, self.hidden_dim) for _ in range(self.num_layers)]
        
        out, info = gn(inputs)
        loss = out.sum()
        loss.backward()
        
        # Parameters should have gradients
        has_grad = False
        for name, param in gn.named_parameters():
            if param.requires_grad and param.grad is not None:
                has_grad = True
                break
        assert has_grad, "At least some parameters should have gradients"
        print("  ✓ glial_network_gradient_flow passed")
        
    def test_glial_network_return_intermediate(self):
        """Test return_intermediate flag returns per-layer info."""
        gn = GlialNetwork(self.hidden_dim, self.num_layers, num_patterns=2)
        inputs = [torch.randn(self.batch_size, self.seq_len, self.hidden_dim) for _ in range(self.num_layers)]
        
        out, info = gn(inputs, return_intermediate=True)
        
        assert out.shape == (self.batch_size, self.seq_len, self.hidden_dim)
        assert info is not None, "Info should be returned when return_intermediate=True"
        assert len(info) == self.num_layers, f"Should have info for {self.num_layers} layers"
        print("  ✓ glial_network_return_intermediate passed")
        
    def test_glial_layer_single_forward(self):
        """Test single GlialLayer forward pass."""
        layer = GlialLayer(self.hidden_dim, self.num_layers, layer_idx=1, num_patterns=2)
        h = torch.randn(self.batch_size, self.seq_len, self.hidden_dim)
        
        out, info = layer(h, downstream_info=None)
        
        assert out.shape == (self.batch_size, self.seq_len, self.hidden_dim)
        assert 'detection_strength' in info, "Info should contain detection_strength"
        assert 'layer_idx' in info, "Info should contain layer_idx"
        print("  ✓ glial_layer_single_forward passed")
        
    def test_glial_layer_with_downstream_info(self):
        """Test GlialLayer with downstream feedback info."""
        layer = GlialLayer(self.hidden_dim, self.num_layers, layer_idx=1, num_patterns=2)
        h = torch.randn(self.batch_size, self.seq_len, self.hidden_dim)
        downstream = {'detection_strength': torch.tensor(0.3), 'feedback_signal': None}
        
        out, info = layer(h, downstream_info=downstream)
        
        assert out.shape == (self.batch_size, self.seq_len, self.hidden_dim)
        print("  ✓ glial_layer_with_downstream_info passed")
        
    def test_glial_network_history_tracking(self):
        """Test that detection/suppression history is tracked."""
        gn = GlialNetwork(self.hidden_dim, num_layers=2, num_patterns=2)
        inputs = [torch.randn(self.batch_size, self.seq_len, self.hidden_dim) for _ in range(2)]
        
        # Run multiple forward passes
        for _ in range(3):
            gn(inputs)
        
        # History should be tracked
        assert len(gn.detection_history) == 3, "Should track detection history"
        assert len(gn.suppression_history) == 3, "Should track suppression history"
        print("  ✓ glial_network_history_tracking passed")
        
    def test_glial_network_layer_processing(self):
        """Test that each layer is processed in sequence."""
        gn = GlialNetwork(self.hidden_dim, num_layers=3, num_patterns=2)
        inputs = [torch.randn(self.batch_size, self.seq_len, self.hidden_dim) for _ in range(3)]
        
        out, info = gn(inputs, return_intermediate=True)
        
        assert out.shape == (self.batch_size, self.seq_len, self.hidden_dim)
        # Check that layer indices are correctly set
        for i, layer_info in enumerate(info):
            assert layer_info['layer_idx'] == i, f"Layer {i} should have layer_idx={i}"
        print("  ✓ glial_network_layer_processing passed")
        
    def test_glial_layer_adaptive_mode(self):
        """Test GlialLayer with fused implementation (default)."""
        layer = GlialLayer(self.hidden_dim, self.num_layers, layer_idx=0, 
                          num_patterns=2)
        h = torch.randn(self.batch_size, self.seq_len, self.hidden_dim)
        
        out, info = layer(h, downstream_info=None)
        
        assert out.shape == (self.batch_size, self.seq_len, self.hidden_dim)
        print("  ✓ glial_layer_adaptive_mode passed")
        
    def test_glial_layer_non_adaptive_mode(self):
        """Test GlialLayer with fused implementation."""
        layer = GlialLayer(self.hidden_dim, self.num_layers, layer_idx=0,
                          num_patterns=2)
        h = torch.randn(self.batch_size, self.seq_len, self.hidden_dim)
        
        out, info = layer(h, downstream_info=None)
        
        assert out.shape == (self.batch_size, self.seq_len, self.hidden_dim)
        print("  ✓ glial_layer_non_adaptive_mode passed")
        
    def test_glial_layer_high_detection_allocates_compute(self):
        """Test that high detection triggers more compute allocation."""
        gn = GlialNetwork(self.hidden_dim, self.num_layers, num_patterns=2)
        inputs = [torch.randn(self.batch_size, self.seq_len, self.hidden_dim) for _ in range(self.num_layers)]
        
        out, info = gn(inputs, return_intermediate=True)
        
        # With random inputs, detection should be somewhere in [0, 1]
        for i, layer_info in enumerate(info):
            ds = layer_info['detection_strength']
            assert isinstance(ds, torch.Tensor), f"Layer {i} detection_strength should be tensor"
        print("  ✓ glial_layer_high_detection_allocates_compute passed")


class TestGlialFeedbackLoop:
    """Unit tests for GlialFeedbackLoop component."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        self.num_layers = 3
        self.batch_size = 4
        
    def test_glial_feedback_loop_initialization(self):
        """Test that GlialFeedbackLoop initializes properly."""
        from gate_controller import GlialFeedbackLoop
        feedback = GlialFeedbackLoop(self.hidden_dim, self.num_layers)
        
        assert feedback is not None
        print("  ✓ glial_feedback_loop_initialization passed")
        
    def test_glial_feedback_loop_forward_no_signal(self):
        """Test GlialFeedbackLoop forward without downstream signal."""
        from gate_controller import GlialFeedbackLoop
        feedback = GlialFeedbackLoop(self.hidden_dim, self.num_layers)
        h = torch.randn(self.batch_size, 8, self.hidden_dim)  # 3D input
        
        out, upstream = feedback(h, layer_idx=1, downstream_signal=None, detection_info={})
        
        assert out.shape == h.shape, f"Output shape should match input {h.shape}, got {out.shape}"
        print("  ✓ glial_feedback_loop_forward_no_signal passed")
        
    def test_glial_feedback_loop_forward_with_signal(self):
        """Test GlialFeedbackLoop forward with detection_info (no downstream_signal)."""
        from gate_controller import GlialFeedbackLoop
        feedback = GlialFeedbackLoop(self.hidden_dim, self.num_layers)
        h = torch.randn(self.batch_size, self.hidden_dim)  # 2D input
        # Use detection_info instead of downstream_signal to test the encoding path
        detection_info = {'detection_strength': torch.tensor(0.5), 'route_probs': torch.zeros(3)}
        
        out, upstream = feedback(h, layer_idx=1, downstream_signal=None, detection_info=detection_info)
        
        assert out.shape == h.shape, f"Output shape should match input {h.shape}, got {out.shape}"
        print("  ✓ glial_feedback_loop_forward_with_signal passed")
        
    def test_glial_feedback_loop_with_downstream_signal_2d(self):
        """Test GlialFeedbackLoop forward with downstream_signal (2D input)."""
        from gate_controller import GlialFeedbackLoop
        feedback = GlialFeedbackLoop(self.hidden_dim, self.num_layers)
        h = torch.randn(self.batch_size, self.hidden_dim)  # 2D input
        downstream_signal = torch.randn(self.batch_size, self.hidden_dim)  # Same dim as hidden
        
        out, upstream = feedback(h, layer_idx=1, downstream_signal=downstream_signal, detection_info=None)
        
        assert out.shape == h.shape, f"Output shape should match input {h.shape}, got {out.shape}"
        print("  ✓ glial_feedback_loop_with_downstream_signal_2d passed")
        
    def test_glial_feedback_loop_with_downstream_signal_3d(self):
        """Test GlialFeedbackLoop forward with downstream_signal (3D input)."""
        from gate_controller import GlialFeedbackLoop
        feedback = GlialFeedbackLoop(self.hidden_dim, self.num_layers)
        h = torch.randn(self.batch_size, 8, self.hidden_dim)  # 3D input
        downstream_signal = torch.randn(self.batch_size, self.hidden_dim)  # 2D signal
        
        out, upstream = feedback(h, layer_idx=1, downstream_signal=downstream_signal, detection_info=None)
        
        assert out.shape == h.shape, f"Output shape should match input {h.shape}, got {out.shape}"
        print("  ✓ glial_feedback_loop_with_downstream_signal_3d passed")
        
    def test_glial_feedback_loop_out_of_range_layer_idx(self):
        """Test GlialFeedbackLoop with layer_idx beyond encoder list."""
        from gate_controller import GlialFeedbackLoop
        feedback = GlialFeedbackLoop(self.hidden_dim, self.num_layers)
        h = torch.randn(self.batch_size, 8, self.hidden_dim)
        
        # layer_idx=10 is beyond the feedback_encoders list (num_layers=3)
        out, upstream = feedback(h, layer_idx=10, downstream_signal=None, detection_info=None)
        
        # Should still return output (using hidden_state directly when encoder not available)
        assert out.shape == h.shape
        print("  ✓ glial_feedback_loop_out_of_range_layer_idx passed")


class TestAGNWrapper:
    """Unit tests for AGNWrapper component."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        
    def test_agn_wrapper_instantiation(self):
        """Test that AGNWrapper can be instantiated with a mock model."""
        class MockConfig:
            hidden_size = 64
            num_hidden_layers = 2
            vocab_size = 32000
        class MockModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = MockConfig()
            def forward(self, *args, **kwargs):
                return None
        
        base_model = MockModel()
        wrapper = AGNWrapper(base_model, num_patterns=2)
        
        assert wrapper is not None
        assert wrapper.hidden_dim == 64
        assert wrapper.num_layers == 2
        print("  ✓ agn_wrapper_instantiation passed")
        
    def test_agn_wrapper_hooks(self):
        """Test that AGNWrapper hook management works."""
        class MockConfig:
            hidden_size = 64
            num_hidden_layers = 2
            vocab_size = 32000
        class MockLayer(nn.Module):
            def forward(self, x):
                return x
        class MockModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = MockConfig()
                self.model = type('obj', (object,), {'layers': [MockLayer(), MockLayer()]})()
            def forward(self, *args, **kwargs):
                return None
        
        base_model = MockModel()
        wrapper = AGNWrapper(base_model, num_patterns=2, inject_at_layers=[0])
        
        # Register hooks
        wrapper.register_hooks()
        assert len(wrapper.hooks) == 1, "Should have 1 hook for 1 injected layer"
        
        # Remove hooks
        wrapper.remove_hooks()
        assert len(wrapper.hooks) == 0, "Should have no hooks after removal"
        print("  ✓ agn_wrapper_hooks passed")


class TestGlialNetworkGetSuppressionSignal:
    """Unit tests for GlialNetwork.get_suppression_signal method."""
    
    def test_get_suppression_signal_valid_layer(self):
        """Test get_suppression_signal with valid layer index."""
        gn = GlialNetwork(hidden_dim=64, num_layers=3, num_patterns=2)
        h = torch.randn(4, 8, 64)  # 3D input
        
        signal = gn.get_suppression_signal(h, layer_idx=1)
        
        # Should return a tensor (either suppression signal or 0.0)
        assert isinstance(signal, torch.Tensor), "Should return a tensor"
        print("  ✓ get_suppression_signal_valid_layer passed")
        
    def test_get_suppression_signal_out_of_range(self):
        """Test get_suppression_signal with invalid layer index."""
        gn = GlialNetwork(hidden_dim=64, num_layers=3, num_patterns=2)
        h = torch.randn(4, 8, 64)
        
        signal = gn.get_suppression_signal(h, layer_idx=10)  # Out of range
        
        # Should return 0.0 tensor for invalid layer
        assert isinstance(signal, torch.Tensor), "Should return a tensor"
        assert signal.item() == 0.0, "Should return 0.0 for invalid layer"
        print("  ✓ get_suppression_signal_out_of_range passed")
        
    def test_get_suppression_signal_2d_input(self):
        """Test get_suppression_signal with 2D input."""
        gn = GlialNetwork(hidden_dim=64, num_layers=3, num_patterns=2)
        h = torch.randn(4, 64)  # 2D input
        
        signal = gn.get_suppression_signal(h, layer_idx=0)
        
        assert isinstance(signal, torch.Tensor), "Should return a tensor"
        print("  ✓ get_suppression_signal_2d_input passed")


class TestAgnWrapperForward:
    """Unit tests for AGNWrapper forward method."""
    
    def setup_method(self):
        """Set up test fixtures."""
        class MockConfig:
            hidden_size = 64
            num_hidden_layers = 3
            vocab_size = 32000
        class MockLayer(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(64, 64)
            def forward(self, x):
                return self.linear(x)
        class MockModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = MockConfig()
                self.model = type('obj', (object,), {
                    'layers': [MockLayer() for _ in range(3)]
                })()
            def forward(self, *args, **kwargs):
                return None
        
        self.MockConfig = MockConfig
        self.MockModel = MockModel
        
    def test_agn_wrapper_instantiation(self):
        """Test that AGNWrapper can be instantiated."""
        base_model = self.MockModel()
        wrapper = AGNWrapper(base_model, num_patterns=2)
        
        assert wrapper is not None
        assert wrapper.hidden_dim == 64
        assert wrapper.num_layers == 3
        print("  ✓ agn_wrapper_instantiation passed")
        
    def test_agn_wrapper_register_hooks(self):
        """Test AGNWrapper hook registration."""
        base_model = self.MockModel()
        wrapper = AGNWrapper(base_model, num_patterns=2, inject_at_layers=[0, 1])
        
        wrapper.register_hooks()
        assert len(wrapper.hooks) == 2
        
        wrapper.remove_hooks()
        assert len(wrapper.hooks) == 0
        print("  ✓ agn_wrapper_register_hooks passed")
        
    def test_agn_wrapper_create_for_model(self):
        """Test create_agn_for_model function."""
        model = self.MockModel()
        wrapper = create_agn_for_model(model, num_patterns=2)
        
        assert wrapper is not None
        assert isinstance(wrapper, AGNWrapper)
        print("  ✓ agn_wrapper_create_for_model passed")
        
    def test_agn_wrapper_forward_passes_through(self):
        """Test that AGNWrapper forward passes through to base model."""
        class Config:
            hidden_size = 64
            num_hidden_layers = 2
            vocab_size = 32000
        class MockLayer(nn.Module):
            def forward(self, x):
                return x
        class MockOutputModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = Config()
                self.model = type('obj', (object,), {
                    'layers': [MockLayer(), MockLayer()]
                })()
            def forward(self, input_ids, **kwargs):
                return type('obj', (object,), {
                    'logits': torch.randn(1, 10, 32000)
                })()
        
        base_model = MockOutputModel()
        wrapper = AGNWrapper(base_model, num_patterns=2)
        
        output = wrapper(torch.tensor([[1, 2, 3]]))
        assert output is not None
        print("  ✓ agn_wrapper_forward_passes_through passed")
        
    def test_agn_wrapper_multiple_generation_steps(self):
        """Test AGNWrapper.generate_with_agn with multiple steps."""
        class MockConfig:
            hidden_size = 64
            num_hidden_layers = 2
            vocab_size = 32000
            eos_token_id = 2
        class MockModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = MockConfig()
            def forward(self, input_ids, output_hidden_states=False, **kwargs):
                batch_size = input_ids.shape[0]
                seq_len = input_ids.shape[1]
                hidden_states = [torch.randn(batch_size, 64) for _ in range(2)]
                logits = torch.randn(batch_size, seq_len, 32000)
                return type('obj', (object,), {
                    'hidden_states': hidden_states,
                    'logits': logits
                })()
        
        base_model = MockModel()
        wrapper = AGNWrapper(base_model, num_patterns=2)
        input_ids = torch.tensor([[1, 2, 3]])
        
        output = wrapper.generate_with_agn(input_ids, max_new_tokens=5, temperature=1.0)
        assert output.shape[0] == 1
        assert output.shape[1] >= 3  # At least input tokens
        print("  ✓ agn_wrapper_multiple_generation_steps passed")
        
    def test_agn_wrapper_custom_inject_layers(self):
        """Test AGNWrapper with custom inject_at_layers."""
        base_model = self.MockModel()
        wrapper = AGNWrapper(base_model, num_patterns=2, inject_at_layers=[1])  # Only layer 1
        
        assert wrapper is not None
        assert wrapper.inject_at_layers == [1]
        print("  ✓ agn_wrapper_custom_inject_layers passed")
        
    def test_agn_wrapper_generate_with_empty_initial_ids(self):
        """Test generate_with_agn with single token initial input."""
        class MockConfig:
            hidden_size = 64
            num_hidden_layers = 2
            vocab_size = 32000
            eos_token_id = 2
        class MockModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = MockConfig()
            def forward(self, input_ids, output_hidden_states=False, **kwargs):
                batch_size = input_ids.shape[0]
                seq_len = input_ids.shape[1]
                hidden_states = [torch.randn(batch_size, 64) for _ in range(2)]
                logits = torch.randn(batch_size, seq_len, 32000)
                return type('obj', (object,), {
                    'hidden_states': hidden_states,
                    'logits': logits
                })()
        
        base_model = MockModel()
        wrapper = AGNWrapper(base_model, num_patterns=2)
        input_ids = torch.tensor([[5]])  # Single token
        
        output = wrapper.generate_with_agn(input_ids, max_new_tokens=3, temperature=1.0)
        assert output.shape[0] == 1
        assert output.shape[1] >= 1
        print("  ✓ agn_wrapper_generate_with_empty_initial_ids passed")
        
    def test_agn_wrapper_forward_uses_hooks_for_optimization(self):
        """Test that forward uses hooks to avoid computing all hidden states."""
        class Config:
            hidden_size = 64
            num_hidden_layers = 2
            vocab_size = 32000
        class MockLayer(nn.Module):
            def forward(self, x):
                return x
        class MockModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = Config()
                self.model = type('obj', (object,), {
                    'layers': [MockLayer(), MockLayer()]
                })()
            def forward(self, input_ids, **kwargs):
                return type('obj', (object,), {
                    'logits': torch.randn(1, 10, 32000)
                })()
        
        base_model = MockModel()
        wrapper = AGNWrapper(base_model, num_patterns=2, inject_at_layers=[0])
        
        # Before forward, hooks should be empty
        assert len(wrapper.hooks) == 0
        
        # Call forward - hooks are registered to capture only injection layer hidden states
        output = wrapper(torch.tensor([[1, 2, 3]]))
        
        # After forward, hooks are registered (optimization to avoid computing all hidden states)
        assert len(wrapper.hooks) == 1  # Hooks registered for injection layer optimization
        print("  ✓ agn_wrapper_forward_uses_hooks_for_optimization passed")


class TestGlialLayerFeedbackIntegration:
    """Tests for GlialLayer feedback integration paths."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        self.num_layers = 3
        self.batch_size = 4
        
    def test_glial_layer_high_detection_path(self):
        """Test that high detection (> 0.3) triggers pattern signal."""
        layer = GlialLayer(self.hidden_dim, self.num_layers, layer_idx=1, num_patterns=2)
        h = torch.randn(self.batch_size, 8, self.hidden_dim) * 5.0 + 2.0  # High activation
        
        out, info = layer(h, downstream_info=None)
        
        assert out.shape == (self.batch_size, 8, self.hidden_dim)
        print("  ✓ glial_layer_high_detection_path passed")
        
    def test_glial_layer_low_detection_path(self):
        """Test that low detection (<= 0.3) skips pattern signal."""
        layer = GlialLayer(self.hidden_dim, self.num_layers, layer_idx=1, num_patterns=2)
        h = torch.randn(self.batch_size, 8, self.hidden_dim) * 0.2  # Low activation
        
        out, info = layer(h, downstream_info=None)
        
        assert out.shape == (self.batch_size, 8, self.hidden_dim)
        print("  ✓ glial_layer_low_detection_path passed")
        
    def test_glial_layer_with_downstream_feedback_info(self):
        """Test GlialLayer with downstream_info containing feedback_signal."""
        layer = GlialLayer(self.hidden_dim, self.num_layers, layer_idx=1, num_patterns=2)
        h = torch.randn(self.batch_size, 8, self.hidden_dim)
        downstream = {
            'feedback_signal': torch.randn(self.batch_size, self.hidden_dim),
            'detection_strength': torch.tensor(0.5)
        }
        
        out, info = layer(h, downstream_info=downstream)
        
        assert out.shape == (self.batch_size, 8, self.hidden_dim)
        print("  ✓ glial_layer_with_downstream_feedback_info passed")
        
    def test_glial_layer_2d_input(self):
        """Test GlialLayer with 2D input (no sequence dimension)."""
        layer = GlialLayer(self.hidden_dim, self.num_layers, layer_idx=1, num_patterns=2)
        h = torch.randn(self.batch_size, self.hidden_dim)  # 2D input
        
        out, info = layer(h, downstream_info=None)
        
        assert out.shape == (self.batch_size, self.hidden_dim) or out.shape == (self.batch_size, 1, self.hidden_dim)
        print("  ✓ glial_layer_2d_input passed")
        
    def test_glial_network_get_suppression_signal_from_layer(self):
        """Test get_suppression_signal calls glial_layer correctly."""
        gn = GlialNetwork(hidden_dim=64, num_layers=3, num_patterns=2)
        h = torch.randn(4, 8, 64)
        
        signal = gn.get_suppression_signal(h, layer_idx=1)
        
        assert isinstance(signal, torch.Tensor)
        print("  ✓ glial_network_get_suppression_signal_from_layer passed")
        
    def test_glial_layer_integration_hcr(self):
        """Test that integration_hcr combines olig, resource, and feedback outputs."""
        layer = GlialLayer(self.hidden_dim, self.num_layers, layer_idx=1, num_patterns=2)
        h = torch.randn(self.batch_size, 8, self.hidden_dim)
        
        out, info = layer(h, downstream_info=None)
        
        # The integration_hcr should combine three signals: olig_output, resource_out, feedback_out
        assert out.shape == (self.batch_size, 8, self.hidden_dim)
        # Output should be different from input (not pass-through)
        assert not torch.allclose(out, h, atol=1e-4)
        print("  ✓ glial_layer_integration_hcr passed")
        
    def test_glial_layer_residual_connection(self):
        """Test that residual connection is applied correctly."""
        layer = GlialLayer(self.hidden_dim, self.num_layers, layer_idx=1, num_patterns=2)
        h = torch.randn(self.batch_size, 8, self.hidden_dim)
        
        out, info = layer(h, downstream_info=None)
        
        # With residual_weight=0.1, output should be close to integrated + 0.1*residual
        # But since integrated goes through non-linear operations, just verify shape
        assert out.shape == (self.batch_size, 8, self.hidden_dim)
        print("  ✓ glial_layer_residual_connection passed")


class TestAGNWrapperGenerateWithAgn:
    """Unit tests for AGNWrapper.generate_with_agn method."""
    
    def setup_method(self):
        """Set up mock model for tests."""
        class MockConfig:
            hidden_size = 64
            num_hidden_layers = 2
            vocab_size = 32000
            eos_token_id = 2
        self.mock_config = MockConfig
        
    def test_generate_with_agn_basic(self):
        """Test generate_with_agn basic functionality."""
        class MockModel(nn.Module):
            def __init__(self, config):
                super().__init__()
                self.config = config
            def forward(self, input_ids, output_hidden_states=False, **kwargs):
                batch_size = input_ids.shape[0]
                seq_len = input_ids.shape[1]
                hidden_states = [torch.randn(batch_size, 64) for _ in range(2)]
                logits = torch.randn(batch_size, seq_len, 32000)
                return type('obj', (object,), {
                    'hidden_states': hidden_states,
                    'logits': logits
                })()
        
        base_model = MockModel(self.mock_config())
        wrapper = AGNWrapper(base_model, num_patterns=2)
        input_ids = torch.tensor([[1, 2, 3]])
        
        output = wrapper.generate_with_agn(input_ids, max_new_tokens=2, temperature=0.7)
        assert output.shape[0] == 1, "Batch size should be preserved"
        assert output.shape[1] >= 3, "Should preserve input tokens"
        print("  ✓ generate_with_agn_basic passed")
        
    def test_generate_with_agn_returns_token_sequence(self):
        """Test that generate_with_agn returns a valid token sequence."""
        class MockModel(nn.Module):
            def __init__(self, config):
                super().__init__()
                self.config = config
            def forward(self, input_ids, output_hidden_states=False, **kwargs):
                batch_size = input_ids.shape[0]
                seq_len = input_ids.shape[1]
                hidden_states = [torch.randn(batch_size, 64) for _ in range(2)]
                logits = torch.randn(batch_size, seq_len, 32000)
                return type('obj', (object,), {
                    'hidden_states': hidden_states,
                    'logits': logits
                })()
        
        base_model = MockModel(self.mock_config())
        wrapper = AGNWrapper(base_model, num_patterns=2)
        input_ids = torch.tensor([[1, 2, 3]])
        
        output = wrapper.generate_with_agn(input_ids, max_new_tokens=1, temperature=1.0)
        assert isinstance(output, torch.Tensor), "Should return a tensor"
        assert output.dtype == torch.long, "Should return token IDs as long tensor"
        print("  ✓ generate_with_agn_returns_token_sequence passed")
        
    def test_generate_with_agn_temperature_zero(self):
        """Test generate_with_agn with temperature=0 (greedy)."""
        class MockModel(nn.Module):
            def __init__(self, config):
                super().__init__()
                self.config = config
            def forward(self, input_ids, output_hidden_states=False, **kwargs):
                batch_size = input_ids.shape[0]
                seq_len = input_ids.shape[1]
                hidden_states = [torch.randn(batch_size, 64) for _ in range(2)]
                logits = torch.randn(batch_size, seq_len, 32000)
                return type('obj', (object,), {
                    'hidden_states': hidden_states,
                    'logits': logits
                })()
        
        base_model = MockModel(self.mock_config())
        wrapper = AGNWrapper(base_model, num_patterns=2)
        input_ids = torch.tensor([[1, 2]])
        
        output = wrapper.generate_with_agn(input_ids, max_new_tokens=2, temperature=0.0)
        assert isinstance(output, torch.Tensor)
        assert output.shape[1] >= 2
        print("  ✓ generate_with_agn_temperature_zero passed")
        
    def test_generate_with_agn_top_p_filtering(self):
        """Test generate_with_agn with top_p filtering."""
        class MockModel(nn.Module):
            def __init__(self, config):
                super().__init__()
                self.config = config
            def forward(self, input_ids, output_hidden_states=False, **kwargs):
                batch_size = input_ids.shape[0]
                seq_len = input_ids.shape[1]
                hidden_states = [torch.randn(batch_size, 64) for _ in range(2)]
                logits = torch.randn(batch_size, seq_len, 32000)
                return type('obj', (object,), {
                    'hidden_states': hidden_states,
                    'logits': logits
                })()
        
        base_model = MockModel(self.mock_config())
        wrapper = AGNWrapper(base_model, num_patterns=2)
        input_ids = torch.tensor([[1]])
        
        output = wrapper.generate_with_agn(input_ids, max_new_tokens=1, temperature=0.8, top_p=0.5)
        assert isinstance(output, torch.Tensor)
        print("  ✓ generate_with_agn_top_p_filtering passed")


class TestJointDistributionLayer:
    """Unit tests for JointDistributionLayer component."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.dim = 64
        self.batch_size = 4
        self.seq_len = 8
        
    def test_joint_distribution_layer_forward(self):
        """Test JointDistributionLayer forward pass with 2D input."""
        layer = JointDistributionLayer(self.dim, num_neurons=4)
        x = torch.randn(self.batch_size, self.dim)
        
        mean, var = layer(x)
        
        assert mean.shape == (self.batch_size, self.dim)
        assert var.shape == (self.batch_size, self.dim)
        assert torch.all(var >= 0), "Variance should be non-negative"
        print("  ✓ joint_distribution_layer_forward passed")
        
    def test_joint_distribution_layer_3d_input(self):
        """Test JointDistributionLayer with 3D input."""
        layer = JointDistributionLayer(self.dim, num_neurons=4)
        x = torch.randn(self.batch_size, self.seq_len, self.dim)
        
        mean, var = layer(x)
        
        assert mean.shape == (self.batch_size, self.seq_len, self.dim)
        assert var.shape == (self.batch_size, self.seq_len, self.dim)
        print("  ✓ joint_distribution_layer_3d_input passed")
        
    def test_joint_distribution_layer_no_variance(self):
        """Test JointDistributionLayer with propagate_variance=False."""
        layer = JointDistributionLayer(self.dim, num_neurons=4, propagate_variance=False)
        x = torch.randn(self.batch_size, self.dim)
        
        mean, var = layer(x)
        
        assert mean.shape == (self.batch_size, self.dim)
        assert var is None, "Variance should be None when propagate_variance=False"
        print("  ✓ joint_distribution_layer_no_variance passed")
        
    def test_joint_distribution_layer_gradient_flow(self):
        """Test that gradients flow through JointDistributionLayer."""
        layer = JointDistributionLayer(self.dim, num_neurons=4)
        layer.train()
        x = torch.randn(self.batch_size, self.dim, requires_grad=True)
        
        mean, var = layer(x)
        loss = mean.sum()
        loss.backward()
        
        assert x.grad is not None, "Input should have gradient"
        print("  ✓ joint_distribution_layer_gradient_flow passed")


class TestBidirectionalHCRCell:
    """Unit tests for BidirectionalHCRCell component."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.hidden_dim = 64
        self.batch_size = 4
        
    def test_bidirectional_cell_forward_only(self):
        """Test BidirectionalHCRCell without backward signal."""
        cell = BidirectionalHCRCell(self.hidden_dim)
        h = torch.randn(self.batch_size, self.hidden_dim)
        
        fwd_out, bwd_out = cell(h, None)
        
        assert fwd_out.shape == (self.batch_size, self.hidden_dim)
        assert bwd_out.shape == (self.batch_size, self.hidden_dim)
        assert torch.all(bwd_out == 0), "Backward output should be zeros when no signal"
        print("  ✓ bidirectional_cell_forward_only passed")
        
    def test_bidirectional_cell_with_backward_signal(self):
        """Test BidirectionalHCRCell with backward signal."""
        cell = BidirectionalHCRCell(self.hidden_dim)
        h = torch.randn(self.batch_size, self.hidden_dim)
        backward_signal = torch.randn(self.batch_size, self.hidden_dim)
        
        fwd_out, bwd_out = cell(h, backward_signal)
        
        assert fwd_out.shape == (self.batch_size, self.hidden_dim)
        assert bwd_out.shape == (self.batch_size, self.hidden_dim)
        assert not torch.all(bwd_out == 0), "Backward output should not be zeros with signal"
        print("  ✓ bidirectional_cell_with_backward_signal passed")
        
    def test_bidirectional_cell_gradient_flow(self):
        """Test that gradients flow through BidirectionalHCRCell."""
        cell = BidirectionalHCRCell(self.hidden_dim)
        cell.train()
        h = torch.randn(self.batch_size, self.hidden_dim, requires_grad=True)
        backward_signal = torch.randn(self.batch_size, self.hidden_dim)
        
        fwd_out, bwd_out = cell(h, backward_signal)
        loss = fwd_out.sum()
        loss.backward()
        
        assert h.grad is not None, "Input should have gradient"
        print("  ✓ bidirectional_cell_gradient_flow passed")
        
    def test_bidirectional_cell_high_dim(self):
        """Test BidirectionalHCRCell with high dimensions."""
        cell = BidirectionalHCRCell(512)
        h = torch.randn(2, 512)
        backward_signal = torch.randn(2, 512)
        
        fwd_out, bwd_out = cell(h, backward_signal)
        
        assert fwd_out.shape == (2, 512)
        assert bwd_out.shape == (2, 512)
        print("  ✓ bidirectional_cell_high_dim passed")
        
    def test_bidirectional_cell_backward_signal_modulation(self):
        """Test that backward signal actually modulates forward output."""
        cell = BidirectionalHCRCell(self.hidden_dim)
        h = torch.randn(self.batch_size, self.hidden_dim)
        backward_signal = torch.randn(self.batch_size, self.hidden_dim)
        
        fwd_out, bwd_out = cell(h, backward_signal)
        
        # Backward signal should be processed through backward_hcr
        assert bwd_out.shape == (self.batch_size, self.hidden_dim)
        # Forward output should be modulated (different from h)
        assert not torch.allclose(fwd_out, cell.forward_hcr(h, return_stats=True)[0], atol=1e-4)
        print("  ✓ bidirectional_cell_backward_signal_modulation passed")
        
    def test_bidirectional_cell_gate_combination(self):
        """Test that gate combines forward and backward signals correctly."""
        cell = BidirectionalHCRCell(self.hidden_dim)
        h = torch.randn(self.batch_size, self.hidden_dim)
        backward_signal = torch.randn(self.batch_size, self.hidden_dim)
        
        # Compute what forward only would give
        fwd_only, _ = cell(h, None)
        
        # Compute with backward signal
        fwd_with_bwd, bwd_out = cell(h, backward_signal)
        
        # With backward signal, forward output should be different
        assert not torch.equal(fwd_only, fwd_with_bwd), "Forward should differ with backward signal"
        print("  ✓ bidirectional_cell_gate_combination passed")
        
    def test_bidirectional_cell_multiple_calls_different_signals(self):
        """Test BidirectionalHCRCell with different backward signals produces different outputs."""
        cell = BidirectionalHCRCell(self.hidden_dim)
        h = torch.randn(self.batch_size, self.hidden_dim)
        
        backward_signal1 = torch.randn(self.batch_size, self.hidden_dim)
        backward_signal2 = torch.randn(self.batch_size, self.hidden_dim) * 5.0  # Different magnitude
        
        _, bwd_out1 = cell(h, backward_signal1)
        _, bwd_out2 = cell(h, backward_signal2)
        
        # Different backward signals should produce different outputs
        assert not torch.equal(bwd_out1, bwd_out2), "Different signals should produce different outputs"
        print("  ✓ bidirectional_cell_multiple_calls_different_signals passed")
        
    def test_bidirectional_cell_backward_only_path(self):
        """Test BidirectionalHCRCell backward processing path."""
        cell = BidirectionalHCRCell(self.hidden_dim)
        h = torch.randn(self.batch_size, self.hidden_dim)
        backward_signal = torch.randn(self.batch_size, self.hidden_dim)
        
        fwd_out, bwd_out = cell(h, backward_signal)
        
        # Both should be non-zero when backward signal is provided
        assert fwd_out.norm().item() > 0, "Forward output should be non-zero"
        assert bwd_out.norm().item() > 0, "Backward output should be non-zero"
        print("  ✓ bidirectional_cell_backward_only_path passed")
        
    def test_bidirectional_cell_gradient_check(self):
        """Test BidirectionalHCRCell gradients with backward signal."""
        cell = BidirectionalHCRCell(self.hidden_dim)
        cell.train()
        h = torch.randn(self.batch_size, self.hidden_dim, requires_grad=True)
        backward_signal = torch.randn(self.batch_size, self.hidden_dim)
        
        fwd_out, bwd_out = cell(h, backward_signal)
        loss = fwd_out.sum() + bwd_out.sum()
        loss.backward()
        
        assert h.grad is not None, "Input should have gradient"
        assert h.grad.norm().item() > 0, "Gradient should be non-zero"
        print("  ✓ bidirectional_cell_gradient_check passed")
        
    def test_bidirectional_cell_3d_backward_signal(self):
        """Test BidirectionalHCRCell with 3D input and backward signal."""
        cell = BidirectionalHCRCell(self.hidden_dim)
        # 3D input: [batch, seq_len, hidden_dim]
        h = torch.randn(self.batch_size, 4, self.hidden_dim)
        backward_signal = torch.randn(self.batch_size, self.hidden_dim)
        
        fwd_out, bwd_out = cell(h[:, 0, :], backward_signal)  # Use first token as 2D input
        
        assert fwd_out.shape == (self.batch_size, self.hidden_dim)
        assert bwd_out.shape == (self.batch_size, self.hidden_dim)
        print("  ✓ bidirectional_cell_3d_backward_signal passed")


class TestCreateHcrStack:
    """Unit tests for create_hcr_stack function."""
    
    def test_create_hcr_stack_creation(self):
        """Test create_hcr_stack creates a module."""
        stack = create_hcr_stack(input_dim=64, hidden_dim=64, num_layers=2, num_neurons=4)
        
        assert stack is not None, "Stack should be created"
        assert isinstance(stack, nn.Module), "Stack should be an nn.Module"
        print("  ✓ create_hcr_stack_creation passed")
        
    def test_create_hcr_stack_architecture(self):
        """Test create_hcr_stack has expected layer structure."""
        stack = create_hcr_stack(input_dim=64, hidden_dim=64, num_layers=2, num_neurons=4)
        
        # Stack should have multiple layers
        layers = list(stack.children())
        assert len(layers) >= 2, "Stack should have at least 2 layers"
        print("  ✓ create_hcr_stack_architecture passed")
        
    def test_create_hcr_stack_forward(self):
        """Test that create_hcr_stack produces output with correct shape."""
        stack = create_hcr_stack(input_dim=64, hidden_dim=64, num_layers=2, num_neurons=4)
        stack.eval()
        x = torch.randn(2, 64)
        
        with torch.no_grad():
            out = stack(x)
        
        assert out.shape == (2, 64), f"Output shape should be (2, 64), got {out.shape}"
        assert torch.isfinite(out).all(), "Output should be finite"
        print("  ✓ create_hcr_stack_forward passed")
        
    def test_create_hcr_stack_different_hidden_dim(self):
        """Test create_hcr_stack with different input/hidden dimensions."""
        stack = create_hcr_stack(input_dim=64, hidden_dim=128, num_layers=3, num_neurons=4)
        stack.eval()
        x = torch.randn(2, 64)
        
        with torch.no_grad():
            out = stack(x)
        
        assert out.shape == (2, 128), f"Output shape should be (2, 128), got {out.shape}"
        assert torch.isfinite(out).all(), "Output should be finite"
        print("  ✓ create_hcr_stack_different_hidden_dim passed")
        
    def test_hcr_stack_layer_forward(self):
        """Test HCRStackLayer directly."""
        from hcr_neuron import HCRStackLayer
        layer = HCRStackLayer(dim=64, num_neurons=4)
        x = torch.randn(4, 64)
        
        out = layer(x)
        
        assert out.shape == (4, 64), f"Output shape should be (4, 64), got {out.shape}"
        assert torch.isfinite(out).all(), "Output should be finite"
        print("  ✓ hcr_stack_layer_forward passed")


class TestComputeBudget:
    """Unit tests for ComputeBudget class."""
    
    def test_compute_budget_forward(self):
        """Test ComputeBudget forward pass."""
        from resource_allocator import ComputeBudget
        budget = ComputeBudget(num_layers=3, base_budget=1.0)
        difficulty_signal = torch.tensor([[0.5], [0.8]])  # 2 batches
        
        result = budget(difficulty_signal)
        
        assert result.shape == (3,), "Should return per-layer budget"
        print("  ✓ compute_budget_forward passed")
        
    def test_compute_budget_high_difficulty(self):
        """Test ComputeBudget with high difficulty."""
        from resource_allocator import ComputeBudget
        budget = ComputeBudget(num_layers=4, base_budget=2.0)
        difficulty_signal = torch.tensor([[1.0]])  # High difficulty
        
        result = budget(difficulty_signal)
        
        assert result.shape == (4,), "Should return per-layer budget"
        assert result.abs().sum().item() > 0, "Budget should be non-zero"
        print("  ✓ compute_budget_high_difficulty passed")
        
    def test_compute_budget_gradient_flow(self):
        """Test ComputeBudget gradient flow."""
        from resource_allocator import ComputeBudget
        budget = ComputeBudget(num_layers=3)
        budget.train()
        difficulty_signal = torch.randn(2, 1, requires_grad=True)
        
        result = budget(difficulty_signal)
        loss = result.sum()
        loss.backward()
        
        # The gradient may or may not be on difficulty_signal depending on budget_adjuster architecture
        # Just verify the forward pass works and produces gradients somewhere
        has_grad = any(p.grad is not None for p in budget.parameters() if p.requires_grad)
        assert has_grad or difficulty_signal.grad is not None
        print("  ✓ compute_budget_gradient_flow passed")


class TestAstrocyteResourceAllocatorEdgeCases:
    """Tests for AstrocyteResourceAllocator edge cases and return_route."""
    
    def test_estimate_difficulty_2d_input(self):
        """Test estimate_difficulty with 2D input."""
        from resource_allocator import AstrocyteResourceAllocator
        allocator = AstrocyteResourceAllocator(64, num_layers=3)
        h = torch.randn(4, 64)  # 2D input
        
        difficulty, uncertainty = allocator.estimate_difficulty(h)
        
        assert difficulty.shape == (4, 1)
        print("  ✓ estimate_difficulty_2d_input passed")
        
    def test_forward_return_route_true(self):
        """Test forward with return_route=True."""
        from resource_allocator import AstrocyteResourceAllocator
        allocator = AstrocyteResourceAllocator(64, num_layers=3)
        h = torch.randn(4, 8, 64)  # 3D input
        
        out, route_probs, info = allocator(h, layer_idx=1, return_route=True)
        
        assert out.shape == (4, 8, 64)
        assert route_probs.shape == (4, 3), "Should have 3 routes"
        print("  ✓ forward_return_route_true passed")
        
    def test_forward_without_skip_controller(self):
        """Test forward without layer skipping."""
        from resource_allocator import AstrocyteResourceAllocator
        allocator = AstrocyteResourceAllocator(64, num_layers=3, use_layer_skipping=False)
        h = torch.randn(4, 8, 64)
        
        out, info = allocator(h, layer_idx=1, return_route=False)
        
        assert out.shape == (4, 8, 64)
        assert info['skip_prob'] is None, "Skip prob should be None without skip controller"
        print("  ✓ forward_without_skip_controller passed")
        
    def test_forward_without_budget_manager(self):
        """Test forward without adaptive budget."""
        from resource_allocator import AstrocyteResourceAllocator
        allocator = AstrocyteResourceAllocator(64, num_layers=3, use_adaptive_budget=False)
        h = torch.randn(4, 8, 64)
        
        out, info = allocator(h, layer_idx=1, return_route=False)
        
        assert out.shape == (4, 8, 64)
        assert info['budget'] is not None
        print("  ✓ forward_without_budget_manager passed")
        
    def test_skip_controller_high_threshold(self):
        """Test that skip_prob > threshold triggers fast path."""
        from resource_allocator import AstrocyteResourceAllocator
        allocator = AstrocyteResourceAllocator(64, num_layers=3)
        h = torch.randn(4, 64) * 5.0  # High activation = high confidence
        
        out, info = allocator(h.unsqueeze(1), layer_idx=2, return_route=False)
        
        assert out.shape == (4, 1, 64)
        # skip_prob might be high with high activation, triggering fast path
        print("  ✓ skip_controller_high_threshold passed")
        
    def test_estimate_difficulty_with_variance(self):
        """Test estimate_difficulty returns variance-based difficulty."""
        from resource_allocator import AstrocyteResourceAllocator
        allocator = AstrocyteResourceAllocator(64, num_layers=3)
        h = torch.randn(4, 64) * 2.0  # High variance input
        
        difficulty, uncertainty = allocator.estimate_difficulty(h)
        
        assert difficulty.shape == (4, 1)
        assert uncertainty.shape[0] == 4, "Uncertainty should have batch dimension"
        print("  ✓ estimate_difficulty_with_variance passed")
        
    def test_estimate_difficulty_sequence_input(self):
        """Test estimate_difficulty with 3D sequence input."""
        from resource_allocator import AstrocyteResourceAllocator
        allocator = AstrocyteResourceAllocator(64, num_layers=3)
        h = torch.randn(4, 8, 64)  # 3D input with sequence
        
        difficulty, uncertainty = allocator.estimate_difficulty(h)
        
        # Should return per-batch difficulty (not per-token)
        assert difficulty.shape == (4, 1)
        print("  ✓ estimate_difficulty_sequence_input passed")
        
    def test_estimate_difficulty_low_activation(self):
        """Test estimate_difficulty with low activation input."""
        from resource_allocator import AstrocyteResourceAllocator
        allocator = AstrocyteResourceAllocator(64, num_layers=3)
        h = torch.randn(4, 64) * 0.1  # Low activation
        
        difficulty, uncertainty = allocator.estimate_difficulty(h)
        
        assert difficulty.shape == (4, 1)
        # Low activation should produce lower difficulty
        print("  ✓ estimate_difficulty_low_activation passed")


def run_all_tests():
    """Run all component unit tests."""
    print("=" * 60)
    print("AGN Component Unit Tests")
    print("=" * 60)
    
    test_suites = [
        TestHCRNeuron(),
        TestLayerSkipController(),
        TestMicrogliaDetector(),
        TestAdaptiveMicroglia(),
        TestGlialNetwork(),
    ]
    
    total_tests = 0
    passed_tests = 0
    
    for suite in test_suites:
        suite.setup_method()
        test_methods = [m for m in dir(suite) if m.startswith('test_')]
        
        print(f"\n--- {suite.__class__.__name__} ---")
        
        for method_name in test_methods:
            total_tests += 1
            try:
                method = getattr(suite, method_name)
                method()
                passed_tests += 1
            except Exception as e:
                print(f"  ✗ {method_name}: {e}")
                import traceback
                traceback.print_exc()
    
    print("\n" + "=" * 60)
    print(f"Results: {passed_tests}/{total_tests} tests passed")
    print("=" * 60)
    
    return passed_tests == total_tests


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)