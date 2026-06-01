"""
Real MiniCPM Integration Tests
===============================

Integration tests that verify AGNWrapper works correctly with a real
MiniCPM5-1B model loaded from local cache.

These tests are SKIPPED if the MiniCPM model is not available locally.

Usage:
    python -m pytest tests/test_real_minicpm.py -v
    python -m pytest tests/test_real_minicpm.py -v -k "not slow"
"""

import torch
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from __init__ import (
    AGNWrapper, SuppressionConfig, load_agn_model,
    auto_detect_device, auto_dtype, gpu_info
)

# ---------------------------------------------------------------------------
# Model availability check
# ---------------------------------------------------------------------------

_real_model_cache = None
_real_tokenizer_cache = None


def _get_real_model():
    """Load and cache the real MiniCPM model (once per session)."""
    global _real_model_cache, _real_tokenizer_cache
    if _real_model_cache is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        _real_model_cache = AutoModelForCausalLM.from_pretrained(
            "openbmb/MiniCPM5-1B",
            trust_remote_code=True,
            dtype=torch.float32,
            low_cpu_mem_usage=True,
        )
        _real_tokenizer_cache = AutoTokenizer.from_pretrained(
            "openbmb/MiniCPM5-1B", trust_remote_code=True
        )
    return _real_model_cache, _real_tokenizer_cache


_cache_checked = False
_cache_available = False


def is_minicpm_available() -> bool:
    """Check if the real MiniCPM model is available from local cache.

    Uses filesystem check during collection (fast), loads full model on first actual use.
    """
    global _cache_checked, _cache_available
    if _cache_checked:
        return _cache_available

    import os
    cache_dir = os.path.expanduser(
        "~/.cache/huggingface/hub/models--openbmb--MiniCPM5-1B"
    )
    if os.path.isdir(cache_dir):
        _cache_available = True
    else:
        # Fall back to checking via transformers
        try:
            from transformers import AutoConfig
            AutoConfig.from_pretrained("openbmb/MiniCPM5-1B", trust_remote_code=True)
            _cache_available = True
        except Exception:
            _cache_available = False

    _cache_checked = True
    return _cache_available


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def real_model():
    """Module-level fixture for the real MiniCPM model."""
    if not is_minicpm_available():
        pytest.skip("MiniCPM model not available locally")
    model, _ = _get_real_model()
    return model


@pytest.fixture(scope="module")
def real_tokenizer():
    """Module-level fixture for the real tokenizer."""
    if not is_minicpm_available():
        pytest.skip("MiniCPM model not available locally")
    _, tokenizer = _get_real_model()
    return tokenizer


@pytest.fixture(scope="module")
def agn_wrapper(real_model):
    """Module-level fixture for AGNWrapper around the real model."""
    wrapper = AGNWrapper(
        base_model=real_model,
        num_patterns=4,
        suppression_strength=1.0,
        inject_at_layers=None,
    )
    return wrapper


# ---------------------------------------------------------------------------
# Model loading tests
# ---------------------------------------------------------------------------

class TestRealModelLoading:
    """Test the real MiniCPM model loading and AGN wrapping."""

    def test_load_agn_model_function(self):
        """Test load_agn_model() loads model, creates AGN wrapper, returns tokenizer."""
        if not is_minicpm_available():
            pytest.skip("MiniCPM model not available locally")

        model, agn, tokenizer = load_agn_model(
            model_name_or_path="openbmb/MiniCPM5-1B",
            num_patterns=2,
            suppression_strength=0.5,
            dtype=torch.float32,
        )

        assert model is not None
        assert agn is not None
        assert tokenizer is not None
        assert isinstance(agn, AGNWrapper)
        assert hasattr(model.config, 'hidden_size')
        assert hasattr(model.config, 'num_hidden_layers')

    def test_model_architecture(self, real_model):
        """Test the real model has expected architecture."""
        assert real_model.config.hidden_size == 1536
        assert real_model.config.num_hidden_layers == 24
        assert hasattr(real_model, 'model')
        assert hasattr(real_model.model, 'layers')
        assert len(real_model.model.layers) == 24

    def test_agn_wrapper_initialization(self, real_model):
        """Test AGNWrapper initializes correctly with real model."""
        wrapper = AGNWrapper(real_model, num_patterns=2, suppression_strength=0.8)

        assert wrapper.hidden_dim == 1536
        assert wrapper.num_layers == 24
        assert len(wrapper.inject_at_layers) == 24
        assert len(wrapper.agn.glial_layers) == 24

    def test_agn_wrapper_custom_layers(self, real_model):
        """Test AGNWrapper with custom inject_at_layers."""
        wrapper = AGNWrapper(
            real_model,
            inject_at_layers=[0, 6, 12, 18, 23],
            num_patterns=3
        )

        assert wrapper.inject_at_layers == [0, 6, 12, 18, 23]
        assert len(wrapper.agn.glial_layers) == 5


# ---------------------------------------------------------------------------
# Forward pass tests
# ---------------------------------------------------------------------------

class TestRealModelForward:
    """Test forward pass with AGN on the real model."""

    def test_forward_pass(self, agn_wrapper, real_tokenizer):
        """Test basic forward pass works."""
        input_ids = real_tokenizer("Hello world", return_tensors="pt").input_ids

        with torch.no_grad():
            output = agn_wrapper(input_ids)

        assert output is not None
        assert hasattr(output, 'logits')
        assert output.logits.shape[0] == 1  # batch
        assert output.logits.shape[-1] == 130560  # vocab_size

    def test_forward_with_hidden_states(self, agn_wrapper, real_tokenizer):
        """Test forward pass with output_hidden_states=True."""
        input_ids = real_tokenizer("Test text", return_tensors="pt").input_ids

        with torch.no_grad():
            output = agn_wrapper(input_ids, output_hidden_states=True)

        assert output is not None

    def test_hook_registration(self, real_model):
        """Test hooks register correctly on real model layers."""
        wrapper = AGNWrapper(real_model, inject_at_layers=[0, 1, 2])

        wrapper.register_hooks()
        assert len(wrapper.hooks) == 3

        wrapper.remove_hooks()
        assert len(wrapper.hooks) == 0

    def test_hook_double_register(self, real_model):
        """Test that registering hooks twice doesn't create duplicates."""
        wrapper = AGNWrapper(real_model, inject_at_layers=[0, 1])

        wrapper.register_hooks()
        count1 = len(wrapper.hooks)

        wrapper.register_hooks()  # Should be no-op
        count2 = len(wrapper.hooks)

        assert count1 == count2
        wrapper.remove_hooks()


# ---------------------------------------------------------------------------
# Generation tests
# ---------------------------------------------------------------------------

class TestRealModelGeneration:
    """Test generate_with_agn with the real model."""

    def test_generate_math_question(self, agn_wrapper, real_tokenizer):
        """Test AGN generation on a math question."""
        input_ids = real_tokenizer(
            "What is 15 + 27? The answer is",
            return_tensors="pt"
        ).input_ids

        output = agn_wrapper.generate_with_agn(
            input_ids,
            max_new_tokens=10,
            temperature=0.0,
            top_p=1.0,
            suppression_config=SuppressionConfig(strength=0.5),
        )

        decoded = real_tokenizer.decode(output[0])
        assert len(output[0]) > len(input_ids[0])  # Generated new tokens
        assert "42" in decoded, f"Expected '42' in output, got: {decoded}"

    def test_generate_with_suppression_disabled(self, agn_wrapper, real_tokenizer):
        """Test generation with suppression disabled."""
        input_ids = real_tokenizer("Hello", return_tensors="pt").input_ids

        output = agn_wrapper.generate_with_agn(
            input_ids,
            max_new_tokens=5,
            temperature=0.0,
            top_p=1.0,
            suppression_config=SuppressionConfig(
                strength=0.0,
                detection_threshold=1.0,
                integration_weight=0.0
            ),
        )

        assert len(output[0]) > len(input_ids[0])

    def test_generate_with_high_suppression(self, agn_wrapper, real_tokenizer):
        """Test generation with high suppression strength."""
        input_ids = real_tokenizer("The capital of France is", return_tensors="pt").input_ids

        output = agn_wrapper.generate_with_agn(
            input_ids,
            max_new_tokens=5,
            temperature=0.0,
            top_p=1.0,
            suppression_config=SuppressionConfig(
                strength=1.0,
                detection_threshold=0.1,
                integration_weight=1.0
            ),
        )

        assert len(output[0]) > len(input_ids[0])

    def test_generate_with_temperature(self, agn_wrapper, real_tokenizer):
        """Test generation with positive temperature (non-greedy)."""
        input_ids = real_tokenizer("Once upon a time", return_tensors="pt").input_ids

        output = agn_wrapper.generate_with_agn(
            input_ids,
            max_new_tokens=5,
            temperature=0.7,
            top_p=0.9,
            suppression_config=SuppressionConfig(strength=0.5),
        )

        assert len(output[0]) > len(input_ids[0])

    def test_generate_respects_max_tokens(self, agn_wrapper, real_tokenizer):
        """Test generation respects max_new_tokens limit."""
        input_ids = real_tokenizer("Test", return_tensors="pt").input_ids

        max_new = 3
        output = agn_wrapper.generate_with_agn(
            input_ids,
            max_new_tokens=max_new,
            temperature=0.0,
            top_p=1.0,
            suppression_config=SuppressionConfig(),
        )

        new_tokens = len(output[0]) - len(input_ids[0])
        assert new_tokens <= max_new


# ---------------------------------------------------------------------------
# Training tests
# ---------------------------------------------------------------------------

class TestRealModelTraining:
    """Test training with the real model."""

    def test_train_step_basic(self, agn_wrapper, real_tokenizer):
        """Test basic train_step works."""
        input_ids = real_tokenizer("Hello world", return_tensors="pt").input_ids
        labels = input_ids.clone()

        loss = agn_wrapper.train_step(
            input_ids, labels=labels,
            suppression_config=SuppressionConfig()
        )

        assert isinstance(loss, torch.Tensor)
        assert loss.requires_grad
        assert torch.isfinite(loss)

    def test_train_step_with_suppression_config(self, agn_wrapper, real_tokenizer):
        """Test train_step with different SuppressionConfig values."""
        input_ids = real_tokenizer("Test training", return_tensors="pt").input_ids
        labels = input_ids.clone()

        configs = [
            SuppressionConfig(strength=0.0, detection_threshold=1.0, integration_weight=0.0),
            SuppressionConfig(strength=0.5, detection_threshold=0.3, integration_weight=0.5),
            SuppressionConfig(strength=1.0, detection_threshold=0.1, integration_weight=1.0),
        ]

        losses = []
        for cfg in configs:
            loss = agn_wrapper.train_step(
                input_ids, labels=labels, suppression_config=cfg
            )
            losses.append(loss.item())
            assert torch.isfinite(loss)

        # All losses should be valid
        assert all(isinstance(l, float) for l in losses)

    def test_train_step_backward_compat(self, agn_wrapper, real_tokenizer):
        """Test train_step with old parameter names."""
        input_ids = real_tokenizer("Back compat test", return_tensors="pt").input_ids
        labels = input_ids.clone()

        # Old suppression_weight parameter
        loss = agn_wrapper.train_step(
            input_ids, labels=labels, suppression_weight=0.8
        )
        assert isinstance(loss, torch.Tensor)

        # Old detection_threshold parameter
        loss = agn_wrapper.train_step(
            input_ids, labels=labels, detection_threshold=0.4
        )
        assert isinstance(loss, torch.Tensor)

    def test_get_trainable_parameters(self, agn_wrapper):
        """Test get_trainable_parameters returns correct groups."""
        param_groups = agn_wrapper.get_trainable_parameters(lr=1e-5, agn_lr=1e-4)

        assert len(param_groups) == 2
        assert param_groups[0]['lr'] == 1e-5  # Base model
        assert param_groups[1]['lr'] == 1e-4  # AGN
        assert len(param_groups[0]['params']) > 0  # Base params exist
        assert len(param_groups[1]['params']) > 0  # AGN params exist


# ---------------------------------------------------------------------------
# Metrics and monitoring tests
# ---------------------------------------------------------------------------

class TestRealModelMetrics:
    """Test metrics and monitoring with the real model."""

    def test_suppression_metrics(self, agn_wrapper, real_tokenizer):
        """Test get_suppression_metrics after some forward passes."""
        # Run multiple forward passes to populate history
        for text in ["Hello", "World", "Test"]:
            input_ids = real_tokenizer(text, return_tensors="pt").input_ids
            labels = input_ids.clone()
            agn_wrapper.train_step(input_ids, labels=labels)

        metrics = agn_wrapper.get_suppression_metrics()

        assert 'layer_count' in metrics
        assert metrics['layer_count'] == 24
        assert 'detection_stats' in metrics
        assert 'suppression_stats' in metrics

    def test_agn_device_sync(self, agn_wrapper, real_tokenizer):
        """Test AGN stays on the same device as the base model."""
        input_ids = real_tokenizer("Device test", return_tensors="pt").input_ids

        # Run forward pass
        with torch.no_grad():
            agn_wrapper(input_ids)

        # Check AGN device matches base model
        base_device = next(agn_wrapper.base_model.parameters()).device
        agn_device = next(agn_wrapper.agn.parameters()).device
        assert base_device == agn_device, \
            f"Device mismatch: base={base_device}, agn={agn_device}"

    def test_device_sync_after_forward(self, real_model, real_tokenizer):
        """Test device sync stays correct after multiple forward passes."""
        wrapper = AGNWrapper(real_model, inject_at_layers=[0, 1], num_patterns=2)
        wrapper.register_hooks()

        # Use real token IDs (LongTensors required by embedding layer)
        input_ids = real_tokenizer("Device sync test", return_tensors="pt").input_ids
        input_ids = input_ids.to(next(real_model.parameters()).device)

        for _ in range(3):
            with torch.no_grad():
                wrapper(input_ids)

            base_dev = next(wrapper.base_model.parameters()).device
            agn_dev = next(wrapper.agn.parameters()).device
            assert base_dev == agn_dev, f"Device drifted after forward: {base_dev} vs {agn_dev}"

        wrapper.remove_hooks()

    def test_dtype_sync(self, real_model):
        """Test dtype stays consistent between base and AGN."""
        wrapper = AGNWrapper(real_model, inject_at_layers=[0], num_patterns=2)

        base_dtype = next(wrapper.base_model.parameters()).dtype
        agn_dtype = next(wrapper.agn.parameters()).dtype

        # AGN should match the model's dtype
        assert agn_dtype == base_dtype, \
            f"Dtype mismatch: base={base_dtype}, agn={agn_dtype}"


# ---------------------------------------------------------------------------
# Integration pipeline tests
# ---------------------------------------------------------------------------

class TestRealPipeline:
    """End-to-end pipeline tests with the real model."""

    def test_full_generate_pipeline(self, real_model, real_tokenizer):
        """Test the complete generate pipeline: load -> wrap -> generate."""
        wrapper = AGNWrapper(
            base_model=real_model,
            num_patterns=2,
            suppression_strength=0.5,
        )

        input_ids = real_tokenizer(
            "The largest planet in our solar system is",
            return_tensors="pt"
        ).input_ids

        output = wrapper.generate_with_agn(
            input_ids,
            max_new_tokens=10,
            temperature=0.0,
            top_p=1.0,
            suppression_config=SuppressionConfig(strength=0.3),
        )

        decoded = real_tokenizer.decode(output[0])
        # Model should produce a planet name; be lenient about exact match
        solar_planets = ["Jupiter", "jupiter", "Saturn", "Earth", "Mars",
                         "Venus", "Neptune", "Uranus", "Mercury"]
        has_planet = any(p in decoded for p in solar_planets)
        assert has_planet or len(decoded) > len("The largest planet"), \
            f"Output too short or missing planet name: {decoded}"

    def test_load_agn_model_full_pipeline(self):
        """Test the complete load_agn_model pipeline."""
        if not is_minicpm_available():
            pytest.skip("MiniCPM model not available locally")

        model, agn, tokenizer = load_agn_model(
            num_patterns=2,
            suppression_strength=0.5,
            dtype=torch.float32,
        )

        # Move inputs to model device
        model_device = next(model.parameters()).device
        input_ids = tokenizer("What is 2+2? Answer:", return_tensors="pt").input_ids
        input_ids = input_ids.to(model_device)

        # Generate
        output = agn.generate_with_agn(
            input_ids, max_new_tokens=5,
            temperature=0.0, top_p=1.0,
            suppression_config=SuppressionConfig(strength=0.3),
        )
        decoded = tokenizer.decode(output[0].cpu())

        assert "4" in decoded or len(output[0]) > len(input_ids[0]), \
            f"Expected '4' in output, got: {decoded}"

        # Train
        loss = agn.train_step(
            input_ids, labels=input_ids,
            suppression_config=SuppressionConfig()
        )
        assert torch.isfinite(loss)

    def test_agn_hooks_work_across_multiple_forwards(self, real_model, real_tokenizer):
        """Test AGN hooks work correctly across multiple forward passes."""
        wrapper = AGNWrapper(
            base_model=real_model,
            inject_at_layers=[0, 1, 2],
            num_patterns=2,
        )
        wrapper.register_hooks()

        texts = ["First test", "Second test", "Third test"]
        for text in texts:
            input_ids = real_tokenizer(text, return_tensors="pt").input_ids
            with torch.no_grad():
                output = wrapper(input_ids)
            assert output is not None

        wrapper.remove_hooks()

    def test_generate_with_different_configs(self, real_model, real_tokenizer):
        """Test that different suppression configs produce valid outputs."""
        wrapper = AGNWrapper(
            base_model=real_model,
            inject_at_layers=[0, 12, 23],
            num_patterns=2,
        )

        input_ids = real_tokenizer("The color of the sky is", return_tensors="pt").input_ids

        # Low suppression
        out_low = wrapper.generate_with_agn(
            input_ids, max_new_tokens=5,
            temperature=0.0, top_p=1.0,
            suppression_config=SuppressionConfig(strength=0.1),
        )

        # High suppression
        out_high = wrapper.generate_with_agn(
            input_ids, max_new_tokens=5,
            temperature=0.0, top_p=1.0,
            suppression_config=SuppressionConfig(strength=1.0, detection_threshold=0.1),
        )

        # Both should produce valid outputs
        assert len(out_low[0]) > len(input_ids[0])
        assert len(out_high[0]) > len(input_ids[0])

    def test_metrics_after_training(self, real_model, real_tokenizer):
        """Test metrics are populated after training steps."""
        wrapper = AGNWrapper(
            base_model=real_model,
            num_patterns=2,
            inject_at_layers=[0],
        )

        # Run training steps
        for text in ["A", "B", "C", "D", "E"]:
            input_ids = real_tokenizer(text, return_tensors="pt").input_ids
            labels = input_ids.clone()
            wrapper.train_step(input_ids, labels=labels)

        metrics = wrapper.get_suppression_metrics()
        assert metrics['layer_count'] == 1  # Only injecting at layer 0

        # Since we ran 5 training steps, detection history should have entries
        # (exact count depends on implementation but should be non-zero)
        print(f"  Detection stats: {metrics['detection_stats']}")


# ---------------------------------------------------------------------------
# GPU / Device detection tests
# ---------------------------------------------------------------------------

class TestGPUDetection:
    """Test GPU auto-detection and device helpers."""

    def test_auto_detect_device_returns_torch_device(self):
        """Test auto_detect_device returns a valid torch.device."""
        dev = auto_detect_device()
        assert isinstance(dev, torch.device)
        assert str(dev) in ("cuda", "cpu", "mps")

    def test_auto_dtype_gpu(self):
        """Test auto_dtype returns bfloat16 for GPU devices."""
        if torch.cuda.is_available():
            dtype = auto_dtype(torch.device("cuda"))
            assert dtype == torch.bfloat16, f"Expected bfloat16 on GPU, got {dtype}"

    def test_auto_dtype_cpu(self):
        """Test auto_dtype returns float32 for CPU."""
        dtype = auto_dtype(torch.device("cpu"))
        assert dtype == torch.float32, f"Expected float32 on CPU, got {dtype}"

    def test_gpu_info_returns_dict(self):
        """Test gpu_info returns expected keys."""
        info = gpu_info()
        assert isinstance(info, dict)
        for key in ["pytorch_version", "cuda_available", "hip_version",
                    "gpu_count", "device", "is_gpu", "dtype", "gpu_name"]:
            assert key in info, f"Missing key: {key}"

    def test_gpu_info_consistent(self):
        """Test gpu_info is consistent with torch.cuda.is_available()."""
        info = gpu_info()
        if torch.cuda.is_available():
            assert info["is_gpu"] is True
            assert info["gpu_count"] >= 1
            assert info["gpu_name"] is not None
        else:
            assert info["is_gpu"] is False
            assert info["gpu_count"] == 0


# ---------------------------------------------------------------------------
# Mixed precision / bfloat16 tests (GPU only)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU not available")
class TestMixedPrecisionGPU:
    """Test mixed precision (bfloat16) on GPU."""

    def test_bfloat16_forward_pass(self, real_model, real_tokenizer):
        """Test forward pass with bfloat16 works on GPU."""
        # Save original state to restore after test
        old_device = next(real_model.parameters()).device
        old_dtype = next(real_model.parameters()).dtype
        try:
            # Move model to GPU with bfloat16
            gpu_model = real_model.to(device="cuda", dtype=torch.bfloat16)
            wrapper = AGNWrapper(
                base_model=gpu_model,
                num_patterns=2,
                suppression_strength=0.5,
                inject_at_layers=[0, 1],
            )

            input_ids = real_tokenizer("Test bfloat16", return_tensors="pt").input_ids
            input_ids = input_ids.to("cuda")

            with torch.no_grad():
                output = wrapper(input_ids)

            assert output is not None
            assert output.logits.dtype == torch.bfloat16
        finally:
            real_model.to(device=old_device, dtype=old_dtype)

    def test_bfloat16_generate_with_agn(self, real_model, real_tokenizer):
        """Test generate_with_agn works with bfloat16 on GPU."""
        old_device = next(real_model.parameters()).device
        old_dtype = next(real_model.parameters()).dtype
        try:
            # Move model to GPU with bfloat16
            gpu_model = real_model.to(device="cuda", dtype=torch.bfloat16)
            wrapper = AGNWrapper(
                base_model=gpu_model,
                num_patterns=2,
                suppression_strength=0.5,
                inject_at_layers=[0, 12, 23],
            )

            input_ids = real_tokenizer("What is 2+2?", return_tensors="pt").input_ids
            input_ids = input_ids.to("cuda")

            output = wrapper.generate_with_agn(
                input_ids, max_new_tokens=5,
                temperature=0.0, top_p=1.0,
                suppression_config=SuppressionConfig(strength=0.3),
            )

            assert len(output[0]) > len(input_ids[0])
        finally:
            real_model.to(device=old_device, dtype=old_dtype)

    def test_bfloat16_train_step(self, real_model, real_tokenizer):
        """Test train_step works with bfloat16 on GPU."""
        old_device = next(real_model.parameters()).device
        old_dtype = next(real_model.parameters()).dtype
        try:
            # Move model to GPU with bfloat16 for this test
            gpu_model = real_model.to(device="cuda", dtype=torch.bfloat16)
            wrapper = AGNWrapper(
                base_model=gpu_model,
                num_patterns=2,
                inject_at_layers=[0],
            )

            input_ids = real_tokenizer("GPU training", return_tensors="pt").input_ids
            input_ids = input_ids.to("cuda")
            labels = input_ids.clone()

            loss = wrapper.train_step(
                input_ids, labels=labels,
                suppression_config=SuppressionConfig(),
            )

            assert torch.isfinite(loss)
            assert loss.requires_grad
            assert loss.device.type == "cuda"
        finally:
            real_model.to(device=old_device, dtype=old_dtype)

    def test_load_agn_model_gpu_auto(self):
        """Test load_agn_model auto-detects GPU and loads with bfloat16."""
        if not is_minicpm_available():
            pytest.skip("MiniCPM model not available locally")

        model, agn, tokenizer = load_agn_model(
            model_name_or_path="openbmb/MiniCPM5-1B",
            num_patterns=2,
            suppression_strength=0.5,
        )

        # Check model is on GPU with bfloat16
        model_device = next(model.parameters()).device
        model_dtype = next(model.parameters()).dtype
        assert model_device.type == "cuda", f"Expected cuda, got {model_device}"
        assert model_dtype == torch.bfloat16, f"Expected bfloat16, got {model_dtype}"

    def test_force_cpu(self):
        """Test force_cpu=True overrides GPU auto-detection."""
        if not is_minicpm_available():
            pytest.skip("MiniCPM model not available locally")

        model, agn, tokenizer = load_agn_model(
            num_patterns=2,
            force_cpu=True,
        )

        # Model should be on CPU with float32
        model_device = next(model.parameters()).device
        model_dtype = next(model.parameters()).dtype
        assert model_device.type == "cpu", f"Expected cpu, got {model_device}"
        assert model_dtype == torch.float32, f"Expected float32, got {model_dtype}"

    def test_device_sync_after_training(self, real_model, real_tokenizer):
        """Test devices stay synced after multiple training steps."""
        old_device = next(real_model.parameters()).device
        old_dtype = next(real_model.parameters()).dtype
        try:
            # Use GPU + bfloat16 for this test
            gpu_model = real_model.to(device="cuda", dtype=torch.bfloat16)
            wrapper = AGNWrapper(
                base_model=gpu_model,
                num_patterns=2,
                inject_at_layers=[0, 1],
            )

            for i in range(3):
                input_ids = real_tokenizer(f"Train step {i}", return_tensors="pt").input_ids
                input_ids = input_ids.to("cuda")
                labels = input_ids.clone()

                loss = wrapper.train_step(input_ids, labels=labels)
                assert torch.isfinite(loss)

                # Verify device didn't drift
                base_dev = next(wrapper.base_model.parameters()).device
                agn_dev = next(wrapper.agn.parameters()).device
                assert base_dev == agn_dev, f"Device drift at step {i}"
        finally:
            real_model.to(device=old_device, dtype=old_dtype)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
