"""Tests for save_agn / load_agn / transfer_agn cellular memory functions."""
import torch
import torch.nn as nn
import pytest
import tempfile
import os
from unittest.mock import MagicMock

from glial_layer import AGNWrapper, SuppressionConfig
from __init__ import save_agn, load_agn, transfer_agn


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _make_mock_model(hidden_dim=128, num_layers=4, vocab_size=1000):
    """Create a mock base model compatible with AGNWrapper."""
    base_model = MagicMock()
    base_model.config.hidden_size = hidden_dim
    base_model.config.num_hidden_layers = num_layers
    base_model.config.vocab_size = vocab_size

    base_model.model = MagicMock(spec=[])
    base_model.model.layers = nn.ModuleList([nn.Identity() for _ in range(num_layers)])
    base_model.model.lm_head = nn.Linear(hidden_dim, vocab_size)
    base_model.model.norm = nn.LayerNorm(hidden_dim)

    def mock_forward(input_ids, output_hidden_states=False, **kwargs):
        batch, seq = input_ids.shape
        hidden_states = [torch.randn(batch, seq, hidden_dim) for _ in range(num_layers)]
        result = MagicMock()
        result.hidden_states = hidden_states
        result.logits = torch.randn(batch, seq, vocab_size)
        result.past_key_values = MagicMock()
        return result

    base_model.side_effect = mock_forward
    return base_model


class TestSaveLoadRoundTrip:
    """Verify save_agn → load_agn produces identical AGN state."""

    def test_state_dict_round_trip(self):
        """save/load: state_dicts match exactly."""
        model_a = _make_mock_model()
        wrapper_a = AGNWrapper(model_a, num_patterns=3, inject_at_layers=[0, 2])

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            path = f.name
        try:
            save_agn(wrapper_a, path)
            wrapper_b = load_agn(path, model_a)

            state_a = wrapper_a.agn.state_dict()
            state_b = wrapper_b.agn.state_dict()
            assert set(state_a.keys()) == set(state_b.keys()), "state_dict keys differ"

            for key in state_a:
                assert torch.equal(state_a[key], state_b[key]), \
                    f"state_dict mismatch at {key}"

            assert wrapper_b.inject_at_layers == wrapper_a.inject_at_layers
        finally:
            os.unlink(path)

    def test_suppression_signal_identical(self):
        """Round-trip AGN produces identical suppression signals on same input."""
        model = _make_mock_model(hidden_dim=128, num_layers=4)
        wrapper_a = AGNWrapper(model, num_patterns=2, inject_at_layers=[0, 1, 2, 3])

        # Use a deterministic input tensor — bypass mock model (torch.randn varies)
        torch.manual_seed(42)
        fixed_input = torch.randn(2, 128)

        # Compute suppression on original AGN
        with torch.no_grad():
            signals_a = {}
            for i, layer_idx in enumerate(wrapper_a.inject_at_layers):
                suppressed, info = wrapper_a.agn.glial_layers[i](fixed_input, None)
                signals_a[layer_idx] = (suppressed.clone(),
                                        info['detection_strength'].clone())

        # Save / load / re-compute on same input
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            path = f.name
        try:
            save_agn(wrapper_a, path)
            wrapper_b = load_agn(path, model)

            with torch.no_grad():
                signals_b = {}
                for i, layer_idx in enumerate(wrapper_b.inject_at_layers):
                    suppressed, info = wrapper_b.agn.glial_layers[i](fixed_input, None)
                    signals_b[layer_idx] = (suppressed.clone(),
                                            info['detection_strength'].clone())

            for layer_idx in signals_a:
                sup_a, det_a = signals_a[layer_idx]
                sup_b, det_b = signals_b[layer_idx]
                assert torch.allclose(sup_a, sup_b), \
                    f"suppression mismatch at layer {layer_idx}"
                assert torch.allclose(det_a, det_b), \
                    f"detection mismatch at layer {layer_idx}"
        finally:
            os.unlink(path)

    def test_metadata_preserved(self):
        """inject_at_layers and hidden_dim are preserved across save/load."""
        model = _make_mock_model(num_layers=6)
        wrapper = AGNWrapper(model, inject_at_layers=[0, 2, 5])
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            path = f.name
        try:
            save_agn(wrapper, path)
            restored = load_agn(path, model)
            assert restored.inject_at_layers == [0, 2, 5]
            assert restored.hidden_dim == 128
        finally:
            os.unlink(path)


class TestLoadAgnValidation:
    """load_agn error handling."""

    def test_hidden_dim_mismatch_uses_viewport(self):
        """load_agn handles cross-architecture loading via viewport adapter.

        When hidden dims differ, the AGN's pattern vectors (in viewport space)
        are transferred directly, while architecture-specific layers (viewport
        projections, suppression, gate) are initialized fresh.
        This is NOT an error — it's the intended cross-architecture behavior.
        """
        model_a = _make_mock_model(hidden_dim=128)
        model_b = _make_mock_model(hidden_dim=256)
        wrapper_a = AGNWrapper(model_a, inject_at_layers=[0, 1], viewport_dim=64)

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            path = f.name
        try:
            save_agn(wrapper_a, path)
            # Should not raise — viewport adapter enables cross-arch transfer
            wrapper_b = load_agn(path, model_b, viewport_dim=64)

            # Verify: pattern vectors transferred (same num_patterns, same viewport_dim)
            pv_a = wrapper_a.agn.glial_layers[0].pattern_detector.pattern_vectors
            pv_b = wrapper_b.agn.glial_layers[0].pattern_detector.pattern_vectors
            assert pv_a.shape == pv_b.shape, "Pattern vectors shape should match across architectures"
            assert torch.equal(pv_a, pv_b), "Pattern vectors should transfer exactly"

            # Verify: viewport projections are fresh (different hidden_dim → different weights)
            vp_in_a = wrapper_a.agn.glial_layers[0].viewport_in.weight
            vp_in_b = wrapper_b.agn.glial_layers[0].viewport_in.weight
            assert vp_in_a.shape != vp_in_b.shape, "Viewport projections should differ between architectures"
        finally:
            os.unlink(path)

    def test_hidden_dim_mismatch_same_dim_no_viewport(self):
        """Backward compat: loading same hidden_dim without viewport works silently."""
        model_a = _make_mock_model(hidden_dim=128)
        model_b = _make_mock_model(hidden_dim=128)
        wrapper_a = AGNWrapper(model_a, inject_at_layers=[0, 1])

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            path = f.name
        try:
            save_agn(wrapper_a, path)
            # Should work without complaint
            wrapper_b = load_agn(path, model_b)
            for k in wrapper_a.agn.state_dict():
                assert torch.equal(
                    wrapper_a.agn.state_dict()[k],
                    wrapper_b.agn.state_dict()[k],
                ), f"mismatch at {k}"
        finally:
            os.unlink(path)

    def test_load_nonexistent_file_raises(self):
        """load_agn raises FileNotFoundError for missing file."""
        with pytest.raises(FileNotFoundError):
            load_agn("/tmp/nonexistent_agn_12345.pt", _make_mock_model())


class TestTransferAgn:
    """transfer_agn in-memory tests."""

    def test_transfer_state_dict_match(self):
        """transfer_agn produces identical state_dict to source."""
        model_a = _make_mock_model(num_layers=4)
        model_b = _make_mock_model(num_layers=4)
        wrapper_a = AGNWrapper(model_a, num_patterns=3, inject_at_layers=[0, 1, 2, 3])

        wrapper_b = transfer_agn(wrapper_a, model_b)
        state_a = wrapper_a.agn.state_dict()
        state_b = wrapper_b.agn.state_dict()

        for key in state_a:
            assert torch.equal(state_a[key], state_b[key]), \
                f"transfer mismatch at {key}"

    def test_transfer_suppression_signals_identical(self):
        """transferred AGN produces identical signals on identical input."""
        model = _make_mock_model(hidden_dim=128, num_layers=2, vocab_size=500)
        wrapper_a = AGNWrapper(model, num_patterns=2, inject_at_layers=[0, 1])

        model_b = _make_mock_model(hidden_dim=128, num_layers=2, vocab_size=500)
        wrapper_b = transfer_agn(wrapper_a, model_b)

        # Use deterministic input — bypass mock model (torch.randn varies)
        torch.manual_seed(42)
        fixed_input = torch.randn(1, 128)

        with torch.no_grad():
            for i, layer_idx in enumerate(wrapper_a.inject_at_layers):
                sup_a, info_a = wrapper_a.agn.glial_layers[i](fixed_input, None)
                sup_b, info_b = wrapper_b.agn.glial_layers[i](fixed_input, None)

                assert torch.equal(sup_a, sup_b), \
                    f"transfer suppression mismatch at layer {layer_idx}"
                assert torch.allclose(
                    info_a['detection_strength'], info_b['detection_strength']
                ), f"transfer detection mismatch at layer {layer_idx}"

    def test_transfer_preserves_metadata(self):
        """transfer_agn preserves inject_at_layers from source."""
        model_a = _make_mock_model()
        model_b = _make_mock_model()
        wrapper_a = AGNWrapper(model_a, inject_at_layers=[1, 3])
        wrapper_b = transfer_agn(wrapper_a, model_b)
        assert wrapper_b.inject_at_layers == [1, 3]


class TestSaveLoadNumPatterns:
    """num_patterns is preserved across save/load."""

    def test_save_load_non_default_num_patterns(self):
        """Custom num_patterns survives round-trip."""
        model = _make_mock_model()
        wrapper = AGNWrapper(model, num_patterns=6, inject_at_layers=[0, 1])

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            path = f.name
        try:
            save_agn(wrapper, path)
            restored = load_agn(path, model)
            # Verify pattern_vectors shape matches 6 patterns
            pv = restored.agn.glial_layers[0].pattern_detector.pattern_vectors
            assert pv.shape[0] == 6, f"Expected 6 patterns, got {pv.shape[0]}"
            # Also verify round-trip state matches
            for key in wrapper.agn.state_dict():
                assert torch.equal(
                    wrapper.agn.state_dict()[key],
                    restored.agn.state_dict()[key],
                ), f"mismatch at {key}"
        finally:
            os.unlink(path)
