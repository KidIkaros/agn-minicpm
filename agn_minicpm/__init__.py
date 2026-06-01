"""
AGN for MiniCPM5-1B - Artificial Glial Network
Based on HCR neurons (arXiv:2405.05097)

This module provides a biology-inspired secondary network that monitors,
modulates, and suppresses over-learned behavioral patterns in LLMs.
"""

from .hcr_neuron import (
    HCRNeuron,
    JointDistributionLayer,
    BidirectionalHCRCell,
    create_hcr_stack
)

from .pattern_detector import (
    PatternSignature,
    MicrogliaDetector,
    AdaptiveMicroglia
)

from .resource_allocator import (
    ComputeBudget,
    LayerSkipController,
    AstrocyteResourceAllocator
)

from .gate_controller import (
    PathwayGate,
    SuppressionMechanism,
    OligodendrocyteGateController,
    GlialFeedbackLoop
)

from .glial_layer import (
    GlialLayer,
    GlialNetwork,
    AGNWrapper,
    create_agn_for_model,
    SuppressionConfig
)

import torch
from typing import Optional, Tuple, List, Any
import torch.nn as nn


def auto_detect_device() -> torch.device:
    """Auto-detect the best available device (CUDA/ROCm > MPS > CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def auto_dtype(device: Optional[torch.device] = None) -> torch.dtype:
    """Auto-detect the best dtype for the given device."""
    if device is None:
        device = auto_detect_device()
    if device.type in ("cuda", "mps"):
        if hasattr(torch.cuda, 'is_bf16_supported'):
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
        else:
            try:
                _ = torch.zeros(1, device=device, dtype=torch.bfloat16)
                return torch.bfloat16
            except (RuntimeError, TypeError):
                pass
        return torch.float16
    return torch.float32


def gpu_info() -> dict:
    """Return information about available GPU(s)."""
    info = {
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "hip_version": getattr(torch.version, "hip", None),
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }
    device = auto_detect_device()
    info["device"] = str(device)
    info["is_gpu"] = device.type == "cuda"
    info["dtype"] = str(auto_dtype(device)).split(".")[-1]
    if info["gpu_count"] > 0:
        gpu_names = [torch.cuda.get_device_name(i) for i in range(info["gpu_count"])]
        info["gpu_name"] = gpu_names[0] if len(gpu_names) == 1 else gpu_names
    else:
        info["gpu_name"] = None
    return info


def load_agn_model(
    model_name_or_path: str = "openbmb/MiniCPM5-1B",
    num_patterns: int = 4,
    suppression_strength: float = 1.0,
    inject_at_layers: Optional[List[int]] = None,
    dtype: Optional[torch.dtype] = None,
    device_map: Optional[str] = None,
    force_cpu: bool = False,
    viewport_dim: Optional[int] = None,
    **model_kwargs
) -> Tuple[nn.Module, Any, Any]:
    """Load a model and wrap it with AGN. Main entry point for AGN inference/training.

    Args:
        model_name_or_path: HuggingFace model name or path.
        num_patterns: Number of pattern signatures for detection.
        suppression_strength: Base suppression strength (0-2).
        inject_at_layers: Which transformer layers to intercept.
            Default: [0, 6, 12, 18, 23] for 5-layer sparse injection.
        dtype: Override auto-detected dtype.
        device_map: Override auto-detected device map.
        force_cpu: Skip GPU and force CPU with float32.
        viewport_dim: Canonical dimension for cross-architecture detection.
        **model_kwargs: Additional kwargs for AutoModelForCausalLM.

    Returns:
        (model, agn_wrapper, tokenizer) tuple.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = auto_detect_device()
    if dtype is None:
        dtype = torch.float32 if force_cpu else auto_dtype(device)
    if device_map is None:
        device_map = None if (force_cpu or device.type == "cpu") else "auto"

    gi = gpu_info()
    if gi["is_gpu"] and not force_cpu:
        backend = "ROCm" if gi["hip_version"] else "CUDA"
        print(f"GPU detected: {gi['gpu_name']} ({backend} {gi['hip_version'] or ''})")
        print(f"  Device: {gi['device']}, dtype: {gi['dtype']}")
    else:
        print(f"Using CPU (dtype: {str(dtype).split('.')[-1]})")

    print(f"Loading model from '{model_name_or_path}'...")
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    load_kwargs = {"trust_remote_code": True, "low_cpu_mem_usage": True}
    if dtype is not None:
        load_kwargs["dtype"] = dtype
    if device_map is not None:
        load_kwargs["device_map"] = device_map
    load_kwargs.update(model_kwargs)
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **load_kwargs)

    try:
        model_device = next(model.parameters()).device
    except StopIteration:
        model_device = device

    print(f"Model loaded: {type(model).__name__} "
          f"(hidden={model.config.hidden_size}, layers={model.config.num_hidden_layers})")
    print(f"  On device: {model_device}, dtype: {next(model.parameters()).dtype}")
    print(f"Creating AGNWrapper (patterns={num_patterns}, strength={suppression_strength})...")

    if inject_at_layers is None and model.config.num_hidden_layers >= 12:
        nl = model.config.num_hidden_layers
        inject_at_layers = sorted(set([0, nl // 4, nl // 2, 3 * nl // 4, nl - 1]))

    if viewport_dim is not None and viewport_dim != model.config.hidden_size:
        print(f"  Viewport: {viewport_dim} (model hidden: {model.config.hidden_size}) "
              f"— enables cross-architecture AGN transfer")

    agn_wrapper = AGNWrapper(
        base_model=model, num_patterns=num_patterns,
        suppression_strength=suppression_strength,
        inject_at_layers=inject_at_layers, viewport_dim=viewport_dim,
    )
    print(f"AGN initialized with {len(agn_wrapper.agn.glial_layers)} glial layers")
    return model, agn_wrapper, tokenizer


def save_agn(agn_wrapper: "AGNWrapper", path: str) -> None:
    """Save AGN cellular memory to disk. Supports cross-architecture transfer.

    Saves pattern vectors, suppression weights, gate parameters, and metadata
    (hidden_dim, viewport_dim, num_patterns, inject_at_layers).

    Args:
        agn_wrapper: Trained (or untrained) AGNWrapper instance.
        path: File path (.pt or .pth) to save the state.
    """
    actual_viewport_dim = agn_wrapper.agn.glial_layers[0].pattern_detector.viewport_dim
    state = {
        'agn_state_dict': agn_wrapper.agn.state_dict(),
        'hidden_dim': agn_wrapper.hidden_dim,
        'inject_at_layers': agn_wrapper.inject_at_layers,
        'num_patterns': len(agn_wrapper.agn.glial_layers[0].pattern_detector.pattern_vectors),
        'viewport_dim': actual_viewport_dim,
    }
    torch.save(state, path)


def load_agn(
    path: str, base_model: nn.Module,
    suppression_strength: float = 1.0,
    viewport_dim: Optional[int] = None,
) -> "AGNWrapper":
    """Load a saved AGN and attach it to a (possibly different) base model.

    Enables glial cellular memory transfer across architectures. Pattern vectors
    (in canonical viewport space) transfer directly; viewport projections
    are initialized fresh for the target model.

    Args:
        path: Path to a saved .pt file from save_agn().
        base_model: The model to attach the loaded AGN to.
        suppression_strength: Override suppression strength.
        viewport_dim: Canonical dimension. Default: saved viewport_dim.

    Returns:
        AGNWrapper with loaded glial network.
    """
    state = torch.load(path, map_location='cpu', weights_only=False)
    saved_hidden_dim = state['hidden_dim']
    inject_at_layers = state['inject_at_layers']
    num_patterns = state.get('num_patterns', 4)
    saved_viewport_dim = state.get('viewport_dim', saved_hidden_dim)
    model_hidden = getattr(base_model.config, 'hidden_size', saved_hidden_dim)

    if viewport_dim is None:
        viewport_dim = saved_viewport_dim

    if model_hidden != saved_hidden_dim:
        if viewport_dim == saved_hidden_dim:
            print(f"  Warning: model hidden_dim={model_hidden} differs from "
                  f"saved hidden_dim={saved_hidden_dim}.")
            print(f"  Pattern vectors ({saved_hidden_dim}-dim) projected via "
                  f"new viewport adapter ({viewport_dim}-dim).")
        else:
            print(f"  Cross-architecture: saved {saved_hidden_dim}-dim → "
                  f"target {model_hidden}-dim hidden.")
            print(f"  Vectors in {viewport_dim}-dim viewport space transferred directly.")
            print(f"  Viewport projections (Linear {model_hidden}→{viewport_dim}) fresh.")

    wrapper = AGNWrapper(
        base_model=base_model, num_patterns=num_patterns,
        suppression_strength=suppression_strength,
        inject_at_layers=inject_at_layers,
        viewport_dim=viewport_dim if viewport_dim != saved_hidden_dim else None,
    )

    agn_sd = state['agn_state_dict']
    cleaned_sd = {k: v for k, v in agn_sd.items()
                  if 'viewport_in' not in k and 'viewport_out' not in k}
    target_sd = wrapper.agn.state_dict()

    has_shape_mismatch = any(
        k in target_sd and v.shape != target_sd[k].shape
        for k, v in cleaned_sd.items()
    )

    if has_shape_mismatch:
        final_sd = {}
        for k, v in cleaned_sd.items():
            if k in target_sd and v.shape == target_sd[k].shape:
                final_sd[k] = v
        missing, unexpected = wrapper.agn.load_state_dict(final_sd, strict=False)
        kept = len(final_sd)
        total = len(target_sd)
        print(f"  Loaded {kept}/{total} parameter groups across architectures")
    else:
        missing, unexpected = wrapper.agn.load_state_dict(cleaned_sd, strict=False)

    pattern_keys = [k for k in wrapper.agn.state_dict() if 'pattern_vectors' in k]
    loaded_pattern_keys = [k for k in pattern_keys if k not in missing]
    if loaded_pattern_keys:
        print(f"  Pattern vectors transferred ({len(loaded_pattern_keys)} layer(s))")

    wrapper._sync_agn_device()
    return wrapper


def transfer_agn(
    source_wrapper: "AGNWrapper",
    target_model: nn.Module,
    suppression_strength: float = 1.0,
) -> "AGNWrapper":
    """Transfer AGN to a new model in-memory (no disk write)."""
    num_patterns = len(source_wrapper.agn.glial_layers[0].pattern_detector.pattern_vectors)
    source_vp = source_wrapper.agn.glial_layers[0].pattern_detector.viewport_dim
    source_hidden = source_wrapper.hidden_dim
    target_hidden = getattr(target_model.config, 'hidden_size', source_hidden)
    use_vp = source_vp if source_vp != source_hidden or source_vp != target_hidden else None

    target_wrapper = AGNWrapper(
        base_model=target_model, num_patterns=num_patterns,
        suppression_strength=suppression_strength,
        inject_at_layers=source_wrapper.inject_at_layers, viewport_dim=use_vp,
    )
    target_sd = target_wrapper.agn.state_dict()
    source_sd = source_wrapper.agn.state_dict()
    cleaned_sd = {k: v for k, v in source_sd.items()
                  if 'viewport_in' not in k and 'viewport_out' not in k}
    final_sd = {}
    for k, v in cleaned_sd.items():
        if k in target_sd and v.shape == target_sd[k].shape:
            final_sd[k] = v
    target_wrapper.agn.load_state_dict(final_sd, strict=False)
    target_wrapper._sync_agn_device()
    return target_wrapper


__all__ = [
    'HCRNeuron', 'JointDistributionLayer', 'BidirectionalHCRCell', 'create_hcr_stack',
    'PatternSignature', 'MicrogliaDetector', 'AdaptiveMicroglia',
    'ComputeBudget', 'LayerSkipController', 'AstrocyteResourceAllocator',
    'PathwayGate', 'SuppressionMechanism', 'OligodendrocyteGateController', 'GlialFeedbackLoop',
    'GlialLayer', 'GlialNetwork', 'AGNWrapper', 'create_agn_for_model', 'SuppressionConfig',
    'load_agn_model', 'save_agn', 'load_agn', 'transfer_agn',
    'auto_detect_device', 'auto_dtype', 'gpu_info',
    '__version__',
]

__version__ = '0.1.0'
