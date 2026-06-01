"""
AGN for MiniCPM5-1B - Artificial Glial Network
Based on HCR neurons (arXiv:2405.05097)

This module provides a biology-inspired secondary network that monitors,
modulates, and suppresses over-learned behavioral patterns in LLMs.
"""

from hcr_neuron import (
    HCRNeuron,
    JointDistributionLayer,
    BidirectionalHCRCell,
    create_hcr_stack
)

from pattern_detector import (
    PatternSignature,
    MicrogliaDetector,
    AdaptiveMicroglia
)

from resource_allocator import (
    ComputeBudget,
    LayerSkipController,
    AstrocyteResourceAllocator
)

from gate_controller import (
    PathwayGate,
    SuppressionMechanism,
    OligodendrocyteGateController,
    GlialFeedbackLoop
)

from glial_layer import (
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
    """
    Auto-detect the best available device.

    Priority: CUDA/ROCm > MPS > CPU

    Returns:
        torch.device with the best available compute device.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def auto_dtype(device: Optional[torch.device] = None) -> torch.dtype:
    """
    Auto-detect the best dtype for the given device.

    GPU (CUDA/ROCm/MPS): bfloat16 for speed and memory efficiency.
    Falls back to float16 if bfloat16 is not supported by the GPU.
    CPU: float32 for compatibility.

    Args:
        device: Optional torch.device. If None, auto-detects device first.

    Returns:
        torch.bfloat16 for GPU (if supported), torch.float16 (fallback),
        torch.float32 for CPU.
    """
    if device is None:
        device = auto_detect_device()
    if device.type in ("cuda", "mps"):
        # Check bfloat16 support (available on RDNA3+, Ampere+, M1+)
        if hasattr(torch.cuda, 'is_bf16_supported'):
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
        else:
            # Try creating a bf16 tensor to verify support
            try:
                _ = torch.zeros(1, device=device, dtype=torch.bfloat16)
                return torch.bfloat16
            except (RuntimeError, TypeError):
                pass
        return torch.float16
    return torch.float32


def gpu_info() -> dict:
    """
    Return information about available GPU(s).

    Returns:
        Dict with keys: device, dtype, gpu_name, gpu_count, is_gpu,
        cuda_available, hip_version, pytorch_version.
    """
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
    """
    Load a MiniCPM (or any HuggingFace) model and wrap it with AGN.

    This is the main entry point for using AGN with a real language model.
    It handles model loading, tokenizer loading, and AGN wrapper creation.

    GPU Auto-Detection:
        By default, auto-detects GPU (CUDA/ROCm/MPS) and uses bfloat16.
        Pass force_cpu=True to override and use CPU only.

    Args:
        model_name_or_path: HuggingFace model name or local path.
                           Default: "openbmb/MiniCPM5-1B"
        num_patterns: Number of pattern signatures for the microglia detector.
        suppression_strength: Base suppression strength (0-2, higher = stronger).
        inject_at_layers: Which transformer layers to intercept.
            Default: [0, 6, 12, 18, 23] — sparse key layers for efficiency.
            Pass None for all layers.
        dtype: Override auto-detected dtype. If None, uses auto_dtype().
        device_map: Override auto-detected device map. If None:
                    uses "auto" for GPU, None for CPU.
        force_cpu: If True, skip GPU and use CPU with float32.
        viewport_dim: Canonical dimension for model-agnostic pattern detection.
            If None, defaults to model's hidden_dim (backward compatible).
            Set to a smaller value (e.g., 1024) for cross-architecture transfer.
        **model_kwargs: Additional kwargs passed to AutoModelForCausalLM.from_pretrained().

    Returns:
        (model, agn_wrapper, tokenizer) tuple:
            - model: The base language model
            - agn_wrapper: AGNWrapper instance for inference and training
            - tokenizer: Tokenizer for the model

    Example:
        from agn_minicpm import load_agn_model

        # Load with GPU auto-detection (uses bfloat16 on ROCm/CUDA)
        model, agn, tokenizer = load_agn_model()

        # Force CPU
        model, agn, tokenizer = load_agn_model(force_cpu=True)

        # Generate with AGN suppression
        input_ids = tokenizer("What is 15 + 27?", return_tensors="pt").input_ids
        output = agn.generate_with_agn(input_ids, max_new_tokens=50)
        print(tokenizer.decode(output[0]))

        # Train the AGN
        loss = agn.train_step(input_ids, labels=input_ids)
        loss.backward()
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Auto-detect device and dtype
    device = auto_detect_device()

    if dtype is None:
        if force_cpu:
            dtype = torch.float32
        else:
            dtype = auto_dtype(device)

    if device_map is None:
        if force_cpu or device.type == "cpu":
            device_map = None
        else:
            device_map = "auto"

    # Print GPU info
    gi = gpu_info()
    if gi["is_gpu"] and not force_cpu:
        backend = "ROCm" if gi["hip_version"] else "CUDA"
        print(f"GPU detected: {gi['gpu_name']} ({backend} {gi['hip_version'] or ''})")
        print(f"  Device: {gi['device']}, dtype: {gi['dtype']}")
    else:
        print(f"Using CPU (dtype: {str(dtype).split('.')[-1]})")

    print(f"Loading model from '{model_name_or_path}'...")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path, trust_remote_code=True
    )

    # Load model
    load_kwargs = {
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if dtype is not None:
        load_kwargs["dtype"] = dtype
    if device_map is not None:
        load_kwargs["device_map"] = device_map
    load_kwargs.update(model_kwargs)

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path, **load_kwargs
    )

    # Determine actual device of model
    try:
        model_device = next(model.parameters()).device
    except StopIteration:
        model_device = device

    print(f"Model loaded: {type(model).__name__} "
          f"(hidden={model.config.hidden_size}, layers={model.config.num_hidden_layers})")
    print(f"  On device: {model_device}, dtype: {next(model.parameters()).dtype}")

    # Create AGN wrapper
    print(f"Creating AGNWrapper (patterns={num_patterns}, strength={suppression_strength})...")

    # Default to sparse injection layers for efficiency (every ~6th layer + last).
    # Cuts AGN compute from 45% to ~9% of generation time.
    # To use all layers, pass inject_at_layers=list(range(num_layers)) explicitly.
    if inject_at_layers is None and model.config.num_hidden_layers >= 12:
        num_layers = model.config.num_hidden_layers
        inject_at_layers = sorted(set([0, num_layers // 4, num_layers // 2,
                                      3 * num_layers // 4, num_layers - 1]))

    # If viewport_dim is explicitly set, warn if it differs from model hidden_dim
    if viewport_dim is not None and viewport_dim != model.config.hidden_size:
        print(f"  Viewport: {viewport_dim} (model hidden: {model.config.hidden_size}) "
              f"— enables cross-architecture AGN transfer")

    agn_wrapper = AGNWrapper(
        base_model=model,
        num_patterns=num_patterns,
        suppression_strength=suppression_strength,
        inject_at_layers=inject_at_layers,
        viewport_dim=viewport_dim,
    )

    print(f"AGN initialized with {len(agn_wrapper.agn.glial_layers)} glial layers")

    return model, agn_wrapper, tokenizer


def save_agn(agn_wrapper: AGNWrapper, path: str) -> None:
    """Save an AGN's cellular memory to disk.

    Saves the glial network's learned pattern signatures, suppression
    weights, and gate parameters so they can be transferred to another
    model or persisted across sessions. Also saves metadata (hidden_dim,
    viewport_dim, num_patterns, inject_at_layers) needed for reconstruction.

    The viewport_dim is saved so that cross-architecture loading can
    create appropriate viewport projections for the target model.

    Args:
        agn_wrapper: An AGNWrapper instance (trained or untrained).
        path: File path (``.pt`` or ``.pth``) to save the state.

    Example:
        model, agn, tok = load_agn_model()
        # ... train the AGN ...
        save_agn(agn, "agn_cellular_memory.pt")
    """
    # Determine actual viewport dimension used by the pattern detector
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
    path: str,
    base_model: nn.Module,
    suppression_strength: float = 1.0,
    viewport_dim: Optional[int] = None,
) -> AGNWrapper:
    """Load a saved AGN and attach it to a (possibly different) base model.

    This enables glial cellular memory transfer: train the AGN on Model A,
    save it, then load it onto Model B (potentially different architecture).
    The AGN's pattern vectors (in canonical viewport space) transfer directly
    across architectures; only the viewport projections are initialized fresh.

    Args:
        path: Path to a saved ``.pt`` file from :func:`save_agn`.
        base_model: The model to attach the loaded AGN to.
        suppression_strength: Override suppression strength (default from
            the saved state is used if not provided).
        viewport_dim: Canonical dimension for pattern detection. If None,
            uses the saved viewport_dim (or hidden_dim if backward compat).
            Set to match the saved AGN's viewport_dim for cross-architecture
            transfer.

    Returns:
        An AGNWrapper with the loaded glial network attached to
        ``base_model``.

    Example:
        # Cross-architecture transfer: load MiniCPM-trained AGN onto Qwen
        model_b, _, tok_b = load_agn_model("Qwen/Qwen3.5-4B", viewport_dim=1024)
        agn_b = load_agn("mini_cpm_agn.pt", model_b, viewport_dim=1024)
        output = agn_b.generate_with_agn(input_ids)
    """
    state = torch.load(path, map_location='cpu', weights_only=False)
    saved_hidden_dim = state['hidden_dim']
    inject_at_layers = state['inject_at_layers']
    num_patterns = state.get('num_patterns', 4)
    saved_viewport_dim = state.get('viewport_dim', saved_hidden_dim)
    model_hidden = getattr(base_model.config, 'hidden_size', saved_hidden_dim)

    # Determine viewport dimension for the new model
    if viewport_dim is None:
        viewport_dim = saved_viewport_dim

    # Check compatibility
    if model_hidden != saved_hidden_dim:
        if viewport_dim == saved_hidden_dim:
            # Old-style AGN (no explicit viewport) loaded onto different architecture
            print(f"  Warning: model hidden_dim={model_hidden} differs from saved "
                  f"hidden_dim={saved_hidden_dim}.")
            print(f"  The AGN pattern vectors ({saved_hidden_dim}-dim) will be "
                  f"projected via a new viewport adapter ({viewport_dim}-dim).")
            print(f"  Consider training the viewport adapter with viewport-only fine-tuning.")
        else:
            # Cross-architecture transfer via canonical viewport space
            print(f"  Cross-architecture load: saved model had {saved_hidden_dim}-dim hidden, "
                  f"target model has {model_hidden}-dim hidden.")
            print(f"  Pattern vectors live in {viewport_dim}-dim viewport space — transferred directly.")
            print(f"  Viewport projections (Linear {model_hidden}→{viewport_dim}) initialized fresh.")

    # Create wrapper with NEW viewport projections for the target model
    wrapper = AGNWrapper(
        base_model=base_model,
        num_patterns=num_patterns,
        suppression_strength=suppression_strength,
        inject_at_layers=inject_at_layers,
        viewport_dim=viewport_dim if viewport_dim != saved_hidden_dim else None,
    )

    # Load state dict, stripping old viewport parameters (model-specific)
    agn_sd = state['agn_state_dict']
    cleaned_sd = {}
    for k, v in agn_sd.items():
        # Skip viewport_in/out weights: these are tied to the source model's hidden_dim
        if 'viewport_in' in k or 'viewport_out' in k:
            continue
        cleaned_sd[k] = v

    # Attempt to load; fall back to per-key shape matching if mismatches occur
    # When hidden dims differ (cross-architecture transfer), suppression/gate/signal_combiner
    # layers have different shapes and need to be skipped.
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
            else:
                target_shape = tuple(target_sd[k].shape) if k in target_sd else "N/A"
                print(f"  Skipping {k}: shape mismatch "
                      f"(saved {tuple(v.shape)}, target {target_shape})")
        missing, unexpected = wrapper.agn.load_state_dict(final_sd, strict=False)
        kept = len(final_sd)
        total = len(target_sd)
        print(f"  Loaded {kept}/{total} parameter groups across architectures "
              f"(pattern detection transferred, suppression/gate layers fresh)")
    else:
        missing, unexpected = wrapper.agn.load_state_dict(cleaned_sd, strict=False)

    if missing:
        non_viewport_missing = [k for k in missing if 'viewport' not in k]
        if non_viewport_missing and len(non_viewport_missing) < 10:
            print(f"  New keys (uninitialized): {non_viewport_missing[:5]}...")
    if unexpected:
        print(f"  Skipped {len(unexpected)} saved keys (architecture-specific)")

    # Log cross-architecture summary
    pattern_keys = [k for k in wrapper.agn.state_dict() if 'pattern_vectors' in k]
    loaded_pattern_keys = [k for k in pattern_keys if k not in missing]
    if loaded_pattern_keys:
        print(f"  ✅ Pattern vectors transferred ({len(loaded_pattern_keys)} layer(s))")

    # Sync AGN to model device
    wrapper._sync_agn_device()
    return wrapper


def transfer_agn(
    source_wrapper: AGNWrapper,
    target_model: nn.Module,
    suppression_strength: float = 1.0,
) -> AGNWrapper:
    """Transfer AGN cellular memory to a new model (in-memory, no disk).

    Extracts the glial network state from ``source_wrapper`` and attaches
    it to ``target_model``. The original wrapper is unchanged.

    Supports cross-architecture transfer via viewport adapter:
    - Pattern vectors (in viewport space) transfer directly
    - Viewport projections (model-specific) are initialized fresh
    - Suppression/gate layers with shape mismatches are initialized fresh

    Args:
        source_wrapper: Existing AGNWrapper with (possibly trained) AGN.
        target_model: The new model to attach the AGN to.
        suppression_strength: Override suppression strength.

    Returns:
        A new AGNWrapper with the transferred glial network attached to
        ``target_model``.

    Example:
        model_a, agn_a, tok = load_agn_model("model-A")
        # ... train agn_a ...

        # Transfer to model B without saving to disk
        model_b, _, _ = load_agn_model("model-B")
        agn_b = transfer_agn(agn_a, model_b)
    """
    num_patterns = len(source_wrapper.agn.glial_layers[0].pattern_detector.pattern_vectors)
    source_vp = source_wrapper.agn.glial_layers[0].pattern_detector.viewport_dim
    source_hidden = source_wrapper.hidden_dim
    target_hidden = getattr(target_model.config, 'hidden_size', source_hidden)

    # Use viewport_dim if the source explicitly used one and target differs
    use_vp = source_vp if source_vp != source_hidden or source_vp != target_hidden else None

    target_wrapper = AGNWrapper(
        base_model=target_model,
        num_patterns=num_patterns,
        suppression_strength=suppression_strength,
        inject_at_layers=source_wrapper.inject_at_layers,
        viewport_dim=use_vp,
    )

    # Strip viewport_in/out params and skip shape mismatches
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
    # HCR Core
    'HCRNeuron',
    'JointDistributionLayer', 
    'BidirectionalHCRCell',
    'create_hcr_stack',
    # Pattern Detection
    'PatternSignature',
    'MicrogliaDetector',
    'AdaptiveMicroglia',
    # Resource Allocation
    'ComputeBudget',
    'LayerSkipController',
    'AstrocyteResourceAllocator',
    # Gate Control
    'PathwayGate',
    'SuppressionMechanism',
    'OligodendrocyteGateController',
    'GlialFeedbackLoop',
    # Main Classes
    'GlialLayer',
    'GlialNetwork',
    'AGNWrapper',
    'create_agn_for_model',
    'SuppressionConfig',
    'load_agn_model',
    'save_agn',
    'load_agn',
    'transfer_agn',
    'auto_detect_device',
    'auto_dtype',
    'gpu_info'
]

__version__ = '0.1.0'