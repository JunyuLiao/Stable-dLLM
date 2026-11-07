"""Explicit numerical pin for TraDo's publisher RMSNorm kernel.

The kernel's default timing autotuner selects different reduction layouts in
fresh processes. This adapter retains its implementation and fixes only its
launch configuration. Apply before any model forward; never retrofit old runs.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

CONFIG = {"num_warps": 4, "num_stages": 3, "num_ctas": 1}
VARIANT = "trado_rmsnorm_w4_fixed_v1"
RUNTIME_VARIANT = "trado_rmsnorm_w4_sdpa_flash_fixed_v2"


def pin_rmsnorm(source=None, *, expected_source_sha256=None):
    """Disable timing-based selection, failing closed on late install/drift."""
    if source is None:
        from flash_attn.ops.triton import layer_norm as source
    import triton

    digest = hashlib.sha256(Path(source.__file__).read_bytes()).hexdigest()
    if expected_source_sha256 is not None and digest != expected_source_sha256:
        raise RuntimeError("TraDo RMSNorm source differs from frozen numerical pin")
    kernel = source._layer_norm_fwd_1pass_kernel
    if getattr(kernel, "_trado_numerical_pin", None) is not None:
        verify_rmsnorm(source)
        return dict(kernel._trado_numerical_pin)
    if kernel.cache or hasattr(kernel, "best_config"):
        raise RuntimeError("Install the TraDo numerical pin before the first RMSNorm forward")
    kernel.configs = [triton.Config({}, **CONFIG)]
    receipt = {"variant": VARIANT, "kernel_source_sha256": digest,
               "launch": dict(CONFIG), "timing_autotune": False,
               "scope": "all publisher RMSNorm calls, including Q/K normalization",
               "sampler_changed": False, "attention_changed": False}
    kernel._trado_numerical_pin = receipt
    verify_rmsnorm(source)
    return dict(receipt)


def verify_rmsnorm(source=None):
    """Reject accidental configuration changes before subsequent requests."""
    if source is None:
        from flash_attn.ops.triton import layer_norm as source
    kernel = source._layer_norm_fwd_1pass_kernel
    receipt = getattr(kernel, "_trado_numerical_pin", None)
    if not receipt or receipt["variant"] != VARIANT or len(kernel.configs) != 1:
        raise RuntimeError("TraDo RMSNorm numerical pin is absent or changed")
    config = kernel.configs[0]
    if config.kwargs or any(getattr(config, k) != v for k, v in CONFIG.items()):
        raise RuntimeError("TraDo RMSNorm launch configuration changed")
    if kernel.cache:
        raise RuntimeError("Unexpected timing-autotune cache under the fixed TraDo pin")
    if hasattr(kernel, "best_config") and kernel.best_config is not config:
        raise RuntimeError("TraDo RMSNorm executed another launch configuration")
    return dict(receipt)


def sdpa_flash_context():
    """Keep native SDPA on its FlashAttention backend across FA4 imports.

    The caller must hold/enter this context for the whole worker. vLLM's CUDA
    platform import otherwise silently turns off cuDNN SDPA mid-process.
    """
    from torch.nn.attention import SDPBackend, sdpa_kernel
    return sdpa_kernel(SDPBackend.FLASH_ATTENTION)


def verify_sdpa_flash():
    import torch
    flags = {name: getattr(torch.backends.cuda, name + "_sdp_enabled")()
             for name in ("flash", "cudnn", "math", "mem_efficient")}
    if flags != {"flash": True, "cudnn": False, "math": False, "mem_efficient": False}:
        raise RuntimeError("TraDo native SDPA backend differs from the frozen FlashAttention pin")
    if torch.nn.attention.current_flash_attention_impl() is not None:
        raise RuntimeError("Unexpected override of PyTorch's native FlashAttention implementation")
    return {"native_sdpa_backend": "FLASH_ATTENTION", "implementation_override": None,
            "flags": flags}
