"""FlashAttention-4 loader and an exact PyTorch reference for machines without it.

The GPU path calls the FlashAttention-4 forward kernel that ships inside vLLM (``vllm.vllm_flash_attn.cute``). Set
``STABLE_DLLM_FA4_PATH`` to a directory to load a separately installed build of its Python dependencies.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import math
import os
import sys
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import torch

from .config import KV_TILE

# FA4 prints this at every kernel compilation, about an argument that is never set here.
warnings.filterwarnings("ignore", message="Argument aux_data")


@dataclass(frozen=True)
class FA4:
    """Handles into the installed FlashAttention-4 build."""

    forward: Callable[..., Any]
    block_lists: type
    """``BlockSparseTensorsTorch``."""
    interface: Any


@lru_cache(maxsize=1)
def load() -> FA4:
    """Import FlashAttention-4 once. Raises ``ImportError`` with a hint if it is not installed."""
    path = os.environ.get("STABLE_DLLM_FA4_PATH")
    if path:
        for entry in (path, os.path.join(path, "nvidia_cutlass_dsl", "dsl_packages")):
            if entry not in sys.path:
                sys.path.append(entry)
    # FA4's dtype tables mention low-precision dtypes that older PyTorch builds lack. A unique placeholder lets the
    # import succeed; attention on BF16 never reaches those entries.
    for name in ("float4_e2m1fn_x2", "float8_e8m0fnu", "float8_e4m3fnuz", "float8_e5m2fnuz"):
        if not hasattr(torch, name):
            setattr(torch, name, type(f"missing_{name}", (), {})())
    try:
        from vllm.vllm_flash_attn.cute import interface
        from vllm.vllm_flash_attn.cute.block_sparsity import BlockSparseTensorsTorch
    except ImportError as error:
        raise ImportError("GPU execution needs vLLM built with FlashAttention-4 (Hopper). CPU tensors use the PyTorch "
                          "reference and need neither.") from error
    return FA4(interface._flash_attn_fwd, BlockSparseTensorsTorch, interface)


_FORWARD_KERNEL = "vllm.vllm_flash_attn.cute.flash_fwd_sm90"
_FULL_RANGE = "if const_expr(self._mDynamicCausal is not None):\n"
_WINDOW_RANGE = "if const_expr(self._mDynamicCausal is not None and not self.is_local):\n"
_RANGE_RESETS = (_FULL_RANGE + " " * 24 + "psc_producer = ",                                      # loads keys and values
                 _FULL_RANGE + " " * 16 + "# Per-sequence causal: psc == 0")                      # consumes them


def skip_blocks_outside_window() -> bool:
    """Make FA4's sliding-window layers load only the keys inside the window.

    For a bidirectional block, vLLM 0.30's FA4 kernel walks over the whole context and masks everything outside the window.
    Outputs are the same either way, but at long contexts the local layers would dominate the run time. Dense and sparse
    decoding both benefit. Call this before the first attention call: it installs an edited copy of the kernel's source.

    Returns ``False``, with a warning, if the installed FlashAttention-4 has a different source; it is then left as it is.
    """
    loaded = sys.modules.get(_FORWARD_KERNEL)
    if getattr(loaded, "skips_blocks_outside_window", False):
        return True
    source = Path(importlib.util.find_spec(_FORWARD_KERNEL).origin).read_text(encoding="utf-8")
    if any(source.count(text) != 1 for text in _RANGE_RESETS):
        warnings.warn("unexpected FlashAttention-4 version: local layers keep scanning the whole context")
        return False
    for text in _RANGE_RESETS:
        source = source.replace(text, text.replace(_FULL_RANGE, _WINDOW_RANGE))
    # The kernel compiler reads the source from the module's file, so the edited copy has to exist on disk.
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "stable_dllm"
    path = cache / hashlib.sha256(source.encode()).hexdigest()[:16] / "flash_fwd_sm90.py"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        draft = path.with_suffix(f".{os.getpid()}.tmp")
        draft.write_text(source, encoding="utf-8")
        draft.replace(path)
    spec = importlib.util.spec_from_file_location(_FORWARD_KERNEL, path)
    module = importlib.util.module_from_spec(spec)
    package = importlib.import_module(_FORWARD_KERNEL.rpartition(".")[0])
    sys.modules[_FORWARD_KERNEL] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(_FORWARD_KERNEL)
        if loaded is not None:
            sys.modules[_FORWARD_KERNEL] = loaded
        raise
    module.skips_blocks_outside_window = True
    package.flash_fwd_sm90 = module
    interface = sys.modules.get(package.__name__ + ".interface")
    if interface is not None:
        interface.FlashAttentionForwardSm90 = module.FlashAttentionForwardSm90
    return True


def is_available() -> bool:
    """Whether FlashAttention-4 can be loaded and a CUDA device is visible."""
    if not torch.cuda.is_available():
        return False
    try:
        load()
    except ImportError:
        return False
    return True


class BufferPool:
    """Serves FA4's internal split-KV buffers from resident memory.

    FA4 allocates its partial outputs with ``torch.empty`` on every call. Inside ``with pool:`` those calls return buffers
    kept per shape, so repeated steps allocate nothing and can be captured in a CUDA graph.
    """

    def __init__(self) -> None:
        self.interface, self.buffers = load().interface, {}
        self.torch = self.interface.torch
        pool = self

        class _Torch:
            def __getattr__(self, name):
                return getattr(pool.torch, name)

            @staticmethod
            def empty(*shape, dtype=None, device=None, **kwargs):
                if len(shape) == 1 and isinstance(shape[0], (tuple, list, torch.Size)):
                    shape = tuple(shape[0])
                key = (tuple(int(s) for s in shape), dtype, str(device))
                if key not in pool.buffers:
                    pool.buffers[key] = pool.torch.empty(*shape, dtype=dtype, device=device, **kwargs)
                return pool.buffers[key]
        self._shim = _Torch()

    def __enter__(self) -> "BufferPool":
        self.interface.torch = self._shim
        return self

    def __exit__(self, *exc) -> bool:
        self.interface.torch = self.torch
        return False


def attention_reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, *,
                        keep: torch.Tensor | None = None, visible: torch.Tensor | None = None,
                        include_bos: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 attention over an arbitrary set of tiles.

    Args:
        q: ``[units, rows, D]``.
        k, v: ``[kv_heads, length, D]``; every KV head serves ``units / kv_heads`` consecutive units.
        scale: Softmax scale.
        keep: Optional ``[units, tiles]`` map; keys outside kept tiles are masked.
        visible: Optional ``[rows]`` number of leading keys each row may read (block-causal masks).
        include_bos: Let every row read token 0 even when tile 0 is not kept.

    Returns:
        ``(output [units, rows, D], log-sum-exp [units, rows])``. A row that can read nothing gets zeros and ``-inf``.
    """
    units, rows, _ = q.shape
    kv, length = k.shape[:2]
    group = units // kv
    scores = torch.einsum("urd,uld->url", q.float(), k.float().repeat_interleave(group, 0)) * scale
    if keep is not None:
        allowed = keep.repeat_interleave(KV_TILE, 1)[:, :length].clone()
        if include_bos:
            allowed[:, 0] = True
        scores = scores.masked_fill(~allowed[:, None, :], -math.inf)
    if visible is not None:
        hidden = torch.arange(length, device=q.device)[None, :] >= visible[:, None]
        scores = scores.masked_fill(hidden[None], -math.inf)
    lse = scores.logsumexp(-1)
    weights = torch.nan_to_num(scores.softmax(-1), nan=0.)
    return torch.einsum("url,uld->urd", weights, v.float().repeat_interleave(group, 0)), lse
