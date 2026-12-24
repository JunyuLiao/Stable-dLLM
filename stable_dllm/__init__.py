"""Stable-dLLM: trajectory-preserving block-sparse attention for diffusion language models."""
from .allocator import AllocatorWorkspace, BosInputs, allocate_tiles, allocate_tiles_reference
from .config import KV_TILE, StableDLLMConfig, TileBudget, fusion_speedup, tile_count
from .fa4_backend import attention_reference, is_available
from .fp8_discovery import FP8KeyStore, discover_tiles, discover_tiles_paged, split_off_bos
from .fused_transition import (DenseAttention, GqaMergeFused, NativeDense, NativeFused, SplitFused, carry_tiles,
                               fused_reference, store_keys_values)
from .schedule import Action, RefreshSchedule
from .sparse_attention import PagedSparseAttention, SparseAttention

__version__ = "0.1.0"
__all__ = [
    "Action", "AllocatorWorkspace", "BosInputs", "DenseAttention", "FP8KeyStore", "GqaMergeFused", "KV_TILE",
    "NativeDense", "NativeFused", "PagedSparseAttention", "RefreshSchedule", "SparseAttention", "SplitFused",
    "StableDLLMConfig", "TileBudget", "allocate_tiles", "allocate_tiles_reference", "attention_reference", "carry_tiles",
    "discover_tiles", "discover_tiles_paged", "fused_reference", "fusion_speedup", "is_available", "split_off_bos",
    "store_keys_values", "tile_count",
]
