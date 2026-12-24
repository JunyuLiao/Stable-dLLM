"""Configuration of Stable-dLLM: one quality/speed knob (``skip_rate``) plus four structural defaults."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

KV_TILE = 64
"""Keys per tile. FlashAttention-4 on Hopper reads the KV cache in blocks of 64 tokens."""

TRANSITION_MODES = ("auto", "fuse", "carry", "none")

MACHINE_BALANCE = 202.0
"""Query rows that must share one key before attention is limited by compute instead of memory bandwidth
(H100 SXM, FlashAttention-4, 1755 MHz)."""

CROSSOVER_LENGTH = {
    "sdar": {1: 4096, 4: 4096, 8: 4096},
    "llada2": {1: 7074, 4: 5589, 8: 4401},
}
"""Context length (tokens) from which sparse steps beat dense steps, by model and batch size (H100, 1755 MHz)."""


def tile_count(length: int) -> int:
    """Number of KV tiles that cover ``length`` tokens."""
    return (length + KV_TILE - 1) // KV_TILE


@dataclass(frozen=True)
class TileBudget:
    """Prefix-tile budget of one layer at one refresh."""

    tiles: int
    """All tiles visible to the active block."""
    prefix_tiles: int
    """Tiles that lie entirely before the active block and may be skipped."""
    per_head: int
    """Average prefix tiles per head; a layer with ``H`` heads keeps exactly ``H * per_head``."""
    cap: int
    """Largest number of prefix tiles one head may receive."""


@dataclass(frozen=True)
class StableDLLMConfig:
    """Settings of Stable-dLLM.

    Args:
        skip_rate: Fraction of KV tiles to skip in sparse steps. ``0`` disables sparse attention.
        refresh_period: Denoising steps between two tile selections.
        head_cap_factor: A head may receive at most this multiple of the average budget.
        transition_mode: How to cross a block boundary. ``"fuse"`` commits block ``c`` and runs step 0 of block
            ``c+1`` in one pass. ``"carry"`` commits separately and reuses the tiles of block ``c`` in step 0 of block
            ``c+1``. ``"auto"`` picks between them from the model's shape. ``"none"`` commits separately and selects
            at step 0 (for ablations).
        crossover_length: Contexts shorter than this many tokens use dense attention.
    """

    skip_rate: float = 0.95
    refresh_period: int = 4
    head_cap_factor: float = 2.0
    transition_mode: str = "auto"
    crossover_length: int = 0

    def __post_init__(self) -> None:
        if not 0.0 <= self.skip_rate < 1.0:
            raise ValueError("skip_rate must be in [0, 1)")
        if self.refresh_period < 1:
            raise ValueError("refresh_period must be at least 1")
        if self.head_cap_factor < 1.0:
            raise ValueError("head_cap_factor must be at least 1")
        if self.transition_mode not in TRANSITION_MODES:
            raise ValueError(f"transition_mode must be one of {TRANSITION_MODES}")
        if self.crossover_length < 0:
            raise ValueError("crossover_length must be non-negative")

    @classmethod
    def for_model(cls, name: str, batch: int = 1, **overrides) -> "StableDLLMConfig":
        """Defaults for ``"sdar"``, ``"llada2"`` or ``"diffusiongemma"`` with the measured dense crossover."""
        if name not in ("sdar", "llada2", "diffusiongemma"):
            raise ValueError(f"unknown model {name!r}")
        table = CROSSOVER_LENGTH.get(name, {})
        if table and "crossover_length" not in overrides:
            overrides["crossover_length"] = table[max((b for b in table if b <= batch), default=min(table))]
        return cls(**overrides)

    def replace(self, **changes) -> "StableDLLMConfig":
        """Copy with some fields changed."""
        return replace(self, **changes)

    def uses_sparse(self, length: int) -> bool:
        """Whether a block that sees ``length`` tokens runs sparse steps."""
        return self.skip_rate > 0.0 and length >= self.crossover_length

    def budget(self, length: int, block_start: int) -> TileBudget:
        """Tile budget for an active block ``[block_start, length)``. Tiles that touch the block are always read."""
        tiles, prefix = tile_count(length), block_start // KV_TILE
        kept = math.ceil(tiles * (1.0 - self.skip_rate) - 1e-9) - (tiles - prefix)
        per_head = min(prefix, max(1, kept))
        cap = min(prefix, max(3, math.ceil(self.head_cap_factor * per_head)))
        return TileBudget(tiles, prefix, per_head, cap)

    def resolve_transition(self, block: int, queries_per_kv_head: int) -> str:
        """The transition used for blocks of ``block`` tokens when each KV head serves ``queries_per_kv_head`` heads."""
        if self.transition_mode != "auto":
            return self.transition_mode
        return "fuse" if fusion_speedup(block, queries_per_kv_head) > 1.1 else "carry"


def fusion_speedup(block: int, queries_per_kv_head: int, balance: float = MACHINE_BALANCE) -> float:
    """Predicted attention speedup of one fused pass over two separate passes.

    ``x = queries_per_kv_head * block`` query rows share every key. Below the machine balance a pass is limited by
    reading the KV cache, so a second block rides along for free; above it the pass is limited by compute and fusing
    saves nothing: ``2 * max(1, x / balance) / max(1, 2 * x / balance)``.
    """
    x = queries_per_kv_head * block / balance
    return 2.0 * max(1.0, x) / max(1.0, 2.0 * x)
