"""When each denoising step selects tiles, reuses them, or runs dense."""
from __future__ import annotations

from enum import Enum

from .config import StableDLLMConfig


class Action(str, Enum):
    """What one denoising step does in the sparse layers."""

    DENSE = "dense"
    """Read the whole prefix."""
    FUSED = "fused"
    """One dense pass that commits the previous block and runs step 0 of this block."""
    CARRY = "carry"
    """Reuse the previous block's tiles; every newly committed tile is kept."""
    SELECT = "select"
    """Scan the FP8 keys, select tiles, and read them."""
    REUSE = "reuse"
    """Read the tiles of the last selection."""


class RefreshSchedule:
    """Maps ``(block, step)`` to an :class:`Action`. Blocks count from 1, steps from 0.

    Block 1 selects at steps 0, 4, 8, ... From block 2 on, step 0 is served by the inter-block transition, and
    selection waits until step 1, when part of the block is decoded: steps 1, 5, 9, ...
    """

    def __init__(self, config: StableDLLMConfig, transition: str):
        if transition not in ("fuse", "carry", "none"):
            raise ValueError("pass a resolved transition: 'fuse', 'carry' or 'none'")
        self.config, self.transition = config, transition

    def action(self, block: int, step: int, length: int) -> Action:
        """Action of ``step`` in ``block`` when the block sees ``length`` tokens."""
        if block < 1 or step < 0:
            raise ValueError("blocks count from 1 and steps from 0")
        later = block >= 2
        if later and step == 0 and self.transition == "fuse":
            return Action.FUSED                                     # exact, so also used below the dense crossover
        if not self.config.uses_sparse(length):
            return Action.DENSE
        if later and step == 0 and self.transition == "carry":
            return Action.CARRY
        first = 1 if later and self.transition != "none" else 0
        return Action.SELECT if (step - first) % self.config.refresh_period == 0 else Action.REUSE

    def commits_separately(self, block: int) -> bool:
        """Whether ``block`` is committed by its own pass (``False``: the next block's fused step 0 commits it)."""
        return self.transition != "fuse"
