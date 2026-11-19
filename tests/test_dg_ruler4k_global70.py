"""Independent integer budget, exact short-sequence mass, and clock tests."""
from types import SimpleNamespace

import pytest
import torch

from experiments.diffusiongemma_ruler4k_20261120.runtime import mass_mask, optional_quota, refresh_due


@pytest.mark.parametrize('tiles', [1, 3, 10, 11, 63, 68, 70, 71])
@pytest.mark.parametrize('equal_scores', [False, True])
def test_mass_rank_matches_direct_valid_token_softmax(tiles, equal_scores):
    rng = torch.Generator().manual_seed(71)
    rows = 4
    logits = torch.randn(3, tiles, 64, rows, generator=rng, dtype=torch.float64)
    if equal_scores:
        logits.zero_()
    logits[1, :, :, -1] = -torch.inf
    logits[1, -1, 35:, :] = -torch.inf
    logits[2, max(1, tiles - 11):] = -torch.inf
    logits[2, :, :, 2:] = -torch.inf
    mandatory = torch.arange(tiles) >= max(0, tiles - 5)
    stats = SimpleNamespace(lm=logits.logsumexp(2).float())
    keep = mass_mask(stats, mandatory)
    mass = logits.flatten(1, 2).softmax(dim=1).nan_to_num().reshape(logits.shape).sum(2).amax(-1)
    expected = torch.zeros_like(keep)
    for u in range(len(logits)):
        eligible = [j for j in range(tiles) if torch.isfinite(logits[u, j]).any()]
        forced = [j for j in eligible if mandatory[j]]
        optional = sorted(set(eligible) - set(forced), key=lambda j: (-float(mass[u, j]), j))
        quota = max(0, (3 * len(eligible) + 9) // 10 - len(forced))
        expected[u, forced + optional[:quota]] = True
    assert torch.equal(keep, expected)
    assert not stats.fallback_units.any()


def test_quota_and_refresh_boundaries():
    assert optional_quota(torch.tensor([1, 10, 11, 71, 71]), torch.tensor([1, 0, 1, 4, 30])).tolist() == [0, 3, 3, 18, 0]
    assert [step for step in range(1, 49) if refresh_due(step)] == list(range(1, 49, 4))
