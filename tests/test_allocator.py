"""The tile allocator and FP8 discovery against direct definitions (CPU)."""
import math

import pytest
import torch

import stable_dllm as sd
from stable_dllm.allocator import priorities_reference


def mass(units=8, tiles=12, rows=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (3 * torch.randn(units, tiles, rows, generator=g)).contiguous()


def brute_force(log_mass, m0, total, cap, per):
    """Definition of the priority, written as plain loops for one request."""
    entries = []
    for u in range(per):
        p = log_mass[u].double().softmax(0)
        order = sorted(range(m0), key=lambda j: (-float(p[j].float().max()), j))[:cap]
        residual = 1 - p[m0:].sum(0)
        start = residual.clone()
        for rank, j in enumerate(order):
            score = (residual / start.clamp_min(1e-6).sqrt()).max().clamp_min(0)
            entries.append((-float(score.float()), rank, u, j))
            residual = residual - p[j]
    keep = torch.zeros(per, log_mass.shape[1], dtype=torch.bool)
    keep[:, m0:] = True
    for _, _, u, j in sorted(entries)[:total]:
        keep[u, j] = True
    return keep


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("per_head", [1, 3])
def test_matches_definition(seed, per_head):
    lm = mass(seed=seed)
    keep = sd.allocate_tiles(lm, first_mandatory=11, per_head=per_head, cap=2 * per_head + 1)
    assert torch.equal(keep, brute_force(lm, 11, 8 * per_head, 2 * per_head + 1, 8))


def test_budget_cap_and_mandatory_tiles():
    lm = mass(units=16, tiles=20)
    keep = sd.allocate_tiles(lm, first_mandatory=18, per_head=3, cap=6, batch=2)
    assert keep[:, 18:].all()
    assert keep[:8, :18].sum() == keep[8:, :18].sum() == 24                      # every request spends its own budget
    assert keep[:, :18].sum(1).max() <= 6


def test_requests_are_independent():
    a, b = mass(seed=1), mass(seed=2)
    both = sd.allocate_tiles(torch.cat((a, b)), first_mandatory=11, per_head=2, cap=5, batch=2)
    assert torch.equal(both[:8], sd.allocate_tiles(a, first_mandatory=11, per_head=2, cap=5))
    assert torch.equal(both[8:], sd.allocate_tiles(b, first_mandatory=11, per_head=2, cap=5))


def test_heads_with_spread_mass_get_more_tiles():
    lm = torch.full((2, 12, 32), -20.)
    lm[0, 0], lm[1, :11], lm[:, 11] = 0., 0., -20.              # head 0 looks at one tile, head 1 at all of them
    keep = sd.allocate_tiles(lm, first_mandatory=11, per_head=4, cap=8)
    assert keep[1, :11].sum() > keep[0, :11].sum()


def test_first_priority_uses_the_square_root_scale():
    lm = mass()
    _, score = priorities_reference(lm, 11, 4)
    prefix = 1 - lm.double().softmax(1)[:, 11:].sum(1)
    torch.testing.assert_close(score[:, 0], prefix.sqrt().amax(-1).float())


def test_dead_rows_and_empty_prefix():
    lm = mass()
    lm[:, :, 5] = -math.inf
    keep = sd.allocate_tiles(lm, first_mandatory=11, per_head=2, cap=5)
    assert keep[:, :11].sum() == 16
    assert sd.allocate_tiles(lm, first_mandatory=0, per_head=0, cap=0).all()


def test_budget_rule():
    config = sd.StableDLLMConfig(skip_rate=0.95)
    budget = config.budget(length=32768 + 32, block_start=32768)
    assert (budget.tiles, budget.prefix_tiles) == (513, 512)
    assert abs(1 - (budget.per_head + 1) / budget.tiles - 0.95) < 2 / 513
    assert budget.cap >= budget.per_head


@pytest.mark.parametrize("length", [64 * 9 + 32, 64 * 10])
def test_discovery_is_close_and_exact_near_the_block(length):
    g = torch.Generator().manual_seed(0)
    q, k = (torch.randn(8, 32, 128, generator=g).bfloat16(), torch.randn(2, 640, 128, generator=g).bfloat16())
    first = (length - 32) // 64
    store = sd.FP8KeyStore(2, 640, 128, "cpu").extend(k, 64 * first)
    got = sd.discover_tiles(q, k, store, 128 ** -0.5, first, length)
    scores = torch.einsum("urd,uld->url", q.float(), k.float().repeat_interleave(4, 0)) * 128 ** -0.5
    scores[..., length:] = -math.inf
    want = scores.view(8, 32, 10, 64).logsumexp(-1).transpose(1, 2)[:, :sd.tile_count(length)]
    torch.testing.assert_close(got[:, first:], want[:, first:], atol=1e-4, rtol=1e-4)
    assert (got[:, :first] - want[:, :first]).abs().max() < 0.05


def test_paged_discovery_equals_contiguous():
    g = torch.Generator().manual_seed(0)
    k, q = torch.randn(1, 640, 512, generator=g).bfloat16(), torch.randn(8, 128, 512, generator=g).bfloat16()
    table = torch.randperm(50, generator=g)[:40].int()
    cache = torch.zeros(50, 1, 16, 1024, dtype=torch.bfloat16)
    cache[table.long(), :, :, :512] = k.view(1, 40, 16, 512).transpose(0, 1)
    flat = sd.FP8KeyStore(1, 640, 512, "cpu").extend(k, 512)
    paged = sd.FP8KeyStore(1, 640, 512, "cpu").extend(cache, 512, table)
    a = sd.discover_tiles(q, k, flat, 0.05, 8, 640)
    b = sd.discover_tiles_paged(q, cache, table, paged, 8, 640, scale=0.05)
    torch.testing.assert_close(a, b)
