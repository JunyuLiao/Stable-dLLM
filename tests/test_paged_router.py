"""The router behind the vLLM integration, driven by hand over a small paged cache (CPU)."""
import pytest
import torch

import stable_dllm as sd
from stable_dllm.models import PagedRouter

HEADS, KV, DIM, PAGE, ROWS, PROMPT = 16, 2, 64, 16, 256, 1024


@pytest.fixture
def cache():
    g = torch.Generator().manual_seed(0)
    pages = torch.randn(140, KV, PAGE, 2 * DIM, generator=g).bfloat16()
    return pages, torch.randperm(140, generator=g).int()


def router(**config):
    return PagedRouter(sd.StableDLLMConfig(**config), heads=HEADS, kv_heads=KV, dim=DIM, max_tokens=2048, device="cpu")


def queries(seed):
    return torch.randn(ROWS, HEADS, DIM, generator=torch.Generator().manual_seed(seed)).bfloat16() * 0.3


def denoise(r, cache, step, start=PROMPT):
    r.begin_pass("denoise", start + ROWS, start)
    out = torch.zeros(ROWS, HEADS * DIM)
    return r.attention(5, queries(step), *cache, out, n=ROWS), out


def dense(cache, step, length):
    pages, table = cache
    kv = pages[table[:length // PAGE].long()].transpose(0, 1).flatten(1, 2)
    out, _ = sd.attention_reference(queries(step).transpose(0, 1), kv[..., :DIM], kv[..., DIM:], 1.0)
    return out.transpose(0, 1).reshape(ROWS, -1)


def test_keeping_every_tile_is_dense(cache):
    r = router(skip_rate=1e-9, head_cap_factor=100.0)
    r.begin_pass("prefill", PROMPT, 0)
    for step in range(3):
        used, out = denoise(r, cache, step)
        assert used
        torch.testing.assert_close(out, dense(cache, step, PROMPT + ROWS), atol=1e-4, rtol=1e-4)


def test_schedule_budget_and_carry(cache):
    r = router(skip_rate=0.6)
    r.begin_pass("prefill", PROMPT, 0)
    selected = []
    for step in range(6):
        denoise(r, cache, step)
        selected.append(r.keep[5][0])
    assert selected[0] is selected[3] and selected[4] is not selected[3] and selected[4] is selected[5]
    prefix, budget = PROMPT // 64, r.config.budget(PROMPT + ROWS, PROMPT)
    assert selected[0][:, prefix:].all()
    assert selected[0][:, :prefix].sum() == 2 * HEADS * budget.per_head
    r.begin_pass("commit", PROMPT + ROWS, PROMPT)
    assert r.attention(5, queries(0), *cache, torch.zeros(ROWS, HEADS * DIM), n=ROWS) is False        # commits stay dense
    denoise(r, cache, 6, start=PROMPT + ROWS)                                                         # step 0 carries tiles
    carried = r.keep[5][0]
    assert torch.equal(carried[:, :prefix], selected[5][:, :prefix]) and carried[:, prefix:].all()
    denoise(r, cache, 7, start=PROMPT + ROWS)                                                         # step 1 selects
    assert r.keep[5][0] is not carried


def test_new_prompt_resets_the_router(cache):
    r = router(skip_rate=0.6)
    for _ in range(2):
        r.begin_pass("prefill", PROMPT, 0)
        assert r.block == 0 and not r.keep and not r.previous
        denoise(r, cache, 0)
        assert r.block == 1 and r.action(5, 32) == sd.Action.SELECT


def test_disabled_or_fused_router(cache):
    r = router()
    r.enabled = False
    assert denoise(r, cache, 0)[0] is False
    with pytest.raises(ValueError):
        router(transition_mode="fuse")
