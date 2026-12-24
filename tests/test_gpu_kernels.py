"""Triton and FlashAttention-4 kernels against the PyTorch references (needs a Hopper GPU)."""
import pytest
import torch

import stable_dllm as sd
from stable_dllm.fused_transition import make_dense, make_fused

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not sd.is_available(), reason="needs a GPU with FlashAttention-4")]
SCALE = 128 ** -0.5


def tensors(units, kv, length, rows=32, dim=128, seed=0):
    g = torch.Generator("cuda").manual_seed(seed)
    make = lambda *s: torch.randn(*s, generator=g, device="cuda").bfloat16()
    return make(units, rows, dim), make(kv, length, dim), make(kv, length, dim)


def close(got, want, tol=2e-2):
    assert (got.float() - want.float()).abs().max() < tol


@pytest.mark.parametrize("batch,heads,kv", [(1, 32, 8), (4, 32, 8), (8, 32, 8), (4, 16, 4)])
@pytest.mark.parametrize("commit", ["sort", "search", "topk", None])
def test_allocator(batch, heads, kv, commit):
    length, first = 64 * 128 + 32, 128
    q, k, _ = tensors(batch * heads, batch * kv, length)
    k[:, 0] *= 3
    store = sd.FP8KeyStore(batch * kv, length, 128, "cuda").extend(k, 64 * first)
    mass = sd.discover_tiles(q, k, store, SCALE, first, length)
    kw = dict(first_mandatory=first, per_head=5, cap=10, batch=batch, bos=sd.BosInputs(q, k, SCALE))
    keep, want = sd.allocate_tiles(mass, commit=commit, **kw), sd.allocate_tiles_reference(mass, **kw)
    assert torch.equal(keep.sum(1).view(batch, -1).sum(1), want.sum(1).view(batch, -1).sum(1))
    assert (keep != want).float().mean() < 1e-3                     # FP32 and FP64 may order near-ties differently


@pytest.mark.parametrize("kv,tiles", [(8, 65), (32, 129), (64, 513)])
def test_discovery(kv, tiles):
    q, k, _ = tensors(4 * kv, kv, 64 * tiles - 32)
    store = sd.FP8KeyStore(kv, 64 * tiles, 128, "cuda").extend(k, 64 * (tiles - 1))
    got = sd.discover_tiles(q, k, store, SCALE, tiles - 1, k.shape[1])
    close(got, sd.fp8_discovery.discover_tiles_reference(q, k, store, SCALE, tiles - 1, k.shape[1]), 5e-2)


def test_paged_discovery():
    g = torch.Generator("cuda").manual_seed(0)
    cache = torch.randn(300, 2, 16, 1024, generator=g, device="cuda").bfloat16()
    table, q = torch.randperm(300, device="cuda")[:272].int(), tensors(16, 1, 1, 256, 512, seed=1)[0] * 0.05
    store = sd.FP8KeyStore(2, 4352, 512, "cuda").extend(cache, 4096, table)
    got = sd.discover_tiles_paged(q, cache, table, store, 64, 4352)
    want = sd.fp8_discovery.discover_tiles_paged_reference(q, cache, table, store, 64, 4352)
    close(got, want, 5e-2)


@pytest.mark.parametrize("units,kv", [(16, 4), (32, 8), (128, 32), (256, 64)])
def test_sparse_attention(units, kv):
    length = 64 * 256 + 32
    q, k, v = tensors(units, kv, length)
    keep = torch.rand(units, 257, device="cuda") < 0.05
    keep[:, 256], keep[::2, 0] = True, False
    attention = sd.SparseAttention(units, 257, SCALE, "cuda")
    attention.update(keep)
    want, _ = sd.attention_reference(q, k, v, SCALE, keep=keep, include_bos=True)
    close(attention(q, k, v), want.transpose(0, 1))


def test_paged_sparse_attention():
    g = torch.Generator("cuda").manual_seed(0)
    cache = torch.randn(300, 2, 16, 1024, generator=g, device="cuda").bfloat16()
    table = torch.randperm(300, device="cuda")[:272].int()
    q = torch.randn(256, 16, 512, generator=g, device="cuda").bfloat16() * 0.05
    keep = torch.rand(32, 68, device="cuda") < 0.2
    keep[:, 64:], keep[::2, 0] = True, False
    attention, reference = sd.PagedSparseAttention(max_tokens=8192), sd.PagedSparseAttention(max_tokens=8192, device="cpu")
    attention.update(0, keep, cache, table, 4352, 256)
    reference.update(0, keep.cpu(), cache.cpu(), table.cpu(), 4352, 256)
    want = reference(0, q.cpu(), cache.cpu(), table.cpu(), torch.empty(256, 16, 512))
    close(attention(0, q, cache, table, torch.empty_like(q)).cpu(), want)


@pytest.mark.parametrize("batch,heads,kv", [(1, 32, 8), (4, 32, 8), (8, 32, 8), (8, 16, 4)])
def test_dense_and_fused(batch, heads, kv):
    total = 64 * 128 + 64
    q, k, v = tensors(batch * heads, batch * kv, total, rows=64)
    want = sd.fused_reference(q, k, v, SCALE)
    for kind in (sd.GqaMergeFused, sd.SplitFused):
        close(kind(batch * heads, batch * kv, total, SCALE, "cuda")(q, k, v), want)
    model = q.view(batch, heads, 64, 128).transpose(1, 2).contiguous()
    want = want.view(64, batch, heads, 128).transpose(0, 1)
    close(sd.NativeFused(batch, heads, kv, total, SCALE, "cuda")(model, k, v), want)
    close(make_fused(batch, heads, kv, total, SCALE, "cuda")(model, k, v), want)
    close(make_dense(batch, heads, kv, total, SCALE, "cuda")(model[:, 32:].contiguous(), k, v), want[:, 32:])


def test_store_keys_values():
    k_new, v_new = (torch.randn(2, 64, 8, 128, device="cuda").bfloat16() for _ in range(2))
    k, v = (torch.randn(16, 512, 128, device="cuda").bfloat16() for _ in range(2))
    store = sd.FP8KeyStore(16, 512, 128, "cuda").extend(k, 128)
    sd.store_keys_values(k_new, v_new, k, v, 128, store, commit_rows=32)
    assert torch.equal(k[9, 128:192], k_new[1, :, 1]) and torch.equal(v[9, 128:192], v_new[1, :, 1])
    want = (k[:, 128:160].float() / store.scale[:, None]).clamp(-448, 448)
    assert (store.buf[:, 128:160].float() - want).abs().max() < 32
