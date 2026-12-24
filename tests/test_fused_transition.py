"""One fused pass equals commit followed by step 0 (CPU)."""
import pytest
import torch

import stable_dllm as sd

SCALE, BLOCK = 128 ** -0.5, 32


def tensors(units=8, kv=2, total=64 * 6 + 32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(units, 2 * BLOCK, 128, generator=g).bfloat16(),
            *(torch.randn(kv, total, 128, generator=g).bfloat16() for _ in range(2)))


def separate(q, k, v):
    total = k.shape[1]
    commit, _ = sd.attention_reference(q[:, :BLOCK], k[:, :total - BLOCK], v[:, :total - BLOCK], SCALE)
    step0, _ = sd.attention_reference(q[:, BLOCK:], k, v, SCALE)
    return torch.cat((commit, step0), 1)


def test_fused_equals_two_passes():
    q, k, v = tensors()
    torch.testing.assert_close(sd.fused_reference(q, k, v, SCALE).transpose(0, 1), separate(q, k, v), atol=1e-6,
                               rtol=1e-5)


@pytest.mark.parametrize("kind", [sd.GqaMergeFused, sd.SplitFused])
def test_unit_layout_kernels(kind):
    q, k, v = tensors()
    out = kind(8, 2, k.shape[1], SCALE, "cpu", dtype=torch.float32)(q, k, v)
    torch.testing.assert_close(out.transpose(0, 1), separate(q, k, v), atol=1e-6, rtol=1e-5)


def test_native_layout_kernel_with_two_requests():
    q, k, v = tensors(units=16, kv=4)
    fused = sd.NativeFused(2, 8, 2, k.shape[1], SCALE, "cpu", dtype=torch.float32)
    out = fused(q.view(2, 8, 64, 128).transpose(1, 2), k, v)
    torch.testing.assert_close(out.transpose(1, 2).reshape(16, 64, 128), separate(q, k, v), atol=1e-6, rtol=1e-5)


def test_commit_rows_ignore_the_new_block():
    q, k, v = tensors()
    a = sd.fused_reference(q, k, v, SCALE)
    k2, v2 = k.clone(), v.clone()
    k2[:, -BLOCK:], v2[:, -BLOCK:] = 7., 7.
    b = sd.fused_reference(q, k2, v2, SCALE)
    assert torch.equal(a[:BLOCK], b[:BLOCK]) and not torch.equal(a[BLOCK:], b[BLOCK:])


def test_store_keys_values():
    g = torch.Generator().manual_seed(0)
    k_new, v_new = (torch.randn(2, 64, 2, 128, generator=g).bfloat16() for _ in range(2))
    k, v = (torch.zeros(4, 256, 128, dtype=torch.bfloat16) for _ in range(2))
    k[:, :64] = torch.randn(4, 64, 128, generator=g).bfloat16() * 2
    keys8 = sd.FP8KeyStore(4, 256, 128, "cpu").extend(k, 64)
    sd.store_keys_values(k_new, v_new, k, v, 64, keys8, commit_rows=32)
    assert torch.equal(k[3, 64:128], k_new[1, :, 1]) and torch.equal(v[2, 64:128], v_new[1, :, 0])
    restored = keys8.buf[:, 64:96].float() * keys8.scale[:, None]
    assert (restored - k[:, 64:96].float()).abs().max() < 0.3 and keys8.filled == 64


def test_carry_keeps_old_choices_and_everything_new():
    previous = torch.tensor([[True, False, True, True, True]])
    keep = sd.carry_tiles(previous, previous_prefix=3, prefix=5, tiles=7)
    assert keep.tolist() == [[True, False, True, True, True, True, True]]


def test_transition_choice_follows_block_size():
    config = sd.StableDLLMConfig()
    assert config.resolve_transition(block=32, queries_per_kv_head=4) == "fuse"
    assert config.resolve_transition(block=256, queries_per_kv_head=8) == "carry"
    assert sd.fusion_speedup(32, 4) > 1.5 and sd.fusion_speedup(256, 8) == 1.0
