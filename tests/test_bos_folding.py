"""Token 0 is read exactly, whether or not tile 0 was selected (CPU)."""
import pytest
import torch

import stable_dllm as sd
from stable_dllm.sparse_attention import TileLists, merge_groups_reference

SCALE = 128 ** -0.5


def tensors(length=64 * 8 + 32, seed=0, sink=0.0):
    g = torch.Generator().manual_seed(seed)
    q, k = (torch.randn(8, 32, 128, generator=g).bfloat16(), torch.randn(2, length, 128, generator=g).bfloat16())
    v = torch.randn(2, length, 128, generator=g).bfloat16()
    k[:, 0] = (sink * q.view(2, 4, 32, 128).float().mean((1, 2)) * 10 + k[:, 0].float()).bfloat16()
    keep = torch.rand(8, 9, generator=g) < 0.5
    keep[:, 8], keep[::2, 0] = True, False
    return q, k, v, keep


@pytest.mark.parametrize("splits", [1, 3, 4])
@pytest.mark.parametrize("sink", [0.0, 5.0])
def test_sparse_attention_equals_masked_softmax(splits, sink):
    q, k, v, keep = tensors(sink=sink)
    attention = sd.SparseAttention(8, 9, SCALE, "cpu", splits=splits, dtype=torch.float32)
    attention.update(keep)
    want, _ = sd.attention_reference(q, k, v, SCALE, keep=keep, include_bos=True)
    torch.testing.assert_close(attention(q, k, v).transpose(0, 1), want, atol=2e-5, rtol=1e-4)


def test_full_map_is_dense_attention():
    q, k, v, _ = tensors()
    attention = sd.SparseAttention(8, 9, SCALE, "cpu", dtype=torch.float32)
    attention.update(torch.ones(8, 9, dtype=torch.bool))
    want, _ = sd.attention_reference(q, k, v, SCALE)
    torch.testing.assert_close(attention(q, k, v).transpose(0, 1), want, atol=2e-5, rtol=1e-4)


def test_fold_formula():
    """``value + sigmoid(z_bos - z_kept) * (v_bos - value)`` is the softmax over the union."""
    g = torch.Generator().manual_seed(1)
    logits, values = torch.randn(3, 5, 7, generator=g), torch.randn(3, 7, 4, generator=g)
    kept = torch.einsum("url,uld->urd", logits[..., 1:].softmax(-1), values[:, 1:])
    folded = merge_groups_reference(kept[None], logits[..., 1:].logsumexp(-1)[None], bos_logit=logits[..., 0],
                                    bos_value=values[:, 0], bos_missing=torch.ones(3, dtype=torch.bool))
    torch.testing.assert_close(folded, torch.einsum("url,uld->urd", logits.softmax(-1), values))


def test_groups_partition_the_tiles_of_every_head():
    _, _, _, keep = tensors()
    lists = TileLists(8, 9, 4, "cpu").update(keep)
    groups = torch.stack([lists.group(s) for s in range(4)])
    assert torch.equal(groups.sum(0), keep.long())
    sizes = groups.sum(-1)
    assert (sizes.amax(0) - sizes.amin(0)).max() <= 1                                              # evenly dealt


def test_bos_column_and_bos_inputs_agree():
    q, k, _, _ = tensors(sink=3.0)
    scores = torch.einsum("urd,uld->url", q.float(), k.float().repeat_interleave(4, 0)) * SCALE
    padded = torch.nn.functional.pad(scores, (0, 32), value=-float("inf")).view(8, 32, 9, 64)
    lm = padded.logsumexp(-1).transpose(1, 2).contiguous()
    direct = sd.allocate_tiles(lm, first_mandatory=8, per_head=2, cap=5, bos=sd.BosInputs(q, k, SCALE))
    column = torch.cat((lm, torch.zeros(8, 1, 32)), 1).contiguous()
    sd.split_off_bos(column, 9, scores[..., 0])
    assert torch.equal(direct, sd.allocate_tiles(column, first_mandatory=8, per_head=2, cap=5, tiles=9))


def test_paged_sparse_attention_equals_contiguous():
    g = torch.Generator().manual_seed(0)
    n, length, dim = 200, 64 * 4 + 200, 64
    q = torch.randn(n, 4, dim, generator=g).bfloat16() * 0.2
    k, v = (torch.randn(2, 464, dim, generator=g).bfloat16() for _ in range(2))
    table = torch.randperm(40, generator=g)[:29].int()
    cache = torch.zeros(40, 2, 16, 2 * dim, dtype=torch.bfloat16)
    cache[table.long()] = torch.cat((k, v), -1).view(2, 29, 16, 2 * dim).transpose(0, 1)
    keep = torch.rand(8, 8, generator=g) < 0.5
    keep[:, 4:], keep[::2, 0] = True, False
    paged = sd.PagedSparseAttention(4, dim, max_tokens=1024, device="cpu")
    paged.update(0, keep, cache, table, length, n)
    got = paged(0, q, cache, table, torch.zeros(n, 4, dim))
    for block, rows in enumerate((slice(0, 128), slice(128, n))):
        want, _ = sd.attention_reference(q[rows].transpose(0, 1), k[:, :length], v[:, :length], 1.0,
                                         keep=keep[block::2], include_bos=True)
        torch.testing.assert_close(got[rows].transpose(0, 1), want, atol=1e-5, rtol=1e-4)
