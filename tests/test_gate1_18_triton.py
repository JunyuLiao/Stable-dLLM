"""Gate 1.18 Triton kernels (fused RCE selector, BalancedSparse) against their FP32 references.

Runs on CUDA, or on CPU under the Triton interpreter with the pinned interpreter + overlay::

    TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES= PYTHONPATH=<overlay>:. <pinned python> -m pytest -q \
        tests/test_gate1_18_triton.py

(the interpreter mis-evaluates BF16 / FP8 ``tl.dot`` -- the frozen Gate 1.13 kernel shows the same -- so CPU runs use
FP16 operands and exact per-tile masses; the BF16 / FP8 paths are checked on the H100 in Stage 1 G1.1)."""
import os

import pytest
import torch

INTERP = os.environ.get("TRITON_INTERPRET") == "1"
CUDA = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not (INTERP or CUDA), reason="needs CUDA or TRITON_INTERPRET=1")
DEV = "cuda" if CUDA and not INTERP else "cpu"
DT = torch.bfloat16 if DEV == "cuda" else torch.float16


def test_fused_selector_matches_reference():
    from experiments import gate1_18_kernels as k
    from tests.test_gate1_18_kernels import exact_lm_lw, production_inputs
    q, kk, v, L, m0 = production_inputs(seed=0)
    scale = 128 ** -0.5
    cc = k.ContrastCache(2, L + 64, 128, "cpu").build(v, 64 * m0)
    lm, lw = exact_lm_lw(q, kk, v, cc, scale, m0, L)
    omega = torch.rand(8, generator=torch.Generator().manual_seed(2)) + 0.5
    sigma = torch.full((1, 32), 3.0)
    import copy
    mv = lambda x: x.to(DEV)                                                   # noqa: E731
    cd = copy.copy(cc)                       # device copy for the kernel; the FP64 reference keeps the CPU cache
    cd.mu, cd.anchor, cd.n = mv(cc.mu), mv(cc.anchor), mv(cc.n)
    for gqa in (False, True):
        for lam in (0.5, 2.0, 5.0, 10.0, 20.0):
            keep, kc = k.rce_select(mv(lm), mv(lw), mv(q), mv(kk), mv(v), cd, mv(omega), mv(sigma), scale, m0, L, lam,
                                    gqa=gqa, heads=8)
            ref, kr = k.rce_select_reference(lm, lw, q, kk, v, cc, omega, sigma, scale, m0, L, lam, gqa=gqa,
                                             heads=8)
            assert torch.equal(keep.cpu(), ref), (gqa, lam)
            assert kc.cpu().tolist() == kr.tolist()


@pytest.mark.parametrize("mode", ["gqa", "head"])
@pytest.mark.parametrize("chunk,grid", [(1, 1), (2, 3), (4, 2), (16, 3)])
def test_balanced_sparse_exact_and_invariant(mode, chunk, grid):
    from experiments import gate1_18_consumer as cs
    g = torch.Generator().manual_seed(0)
    B, H, KV, R, D, T = 2, 8, 2, 32, 128, 9
    L = T * 64 - 10
    q = (torch.randn(B * H, R, D, generator=g) * 0.5).to(DT).to(DEV)
    k = torch.randn(B * KV, L, D, generator=g).to(DT).to(DEV)
    v = torch.randn(B * KV, L, D, generator=g).to(DT).to(DEV)
    keep = torch.rand(B * H, T, generator=g) < 0.4
    keep[:, -1] = True
    keep[3] = True
    keep[5, :-1] = False
    keep = keep.to(DEV)
    c = cs.BalancedSparse(B * H, T, D ** -0.5, DEV, heads=H, mode=mode, chunk=chunk, grid=grid)
    c.pack(keep, lens=torch.tensor([L, L], dtype=torch.int32, device=DEV))
    y = c(q, k, v).float().clone()
    ref = cs.sparse_attention_reference(q, k, v, keep, D ** -0.5, heads=H)
    assert float((y - ref).abs().max()) < 2e-2
    assert int(c.sem.abs().sum()) == 0
    keep2 = keep.clone()
    keep2[H:] = (torch.rand(H, T, generator=g) < 0.8).to(DEV)
    keep2[:, -1] = True
    c.pack(keep2, lens=torch.tensor([L, L], dtype=torch.int32, device=DEV))
    y2 = c(q, k, v).float()
    assert torch.equal(y[:, :H], y2[:, :H])                                  # bitwise batch invariance
    for _ in range(3):                                                         # bitwise replay
        assert torch.equal(c(q, k, v).float(), y2)


def test_balanced_sparse_edge_cases():
    from experiments import gate1_18_consumer as cs
    g = torch.Generator().manual_seed(1)
    H, KV, R, D, T = 4, 1, 32, 128, 5
    L = T * 64 - 33
    q = (torch.randn(H, R, D, generator=g) * 0.5).to(DT).to(DEV)
    k = torch.randn(KV, L, D, generator=g).to(DT).to(DEV)
    v = torch.randn(KV, L, D, generator=g).to(DT).to(DEV)
    for name, keep in (("mandatory_only", torch.zeros(H, T, dtype=torch.bool)),
                       ("all", torch.ones(H, T, dtype=torch.bool)),
                       ("tile0_dropped", torch.tensor([[0, 1, 1, 0, 1]] * H, dtype=torch.bool))):
        keep = keep.clone()
        keep[:, -1] = True
        keep = keep.to(DEV)
        for mode in ("gqa", "head"):
            c = cs.BalancedSparse(H, T, D ** -0.5, DEV, heads=H, mode=mode, chunk=2, grid=2)
            c.pack(keep, lens=torch.tensor([L], dtype=torch.int32, device=DEV))
            y = c(q, k, v).float()
            ref = cs.sparse_attention_reference(q, k, v, keep, D ** -0.5, heads=H)
            assert float((y - ref).abs().max()) < 2e-2, (name, mode)


def test_balanced_sparse_empty_unit_writes_bos_only():
    """k_u = 0 with no mandatory tile (seqused_k = 0): the unit's output is exactly its BOS value row, finite."""
    from experiments import gate1_18_consumer as cs
    g = torch.Generator().manual_seed(2)
    H, KV, R, D, T = 8, 2, 32, 128, 4
    L = T * 64
    q = (torch.randn(H, R, D, generator=g) * 0.5).to(DT).to(DEV)
    k = torch.randn(KV, L, D, generator=g).to(DT).to(DEV)
    v = torch.randn(KV, L, D, generator=g).to(DT).to(DEV)
    keep = torch.rand(H, T, generator=g) < 0.5
    keep[:, -1] = True
    keep[1] = False                                  # per-head empty unit
    keep[4:8] = False                                # a whole empty GQA group
    keep = keep.to(DEV)
    for mode in ("head", "gqa"):
        c = cs.BalancedSparse(H, T, D ** -0.5, DEV, heads=H, mode=mode, chunk=2, grid=3)
        c.y.fill_(float("nan"))                      # stale output must be overwritten
        c.pack(keep)
        y = c(q, k, v).float()
        ref = cs.sparse_attention_reference(q, k, v, keep, D ** -0.5, heads=H)
        assert bool(y.isfinite().all()), mode
        assert float((y - ref).abs().max()) < 2e-2, mode
