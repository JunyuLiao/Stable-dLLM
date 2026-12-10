"""Gate 1.16 ``select_threshold`` tests: FP64 reference properties, Triton interpreter / CUDA parity on the three
model geometries, edge cases, 0 recompiles on unseen lengths and single-graph capture of the refresh chain."""
import math
import os

import pytest
import torch

from experiments import gate1_16_kernels as k16
from experiments import gate1_13_kernels as k13

MODES = tuple(k16.MODES)
CUDA = torch.cuda.is_available()


def _problem(units=16, width=40, rows=32, m0=None, seed=0, dead_rows=0, dead_units=0, sharp=0.0, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    m0 = width - 1 if m0 is None else m0
    lm = torch.randn(units, width, rows, generator=g) * 2.0
    if sharp:
        hot = torch.randint(0, max(m0, 1), (units,), generator=g)
        lm[torch.arange(units), hot] += sharp
    if dead_rows:
        lm[:, :, rows - dead_rows:] = -math.inf
    if dead_units:
        lm[:dead_units] = -math.inf
    return lm.contiguous().to(device), range(m0, width)


def _bos_inputs(units, rows, upk=4, length=64 * 40, seed=1, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    q = (torch.randn(units, rows, 128, generator=g) * 0.3).to(torch.bfloat16).to(device)
    k = (torch.randn(units // upk, length, 128, generator=g) * 0.3).to(torch.bfloat16).to(device)
    return q, k


def _close_enough(keep, ref, lm, cols, cap, lam, mode, bos=False, q=None, k=None, scale=1., upk=4):
    """Equality up to units whose FP64 score sits within 1e-5 of lambda (FP32 boundary)."""
    if torch.equal(keep.cpu(), ref.cpu()):
        return True
    bad = (keep.cpu() != ref.cpu()).any(1).nonzero().flatten()
    bl = k13.k12.bos_logit_reference(q.cpu(), k.cpu(), scale, upk) if bos else None
    inter = k13.principled_intermediates(lm.cpu(), cols, cap, bos_logit=bl)
    s = k16.threshold_scores(inter, mode)
    for u in bad.tolist():
        if not ((s[u] - lam).abs() < 1e-5).any():
            return False
    return True


# ----------------------------------------------------------------------------- reference properties

@pytest.mark.parametrize("mode", MODES)
def test_reference_scores_monotone(mode):
    lm, cols = _problem(units=24, width=50, seed=3, dead_rows=4, sharp=6.0)
    inter = k13.principled_intermediates(lm, cols, 30)
    s = k16.threshold_scores(inter, mode)
    assert (s[:, 1:] <= s[:, :-1] + 1e-12).all()
    assert (s >= 0).all()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("lam", (0.0, 0.1, 0.3, 0.8, 10.0))
def test_reference_prefix_and_cap(mode, lam):
    lm, cols = _problem(units=16, width=48, seed=5, sharp=5.0)
    keep, ku = k16.threshold_reference(lm, cols, 20, lam, mode=mode, tiles=48, mandatory_tiles=range(47, 48),
                                       return_k=True)
    assert keep[:, 47].all()
    assert (keep[:, :47].sum(1) == ku).all()
    assert (ku <= 20).all()
    if lam >= 10.0 and mode not in ("rel_topp", "georen_thr"):          # scores <= 1 (georen/rel unbounded)
        assert (ku == 0).all()
    # monotone in lambda
    keep2, ku2 = k16.threshold_reference(lm, cols, 20, lam + 0.05, mode=mode, tiles=48,
                                         mandatory_tiles=range(47, 48), return_k=True)
    assert (ku2 <= ku).all()


def test_geo_threshold_zero_iff_r0_below_lambda_squared():
    """Sink protection: under geo_thr a unit gets 0 tiles iff max_i R_{i,0} / sqrt(R_{i,0}) <= lambda, i.e. every
    live row has R_{i,0} <= lambda^2; naive_topp drops it as soon as R_{i,0} <= lambda."""
    lm, cols = _problem(units=64, width=40, seed=11, sharp=3.0)
    inter = k13.principled_intermediates(lm, cols, 39)
    r0 = (inter["r0"][:, 0]).amax(-1)                                         # [U] (all rows live)
    for lam in (0.2, 0.3, 0.5):
        _, ku = k16.threshold_reference(lm, cols, 39, lam, mode="geo_thr", tiles=40, mandatory_tiles=range(39, 40),
                                        return_k=True)
        assert torch.equal(ku == 0, r0.sqrt() <= lam)
        _, kn = k16.threshold_reference(lm, cols, 39, lam, mode="naive_topp", tiles=40,
                                        mandatory_tiles=range(39, 40), return_k=True)
        assert torch.equal(kn == 0, r0 <= lam)


def test_cap_laws():
    assert k16.cap_of("c64", 512) == 64 and k16.cap_of("c64", 40) == 40
    assert k16.cap_of("c128", 512) == 128
    assert [k16.cap_of("sq4", m) for m in (64, 512, 704, 2048)] == [32, 91, 107, 182]   # ceil(4 sqrt(2048)) = ceil(181.02) = 182
    assert k16.cap_of("f15", 512) == 77 and k16.cap_of("f15", 50) == 16 and k16.cap_of("f15", 10) == 10
    assert k16.cap_of("sq4", 0) == 0


def test_cpu_dispatch_is_reference():
    lm, cols = _problem(units=8, width=30, seed=2)
    a = k16.select_threshold(lm, cols, 12, 0.3, mode="geo_thr", tiles=30, mandatory_tiles=range(29, 30))
    b = k16.threshold_reference(lm, cols, 12, 0.3, mode="geo_thr", tiles=30, mandatory_tiles=range(29, 30))
    assert torch.equal(a, b)


# ----------------------------------------------------------------------------- Triton parity (interpreter / CUDA)

def _parity_cases():
    # (units, width, rows, m0, cap, lam, bos, dead_rows, dead_units, label)
    return [(16, 70, 32, 69, 24, 0.3, True, 0, 0, "llada16q"),
            (32, 70, 32, 69, 24, 0.25, True, 0, 0, "sdar32q"),
            (32, 41, 128, 40, 16, 0.3, False, 40, 0, "dg32u128r_phantom"),
            (16, 30, 32, 29, 0, 0.3, True, 0, 0, "cap0"),
            (16, 30, 32, 29, 12, 0.0, False, 0, 2, "lam0_deadunits"),
            (16, 30, 32, 29, 12, 10.0, False, 4, 0, "lam10_deadrows")]


def _run_parity(device, modes=MODES):
    for units, width, rows, m0, cap, lam, bos, dr, du, label in _parity_cases():
        lm, cols = _problem(units, width, rows, m0, seed=hash(label) % 1000, dead_rows=dr, dead_units=du, sharp=4.0,
                            device=device)
        tiles = width - 1 if label.endswith("phantom") else width
        mt = range(m0, tiles)
        q = k = None
        if bos:
            q, k = _bos_inputs(units, rows, device=device)
        for mode in modes:
            keep = k16.select_threshold(lm, cols, cap, lam, mode=mode, tiles=tiles, mandatory_tiles=mt, bos=bos, q=q,
                                        k=k, scale=128 ** -0.5, units_per_kv=4)
            ref = k16.threshold_reference(lm.cpu(), cols, cap, lam, mode=mode, tiles=tiles, mandatory_tiles=mt,
                                          bos=bos, q=None if q is None else q.cpu(), k=None if k is None else k.cpu(),
                                          scale=128 ** -0.5, units_per_kv=4)
            assert _close_enough(keep, ref, lm, cols, cap, lam, mode, bos, q, k, 128 ** -0.5), (label, mode)


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1", reason="interpreter run only")
def test_interpreter_parity():
    _run_parity("cpu", modes=("geo_thr", "geo_l4_thr", "naive_topp"))


@pytest.mark.cuda
@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_cuda_parity_all_modes():
    _run_parity("cuda")


@pytest.mark.cuda
@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_cuda_zero_recompiles_unseen_lengths():
    """Five unseen lengths of one geometry family: the tail compiles once per (BT, BC) power-of-two bucket and
    never per length (all lengths here share the buckets)."""
    lm0, cols0 = _problem(16, 300, 32, 299, seed=1, device="cuda")
    k16.select_threshold(lm0, cols0, 64, 0.3, tiles=300, mandatory_tiles=range(299, 300))
    torch.cuda.synchronize()
    before = len(k16.compiled_binaries())
    assert before >= 1
    for width in (301, 333, 400, 470, 509):
        lm, cols = _problem(16, width, 32, width - 1, seed=width, device="cuda")
        k16.select_threshold(lm, cols, 64, 0.3, tiles=width, mandatory_tiles=range(width - 1, width))
    torch.cuda.synchronize()
    assert len(k16.compiled_binaries()) == before


@pytest.mark.cuda
@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_cuda_graph_capture_threshold_chain():
    units, width, rows = 32, 513, 32
    lm, cols = _problem(units, width, rows, width - 1, seed=9, device="cuda")
    q, k = _bos_inputs(units, rows, length=64 * width, device="cuda")
    work = k16.ThresholdWorkspace(units, width, rows, width, "cuda")
    keep = k16.select_threshold(lm, cols, 128, 0.3, tiles=width, mandatory_tiles=range(width - 1, width), bos=True,
                                q=q, k=k, scale=128 ** -0.5, workspace=work).clone()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        k16.select_threshold(lm, cols, 128, 0.3, tiles=width, mandatory_tiles=range(width - 1, width), bos=True,
                             q=q, k=k, scale=128 ** -0.5, workspace=work)
    work.keep.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(work.keep, keep)
