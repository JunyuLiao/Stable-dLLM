"""Gate 1.17 ``select_threshold`` (``rel_topp`` / ``rel_damp``) tests: FP64 reference properties, the exact
``rel_damp`` zero-tile cutoff, bit-identity of ``rel_topp`` with Gate 1.16, Triton interpreter / CUDA parity on the
three model geometries, edge cases, 0 recompiles on unseen lengths and single-graph capture of the selector."""
import math
import os

import pytest
import torch

from experiments import gate1_13_kernels as k13
from experiments import gate1_16_kernels as k16
from experiments import gate1_17_kernels as k17

MODES = tuple(k17.COND_MODES)
CUDA = torch.cuda.is_available()


def _problem(units=16, width=40, rows=32, m0=None, seed=0, dead_rows=0, dead_units=0, sharp=0.0, sink=0.0,
             device="cpu"):
    g = torch.Generator().manual_seed(seed)
    m0 = width - 1 if m0 is None else m0
    lm = torch.randn(units, width, rows, generator=g) * 2.0
    if sharp:
        hot = torch.randint(0, max(m0, 1), (units,), generator=g)
        lm[torch.arange(units), hot] += sharp
    if sink:                                         # heavy mandatory (sink) mass on half the units
        lm[: units // 2, m0:] += sink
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
    s = k17.cond_scores(inter, mode)
    for u in bad.tolist():
        if not ((s[u] - lam).abs() < 1e-5).any():
            return False
    return True


# ----------------------------------------------------------------------------- reference properties

@pytest.mark.parametrize("mode", MODES)
def test_reference_scores_monotone_and_bounded(mode):
    lm, cols = _problem(units=24, width=50, seed=3, dead_rows=4, sharp=6.0, sink=3.0)
    inter = k13.principled_intermediates(lm, cols, 30)
    s = k17.cond_scores(inter, mode)
    assert (s[:, 1:] <= s[:, :-1] + 1e-12).all()
    assert (s >= 0).all() and (s <= 1 + 1e-12).all()               # R_r <= R_0: both scores lie in [0, 1]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("lam", (0.0, 0.1, 0.4, 0.5, 0.65, 0.8, 1.0))
def test_reference_prefix_cap_and_lambda_monotone(mode, lam):
    lm, cols = _problem(units=16, width=48, seed=5, sharp=5.0, sink=2.0)
    keep, ku = k17.cond_reference(lm, cols, 20, lam, mode=mode, tiles=48, mandatory_tiles=range(47, 48),
                                  return_k=True)
    assert keep[:, 47].all()
    assert (keep[:, :47].sum(1) == ku).all()
    assert (ku <= 20).all()
    if lam >= 1.0:
        assert (ku == 0).all()
    keep2, ku2 = k17.cond_reference(lm, cols, 20, lam + 0.05, mode=mode, tiles=48, mandatory_tiles=range(47, 48),
                                    return_k=True)
    assert (ku2 <= ku).all()


def test_rel_topp_equals_gate116_rel_topp_reference():
    lm, cols = _problem(units=32, width=64, seed=7, sharp=4.0, sink=3.0, dead_rows=3)
    for lam in (0.3, 0.5, 0.65):
        a = k17.cond_reference(lm, cols, 40, lam, mode="rel_topp", tiles=64, mandatory_tiles=range(63, 64))
        b = k16.threshold_reference(lm, cols, 40, lam, mode="rel_topp", tiles=64, mandatory_tiles=range(63, 64))
        assert torch.equal(a, b)


def test_rel_damp_zero_tile_cutoff_exact():
    """rel_damp gives a unit 0 tiles iff every live row has R_{i,0} / (R_{i,0} + 0.01) <= lambda, i.e.
    R_{i,0} <= lambda / (1 - lambda) * 0.01; rel_topp never shuts a unit with optional mass off for lambda < 1."""
    g = torch.Generator().manual_seed(13)
    units, width, rows = 96, 40, 32
    lm = torch.randn(units, width, rows, generator=g)
    lm[:, width - 1] += torch.linspace(0, 9, units)[:, None]          # sink strength sweep -> R_0 from ~1 to ~1e-4
    lm = lm.contiguous()
    cols = range(width - 1, width)
    inter = k13.principled_intermediates(lm, cols, width - 1)
    r0max = inter["r0"][:, 0].amax(-1)
    for lam in (0.4, 0.5, 0.65, 0.8):
        _, kd = k17.cond_reference(lm, cols, width - 1, lam, mode="rel_damp", tiles=width,
                                   mandatory_tiles=cols, return_k=True)
        assert torch.equal(kd == 0, r0max <= k17.zero_tile_cutoff(lam))
        _, kr = k17.cond_reference(lm, cols, width - 1, lam, mode="rel_topp", tiles=width,
                                   mandatory_tiles=cols, return_k=True)
        assert (kr >= 1).all()
        assert (kd <= kr).all()                                        # damping never keeps more than rel_topp
    assert abs(k17.zero_tile_cutoff(0.5) - 0.01) < 1e-15 and abs(k17.zero_tile_cutoff(0.8) - 0.04) < 1e-15


def test_deadhead_problem_masses():
    g = torch.Generator().manual_seed(3)
    lm, cols, hot = k17.deadhead_problem(8, 100, 32, sink_mass=0.995, active_units=2, gen=g)
    p = torch.softmax(lm, 1)
    assert torch.allclose(p[2:, 99], torch.full_like(p[2:, 99], 0.995), atol=1e-5)
    assert torch.allclose(p[:2, 99], torch.full_like(p[:2, 99], 0.5), atol=1e-5)
    assert torch.allclose(p[torch.arange(2), hot], torch.full((2, 32), 0.3), atol=1e-5)
    _, kd = k17.cond_reference(lm, cols, 64, 0.5, mode="rel_damp", tiles=100, mandatory_tiles=cols, return_k=True)
    _, kr = k17.cond_reference(lm, cols, 64, 0.5, mode="rel_topp", tiles=100, mandatory_tiles=cols, return_k=True)
    assert (kd[2:] == 0).all() and (kr[2:] > 0).all()                 # dead heads: damp shuts off, rel does not
    keep = k17.cond_reference(lm, cols, 64, 0.5, mode="rel_damp", tiles=100, mandatory_tiles=cols)
    assert keep[torch.arange(2), hot].all()                            # needles kept


def test_cpu_dispatch_is_reference_and_delegation():
    lm, cols = _problem(units=8, width=30, seed=2)
    for mode in MODES:
        a = k17.select_threshold(lm, cols, 12, 0.5, mode=mode, tiles=30, mandatory_tiles=range(29, 30))
        b = k17.cond_reference(lm, cols, 12, 0.5, mode=mode, tiles=30, mandatory_tiles=range(29, 30))
        assert torch.equal(a, b)
    a = k17.select_threshold(lm, cols, 12, 0.3, mode="geo_thr", tiles=30, mandatory_tiles=range(29, 30))
    b = k16.threshold_reference(lm, cols, 12, 0.3, mode="geo_thr", tiles=30, mandatory_tiles=range(29, 30))
    assert torch.equal(a, b)


# ----------------------------------------------------------------------------- Triton parity (interpreter / CUDA)

def _parity_cases():
    # (units, width, rows, m0, cap, lam, bos, dead_rows, dead_units, sink, label)
    return [(16, 70, 32, 69, 24, 0.5, True, 0, 0, 2.0, "llada16q"),
            (32, 70, 32, 69, 24, 0.55, True, 0, 0, 2.0, "sdar32q"),
            (32, 41, 128, 40, 16, 0.75, False, 40, 0, 3.0, "dg32u128r_phantom"),
            (16, 30, 32, 29, 0, 0.5, True, 0, 0, 0.0, "cap0"),
            (16, 30, 32, 29, 12, 0.0, False, 0, 2, 0.0, "lam0_deadunits"),
            (16, 30, 32, 29, 12, 1.0, False, 4, 0, 6.0, "lam1_deadrows"),
            (16, 40, 32, 39, 39, 0.65, False, 0, 0, 7.0, "heavy_sink")]


def _run_parity(device, modes=MODES):
    for units, width, rows, m0, cap, lam, bos, dr, du, sink, label in _parity_cases():
        lm, cols = _problem(units, width, rows, m0, seed=sum(map(ord, label)) % 1000, dead_rows=dr, dead_units=du,
                            sharp=4.0, sink=sink, device=device)
        tiles = width - 1 if label.endswith("phantom") else width
        mt = range(m0, tiles)
        q = k = None
        if bos:
            q, k = _bos_inputs(units, rows, device=device)
        for mode in modes:
            keep = k17.select_threshold(lm, cols, cap, lam, mode=mode, tiles=tiles, mandatory_tiles=mt, bos=bos, q=q,
                                        k=k, scale=128 ** -0.5, units_per_kv=4)
            ref = k17.cond_reference(lm.cpu(), cols, cap, lam, mode=mode, tiles=tiles, mandatory_tiles=mt,
                                     bos=bos, q=None if q is None else q.cpu(), k=None if k is None else k.cpu(),
                                     scale=128 ** -0.5, units_per_kv=4)
            assert _close_enough(keep, ref, lm, cols, cap, lam, mode, bos, q, k, 128 ** -0.5), (label, mode)
            if mode == "rel_topp" and lm.is_cuda == (device == "cuda"):
                old = k16.select_threshold(lm, cols, cap, lam, mode="rel_topp", tiles=tiles, mandatory_tiles=mt,
                                           bos=bos, q=q, k=k, scale=128 ** -0.5, units_per_kv=4)
                assert torch.equal(keep.cpu(), old.cpu()), ("rel_topp != Gate 1.16 rel_topp", label)


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1", reason="interpreter run only")
def test_interpreter_parity():
    _run_parity("cpu")


@pytest.mark.cuda
@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_cuda_parity_all_modes():
    _run_parity("cuda")


@pytest.mark.cuda
@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("mode", MODES)
def test_cuda_zero_recompiles_unseen_lengths(mode):
    """Five unseen widths inside one (BT, BC) power-of-two bucket add 0 ``_cond_tail`` compiles."""
    lm0, cols0 = _problem(16, 300, 32, 299, seed=1, device="cuda")
    k17.select_threshold(lm0, cols0, 128, 0.5, mode=mode, tiles=300, mandatory_tiles=range(299, 300))
    torch.cuda.synchronize()
    before = len(k17.compiled_binaries())
    assert before >= 1
    for width in (301, 333, 400, 470, 509):
        lm, cols = _problem(16, width, 32, width - 1, seed=width, device="cuda")
        k17.select_threshold(lm, cols, 128, 0.5, mode=mode, tiles=width, mandatory_tiles=range(width - 1, width))
    torch.cuda.synchronize()
    assert len(k17.compiled_binaries()) == before


@pytest.mark.cuda
@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("mode", MODES)
def test_cuda_graph_capture_selector(mode):
    units, width, rows = 32, 513, 32
    lm, cols = _problem(units, width, rows, width - 1, seed=9, sink=2.0, device="cuda")
    q, k = _bos_inputs(units, rows, length=64 * width, device="cuda")
    work = k17.ThresholdWorkspace(units, width, rows, width, "cuda")
    keep = k17.select_threshold(lm, cols, 128, 0.5, mode=mode, tiles=width, mandatory_tiles=range(width - 1, width),
                                bos=True, q=q, k=k, scale=128 ** -0.5, workspace=work).clone()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        k17.select_threshold(lm, cols, 128, 0.5, mode=mode, tiles=width, mandatory_tiles=range(width - 1, width),
                             bos=True, q=q, k=k, scale=128 ** -0.5, workspace=work)
    work.keep.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(work.keep, keep)
