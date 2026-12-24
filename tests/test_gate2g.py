"""Gate 2G (D-087) unit tests (CPU): the D1 three-vertex rule, the corrected capped minimax curve (Theorem 3.3 cap
term), the L2 output-perturbation identity, the exact Q / K / V replay, union demand + its permuted null, the
Excess-Signal Top-p counts and the analysis helpers."""
import math
import random
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments import gate2g_math as gm  # noqa: E402


# ------------------------------------------------------------------------------------------------ D1
def test_vertex_rule_matches_enumeration():
    rng = random.Random(0)
    for _ in range(200):
        costs = {p: (rng.uniform(5, 20), rng.uniform(4, 15), rng.uniform(0, 12)) for p in "abcde"}
        costs = {p: (max(F, U), U, A) for p, (F, U, A) in costs.items()}         # refresh never cheaper than held
        v = gm.worst_ratios(costs)
        e = gm.worst_ratios(costs, n_max=4000)
        for p in costs:
            assert e[p] <= v[p] + 1e-9                                               # vertices bound every n
            assert e[p] >= v[p] - 2e-3 * v[p]                                       # and are attained (n -> inf limit)


def test_vertex_costs_and_block_cost():
    F, U, A = 11.0, 9.0, 8.5
    v1, v4, vinf = gm.vertex_costs(F, U, A)
    assert v1 == pytest.approx(gm.block_cost(F, U, A, 1))
    assert v4 == pytest.approx(gm.block_cost(F, U, A, 4) / 4)
    assert vinf == pytest.approx(gm.block_cost(F, U, A, 400000) / 400000, rel=1e-4)


def test_choose_fullest():
    ratios = {"dense": 1.04, "@85": 1.02, "@95": 1.0, "@97": 1.01}
    full = {"dense": 1e9, "@85": 20, "@95": 7, "@97": 4}
    assert gm.choose_fullest(ratios, full, 0.05) == ("dense", True)
    assert gm.choose_fullest(ratios, full, 0.03) == ("@85", True)
    assert gm.choose_fullest(ratios, full, 0.005) == ("@95", True)
    r2 = {"x": 1.2, "y": 1.1}
    assert gm.choose_fullest(r2, {"x": 2, "y": 1}, 0.01) == ("y", False)


# ------------------------------------------------------------------------------------------------ lam_at cap term
def _s_from_masses(opt, mand_rows):
    """``S [U, m0]`` for one-row units with optional tile masses ``opt[u]`` and mandatory mass ``mand_rows[u]``."""
    U, m0 = len(opt), len(opt[0])
    p = torch.zeros((U, m0 + 1, 1))
    for u in range(U):
        p[u, :m0, 0] = torch.tensor(opt[u])
        p[u, m0, 0] = mand_rows[u]
    return gm.priorities(p, torch.zeros((U, 1)), torch.ones((U, 1), dtype=torch.bool), m0)


def test_advisor_counterexample():
    s = _s_from_masses([[0.09] * 10, [0.001] * 10], [0.1, 0.99])
    # k = 2 -> quota 2, cap min(10, max(3, 4)) = 4, K = 4
    assert gm.plan(2, 10) == (2, 4)
    orig = gm.lam_original(s, [2], 10)[0]
    corr = gm.lam_corrected(s, [2], 10)[0]
    assert orig == pytest.approx(0.1, abs=1e-4)
    assert corr == pytest.approx(0.54 / math.sqrt(0.9), abs=1e-4)                 # 0.5692
    assert corr == pytest.approx(gm.realized(s, 2, 10), abs=1e-6)
    assert corr == pytest.approx(gm.brute_capped(s, 4, [4, 4]), abs=1e-6)


def test_corrected_equals_exhaustive_random():
    g = torch.Generator().manual_seed(7)
    for trial in range(120):
        U = 2 + trial % 2
        m0 = 4 + trial % 4
        s = torch.rand((U, m0), generator=g).sort(1, descending=True).values      # non-increasing priorities
        for b in range(1, m0):
            quota, cap = gm.plan(b, m0)
            K = U * quota
            ref = gm.brute_capped(s, K, [cap] * U)
            assert gm.lam_corrected(s, [b], m0)[0] == pytest.approx(ref, abs=1e-6)
            assert gm.realized(s, b, m0) == pytest.approx(ref, abs=1e-6)
            assert gm.lam_original(s, [b], m0)[0] <= ref + 1e-9


def test_uncapped_never_above_corrected():
    g = torch.Generator().manual_seed(3)
    s = torch.rand((6, 40), generator=g).sort(1, descending=True).values
    bs = [1, 2, 3, 5, 8, 13]
    for u, cv in zip(gm.lam_uncapped(s, bs, 40), gm.lam_corrected(s, bs, 40)):
        assert u <= cv + 1e-9


# ------------------------------------------------------------------------------------------------ D3
def test_l2_pred_identity():
    g = torch.Generator().manual_seed(1)
    U, W, R = 3, 9, 4
    raw = torch.rand((U, W + 1, R), generator=g)
    raw = raw / raw.sum(1, keepdim=True)
    p, pbos = raw[:, :W], raw[:, W]
    keep = torch.rand((U, W), generator=g) > 0.5
    keep[:, -2:] = True
    pred, Rm = gm.l2_pred(p, pbos, keep)
    for u in range(U):
        for r in range(R):
            full = torch.cat([p[u, :, r], pbos[u, r:r + 1]])
            kk = torch.cat([keep[u], torch.tensor([True])])
            q = torch.where(kk, full, torch.zeros_like(full))
            q = q / q.sum()
            assert pred[u, r].item() == pytest.approx(float(((full - q) ** 2).sum()), rel=1e-5)
            assert Rm[u, r].item() == pytest.approx(float(full[~kk].sum()), rel=1e-5)


def test_l2_pred_uniform_formula():
    J, m = 20, 5
    p = torch.full((1, J, 1), 1.0 / J)
    keep = torch.zeros((1, J), dtype=torch.bool)
    keep[0, :m] = True
    pred, _ = gm.l2_pred(p, torch.zeros((1, 1)), keep)
    assert pred.item() == pytest.approx(1 / m - 1 / J, rel=1e-5)


def test_exact_errors_match_masked_softmax():
    g = torch.Generator().manual_seed(5)
    H, KV, R, D, L = 4, 2, 6, 16, 200
    q = torch.randn((H, R, D), generator=g)
    k = torch.randn((KV, L, D), generator=g)
    v = torch.randn((KV, L, D), generator=g)
    T = (L + 63) // 64
    m0 = T - 1
    keeps = []
    for _ in range(3):
        kp = torch.rand((H, T), generator=g) > 0.5
        kp[:, m0:] = True
        keeps.append(kp)
    keeps.append(torch.ones((H, T), dtype=torch.bool))
    scale = D ** -0.5
    out = gm.exact_errors(q, k, v, scale, keeps, m0, bos=True, chunk=3)
    for b, kp in enumerate(keeps):
        for h in range(H):
            s = q[h] @ k[h // 2].t() * scale
            tok = kp[h].repeat_interleave(64)[:L].clone()
            tok[0] = True
            dense = torch.softmax(s, -1) @ v[h // 2]
            sp = torch.softmax(s.masked_fill(~tok, -math.inf), -1) @ v[h // 2]
            err = ((dense - sp) ** 2).sum(-1)
            assert torch.allclose(out["err"][b, h], err, rtol=1e-4, atol=1e-6)
            assert torch.allclose(out["errvec"][b, :, h], dense - sp, rtol=1e-4, atol=1e-5)
    assert out["err"][3].abs().max().item() < 1e-10                                   # all kept -> exact


def test_exact_errors_unit_of():
    g = torch.Generator().manual_seed(9)
    H, KV, R, D, L = 2, 1, 4, 8, 130
    q, k, v = torch.randn((H, R, D), generator=g), torch.randn((KV, L, D), generator=g), torch.randn((KV, L, D),
                                                                                                    generator=g)
    T = 3
    kp = torch.zeros((2 * H, T), dtype=torch.bool)
    kp[:, 2] = True
    kp[1, 0] = True                                         # head 0 block 1
    uo = lambda h, r: h * 2 + (r >= 2)                      # noqa: E731
    out = gm.exact_errors(q, k, v, 1.0, [kp], 2, unit_of=uo, chunk=1)
    s = q[0, 3] @ k[0].t()
    tok = torch.zeros(L, dtype=torch.bool)
    tok[0:64] = True
    tok[128:] = True
    sp = torch.softmax(s.masked_fill(~tok, -math.inf), -1) @ v[0]
    dense = torch.softmax(s, -1) @ v[0]
    assert out["err"][0, 0, 3].item() == pytest.approx(float(((dense - sp) ** 2).sum()), rel=1e-4)


# ------------------------------------------------------------------------------------------------ D2 / excess
def test_union_demand_identical_vs_disjoint():
    R, J, a = 4, 8, 0.4
    ident = torch.zeros((1, J, R))
    ident[0, 0] = a
    disj = torch.zeros((1, J, R))
    for i in range(R):
        disj[0, i, i] = a
    live = torch.ones((1, R), dtype=torch.bool)
    assert gm.union_demand(ident, live).item() == pytest.approx(a)
    assert gm.union_demand(disj, live).item() == pytest.approx(R * a)
    flat = torch.full((1, J, R), a / J)
    assert gm.union_demand(flat, live).item() == pytest.approx(a)


def test_permuted_null_preserves_rows():
    g = torch.Generator().manual_seed(2)
    p = torch.rand((3, 10, 5), generator=g) / 10
    live = torch.ones((3, 5), dtype=torch.bool)
    d = gm.union_demand(p, live)
    dp = gm.permuted_demand(p, live, seeds=4)
    assert dp.shape == (4, 3)
    # a permutation can only raise the column-max sum when rows were aligned; it never drops below the row max
    assert torch.all(dp >= p.amax(1).amax(-1)[None] - 1e-7)
    ident = p[:, :, :1].expand(-1, -1, 5).contiguous()                             # identical rows
    assert torch.all(gm.permuted_demand(ident, live, seeds=3) >= gm.union_demand(ident, live)[None] - 1e-7)
    assert d.shape == (3,)


def test_excess_counts():
    J = 10
    uni = torch.full((1, J, 1), 0.05)
    one = torch.zeros((1, J, 1))
    one[0, 3] = 0.5
    live = torch.ones((1, 1), dtype=torch.bool)
    cu, tu = gm.excess_counts(uni, live)
    co, to = gm.excess_counts(one, live)
    assert all(int(v) == 0 for v in cu.values()) and tu.item() == pytest.approx(0, abs=1e-6)
    assert all(int(v) == 1 for v in co.values()) and to.item() == pytest.approx(1 - 1 / J, rel=1e-5)
    two = torch.zeros((1, J, 1))
    two[0, 1], two[0, 2] = 0.6, 0.4
    ct, _ = gm.excess_counts(two, live, grid=(0.5, 0.9))
    assert int(ct[0.5]) == 1 and int(ct[0.9]) == 2
    kd = gm.excess_dropped(two, torch.tensor([[False, True] + [False] * 8]))
    assert kd.item() == pytest.approx(0.4 - 0.1, rel=1e-5)                          # tile 2 left out


def test_envelope_support():
    R, J = 3, 6
    p = torch.zeros((1, J, R))
    for i in range(R):
        p[0, i, i] = 0.3
    out = gm.envelope_support(p, torch.ones((1, R), dtype=torch.bool))
    assert out["env_ess"].item() == pytest.approx(3.0, rel=1e-5)
    assert out["row_ess"].item() == pytest.approx(1.0, rel=1e-5)


def test_tile_probs_bos_fold():
    lm = torch.log(torch.tensor([[[0.5], [0.3], [0.2]]]))
    bos = torch.log(torch.tensor([[0.1]]))
    p, pbos, live = gm.tile_probs(lm, range(2, 3), bos)
    assert pbos.item() == pytest.approx(0.1, rel=1e-5)
    assert p[0, 0, 0].item() == pytest.approx(0.4, rel=1e-5)
    assert bool(live.all())


# ------------------------------------------------------------------------------------------------ statistics
def test_partial_spearman():
    import numpy as np
    rng = np.random.default_rng(0)
    z = rng.normal(size=3000)
    y = z + 0.1 * rng.normal(size=3000)
    x_noise = z + rng.normal(size=3000)                     # related to y only through z
    x_sig = z + 0.3 * (y - z) * 10 + rng.normal(size=3000)  # carries y's residual
    assert abs(gm.partial_spearman(x_noise, y, [z])) < 0.06
    assert gm.partial_spearman(x_sig, y, [z]) > 0.2


def test_topk_gain():
    gain, sel = gm.topk_gain([3, 1, 2, 0], [10, -5, 0, 4], 0.5)
    assert sel.tolist() == [True, False, True, False]
    assert gain == pytest.approx(10 / 4)
