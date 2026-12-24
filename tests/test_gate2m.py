"""CPU tests of the Gate 2M (D-072) diagnostics, ablation toggles, statistics and guards."""
import json
import math

import pytest
import torch

from experiments import gate2m_ablation as ab
from experiments import gate2m_common as c
from experiments import gate2m_diag as d
from experiments import gate1_10_policy as p10
from experiments import gate1_11_kernels as k11
from experiments import gate1_13_kernels as k13


def _probs_tiles(rng, H, R, m0):
    x = torch.rand((H, R, m0), generator=rng)
    return x / x.sum(-1, keepdim=True)


# ------------------------------------------------------------------------------------------------ M1
def test_topk_recall_and_jaccard():
    prof_t = torch.tensor([[0.50, 0.20, 0.10, 0.10, 0.05, 0.05] + [0.0] * 14])
    prof_0 = torch.tensor([[0.05, 0.50, 0.20, 0.10, 0.10, 0.05] + [0.0] * 14])
    # 20 tiles, top-5% = 1 tile: S_t = {0}, S_0 = {1}
    r0, j0, r4, j4 = d.m1_head_metrics(prof_t, prof_0, prof_t, 0.05)
    assert math.isclose(float(r0[0]), 0.20 / 0.50, rel_tol=1e-6)
    assert float(j0[0]) == 0.0 and float(r4[0]) == 1.0 and float(j4[0]) == 1.0
    # top-10% = 2 tiles: S_t = {0, 1}, S_0 = {1, 2}
    r0, j0, _, _ = d.m1_head_metrics(prof_t, prof_0, prof_t, 0.10)
    assert math.isclose(float(r0[0]), (0.20 + 0.10) / 0.70, rel_tol=1e-6)
    assert math.isclose(float(j0[0]), 1 / 3, rel_tol=1e-6)


def test_topn_and_stable_ties():
    assert d.topn(0, 0.05) == 0 and d.topn(10, 0.05) == 1 and d.topn(100, 0.05) == 5
    key = torch.tensor([[1.0, 1.0, 1.0, 0.5]])
    assert d.top_mask(key, 2).tolist() == [[True, True, False, False]]


def test_cos_drift():
    q = torch.randn(2, 4, 8)
    assert d.cos_drift(q, q) == pytest.approx(0.0, abs=1e-6)
    assert d.cos_drift(q, -q) == pytest.approx(2.0, abs=1e-6)
    assert d.cos_drift(q, q, torch.zeros(4, dtype=torch.bool)) is None


# ------------------------------------------------------------------------------------------------ M2
def test_step_metrics():
    masked = torch.tensor([True, True, True, True, False])
    arg_d = torch.tensor([1, 2, 3, 4, 5])
    arg_s = torch.tensor([1, 9, 3, 7, 5])
    conf_d = torch.tensor([0.95, 0.95, 0.2, 0.3, 0.99])
    conf_s = torch.tensor([0.80, 0.97, 0.2, 0.95, 0.99])
    acc_d = masked & (conf_d > 0.9)          # {0, 1}
    acc_s = masked & (conf_s > 0.9)          # {1, 3}
    ps = torch.tensor([0.80, 0.01, 0.2, 0.1, 0.99])
    m = d.step_metrics(conf_d, arg_d, conf_d, conf_s, arg_s, ps, masked, acc_d, acc_s)
    assert m["dense_accepts"] == 2 and m["sparse_accepts"] == 2 and m["masked_positions"] == 4
    assert m["false_reject_rate"] == 0.5                       # position 0 rejected by sparse
    assert m["false_accept_wrong_rate"] == 2 / 4                # positions 1 and 3 accepted with a flipped argmax
    assert m["top1_flip_on_dense_accept"] == 0.5               # position 1
    assert m["accept_set_jaccard"] == 0.0                      # no identical (position, token) pair
    assert m["mean_conf_drop_on_dense_accept"] == pytest.approx(((0.95 - 0.80) + (0.95 - 0.01)) / 2)
    none = d.step_metrics(conf_d, arg_d, conf_d, conf_d, arg_d, conf_d, masked, acc_d & False, acc_d & False)
    assert none["accept_set_jaccard"] == 1.0 and none["false_reject_rate"] is None


def test_omitted_mass_and_rmax():
    torch.manual_seed(0)
    H, KV, R, D, L = 8, 2, 16, 8, 600
    q, k = torch.randn(H, R, D), torch.randn(KV, L, D)
    tiles = -(-L // 64)
    keep = torch.rand(H, tiles) > 0.5
    keep[:, -1] = True
    a = d.omitted_from_tiles(q, k, 0.4, 512, keep, fold_bos=True)
    b = d.omitted_layer(q, k, 0.4, keep=keep, fold_bos=True, max_heads=4)
    assert torch.allclose(a, b, atol=1e-6)
    full = d.omitted_layer(q, k, 0.4, keep=torch.ones_like(keep))
    assert float(full.abs().max()) < 1e-6
    # direct check for one (head, row)
    p = torch.softmax((q[3] @ k[3 // 4].T) * 0.4, -1)
    tok = keep[3].repeat_interleave(64)[:L].clone()
    tok[0] = True                                              # BOS-0 fold
    assert float(b[3, 5]) == pytest.approx(float(p[5][~tok].sum()), abs=1e-6)
    s = d.rmax_summary([b, a])
    assert s["step_rmax_mean"] == pytest.approx(float(torch.cat([b.amax(1), a.amax(1)]).mean()), rel=1e-6)
    read = torch.rand(H, 2, L) > 0.4
    assert torch.allclose(d.omitted_from_reads(q, k, 0.4, read, 8), d.omitted_layer(q, k, 0.4, read=read, qblock=8),
                          atol=1e-6)


def test_native_accept():
    logits = torch.tensor([[5.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
    acc, x0, conf, probs = d.native_accept(logits, torch.tensor([True, True]), 0.9)
    assert acc.tolist() == [True, False] and x0.tolist() == [0, 0]
    assert float(conf[0]) == pytest.approx(float(torch.softmax(logits[0], -1)[0]))


# ------------------------------------------------------------------------------------------------ M3
def test_rms_error_identity():
    """``e`` from the closed form ``(R o - Omega) / (1 - R)`` equals the explicitly renormalized sparse output."""
    torch.manual_seed(1)
    H, KV, R, D, L, start = 4, 2, 8, 16, 64 * 12 + 20, 64 * 12
    q, k, v = torch.randn(H, R, D), torch.randn(KV, L, D), torch.randn(KV, L, D)
    out = d.rms_error_samples(q, k, v, 0.3, start, (0.5, 0.9), key_mode="max")
    m0 = start // 64
    n_each = R
    for si, s in enumerate((0.5, 0.9)):
        for h in range(H):
            p = torch.softmax((q[h] @ k[h // 2].T) * 0.3, -1)
            o = p @ v[h // 2]
            pt = p[:, :m0 * 64].reshape(R, m0, 64).sum(-1)
            pt[:, 0] -= p[:, 0]
            keep_t = d.top_mask(pt.amax(0), max(0, int(round((1 - s) * m0))))
            tok = torch.ones(L, dtype=torch.bool)
            tok[:m0 * 64] = keep_t.repeat_interleave(64)
            tok[0] = True
            ph = p * tok
            oh = (ph / ph.sum(-1, keepdim=True)) @ v[h // 2]
            e = (oh - o).norm(dim=-1) / o.norm(dim=-1).clamp_min(1e-6)
            base = (h * 2 + si) * n_each                   # head-major, skip-minor order
            assert torch.allclose(out["e"][base:base + R], e, atol=1e-4)
            assert torch.allclose(out["R"][base:base + R], (pt * ~keep_t).sum(-1), atol=1e-6)


def test_head_profile_and_rows():
    rng = torch.Generator().manual_seed(2)
    pt = _probs_tiles(rng, 3, 8, 40) * 0.6
    pb = torch.full((3, 8), 0.3)
    pm = torch.full((3, 8), 0.1)
    prof = d.head_profile(pt, pb, pm)
    assert torch.allclose(prof["R0"], torch.full((3,), 0.6), atol=1e-5)
    assert bool((prof["k90_tiles"] <= prof["k95_tiles"]).all())
    het = d.row_heterogeneity(pt, torch.tensor([True] * 4 + [False] * 4), frac=0.05)
    for mode in ("mean", "qprobe", "max"):
        w, p95 = het[f"worst_row_omitted_{mode}"], het[f"p95_row_omitted_{mode}"]
        assert bool(((p95 <= w + 1e-6) & (w <= 0.6 + 1e-5) & (p95 >= 0)).all())
    assert het["jac_all_pairs"].shape == (3,)
    full = d.row_heterogeneity(pt, torch.tensor([True] * 8), frac=1.0)
    assert float(full["worst_row_omitted_max"].abs().max()) < 1e-6


def test_stats_helpers():
    import numpy as np
    x = np.linspace(0.01, 1, 200)
    fit = c.powerlaw_fit(x, 3 * x ** 0.55)
    assert fit["gamma"] == pytest.approx(0.55, abs=1e-9) and fit["r2"] == pytest.approx(1.0)
    assert c.spearman(x, x ** 3) == pytest.approx(1.0)
    assert c.gini([1, 1, 1, 1]) == pytest.approx(0.0, abs=1e-12)
    b = c.paired_bootstrap([100, 100, 0, 100], [0, 100, 0, 0], draws=2000)
    assert b["delta"] == pytest.approx(50.0) and b["ci_lo"] <= 50 <= b["ci_hi"]
    assert c.paired_bootstrap([1, 2], [0, 1], draws=50) == c.paired_bootstrap([1, 2], [0, 1], draws=50)


# ------------------------------------------------------------------------------------------------ M4 toggles
def test_ablation_spec_single_axis():
    base = ab.SPEC["geo_full"]
    for name, spec in ab.SPEC.items():
        diff = {k for k in spec if spec[k] != base[k]}
        if name == "geo_full":
            assert not diff
        elif name == "ablate_geo_nobos":
            assert diff == {"bos", "fold"}
        else:
            assert len(diff) == 1, (name, diff)
    assert set(ab.M4_ARMS) == set(ab.SPEC) | {"allkept_fa4"} and len(ab.M4_ARMS) == 10


def test_refresh_cadence_toggles():
    calls = range(1, 14)
    assert [ab.make_arm("geo_full").is_refresh(t) for t in calls] == [t == 1 or (t - 1) % 4 == 0 for t in calls]
    assert [ab.make_arm("ablate_r_inf").event(t) for t in calls] == ["full"] + [None] * 12
    assert all(ab.make_arm("ablate_r_1").event(t) == "full" for t in calls)
    frozen = p10.Arm110.is_refresh
    g = ab.make_arm("geo_full")
    assert all(frozen(g, t) == g.is_refresh(t) for t in calls)


def test_arm_fields_match_frozen_primal():
    from experiments import gate1_13_policy as p13
    frozen = p13.parse_arm113(ab.PRIMAL)
    g = ab.make_arm("geo_full")
    for f in ("select", "disc", "cap", "budget", "floor", "bos", "dmode", "tail", "rank"):
        assert getattr(g, f) == getattr(frozen, f), f
    assert g.needs_tail and not ab.make_arm("ablate_geo_nobos").needs_tail
    assert ab.make_arm("ablate_geo_nobos").bos is False and ab.make_arm("ablate_rel_r1").beta == 1.0
    assert ab.make_arm("ablate_raw_r1").beta == 0.0


def _synthetic(seed, U=8, KV=2, R=32, D=16, tiles=24):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn((U, R, D), generator=g)
    k = torch.randn((KV, tiles * 64 - 10, D), generator=g)
    lm = (torch.randn((U, tiles, R), generator=g) * 3).float().contiguous()
    lm[:, 0] += 2.0                                            # BOS-heavy tile 0
    return q, k, lm, tiles


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_geo_full_bit_exact_vs_frozen_selector(seed):
    """``geo_full`` selection == the frozen ``select_principled(form="r1_geo_row")`` call of Policy113 / Policy3."""
    q, k, lm, tiles = _synthetic(seed)
    m0 = tiles - 1
    mand = range(m0, tiles)
    arm = ab.make_arm("geo_full")
    from experiments.gate1_bvsa_selectors import prefix_budget
    budget = prefix_budget(tiles, 1, 0.95)
    quota, cap, floor = ab.plan(arm, budget, m0)
    from experiments import gate1_13_policy as p13
    assert (quota, cap, floor) == p13.plan(p13.parse_arm113(ab.PRIMAL), budget, m0)
    got = ab.ablation_select(arm, lm.clone(), q, k, 0.25, mand, cap, quota, tiles, floor)
    ref = k13.select_principled(lm.clone(), mand, cap, 8 * quota, form="r1_geo_row", tiles=tiles,
                                mandatory_tiles=mand, bos=True, q=q, k=k, scale=0.25, units_per_kv=4, floor=floor)
    assert torch.equal(got, ref)
    assert int(got[:, :m0].sum()) == 8 * quota


@pytest.mark.parametrize("beta,form", [(0.0, "r1"), (0.5, "r1_geo_row"), (0.25, "r1_pow_row_025"),
                                       (0.75, "r1_pow_row_075")])
def test_pow_row_reference_matches_frozen_forms(beta, form):
    q, k, lm, tiles = _synthetic(7)
    mand = range(tiles - 1, tiles)
    a = ab.pow_row_reference(lm, mand, 5, 8 * 3, beta=beta, tiles=tiles, mandatory_tiles=mand, bos=True, q=q, k=k,
                             scale=0.25, units_per_kv=4)
    b = k13.principled_reference(lm, mand, 5, 8 * 3, form=form, tiles=tiles, mandatory_tiles=mand, bos=True, q=q, k=k,
                                 scale=0.25, units_per_kv=4)
    assert torch.equal(a, b)


def test_beta_axis_changes_allocation():
    q, k, lm, tiles = _synthetic(3)
    mand = range(tiles - 1, tiles)
    keeps = {b: ab.select_beta(lm, mand, 6, 8 * 3, beta=b, tiles=tiles, mandatory_tiles=mand, bos=True, q=q, k=k,
                               scale=0.25, units_per_kv=4) for b in (0.0, 0.5, 1.0)}
    for kp in keeps.values():
        assert int(kp[:, :tiles - 1].sum()) == 24 and bool(kp[:, -1].all())
    assert not torch.equal(keeps[0.0], keeps[1.0])


def test_uniform_and_row_toggles():
    q, k, lm, tiles = _synthetic(4)
    m0 = tiles - 1
    mand = range(m0, tiles)
    uni = ab.make_arm("ablate_uniform_em")
    quota, cap, floor = ab.plan(uni, 3.0, m0)
    assert quota == cap == 3 and floor == 0
    keep = ab.ablation_select(uni, lm, q, k, 0.25, mand, cap, quota, tiles, floor)
    assert keep[:, :m0].sum(1).tolist() == [3] * 8                # uniform per-unit budget
    ref = k11.select_floored_fast(lm, mand, cap, 0, floor=0, tiles=tiles, mandatory_tiles=mand, bos=True, q=q, k=k,
                                  scale=0.25, units_per_kv=4, fixed=quota, rank="residual")
    assert torch.equal(keep, ref)
    qp = ab.make_arm("ablate_row_qprobe")
    keep_q = ab.ablation_select(qp, lm, q, k, 0.25, mand, 6, 3, tiles)
    lm8 = lm.clone()
    lm8[:, :, 1::4] = -1e30                                     # rows outside the 8 probes must not matter
    lm8[:, :, 2::4] = -1e30
    lm8[:, :, 3::4] = -1e30
    assert torch.equal(keep_q, ab.ablation_select(qp, lm8, q, k, 0.25, mand, 6, 3, tiles))
    mr = ab.make_arm("ablate_row_mean")
    keep_m = ab.ablation_select(mr, lm, q, k, 0.25, mand, 6, 3, tiles)
    assert int(keep_m[:, :m0].sum()) == 24 and bool(keep_m[:, -1].all())


def test_pooled_log_mass():
    q, k, _, tiles = _synthetic(5)
    q = q * 0.3
    lm = d.log_mass_exact(q.repeat_interleave(1, 0), k.repeat_interleave(4, 0), 0.25, k.shape[1])
    mand = range(tiles - 1, tiles)
    ext, cols = ab.pooled_log_mass(lm, q, k, 0.25, mand, bos=True, units_per_kv=4)
    assert ext.shape == (8, tiles + 1, 32) and cols == range(tiles - 1, tiles + 1)
    p = ext[:, :, 0].double().exp()
    assert torch.allclose(p.sum(1), torch.ones(8, dtype=torch.float64), atol=1e-5)
    assert torch.equal(ext[:, :, 0], ext[:, :, 31])


# ------------------------------------------------------------------------------------------------ guards / privacy
@pytest.mark.parametrize("name", ["ruler128k_seed20261215", "dg_gw90k_bfs", "llada_lbv2_strat100", "gw45k_parents",
                                  "aime26", "sdar_ruler4k", "unseen_panel", "LongBench-v2"])
def test_sealed_markers_refused(name):
    with pytest.raises(SystemExit):
        c.sealed_guard(name)


def test_exposed_cohorts_allowed():
    assert c.sealed_guard("sdar_ruler32k_dev26", "llada_ruler32k_dev26", "dg_gw45k_dev15", "m4", "geo_full")


def test_item_selection():
    rows = [dict(task=t) for t in c.RULER_TASKS for _ in range(2)]
    assert len(c.m2_indices(rows)) == 13 and len(set(c.m2_indices(rows))) == 13
    assert [rows[i]["task"] for i in c.m1_indices(rows)] == list(c.M1_TASKS)
    ids = [f"gw-{600 + i}" for i in range(14)] + ["gw-639"]
    assert c.dg_items(ids) == ["gw-639", "gw-600", "gw-601"]


def test_privacy_writers(tmp_path):
    with pytest.raises(ValueError):
        c.write_public(tmp_path / "a.json", {"text": "x"})
    with pytest.raises(ValueError):
        c.write_public(tmp_path / "b.json", {"note": "/home/someone/secret"})
    c.write_public(tmp_path / "ok.json", {"item_key": "abc", "score": 1.0})
    p = tmp_path / "raw.json"
    p.write_text(json.dumps({"tokens": [1, 2, 3]}))
    rules = {f["rule"] for f in c.scan_file(p, "raw.json")}
    assert "raw_token_field" in rules
    assert not c.scan_file(tmp_path / "ok.json", "ok.json")


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
def test_select_pow_row_cuda_matches_reference(beta):
    """Triton launch-for-launch replica (explicit beta) == FP64 reference; beta = 0.5 also == frozen selector."""
    q, k, lm, tiles = (t.cuda() if torch.is_tensor(t) else t for t in _synthetic(11))
    mand = range(tiles - 1, tiles)
    kw = dict(tiles=tiles, mandatory_tiles=mand, bos=True, q=q, k=k, scale=0.25, units_per_kv=4)
    got = ab.select_pow_row(lm.clone(), mand, 6, 24, beta=beta, **kw)
    ref = ab.pow_row_reference(lm.cpu(), mand, 6, 24, beta=beta, **{**kw, "q": q.cpu(), "k": k.cpu()})
    assert torch.equal(got.cpu(), ref)
    if beta == 0.5:
        frozen = k13.select_principled(lm.clone(), mand, 6, 24, form="r1_geo_row", **kw)
        assert torch.equal(got, frozen)
