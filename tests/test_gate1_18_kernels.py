"""CPU tests of the Gate 1.18 RCE FP64 references, controls, true error and the corrected dead-head problem."""
import math

import pytest
import torch

from experiments import gate1_18_kernels as k


def random_event(heads=4, kv=2, rows=8, tiles=6, dim=16, seed=0, bias=0.):
    g = torch.Generator().manual_seed(seed)
    L = tiles * k.KV_TILE - 9                                                  # partial last (mandatory) tile
    q = torch.randn(heads, rows, dim, generator=g, dtype=torch.float64)
    kk = torch.randn(kv, L, dim, generator=g, dtype=torch.float64)
    kk[:, 0] *= 4                                                              # a BOS-like sink
    v = torch.randn(kv, L, dim, generator=g, dtype=torch.float64) + bias
    p, _ = k.probabilities(q, kk, dim ** -0.5)
    m0 = tiles - 1
    return p, v, m0


def test_probabilities_normalized():
    p, v, m0 = random_event()
    assert torch.allclose(p.sum(-1), torch.ones_like(p.sum(-1)))


def test_event_stats_partition_and_identity():
    p, v, m0 = random_event()
    st = k.event_stats(p, v, m0, groups=2, anchor=k.anchor_mean(v, m0 * 64))
    total = st["pbos"] + st["pM"] + st["P"].sum(-1)
    assert torch.allclose(total, torch.ones_like(total))
    # U sums back to the optional part of o
    vg = v.repeat_interleave(2, 0)
    opt = p.clone()
    opt[..., 0] = 0
    opt[..., m0 * 64:] = 0
    assert torch.allclose(st["U"].sum(2), torch.einsum("hrl,hld->hrd", opt, vg))


def test_true_error_identity_linear_in_R():
    """o_hat - o = sum_{j in D} p_ij (o_hat - v_j) exactly (Reviewer 2's (*))."""
    p, v, m0 = random_event(seed=3)
    st = k.event_stats(p, v, m0, groups=2, anchor=k.anchor_mean(v, m0 * 64))
    keep = torch.zeros(4, m0, dtype=torch.bool)
    keep[:, :2] = True
    wo = torch.eye(16, dtype=torch.float64)[None].expand(4, -1, -1)
    te = k.true_error(st, keep, wo_h=wo, sigma=torch.ones(8, dtype=torch.float64), heads_in_layer=4)
    vg = v.repeat_interleave(2, 0)
    drop_keys = torch.zeros(4, p.shape[-1], dtype=torch.bool)
    for t in range(2, m0):
        drop_keys[:, t * 64:(t + 1) * 64] = True
    pd = p * drop_keys[:, None, :]
    rhs = pd.sum(-1)[..., None] * te["ohat"] - torch.einsum("hrl,hld->hrd", pd, vg)
    assert torch.allclose(te["e"], rhs, atol=1e-12)


def test_rce_bound_is_valid_with_spectral_omega():
    for seed in range(5):
        p, v, m0 = random_event(seed=seed)
        st = k.event_stats(p, v, m0, groups=2, anchor=k.anchor_mean(v, m0 * 64))
        g = torch.Generator().manual_seed(seed + 10)
        wo = torch.randn(32, 4 * 16, generator=g, dtype=torch.float64)
        spec, frob = k.omegas(wo, 4, 16)
        woh = wo.reshape(32, 4, 16).permute(1, 0, 2)
        keep = torch.rand(4, m0, generator=g) < 0.5
        te = k.true_error(st, keep, wo_h=woh, sigma=torch.ones(8, dtype=torch.float64), heads_in_layer=1)
        drop = (~keep).double()
        a = st["anchor"].repeat_interleave(2, 0)[:, None, :]
        delta = (te["ohat"] - a).norm(dim=-1)                                  # exact delta at this D
        bound = spec[:, None] * (torch.einsum("hrt,ht->hr", st["W"], drop) + delta * te["R"])
        assert bool((te["head_rel"] <= bound * (1 + 1e-9) + 1e-12).all())
        assert bool((frob <= spec + 1e-12).all())


def test_translation_invariance():
    p, v, m0 = random_event(seed=7)
    keep = torch.zeros(4, m0, dtype=torch.bool)
    keep[:, 1] = True
    wo = torch.eye(16, dtype=torch.float64)[None].expand(4, -1, -1)
    sig = torch.ones(8, dtype=torch.float64)
    outs = []
    for shift in (0., 5.):
        vv = v + shift
        st = k.event_stats(p, vv, m0, groups=2, anchor=k.anchor_mean(vv, m0 * 64))
        te = k.true_error(st, keep, wo_h=wo, sigma=sig, heads_in_layer=4)
        c = k.rce_costs(st, omega=torch.ones(4, dtype=torch.float64), sigma=sig, groups=2, heads_in_layer=4,
                        delta="sketch")["c"]
        outs.append((te["head_rel"], c))
    assert torch.allclose(outs[0][0], outs[1][0], atol=1e-10)
    assert torch.allclose(outs[0][1], outs[1][1], atol=1e-10)


def test_prefix_monotone_and_matched_total():
    p, v, m0 = random_event(seed=11, tiles=12)
    st = k.event_stats(p, v, m0, groups=2, anchor=k.anchor_mean(v, m0 * 64))
    om = torch.ones(4, dtype=torch.float64)
    sig = torch.full((8,), 0.5, dtype=torch.float64)
    prev = None
    for lam in (0.001, 0.01, 0.05, 0.2, 1.0, 10.0):
        keep, kk, proxy = k.select("rce_head", st, omega=om, sigma=sig, groups=2, heads_in_layer=4, lam=lam)
        assert bool((proxy <= lam + 1e-12).all())
        if prev is not None:
            assert bool((kk <= prev).all())
        prev = kk
    for total in (0, 5, 17, 4 * m0):
        keep, kk, _ = k.select("rce_head", st, omega=om, sigma=sig, groups=2, heads_in_layer=4, lam=0.,
                               matched_total=total)
        assert int(keep.sum()) == total


def test_gqa_with_one_group_equals_head():
    p, v, m0 = random_event(seed=5, heads=2, kv=2)
    st = k.event_stats(p, v, m0, groups=1, anchor=k.anchor_mean(v, m0 * 64))
    om = torch.ones(2, dtype=torch.float64)
    sig = torch.ones(8, dtype=torch.float64)
    a = k.select("rce_head", st, omega=om, sigma=sig, groups=1, heads_in_layer=2, lam=0.03)[0]
    b = k.select("rce_gqa", st, omega=om, sigma=sig, groups=1, heads_in_layer=2, lam=0.03)[0]
    assert torch.equal(a, b)


def test_gqa_union_shared_and_layer_shape():
    p, v, m0 = random_event(seed=9)
    st = k.event_stats(p, v, m0, groups=2, anchor=k.anchor_mean(v, m0 * 64))
    om = torch.ones(4, dtype=torch.float64)
    sig = torch.ones(8, dtype=torch.float64)
    keep = k.select("rce_gqa", st, omega=om, sigma=sig, groups=2, heads_in_layer=4, lam=0.05)[0]
    assert torch.equal(keep[0], keep[1]) and torch.equal(keep[2], keep[3])
    keep_l, kk, _ = k.select("rce_layer", st, omega=om, sigma=sig, groups=2, heads_in_layer=4, lam=0.05)
    assert keep_l.shape == (4, m0) and kk.shape == (1,)


def test_kappa_token_bounds():
    p, v, m0 = random_event(seed=13)
    st = k.event_stats(p, v, m0, groups=2, anchor=k.anchor_mean(v, m0 * 64))
    keep = torch.zeros(4, m0, dtype=torch.bool)
    wo = torch.eye(16, dtype=torch.float64)[None].expand(4, -1, -1)
    te = k.true_error(st, keep, wo_h=wo, sigma=torch.ones(8, dtype=torch.float64), heads_in_layer=4)
    drop_keys = torch.zeros(4, p.shape[-1], dtype=torch.bool)
    drop_keys[:, 1:m0 * 64] = True
    kt = k.kappa_token(p, v, te["ohat"], drop_keys, 2)
    assert bool((kt <= te["kappa"] + 1e-12).all()) and bool((te["kappa"] <= 1 + 1e-12).all())
    assert bool((kt >= 0).all())


def test_deadhead_problem_columns_are_separate():
    p, v, meta = k.deadhead_problem()
    m0 = meta["m0"]
    pbos = p[..., 0].mean(-1)
    pM = p[..., m0 * 64:].sum(-1).mean(-1)
    assert pbos[0] >= 0.99 and pM[0] <= 0.01 and float(v[0, 0].norm()) == 0.
    assert abs(float(pbos[2]) - 0.90 / p[2].sum(-1).mean()) < 0.01
    assert torch.allclose(p.sum(-1), torch.ones_like(p.sum(-1)))


@pytest.mark.parametrize("lam", [0.01, 0.02, 0.05])
def test_deadhead_check_rce_passes_controls_fail_as_predicted(lam):
    res, meta = k.deadhead_check(lam)
    r = res["rce_head"]
    assert r["kept"]["pure_sink"] <= 1 and r["needle_kept"]
    assert r["kept"]["coherent_diffuse"] > r["kept"]["sink_local"]
    # Reviewer predictions: head-internal normalizers bloat dead heads; tile-RMS val_err misses the sunk needle
    assert res["postbos_renorm"]["kept"]["pure_sink"] > 1
    assert res["val_err"]["kept"]["pure_sink"] > 1
    assert res["rel_topp"]["kept"]["pure_sink"] > 1
    assert not res["val_err"]["needle_kept"]


def test_oracle_select_feasible():
    p, v, m0 = random_event(seed=17)
    st = k.event_stats(p, v, m0, groups=2, anchor=k.anchor_mean(v, m0 * 64))
    wo = torch.eye(16, dtype=torch.float64)[None].expand(4, -1, -1).contiguous()
    sig = torch.ones(8, dtype=torch.float64)
    keep, kk, e = k.oracle_select(st, wo_h=wo, sigma=sig, heads_in_layer=4, lam=0.05, groups=2)
    te = k.true_error(st, keep, wo_h=wo, sigma=sig, heads_in_layer=4)
    # the oracle certificate holds: true per-head error <= lam (triangle bound over exact centered tiles)
    assert bool((te["head_rel"] <= 0.05 + 1e-9).all())


# ------------------------------------------------------------------------------ production RCE (CPU references; the
# Triton kernels are exercised under TRITON_INTERPRET=1 by tests/test_gate1_18_triton.py with the pinned interpreter)
def production_inputs(seed=0, heads=8, kv=2, tiles=10, dim=128):
    g = torch.Generator().manual_seed(seed)
    L = tiles * 64 - 20
    m0 = (L + 63) // 64 - 1
    q = (torch.randn(heads, 32, dim, generator=g) * 0.6).to(torch.bfloat16)
    kk = torch.randn(kv, L, dim, generator=g).to(torch.bfloat16)
    kk[:, 0] *= 3
    v = (torch.randn(kv, L, dim, generator=g) + 0.3).to(torch.bfloat16)
    return q, kk, v, L, m0


def exact_lm_lw(q, kk, v, cc, scale, m0, L):
    p, lse = k.probabilities(q.float(), kk.float(), scale, dtype=torch.float32)
    heads, rows = q.shape[:2]
    g = heads // kk.shape[0]
    T = (L + 63) // 64
    lm = torch.empty(heads, T, rows)
    lw = torch.full((heads, T, rows), -float("inf"))
    s = torch.einsum("hrd,hld->hrl", q.float(), kk.float().repeat_interleave(g, 0)) * scale
    for t in range(T):
        sl = s[..., 64 * t:min(64 * t + 64, L)]
        lm[:, t] = torch.logsumexp(sl, -1)
        if t < m0:
            nn = cc.n[:, 64 * t:64 * t + 64].float().repeat_interleave(g, 0)[:, None, :]
            lw[:, t] = torch.logsumexp(sl + nn.clamp_min(1e-38).log(), -1)
    return lm, lw


def test_contrast_cache_matches_screen_definitions():
    q, kk, v, L, m0 = production_inputs()
    cc = k.ContrastCache(2, L + 64, 128, "cpu").build(v[:, :64 * 4], 64 * 4).extend(v, 64 * m0)
    cc2 = k.ContrastCache(2, L + 64, 128, "cpu").build(v, 64 * m0)
    st = k.event_stats(torch.full((8, 32, L), 1. / L, dtype=torch.float64), v, m0, groups=4,
                       anchor=cc2.anchor.double())
    assert torch.allclose(cc2.mu[:, :m0].double(), st["mu"], atol=1e-5)
    assert float(cc2.n[:, 0].abs().max()) == 0.
    # incremental extension keeps the anchor of the first build
    assert not torch.allclose(cc.anchor, cc2.anchor)
    assert torch.allclose(cc.mu[:, :m0], cc2.mu[:, :m0], atol=1e-5)


def test_production_reference_equals_fp64_screen_rce():
    """rce_select_reference on exact per-tile masses == the FP64 screen rce_head / rce_gqa (same anchor, sketch,
    spectral omega, sqrt(H) normalization, aligned order, uncapped crossing)."""
    q, kk, v, L, m0 = production_inputs(seed=3)
    scale = 128 ** -0.5
    cc = k.ContrastCache(2, L + 64, 128, "cpu").build(v, 64 * m0)
    lm, lw = exact_lm_lw(q, kk, v, cc, scale, m0, L)
    omega = torch.rand(8, generator=torch.Generator().manual_seed(1)) + 0.5
    sigma = torch.full((1, 32), 3.0)
    p, _ = k.probabilities(q.double(), kk.double(), scale)
    st = k.event_stats(p, v, m0, groups=4, anchor=cc.anchor.double())
    for gqa in (False, True):
        for lam in (2.0, 5.0, 10.0):
            keep, kc = k.rce_select_reference(lm, lw, q, kk, v, cc, omega, sigma, scale, m0, L, lam, gqa=gqa, heads=8)
            ref, _, _ = k.select("rce_gqa" if gqa else "rce_head", st, omega=omega.double(),
                                 sigma=sigma[0].double(), groups=4, heads_in_layer=8, lam=lam)
            assert (keep[:, :m0] != ref).sum() <= 1, (gqa, lam)
            assert bool(keep[:, m0:].all())


def test_rce_discovery_reference_matches_exact_up_to_fp8():
    q, kk, v, L, m0 = production_inputs(seed=5)
    scale = 128 ** -0.5
    cc = k.ContrastCache(2, L + 64, 128, "cpu").build(v, 64 * m0)
    chan = (kk[:, :64 * m0].float().abs().amax(1) / 448.).clamp_min(1e-8)
    k8 = (kk.float() / chan[:, None, :]).clamp(-448, 448).to(torch.float8_e4m3fn)
    lm, lw = k.rce_discovery(q, kk, k8, chan, cc.n, scale, m0, L)          # CPU path = reference
    lme, lwe = exact_lm_lw(q, kk, v, cc, scale, m0, L)
    assert float((lm[:, m0:] - lme[:, m0:]).abs().max()) < 1e-4            # mandatory exact
    assert float((lm[:, :m0] - lme[:, :m0]).abs().max()) < 0.25            # FP8 optional
    assert float((lw[:, :m0] - lwe[:, :m0]).abs().max()) < 0.25
