"""Gate 2H (D-090) unit tests (CPU-runnable + optional CUDA kernel parity)."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments import gate2h_common as c
from experiments import gate2h_kernels as kh


def test_sealed_guard_blocks_all_unseen_and_inventory():
    for bad in (
        "sealed_cohort_inventory.json",
        "ruler32k_unseen",
        "ruler128k_unseen",
        "ruler4k_20261215",
        "gw90k_bfs",
        "aime26",
        "sdar_le32k",
        "llada_long108",
    ):
        with pytest.raises(SystemExit):
            c.sealed_guard(bad)
    for ok in ("sdar_lbv1_dev", "llada_ruler32k_dev26", "dg_gw45k_dev15", "sdar_ruler16k_dev"):
        assert c.sealed_guard(ok) is True


def test_read_only_clean_has_zero_diff():
    ro = c.read_only_clean()
    assert ro["unchanged"] is True, ro["changed"]
    assert ro["paths_checked"] >= 15


def test_prefix_key_stats_exact_covariance_identity():
    """Verify exact identity: Var_{j}(scale * <dq, k_j>) == scale^2 * dq^T Cov(K) dq with ZERO approximation!"""
    torch.manual_seed(42)
    kv, L, D, group, R = 4, 256, 32, 4, 8
    scale = D ** -0.5
    # Add nonzero per-channel mean + correlated channels to stress centering and covariance!
    mean_shift = torch.randn(kv, 1, D) * 3.0
    A = torch.randn(kv, D, D) * 0.3
    K = torch.matmul(torch.randn(kv, L, D), A) + mean_shift
    # Incremental update across 4 chunks
    stats = kh.PrefixKeyStats(kv, D, "cpu", with_cov=True)
    for s in (0, 64, 128, 192):
        stats.extend(K[:, s:s + 64])
    assert stats.n == L

    q0 = torch.randn(kv * group, R, D)
    q1 = q0 + torch.randn(kv * group, R, D) * 0.4
    dq = q1 - q0
    metrics = kh.compute_drift_metrics_ref(
        q1, q0, scale, chan_max=stats.chan_max, key_rms=stats.rms, key_std=stats.std, key_cov=stats.cov,
    )
    # Exact empirical std of attention-logit shift over all L keys
    K_exp = K.repeat_interleave(group, dim=0)  # [H, L, D]
    dz_exact = torch.einsum("hrd,hld->hrl", dq.float(), K_exp.float()) * scale
    exact_std = dz_exact.std(dim=-1, unbiased=False)
    exact_max_abs = dz_exact.abs().amax(dim=-1)

    # Exact identity: dz_cov == exact_std to FP32 precision!
    assert torch.allclose(metrics["dz_cov"], exact_std, atol=1e-4, rtol=1e-4)
    # Exact Holder upper bound: dz_max >= exact_max_abs everywhere!
    assert bool((metrics["dz_max"] + 1e-4 >= exact_max_abs).all())
    # Centering eliminates DC shift: if dq is aligned with mean_shift and orthogonal to centered K, dz_std < dz_rms
    assert bool((metrics["dz_std"] <= metrics["dz_rms"] + 1e-5).all())


def test_kv_drift_predicate_cpu_reference():
    torch.manual_seed(7)
    kv, group, R, D = 4, 4, 32, 64
    q0 = torch.randn(kv * group, R, D)
    q1 = q0.clone()
    # Perturb ONLY KV heads 1 and 3
    q1[4:8] += 1.5
    q1[12:16] += 2.0
    ks = torch.ones(kv, D)
    qref = q0.clone()
    act, req_act, drift = kh.kv_drift_predicate(
        q1, qref, ks, D ** -0.5, tau=0.5, nkv_per_req=2, metric="rms", agg="mean", update_ref=True,
    )
    assert act.tolist() == [0, 1, 0, 1]
    assert req_act.tolist() == [1, 1]
    assert drift[0] < 1e-6 and drift[2] < 1e-6 and drift[1] > 0.5 and drift[3] > 0.5
    # Active heads updated qref; inactive heads untouched
    assert torch.equal(qref[4:8], q1[4:8])
    assert torch.equal(qref[0:4], q0[0:4])


def test_fast_lse_predicated_and_pool_cpu():
    torch.manual_seed(11)
    kv, group, R, D = 2, 4, 32, 128
    L = 320  # 5 tiles, m0 = 4 optional tiles, tile 4 mandatory
    m0 = 4
    q = torch.randn(kv * group, R, D, dtype=torch.bfloat16)
    k = torch.randn(kv, L, D, dtype=torch.bfloat16)
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_13_kernels as k13
    f8 = k10.FP8Keys(kv, L + 64, D, "cpu").extend(k, 64 * m0)
    ref = k13.llada_fast_lse_reference(q, k, f8.buf, f8.chan, D ** -0.5, m0, L)

    # Predicated: only KV head 1 active
    out = torch.full_like(ref, -123.0)
    act = torch.tensor([0, 1], dtype=torch.int8)
    kh.fast_lse_predicated(q, k, f8.buf, f8.chan, act, D ** -0.5, m0, L, out=out)
    assert torch.equal(out[4:], ref[4:])
    assert bool((out[:4] == -123.0).all())

    # Candidate pool: only tiles [0, 2] scored + mandatory tile 4
    pidx = torch.tensor([[0, 2], [1, 3]], dtype=torch.int32)
    out_p = torch.full_like(ref, -math.inf)
    kh.fast_lse_pool(q, k, f8.buf, f8.chan, pidx, D ** -0.5, m0, L, out=out_p)
    assert torch.equal(out_p[:4, [0, 2, 4]], ref[:4, [0, 2, 4]])
    assert torch.equal(out_p[4:, [1, 3, 4]], ref[4:, [1, 3, 4]])
    assert bool(torch.isneginf(out_p[:4, [1, 3]]).all())


def test_fused_commit_step0_block_causal_exactness():
    """Verify fused [Commit(c) || Step 0(c+1)] equals two separate dense forwards with zero leakage from Step 0 to Commit."""
    torch.manual_seed(19)
    kv, group, blk, D = 2, 4, 32, 64
    U = kv * group
    L_c = 192
    scale = D ** -0.5
    q = torch.randn(U, 2 * blk, D)
    k = torch.randn(kv, L_c + blk, D)
    v = torch.randn(kv, L_c + blk, D)
    fused = kh.fused_commit_step0_reference(q, k, v, scale, block=blk)

    # Separate Commit(c): q[:, :blk] over k[:, :L_c], v[:, :L_c]
    kf = k.repeat_interleave(group, 0)
    vf = v.repeat_interleave(group, 0)
    s_c = torch.einsum("urd,uld->url", q[:, :blk], kf[:, :L_c]) * scale
    o_c = torch.einsum("url,uld->urd", torch.softmax(s_c, -1), vf[:, :L_c]).transpose(0, 1)
    # Separate Step 0(c+1): q[:, blk:] over full k, v
    s_s0 = torch.einsum("urd,uld->url", q[:, blk:], kf) * scale
    o_s0 = torch.einsum("url,uld->urd", torch.softmax(s_s0, -1), vf).transpose(0, 1)

    assert torch.allclose(fused[:blk], o_c, atol=1e-5, rtol=1e-5)
    assert torch.allclose(fused[blk:], o_s0, atol=1e-5, rtol=1e-5)
    # Changing Step 0 keys/values MUST NOT affect Commit(c) output at all!
    k2, v2 = k.clone(), v.clone()
    k2[:, L_c:] += 10.0
    v2[:, L_c:] += 10.0
    fused2 = kh.fused_commit_step0_reference(q, k2, v2, scale, block=blk)
    assert torch.equal(fused[:blk], fused2[:blk])
    assert not torch.allclose(fused[blk:], fused2[blk:])


def test_predicated_lse_launch_wave_scaling():
    cfg_small = kh.predicated_lse_launch(8, 512)
    cfg_med = kh.predicated_lse_launch(64, 256)
    cfg_large = kh.predicated_lse_launch(64, 512)
    assert cfg_small["tpp"] <= 8
    assert cfg_med["tpp"] <= 32
    assert cfg_large["tpp"] <= 64
    for cfg in (cfg_small, cfg_med, cfg_large):
        assert cfg["tpp"] >= cfg["tpi"] >= 1


def test_policy_parse_and_schedule_invariants():
    from experiments import gate2h_policy as gp
    s_fix = gp.parse_spec("fix@95")
    assert s_fix.family == "fixed" and s_fix.period == 4 and s_fix.skip == 0.95
    s_rinf = gp.parse_spec("fix@95:rinf")
    assert s_rinf.family == "fixed" and s_rinf.period == 0
    s_a1 = gp.parse_spec("a1:std:mean:0.35:cross=1:two=0.80,0.20")
    assert s_a1.family == "a1" and s_a1.metric == "std" and s_a1.agg == "mean"
    assert s_a1.tau == 0.35 and s_a1.cross_carry is True and s_a1.tau_hi == 0.80 and s_a1.pool_frac == 0.20
    s_a2 = gp.parse_spec("a2:carry:a1_std_mean_0.40")
    assert s_a2.family == "a2" and s_a2.s0_mode == "carry" and s_a2.use_a1_after is True and s_a2.s1_refresh is True
    s_a3 = gp.parse_spec("a3:p20:from1:r4")
    assert s_a3.family == "a3" and s_a3.pool_frac == 0.20 and s_a3.pool_from == "s1" and s_a3.s1_refresh is True
    s_a4b = gp.parse_spec("a4b:all:a1_cov_mean_0.30")
    assert s_a4b.family == "a4b" and s_a4b.s0_mode == "dense_all" and s_a4b.use_a1_after is True


def test_policy_controller_a1_partial_kv_skip_and_a4b_dense_step0():
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_13_policy as p13
    from experiments import gate2h_policy as gp

    torch.manual_seed(123)
    kv, group, R, D = 4, 4, 32, 64
    U = kv * group
    L = 320
    tiles = 5
    m0 = 4
    scale = D ** -0.5
    k = torch.randn(kv, L, D, dtype=torch.bfloat16)
    f8 = k10.FP8Keys(kv, L + 64, D, "cpu").extend(k, 64 * m0)
    q0 = torch.randn(U, R, D, dtype=torch.bfloat16)
    arm = p13.parse_arm113("geo:2:disc=fast")

    def make_fns(q_cur):
        def d_full():
            return torch.randn(U, tiles, R)

        def d_pred(act, lm_buf, always_mand=False):
            lm_buf = lm_buf.clone()
            for kv_i in range(kv):
                if act[kv_i]:
                    lm_buf[kv_i * group:(kv_i + 1) * group] = 1.0
            return lm_buf

        def sel(lm):
            keep = torch.zeros(U, tiles, dtype=torch.bool)
            keep[:, :2] = True
            keep[:, m0:] = True
            return keep

        return d_full, d_pred, sel

    # 1. A1 partial KV-head skip: perturb only KV head 2 on call 2, zero perturbation on call 3
    ctl = gp.DynamicRefreshController(gp.parse_spec("a1:std:mean:0.50"), "sdar", (0,), kv, D, scale)
    ctl.new_canvas()
    ctl.ensure_key_stats(0, k, 64 * m0, 0, "cpu")
    ctl.begin_call(1)
    d_full, d_pred, sel = make_fns(q0)
    keep1, ref1 = ctl.decide_and_select(0, q0, k, f8, L, m0, tiles, range(m0, tiles), 2, arm,
                                        discover_full_fn=d_full, discover_pred_fn=d_pred, select_fn=sel)
    assert ref1 is True
    assert ctl.counts["kv_full"] == kv

    q_part = q0.clone()
    q_part[2 * group:3 * group] += 5.0  # huge drift on KV head 2 only
    ctl.begin_call(2)
    _, ref2 = ctl.decide_and_select(0, q_part, k, f8, L, m0, tiles, range(m0, tiles), 2, arm,
                                    discover_full_fn=d_full, discover_pred_fn=d_pred, select_fn=sel)
    assert ref2 is True
    assert ctl.counts["kv_full"] == kv + 1
    assert ctl.counts["kv_skip"] == kv - 1

    # Call 3 with identical q_part -> 0 KV heads trigger -> skip selection completely!
    ctl.begin_call(3)
    keep3, ref3 = ctl.decide_and_select(0, q_part, k, f8, L, m0, tiles, range(m0, tiles), 2, arm,
                                        discover_full_fn=d_full, discover_pred_fn=d_pred, select_fn=sel)
    assert ref3 is False
    assert torch.equal(keep3, keep1)
    assert ctl.counts["layer_zero_refresh"] == 1

    # 2. A4b dense Step 0 + sparse Step 1 + rinf
    ctl_b = gp.DynamicRefreshController(gp.parse_spec("a4b:all:rinf"), "sdar", (0,), kv, D, scale)
    ctl_b.new_canvas()
    ctl_b.begin_call(1)
    assert ctl_b.is_dense_step0() is True
    ctl_b.record_dense_s0_layer(0, m0, tiles, U)
    ctl_b.begin_call(2)
    assert ctl_b.is_dense_step0() is False
    _, ref_s1 = ctl_b.decide_and_select(0, q0, k, f8, L, m0, tiles, range(m0, tiles), 2, arm,
                                        discover_full_fn=d_full, discover_pred_fn=d_pred, select_fn=sel)
    assert ref_s1 is True
    ctl_b.begin_call(3)
    _, ref_s2 = ctl_b.decide_and_select(0, q0, k, f8, L, m0, tiles, range(m0, tiles), 2, arm,
                                        discover_full_fn=d_full, discover_pred_fn=d_pred, select_fn=sel)
    assert ref_s2 is False
    summ = ctl_b.summary()
    assert summ["dense_s0_layer_calls"] == 1 and summ["layer_any_refresh"] == 1 and summ["layer_zero_refresh"] == 1


def test_waveb_min_t_cooldown_from0_pool_and_a4b_c2():
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_13_policy as p13
    from experiments import gate2h_policy as gp

    torch.manual_seed(321)
    kv, group, R, D = 4, 4, 32, 64
    U, L, tiles, m0 = kv * group, 320, 5, 4
    scale = D ** -0.5
    k = torch.randn(kv, L, D, dtype=torch.bfloat16)
    f8 = k10.FP8Keys(kv, L + 64, D, "cpu").extend(k, 64 * m0)
    q0 = torch.randn(U, R, D, dtype=torch.bfloat16)
    arm = p13.parse_arm113("geo:2:disc=fast")

    d_full = lambda: torch.randn(U, tiles, R)
    d_pred = lambda act, lm_buf, always_mand=False: lm_buf
    d_pool = lambda pidx, act, lm_buf: lm_buf
    sel = lambda lm: torch.ones(U, tiles, dtype=torch.bool)

    # 1. a1 with min_t=2 and cool=2 skips Step 1 (call=2), fires Step 2 (call=3), skips Step 3 (call=4) via cooldown!
    s1 = gp.parse_spec("a1:std:mmean:0.01:pool=0.20:min_t=2:cool=2")
    assert s1.min_step_a1 == 2 and s1.cooldown == 2 and s1.pool_from == "s0"
    ctl = gp.DynamicRefreshController(s1, "sdar", (0,), kv, D, scale)
    ctl.new_canvas()
    ctl.ensure_key_stats(0, k, 64 * m0, 0, "cpu")
    ctl.begin_call(1)
    _, r1 = ctl.decide_and_select(0, q0, k, f8, L, m0, tiles, range(m0, tiles), 2, arm,
                                  discover_full_fn=d_full, discover_pred_fn=d_pred, discover_pool_fn=d_pool, select_fn=sel)
    assert r1 is True and 0 in ctl.pools
    q_big = q0 + 5.0
    ctl.begin_call(2)  # Step 1 < min_t=2 -> MUST skip even with huge drift!
    _, r2 = ctl.decide_and_select(0, q_big, k, f8, L, m0, tiles, range(m0, tiles), 2, arm,
                                  discover_full_fn=d_full, discover_pred_fn=d_pred, discover_pool_fn=d_pool, select_fn=sel)
    assert r2 is False
    ctl.begin_call(3)  # Step 2 >= min_t=2 -> fires via 20% pool!
    _, r3 = ctl.decide_and_select(0, q_big, k, f8, L, m0, tiles, range(m0, tiles), 2, arm,
                                  discover_full_fn=d_full, discover_pred_fn=d_pred, discover_pool_fn=d_pool, select_fn=sel)
    assert r3 is True and ctl.counts["kv_pool"] == kv
    ctl.begin_call(4)  # Step 3 -> cooldown=2 blocks consecutive refresh!
    _, r4 = ctl.decide_and_select(0, q_big + 5.0, k, f8, L, m0, tiles, range(m0, tiles), 2, arm,
                                  discover_full_fn=d_full, discover_pred_fn=d_pred, discover_pool_fn=d_pool, select_fn=sel)
    assert r4 is False

    # 2. a4b:c2:p20_r4: Block 1 has NO dense S0 and NO redundant Step 1 refresh; Block 2 HAS dense S0 + Step 1 refresh!
    s2 = gp.parse_spec("a4b:c2:p20_r4")
    ctl2 = gp.DynamicRefreshController(s2, "sdar", (0,), kv, D, scale)
    ctl2.new_canvas()  # Block 1
    ctl2.ensure_key_stats(0, k, 64 * m0, 0, "cpu")
    ctl2.begin_call(1)
    assert ctl2.is_dense_step0() is False
    _, b1s0 = ctl2.decide_and_select(0, q0, k, f8, L, m0, tiles, range(m0, tiles), 2, arm,
                                     discover_full_fn=d_full, discover_pred_fn=d_pred, discover_pool_fn=d_pool, select_fn=sel)
    assert b1s0 is True and 0 in ctl2.pools
    ctl2.begin_call(2)  # Block 1 Step 1 MUST NOT re-discover!
    _, b1s1 = ctl2.decide_and_select(0, q0, k, f8, L, m0, tiles, range(m0, tiles), 2, arm,
                                     discover_full_fn=d_full, discover_pred_fn=d_pred, discover_pool_fn=d_pool, select_fn=sel)
    assert b1s1 is False
    ctl2.new_canvas()  # Block 2
    ctl2.begin_call(1)
    assert ctl2.is_dense_step0() is True
    ctl2.record_dense_s0_layer(0, m0, tiles, U)
    ctl2.begin_call(2)  # Block 2 Step 1 MUST discover!
    _, b2s1 = ctl2.decide_and_select(0, q0, k, f8, L, m0, tiles, range(m0, tiles), 2, arm,
                                     discover_full_fn=d_full, discover_pred_fn=d_pred, discover_pool_fn=d_pool, select_fn=sel)
    assert b2s1 is True

    # 3. Parse all Wave B arm specs cleanly
    for spec_name in (
        "a3:p20:from0:r4",
        "a1:std:mmean:1.35:min_t=2:cool=2",
        "a1:std:mmean:1.20:pool=0.20:min_t=2:cool=2",
        "a1:std:mmean:1.35:layer=1:min_t=2:cool=2",
        "a4b:c2:p20_r4",
        "a4b:all:r4",
        "a2:carry:a1_std_mmean_1.35:min_t=2:cool=2",
    ):
        gp.parse_spec(spec_name)
