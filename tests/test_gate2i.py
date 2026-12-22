"""Gate 2I (D-092) CPU unit tests: guards, schedules, masked drift, predicated selection / pack exactness, and the
reference-query (BOS) consistency that Gate 2H's partial refresh lacked. GPU parity lives in
``experiments/gate2i_stage1_bench.py`` (needs the lease)."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments import gate1_10_kernels as k10
from experiments import gate1_11_kernels as k11
from experiments import gate1_13_kernels as k13
from experiments import gate1_13_policy as p13
from experiments import gate2h_kernels as kh
from experiments import gate2i_common as c
from experiments import gate2i_kernels as ki
from experiments import gate2i_policy as gp
from experiments import gate3_kernels as k3

ARMS = ("fix@95", "a4b:c2:r4", "a4b:c2:rinf", "a4b:c2:a1_std_mmean_1.35", "a4b:c2:a1_std_mmean_1.35:cool=2",
        "a2:carry:r4", "a2:carry:a1_std_mmean_1.35")


# ------------------------------------------------------------------------------------------------ guards
@pytest.mark.parametrize("bad", ["ruler4k", "sdar_ruler_4k", "gw45k_parents", "gw90k_parents", "aime26",
                                 "sealed_cohort_inventory.json", "sdar_gt32k"])
def test_sealed_reserves_always_refused(bad):
    for guard in (c.sealed_guard, c.dev_guard, c.unseen_guard):
        with pytest.raises(SystemExit):
            guard(bad)


def test_dev_guard_refuses_every_stage3_panel():
    for panel in ("sdar_lbv2", "llada_ruler128k", "dg_gw90k", "llada_lbv2_unseen108", "llada_lbv2_strat100",
                  "ruler32k_unseen"):
        with pytest.raises(SystemExit):
            c.dev_guard(panel)
    for ok in ("lbv1", "lbv2", "ruler16k", "ruler32k", "gw45k", "dg_lbv2_strat60"):
        assert c.dev_guard(ok)


def test_unseen_guard_needs_the_stage2_lock(monkeypatch, tmp_path):
    lock = tmp_path / "lock.json"
    monkeypatch.setattr(c, "STAGE2_LOCK", lock)
    with pytest.raises(SystemExit):
        c.unseen_guard("sdar_lbv2")
    lock.write_text('{"status": "draft"}')
    with pytest.raises(SystemExit):
        c.unseen_guard("sdar_lbv2")
    lock.write_text('{"status": "locked"}')
    assert c.unseen_guard(*c.PANELS)
    with pytest.raises(SystemExit):
        c.unseen_guard("sdar_ruler4k")
    with pytest.raises(SystemExit):
        c.unseen_guard("some_other_panel")


def test_panel_table_and_read_only():
    p1 = {k: v["n"] for k, v in c.PANELS.items() if v["priority"] == 1}
    assert p1 == dict(sdar_lbv2=116, sdar_ruler32k=130, llada_ruler32k=130, llada_ruler128k=65, dg_gw90k=26)
    assert sum(sum(v) for v in c.DEV_ITEMS.values()) == 293
    ro = c.read_only_clean()
    assert ro["unchanged"], ro["changed"]


# ------------------------------------------------------------------------------------------------ schedules
def test_step_index_logic():
    def sched(arm, canvas, n=7):
        s = gp.parse(arm)
        return [gp.action(s, canvas, t) for t in range(1, n + 1)]
    for arm in ARMS:
        assert sched(arm, 1)[0] == "full"                       # block 1 always discovers at its own Step 0
    assert sched("fix@95", 2) == ["full", "held", "held", "held", "full", "held", "held"]
    assert sched("a4b:c2:r4", 2) == ["dense", "full", "held", "held", "held", "full", "held"]
    assert sched("a2:carry:r4", 3) == ["carry", "full", "held", "held", "held", "full", "held"]
    assert sched("a4b:c2:rinf", 2) == ["dense", "full"] + ["held"] * 5
    assert sched("a4b:c2:a1_std_mmean_1.35", 2) == ["dense", "full"] + ["drift"] * 5
    assert sched("a4b:c2:a1_std_mmean_1.35", 1) == ["full"] + ["drift"] * 6
    for bad in ("a4b:c2:p20_r4", "a1:std:mmean:1.35:min_t=2", "a4b:c2:a1_cov_mean_0.3", "a4b:c2:a1_std_mean_1.35"):
        with pytest.raises(ValueError):
            gp.parse(bad)


# ------------------------------------------------------------------------------------------------ drift
def _toy(seed=0, kv=2, group=4, rows=32, dim=128, tiles=6):
    torch.manual_seed(seed)
    k = torch.randn(kv, 64 * tiles, dim, dtype=torch.bfloat16)
    k[:, 0] *= 3.0                                               # a heavy BOS key
    q = torch.randn(kv * group, rows, dim, dtype=torch.bfloat16)
    return q, k


def test_masked_drift_uses_only_masked_rows_and_falls_back():
    q0, _ = _toy()
    q1 = q0.clone()
    q1[:4, :16] += 2.0                                           # KV head 0: only the first 16 rows move
    std = torch.ones(2, 128)
    late, early = torch.zeros(1, 32), torch.zeros(1, 32)
    late[0, 16:], early[0, :16] = 1, 1
    d = lambda m: ki.drift_masked_reference(q1, q0, std, 1.0, m)
    assert d(late).tolist() == [0.0, 0.0]
    assert d(early)[0] > 0 and d(early)[1] == 0
    assert torch.equal(d(torch.zeros(1, 32)), d(torch.ones(1, 32)))   # no masked row left -> all rows
    assert torch.allclose(d(torch.ones(1, 32))[0], d(early)[0] / 2, rtol=1e-6)
    ref = kh.aggregate_kv_drift(kh.compute_drift_metrics_ref(q1, q0, 1.0, key_std=std)["dz_std"], 2, mode="mean",
                                row_mask=early[0].bool())
    assert torch.allclose(d(early), ref, rtol=1e-5)               # same statistic as Gate 2H


def test_drift_state_cooldown_reference_update_and_replay():
    q0, _ = _toy()
    q1 = q0.clone()
    q1[4:] += 1.0
    std, rm = torch.ones(2, 128), torch.ones(1, 32, dtype=torch.uint8)
    for cool, expect in ((1, [0, 1]), (2, [0, 0])):
        st, ref = ki.DriftState(2, 0.5, "cpu").anchor(), q0.clone()
        ki.kv_drift_masked(q1, ref, std, rm, 1.0, st, nkv_per_req=2, cool=cool)
        assert st.active.tolist() == expect                      # cool=2 blocks the call right after a rescan
        assert torch.equal(ref[:4], q0[:4]) and torch.equal(ref[4:], q1[4:] if expect[1] else q0[4:])
        ki.kv_drift_masked(q1, ref, std, rm, 1.0, st, nkv_per_req=2, cool=cool)
        assert st.active.tolist() == ([0, 0] if cool == 1 else [0, 1])
    st = ki.DriftState(2, 0.5, "cpu").anchor()
    st.tau.copy_(ki.replay_tau([1, 0], "cpu"))
    ki.kv_drift_masked(q1, q0.clone(), std, rm, 1.0, st, nkv_per_req=2)
    assert st.active.tolist() == [1, 0]                          # recorded activity is replayed whatever the drift


def test_key_std_running_update_matches_direct():
    _, k = _toy(3)
    ks = ki.KeyStd(2, 128, "cpu").extend(k, 0, 100).extend(k, 100, 256)
    assert ks.n == 256
    assert torch.allclose(ks.std, k[:, :256].double().std(1, unbiased=False).float(), rtol=1e-5)
    ref = kh.PrefixKeyStats(2, 128, "cpu").extend(k[:, :256])
    assert torch.allclose(ks.std, ref.std, rtol=1e-5)


# ------------------------------------------------------------------------------------------------ select + pack
def _lm(q, k, tiles, m0):
    f8 = k10.FP8Keys(k.shape[0], k.shape[1] + 64, 128, "cpu").extend(k, 64 * m0)
    return f8, k13.llada_fast_lse_reference(q, k, f8.buf, f8.chan, 128 ** -0.5, m0, 64 * tiles)


def _select(lm, q, k, tiles, m0, cap, total, batch=1):
    return k3.select_principled_fast(lm, range(m0, tiles), cap, total, form="r1_geo_row", tiles=tiles,
                                     mandatory_tiles=range(m0, tiles), batch=batch, bos=True, q=q, k=k,
                                     scale=128 ** -0.5, units_per_kv=4)


def test_predicated_select_exact_when_active_and_untouched_when_not():
    tiles, m0, batch = 6, 5, 2
    q, k = _toy(5, kv=4)                                         # two requests of 2 KV heads / 8 query heads
    _, lm = _lm(q, k, tiles, m0)
    ref = _select(lm, q, k, tiles, m0, 4, 16, batch)
    for bits, live in (([0, 1, 0, 0], [True, False]), ([0, 0, 1, 1], [False, True]), ([1, 0, 0, 1], [True, True]),
                       ([0, 0, 0, 0], [False, False])):
        work = k10.FloorWorkspace(16, tiles, 32, 4, tiles, "cpu")
        old = torch.rand(16, tiles) > 0.5
        work.keep.copy_(old)
        got = ki.select_principled_predicated(
            lm, range(m0, tiles), 4, 16, active=torch.tensor(bits, dtype=torch.int8), nkv_per_req=2, tiles=tiles,
            mandatory_tiles=range(m0, tiles), workspace=work, batch=batch, bos=True, q=q, k=k, scale=128 ** -0.5)
        assert got is work.keep
        for b in range(2):
            assert torch.equal(got[8 * b:8 * b + 8], (ref if live[b] else old)[8 * b:8 * b + 8])


class _Lists:                                                    # CPU stand-in of gate1_8 FoldLists
    def __init__(self, batch, heads, tiles, splits):
        self.batch, self.heads, self.tiles, self.splits, self.width = batch, heads, tiles, splits, tiles
        self.cnt = torch.full((batch * splits, heads), -7, dtype=torch.int32)
        self.idx = torch.full((batch * splits, heads, tiles), -7, dtype=torch.int32)
        self.lists = self


def test_predicated_pack_rebuilds_active_requests_only():
    keep = torch.zeros(16, 6, dtype=torch.bool)
    keep[:, [0, 3, 5]] = True
    lists = _Lists(2, 8, 6, 2)
    ki.fold_pack_predicated(lists, keep, torch.tensor([0, 0, 0, 1], dtype=torch.int8), 2, 8)
    assert bool((lists.cnt[:2] == -7).all()) and bool((lists.idx[:2] == -7).all())
    assert lists.cnt[2].tolist() == [2] * 8 and lists.cnt[3].tolist() == [1] * 8
    assert lists.idx[2, 0, :2].tolist() == [0, 5] and lists.idx[3, 0, 0].item() == 3


# ------------------------------------------------------------------------------------------------ BOS consistency
def test_partial_refresh_scores_every_head_at_its_reference_query():
    """Selection after a partial rescan equals a selection on the mixed reference query (rescanned head: new query;
    others: old query) computed from scratch; the Gate 2H rule (current query for every head) differs."""
    tiles, m0 = 6, 5
    differs = 0
    for seed in range(12):
        q0, k = _toy(seed)
        q1 = q0 + 0.8 * torch.randn_like(q0)
        f8, lm = _lm(q0, k, tiles, m0)
        act = torch.tensor([0, 1], dtype=torch.int8)
        q_ref = q0.clone()
        q_ref[4:] = q1[4:]
        kh.fast_lse_predicated(q1, k, f8.buf, f8.chan, act, 128 ** -0.5, m0, 64 * tiles, out=lm)
        _, lm_ref = _lm(q_ref, k, tiles, m0)
        assert torch.equal(lm, lm_ref)
        work = k10.FloorWorkspace(8, tiles, 32, 4, tiles, "cpu")
        got = ki.select_principled_predicated(
            lm, range(m0, tiles), 4, 8, active=act, nkv_per_req=2, tiles=tiles, mandatory_tiles=range(m0, tiles),
            workspace=work, bos=True, q=q_ref, k=k, scale=128 ** -0.5)
        assert torch.equal(got, _select(lm_ref, q_ref, k, tiles, m0, 4, 8))
        differs += int(not torch.equal(got, _select(lm, q1, k, tiles, m0, 4, 8)))
    assert differs > 0


def test_dg_bos_phantom_leaves_inactive_heads_alone():
    torch.manual_seed(1)
    tiles, n = 5, 200
    q, k0 = torch.randn(16, n, 512) * 0.05, torch.randn(2, 512)
    raw = torch.randn(32, tiles + 1, 128)
    raw.view(16, 2, tiles + 1, 128)[:, 1, :, n - 128:] = -math.inf          # rows beyond the canvas
    once = ki.dg_bos_phantom_predicated(raw.clone(), tiles, q, k0, torch.ones(2, dtype=torch.int8))
    bos = torch.full((16, 256), -math.inf)
    bos[:, :n] = torch.einsum("hrd,hd->hr", q, k0.repeat_interleave(8, 0))
    assert torch.equal(once, k11.bos_phantom_inplace(raw.clone(), tiles, bos.view(32, 128)))
    mixed = once.clone()
    mixed[16:] = raw[16:]                                         # only KV head 1 was rescanned (raw again)
    ki.dg_bos_phantom_predicated(mixed, tiles, q, k0, torch.tensor([0, 1], dtype=torch.int8))
    assert torch.equal(mixed, once)


# ------------------------------------------------------------------------------------------------ controller
def _run_controller(arm, qs, masks, k, tiles, m0, canvases=2, cls=gp.Controller2I, ks=None):
    spec = gp.parse(arm)
    ctl = cls(spec, "sdar", (0,), 2, 128, 128 ** -0.5)
    ctl.checks = []
    parm = p13.parse_arm113("geo:2:disc=fast")
    f8 = k10.FP8Keys(2, k.shape[1] + 64, 128, "cpu").extend(k, 64 * m0)
    budget, L = 2, 64 * tiles
    must = range(m0, tiles)
    quota, cap, floor = p13.plan(parm, budget, m0)
    keeps = []
    for cv in range(canvases):
        ctl.new_canvas()
        for t, q in enumerate(qs, 1):
            ctl.masked_rows = masks[t - 1]
            k = k if ks is None else ks[t - 1]                    # the block's own keys change at every step
            ctl.begin_call(t)
            if ctl.is_dense_step0():
                ctl.record_dense_s0_layer(0, m0, tiles, 8)
                keeps.append(None)
                continue
            if 0 not in ctl.kstats:
                ctl.ensure_key_stats(0, k, 64 * m0, 0, "cpu")

            def full(q=q, k=k):
                return k13.llada_fast_lse_reference(q, k, f8.buf, f8.chan, 128 ** -0.5, m0, L)

            def sel(lm, q=q, k=k):
                return _select(lm, q, k, tiles, m0, cap, 8 * quota)
            keep, _ = ctl.decide_and_select(0, q, k, f8, L, m0, tiles, must, budget, parm, discover_full_fn=full,
                                            select_fn=sel)
            keeps.append(keep.clone())
    return ctl, keeps


def test_controller_transition_plus_drift():
    tiles, m0 = 6, 5
    q0, k = _toy(9)
    q1 = q0.clone()
    q1[4:] += 2.0                                                 # KV head 1 moves at call 3, then nothing moves
    qs, masks = [q0, q0, q1, q1, q1], [torch.ones(32, dtype=torch.bool)] * 5
    ctl, keeps = _run_controller("a4b:c2:a1_std_mmean_1.35", qs, masks, k, tiles, m0)
    codes = [(cv, call, code) for cv, call, _, code in ctl.trace]
    F, D, H = gp.FULL, gp.DENSE, gp.HELD
    assert codes == [(1, 1, F), (1, 2, H), (1, 3, 2), (1, 4, H), (1, 5, H),
                     (2, 1, D), (2, 2, F), (2, 3, 2), (2, 4, H), (2, 5, H)]
    assert keeps[5] is None and torch.equal(keeps[1], keeps[0]) and torch.equal(keeps[3], keeps[2])
    s = ctl.summary()
    assert s["dense_s0_layer_calls"] == 1 and s["layer_any_refresh"] == 4 and s["f_kv_full"] == pytest.approx(6 / 20)
    assert s["disc_opt_tiles"] == pytest.approx(8 * m0 * 3.0)
    rows = gp.compact_trace(ctl.trace, 1)
    st = gp.trace_stats(rows, 2)
    assert (st["full"], st["part"], st["dense"], st["held"], st["kv"]) == (2, 2, 1, 5, 6)


def test_live_parity_check_with_changing_block_keys(monkeypatch):
    """Idle heads keep the scores of their last rescan, taken with the block's own keys of that step. The live check
    must reproduce this (0 differences) and must catch a head whose cached scores are wrong."""
    from experiments import gate2i_runner as rn
    monkeypatch.setattr(rn.k3, "fast_lse", lambda q, k, b, ch, sc, m0, length, out=None: out.copy_(
        k13.llada_fast_lse_reference(q, k, b, ch, sc, m0, length)))
    tiles, m0 = 6, 5
    q0, k = _toy(9)
    gen, ks = torch.Generator().manual_seed(1), []
    for _ in range(5):
        kk = k.clone()
        kk[:, 64 * m0:] += torch.randn(kk[:, 64 * m0:].shape, generator=gen)
        ks.append(kk)
    q1, q2 = q0.clone(), q0.clone()
    q1[4:] += 2.0                                                 # call 3: KV head 1; call 4: KV head 0
    q2 += 2.0
    args = ("a4b:c2:a1_std_mmean_1.35", [q0, q0, q1, q2, q2], [torch.ones(32, dtype=torch.bool)] * 5, k, tiles, m0)
    ctl, _ = _run_controller(*args, cls=rn.ParityController, ks=ks)
    assert [x[3] for x in ctl.trace if x[3] > 0] == [2, 1, 2, 1] and ctl.checks == [(0, 0)] * 4

    class Broken(rn.ParityController):
        def drift_refresh(self, layer, *a, **kw):
            self.lm_cache[layer][:4, 0] += 0.5                    # corrupt KV head 0's cached scores
            return super().drift_refresh(layer, *a, **kw)
    bad, _ = _run_controller(*args, cls=Broken, ks=ks)
    assert any(lm for _, lm in bad.checks)


def test_controller_fixed_schedule_is_unchanged_from_gate2h():
    from experiments import gate2h_policy as gh
    tiles, m0 = 6, 5
    torch.manual_seed(4)
    q0, k = _toy(4)
    qs = [q0 + 0.3 * t * torch.randn_like(q0) for t in range(7)]
    ctl, keeps = _run_controller("a4b:c2:r4", qs, [None] * 7, k, tiles, m0)
    assert [code for *_, code in ctl.trace] == [-1, 0, 0, 0, -1, 0, 0, -2, -1, 0, 0, 0, -1, 0]
    assert isinstance(ctl, gh.DynamicRefreshController)
    f8 = k10.FP8Keys(2, k.shape[1] + 64, 128, "cpu").extend(k, 64 * m0)
    quota, cap, _ = p13.plan(p13.parse_arm113("geo:2:disc=fast"), 2, m0)
    for i, q in ((0, qs[0]), (4, qs[4]), (8, qs[1]), (12, qs[5])):
        lm = k13.llada_fast_lse_reference(q, k, f8.buf, f8.chan, 128 ** -0.5, m0, 64 * tiles)
        assert torch.equal(keeps[i], _select(lm, q, k, tiles, m0, cap, 8 * quota))


def test_b32_geometries_use_a_supported_commit():
    """Every Stage 1 / 4 geometry resolves to the frozen dispatch or to the set-identical radix fallback (> 4096)."""
    from experiments.gate1_bvsa_selectors import prefix_budget
    for per, tiles in ((32, 513), (16, 513), (16, 2049), (32, 1025)):
        cap = 2 * prefix_budget(tiles, 1, 0.95)
        bc = ki._pow2(cap)
        assert bc >= cap and per * bc <= 8192


def test_dev_overlap_is_proven_or_refused():
    from experiments.gate2i_analyze import overlap_keys
    panel = {f"p{i}": dict(idx=i, output_sha256=f"h{i}") for i in range(6)}
    dev = {f"other{i}": dict(idx=i, output_sha256=f"h{i}") for i in range(3)}          # different key scheme
    assert overlap_keys(dev, panel) == {"p0", "p1", "p2"}
    for bad in ({}, {**dev, "x": dict(idx=9, output_sha256="h9")}, {**dev, "x": dict(idx=4, output_sha256="other")}):
        with pytest.raises(ValueError):
            overlap_keys(bad, panel)
