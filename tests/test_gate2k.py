"""CPU tests of the Gate 2K modules: statistics against brute force, selection variants against the frozen selectors, the live
runner's schedule and staging, the matched MAGE budget, guards and the closed forms. No model, no GPU."""
import math
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""                  # never open a GPU context: other people's jobs may be running there
import pytest  # noqa: E402
import torch  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from experiments import gate2k_common as c  # noqa: E402

c.bind()
from experiments import gate2k_arms as ka  # noqa: E402
from experiments import gate2k_closed as kc  # noqa: E402
from experiments import gate2k_live as kl  # noqa: E402
from experiments import gate2k_roofline as kr  # noqa: E402
from experiments import gate2k_stats as s  # noqa: E402

H, KV, R, D, TILES, M0 = 8, 2, 32, 16, 24, 20


def tensors(seed=0):
    g = torch.Generator().manual_seed(seed)
    q, k = torch.randn(H, R, D, generator=g) * 2, torch.randn(KV, 64 * TILES, D, generator=g)
    return q, k, torch.randn(KV, 64 * TILES, D, generator=g), D ** -.5


def log_mass(q, k, scale):
    lg = torch.einsum("hrd,htd->hrt", q, k.repeat_interleave(H // KV, 0)) * scale
    return lg.view(H, R, TILES, 64).logsumexp(-1).transpose(1, 2).contiguous()


# ------------------------------------------------------------------------------------------------ guards
def test_the_gpu_is_hidden():
    assert not torch.cuda.is_available()


@pytest.mark.parametrize("name", ["aime26", "ruler4k_20261215", "gw_45k_parents", "GW45K_PARENT", "sealed_reserve"])
def test_sealed_material_is_refused(name):
    with pytest.raises(SystemExit):
        c.sealed_guard(name)


def test_bind_points_every_helper_at_this_study_and_frozen_paths_are_untouched():
    for mod in (c.g2j, c.g2i, c.g2m):
        assert mod.STUDY == c.STUDY and mod.LEASE == c.LEASE
    c.assert_read_only()                                             # raises on any change to frozen code or an earlier result


# ------------------------------------------------------------------------------------------------ statistics
def test_logit_noise_bound_holds_and_is_tight():
    g = torch.Generator().manual_seed(1)
    zd, dz = torch.randn(200, 50, generator=g) * 3, torch.randn(200, 50, generator=g)
    st = s.position_stats(zd, zd + dz)
    y = zd.argmax(-1)
    move = (s.log_odds(zd + dz, y) - s.log_odds(zd, y)).abs()
    r = (dz - dz.gather(1, y[:, None])).abs().amax(1)
    assert (move <= r + 1e-4).all()
    push = torch.ones(1, 50)
    push[0, 7] = -1.                                                          # every rival up by 1, the winner down by 1
    z = torch.randn(1, 50, generator=g)
    assert math.isclose(float(s.log_odds(z, torch.tensor([7])) - s.log_odds(z + push, torch.tensor([7]))), 2., abs_tol=1e-4)
    assert torch.allclose(st["dz_inf"].float(), dz.abs().amax(1), atol=1e-5)
    assert ((st["conf_s"] > .9) == (s.log_odds(zd + dz, (zd + dz).argmax(-1)) > math.log(9))).all()


def test_head_error_matches_masked_softmax():
    q, k, v, scale = tensors()
    start = 64 * M0
    t = s.tile_values(q, k, v, scale, start)
    keep = torch.rand(H, M0, generator=torch.Generator().manual_seed(3)) < .3
    err, om = s.head_error(t, keep)
    kk, vv = k.repeat_interleave(H // KV, 0), v.repeat_interleave(H // KV, 0)
    lg = torch.einsum("hrd,htd->hrt", q, kk) * scale
    mask = torch.cat((keep, torch.ones(H, TILES - M0, dtype=torch.bool)), 1).repeat_interleave(64, 1)
    mask[:, 0] = True                                                         # BOS is always read
    o = lg.softmax(-1) @ vv
    os_ = lg.masked_fill(~mask[:, None], -math.inf).softmax(-1) @ vv
    assert torch.allclose(err, (os_ - o).norm(dim=-1), atol=2e-3)
    assert torch.allclose(om, (lg.softmax(-1) * ~mask[:, None]).sum(-1), atol=1e-4)


def test_drift_is_the_change_of_the_omitted_log_odds():
    q0, k, _, scale = tensors(4)
    qt = q0 + .3 * torch.randn_like(q0)
    keep = torch.rand(H, 64 * M0) < .4
    dw, spread = s.drift(q0, qt, k[:, :64 * M0], scale, keep)

    def odds(q):
        lg = torch.einsum("hrd,htd->hrt", q, k[:, :64 * M0].repeat_interleave(H // KV, 0)) * scale
        m = keep[:, None]
        return lg.masked_fill(m, -math.inf).logsumexp(-1) - lg.masked_fill(~m, -math.inf).logsumexp(-1)
    assert torch.allclose(dw, odds(qt) - odds(q0), atol=1e-3)
    assert (spread >= 0).all()


@pytest.mark.parametrize("multiple", [1, 2, 3, math.inf])
def test_cap_replay_selects_what_the_frozen_selector_selects(multiple):
    from experiments import gate2m_ablation as ab
    q, k, _, scale = tensors(5)
    lm, mand, B = log_mass(q, k, scale), range(M0, TILES), 4
    cap = ka.cap_of(multiple, B, M0)
    ids, val, _ = s.priority_table(lm, q, k, scale, mand)
    keep, info = s.cap_select(ids, val, cap, H * B, TILES, mand)
    ref = ab.select_beta(lm, mand, cap, H * B, beta=.5, tiles=TILES, mandatory_tiles=mand, bos=True, q=q, k=k, scale=scale,
                         units_per_kv=H // KV)
    assert torch.equal(keep, ref)
    assert keep[:, :M0].sum() == H * B and int(keep[:, :M0].sum(1).max()) <= cap
    assert info["zero_heads"] == int((keep[:, :M0].sum(1) == 0).sum())


# ------------------------------------------------------------------------------------------------ selection variants
def run_select(name, masked=None, seed=6):
    q, k, _, scale = tensors(seed)
    return ka.select(ka.make_arm(name), log_mass(q, k, scale), q, k, scale, range(M0, TILES), 8, 4, TILES, masked)


@pytest.mark.parametrize("seed", [6, 7, 8])
def test_production_variant_is_the_production_selector(seed):
    from experiments import gate1_13_kernels as k13
    q, k, _, scale = tensors(seed)
    ref = k13.select_principled(log_mass(q, k, scale), range(M0, TILES), 8, H * 4, form=ka.make_arm("geo_fp8").rank, tiles=TILES,
                                mandatory_tiles=range(M0, TILES), bos=True, q=q, k=k, scale=scale, units_per_kv=H // KV)
    for name in ("geo_fp8", "geo_bf16", "geo_fp8_r1"):                       # key type and period do not enter the rule
        assert torch.equal(run_select(name, seed=seed), ref)


def test_dg_policy_repeats_the_production_choice_and_counts_starved_units():
    """DiffusionGemma layout: 2 x 128 rows per head, BOS as an extra mandatory column."""
    from experiments import gate1_13_kernels as k13
    from experiments import gate2k_dg as kd
    lm = torch.randn((4, TILES + 1, 128), generator=torch.Generator().manual_seed(0)) * 4
    lm[1, :M0] -= 30.                                                         # a unit without prefix mass is not "starved"
    cols, mand, q = range(M0, TILES + 1), range(M0, TILES), torch.zeros(2, 256, 4)

    def refresh(name):
        arm, _ = kd.dg_arm(name)
        pol = kd.policy_class()(arm, kv_heads=2, fused=True)
        pol.reset_request()
        pol.masses = lambda *a: (lm, cols)
        return arm, pol, pol.refresh(5, q, 64 * TILES, mand, 4, kind="full")
    arm, pol, keep = refresh("b64:geo")
    ref = k13.select_principled(lm, cols, 8, 16, form=arm.rank, tiles=TILES, mandatory_tiles=mand)
    assert torch.equal(keep, ref) and keep[:, M0:].all() and int(keep[:, :M0].sum()) == 16
    starved, live, zero, units = pol.starve.tolist()
    assert units == 4 and live == 3 and zero >= starved
    _, pol0, keep0 = refresh("b64:raw")
    assert int(keep0[:, :M0].sum()) == 16 and pol0.starve.tolist()[2] == int((keep0[:, :M0].sum(1) == 0).sum())
    _, _, uni = refresh("fac:uni:fp8:nobos")
    assert set(uni[:, :M0].sum(1).tolist()) == {4}


def test_adakv_ranking_differs_only_in_the_rule_and_keeps_the_budget():
    geo, fm, raw = (run_select(n) for n in ("geo_fp8", "fm_fp8", "raw_fp8"))
    for keep in (geo, fm, raw):
        assert int(keep[:, :M0].sum()) == H * 4 and int(keep[:, :M0].sum(1).max()) <= 8 and keep[:, M0:].all()
    assert not torch.equal(geo, fm)
    a, b = ka.make_arm("geo_fp8").describe(), ka.make_arm("fm_fp8").describe()
    assert {x for x in a if a[x] != b[x]} == {"label", "rank_by"}


def test_masked_pooling_ignores_committed_rows():
    masked = torch.arange(R) % 3 == 0
    q, k, _, scale = tensors(8)
    q2 = q.clone()
    q2[:, ~masked] = 9 * torch.randn_like(q2[:, ~masked])                    # committed rows must not matter
    arm = ka.make_arm("geo_fp8_masked")
    pick = lambda qq: ka.select(arm, log_mass(qq, k, scale), qq, k, scale, range(M0, TILES), 8, 4, TILES, masked)
    assert torch.equal(pick(q), pick(q2))
    every = ka.select(arm, log_mass(q, k, scale), q, k, scale, range(M0, TILES), 8, 4, TILES, torch.ones(R, dtype=torch.bool))
    assert torch.equal(every, run_select("geo_fp8", seed=8))


# ------------------------------------------------------------------------------------------------ closed-loop helpers
def test_matched_mage_budget():
    start, k0 = 1200, 160
    m = kc.matched_tokens(start, k0)
    assert abs(m * kc.MAGE_CALLS - (start + (kc.MAGE_CALLS - 1) * k0)) <= kc.MAGE_CALLS
    assert kc.matched_tokens(100, 160) == 100


def test_locked_method_parses_at_other_skips():
    a, b = kc.parse_locked("a4b:c2:r4@90"), kc.parse_locked("a4b:c2:r4@85")
    from experiments import gate2h_policy as gp
    ref = gp.parse_spec("a4b:c2:r4")
    assert (a.skip, b.skip, ref.skip) == (.90, .85, .95)
    import dataclasses
    assert dataclasses.replace(a, name=ref.name, skip=ref.skip) == ref
    with pytest.raises(ValueError):
        kc.parse_locked("em:2@90")


# ------------------------------------------------------------------------------------------------ live runner
def test_live_schedule():
    row = lambda a, b: [kl.pass_of(a, b, t) for t in range(1, 7)]
    assert row("locked", 0) == ["full", "held", "held", "held", "full", "held"] == row("fix@95", 1)
    assert row("locked", 1) == ["fused", "full", "held", "held", "held", "full"]
    assert row("dense_fused", 1)[:2] == ["fused", "dense"] and set(row("dense_std", 1)) == {"dense_std"}
    assert set(row("allkept_fa4", 1)) == {"allkept"}
    assert [kl.commit_of(a) for a in kl.ARMS] == ["commit_std", None, "commit", "commit_fp8", None]
    from experiments import gate2j_live as lj
    assert set(lj.ARMS) - {"dense_std_opt"} | {"allkept_fa4"} == set(kl.ARMS)


def test_snapshots_exclude_finished_blocks():
    stop, rec = (7,), [[[7] * 32], [[7] * 4 + [1] * 28], [[1] * 32], [[2] * 32], [[3] * 31 + [7]]]
    assert [kl.usable(r, stop) for r in rec] == [False, False, True, True, True]
    got = kl.pick_snapshots(rec, stop, 6)
    assert len(got) == 3 and all(kl.usable(r, stop) for r in got)
    many = [[[i] * 32] for i in range(100, 160)]
    assert len(kl.pick_snapshots(many, stop, 6)) == 6 and kl.pick_snapshots(many, stop, 6) == kl.pick_snapshots(many, stop, 6)


def test_staging_reuses_two_buffers_per_width():
    st = kl.Staging(2)
    d32, d64 = torch.zeros((2, 32), dtype=torch.long), torch.zeros((2, 64), dtype=torch.long)
    ptr = [{b.data_ptr() for b in st.buf[w]} for w in (32, 64)]
    for i in range(6):
        rows = [[i * 100 + j for j in range(32)], [i * 100 - j for j in range(32)]]
        st.put(rows, d32)
        assert d32.tolist() == rows
        st.put([r + r for r in rows], d64)
        assert d64.tolist() == [r + r for r in rows]
    assert ptr == [{b.data_ptr() for b in st.buf[w]} for w in (32, 64)] and [len(p) for p in ptr] == [2, 2]


def test_chunked_prefill_layout_is_block_causal():
    B, kv, alloc, lo, rows = 2, 4, 200, 64, 96
    cuq, cuk, used = kl.chunk_layout(B, kv, alloc, lo, rows)
    assert len(cuq) == len(cuk) == len(used) + 1 == B * 3 + 1
    for r in range(B):
        for j in range(3):
            i = 3 * r + j
            assert (cuq[i], cuq[i + 1]) == (96 * r + 32 * j, 96 * r + 32 * (j + 1))
            assert cuk[i] == r * kv * alloc and used[i] == lo + 32 * (j + 1)      # own request, itself and the past only


# ------------------------------------------------------------------------------------------------ closed forms, DG arms
def test_roofline_formula():
    assert kr.formula(.1) == kr.formula(.5) == 2 and kr.formula(1) == kr.formula(8) == 1 and math.isclose(kr.formula(.8), 1.25)
    assert math.isclose(kr.datasheet_ridge(), 283.2, abs_tol=.1)
    pts = [(x, kr.formula(x / 220)) for x in (32, 64, 128, 256, 512, 1024, 2048)]
    assert abs(kr.fit_ridge(pts) / 220 - 1) < .02
    cells = kr.cells("main")
    assert len(cells) == len(set(cells)) == 30 and {x[0] for x in cells} == {64}


def test_dg_arms_and_factor_budget():
    from experiments import gate2k_dg as kd
    budgets = set()
    for name in kd.FACTOR:
        arm, rule = kd.dg_arm(name)
        _, a, key, bos = name.split(":")
        assert arm.alloc == ("uniform" if a == "uni" else "geo") and arm.keys == key and arm.bos == arm.fold == (bos == "bos")
        budgets.add(rule(720, 5))
    assert len(budgets) == 1 and len(set(kd.FACTOR)) == 8
    assert kd.dg_arm("fac:uni:bf16:nobos:em2budget")[1](720, 5) == 62 and kd.dg_arm("fac:uni:bf16:nobos")[1](720, 5) == 67
    assert kd.dg_arm("b64:raw")[0].beta == 0 and kd.dg_arm("b64:geo")[0].beta == .5 and kd.dg_arm("b64:geo")[1](720, 5) == 64
    assert kd.dg_arm("geo@95:stale")[0].refresh_r == 0 and kd.dg_arm("geo@95")[0].refresh_r == 4


# ------------------------------------------------------------------------------------------------ report
def test_confidence_split_separates_shift_from_spread():
    import numpy as np
    from experiments import gate2k_report as rp
    g = np.random.default_rng(0)

    def items(shift, sd):
        out = []
        for _ in range(20):
            L = g.uniform(2., 5., 400)
            out.append(dict(arm=np.zeros(400), lodds_d=L, lodds_s=L + shift + sd * g.standard_normal(400)))
        return out
    a, b = rp.confidence_split(items(-1., 0.), 0), rp.confidence_split(items(0., 1.5), 0)
    assert abs(a["var_part"]["mean"]) < .05 * abs(a["total"]["mean"]) and a["total"]["hi"] < 0
    assert b["var_part"]["mean"] < 0 and b["var_part"]["mean"] / b["total"]["mean"] > .8


def test_bootstrap_and_rank_correlation():
    import numpy as np
    from experiments import gate2k_report as rp
    x = np.random.default_rng(1).normal(1., 1., 200)
    r = rp.boot_mean(x)
    assert r["lo"] < x.mean() < r["hi"] and abs((r["hi"] - r["lo"]) / (2 * 1.96 * x.std() / 200 ** .5) - 1) < .1
    a = np.array([1., 2., 2., 3., 5.])
    assert rp.spearman(a, a ** 3) == pytest.approx(1) and rp.spearman(a, -a) == pytest.approx(-1)
    m = rp.boot_task_mean([0., 0., 0., 1.], ["a", "a", "a", "b"])
    assert m["mean"] == .5 and rp.clean({"x": float("nan"), "y": np.float32(2)}) == {"x": None, "y": 2.0}


@pytest.mark.parametrize("ridge,noise,verdict", [(220, .03, "KEEP"), (220, .6, "KILL")])
def test_roofline_verdict_follows_the_data(tmp_path, monkeypatch, ridge, noise, verdict):
    import numpy as np
    from experiments import gate2k_report as rp
    g = np.random.default_rng(2)
    monkeypatch.setattr(rp.c, "S1", tmp_path)
    rows = [dict(part="main", kv_heads=kv, G=G, b=b, Gb=G * b, D=D, L=L, speedup=kr.formula(G * b / ridge) * math.exp(noise * g.standard_normal()), min_mhz=1755)
            for kv, G, b, D, L in kr.cells("main")]
    rp.table(tmp_path / "roofline_main.csv", rows)
    out = rp.c1()
    assert out["verdict"] == verdict
    if verdict == "KEEP":
        assert abs(out["ridge_fitted"] / ridge - 1) < .1 and .8 < out["knee_measured"] / out["knee_formula"] < 1.25


def test_replay_verdict_reads_wrong_accepts_as_any_accepted_flip(tmp_path, monkeypatch):
    import json
    import numpy as np
    from experiments import gate2k_report as rp
    monkeypatch.setattr(rp.c, "S1", tmp_path)
    monkeypatch.setattr(rp.c, "PRIVATE", tmp_path / "private")
    d = tmp_path / "private/replay_c2/sdar"
    d.mkdir(parents=True)
    n, arms = 40, ["allkept_fa4", "geo_fp8@95"]
    for i in range(3):
        z = {k: np.zeros(2 * n) for k in ("dz_inf", "dz_half", "dz_var", "r_y", "H_d", "H_s", "margin_d", "margin_s", "conf_d", "conf_s")}
        z.update(lodds_d=np.full(2 * n, 3.), lodds_s=np.full(2 * n, 3.), arm=np.repeat([0, 1], n), flip=np.zeros(2 * n), acc_d=np.ones(2 * n), acc_s=np.ones(2 * n))
        z["flip"][n:n + 4] = 1                                                # accepted by both passes, different token
        z["acc_s"][n + 10:n + 20] = 0
        steps = [dict(arm=a, rmax=.2, rmax_head_mean=.1) for a in arms]
        np.savez(d / f"item{i}.npz", **z, steps=np.array(json.dumps(steps)), arms=np.array(json.dumps(arms)))
    assert rp.c2()["verdict"] == "NOT RUN"                                    # DiffusionGemma is missing, so no verdict
    import csv
    r = {x["arm"]: x for x in csv.DictReader((tmp_path / "c2_multibudget_replay.csv").open())}["geo_fp8@95"]
    assert float(r["wrong_accept"]) == pytest.approx(.1) and float(r["false_reject"]) == pytest.approx(.25)


def test_frozen_input_check_stops_on_new_code_changes_only(monkeypatch):
    """Edits pending before this gate pass; a new edit to frozen code stops; a new supervisor document edit is recorded."""
    from experiments import gate3_common as g3
    assert g3.assert_read_only is c.assert_read_only
    base = c.read(c.BASELINE)
    state = lambda *extra: (lambda: dict(paths_checked=1, changed=sorted(base["changed"] + [f"M {x}" for x in extra]),
                                         numstat=sorted(base["numstat"] + [f"1\t0\t{x}" for x in extra])))
    monkeypatch.setattr(c, "read_only_state", state())
    assert not c.assert_read_only()["documents_edited_by_others"]
    monkeypatch.setattr(c, "read_only_state", state("Global_Supervisor/DECISION_LOG_2.md"))
    assert c.assert_read_only()["documents_edited_by_others"]
    for path in ("experiments/gate1_13_kernels.py", "results/gate2j_x/summary.md"):
        monkeypatch.setattr(c, "read_only_state", state(path))
        with pytest.raises(AssertionError):
            c.assert_read_only()


def test_code_curve_pairs_each_arm_on_its_own_items(tmp_path, monkeypatch):
    """The all-kept control ran on fewer items; it must not shrink the other arms' item set."""
    import json
    from experiments import gate2k_report as rp
    monkeypatch.setattr(rp.c, "REPO", tmp_path)
    monkeypatch.setattr(rp.c, "S3", tmp_path / "s3")
    ref = tmp_path / "results/gate2j_fusion_opt_confirm_20261222/stage2_confirm/attempt001/sdar_lbv1_unseen"
    rec = lambda i, sc: dict(idx=i, task=("lcc", "repobench-p")[i % 2], score=sc, C=1, T=2, N=3, fa4_tile64_skip=.9)
    for d, n, sc in ((ref / "native_dense", 12, 50.), (ref / "allkept_fa4", 4, 50.), (ref / "a4b_c2_r4", 12, 40.),
                     (tmp_path / "s3/code/sdar/a4b_c2_r4_90", 8, 45.), (tmp_path / "s3/code/sdar/a4b_c2_r4_85", 8, 50.)):
        d.mkdir(parents=True)
        (d / "records.jsonl").write_text("".join(json.dumps(rec(i, sc)) + "\n" for i in range(n)))
    rows = {(r["arm"], r["task"]): r for r in rp.c5a()["rows"]}
    assert rows["locked@85", "both"]["items"] == rows["dense", "both"]["items"] == 8 and rows["allkept_fa4", "both"]["items"] == 4
    assert rows["locked@90", "both"]["minus_dense"] == -5 and rows["locked@85", "both"]["minus_locked95"] == 10
