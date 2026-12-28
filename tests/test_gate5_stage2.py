"""Gate 5 Stage 2 (D-112) CPU checks: prompts, arms and budgets, read counts, resuming, guards and scorers."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402
import random  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate5_stage2_common as c  # noqa: E402
from experiments import gate5_stage2_cohorts as co  # noqa: E402

needs_cohorts = pytest.mark.skipif(not c.MANIFEST.exists() or not c.RENDERED.exists(), reason="private cohorts are not on this host")
LONG = [p for p, s in c.PANELS.items() if s["track"] == 1]


# ================================================================================================ panels and arms
def test_panel_order_and_sizes():
    want = [("S1", "sdar", 130, 14), ("S2", "sdar", 3750, 11), ("S3", "sdar", 500, 8), ("L1", "llada", 130, 14), ("L2", "llada", 130, 14),
            ("L3", "llada", 175, 8), ("L4", "llada", 3750, 11), ("L5", "llada", 500, 8)]
    assert [(s["label"], s["model"], s["n"], len(s["arms"])) for s in c.PANELS.values()] == want
    assert [s["order"] for s in c.PANELS.values()] == list(range(1, 9))
    assert c.PANELS["llada_ruler128k"]["slots"] == 4 and all(s["slots"] == 8 for p, s in c.PANELS.items() if p != "llada_ruler128k")


def test_arm_lists_are_the_ones_of_the_handoff():
    long6 = ["sota:mage@paper_k1024_d2", "sota:sparse_d@paper_r30", "sota:step_dllm@paper_d4", "sota:flashblock@tau2", "sota:risa@paper_def", "sota:blasst@paper_cal70"]
    short6 = ["sota:mage@paper_k512_d2", "sota:sparse_d@paper_short", "sota:step_dllm@paper_short", "sota:flashblock@tau2", "sota:risa@paper_def", "sota:blasst@paper_cal50"]
    track1 = ["native_dense", "allkept_fa4", "a4b:c2:r4@85", "a4b:c2:r4@90", "a4b:c2:r4@95"] + long6
    assert list(c.RULER_ARMS) == track1 + ["sota:sparse_d@nom95", "sota:step_dllm@nom95", "sota:blasst@cal95"]
    assert list(c.LBV1_ARMS) == track1 and list(c.SHORT_ARMS) == ["native_dense", "a4b:c2:r4@50"] + short6
    names = [c.slug(a) for a in {*c.RULER_ARMS, *c.SHORT_ARMS}]
    assert len(set(names)) == len(names)


def test_no_out_of_scope_panel():
    text = json.dumps({p: s["cohort"] for p, s in c.PANELS.items()}).lower()
    assert not any(x in text for x in ("aime", "graphwalks", "longbench_v2", "humaneval")) and not any(s["kind"] == "lcb" and s["model"] == "sdar" for s in c.PANELS.values())


@pytest.mark.parametrize("model", ["sdar", "llada"])
@pytest.mark.parametrize("name", sorted({*c.RULER_ARMS, *c.SHORT_ARMS}))
def test_arm_is_the_frozen_one(name, model):
    from experiments import gate5_stage1a_engine as en
    from experiments import gate5_stage1a_sota as sota
    from experiments import gate5_stage2_arms as ar
    k_min = 1536 if name in c.RULER_ARMS and not name.endswith("@50") else 0
    arm = ar.build(name, model, k_min)
    assert arm.name == name
    if name.startswith("sota:"):
        ref = sota.build(name, model)
        assert isinstance(arm, type(ref)) and {k: v for k, v in arm.__dict__.items()} == ref.__dict__
        assert type(arm).row in (type(ref).row,) and type(arm).graphs is type(ref).graphs and type(arm).variant is type(ref).variant
    elif name == "native_dense":
        assert isinstance(arm, en.Dense) and arm.row(0, None) == (ar.DENSE, 0, ())
    else:
        ref = en.Stable("a4b:c2:r4", skip=0. if name == "allkept_fa4" else int(name[-2:]) / 100, k_min=0 if name == "allkept_fa4" else k_min)
        assert (arm.spec, arm.skip, arm.k_min) == (ref.spec, ref.skip, ref.k_min) and type(arm).row is en.Stable.row and type(arm).budget is en.Stable.budget


def test_sota_settings():
    from experiments import gate5_stage2_arms as ar
    d = {n: ar.describe(ar.build(n, "sdar", 0)) for n in (*c.SOTA_LONG, *c.SOTA_SHORT, *c.SOTA_MATCHED)}
    assert (d["sota:mage@paper_k1024_d2"]["k"], d["sota:mage@paper_k512_d2"]["k"], d["sota:mage@paper_k512_d2"]["dense_layers"]) == (1024, 512, [0, 1])
    assert (d["sota:sparse_d@paper_r30"]["rho"], d["sota:sparse_d@paper_r30"]["block"]) == (.3, 128) and (d["sota:sparse_d@paper_short"]["rho"], d["sota:sparse_d@paper_short"]["block"]) == (.5, 32)
    assert d["sota:sparse_d@nom95"]["rho"] == pytest.approx(.05) and d["sota:step_dllm@nom95"]["rho"] == .95
    assert (d["sota:step_dllm@paper_d4"]["rho"], d["sota:step_dllm@paper_d4"]["delta"]) == (.9, 4) and d["sota:step_dllm@paper_short"]["rho"] == .5
    assert d["sota:flashblock@tau2"]["tau"] == 2 and (d["sota:risa@paper_def"]["cap_pages"], d["sota:risa@paper_def"]["cold_pages"]) == (512, 128)
    assert d["sota:blasst@paper_cal50"]["c"] < d["sota:blasst@paper_cal70"]["c"] < d["sota:blasst@cal95"]["c"]


# ================================================================================================ budgets
@pytest.mark.parametrize("length,skip,k_min,keep", [(32768, .95, 1536, .05), (32768, .85, 1536, .15), (8192, .95, 1536, .1875), (8192, .85, 1536, .1875),
                                                    (8192, .5, 0, .5), (2048, .95, 1536, .75), (1024, .85, 1536, 1.), (1024, .5, 0, .5), (131072, .9, 1536, .1)])
def test_option_a_floor(length, skip, k_min, keep):
    from experiments import gate5_stage2_arms as ar
    arm = ar.CountedStable("x", skip, k_min)
    start, tiles = length - 32, -(-length // 64)
    m0 = start // 64
    want = min(m0, max(1, int(np.ceil(tiles * keep - 1e-9)) - (tiles - m0)))
    assert arm.budget(SimpleNamespace(start=start)) == want


def test_tracks_use_different_floors():
    assert c.K_MIN == {1: 1536, 2: 0} and {c.PANELS[p]["track"] for p in LONG} == {1}
    assert {s["track"] for s in c.PANELS.values() if s["kind"] in ("math", "lcb")} == {2}
    from experiments import gate5_stage2_arms as ar
    r = SimpleNamespace(start=4064)
    assert ar.build("a4b:c2:r4@95", "sdar", 1536).budget(r) == 23 and ar.build("a4b:c2:r4@95", "sdar", 0).budget(r) == 3


@pytest.mark.parametrize("start", [64, 96, 1024, 4064, 32736])
def test_allkept_keeps_every_tile(start):
    from experiments import gate5_stage1a_backbone as bb
    from experiments import gate5_stage2_arms as ar
    b = ar.build("allkept_fa4", "llada", 1536).budget(SimpleNamespace(start=start))
    assert b == start // 64 and bb.head_cap(b, start // 64) == start // 64


# ================================================================================================ read counts
def naive_reads(bits, length, slots, heads=4):
    out = np.zeros((slots, 2), int)
    groups, tiles, _ = bits.shape
    for g in range(groups):
        for h in range(heads):
            for t in range(tiles):
                a, b = (int(bits[g, t, 2 * h + i]) & (2 ** 64 - 1) for i in (0, 1))
                got = [p for p in range(64) if (a | b) >> p & 1 and 64 * t + p < length[g]]
                out[g // (groups // slots)] += len(got), bool(got)
    return out


def test_mask_reads_against_a_plain_loop():
    import torch
    from experiments import gate5_stage2_arms as ar
    gen = torch.Generator().manual_seed(1)
    bits = torch.randint(-2 ** 63, 2 ** 63 - 1, (4, 6, 8), generator=gen)
    bits[torch.rand(bits.shape, generator=gen) < .4] = 0
    bits[0, 0] = -1
    length = torch.tensor([32, 32, 352, 352])
    assert (ar.mask_reads(bits, length, 2).numpy() == naive_reads(bits, length.tolist(), 2)).all()


def test_popcount():
    import torch
    from experiments import gate5_stage2_arms as ar
    x = [0, -1, 1, -2 ** 63, 2 ** 63 - 1, 0x5555555555555555, -6148914691236517206, (1 << 32) - 1]
    assert ar.popcount(torch.tensor(x)).tolist() == [bin(v & (2 ** 64 - 1)).count("1") for v in x]


class FakeEngine:
    """The parts of the engine that an arm looks at when it counts."""

    def __init__(self, arm, prompt, layers=36, heads=32):
        from experiments.gate5_stage1a_engine import Live, Request
        self.stack, self.table, self.ran = SimpleNamespace(L=layers, NH=heads, NKV=heads // 4), np.zeros((1, 12), np.int64), [0]
        self.req = Request("x", [1] * prompt, 128)
        self.live, self.arm = [Live(self.req, True)], arm
        arm.e = self
        arm.st = self.stack

    def key_copy(self, i, r):
        pass

    def steps(self, calls, changed=32):
        from experiments.gate5_stage1a_backbone import row_block
        r = self.live[0]
        for block, n in enumerate(calls, 1):
            for call in range(1, n + 1):
                r.block, r.call, r.changed = block, call, changed if call > 1 else 32
                flags, budget, extra = self.arm.row(0, r)
                row = row_block(0, r.start, flags=flags, budget=budget, heads=self.stack.NH)
                row[9:9 + len(extra)] = extra
                self.table[0] = row
                self.arm.after_pass((1, False, True))
            r.start += 32
        return dict(zip(c.TALLY, self.req.log))


def test_counts_of_the_first_ruler_item():
    """30,833 prompt tokens and one block, as recorded per item by Gates 2A-2 (dense, 3 steps), 2I (Stable-dLLM, 4 steps) and 2S-1."""
    from experiments import gate5_stage2_arms as ar
    dense = FakeEngine(ar.build("native_dense", "sdar", 1536), 30833).steps([3])
    assert dense["tiles"] == dense["kept_tiles"] == 1665792 and dense["dense_steps"] == 3 and c.eff_kv("control", dense) == 1
    stable = FakeEngine(ar.build("a4b:c2:r4@95", "sdar", 0), 30833).steps([4])
    assert (stable["tiles"], stable["kept_tiles"], stable["refresh_tiles"]) == (2221056, 115200, 554112)
    assert c.eff_kv("stable", stable) == pytest.approx(0.11423755186721991) and (stable["select_steps"], stable["sparse_steps"]) == (1, 3)
    mage = ar.build("sota:mage@paper_k1024_d2", "sdar", 1536)
    e = FakeEngine(mage, 30833)
    mage.now, mage.collect = {0: (34 * 32 * (1024 + 32), 0)}, lambda variant: None
    got = e.steps([3])
    assert got["rows"] == 106610688 and got["k_rows"] == got["v_rows"] == 41783296
    assert c.eff_kv("sota", got) == pytest.approx(0.39192408175810667)


def test_counts_of_later_blocks():
    from experiments import gate5_stage2_arms as ar
    t = FakeEngine(ar.build("a4b:c2:r4@50", "sdar", 0), 640).steps([5, 6])
    assert (t["dense_steps"], t["select_steps"], t["sparse_steps"]) == (1, 4, 6)        # block 1: steps 1 and 5; block 2: dense, then 2 and 6
    f = FakeEngine(ar.build("sota:flashblock@tau2", "sdar", 0), 640).steps([4], changed=1)
    assert (f["dense_steps"], f["sparse_steps"]) == (1, 3) and f["k_rows"] == 36 * 32 * (672 + 3 * 32) and f["kept_tiles"] == 36 * 32 * (11 + 3)
    f = FakeEngine(ar.build("sota:flashblock@tau2", "sdar", 0), 640).steps([4], changed=2)
    assert f["dense_steps"] == 4
    kept = FakeEngine(ar.build("allkept_fa4", "sdar", 1536), 1000).steps([4, 4])
    assert kept["kept_tiles"] == kept["tiles"] and kept["k_rows"] == kept["rows"]


def test_risa_seed_then_plan():
    from experiments import gate5_stage2_arms as ar
    import torch
    arm = ar.build("sota:risa@paper_def", "llada", 0)
    arm.seed, arm.now, arm.made, arm.st = {}, {}, {}, SimpleNamespace(L=2)
    seed, plan = torch.zeros(4, 1056, dtype=torch.bool), torch.zeros(4, 1056, dtype=torch.bool)
    seed[:, :640], plan[:, 1024:] = True, True
    frozen, ar.Risa.set_mask = ar.Risa.set_mask, lambda self, l, i, mask: None
    try:
        for l in range(2):
            arm.set_mask(l, 3, seed)
            arm.set_mask(l, 3, plan)
    finally:
        ar.Risa.set_mask = frozen
    arm.collect(None)
    assert arm.seed[3].tolist() == [2 * 16 * 640, 2 * 16 * 10] and arm.now[3].tolist() == [2 * 16 * 32, 2 * 16 * 1] and arm.made == {}


# ================================================================================================ cohorts
@needs_cohorts
def test_manifest_counts():
    m = c.read(c.MANIFEST)["cohorts"]
    assert {x: {k: v["items"] for k, v in r["models"].items()} for x, r in m.items()} == {
        "ruler32k": dict(sdar=130, llada=130), "ruler128k_official130": dict(llada=130, dg=130), "longbench_v1": dict(sdar=3750, llada=3750),
        "math500": dict(sdar=500, llada=500), "lcb_v6": dict(llada=175)}
    dup = m["ruler128k_official130"]["duplicate_check"]
    assert dup["overlap_with_orig65"] == dup["overlap_with_earlier_sets"] == dup["overlap_with_hashes_in_the_sealed_inventory"] == 0 and dup["earlier_sets_checked"] > 100


@needs_cohorts
def test_ruler128k_parts():
    rows, dg = co.load("ruler128k_official130", "llada"), co.load("ruler128k_official130", "dg")
    assert [r["split_part"] for r in rows] == ["orig65"] * 65 + ["topup65"] * 65 and [r["id"] for r in rows] == [r["id"] for r in dg]
    assert set(Counter((r["task"], r["split_part"]) for r in rows).values()) == {5} and len({r["prompt_sha256"] for r in rows}) == 130
    assert all(len(r["ids"]) + r["budget"] <= 131072 for r in rows) and set(co.gold("ruler128k_official130")) == {r["id"] for r in rows}


@needs_cohorts
@pytest.mark.parametrize("model", ["sdar", "llada"])
def test_longbench_format_and_caps(model):
    d = co.data()
    caps, rows, tok = d.lb_config()[1], co.load("longbench_v1", model), co.tokenizer(model)
    assert dict(Counter(r["task"] for r in rows)) == d.TASKS and all(r["budget"] == int(caps[r["task"]]) for r in rows)
    assert all(len(r["ids"]) + r["budget"] <= c.WINDOW[model] for r in rows)
    head = d.chat(tok, model, d.user("@"), True)
    first, last = head[:3], head[-3:]
    for r in rows[::7]:
        chat = r["ids"][:3] == first and r["ids"][-3:] == last
        assert chat == (model == "sdar" or r["task"] not in ("trec", "triviaqa", "samsum", "lcc", "repobench-p")), r["task"]


@needs_cohorts
def test_short_cohorts():
    for model, cap in (("sdar", 4096), ("llada", 8192)):
        rows = co.load("math500", model)
        assert {r["budget"] for r in rows} == {cap} and Counter(r["task"] for r in rows) == {"level1": 43, "level2": 90, "level3": 105, "level4": 128, "level5": 134}
    rows = co.load("lcb_v6", "llada")
    assert {r["budget"] for r in rows} == {8192} and Counter(r["task"] for r in rows) == dict(easy=43, medium=52, hard=80)


@needs_cohorts
def test_private_files_are_private():
    assert (c.PRIVATE.stat().st_mode & 0o777) == 0o700 and all((p.stat().st_mode & 0o077) == 0 for p in c.RENDERED.iterdir())
    assert subprocess.run(["git", "check-ignore", "-q", str(c.RENDERED / "x.json")], cwd=REPO).returncode == 0


# ================================================================================================ guards
@pytest.mark.parametrize("name", ["aime26", "AIME-24", "ruler4k_unseen", "ruler_4k_20261215", "gw45k_parents", "graphwalks_90k", "longbench_v2", "longbenchv2_503", "humaneval"])
def test_sealed_guard(name):
    with pytest.raises(SystemExit):
        c.sealed_guard(name)


def test_guard_lets_the_official_panels_pass():
    assert c.sealed_guard(*c.PANELS, *(s["cohort"] for s in c.PANELS.values()))


@pytest.mark.parametrize("path,stops", [("results/x/private/aime26.jsonl", True), ("results/y/45k_parents.json", True), ("results/z/ruler4k_unseen.json", True), ("results/w/math500.jsonl", False)])
def test_tripwire_stops_the_open(path, stops, tmp_path):
    f = tmp_path / path
    f.parent.mkdir(parents=True)
    f.write_text("{}")
    code = f"from experiments import gate5_stage2_common as c; c.tripwire(); print(open({str(f)!r}).read())"
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    assert (r.returncode != 0) == stops and ("tripwire" in r.stderr) == stops


def test_only_the_reports_own_audit_file_is_exempt():
    assert c.own_audit(c.FINAL / "sealed_reserve_audit.json") and not c.own_audit(c.FINAL / "aime26.json")
    assert not c.own_audit(c.STUDY / "sealed_reserve_audit.json") and not c.own_audit(c.FINAL.parent / "x/sealed_reserve_audit.json")


# ================================================================================================ running and resuming
def test_atomic_write_and_cut_line(tmp_path):
    p = tmp_path / "a/b.jsonl"
    c.write_atomic(p, '{"idx": 0}\n{"idx": 1}\n', 0o600)
    assert (p.stat().st_mode & 0o777) == 0o600 and [x.name for x in p.parent.iterdir()] == ["b.jsonl"]
    with p.open("a") as f:
        f.write('{"idx": 2, "tok')
    assert [r["idx"] for r in c.read_jsonl(p)] == [0, 1]
    p.write_text('{"idx": 0}\n{"id\n{"idx": 1}\n')
    with pytest.raises(ValueError):
        c.read_jsonl(p)


def test_groups_and_buckets():
    from experiments import gate5_stage2_runner as rn
    gen = random.Random(3)
    rows = [dict(idx=i, ids=[0] * gen.randint(10, 60000), budget=gen.choice((32, 64, 512)), task="t") for i in range(203)]
    b = rn.buckets(rows, (32768, 131072))
    assert sorted(r["idx"] for _, part in b for r in part) == list(range(203)) and b[0][0] <= 32768 < b[1][0] and b[1][0] % 32 == 0
    assert all(len(r["ids"]) + r["budget"] <= cap for cap, part in b for r in part)
    g = rn.groups(rows, 8)
    assert sorted(r["idx"] for x in g for r in x) == list(range(203)) and max(map(len, g)) == 8 and g == rn.groups(rows, 8)
    assert sum(len({r["budget"] for r in x}) > 1 for x in g) <= 2
    with pytest.raises(AssertionError):
        rn.buckets([dict(idx=0, ids=[0] * 200000, budget=1)], (131072,))


def test_log_resumes(tmp_path, monkeypatch):
    from experiments import gate5_stage2_runner as rn
    monkeypatch.setattr(c, "PRIVATE_OUT", tmp_path / "private/out")
    tok = SimpleNamespace(decode=lambda t, skip_special_tokens: "" if t == [9] else "text")
    spec = dict(c.PANELS["sdar_longbench_v1"], n=40)
    log = rn.Log("p", tok, spec)
    log.arm = "native_dense"
    for i in range(30):
        log.add(SimpleNamespace(key=("p", i), tokens=[9] if i < 2 else [1], calls=[2], finished=True, log=[1]), .1)
    with pytest.raises(rn.Stop):
        log.guard()
    log.ran("native_dense", dict(seconds=1., prefill_seconds=.5, passes=3), 64)
    log.close()
    again = rn.Log("p", tok, spec)
    assert rn.done_items("p", "native_dense") == set(range(30)) and again.dense == [30, 2] and again.state["native_dense"]["passes"] == 3
    assert rn.done_items("p", "allkept_fa4") == set()
    f = rn.partial("p", "native_dense")
    with f.open("a") as g:
        g.write('{"idx": 30, "tok')                         # the process died while it wrote this line
    again = rn.Log("p", tok, spec)
    again.arm = "native_dense"
    again.add(SimpleNamespace(key=("p", 30), tokens=[1], calls=[2], finished=True, log=[1]), .1)
    again.close()
    assert [r["idx"] for r in c.read_jsonl(f)] == list(range(31)) and f.read_text().count("\n") == 31


def test_weighted_bootstrap():
    from experiments import gate2a2_common as a2
    from experiments import gate5_stage2_report as rp
    gen = np.random.default_rng(5)
    a, b, tasks = gen.integers(0, 2, 120) * 100., gen.integers(0, 2, 120) * 100., [f"t{i % 4}" for i in range(120)]
    ours, frozen = rp.bootstrap(a, b, tasks, equal=True), a2.stratified_bootstrap(a, b, tasks, 10000, c.BOOT_SEED)
    assert all(ours[k] == pytest.approx(frozen[k]) for k in ("delta_pp", "ci_lo", "ci_hi"))
    assert frozen["p_two_sided"] - 1e-9 <= ours["p_two_sided"] < frozen["p_two_sided"] + .05   # resampled differences of exactly 0 count on both sides
    tasks = ["small"] * 20 + ["big"] * 100
    assert rp.bootstrap(a, b, tasks, equal=False)["delta_pp"] == pytest.approx((a - b).mean())
    assert rp.bootstrap(a, b, tasks, equal=True)["delta_pp"] == pytest.approx(((a - b)[:20].mean() + (a - b)[20:].mean()) / 2)
    assert rp.bootstrap(a, a, tasks, equal=True)["p_two_sided"] == 1


def test_flags():
    from experiments import gate5_stage2_report as rp
    row = lambda s, kv: dict(score=s, eff_kv_per_canvas=kv)
    clean = {"native_dense": row(80, 5), "a4b:c2:r4@95": row(79, 1), "sota:x": row(78, 1.5)}
    assert rp.flags(clean) == []
    assert len(rp.flags({**clean, "sota:x": row(79.5, .9)})) == 2 and len(rp.flags({**clean, "a4b:c2:r4@95": row(77.5, .5), "sota:x": row(70, 1)})) == 1


# ================================================================================================ scoring
def record(**kw):
    log = dict(zip(c.TALLY, (100, 40, 6400, 2000, 1000, 60, 1, 1, 2)))
    return dict(dict(idx=3, tokens=[1, 2, 3], calls=[4], finished=True, log=[log[k] for k in c.TALLY], wall=.5), **kw)


def test_public_record():
    from experiments import gate5_stage2_score as sc
    row = dict(idx=3, task="trec", split_part="full", ids=[1] * 50)
    r = sc.public_record(row, record(), 50., False, "a4b:c2:r4@95")
    assert tuple(r) == c.PUBLIC_FIELDS and r["eff_kv_per_call"] == pytest.approx(.55) and r["eff_kv_per_canvas"] == pytest.approx(2.2) and r["realized_skip"] == .6
    assert sc.public_record(row, record(), 50., False, "sota:mage@paper_k1024_d2")["eff_kv_per_call"] == pytest.approx(1500 / 6400, abs=1e-6)
    assert sc.public_record(row, record(), 50., False, "allkept_fa4")["eff_kv_per_call"] == 1
    assert all(isinstance(v, (int, float, bool)) for k, v in r.items() if k not in ("task", "split_part"))
    with pytest.raises(AssertionError):
        sc.public_record(row, record(calls=[5]), 50., False, "native_dense")


def test_scores_of_known_answers():
    from experiments import gate5_stage2_score as sc
    j = lambda *a: sc.judge(a)[:2]
    assert j("ruler", "sdar", "vt", "the values are AB and CD", dict(task_base="variable_tracking", outputs=["AB", "CD"])) == (100., False)
    assert j("ruler", "sdar", "qa_1", " ", dict(task_base="qa", outputs=["x"])) == (0., True)
    assert j("longbench", "llada", "trec", "Food\nQuestion: more", dict(answers=["Food"], all_classes=["Food", "Date"])) == (100., False)
    assert j("longbench", "sdar", "hotpotqa", "red fox", dict(answers=["the red fox"], all_classes=None)) == (100., False)
    assert j("math", "sdar", "level1", "so \\boxed{\\frac{2}{4}}", dict(answer="\\frac{1}{2}")) == (100., False)
    assert j("math", "llada", "level1", "so \\boxed{3}", dict(answer="4")) == (0., False)


def test_smoke_math_longbench_extraction():
    from experiments import gate5_stage0_score as s0
    c.bind_study()
    for f in (s0.smoke_math, s0.smoke_longbench, s0.smoke_extract):
        r = f()
        assert r["cases"] == r["passed"], (f.__name__, r["wrong"])


def test_smoke_livecodebench_sandbox():
    from experiments import gate5_stage0_score as s0
    c.bind_study()
    r = s0.smoke_lcb()
    assert r["cases"] == r["passed"], r["wrong"]


def test_study_paths_stay_bound():
    from experiments import gate2k_common as k
    from experiments import gate5_stage1a_common as s1a
    from experiments import gate5_stage2_score as sc  # noqa: F401
    co.data()
    assert k.STUDY == s1a.STUDY == c.STUDY and k.SOFT_CUTOFF_HOURS == 10.5 and k.PROTOCOL == c.PROTOCOL
