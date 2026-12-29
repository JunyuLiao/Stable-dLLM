"""Gate 5 Stage 2, Lease 3 (D-117) CPU checks: truncation, arms and budgets, resuming, scorers, guards and the sealed-data audit."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402

import pytest  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate5_stage2_lease3_common as c  # noqa: E402
from experiments import gate5_stage2_lease3_cohorts as co  # noqa: E402
from experiments import gate5_stage2_lease3_dg as dg  # noqa: E402
from experiments import gate5_stage2_lease3_score as sc  # noqa: E402

needs_cohorts = pytest.mark.skipif(not c.MANIFEST.exists() or not c.RENDERED.exists(), reason="private cohorts are not on this host")
FULL_LONG = ("native_dense", "allkept_fa4", "a2:carry:r4@95", "a2:carry:r4@90", "a2:carry:r4@85")
PUBLISHED_LONG = ("sota:mage@paper_k1024_d5", "sota:sparse_d@paper_r30", "sota:step_dllm@paper_d4", "sota:flashblock@tau2", "sota:risa@paper_def", "sota:blasst@paper_cal70",
                  "sota:sparse_d@nom95", "sota:step_dllm@nom95", "sota:blasst@cal95")
PUBLISHED_SHORT = ("sota:mage@paper_k512_d5", "sota:sparse_d@paper_short", "sota:step_dllm@paper_short", "sota:flashblock@tau2", "sota:risa@paper_def", "sota:blasst@paper_cal50")


# ================================================================================================ panels and arms
def test_arm_matrix_is_the_one_of_the_work_order():
    assert list(c.PANELS) == ["dg_ruler32k", "dg_ruler128k", "dg_lcb_v6"] and [s["n"] for s in c.PANELS.values()] == [130, 130, 175]
    for p in ("dg_ruler32k", "dg_ruler128k"):
        assert c.PANELS[p]["arms"] == dict(FULL=FULL_LONG, PIECEWISE=PUBLISHED_LONG)
    assert c.PANELS["dg_lcb_v6"]["arms"] == dict(FULL=("native_dense", "a2:carry:r4@50", "a2:carry:r4@75"), PIECEWISE=PUBLISHED_SHORT)
    names = {a for p in c.PANELS for a in c.arms_of(p)}
    assert len({c.slug(a) for a in names}) == len(names)
    assert sum(len(c.arms_of(p)) for p in c.PANELS) == 37


def test_engine_names_and_skips():
    assert [c.engine_arm(a) for a in FULL_LONG] == [None, "allkept_fa4"] + ["a2:carry:r4"] * 3
    assert [c.skip_of(a) for a in c.STABLE_LONG + c.STABLE_SHORT] == [.95, .90, .85, .50, .75]
    assert [c.kind_of(a) for a in ("native_dense", "allkept_fa4", "a2:carry:r4@50", "sota:risa@paper_def")] == ["control", "control", "stable", "sota"]
    with pytest.raises(AssertionError):
        c.skip_of("native_dense")


def test_nothing_out_of_scope():
    assert not any(c.markers(x) for p, s in c.PANELS.items() for x in (p, s["cohort"], *c.arms_of(p)))
    for bad in ("aime26", "ruler4k_seed", "gw45k_parents", "longbenchv2", "humaneval"):
        with pytest.raises(SystemExit):
            c.sealed_guard(bad)


@pytest.mark.parametrize("arm", sorted({*PUBLISHED_LONG, *PUBLISHED_SHORT}))
def test_published_arms_are_the_frozen_ones(arm):
    """The method object of every arm has the frozen settings, and BLASST's constants are used without opening their calibration file."""
    from experiments import gate2s2_common as g2
    from experiments import gate2s3_common as g3
    from experiments.gate5_stage2_lease3_protocol import SOTA_SETTINGS
    route = dg.route_of(arm, arm in PUBLISHED_LONG)
    method, text = route.method, SOTA_SETTINGS[arm]
    inner = getattr(method, "inner", method)
    if arm.startswith("sota:mage"):
        assert inner.k_tokens == int(text.split("k_tokens=")[1].split(")")[0]) and tuple(method.dense_layers) == (5,)
    elif arm.startswith("sota:blasst"):
        s = int(arm[-2:]) / 100
        assert inner.c == pytest.approx(g2.BLASST_ALPHA * __import__("math").exp(g2.BLASST_BETA * s), rel=1e-12)
    else:
        for field in text.split("(", 1)[1].rstrip(")").split(", "):
            k, v = field.split("=")
            if k != "page" and hasattr(inner, k):
                assert getattr(inner, k) == pytest.approx(float(v)), field
    assert g3.make_sota_route and set(SOTA_SETTINGS) == {*PUBLISHED_LONG, *PUBLISHED_SHORT}


# ================================================================================================ truncation
@pytest.mark.parametrize("n,limit", [(10, 10), (11, 10), (12, 11), (133608, 130432), (131073, 130527), (5, 10)])
def test_middle_truncation(n, limit):
    ids, out = list(range(n)), c.middle_truncate(list(range(n)), limit)
    assert len(out) == min(n, limit)
    if n > limit:
        assert out[:limit // 2] == ids[:limit // 2] and out[limit // 2:] == ids[n - (limit - limit // 2):]
    else:
        assert out == ids


@pytest.mark.parametrize("budget", [32, 50, 120, 128])
def test_limit_keeps_room_for_the_output_and_two_canvases(budget):
    limit = co.limit_of(budget)
    assert limit == 131072 - budget - 512 and limit + budget <= c.WINDOW
    # even the canvas that vLLM starts ahead of time is a whole one, so no canvas is shortened and the sparse path always runs
    last_start = limit + -(-budget // c.CANVAS) * c.CANVAS
    assert last_start + c.CANVAS <= c.WINDOW


@needs_cohorts
def test_ruler128k_prompts_fit():
    rows, old = co.load("dg_ruler128k"), c.read(co.LEASE1_COHORTS / "ruler128k_official130.dg.json")
    assert max(len(r["ids"]) + r["budget"] for r in rows) <= 131072 and Counter(r["split_part"] for r in rows) == dict(orig65=65, topup65=65)
    assert sum(r["truncated"] for r in rows) == 64 and sum(len(r["ids"]) + r["budget"] > 131072 for r in old) == 60
    for a, b in zip(rows, old):
        assert a["id"] == b["id"] and a["ids"] == c.middle_truncate(b["ids"], 131072 - b["budget"] - 512) and (a["truncated"] or a["ids"] == b["ids"])


@needs_cohorts
def test_cohorts_match_their_sources():
    r32, lcb = co.load("dg_ruler32k"), co.load("dg_lcb_v6")
    assert [r["ids"] for r in r32] == [r["ids"] for r in c.read(co.GATE2S2 / "dg_ruler32k.json")]
    assert [r["id"] for r in r32] == [r["id"] for r in c.read(co.LEASE1_COHORTS / "ruler32k.sdar.json")]
    assert len(lcb) == 175 and all(r["budget"] == 16384 for r in lcb) and Counter(r["difficulty"] for r in lcb) == dict(easy=43, medium=52, hard=80)
    for p in c.PANELS:
        rows, gold = co.load(p), co.gold(p)
        assert [r["idx"] for r in rows] == list(range(c.PANELS[p]["n"])) and {r["id"] for r in rows} == set(gold) and all(r["seed"] == c.SEED for r in rows)


@needs_cohorts
def test_private_files_are_private():
    assert c.PRIVATE.stat().st_mode & 0o777 == 0o700 and c.RENDERED.stat().st_mode & 0o777 == 0o700
    assert all(p.stat().st_mode & 0o077 == 0 for p in c.RENDERED.iterdir())
    text = c.MANIFEST.read_text()
    assert '"ids"' not in text and '"outputs"' not in text


# ================================================================================================ budgets
@pytest.mark.parametrize("length,skip,k_min,keep", [(131072, .95, 1536, .05), (32768, .95, 1536, .05), (16384, .95, 1536, .09375), (8192, .95, 1536, .1875), (8192, .85, 1536, .1875),
                                                    (4096, .85, 1536, .375), (32768, .85, 1536, .15), (2048, .50, 0, .50), (2048, .75, 0, .25), (16640, .75, 0, .25)])
def test_option_a_floor(length, skip, k_min, keep):
    from experiments.gate5_stage1a_dg import step_row
    start, tiles = length - c.CANVAS, -(-length // 64)
    m0 = start // 64
    want = min(m0, max(1, -int(-(tiles * keep - 1e-9) // 1) - (tiles - m0)))
    assert step_row(length, start, skip=skip, k_min=k_min)[5] == c.UNITS * want


def test_the_floor_changes_short_contexts_only():
    from experiments.gate5_stage1a_backbone import tile_budget
    assert c.K_MIN == {1: 1536, 2: 0} and {s["kind"]: s["track"] for s in c.PANELS.values()} == dict(ruler=1, lcb=2)
    at = lambda n, k: tile_budget(n, (n - 256) // 64, .95, k)
    assert at(8192, 1536) > at(8192, 0) and at(32768, 1536) == at(32768, 0) and at(131072, 1536) == at(131072, 0)


@needs_cohorts
def test_no_step_needs_more_ranks_than_the_engine_has():
    from experiments.gate5_stage1a_backbone import head_cap, tile_budget
    most = 0
    for p, s in c.PANELS.items():
        longest = max(len(r["ids"]) + r["budget"] for r in co.load(p))
        for a in c.arms_of(p):
            if c.kind_of(a) == "stable":
                for start in range(min(len(r["ids"]) for r in co.load(p)), longest + 257, 64):
                    m0 = start // 64
                    most = max(most, head_cap(tile_budget(start + 256, m0, c.skip_of(a), c.K_MIN[s["track"]]), m0))
    assert 0 < most <= dg.RANKS


def test_schedule_selects_every_fourth_call():
    from experiments.gate5_stage1a_dg import Schedule
    s = Schedule("a2:carry:r4", .95, 1536)
    kinds = [[s.step(canvas, call, 32768 + 256 * canvas, 32512 + 256 * canvas)[0] for call in range(1, 10)] for canvas in (1, 2, 3)]
    assert [i + 1 for i, k in enumerate(kinds[0]) if k == "refresh"] == [1, 5, 9]
    assert all([i + 1 for i, k in enumerate(x) if k == "refresh"] == [2, 6] for x in kinds[1:])


# ================================================================================================ records and resuming
def test_a_half_written_line_is_dropped(tmp_path):
    p = tmp_path / "arm.jsonl"
    p.write_text('{"idx": 0}\n{"idx": 1}\n{"idx": 2, "tok')
    dg.cut_tail(p)
    assert p.read_text() == '{"idx": 0}\n{"idx": 1}\n'
    dg.cut_tail(p)
    dg.cut_tail(tmp_path / "missing.jsonl")
    assert p.read_text() == '{"idx": 0}\n{"idx": 1}\n'


class FakeTokenizer:
    def decode(self, tokens, skip_special_tokens=False):
        return "" if tokens == [0] else "<channel|>text"


def fake_run(monkeypatch, tmp_path, hours=0., result=None):
    seen = []
    monkeypatch.setattr(c, "PRIVATE", tmp_path)
    monkeypatch.setattr(c, "lease_hours", lambda lease=None: hours)
    monkeypatch.setattr(c, "checkpoint", lambda stop_hours=0: None)

    def run_item(worker, sparse, arm, row, track):
        seen.append(row["idx"])
        return dict(idx=row["idx"], tokens=result or [1, 2])
    monkeypatch.setattr(dg, "run_item", run_item)
    return seen


def test_a_restart_runs_only_what_is_missing(monkeypatch, tmp_path):
    seen, rows = fake_run(monkeypatch, tmp_path), [dict(idx=i) for i in range(6)]
    p = dg.partial("dg_ruler32k", "a2:carry:r4@95")
    p.parent.mkdir(parents=True)
    p.write_text('{"idx": 0, "tokens": [1]}\n{"idx": 3, "tokens": [1]}\n{"idx": 4, "tok')
    assert dg.run_arm(None, None, FakeTokenizer(), "dg_ruler32k", "a2:carry:r4@95", rows, 11.5)
    assert seen == [1, 2, 4, 5] and sorted(sc.merged("dg_ruler32k", "a2:carry:r4@95")) == list(range(6)) and p.stat().st_mode & 0o077 == 0
    assert dg.run_arm(None, None, FakeTokenizer(), "dg_ruler32k", "a2:carry:r4@95", rows, 11.5) and len(seen) == 4


def test_no_arm_starts_after_the_limit(monkeypatch, tmp_path):
    seen = fake_run(monkeypatch, tmp_path, hours=9.9)
    assert not dg.run_arm(None, None, FakeTokenizer(), "dg_lcb_v6", "sota:flashblock@tau2", [dict(idx=0)], 9.8) and not seen
    assert dg.run_arm(None, None, FakeTokenizer(), "dg_lcb_v6", "sota:flashblock@tau2", [dict(idx=0)], 11.5) and seen == [0]
    assert (c.SOFT_CUTOFF_HOURS, c.HARD_CAP_HOURS, c.TARGET_HOURS) == (11.5, 12.5, (8.5, 10.5)) and c.SOFT_CUTOFF_HOURS < c.WATCHDOG_HOURS < c.HARD_CAP_HOURS


@pytest.mark.parametrize("panel,empty,holds", [("dg_lcb_v6", 8, True), ("dg_lcb_v6", 9, False), ("dg_ruler32k", 6, True), ("dg_ruler32k", 7, False)])
def test_empty_dense_answers_are_judged_on_the_whole_arm(monkeypatch, tmp_path, panel, empty, holds):
    monkeypatch.setattr(c, "PRIVATE", tmp_path)
    monkeypatch.setattr(c, "RECEIPTS", tmp_path)
    p, n = dg.partial(panel, "native_dense"), c.PANELS[panel]["n"]
    p.parent.mkdir(parents=True)
    p.write_text("".join(json.dumps(dict(idx=i, tokens=[0] if i < empty else [1], finished=i > 2)) + "\n" for i in range(n)))
    assert dg.dense_empty_check(FakeTokenizer(), panel) is holds
    rec = json.loads((tmp_path / f"dense_empty_check_{panel}.json").read_text())
    assert (rec["empty"], rec["empty_at_token_limit"], rec["empty_but_finished"], rec["passed"]) == (empty, 3, empty - 3, holds)


def test_an_item_that_was_run_twice_is_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(c, "PRIVATE", tmp_path)
    p = sc.partial("dg_ruler32k", "native_dense")
    p.parent.mkdir(parents=True)
    p.write_text('{"idx": 0}\n{"idx": 0}\n')
    with pytest.raises(AssertionError, match="twice"):
        sc.merged("dg_ruler32k", "native_dense")


def test_files_are_replaced_as_a_whole(tmp_path):
    p = tmp_path / "x.jsonl"
    c.write_atomic(p, "old\n", 0o600)
    c.write_atomic(p, "new\n", 0o600)
    assert p.read_text() == "new\n" and [x.name for x in tmp_path.iterdir()] == ["x.jsonl"] and p.stat().st_mode & 0o777 == 0o600


# ================================================================================================ read counts and summaries
def record(kept, tiles=1000, calls=(4, 6), **more):
    return dict(idx=0, tokens=[1] * 30, calls=list(calls), finished=True, wall=1., reads=dict(tiles=tiles, kept=kept, **more))


ROW = dict(idx=0, task="vt", split_part="unseen130", difficulty=None, ids=[5] * 100)


def test_effkv():
    assert sc.eff_kv("control", dict(tiles=10, kept=10)) == 1
    assert sc.eff_kv("stable", dict(tiles=1000, kept=50, refresh_tiles=400)) == pytest.approx(.05 + .25 * .4)
    assert sc.eff_kv("sota", dict(rows=100, k_rows=100, v_rows=30)) == pytest.approx(.65)


def test_public_record_and_summary():
    from experiments.gate2a1_common import forbidden_keys_in
    a = sc.public_record(ROW, record(50, refresh_tiles=400), 100, False, "a2:carry:r4@95")
    assert (a["N"], a["C"], a["N_over_C"], a["realized_skip"], a["eff_kv_per_call"], a["eff_kv_per_canvas"]) == (10, 2, 5, .95, .15, .75) and not a["hit_cap"]
    assert not forbidden_keys_in(a) and all(not isinstance(v, (list, dict)) for v in a.values())
    b = dict(a, task="fwe", score=0., N=2, C=1)
    three = [a, dict(a, score=50.), b]
    assert sc.summary("ruler", three)["score"] == pytest.approx((75 + 0) / 2) and sc.summary("lcb", three)["score"] == pytest.approx(50)
    assert sc.summary("ruler", three)["N_over_C"] == pytest.approx(22 / 5)


# ================================================================================================ scorers
def test_ruler_scorer():
    rows, gold = co.load("dg_ruler32k"), co.gold("dg_ruler32k")
    for r in rows[::10]:
        g = gold[r["id"]]
        assert sc.judge(("ruler", " ".join(map(str, g["outputs"])), g))[0] == 100 and sc.judge(("ruler", "", g))[0] == 0


def test_final_text_of_a_thinking_answer():
    from experiments.gate5_stage1b_methods import final_text
    assert final_text("dg", "thoughts<channel|>answer<turn|>rest", True) == "answer"
    assert final_text("dg", "thoughts without an end", True) == "" and final_text("dg", "plain<turn|>", False) == "plain"


def test_livecodebench_sandbox():
    from experiments import gate5_stage0_score as s0
    got = s0.smoke_lcb()
    c.bind_study()
    assert got["passed"] == got["cases"] == 9, got["wrong"]


@needs_cohorts
def test_livecodebench_judge_on_real_problems():
    gold, rows = co.gold("dg_lcb_v6"), co.load("dg_lcb_v6")
    for text in ("", "no code here", "```python\nprint('certainly wrong')\n```"):
        assert sc.judge(("lcb", text, gold[rows[0]["id"]]))[0] == 0


# ================================================================================================ comparison between the builds and with Gate 2S-2
@needs_cohorts
def test_parity_items_cover_every_difficulty():
    lcb, r32 = co.load("dg_lcb_v6"), co.load("dg_ruler32k")
    a, b = dg.parity_items("dg_lcb_v6", lcb), dg.parity_items("dg_ruler32k", r32)
    assert len({r["idx"] for r in a}) == len({r["idx"] for r in b}) == 10 and Counter(r["difficulty"] for r in a) == dict(easy=4, medium=3, hard=3)
    assert len({r["task"] for r in b}) == 10


def test_gate2s2_scores_are_found():
    old = sc.historical("dg_ruler32k", "native_dense")
    t = sc.by_task(old.values())
    assert len(old) == 130 and sum(t.values()) / 13 == pytest.approx(89.833, abs=.001)
    assert not sc.historical("dg_ruler32k", "a2:carry:r4@95") and len(sc.historical("dg_ruler128k", "sota:mage@paper_k1024_d5")) == 65


@pytest.mark.parametrize("change,stops", [(0., 0), (-20., 1)])
def test_guard_against_gate2s2(monkeypatch, tmp_path, change, stops):
    old = sc.historical("dg_ruler32k", "native_dense")
    now = [dict(idx=i, task=r["task"], split_part="unseen130", difficulty=None, prompt_len=r["prompt_tokens"], score=r["score"] + change, N=r["N"], C=r["C"], T=r["T"], eligible_tiles=10,
                kept_tiles=10, eff_kv_per_call=1., empty=False, hit_cap=False) for i, r in old.items()]
    monkeypatch.setattr(sc, "load_public", lambda panel, arm: now)
    monkeypatch.setattr(sc, "merged", lambda panel, arm: {i: dict(output_sha256=r["output_sha256"]) for i, r in old.items()})
    monkeypatch.setattr(c, "RECEIPTS", tmp_path)
    rec, stop = sc.check("dg_ruler32k", c.CONTROLS)
    assert len(stop) == stops and rec["arms"]["native_dense"]["identical_outputs"] == 130 and rec["arms"]["native_dense"]["difference_pp"] == pytest.approx(change)


# ================================================================================================ sealed-data audit
GOOD = dict(process="p.1", installed=True, checked=7, opened=0, exposed_4k=0, markers=[], status="finished")


def test_sealed_audit_passes_on_clean_records():
    a = c.sealed_audit([GOOD, dict(GOOD, process="q.2")])
    assert a["passed"] is True and a["opened"] == 0 and a["processes"] == 2 and a["files_checked"] == 14


@pytest.mark.parametrize("bad", [dict(opened=1, markers=["aime"]), dict(installed=False), dict(installed=None), dict(exposed_4k=1)])
def test_sealed_audit_fails_on_a_planted_record(bad):
    a = c.sealed_audit([GOOD, dict(GOOD, process="bad.3", **bad)])
    assert a["passed"] is False and a["opened"] == bad.get("opened", 0)
    assert ("bad.3" in str(a["offending"])) == ("opened" in bad)


def test_sealed_audit_fails_without_records():
    assert c.sealed_audit([])["passed"] is False


CHILD = """
import sys
sys.path.insert(0, {repo!r})
from pathlib import Path
from experiments import gate5_stage2_lease3_common as c
c.TRIPWIRES = Path({out!r})
c.tripwire("child")
open({ok!r}).read()
try:
    open({bad!r})
except RuntimeError as e:
    print("stopped", e)
else:
    print("not stopped")
c.save_tripwire()
"""


@pytest.mark.parametrize("name,stopped", [("aime26_test.json", True), ("ruler4k_20261215.json", True), ("gw45k_parents.json", True), ("harmless.json", False)])
def test_the_hook_records_and_stops(tmp_path, name, stopped):
    """A process that opens a planted forbidden file is stopped, and its own record then fails the audit."""
    data = tmp_path / "results"
    data.mkdir()
    for x in (name, "fine.json"):
        (data / x).write_text("{}")
    code = CHILD.format(repo=str(REPO), out=str(tmp_path / "tripwire"), ok=str(data / "fine.json"), bad=str(data / name))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    assert ("stopped" in r.stdout and "not stopped" not in r.stdout) == stopped, r.stdout + r.stderr[-500:]
    records = [json.loads(p.read_text()) for p in (tmp_path / "tripwire").glob("*.json")]
    a = c.sealed_audit(records)
    assert len(records) == 1 and records[0]["checked"] >= 2 and a["opened"] == int(stopped) and a["passed"] is not stopped
    assert records[0]["status"] == ("stopped" if stopped else "finished")


# ================================================================================================ paths and protocol
def test_gpu_processes_use_the_pinned_packages():
    """torch, triton, vLLM and openai come from the overlay, also in the child process in which vLLM inspects the model class."""
    code = ("import sys, subprocess; sys.path.insert(0, %r); from experiments import gate5_stage2_lease3_common as c; c.overlay_paths(); import torch, triton, openai; "
            "assert all(m.__file__.startswith(c.PIN_OVERLAY) for m in (torch, triton, openai)); "
            "print(subprocess.run([sys.executable, '-c', 'import importlib.util as u; print(u.find_spec(\"vllm\").origin, u.find_spec(\"torch\").origin)'], capture_output=True, text=True).stdout)") % str(REPO)
    r = subprocess.run([c.PIN_PYTHON, "-c", code], capture_output=True, text=True, timeout=120, env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH="src"), cwd=REPO)
    assert r.returncode == 0 and r.stdout.count(c.PIN_OVERLAY) == 2, r.stdout + r.stderr[-800:]


def test_every_shared_name_exists():
    """A missing helper shows up only when its line runs, which can be hours into a GPU run."""
    import ast
    for f in sorted((REPO / "experiments").glob("gate5_stage2_lease3_*.py")):
        used = {n.attr for n in ast.walk(ast.parse(f.read_text())) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "c"}
        assert not [x for x in used if not hasattr(c, x)], f.name


def test_everything_is_written_inside_this_lease():
    from experiments import gate5_stage2_lease as lease1
    c.bind_study()
    for p in (c.PRIVATE, c.PRIVATE_CACHE, c.COHORTS, c.RECEIPTS, c.TIMING, c.PROTOCOL, c.BASELINE, c.RESUME, sc.public_path("dg_lcb_v6", "native_dense"), dg.partial("dg_lcb_v6", "native_dense")):
        assert p.is_relative_to(c.STAGE2 / "lease3_dg_lcb_ruler_timing")
    assert c.LEASE == c.STAGE2 / "reservation/lease3" == lease1.c.LEASE and c.FINAL == c.STAGE2 / "final_report/lease3_attempt001" == lease1.c.FINAL
    assert lease1.c.PRIVATE_CACHE == c.PRIVATE_CACHE and c.s1a.STUDY == c.STUDY == c.k.STUDY


def test_lease_waits_for_the_other_user(monkeypatch, tmp_path):
    from experiments import gate5_stage2_lease as lease1
    free = dict(compute_mode="Default", memory_used_mib=0, utilization_pct=0, clocks_sm_mhz=345, ecc_uncorrected=0, compute_apps=0)
    monkeypatch.setattr(lease1, "gpu_state", lambda: free)
    assert "lock" not in lease1.busy(tmp_path)
    (tmp_path / "gpu126.somebody.job").write_text("x")
    assert "peer lock" in lease1.busy(tmp_path)
    monkeypatch.setattr(lease1, "gpu_state", lambda: dict(free, compute_apps=1, memory_used_mib=54000))
    assert lease1.busy(None)


def test_read_only_list_covers_lease1_and_not_lease3():
    paths = c.read_only_paths()
    assert {"src", "paper", "Global_Supervisor", "experiments/gate5_stage2_runner.py", "tests/test_gate5_stage2.py"} <= set(paths)
    assert any("lease1_sdar_llada" in p for p in paths) and not any("lease3" in p for p in paths)


@needs_cohorts
def test_protocol_content():
    from experiments import gate5_stage2_lease3_protocol as pr
    from experiments.gate2a1_common import forbidden_keys_in
    b = pr.body()
    assert not forbidden_keys_in(c.scrub_paths(b)) and b["subsampling"] == "none" and len(b["deviations_from_the_handoff"]) == 3
    for name, s in b["panels"].items():
        assert s["arms"] == {m: list(v) for m, v in c.PANELS[name]["arms"].items()} and s["cohort_sha256"] == c.sha(co.path_of(name))
    if c.PROTOCOL.exists():
        frozen = c.frozen_protocol()
        assert {k: frozen[k] for k in ("panels", "guards", "limits_hours", "timing")} == json.loads(json.dumps({k: b[k] for k in ("panels", "guards", "limits_hours", "timing")}))


# ================================================================================================ timing suite
def test_timing_cells_are_those_of_the_work_order():
    assert set(c.LIVE["sdar"]) >= {(1, 32768), (4, 32768), (8, 32768), (4, 65536)}
    assert set(c.LIVE["llada"]) >= {(1, 16384), (8, 16384), (1, 32768), (8, 32768), (8, 65536), (4, 131072)}
    assert all({(8, 8192), (8, 16384)} <= set(v) for v in c.LIVE.values()) and c.PARETO_CELLS == dict(sdar=((8, 32768), (4, 65536)), llada=((8, 32768), (4, 131072)))
    assert all(set(c.PARETO_CELLS[m]) <= set(c.LIVE[m]) for m in c.LIVE) and len(c.LIVE_SOTA) == 9 and c.LOCK_MHZ == 1755
    assert c.LIVE_CORE == ("native_dense", "dense_fused", "allkept_fa4", "a4b:c2:r4@85", "a4b:c2:r4@90", "a4b:c2:r4@95") and c.DG_LENGTHS == (4096, 8192, 16384, 32768, 65536, 90112, 131072)


def test_smoke_runs_never_write_to_the_reported_files(monkeypatch):
    from experiments import gate5_stage2_lease3_timing as t
    real = t.result_path("dg_full")
    monkeypatch.setitem(t.RUN, "smoke", True)
    assert t.result_path("dg_full") == real.parent / "smoke/dg_full.json" and t.live_cells("sdar") == t.pareto_cells("sdar") == (t.SMOKE_CELL,)


@needs_cohorts
def test_dg_timing_prompts():
    from experiments import gate5_stage2_lease3_timing as t
    from experiments.gate5_stage1a_dg_bench import fit
    prompts = t.dg_prompts()
    assert len(prompts) == 3 and (c.RENDERED / "timing_dg.tokens.json").stat().st_mode & 0o077 == 0
    for p in prompts:
        assert len(p) > 16384 and all(len(fit(p, n)) == min(n, 131072 - 1024) and fit(p, n)[-200:] == p[-200:] for n in c.DG_LENGTHS)


def test_live_arms():
    from experiments import gate5_stage2_lease3_timing as t
    for model in c.LIVE:
        for name in c.LIVE_CORE + c.LIVE_SOTA:
            arm = t.build_arm(name, model)
            assert arm.name == name
            if name.startswith("a4b"):
                assert (arm.skip, arm.k_min) == (int(name[-2:]) / 100, 1536) and arm.own_graphs
    assert t.build_arm("native_dense", "sdar").waits(None) and t.build_arm("allkept_fa4", "sdar").skip == 0


def test_recorded_states():
    import numpy as np
    from experiments import gate5_stage2_lease3_timing as t
    assert t.allot(dict(a=90., b=10.), jobs=6, most=4) == dict(a=4, b=2) and t.allot({i: 1. for i in range(40)}) == {i: 1 for i in range(40)}
    assert t.stop_share([[1, 2, 9, 9], [1, 1, 1, 1]], {9}) == .25 and t.stop_share([], {9}) == 0
    import random
    for n, want in ((200, 10), (7, 4), (3, 3), (1, 1)):
        got = t.spread(n, want, random.Random(n))
        assert len(got) == want and 0 <= got[0] and got[-1] < n and max(b - a for a, b in zip(got, got[1:] + [n])) <= 2 * n / want
    cmd, state = np.zeros((3, 12), np.int32), np.full((3, 12), 7, np.int32)
    cmd[1], cmd[1, 9] = 5, 1                                   # row 1 starts a block in this pass: the host's record counts; row 0 goes on: the device's record counts
    rec = t.replay_record(cmd, state, [0, 1])
    assert rec[0, 0] == 7 and rec[1, 0] == 5 and list(rec[:, 9]) == [1, 1, 0] and cmd[0, 9] == 0


def run(arm, group, paced, gpu, wall, steps=10, blocks=2, mhz=1755):
    return dict(arm=arm, group=group, paced=paced, gpu_ms=gpu, wall_ms=wall, steps=steps, blocks=blocks, passes=5, new_tokens=64, min_mhz=mhz, captures_and_compiles=0)


def test_live_summary():
    from experiments import gate5_stage2_lease3_timing as t
    from experiments.gate5_stage2_lease3_report import group_wall
    runs = [run("native_dense", 0, True, 100, 0), run("native_dense", 0, False, 105, 110, mhz=1500), run("native_dense", 0, False, 104, 111, mhz=1500),
            run("dense_fused", 0, True, 80, 0), run("dense_fused", 0, False, 85, 90), run("x", 0, True, 40, 0, steps=20), run("x", 0, False, 41, 46, steps=20)]
    s = t.summarize(runs)
    assert s["native_dense"]["W_ms"] == pytest.approx(100 + 6) == group_wall(runs, "native_dense") and s["native_dense"]["min_mhz"] == 1755 and s["native_dense"]["continuous_min_mhz"] == 1500
    assert s["x"]["ms_per_request_step"] == pytest.approx(45 / 20) and s["x"]["equal_step_speedup"] == pytest.approx(8.5 / 2.25) and s["x"]["own_step_speedup"] == pytest.approx(85 / 45)
    with pytest.raises(AssertionError, match="differ"):
        t.summarize(runs + [run("x", 0, False, 41, 46, steps=21)])


def test_a_delayed_pass_does_not_count():
    from experiments import gate5_stage2_lease3_timing as t
    paced = lambda *ms: dict(run("a", 0, True, sum(ms), 0), max_power_w=1., attempts=1, log=[("dense", ms[0]), ("dense", ms[1]), ("sparse", ms[2])])
    free, one = t.merge_paced([dict(run("a", 0, False, 41, 46), log=None), paced(10., 10., 5.), paced(9.9, 40., 5.)])
    assert free["wall_ms"] == 46 and one["gpu_ms"] == pytest.approx(24.9) and one["kinds"] == dict(dense=[2, 19.9], sparse=[1, 5.]) and one["delayed_passes"] == 1 and one["gpu_ms_each"] == [25., 54.9] and one["pass_ms"] == [9.9, 10., 5.]
    assert "log" not in one and "log" not in free
    other = paced(1., 1., 1.)
    other["log"][0] = ("sparse", 1.)
    with pytest.raises(AssertionError, match="different passes"):
        t.merge_paced([paced(1., 1., 1.), other])


# ================================================================================================ report
def test_published_layer_cost():
    from experiments import gate5_stage2_lease3_report as rp
    stats = {k: dict(ms=v) for k, v in {"dense|1": 2., "dense|8": 1., "tiles|5": .2, "tiles|99": 3., "scan": .4}.items()}
    p = dict(f_layer_dense=.5, p_sparse_opt=.05, N_over_C=4.)
    assert rp.published_layer("sota:sparse_d@nom95", p, stats, 5) == pytest.approx((.6, .2)) and rp.published_layer("sota:mage@paper_k1024_d5", p, stats, 5) == pytest.approx((.6, .12))
    assert rp.published_layer("sota:blasst@cal95", dict(p, f_layer_dense=0.), stats, 99) == pytest.approx((1., .4))       # a sparse layer is never charged more than a dense one
    assert rp.published_layer("sota:flashblock@tau2", dict(p, f_layer_dense=1., p_sparse_opt=1.), stats, 99) == pytest.approx((1., 0.))


def pass_time(n, w, k):
    return 5. + 1.5 * n + .5 * w + 2. * (k > 0) + .25 * k


def made_up_schedule(arms, calls):
    from experiments import gate5_stage2_lease3_report as rp
    rows = [[0, n, w, rp.cache_rows(w), pass_time(n, w, rp.cache_rows(w))] for n, w in rp.dense_passes(calls)]
    return dict(calls={a: {"0": calls} for a in arms}, dense_passes=dict(dense_fused=rows, native_dense=rows))


def test_equal_step_speedup_does_not_depend_on_stopping():
    """Two arms with the same speed per pass, one with a request that runs long after the others: the time per request step differs, the equal-step speedup does not."""
    from experiments import gate5_stage2_lease3_report as rp
    assert rp.dense_passes([[2, 3], [1, 1, 4]]) == [[2, 0], [2, 1], [2, 2], [2, 0], [2, 0], [1, 0]] and [rp.cache_rows(x) for x in (0, 1, 2, 3, 5)] == [0, 1, 2, 4, 8]
    calls = dict(dense_fused=[[5, 7, 4], [6, 6, 9], [9, 3, 8], [5, 7, 2]], native_dense=[[5, 7, 4], [6, 6, 9], [9, 3, 8], [5, 7, 2]], even=[[6, 6]] * 4, late=[[3, 3], [3, 3], [3, 3], [3, 30]])
    ms = {a: sum(pass_time(n, w, rp.cache_rows(w)) for n, w in rp.dense_passes(x)) for a, x in calls.items()}
    rows = [[0, n, w, rp.cache_rows(w), pass_time(n, w, rp.cache_rows(w))] for n, w in rp.dense_passes(calls["dense_fused"])]
    fast = dict(dense_fused=1., native_dense=.9, even=1.25, late=1.25)
    steps = {a: sum(map(sum, x)) for a, x in calls.items()}
    cell = dict(schedule=dict(calls={a: {"0": x} for a, x in calls.items()}, dense_passes=dict(dense_fused=rows, native_dense=rows)),
                summary={a: dict(W_ms=ms[a] / fast[a], gpu_ms=ms[a] / fast[a], steps=steps[a], ms_per_request_step=ms[a] / fast[a] / steps[a]) for a in calls})
    got = rp.equal_steps(cell)
    assert {a: x["speedup"] for a, x in got["arms"].items()} == pytest.approx(fast) and got["native_ratio"] == pytest.approx(1.) and got["model_error"] < 1e-9
    assert cell["summary"]["late"]["ms_per_request_step"] > 1.5 * cell["summary"]["even"]["ms_per_request_step"]
    cell["schedule"]["dense_passes"]["dense_fused"] = rows[1:]
    with pytest.raises(AssertionError, match="not the passes that ran"):
        rp.equal_steps(cell)
    with pytest.raises(AssertionError, match="no step schedule"):
        rp.equal_steps(dict(cell, schedule=None))


def test_live_cells_fit_the_engine():
    """The limits that ``g5_select`` checks before it launches (status -1), for every live cell."""
    import math
    from experiments import gate5_stage2_lease3_timing as t
    from experiments.gate5_stage1a_backbone import rank_slots, tiles_of
    src = (c.REPO / "experiments/gate5_stage1a_kernels/csrc/select.cu").read_text()
    assert "if (rows > 32 || 4 * nkv * stride > P_ENTRIES || nkv > 16 || nkv * (tcap - 1) > 8192 || tcap > 2049 || stride % 4) return -1;" in src and "P_ENTRIES = 39936;" in src
    for model, nkv in dict(sdar=8, llada=4).items():
        for batch, length in c.LIVE[model]:
            size = -(-(t.prompt_tokens(model, length) + t.TOKENS) // 128) * 128 + 128
            tcap = tiles_of(size)
            stride = rank_slots(min(tcap, math.ceil(2 * tcap) + 2))
            assert 2 * batch <= 32 and nkv * (tcap - 1) <= 8192 and tcap <= 2049 and 4 * nkv * stride <= 39936, (model, batch, length)
            assert t.prompt_tokens(model, length) == (length if length < {"sdar": 65536, "llada": 131072}[model] else length - 384) and t.prompt_tokens(model, length) % 64 == 0


def test_every_live_cell_has_its_prompts(monkeypatch):
    from experiments import gate5_stage2_lease3_timing as t
    monkeypatch.setattr(c, "read", lambda p: [[i] * 32768 for i in range(48)] if "live32k" in str(p) else {"65536": [[i] * 65536 for i in range(8)], "131072": [[i] * 131072 for i in range(4)]})
    for model in c.LIVE:
        for batch, length in c.LIVE[model]:
            rows = t.timing_prompts(model, batch, length)
            assert len(rows) == batch * t.GROUPS.get((batch, length), 1) and {len(r) for r in rows} == {t.prompt_tokens(model, length)}


def test_a_long_prompt_is_one_conversation():
    from experiments import gate5_stage2_lease3_timing as t
    base = [[1] + [100 + i] * 32766 + [2] for i in range(48)]                       # 1 and 2: begin and end of a chat prompt
    for model, batch, length in (("llada", 8, 65536), ("llada", 4, 131072)):
        n = t.prompt_tokens(model, length)
        rows = t.long_prompts(base, n, batch)
        assert len(rows) == batch and all(len(r) == n and r.count(1) == r.count(2) == 1 and r[0] == 1 and r[-1] == 2 for r in rows)
        used = [x for r in rows for x in set(r) - {1, 2}]
        assert len(used) == len(set(used))                                          # no report serves two prompts
        assert all(r[1] == r[-2] == 100 + i for i, r in enumerate(rows))
    with pytest.raises(AssertionError):
        t.long_prompts(base, 130688, 12)


def test_schedule_of_runs():
    from experiments import gate5_stage2_lease3_timing as t
    log = [("dense+0clean", 5.), ("dense+1clean", 6.)]
    r = lambda arm, paced, calls: dict(run(arm, 0, paced, 11., 0), max_power_w=1., attempts=1, log=log if paced else None, calls=calls, load=[[2, 0, 0], [1, 1, 1]])
    runs = [r("dense_fused", False, [[1, 1], [1]]), r("dense_fused", True, [[1, 1], [1]]), r("dense_fused", True, [[1, 1], [1]]), r("x", False, [[2, 1], [1]])]
    got = t.schedule_of(t.merge_paced(runs))                                         # an arm without paced decodes gives only its steps
    assert got["calls"] == dict(dense_fused={"0": [[1, 1], [1]]}, x={"0": [[2, 1], [1]]}) and got["dense_passes"] == dict(dense_fused=[[0, 2, 0, 0, 5.], [0, 1, 1, 1, 6.]])
    with pytest.raises(AssertionError, match="different steps"):
        t.schedule_of(t.merge_paced(runs) + [r("x", False, [[2, 2], [1]])])


def made_up_timing(rng):
    burst = lambda ms: dict(ms=ms, min_mhz=1755, bursts=5, mean_mhz=1755.)
    out = {}
    for m, cells in c.LIVE.items():
        out[f"live_{m}"] = {}
        for b, n in cells:
            arms = c.LIVE_CORE + (c.LIVE_SOTA if (b, n) in c.PARETO_CELLS[m] else ())
            speed = {a: 1 + i / 10 for i, a in enumerate(arms)}
            from experiments.gate5_stage2_lease3_timing import summarize
            runs = [run(a, 0, p, 100 / speed[a], 104 / speed[a]) for a in arms for p in (True, False)]
            check = {a: dict(composed_ms=99 / speed[a], gpu_over_composed=100 / 99, live_over_replay=1.001, states=8, realized_skip=.9 if a.startswith("a4b") else 0., realized_skip_sparse_steps=.95 if a.startswith("a4b") else 0.) for a in c.LIVE_CORE}
            out[f"live_{m}"][f"{m}_{b}x{n}"] = dict(summary=summarize(runs), composed=check, runs=runs, schedule=made_up_schedule(arms, [[4, 3], [2, 1]]))
        out[f"kernels_{m}"] = {f"{m}_{b}x{n}": [dict(kernel=k, skip=.95, us=50., calls_per_graph=4, min_mhz=1755) for k in ("ours_real", "mage_triton", "sparsed_flex")] for b, n in c.PARETO_CELLS[m]}
    out["dg_full"] = {}
    for n in c.DG_LENGTHS:
        st, live = {}, []
        for x in ("vllm", "native"):
            st.update({f"{x}:dense": burst(10 + n / 8192), f"{x}:allkept": burst(10.5 + n / 8192)})
            for q in (85, 90, 95):
                st.update({f"{x}:held@{q}": burst(11.), f"{x}:refresh@{q}": burst(12.)})
            for a in ("native_dense", "allkept_fa4", "a2:carry:r4@85", "a2:carry:r4@90", "a2:carry:r4@95"):
                t = 10 + n / 8192 if a in ("native_dense", "allkept_fa4") else 11.3
                live += [dict(item=q, layers=x, arm=a, repeat=i, N=20, C=3, T=700, S_seconds=.02 * t, S_over_N_ms=t, W_seconds=.02 * t + 1, global_skip=.94 if i == 0 and "@" in a else None, output_sha256=a,
                              captures_inside=0, compiles_inside=0, min_mhz=1755, max_power_w=600.) for i in range(3) for q in (0, 1)]
        out["dg_full"][str(n)] = dict(steps=dict(visible_tokens=n - 100, start=n - 356, stats=st, kept_share={"85": .15, "90": .1, "95": .05}), live=live)
    out["dg_attention"] = {cell: dict(stats={"dense|1": burst(1.), "dense|8": burst(.8), "tiles|9": burst(.2), "scan": burst(.3)}, kept_optional_tiles={a: 9 for a in PUBLISHED_LONG},
                                      schedules={a: dict(f_layer_dense=.4, p_sparse_opt=.1, N_over_C=3., source="lease3") for a in PUBLISHED_LONG}) for cell in c.DG_ATTENTION_CELLS}
    return out


@pytest.mark.parametrize("whole", [True, False])
def test_report_on_made_up_results(monkeypatch, tmp_path, whole):
    """Every table and the summary are built from invented numbers; with arms and cells missing the receipt says so."""
    import csv
    import random
    from experiments import gate5_stage2_lease3_report as rp
    from experiments import gate5_stage2_lease3_protocol as pr
    rng, folders = random.Random(1), dict(STUDY=tmp_path, FINAL=tmp_path / "final", RECEIPTS=tmp_path / "receipts", LEASE=tmp_path / "lease", TIMING=tmp_path / "timing", PRIVATE=tmp_path / "private",
                                          PROTOCOL=tmp_path / "protocol.json", TRIPWIRES=tmp_path / "receipts/tripwire", RESUME=tmp_path / "resume.json")
    body = pr.body()
    for k, v in folders.items():
        monkeypatch.setattr(c, k, v)
    for x in ("receipts/tripwire", "lease", "timing", "private"):
        (tmp_path / x).mkdir(parents=True)
    c.PROTOCOL.write_text(json.dumps(dict(body, status="frozen")))
    (c.LEASE / "lease.json").write_text('{"enforcement": "x", "started_utc": "2026-12-29T00:00:00+00:00"}')
    (c.RECEIPTS / "runner.jsonl").write_text('{"process": "p"}\n')
    (c.RECEIPTS / "full_vs_piecewise_parity.json").write_text('{"passed": true}')
    (c.TRIPWIRES / "p.1.json").write_text(json.dumps(GOOD))
    monkeypatch.setattr(c, "bind_study", lambda: None)
    monkeypatch.setattr(rp.lease1, "read_only_audit", lambda: dict(passed=True))
    monkeypatch.setattr(sc, "merged", lambda panel, arm: {i: dict(calls=[9, 6]) for i in range(5)})
    for p, spec in c.PANELS.items():
        for a in c.arms_of(p):
            if not whole and a == "sota:risa@paper_def":
                continue
            path = sc.public_path(p, a)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(dict(idx=i, task=f"t{i % 13}" if spec["kind"] == "ruler" else "lcb", split_part="x", difficulty=None if spec["kind"] == "ruler" else ("easy", "medium", "hard")[i % 3],
                                                    prompt_len=9, score=100. * (rng.random() < .8), N=15, C=2, N_over_C=7.5, T=40, eligible_tiles=100, kept_tiles=10, realized_skip=.9, eff_kv_per_call=.2,
                                                    eff_kv_per_canvas=1.5, empty=False, hit_cap=False, wall_s=1.)) + "\n" for i in range(spec["n"])))
        if spec["kind"] == "ruler":
            (c.RECEIPTS / f"parity_{p}.json").write_text(json.dumps(dict(stop=[], comparison="x", arms=dict(native_dense=dict(score=80., gate2s2_score=79., difference_pp=1., N_over_C=3., gate2s2_N_over_C=3., items=130)))))
    for name, results in made_up_timing(rng).items():
        if not whole and name == "live_sdar":
            results.popitem()
        (c.TIMING / f"{name}.json").write_text(json.dumps(dict(results=results)))
    (tmp_path / "words.md").write_text("Words first.")
    rp.build(tmp_path / "words.md")
    receipt, text = json.loads((c.FINAL / "receipt.json").read_text()), (c.FINAL / "summary.md").read_text()
    rows = {n: list(csv.DictReader(open(c.FINAL / n))) for n in rp.FILES if n.endswith(".csv")}
    assert receipt["timing_complete"] is whole and all(receipt["panels_complete"].values()) is whole and receipt["lowest_clock_in_reported_times_mhz"] == 1755 and receipt["timed_captures"] == 0
    assert "Words first." in text and ("All 37 arms" in text) is whole and "ERR-001" in text and not any(x in text for x in ("nan", "None"))
    assert len(rows["lease3_headline_table.csv"]) == (37 if whole else 34) and len(rows["dg_full_crossover_1755mhz.csv"]) == 7 * 2 * 5
    x = next(r for r in rows["dg_full_crossover_1755mhz.csv"] if r["arm"] == "a2:carry:r4@95" and r["layers"] == "vllm")
    assert 8192 < float(x["step_crossover_tokens"]) < 16384 and float(x["live_global_skip"]) == .94
    assert float(x["live_ms_per_step"]) == pytest.approx(11.3) and x["live_prompts"] == "2" and float(x["live_N"]) == 40
    y = [r for r in rows["live_vs_composed_1755mhz.csv"] if r["arm"] == "a4b:c2:r4@95"]
    assert len(y) == (13 if whole else 12) and all(float(r["realized_skip_sparse_steps"]) == .95 and float(r["W_over_composed"]) == pytest.approx(104 / 99, abs=1e-3) for r in y)
    z = [r for r in rows["pareto_e2e_dg_1755mhz.csv"] if r["arm"] == "a2:carry:r4@95" and r["cell"] == "32K"][0]
    assert float(z["refresh_share"]) == pytest.approx((3 + 2) / 15, abs=1e-4) and len(rows["pareto_e2e_sdar_llada_1755mhz.csv"]) == 4 * 15
    rp.resume()
    assert json.loads(c.RESUME.read_text())["complete"] is whole
    monkeypatch.setattr(c, "scan_tree", lambda p: dict(files_scanned=1, findings=[], passed=True))
    (c.FINAL / "gpu_release_verification.json").write_text('{"verified": true}')
    rp.finish()
    assert json.loads((c.FINAL / "final_complete.json").read_text())["complete"] is whole


def test_protocol_was_frozen_before_the_first_result():
    if not c.PROTOCOL.exists():
        pytest.skip("not frozen yet")
    first = sorted(c.RECEIPTS.glob("tripwire/dg_*.json"))
    assert all(json.loads(p.read_text())["started_utc"] > c.frozen_protocol()["utc"] for p in first)
