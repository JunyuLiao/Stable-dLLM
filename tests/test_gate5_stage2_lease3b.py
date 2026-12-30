"""Gate 5 Stage 2, Lease 3B (D-120) CPU checks: own clock and GPU, the four arms, the check between the hosts, the merged panel, the audits and the grader."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import ast  # noqa: E402
import copy  # noqa: E402
from datetime import datetime, timedelta, timezone  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate5_stage2_lease3b_common as c  # noqa: E402
from experiments import gate5_stage2_lease3b_dg as dg  # noqa: E402
from experiments import gate5_stage2_lease3b_lease as lease  # noqa: E402
from experiments import gate5_stage2_lease3b_report as rep  # noqa: E402
from experiments import gate5_stage2_lease3b_score as sc  # noqa: E402

c3 = c.c3
NINE = ("native_dense", "a2:carry:r4@50", "a2:carry:r4@75", "sota:mage@paper_k512_d5", "sota:sparse_d@paper_short", "sota:step_dllm@paper_short", "sota:flashblock@tau2", "sota:risa@paper_def", "sota:blasst@paper_cal50")
needs_private = pytest.mark.skipif(not (c3.RENDERED / "dg_lcb_v6.tokens.json").exists(), reason="the private prompts are not on this host")


@pytest.fixture(autouse=True)
def bound():
    c.bind()
    yield
    c.bind()


# ================================================================================================ clock, GPU, folders
def plant_lease(root, name, seconds):
    (root / name).mkdir(parents=True)
    (root / name / "lease.json").write_text(json.dumps(dict(started_utc=(datetime.now(timezone.utc) - timedelta(seconds=seconds)).isoformat())))
    (root / name / "released.json").write_text(json.dumps(dict(elapsed_seconds=seconds)))


def test_clock_does_not_inherit_lease3(monkeypatch, tmp_path):
    monkeypatch.setattr(c, "LEASES", tmp_path)
    c.bind()
    plant_lease(tmp_path, "lease3", 40946)
    assert c.lease_hours() == 0. == c3.lease_hours() == c.s2.lease_hours() == c.k.lease_hours()
    plant_lease(tmp_path, "lease3b", 7200)
    assert c.lease_hours() == pytest.approx(2.) and c3.checkpoint() is None
    plant_lease(tmp_path, "lease3b_again", 4 * 3600)
    with pytest.raises(TimeoutError):                       # 6 h in total: above this lease's 5.8 h, far below the 12.3 h of Lease 3
        c3.checkpoint()
    assert c.TARGET_HOURS == (3.0, 4.0) and (c.SOFT_CUTOFF_HOURS, c.HARD_CAP_HOURS) == (5.0, 6.0) and c.LEASE3_GPU_HOURS == 11.374


def test_every_module_uses_the_gpu_and_the_overlay_of_mpk():
    assert c.GPU_UUID == "GPU-c7326dfa-a04b-3ff0-9345-8442439e70ba" and lease.lease1.GPU == c.GPU_UUID
    for name, mod in list(sys.modules.items()):
        if name.startswith("experiments."):
            assert c.GPU_UUID_126 not in (getattr(mod, "GPU_UUID", None), getattr(mod, "GPU", None)) or name.endswith("lease3b_common"), name
            assert str(getattr(mod, "PIN_OVERLAY", c.PIN_OVERLAY)) == c.PIN_OVERLAY, name
    assert c.PIN_OVERLAY.startswith("/home/exouser/ljy/v31_env_20261005/")
    who = c.s2.host_identity()
    assert who["gpu_uuid"] == c.GPU_UUID


def test_the_holder_gets_the_gpu_explicitly():
    """With the parser of the reservation script itself: an option after the folder is swallowed there, and the script then uses host 126's GPU."""
    import argparse
    line = next(x for x in (REPO / "scripts/gpu_reservation.py").read_text().splitlines() if "ArgumentParser()" in x).strip()
    space = dict(argparse=argparse, Path=Path)
    exec(line.split(";a=p.parse_args()")[0], space)
    cmd = lease.hold_command()
    a = space["p"].parse_args(cmd[2:])
    assert cmd[1].endswith("scripts/gpu_reservation.py") and (a.mode, a.root, a.gpu, a.command, a.original_mode) == ("hold", c.LEASE, c.GPU_UUID, [], "DEFAULT")
    assert c.LEASE.parent == c.LEASES and c.LEASE.match(c.LEASE_GLOB)


def test_public_reservation_records_have_no_host_paths(monkeypatch, tmp_path):
    monkeypatch.setattr(c, "LEASES", tmp_path)
    for name in ("lease3b", "lease3b_attempt002", "lease3"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "lease.json").write_text(json.dumps(dict(advisory_lock="/tmp/dllm_gpu_x.lock")))
    lease.without_host_paths()
    for name in ("lease3b", "lease3b_attempt002"):
        assert "/tmp/" not in (tmp_path / name / "lease.json").read_text() and "/tmp/dllm" in (tmp_path / name / "private/lease.json").read_text()
    assert "/tmp/" in (tmp_path / "lease3/lease.json").read_text()       # another lease is left alone


def test_the_gpu_is_not_taken_while_somebody_uses_it(monkeypatch, tmp_path):
    monkeypatch.setattr(c, "LEASE", tmp_path / "lease3b")
    monkeypatch.setattr(lease.lease1, "smi", lambda *q: c.GPU_UUID)
    monkeypatch.setattr(lease.lease1, "busy", lambda peers: "1 compute processes, 900 MiB, 5%")
    monkeypatch.setattr(lease.subprocess, "Popen", lambda *a, **k: pytest.fail("the holder was started"))
    with pytest.raises(SystemExit, match="not free"):
        lease.acquire(pause=0)


def test_all_outputs_lie_in_the_folders_of_this_lease():
    for x in ("STUDY", "PRIVATE", "PRIVATE_CACHE", "RECEIPTS", "PROTOCOL", "BASELINE", "TRIPWIRES", "TIMING", "RESUME", "LEASE", "FINAL"):
        assert any(Path(getattr(c3, x)).is_relative_to(d) for d in c.WRITABLE), x
    for arm in c.ARMS:
        for path in (dg.dg3.partial(c.PANEL, arm), sc.sc.partial(c.PANEL, arm), sc.sc.private_path(c.PANEL, arm), sc.sc.public_path(c.PANEL, arm), sc.parity_path(arm)):
            assert path.is_relative_to(c.STUDY), path
        assert sc.sc.public_path(c.PANEL, arm) == c.public_path(c.PANEL, arm) and dg.dg3.partial(c.PANEL, arm) == sc.sc.partial(c.PANEL, arm)
    assert c3.RENDERED.is_relative_to(c.LEASE3) and c3.MANIFEST.is_relative_to(c.LEASE3)      # the prompts are only read


@pytest.mark.parametrize("path,flags,refused", [("results/gate5_stage2_official_eval_20261228/lease3_dg_lcb_ruler_timing/x.json", os.O_WRONLY | os.O_CREAT, True), ("experiments/gate5_stage2_lease3_dg.py", os.O_RDWR, True),
                                                ("results/gate5_stage2_official_eval_20261228/reservation/lease3/lease.json", os.O_WRONLY, True), ("src/dllm/a.py", os.O_APPEND | os.O_WRONLY, True),
                                                ("experiments/gate5_stage2_lease3_dg.py", os.O_RDONLY, False), ("results/gate5_stage2_official_eval_20261228/lease3b_dg_lcb_tail/x.json", os.O_WRONLY | os.O_CREAT, False),
                                                ("results/gate5_stage2_official_eval_20261228/final_report/lease3b_attempt001/x", os.O_WRONLY, False), ("/tmp/x", os.O_WRONLY | os.O_CREAT, False)])
def test_write_guard_rule(path, flags, refused):
    assert c.judge_write(REPO / path, flags) is refused


def test_read_only_list():
    got = c.read_only_paths()
    assert c.s2.read_only_paths() == got == c.k.read_only_paths()
    base = "results/gate5_stage2_official_eval_20261228/"
    for x in ("experiments/gate5_stage2_lease3_common.py", "experiments/gate5_stage2_dg_common.py", "experiments/gate5_stage2_common.py", "tests/test_gate5_stage2_lease3.py", "tests/test_gate5_stage2.py", "scripts/gpu_reservation.py", "src",
              "paper", "Global_Supervisor", "oss_contributions", base + "lease1_sdar_llada", base + "lease2_dg_lbv1_math", base + "lease3_dg_lcb_ruler_timing", base + "reservation/lease3", base + "final_report/lease1_attempt001",
              base + "final_report/lease2_attempt001", base + "final_report/lease3_attempt001"):
        assert x in got, x
    assert not [x for x in got if "lease3b" in x] and base + "final_report" not in got and base + "reservation" not in got


# ================================================================================================ the four arms
def test_the_four_arms_complete_the_panel():
    assert c3.arms_of(c.PANEL) == NINE and c.LEASE3_ARMS + c.ARMS == NINE and sum(len(c3.arms_of(p)) for p in c.PANELS) == 37
    assert [a for a in NINE if (c.LEASE3 / "dg/dg_lcb_v6" / f"{c.slug(a)}.jsonl").exists()] == list(c.LEASE3_ARMS)


def test_constructors_are_the_frozen_ones():
    from experiments import gate1_15_sota as S
    got = {a: dg.dg3.route_of(a, False).method for a in c.ARMS}
    step, flash, risa, blasst = (got[a] for a in c.ARMS)
    assert type(step) is S.StepDLLM and (step.rho, step.delta, step.block, step.k_min) == (.50, 4, 16, 1)
    assert isinstance(flash, S.FlashBlock) and flash.tau == 2
    assert type(risa) is S.Risa and (risa.rho, risa.block, risa.cap_pages, risa.cold_pages, risa.page) == (.5, 256, 512, 128, 16)
    assert type(blasst) is S.Blasst and blasst.c == pytest.approx(138.1981573272403 * 2.718281828459045 ** (8.361909812835835 * .5), rel=1e-12)
    sparse = dg.dg3.route_of(c.PARITY_SPARSE_ARM, False).method
    assert type(sparse) is S.SparseD and (sparse.rho, sparse.block) == (.50, 32)
    for a in (*c.ARMS, c.PARITY_SPARSE_ARM):
        assert dg.dg3.route_of(a, False).layer0 == 5, a
    assert c.s2.LEASE == c.LEASE and c3.STUDY == c.STUDY    # importing the older gates did not move the folders


def test_memory_share_changes_nothing_else(monkeypatch):
    seen, calls = {}, []
    vllm = types.ModuleType("vllm")
    vllm.LLM = original = lambda **k: calls.append(k) or "engine"
    fixed = dict(kv_cache_memory_bytes=6 << 30, max_model_len=131072, max_num_seqs=1, enable_prefix_caching=False, compilation_config=dict(mode="PIECEWISE"), seed=0, dtype="bfloat16")
    from experiments.diffusiongemma_longbench_20261117 import native
    monkeypatch.setitem(sys.modules, "vllm", vllm)

    def frozen(mode="PIECEWISE"):
        import vllm as v
        return v.LLM(gpu_memory_utilization=.90, **fixed)
    monkeypatch.setattr(native, "build", frozen)
    dg.plan_memory_share(.88, seen)
    assert native.build("PIECEWISE") == "engine" and calls == [dict(fixed, gpu_memory_utilization=.88)] and vllm.LLM is original and seen["gpu_memory_utilization"] == .88 and seen["kv_cache_memory_bytes"] == 6 << 30


# ================================================================================================ check between the hosts
def reference():
    dense = c.read(c.LEASE3_FINAL / "full_vs_piecewise_parity.json")["panels"][c.PANEL]["per_item"]
    return dense, {r["idx"]: r for r in c.read_jsonl(c.public_path(c.PANEL, c.PARITY_SPARSE_ARM))}


def copied(dense):
    return {r["idx"]: dict(output_sha256=r["output_sha256"][0], calls=[r["N"][0] - 1, 1], tokens=[0] * r["T"][0]) for r in dense}


def test_identical_hosts_pass():
    dense, sparse = reference()
    v = sc.verdict(sc.compare_dense(dense, copied(dense)), sc.compare_sparse(sparse, copy.deepcopy(sparse)))
    assert v == dict(passed=True, dense_identical=10, dense_items=10, sparse_identical=2, sparse_items=2)
    assert sorted(r["idx"] for r in dense) == list(range(10)) and (sparse[0]["N"], sparse[0]["T"], sparse[1]["N"], sparse[1]["T"]) == (46, 1324, 469, 8219)


@pytest.mark.parametrize("field,value", [("output_sha256", "0" * 64), ("calls", [1, 1]), ("tokens", [0])])
def test_one_dense_difference_stops(field, value):
    dense, sparse = reference()
    mine = copied(dense)
    mine[4][field] = value
    v = sc.verdict(sc.compare_dense(dense, mine), sc.compare_sparse(sparse, sparse))
    assert v["passed"] is False and v["dense_identical"] == 9


@pytest.mark.parametrize("field", c.PARITY_SPARSE_FIELDS)
def test_one_sparse_difference_stops(field):
    dense, sparse = reference()
    mine = copy.deepcopy(sparse)
    mine[1][field] += 1e-6 if field == "eff_kv_per_call" else 1
    v = sc.verdict(sc.compare_dense(dense, copied(dense)), sc.compare_sparse(sparse, mine))
    assert v["passed"] is False and v["sparse_identical"] == 1


def test_a_missing_item_stops():
    dense, sparse = reference()
    mine = copied(dense)
    del mine[9]
    good = sc.compare_sparse(sparse, sparse)
    assert not sc.verdict(sc.compare_dense(dense, mine), good)["passed"]
    assert not sc.verdict(sc.compare_dense(dense, copied(dense)), sc.compare_sparse(sparse, {0: sparse[0]}))["passed"]
    assert not sc.verdict(sc.compare_dense(dense[:9], copied(dense)), good)["passed"] and not sc.verdict([], [])["passed"]


def test_no_arm_starts_after_a_difference():
    """In the runner the check stands before the first arm, and its failure leaves the block that runs them."""
    text = (REPO / "experiments/gate5_stage2_lease3b_dg.py").read_text()
    body = text[text.index("def main"):]
    assert body.index("if not hosts_agree") < body.index("raise dg3.Stop(\"this host does not reproduce") < body.index("for arm in c.ARMS") and "code = HOSTS_DIFFER" in body


# ================================================================================================ records of an arm
def made_up(n=3, steps=(5, 7)):
    out = {}
    for i in range(n):
        N = sum(steps)
        a = dict(eligible_tiles=160 * N, kept_tiles=80 * N, eligible_rows=1000., denoise_layer_calls=5 * N, nonfinite_layer_calls=0)
        out[i] = dict(idx=i, calls=list(steps), tokens=[1, 2], captures=0, compiles=0, retries=0, accounting=a, reads=dict(tiles=160 * N, kept=80 * N, rows=1000., k_rows=1., v_rows=1.))
    return out


def test_arm_audit_accepts_clean_records():
    a = sc.audit_arm(made_up(), 3)
    assert a["passed"] and a["denoise_layer_calls"] == 5 * 36 and a["captures_inside"] == a["nonfinite_layer_calls"] == 0


@pytest.mark.parametrize("where,key,value", [(None, "captures", 1), ("accounting", "nonfinite_layer_calls", 1), ("accounting", "eligible_tiles", 1), ("accounting", "denoise_layer_calls", 59), ("accounting", "kept_tiles", 3)])
def test_arm_audit_refuses(where, key, value):
    r = made_up()
    (r[1][where] if where else r[1])[key] = value
    with pytest.raises(AssertionError):
        sc.audit_arm(r, 3)


def test_arm_audit_refuses_a_missing_item():
    r = made_up()
    del r[2]
    with pytest.raises(AssertionError, match="2 of 3"):
        sc.audit_arm(r, 3)


# ================================================================================================ merged panel and report
def plant_arms(tmp_path, monkeypatch, drop=None):
    """This lease's folder in ``tmp_path`` with made-up results of the four arms (copies of SparseD's numbers)."""
    study = tmp_path / "lease3b_dg_lcb_tail"
    monkeypatch.setattr(c, "STUDY", study)
    rows = c.read_jsonl(c.LEASE3 / "dg/dg_lcb_v6/sota_sparse_d_paper_short.jsonl")
    for a in c.ARMS:
        path = c.public_path(c.PANEL, a)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows if (a, r["idx"]) != drop))
    return study


def test_merged_panel_has_nine_arms_in_order(monkeypatch, tmp_path):
    plant_arms(tmp_path, monkeypatch)
    data = c.complete_panels()
    assert tuple(data[c.PANEL]) == NINE and all(len(r) == 175 for r in data[c.PANEL].values()) and sum(map(len, data.values())) == 37
    assert [c.host_of(c.PANEL, a) for a in NINE] == ["126"] * 5 + ["mpk"] * 4 and c.host_of("dg_ruler32k", "sota:risa@paper_def") == "126"
    assert not c.public_path("dg_ruler32k", "sota:flashblock@tau2").is_relative_to(tmp_path)     # FlashBlock and RISA have the same names on RULER


def test_merged_panel_refuses_a_missing_item(monkeypatch, tmp_path):
    plant_arms(tmp_path, monkeypatch, drop=("sota:risa@paper_def", 174))
    with pytest.raises(AssertionError, match="174 of 175"):
        c.complete_panels()


def test_report_reproduces_lease3_and_has_14_tests(monkeypatch, tmp_path):
    plant_arms(tmp_path, monkeypatch)
    data = c.complete_panels()
    head = rep.r3.headline(data)
    again = rep.reproduces_lease3(head)
    assert len(head) == 37 and again["identical_rows"] == again["rows"] == 33, again["differing_cells"][:3]
    head[0]["score"] += .001
    assert rep.reproduces_lease3(head)["identical_rows"] == 32
    ci = rep.r3.intervals({c.PANEL: data[c.PANEL]})[c.PANEL]
    old = rep.same_intervals(ci["tests"])
    assert len(ci["tests"]) == 14 and old["identical"] == old["tests_in_lease3"] == 6 and all(t["p_holm"] >= t["p_two_sided"] for t in ci["tests"])
    sums = {a: rep.sc.summary("lcb", r) for a, r in data[c.PANEL].items()}
    full = rep.complete_table(rep.r3.headline({c.PANEL: data[c.PANEL]}), sums, ci, rep.changed(data[c.PANEL]))
    assert [r["arm"] for r in full] == list(NINE) and full[0]["score"] == 63.429 and full[1]["p_holm_14"] != "" and full[3]["p_holm_14"] == ""


def test_index_counts_148_cells(monkeypatch, tmp_path):
    plant_arms(tmp_path, monkeypatch)
    index = rep.master_index(rep.r3.headline(c.complete_panels()))
    assert index["accuracy_cells"] == 148 and [b["cells"] for b in index["bundles"]] == [92, 19, 33, 4] and [b["lease"] for b in index["bundles"]] == ["lease1", "lease2", "lease3", "lease3b"]
    assert len(index["timing"]["files"]) == 5 and all(f["rows"] for f in index["timing"]["files"])


def test_changed_outcomes_and_the_noise_yardstick():
    rows = lambda *s: [dict(score=float(x)) for x in s]
    got = rep.changed({"native_dense": rows(100, 0, 100, 0), "a": rows(100, 100, 0, 100)})
    assert got == dict(native_dense=dict(solved=2, gained=0, lost=0), a=dict(solved=3, gained=2, lost=1))
    receipt = dict(reads=dict(rows=9., k_rows=9., v_rows=9., dense_layer_calls=5), accounting_audit=dict(denoise_layer_calls=5))
    flips = {"native_dense": dict(solved=1, gained=0, lost=0), "sota:flashblock@tau2": dict(solved=3, gained=13, lost=11)}
    assert rep.reads_everything(receipt) and "24 of 175" in " ".join(rep.noise(flips, {"sota:flashblock@tau2": receipt}))
    receipt["reads"]["v_rows"] = 8.                          # one reused result: no yardstick, and the text must not claim one
    assert not rep.reads_everything(receipt) and "yardstick" not in " ".join(rep.noise(flips, {"sota:flashblock@tau2": receipt}))


def test_front():
    s = lambda score, reads: dict(score=score, eff_kv_per_canvas=reads)
    assert rep.pareto(dict(a=s(60, 10), b=s(60, 8), c=s(55, 5), d=s(50, 6), e=s(60, 8))) == dict(a=False, b=True, c=True, d=False, e=True)


# ================================================================================================ sealed-data audit
GOOD3, GOOD3B = (dict(process=f"{x}.1", lease=x, installed=True, checked=7, opened=0, exposed_4k=0, markers=[], status="finished") for x in ("lease3", "lease3b"))


def test_sealed_audit_covers_both_leases():
    a = c.sealed_audit([GOOD3, GOOD3B])
    assert a["passed"] is True and a["opened"] == 0 and a["processes"] == 2 and a["files_checked"] == 14 and a["by_lease"]["lease3b"]["processes"] == 1
    assert len([r for r in c.tripwire_records() if r["lease"] == "lease3"]) == 56


@pytest.mark.parametrize("bad", [dict(opened=1, markers=["aime"]), dict(installed=False), dict(installed=None), dict(exposed_4k=1)])
@pytest.mark.parametrize("which", [0, 1])
def test_sealed_audit_fails_on_a_planted_record(bad, which):
    records = [dict(r, **bad) if i == which else r for i, r in enumerate((GOOD3, GOOD3B))]
    a = c.sealed_audit(records)
    assert a["passed"] is False and a["opened"] == bad.get("opened", 0)


@pytest.mark.parametrize("records", [[], [GOOD3], [GOOD3B]])
def test_sealed_audit_needs_records_of_both_leases(records):
    assert c.sealed_audit(records)["passed"] is False


CHILD = """
import sys
sys.path.insert(0, {repo!r})
from pathlib import Path
from experiments import gate5_stage2_lease3b_common as c
c.c3.TRIPWIRES = Path({out!r})
c.tripwire("child")
open({ok!r}).read()
for path, mode in (({bad!r}, "r"), ({frozen!r}, "a")):
    try:
        open(path, mode)
    except RuntimeError as e:
        print("stopped", mode)
    else:
        print("opened", mode)
c.save_tripwire()
"""


@pytest.mark.parametrize("name,stopped", [("aime26_test.json", True), ("ruler4k_20261215.json", True), ("gw45k_parents.json", True), ("harmless.json", False)])
def test_the_hooks_stop_a_process(tmp_path, name, stopped):
    """Planted forbidden names in a temporary folder; and an attempt to append to a frozen file of Lease 3 (append mode does not change it even if the guard failed)."""
    data = tmp_path / "results"
    data.mkdir()
    for x in (name, "fine.json"):
        (data / x).write_text("{}")
    frozen = c.LEASE3 / "receipts/runner.jsonl"
    before = frozen.stat()
    r = subprocess.run([sys.executable, "-c", CHILD.format(repo=str(REPO), out=str(tmp_path / "tripwire"), ok=str(data / "fine.json"), bad=str(data / name), frozen=str(frozen))], capture_output=True, text=True, timeout=120,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    assert r.stdout.split() == ["stopped" if stopped else "opened", "r", "stopped", "a"], r.stdout + r.stderr[-500:]
    records = [dict(json.loads(p.read_text()), lease="lease3b") for p in (tmp_path / "tripwire").glob("*.json")]
    a = c.sealed_audit([GOOD3, *records])
    assert len(records) == 1 and a["opened"] == int(stopped) and a["passed"] is not stopped and (frozen.stat().st_mtime_ns, frozen.stat().st_size) == (before.st_mtime_ns, before.st_size)


def test_every_process_installs_the_hook():
    for name in ("common", "lease", "dg", "score", "protocol", "report"):
        assert "c.tripwire(" in (REPO / f"experiments/gate5_stage2_lease3b_{name}.py").read_text(), name


# ================================================================================================ grader, environment, protocol
def test_grader_in_the_sandbox():
    """Nine programs with known results through ``bwrap``: right, wrong, time-out, memory, no network, no host files."""
    from experiments import gate5_stage0_score as s0
    c.bind()
    assert c.git("-C", str(s0.LCB), "rev-parse", "HEAD").strip() == "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"
    r = s0.smoke_lcb()
    assert r["cases"] == 9 and r["passed"] == 9, r["wrong"]


@needs_private
def test_grader_on_a_real_problem():
    gold, rows = sc.co.gold(c.PANEL), sc.co.load(c.PANEL)
    assert len(rows) == 175 and len(gold) >= 175
    points, status = sc.sc.judge(("lcb", "```python\nprint('no')\n```", gold[rows[0]["id"]]))
    assert points == 0 and status == "graded"


def test_gpu_process_uses_the_pinned_packages():
    code = ("import sys, subprocess; sys.path.insert(0, %r); from experiments import gate5_stage2_lease3b_common as c; c.c3.overlay_paths(); import torch, triton; "
            "assert all(m.__file__.startswith(c.PIN_OVERLAY) for m in (torch, triton)), torch.__file__; assert torch.__version__.startswith('2.13'); "
            "print(subprocess.run([sys.executable, '-c', 'import importlib.util as u; print(u.find_spec(\"vllm\").origin, u.find_spec(\"torch\").origin)'], capture_output=True, text=True).stdout)") % str(REPO)
    r = subprocess.run([c.PIN_PYTHON, "-c", code], capture_output=True, text=True, timeout=120, env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH="src"), cwd=REPO)
    assert r.returncode == 0 and r.stdout.count(c.PIN_OVERLAY) == 2, r.stdout + r.stderr[-800:]


def test_every_shared_name_exists():
    """A missing helper shows up only when its line runs, which can be hours into a GPU run."""
    from experiments import gate5_stage2_lease3b_protocol as pr
    owners = {"c": c, "c3": c3, "dg3": dg.dg3, "sc": sc.sc, "co": sc.co, "r3": rep.r3, "lease1": lease.lease1, "pr": pr}
    for f in sorted((REPO / "experiments").glob("gate5_stage2_lease3b_*.py")):
        for n in ast.walk(ast.parse(f.read_text())):
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in owners:
                assert hasattr(owners[n.value.id], n.attr), f"{f.name}: {n.value.id}.{n.attr}"
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Attribute) and n.value.attr == "c3":
                assert hasattr(c3, n.attr), f"{f.name}: c3.{n.attr}"


@needs_private
def test_protocol_content():
    from experiments import gate5_stage2_lease3b_protocol as pr
    b = c.read(c.PROTOCOL) if c.PROTOCOL.exists() else pr.body()
    assert b["status"] == "frozen" and b["host"]["hostname"] == "mpk" and b["host"]["gpu_uuid"] == c.GPU_UUID and b["base_commit"] == "a3db3660a" and tuple(b["arms"]) == c.ARMS
    assert (b["limits_hours"]["soft"], b["limits_hours"]["hard"]) == (5.0, 6.0) and b["cross_host_gate"]["dense"]["items"] == 10 and b["cross_host_gate"]["sparse"]["items"] == [0, 1]
    assert b["settings"] == {a: pr.SOTA_SETTINGS[a] for a in c.ARMS} and b["runtime"]["gpu_memory_utilization"] == .88 and b["output_cap"] == 16384
    from experiments.gate2m_common import HOST_PATH_RE, forbidden_keys_in
    assert not HOST_PATH_RE.search(json.dumps(c.scrub_paths(b))) and not forbidden_keys_in(b)
