"""Gate 5 Stage 2, Lease 3 (D-117) shared configuration: DiffusionGemma's official panels and the final timing suite on host 126.

Paths, lease clock, panel / arm matrix and the sealed-data guard of this lease. The modules of Lease 1 and of the earlier
gates are imported and re-pointed at this lease in memory; none of their files is edited.

The guard (D-116). ``tripwire`` checks every data file that a process of this lease opens. A forbidden file is counted in
``opened``, the count is written to ``receipts/tripwire/<process>.json``, and only then the process is stopped. The audit at the
end (``sealed_verdict``) is computed from those records alone, so it fails if any process ever tried.
"""
from __future__ import annotations

from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate5_stage2_common as s2  # noqa: E402
from experiments.gate5_stage2_common import (  # noqa: E402,F401  (re-exported)
    BLOCK, BOOT_DRAWS, BOOT_SEED, GPU_UUID, PIN_OVERLAY, PIN_PYTHON, REFRESH_WEIGHT, SEED, append_public, git, git_identity, host_identity, hsh, k, private_dir,
    read, read_jsonl, s1a, scan_tree, scrub_paths, sha, slug, utc, write_atomic, write_csv, write_private, write_public)

GATE, DECISION, BASE_COMMIT = "5-stage2-lease3", "D-117", "4235a31f7"
STAGE2 = REPO / "results/gate5_stage2_official_eval_20261228"
STUDY = STAGE2 / "lease3_dg_lcb_ruler_timing"
LEASES, LEASE_GLOB = STAGE2 / "reservation", "lease3*"
LEASE = LEASES / "lease3"
PRIVATE, PRIVATE_CACHE = STUDY / "private", STUDY / "private_cache"
RENDERED, COHORTS = PRIVATE / "cohorts", STUDY / "cohorts"
MANIFEST = COHORTS / "lease3_cohort_manifest.json"
PROTOCOL = STUDY / "protocol/lease3_protocol.json"
RECEIPTS, TIMING = STUDY / "receipts", STUDY / "timing"
BASELINE, TRIPWIRES = RECEIPTS / "read_only_baseline.json", RECEIPTS / "tripwire"
FINAL = STAGE2 / "final_report/lease3_attempt001"
RESUME = STUDY / "resume_state.json"
LEASE1 = STAGE2 / "lease1_sdar_llada"
LEASE1_FINAL = STAGE2 / "final_report/lease1_attempt001"

TARGET_HOURS, SOFT_CUTOFF_HOURS, WATCHDOG_HOURS, HARD_CAP_HOURS = (8.5, 10.5), 11.5, 12.3, 12.5
LOCK_MHZ = 1755
# Gate 2S-2 needed 520 to 645 s per arm for 65 prompts of 128K, so the 14 arms of the 130-prompt panel alone take about 4.5 h and all of the work about 12 h. The
# published arms therefore stop starting at 11.5 - 1.7 h; the timing suite comes next, and arms that are still missing run after it, if any time is left.
TIMING_RESERVE_HOURS = 1.7
PEER_LOCKS = Path("/media/volume/new-dllm/dyh/locks")       # lock files of the other user of this GPU (only their names are read)

# ------------------------------------------------------------------------------------------------ DiffusionGemma
WINDOW, CANVAS, TILE, MAX_CALLS = 131072, 256, 64, 48
GLOBAL, UNITS = (5, 11, 17, 23, 29), 32
STABLE = "a2:carry:r4"
CONTROLS = ("native_dense", "allkept_fa4")
STABLE_LONG = tuple(f"{STABLE}@{s}" for s in (95, 90, 85))
STABLE_SHORT = tuple(f"{STABLE}@{s}" for s in (50, 75))
SOTA_LONG = ("sota:mage@paper_k1024_d5", "sota:sparse_d@paper_r30", "sota:step_dllm@paper_d4", "sota:flashblock@tau2", "sota:risa@paper_def", "sota:blasst@paper_cal70")
SOTA_MATCHED = ("sota:sparse_d@nom95", "sota:step_dllm@nom95", "sota:blasst@cal95")
SOTA_SHORT = ("sota:mage@paper_k512_d5", "sota:sparse_d@paper_short", "sota:step_dllm@paper_short", "sota:flashblock@tau2", "sota:risa@paper_def", "sota:blasst@paper_cal50")
FULL, PIECEWISE = "FULL", "PIECEWISE"
K_MIN = {1: 1536, 2: 0}                                     # Option A floor in tokens, per track
LCB_CAP = 16384
PANELS = {
    "dg_ruler32k": dict(order=1, label="D4", cohort="dg_ruler32k", kind="ruler", track=1, n=130, thinking=False, arms={FULL: CONTROLS + STABLE_LONG, PIECEWISE: SOTA_LONG + SOTA_MATCHED}),
    "dg_ruler128k": dict(order=2, label="D5", cohort="dg_ruler128k", kind="ruler", track=1, n=130, thinking=False, arms={FULL: CONTROLS + STABLE_LONG, PIECEWISE: SOTA_LONG + SOTA_MATCHED}),
    "dg_lcb_v6": dict(order=3, label="D3", cohort="dg_lcb_v6", kind="lcb", track=2, n=175, thinking=True, arms={FULL: ("native_dense",) + STABLE_SHORT, PIECEWISE: SOTA_SHORT}),
}
# Frozen Algorithm-2 fit of BLASST for DiffusionGemma (Gate 1.15, asserted in ``gate2s2_common``). Its calibration file lies in a folder whose name is on the
# forbidden list, so the constants are used directly: c_s = alpha * exp(beta * s), lambda = min(1, c_s / length).
BLASST_ALPHA, BLASST_BETA = 138.1981573272403, 8.361909812835835
BLASST = {f"c{s}": BLASST_ALPHA * math.exp(BLASST_BETA * s / 100) for s in (50, 70, 95)}

# ------------------------------------------------------------------------------------------------ timing suite
LIVE_CORE = ("native_dense", "dense_fused", "allkept_fa4", "a4b:c2:r4@85", "a4b:c2:r4@90", "a4b:c2:r4@95")
LIVE_SOTA = ("sota:mage@paper_k1024_d2", "sota:sparse_d@paper_r30", "sota:step_dllm@paper_d4", "sota:flashblock@tau2", "sota:risa@paper_def", "sota:blasst@paper_cal70",
             "sota:sparse_d@nom95", "sota:step_dllm@nom95", "sota:blasst@cal95")
LIVE = {"sdar": ((1, 32768), (4, 32768), (8, 32768), (4, 65536), (8, 8192), (8, 16384)),
        "llada": ((1, 16384), (8, 16384), (1, 32768), (8, 32768), (8, 65536), (4, 131072), (8, 8192))}
PARETO_CELLS = {"sdar": ((8, 32768), (4, 65536)), "llada": ((8, 32768), (4, 131072))}     # here the published methods and the official kernels are timed too
DG_LENGTHS, DG_SKIPS = (4096, 8192, 16384, 32768, 65536, 90112, 131072), (.85, .90, .95)
DG_ATTENTION_CELLS = {"32K": 32768, "128K": 131072}

PUBLIC_FIELDS = ("idx", "task", "split_part", "difficulty", "prompt_len", "score", "N", "C", "N_over_C", "T", "eligible_tiles", "kept_tiles", "realized_skip",
                 "eff_kv_per_call", "eff_kv_per_canvas", "empty", "hit_cap", "wall_s")
GUARDS = dict(dense_vs_historical_pp=3.0, allkept_vs_dense_pp=1.0, dense_empty_fraction=0.05)


def arms_of(panel):
    return PANELS[panel]["arms"][FULL] + PANELS[panel]["arms"][PIECEWISE]


def kind_of(arm):
    return "control" if arm in CONTROLS else "sota" if arm.startswith("sota:") else "stable"


def skip_of(arm):
    """Requested skip rate of a Stable-dLLM arm: ``a2:carry:r4@95`` -> 0.95."""
    assert kind_of(arm) == "stable"
    return int(arm.rsplit("@", 1)[1]) / 100


def engine_arm(arm):
    """Name that ``gate5_stage1a_dg.request`` takes: ``None`` is the build's own dense attention."""
    return None if arm == "native_dense" else arm if arm == "allkept_fa4" else STABLE


def middle_truncate(ids, limit):
    """The standard rule of the long-context benchmarks: keep the first and the last half of the token budget."""
    if len(ids) <= limit:
        return list(ids)
    head = limit // 2
    return list(ids[:head]) + list(ids[len(ids) - (limit - head):])


# ------------------------------------------------------------------------------------------------ sealed data
SEALED = s2.SEALED
RECORD = dict(process=None, pid=None, installed=False, checked=0, opened=0, exposed_4k=0, markers=[], status="not started")


def markers(name):
    low = str(name).lower()
    return [m for m in SEALED + s2.OUT_OF_SCOPE if m in low]


def sealed_guard(*names):
    for name in names:
        if hit := markers(name):
            raise SystemExit(f"Gate 5 Stage 2 Lease 3 refuses sealed or out-of-scope material {name!r} (markers {hit})")
    return True


def own_audit(path):
    """This lease's audit file must be called ``sealed_reserve_audit.json``, which contains a marker; only that exact file is let through."""
    p = Path(os.path.abspath(path))
    return p.parent == FINAL and p.name.startswith(("sealed_reserve_audit.json", ".sealed_reserve_audit.json."))


def judge_open(path, record):
    """Count one opened file in ``record``; returns the markers that forbid it (the caller stores the record and raises)."""
    if not s2.data_file(path):
        return []
    record["checked"] += 1
    # the folder of Gate 2A-1 that holds BLASST's block-diffusion constants is called ...longbenchv2...; that word is refused only as a panel name
    hit = [] if own_audit(path) else [m for m in SEALED if m in str(path).lower()]
    if hit:
        record["opened"] += 1
        record["markers"] = sorted(set(record["markers"]) | set(hit))
    return hit


def tripwire(process=None):
    """Watch every file this process opens from now on. ``process``: name of its record in ``receipts/tripwire/``."""
    if RECORD["installed"]:
        return RECORD
    name = process or Path(sys.argv[0]).stem
    RECORD.update(process=f"{name}.{os.getpid()}", pid=os.getpid(), installed=True, status="running", started_utc=utc())

    def hook(event, args):
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            if hit := judge_open(os.fsdecode(args[0]), RECORD):
                save_tripwire("stopped")
                raise RuntimeError(f"sealed-data tripwire: a process of Lease 3 tried to open data with markers {hit}")
    save_tripwire("running")
    sys.addaudithook(hook)
    return RECORD


def save_tripwire(status="finished"):
    """Store the record of this process (written with ``os`` calls, so that it also works inside the hook)."""
    if not RECORD["installed"]:
        return None
    if RECORD["status"] != "stopped":
        RECORD["status"] = status
    RECORD["saved_utc"] = utc()
    TRIPWIRES.mkdir(parents=True, exist_ok=True)
    path = TRIPWIRES / f"{RECORD['process']}.json"
    tmp = f"{path}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.write(fd, (json.dumps(RECORD, indent=1) + "\n").encode())
    os.close(fd)
    os.replace(tmp, path)
    return path


def sealed_verdict(records):
    """``passed`` and ``opened`` from the tripwire records and nothing else. No records, a process without the hook, or one forbidden file: not passed."""
    records = list(records)
    opened = sum(int(r.get("opened", 0)) for r in records)
    passed = bool(records) and all(r.get("installed") is True and int(r.get("opened", 0)) == 0 and int(r.get("exposed_4k", 0)) == 0 for r in records)
    return dict(passed=passed, opened=opened, processes=len(records), files_checked=sum(int(r.get("checked", 0)) for r in records),
                without_hook=[r.get("process") for r in records if r.get("installed") is not True],
                offending=[dict(process=r.get("process"), opened=r["opened"], markers=r.get("markers", [])) for r in records if int(r.get("opened", 0))],
                ended_early=sorted(str(r.get("process")) for r in records if r.get("status") != "finished"))


def tripwire_records():
    return [read(p) for p in sorted(TRIPWIRES.glob("*.json"))]


def sealed_audit(records=None):
    """Content of ``sealed_reserve_audit.json``. ``passed`` and ``opened`` come from the records that the processes left, never from a constant (D-116)."""
    records = tripwire_records() if records is None else records
    return dict(sealed_verdict(records), gate=GATE, utc=utc(), sealed=["AIME26", "RULER-4K seed 20261215", "GraphWalks-45K parents"], markers=list(SEALED),
                rule="passed = there are records, every process had the hook installed, and the sum of ``opened`` over all of them is 0",
                method="every GPU, scoring, cohort and report process of this lease installs an audit hook before it opens data; the hook counts a forbidden file, stores its record and stops the process",
                records=[{x: r.get(x) for x in ("process", "installed", "checked", "opened", "exposed_4k", "markers", "status")} for r in records])


# ------------------------------------------------------------------------------------------------ frozen files
def read_only_paths():
    """Everything Lease 1 froze, plus Lease 1 itself."""
    own = tuple(sorted(str(p.relative_to(REPO)) for p in (REPO / "experiments").glob("gate5_stage2*.py") if not p.name.startswith("gate5_stage2_lease3")))
    results = tuple(f"{STAGE2.relative_to(REPO)}/{x}" for x in ("cohorts", "final_report/lease1_attempt001", "lease1_sdar_llada", "private", "protocol", "receipts", "reservation/lease1"))
    return tuple(dict.fromkeys(_LEASE1_PATHS() + own + ("tests/test_gate5_stage2.py",) + results))


def lease_hours(lease=None):
    """GPU hours of Lease 3 so far (a second reservation of this lease would be ``lease3_*`` and also counts)."""
    now, total = datetime.now().timestamp(), 0.
    for d in sorted(LEASES.glob(LEASE_GLOB)):
        lf = d / "lease.json"
        if not lf.exists():
            continue
        begin = datetime.fromisoformat(read(lf)["started_utc"]).timestamp()
        ended, failed = d / "released.json", d / "failure.json"
        total += float(read(ended)["elapsed_seconds"]) if ended.exists() else (float(read(failed)["time"]) if failed.exists() else now) - begin
    return total / 3600


def current_lease():
    held = [d for d in sorted(LEASES.glob(LEASE_GLOB)) if (d / "lease.json").exists() and not (d / "failure.json").exists()]
    return held[-1] if held else LEASE


_LEASE1_PATHS = s2.read_only_paths


def bind_study():
    """Point the Lease 1 module at this lease; its own ``bind_study`` then re-points the older ones. Call again after importing an earlier gate's module."""
    for name in ("GATE", "DECISION", "STUDY", "LEASES", "LEASE", "PRIVATE", "PRIVATE_CACHE", "RENDERED", "COHORTS", "MANIFEST", "PROTOCOL", "RECEIPTS", "BASELINE", "FINAL",
                 "TARGET_HOURS", "SOFT_CUTOFF_HOURS", "WATCHDOG_HOURS", "HARD_CAP_HOURS", "sealed_guard", "read_only_paths", "lease_hours", "current_lease", "tripwire"):
        setattr(s2, name, globals()[name])
    s2.bind_study()


def overlay_paths():
    """Import torch, triton, vLLM and openai from the pinned overlay, here and in child processes (vLLM inspects the model class in one). Call before torch is imported."""
    assert "torch" not in sys.modules, "torch was imported before the overlay was on the path"
    first = [PIN_OVERLAY, str(Path(PIN_OVERLAY) / "nvidia_cutlass_dsl/dsl_packages")]
    for x in reversed(first):
        if x in sys.path:
            sys.path.remove(x)
        sys.path.insert(1, x)
    os.environ["PYTHONPATH"] = ":".join([*first, str(REPO), str(REPO / "src")])


def lease_env():
    """Environment of a GPU worker: the private MPS service of this lease and this lease's caches."""
    bind_study()
    k.lease_env()


def cpu_env():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", HF_MODULES_CACHE=str(PRIVATE_CACHE / "hf_modules"))


def checkpoint(stop_hours=WATCHDOG_HOURS):
    """Raise ``TimeoutError`` when the lease has reached ``stop_hours`` or a release was requested."""
    if lease_hours() >= stop_hours or (current_lease() / "release_requested.json").exists():
        raise TimeoutError(f"Lease 3 reached {lease_hours():.3f} h (limit {stop_hours} h) or a release was requested")


def frozen_protocol():
    p = read(PROTOCOL)
    assert p.get("status") == "frozen", "GPU work needs the frozen protocol"
    return p


def stamp():
    return dict(gate=GATE, decision=DECISION, utc=utc(), lease_hours=round(lease_hours(), 4), **git_identity())


def take_baseline():
    """State of the frozen paths before this lease writes anything. Tracked files: Git status and diff counts. Untracked files: hash of the listing of names,
    sizes and times; their contents are not read, because some of them are sealed."""
    assert not BASELINE.exists(), "the baseline exists"
    private_dir(PRIVATE)
    state, loose = k.read_only_state(), s2.untracked_state()
    write_private(PRIVATE / "read_only_untracked.json", loose)
    write_public(BASELINE, dict(state, untracked_files=len(loose), untracked_listing_sha256=hsh("\n".join(loose)), **stamp(),
                                rule="taken before this lease wrote any result; edits listed here belong to others; contents of untracked files are not read, because some are sealed"))


rel = k.rel
bind_study()


if __name__ == "__main__":
    assert sys.argv[1:] == ["baseline"], "usage: gate5_stage2_lease3_common.py baseline (once)"
    os.umask(0o022)
    head = git("rev-parse", "HEAD").strip()
    assert head.startswith(BASE_COMMIT), f"HEAD is {head}, expected {BASE_COMMIT}"
    take_baseline()
    print(json.dumps({a: b if a != "numstat" else len(b) for a, b in read(BASELINE).items()}, indent=1)[:3000])
