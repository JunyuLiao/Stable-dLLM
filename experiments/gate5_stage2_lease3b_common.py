"""Gate 5 Stage 2, Lease 3B (D-120) shared configuration: the last four LiveCodeBench arms of DiffusionGemma, on host ``mpk``.

The code of Lease 3 is reused, not copied: ``bind`` re-points ``gate5_stage2_lease3_common`` (and through it the older modules) in memory at this
lease's folders, clock, limits and GPU. No file of an earlier lease is edited. Lease 3's prompts and its cohort manifest stay where they are and are only read.

Four things of Lease 3 would be wrong here and are replaced on purpose:
* its reservation pattern ``lease3*`` also matches ``lease3b``, and its clock would start at 11.374 h;
* its GPU and package overlay are those of host 126;
* ``checkpoint`` keeps the 12.3 h limit as a default argument;
* its scoring process imports Lease 3's own configuration and would write into Lease 3's folders. ``gate5_stage2_lease3b_score`` is started instead.

Besides Lease 3's sealed-data tripwire, every process gets ``write_guard``: a file opened for writing inside the repository must lie in this lease's folders.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"                 # child processes must not leave byte code in frozen folders either
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate5_stage2_common as s2  # noqa: E402
from experiments import gate5_stage2_lease3_common as c3  # noqa: E402
from experiments.gate5_stage2_lease3_common import (  # noqa: E402,F401  (re-exported)
    BOOT_DRAWS, BOOT_SEED, PANELS, PIECEWISE, PIN_PYTHON, SEED, append_public, git, git_identity, hsh, k, kind_of, private_dir, read, read_jsonl, sealed_verdict, sha, slug,
    utc, write_atomic, write_csv, write_private, write_public, scrub_paths)

GATE, DECISION, BASE_COMMIT, BRANCH = "5-stage2-lease3b", "D-120", "a3db3660a", "mpk/gate5-stage2-lease3b"
HOSTNAME, GPU_UUID = "mpk", "GPU-c7326dfa-a04b-3ff0-9345-8442439e70ba"
GPU_UUID_126 = "GPU-1ef41b0c-39fa-fea6-ec30-392d06c5e0ee"
PIN_OVERLAY = "/home/exouser/ljy/v31_env_20261005/lib/python3.12/site-packages"

STAGE2 = REPO / "results/gate5_stage2_official_eval_20261228"
STUDY = STAGE2 / "lease3b_dg_lcb_tail"
LEASES, LEASE_GLOB = STAGE2 / "reservation", "lease3b*"
LEASE = LEASES / "lease3b_attempt002"                       # ``lease3b`` is the first try: it failed before it touched the GPU and is kept
PRIVATE, PRIVATE_CACHE = STUDY / "private", STUDY / "private_cache"
PROTOCOL = STUDY / "protocol/lease3b_protocol.json"
RECEIPTS = STUDY / "receipts"
BASELINE, TRIPWIRES = RECEIPTS / "read_only_baseline.json", RECEIPTS / "tripwire"
PARITY = RECEIPTS / "lease3b_cross_host_parity.json"
FINAL = STAGE2 / "final_report/lease3b_attempt001"
WRITABLE = (STUDY, LEASES / "lease3b", LEASE, FINAL)

# Lease 3, only read
LEASE3 = STAGE2 / "lease3_dg_lcb_ruler_timing"
LEASE3_FINAL = STAGE2 / "final_report/lease3_attempt001"
LEASE3_TRIPWIRES = LEASE3 / "receipts/tripwire"
LEASE3_GPU_HOURS = 11.374

TARGET_HOURS, SOFT_CUTOFF_HOURS, WATCHDOG_HOURS, HARD_CAP_HOURS = (3.0, 4.0), 5.0, 5.8, 6.0
GPU_MEMORY_UTILIZATION = 0.88                               # as in Lease 2 on this host; the cache size is fixed at 6 GiB either way

PANEL = "dg_lcb_v6"
ARMS = ("sota:step_dllm@paper_short", "sota:flashblock@tau2", "sota:risa@paper_def", "sota:blasst@paper_cal50")
LEASE3_ARMS = ("native_dense", "a2:carry:r4@50", "a2:carry:r4@75", "sota:mage@paper_k512_d5", "sota:sparse_d@paper_short")
PARITY_DENSE_ITEMS, PARITY_SPARSE_ARM, PARITY_SPARSE_ITEMS = 10, "sota:sparse_d@paper_short", (0, 1)
PARITY_SPARSE_FIELDS = ("N", "C", "T", "score", "eligible_tiles", "kept_tiles", "eff_kv_per_call")


# ------------------------------------------------------------------------------------------------ paths
def public_path(panel, arm):
    """Public per-item numbers of an arm: the four arms of this lease here, everything else in Lease 3's folder."""
    root = STUDY if panel == PANEL and arm in ARMS else LEASE3
    return root / "dg" / panel / f"{slug(arm)}.jsonl"


def host_of(panel, arm):
    return HOSTNAME if panel == PANEL and arm in ARMS else "126"


def complete_panels():
    """All 37 arms of DiffusionGemma's three panels in the order of the work order: ``{panel: {arm: rows}}``. Stops if an arm or an item is missing."""
    out = {}
    for panel, spec in PANELS.items():
        out[panel] = {}
        for arm in c3.arms_of(panel):
            rows = read_jsonl(public_path(panel, arm))
            assert [r["idx"] for r in rows] == list(range(spec["n"])), f"{panel} {arm}: {len(rows)} of {spec['n']} items"
            out[panel][arm] = rows
    return out


def read_only_paths():
    """Everything the earlier leases froze, plus Leases 1, 2 and 3 themselves with their code and tests."""
    code = sorted(str(p.relative_to(REPO)) for d, pattern in (("experiments", "gate5_stage2*.py"), ("tests", "test_gate5_stage2*.py")) for p in (REPO / d).glob(pattern) if "lease3b" not in p.name)
    results = sorted(str(p.relative_to(REPO)) for d in (STAGE2, STAGE2 / "final_report", LEASES) for p in d.iterdir()
                     if p not in (STUDY, LEASE, FINAL, FINAL.parent, LEASES) and "lease3b" not in p.name)
    return tuple(dict.fromkeys((*c3._LEASE1_PATHS(), *code, "scripts/gpu_reservation.py", *results)))


# ------------------------------------------------------------------------------------------------ binding
def host_identity():
    return dict(hostname=socket.gethostname(), gpu_uuid=GPU_UUID, runtime_mode="exclusive_process_private_mps")


def stamp():
    return dict(gate=GATE, decision=DECISION, utc=utc(), hostname=socket.gethostname(), gpu_uuid=GPU_UUID, lease_hours=round(lease_hours(), 4), **git_identity())


def use_local_gpu():
    """Replace host 126's GPU and overlay path in every module of ``experiments`` that is loaded."""
    for name, mod in list(sys.modules.items()):
        if name.startswith("experiments."):
            for attr in ("GPU_UUID", "GPU"):
                if getattr(mod, attr, None) == GPU_UUID_126:
                    setattr(mod, attr, GPU_UUID)
            if "v31_env_20261005" in str(getattr(mod, "PIN_OVERLAY", "")):
                mod.PIN_OVERLAY = PIN_OVERLAY


def bind():
    """Point Lease 3's module at this lease; its own ``bind_study`` then re-points the older ones."""
    for name in ("GATE", "DECISION", "BASE_COMMIT", "STUDY", "LEASES", "LEASE_GLOB", "LEASE", "PRIVATE", "PRIVATE_CACHE", "PROTOCOL", "RECEIPTS", "BASELINE", "TRIPWIRES", "FINAL", "GPU_UUID",
                 "PIN_OVERLAY", "TARGET_HOURS", "SOFT_CUTOFF_HOURS", "WATCHDOG_HOURS", "HARD_CAP_HOURS", "read_only_paths", "host_identity", "stamp"):
        setattr(c3, name, globals()[name])
    c3.TIMING, c3.RESUME, c3.TIMING_RESERVE_HOURS, c3.PEER_LOCKS = STUDY / "timing", STUDY / "resume_state.json", 0., None
    c3.checkpoint.__defaults__ = (WATCHDOG_HOURS,)
    s2.host_identity = host_identity
    use_local_gpu()
    c3.bind_study()


def reservations():
    """Folders of all reservation attempts of this lease; the clock counts every one of them."""
    return sorted(LEASES.glob(LEASE_GLOB))


def lease_hours():
    """GPU hours of Lease 3B alone."""
    return c3.lease_hours()


def lease_env():
    bind()
    c3.lease_env()


def cpu_env():
    c3.cpu_env()


# ------------------------------------------------------------------------------------------------ guards
def judge_write(path, flags):
    """Whether opening ``path`` with ``flags`` would write inside the repository but outside this lease's folders."""
    if not isinstance(flags, int) or not flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
        return False
    p = Path(os.path.abspath(path))
    return p.is_relative_to(REPO) and not any(p.is_relative_to(d) for d in WRITABLE)


def write_guard():
    def hook(event, args):
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)) and judge_write(os.fsdecode(args[0]), args[2]):
            raise RuntimeError(f"Lease 3B must not write {os.fsdecode(args[0])!r}: it lies outside this lease's folders")
    sys.addaudithook(hook)


def tripwire(process):
    """Lease 3's sealed-data hook with its record in this lease's ``receipts/tripwire/``, plus the write guard."""
    if not c3.RECORD["installed"]:
        assert c3.TRIPWIRES == TRIPWIRES or not c3.TRIPWIRES.is_relative_to(LEASE3), "the tripwire still points at Lease 3"
        c3.tripwire(process)
        write_guard()
    return c3.RECORD


def save_tripwire(status="finished"):
    return c3.save_tripwire(status)


def tripwire_records():
    """The records that the processes of Lease 3 and of Lease 3B left, each with its lease."""
    return [dict(read(p), lease=lease) for lease, d in (("lease3", LEASE3_TRIPWIRES), ("lease3b", TRIPWIRES)) for p in sorted(d.glob("*.json"))]


def sealed_audit(records=None):
    """``sealed_reserve_audit.json`` over both leases. ``passed`` and ``opened`` come from the records alone (D-116); no record of one of the leases: not passed."""
    records = tripwire_records() if records is None else list(records)
    by = {x: sealed_verdict([r for r in records if r.get("lease") == x]) for x in ("lease3", "lease3b")}
    whole = sealed_verdict(records)
    keys = ("passed", "opened", "processes", "files_checked")
    return dict(whole, passed=whole["passed"] and all(v["passed"] for v in by.values()), by_lease={x: {y: v[y] for y in keys} for x, v in by.items()}, gate=GATE, utc=utc(),
                sealed=["AIME26", "RULER-4K seed 20261215", "GraphWalks-45K parents"], markers=list(c3.SEALED),
                rule="passed = both leases left records, every process had the hook installed, and the sum of ``opened`` over all of them is 0",
                method="every GPU, scoring, protocol, reservation and report process installs an audit hook before it opens data; the hook counts a forbidden file, stores its record and stops the process",
                records=[{x: r.get(x) for x in ("lease", "process", "installed", "checked", "opened", "exposed_4k", "markers", "status")} for r in records])


# ------------------------------------------------------------------------------------------------ frozen files
def take_baseline():
    """State of the frozen paths before this lease writes a result (see ``c3.take_baseline``: contents of untracked files are not read, because some are sealed)."""
    c3.take_baseline()
    rec = read(BASELINE)
    print(json.dumps({a: b if a != "numstat" else len(b) for a, b in rec.items()}, indent=1)[:1500])


bind()


if __name__ == "__main__":
    assert sys.argv[1:] == ["baseline"], "usage: gate5_stage2_lease3b_common.py baseline (once)"
    os.umask(0o022)
    from experiments import gate5_stage2_lease3b_common as c    # the bound module, not this ``__main__`` copy
    c.cpu_env()
    c.tripwire("baseline")
    c.take_baseline()
    c.save_tripwire()
