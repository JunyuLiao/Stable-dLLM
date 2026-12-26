"""Gate 5 Stage 1A (D-106) shared configuration: native Hopper kernels, shared serving backbone, compiled Stage 2 runner.

Like the earlier gates, the study paths, lease clock and guards of ``gate2k_common`` are re-pointed at this study at run
time, so no earlier file is edited. Everything here runs on synthetic states or on prompts that earlier gates already
examined; ``sealed_guard`` refuses AIME26, RULER-4K (seed 20261215) and the GraphWalks parents rows.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2k_common as k  # noqa: E402
from experiments.gate2k_common import (  # noqa: E402,F401  (re-exported)
    ALWAYS_SEALED, GPU_UUID, LOCK_MHZ, PIN_OVERLAY, PIN_PYTHON, append_csv, append_public, git, git_identity, load_jsonl,
    private_dir, read, scan_tree, scrub_paths, utc, write_csv, write_private, write_public)

GATE, DECISION = "5-stage1a", "D-106"
STUDY = REPO / "results/gate5_stage1a_kernel_opt_20261225"
LEASES = STUDY / "reservation"
LEASE = max(LEASES.glob("attempt*"), default=LEASES / "attempt001")       # the newest lease; hours of earlier ones still count
PRIVATE, PRIVATE_CACHE = STUDY / "private", STUDY / "private_cache"
PROTOCOL = STUDY / "protocol/gate5_stage1a_protocol.json"
RECEIPTS = STUDY / "receipts"
BASELINE = RECEIPTS / "read_only_baseline.json"
FINAL = STUDY / "final_report/attempt001"
TARGET_HOURS, SOFT_CUTOFF_HOURS, WATCHDOG_HOURS, HARD_CAP_HOURS = (10.0, 15.0), 16.0, 17.6, 18.0
AMENDMENT = STUDY / "protocol/amendment_convergence_check.json"           # the outcome of the check at 16 h: go on until then, and why
if AMENDMENT.exists():
    SOFT_CUTOFF_HOURS = min(json.loads(AMENDMENT.read_text())["continue_until_hours"], WATCHDOG_HOURS)

BLOCK, D = 32, 128
SHAPE = {"sdar": dict(NH=32, NKV=8, L=36, H=4096, VOCAB=151936, PAIRS=64, THETA=1e6, MAXPOS=32768),
         "llada": dict(NH=16, NKV=4, L=20, H=2048, VOCAB=157184, PAIRS=32, THETA=3e6, MAXPOS=131072)}
CELLS = {"sdar": ((1, 32768), (4, 32768), (8, 32768), (4, 65536)),
         "llada": ((1, 32768), (4, 32768), (8, 32768), (8, 65536), (4, 131072)),
         "dg": (16384, 32768, 45056, 65536, 90112, 131072)}


SEALED = tuple(dict.fromkeys((*ALWAYS_SEALED, "parents")))              # no GraphWalks "parents" rows of any length


def sealed_guard(*names):
    for name in names:
        hit = [m for m in SEALED if m in str(name).lower()]
        if hit:
            raise SystemExit(f"Gate 5 Stage 1A refuses sealed material {name!r} (markers {hit})")
    return True


def read_only_paths():
    prior = sorted(f"results/{p.name}" for p in (REPO / "results").iterdir()
                   if p.is_dir() and p.name.startswith("gate") and p.name != STUDY.name)
    frozen = sorted(str(p.relative_to(REPO)) for p in (REPO / "experiments").glob("gate*.py")
                    if not p.name.startswith("gate5_stage1a"))
    from experiments.gate2j_common import FROZEN_FILES
    return tuple(dict.fromkeys(tuple(FROZEN_FILES) + tuple(frozen) + tuple(prior) + ("src", "paper", "Global_Supervisor")))


def lease_hours(lease=None):
    """GPU hours used by this study so far: earlier leases in full plus the running one."""
    from datetime import datetime
    now, total = datetime.now().timestamp(), 0.
    for d in sorted(LEASES.glob("attempt*")):
        begin = datetime.fromisoformat(read(d / "lease.json")["started_utc"]).timestamp()
        ended = d / "released.json"
        failed = d / "failure.json"
        total += read(ended)["elapsed_seconds"] if ended.exists() else (read(failed)["time"] if failed.exists() else now) - begin
    return total / 3600


for _name, _value in dict(
        STUDY=STUDY, LEASE=LEASE, PRIVATE=PRIVATE, PRIVATE_CACHE=PRIVATE_CACHE, RENDERED=PRIVATE / "cohorts",
        PROTOCOL=PROTOCOL, RECEIPTS=RECEIPTS, BASELINE=BASELINE, S1=STUDY / "stage1", S2=STUDY / "stage2",
        S3=STUDY / "stage3", FINAL=FINAL, TARGET_HOURS=TARGET_HOURS, SOFT_CUTOFF_HOURS=SOFT_CUTOFF_HOURS,
        WATCHDOG_HOURS=WATCHDOG_HOURS, HARD_CAP_HOURS=HARD_CAP_HOURS, sealed_guard=sealed_guard,
        read_only_paths=read_only_paths, lease_hours=lease_hours).items():
    setattr(k, _name, _value)
k.checkpoint.__defaults__ = SOFT_CUTOFF_HOURS, None                     # earlier harnesses that this gate runs keep its limit, not that of Gate 2K
lease_env, bind, rel = k.lease_env, k.bind, k.rel
read_only_clean, read_only_state, assert_read_only = k.read_only_clean, k.read_only_state, k.assert_read_only


def checkpoint(stop_hours=SOFT_CUTOFF_HOURS):
    return k.checkpoint(stop_hours, LEASE)


_TIMED = {}


def write_timed(path, clock, **body):
    """Results measured under the clock lock; written again by ``finish_timed`` with the record of the clock reset."""
    _TIMED[path] = clock, body
    write_public(path, scrub_paths(dict(gate=GATE, status="partial", **body, clock=clock, utc=utc(), lease_hours=round(lease_hours(), 4), **git_identity())),
                 exist_ok=True)


def finish_timed():
    for path in _TIMED:
        write_public(path, scrub_paths(dict(read(path), status="complete", clock=_TIMED[path][0])), exist_ok=True)


def frozen_protocol():
    p = read(PROTOCOL)
    assert p.get("status") == "frozen", "GPU work needs the frozen protocol"
    return p


if __name__ == "__main__":
    assert sys.argv[1:] == ["baseline"] and not BASELINE.exists(), "usage: gate5_stage1a_common.py baseline (once)"
    os.umask(0o022)
    write_public(BASELINE, dict(read_only_state(), utc=utc(), **git_identity(),
                                rule="taken before this gate changed any file; edits listed here belong to others"))
    print(json.dumps({a: b if a != "numstat" else len(b) for a, b in read(BASELINE).items()}, indent=1))
