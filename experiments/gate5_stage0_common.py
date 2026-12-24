"""Gate 5 Stage 0 (D-104) shared configuration: dense-only feasibility, thinking-length and GPU-cost probe.

The study paths, lease clock and guards of ``gate2k_common`` are re-pointed at this study at run time (no earlier file is
edited), so the frozen Gate 2 harnesses are reused as they are. ``sealed_guard`` always refuses AIME26, RULER-4K
(seed 20261215) and the GraphWalks parents rows.
"""
from __future__ import annotations

import hashlib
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
    ALWAYS_SEALED, GPU_UUID, append_public, git, git_identity, load_jsonl, private_dir, read, scan_tree, scrub_paths, utc,
    write_csv, write_private, write_public)

GATE, DECISION = "5-stage0", "D-104"
STUDY = REPO / "results/gate5_stage0_feasibility_20261224"
LEASE = STUDY / "reservation/attempt001"
PRIVATE, PRIVATE_CACHE = STUDY / "private", STUDY / "private_cache"
DATA, RENDERED, SHARDS = PRIVATE / "data", PRIVATE / "cohorts", PRIVATE / "shards"
PROTOCOL = STUDY / "protocol/gate5_stage0_protocol.json"
RECEIPTS = STUDY / "receipts"
BASELINE = RECEIPTS / "read_only_baseline.json"
PROBE = STUDY / "probe/attempt001"
FINAL = STUDY / "final_report/attempt001"
TARGET_HOURS, SOFT_CUTOFF_HOURS, WATCHDOG_HOURS, HARD_CAP_HOURS = (1.5, 2.0), 2.5, 2.8, 3.0

MODELS = ("sdar", "llada", "dg")
WINDOW = {"sdar": 32768, "llada": 131072, "dg": 131072}
RESERVE = {"sdar": 64, "llada": 64, "dg": 512}             # block rounding (b = 32) / canvas look-ahead (b = 256)
PANELS = ("lbv1", "lbv1_raw", "math", "lcb", "aime")
CAPS = {"math": dict(sdar=16384, llada=8192, dg=16384), "lcb": dict(sdar=16384, llada=8192, dg=16384),
        "aime": dict(sdar=16384, llada=8192, dg=24576)}
TIMING_CAP = dict(sdar=2048, llada=2048, dg=8192)
DENSE = dict(sdar="native_dense", llada="native_dense", dg="dense_full_fix51994")
STABLE = dict(sdar="a4b:c2:r4", llada="a4b:c2:r4", dg="a2:carry:r4")
MAGE = dict(sdar="sota:mage@paper_k1024_d2", llada="sota:mage@paper_k1024_d2", dg="sota:mage@paper_k1024")
SPARSED = "sota:sparse_d@paper_r30"
SEED = 42


def sealed_guard(*names):
    for name in names:
        hit = [m for m in ALWAYS_SEALED if m in str(name).lower()]
        if hit:
            raise SystemExit(f"Gate 5 Stage 0 refuses sealed material {name!r} (markers {hit})")
    return True


def read_only_paths():
    prior = sorted(f"results/{p.name}" for p in (REPO / "results").iterdir()
                   if p.is_dir() and p.name.startswith("gate") and not p.name.startswith("gate5_stage0"))
    frozen = sorted(str(p.relative_to(REPO)) for p in (REPO / "experiments").glob("gate*.py")
                    if not p.name.startswith("gate5_stage0"))
    from experiments.gate2j_common import FROZEN_FILES
    return tuple(dict.fromkeys(tuple(FROZEN_FILES) + tuple(frozen) + tuple(prior) + ("src", "paper", "Global_Supervisor")))


for _name, _value in dict(
        STUDY=STUDY, LEASE=LEASE, PRIVATE=PRIVATE, PRIVATE_CACHE=PRIVATE_CACHE, RENDERED=RENDERED, PROTOCOL=PROTOCOL,
        RECEIPTS=RECEIPTS, BASELINE=BASELINE, S1=PROBE, S2=PROBE, S3=PROBE, FINAL=FINAL, TARGET_HOURS=TARGET_HOURS,
        SOFT_CUTOFF_HOURS=SOFT_CUTOFF_HOURS, WATCHDOG_HOURS=WATCHDOG_HOURS, HARD_CAP_HOURS=HARD_CAP_HOURS,
        sealed_guard=sealed_guard, read_only_paths=read_only_paths).items():
    setattr(k, _name, _value)
lease_hours, lease_env, bind, rel = k.lease_hours, k.lease_env, k.bind, k.rel
read_only_clean, read_only_state, assert_read_only, frozen_protocol = \
    k.read_only_clean, k.read_only_state, k.assert_read_only, k.frozen_protocol


def checkpoint(stop_hours=SOFT_CUTOFF_HOURS):
    return k.checkpoint(stop_hours, LEASE)


def hsh(text):
    return hashlib.sha256(text.encode()).hexdigest()


def item_key(panel, item_id):
    return hsh(f"gate5s0:{panel}:{item_id}")[:16]


def cohort(panel, model):
    """Private rendered rows of one probe panel (digest checked against the public manifest)."""
    sealed_guard(panel)
    path = RENDERED / f"{panel}.{model}.json"
    want = read(STUDY / "cohorts/probe_manifest.json")["panels"][panel][model]["file_sha256"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == want, "render drifted from its manifest"
    return read(path)


if __name__ == "__main__":
    assert sys.argv[1:] == ["baseline"] and not BASELINE.exists(), "usage: gate5_stage0_common.py baseline (once)"
    write_public(BASELINE, dict(read_only_state(), utc=utc(), **git_identity(),
                                rule="taken before this gate changed any file; edits listed here belong to others"))
    print(json.dumps({a: b if a != "numstat" else len(b) for a, b in read(BASELINE).items()}, indent=1))
