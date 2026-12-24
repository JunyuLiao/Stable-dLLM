"""Gate 2K (D-099) shared configuration: theory verification, gap-closing measurements and live-timing repair.

This module owns the study paths, the lease clock, the contamination guard and the read-only guard, and re-points the
read-only Gate 2J / 2I / 2M helper modules at this study (``bind``), so their runners are reused without edits.

Guard. ``sealed_guard`` always refuses AIME26, RULER-4K (seed 20261215) and the GraphWalks-45K parents. Everything this
gate runs was already opened by an earlier gate, so every result here is a diagnostic on previously examined items.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2i_common as g2i  # noqa: E402
from experiments import gate2j_common as g2j  # noqa: E402
from experiments import gate2m_common as g2m  # noqa: E402
from experiments.gate2j_common import (  # noqa: E402,F401  (re-exported)
    GPU_UUID, LAYERS, LOCK_MHZ, MASK_ID, PIN_OVERLAY, PIN_PYTHON, append_public, finite, forbidden_keys_in, git,
    load_jsonl, paired_bootstrap, private_dir, read, scan_tree, scrub_paths, utc, write_csv, write_private,
    write_public)

STUDY = REPO / "results/gate2k_paper_hardening_20261223"
LEASE = STUDY / "reservation/attempt001"
PRIVATE = STUDY / "private"
PRIVATE_CACHE = STUDY / "private_cache"
RENDERED = PRIVATE / "cohorts"
PROTOCOL = STUDY / "protocol/gate2k_protocol.json"
RECEIPTS = STUDY / "receipts"
BASELINE = RECEIPTS / "read_only_baseline.json"
S1, S2, S3 = STUDY / "stage1", STUDY / "stage2", STUDY / "stage3"
FINAL = STUDY / "final_report/attempt001"
THEORY = STUDY / "theory"

TARGET_HOURS = (5.0, 7.0)
SOFT_CUTOFF_HOURS, WATCHDOG_HOURS, HARD_CAP_HOURS = 7.5, 8.2, 8.5
GAP_MS = 150.
BOOT_DRAWS, BOOT_SEED = 10_000, 20261223
LOCKED = {"sdar": "a4b:c2:r4", "llada": "a4b:c2:r4", "dg": "a2:carry:r4"}
THETA = {"sdar": 0.9, "llada": 0.5}

ALWAYS_SEALED = ("ruler4k", "ruler_4k", "ruler-4k", "4k_unseen", "unseen_4k", "20261215", "45k_parents", "45k/parents",
                 "45k-parents", "gw45k_par", "aime26", "aime_26", "sealed_reserve", "sdar_gt32k", "90k_parents",
                 "90k_bfs")


def sealed_guard(*names):
    for name in names:
        low = str(name).lower()
        hit = [m for m in ALWAYS_SEALED if m in low]
        if hit:
            raise SystemExit(f"Gate 2K refuses sealed material {name!r} (markers {hit})")
    return True


# ------------------------------------------------------------------------------------------------ provenance
def git_identity():
    return g2j.git_identity()


def read_only_paths():
    prior = tuple(sorted(f"results/{p.name}" for p in (REPO / "results").iterdir()
                         if p.is_dir() and p.name.startswith("gate") and not p.name.startswith("gate2k_")))
    frozen = tuple(sorted(str(p.relative_to(REPO)) for p in (REPO / "experiments").glob("gate*.py")
                          if not p.name.startswith("gate2k_")))
    return tuple(dict.fromkeys(tuple(g2j.FROZEN_FILES) + frozen + prior + ("src", "paper", "Global_Supervisor")))


def read_only_state():
    exist = [p for p in read_only_paths() if (REPO / p).exists()]
    status = [x for x in git("status", "--porcelain", "--untracked-files=no", "--", *exist).splitlines() if x.strip()]
    return dict(paths_checked=len(exist), changed=sorted(status), numstat=sorted(git("diff", "HEAD", "--numstat", "--",
                                                                                     *exist).splitlines()))


def read_only_clean():
    """Frozen paths against the snapshot taken before this gate wrote anything (``receipts/read_only_baseline.json``).
    Edits that other people had pending at that time are listed, not hidden."""
    now, base = read_only_state(), read(BASELINE)
    return dict(paths_checked=now["paths_checked"], unchanged=now["changed"] == base["changed"] and now["numstat"] ==
                base["numstat"], pending_before_this_gate=base["changed"],
                new_changes=sorted(set(now["changed"]) - set(base["changed"])))


def assert_read_only():
    """Stop when frozen code or an earlier result changed since the baseline. ``Global_Supervisor/`` and ``paper/`` are
    documents that no runner reads and other people edit; a new edit there is recorded in the receipts, not fatal."""
    rec, base = read_only_clean(), read(BASELINE)
    now = read_only_state()
    fresh = [x for k in ("changed", "numstat") for x in set(now[k]) ^ set(base[k])
             if not any(d in x for d in ("Global_Supervisor/", "paper/"))]
    if fresh:
        raise AssertionError(f"frozen inputs changed since the Gate 2K baseline: {sorted(fresh)}")
    return dict(rec, unchanged=True, documents_edited_by_others=not rec["unchanged"])


# ------------------------------------------------------------------------------------------------ lease clock
def lease_hours(lease=None):
    started = datetime.fromisoformat(read(Path(lease or LEASE) / "lease.json")["started_utc"])
    return (datetime.now(timezone.utc) - started).total_seconds() / 3600


def checkpoint(stop_hours=SOFT_CUTOFF_HOURS, lease=None):
    lease = Path(lease or LEASE)
    if lease_hours(lease) >= min(stop_hours, SOFT_CUTOFF_HOURS) or (lease / "release_requested.json").exists():
        raise TimeoutError(f"Gate 2K cutoff reached ({lease_hours(lease):.3f} h >= {stop_hours} h)")


def bind_caches():
    for env, leaf in (("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                      ("CUDA_CACHE_PATH", "cuda"), ("HF_MODULES_CACHE", "hf_modules"), ("VLLM_CACHE_ROOT", "vllm")):
        os.environ[env] = str(PRIVATE_CACHE / leaf)


def lease_env():
    from scripts.gpu_reservation import environment
    os.environ.update(environment(LEASE), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    bind_caches()


def rel(path):
    return str(Path(path).resolve().relative_to(REPO))


def run_key(out):
    return "_".join(Path(out).resolve().relative_to(STUDY).parts)


def frozen_protocol():
    p = read(PROTOCOL)
    assert p.get("status") == "frozen", "Gate 2K GPU work needs the frozen protocol"
    return p


# ------------------------------------------------------------------------------------------------ rebinding
def bind():
    """Re-point the Gate 2J, 2I and 2M helper modules at this study. Call before importing any of their runners: those
    read paths, lease clock and guards from the helper modules at call time."""
    ours = dict(STUDY=STUDY, LEASE=LEASE, PRIVATE=PRIVATE, PRIVATE_CACHE=PRIVATE_CACHE, PROTOCOL=PROTOCOL,
                RECEIPTS=RECEIPTS, FINAL=FINAL, TARGET_HOURS=TARGET_HOURS, SOFT_CUTOFF_HOURS=SOFT_CUTOFF_HOURS,
                WATCHDOG_HOURS=WATCHDOG_HOURS, HARD_CAP_HOURS=HARD_CAP_HOURS, sealed_guard=sealed_guard,
                lease_hours=lease_hours, checkpoint=checkpoint, lease_env=lease_env, bind_caches=bind_caches,
                read_only_clean=read_only_clean, read_only_paths=read_only_paths, run_key=run_key, rel=rel)
    for mod in (g2j, g2i, g2m):
        for k, v in ours.items():
            if hasattr(mod, k):
                setattr(mod, k, v)
    g2j.STAGE1 = g2j.STAGE1_DEV = g2j.STAGE2 = g2j.STAGE3 = S1
    g2i.STAGE1, g2i.STAGE2, g2i.STAGE3, g2i.STAGE4 = S1, S1, S2, S3
    for mod in (g2j, g2i):
        for k in ("dev_guard", "unseen_or_dev_guard", "post_lock_guard", "unseen_guard"):
            if hasattr(mod, k):
                setattr(mod, k, sealed_guard)
    # Gate 3's own check compares with HEAD, so it also rejects edits the supervisor had pending before this gate began.
    from experiments import gate3_common as g3
    g2m.assert_read_only = g3.assert_read_only = assert_read_only
    return g2j


def append_csv(path, rows):
    """Append rows of one schema to a public CSV through the shared writer (read back, extend, rewrite)."""
    import csv
    path = Path(path)
    old = list(csv.DictReader(path.open())) if path.exists() else []
    cols = list(old[0]) if old else []
    for r in rows:
        cols += [k for k in r if k not in cols]
    return write_csv(path, old + list(rows), cols)


if __name__ == "__main__":
    assert sys.argv[1:] == ["baseline"] and not BASELINE.exists(), "usage: gate2k_common.py baseline (once)"
    write_public(BASELINE, dict(read_only_state(), utc=utc(), **git_identity(),
                                rule="taken before this gate changed any file; edits listed here belong to others"))
    print(json.dumps({k: v if k != "numstat" else len(v) for k, v in read(BASELINE).items()}, indent=1))
