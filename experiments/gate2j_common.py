"""Gate 2J (D-094) shared configuration: exact fused-transition optimization, unseen multi-block confirmation and live
wall clock for Contribution 3 (the inter-block transition) on SDAR-8B-Chat-b32, LLaDA2.2-mini and DiffusionGemma.

This module owns the study paths, the lease clock, the contamination guards and the read-only guard, and re-points the
read-only Gate 2I modules at this study (``bind_gate2i``), so their runners and policies are reused without edits.

Guards. ``sealed_guard`` always refuses RULER 4K (seed 20261215), GW-45K parents and AIME26. ``dev_guard`` additionally
refuses every confirmation panel. ``unseen_guard`` opens a panel only after ``protocol/gate2j_stage1_lock.json`` has
``status == "locked"``; ``dg_gw90k_parents`` is the only GraphWalks parents panel this gate may open, and only then.
"""
from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path

from experiments import gate2i_common as g2i
from experiments import gate2d_common as g2d
from experiments.gate2d_common import (  # noqa: F401  (re-exported)
    GPU_UUID, append_public, finite, forbidden_keys_in, git, jdump, load_jsonl, paired_bootstrap, private_dir, read,
    scan_tree, scrub_paths, sha, sha_text, utc, write_csv, write_private, write_public, HOST_PATH_RE, LAYERS,
    THRESHOLD, MASK_ID, DG_GLOBAL)

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "results/gate2j_fusion_opt_confirm_20261222"
GATE2I = REPO / "results/gate2i_dynamic_refresh_confirm_20261221"
GATE2E, GATE2H = g2i.GATE2E, g2i.GATE2H
GATE2A1, GATE2A2, GATE2S1, GATE2S2, GATE2S4 = g2i.GATE2A1, g2i.GATE2A2, g2i.GATE2S1, g2i.GATE2S2, g2i.GATE2S4
GATE2S3 = REPO / "results/gate2s3_humaneval164_20261216"
LEASE = STUDY / "reservation/attempt001"
PRIVATE = STUDY / "private"
PRIVATE_CACHE = STUDY / "private_cache"
RENDERED = PRIVATE / "cohorts"
PROTOCOL = STUDY / "protocol/gate2j_protocol.json"
STAGE1_LOCK = STUDY / "protocol/gate2j_stage1_lock.json"
COHORTS = STUDY / "cohorts"
RECEIPTS = STUDY / "receipts"
STAGE1 = STUDY / "stage1_kernels/attempt001"
STAGE1_DEV = STUDY / "stage1_dev_period/attempt001"
STAGE2 = STUDY / "stage2_confirm/attempt001"
STAGE3 = STUDY / "stage3_e2e/attempt001"
FINAL = STUDY / "final_report/attempt001"

TARGET_HOURS = (8.0, 9.5)
P4_START_BEFORE_HOURS, P4_STOP_HOURS = 7.5, 8.2
SOFT_CUTOFF_HOURS, WATCHDOG_HOURS, HARD_CAP_HOURS = 9.5, 10.1, 10.5
LOCK_MHZ, GAP_MS = 1755, 150.
BOOT_DRAWS, BOOT_SEED = 10_000, 20261222
PIN_PYTHON, PIN_OVERLAY = g2i.PIN_PYTHON, g2i.PIN_OVERLAY
FROZEN_FILES = g2d.FROZEN_FILES

LOCKED_R4 = {"sdar": "a4b:c2:r4", "llada": "a4b:c2:r4", "dg": "a2:carry:r4"}
LBV1_TASKS = ("gov_report", "multi_news", "qmsum", "lcc", "repobench-p")
DG_LBV1_TASKS = ("gov_report", "multi_news", "qmsum", "lcc")
DEV_COHORTS = {"sdar": ("ruler32k", "lbv1"), "llada": ("ruler32k", "lbv1"), "dg": ("lbv1", "lbv2")}

# Confirmation panels: name -> model, planned n (None = the frozen cohort manifest), priority, source, label.
PANELS = {
    "sdar_lbv1_unseen": dict(model="sdar", n=None, priority=1, source="2J", label="unseen"),
    "llada_lbv1_unseen": dict(model="llada", n=None, priority=1, source="2J", label="unseen"),
    "dg_lbv1_unseen": dict(model="dg", n=None, priority=1, source="2J", label="unseen"),
    "llada_lbv2_unseen108": dict(model="llada", n=108, priority=2, source="2A-1", label="unseen"),
    "llada_lbv2_strat100": dict(model="llada", n=100, priority=2, source="2S-1",
                                label="previously_examined_stratified_100"),
    "sdar_humaneval": dict(model="sdar", n=164, priority=3, source="2S-3", label="previously_examined"),
    "llada_humaneval": dict(model="llada", n=164, priority=3, source="2S-3", label="previously_examined"),
    "dg_humaneval": dict(model="dg", n=164, priority=3, source="2S-3", label="previously_examined"),
    "dg_gw90k_parents": dict(model="dg", n=38, priority=4, source="sealed reserve", label="unseen"),
}
PARENTS_PANEL = "dg_gw90k_parents"
ALWAYS_SEALED = ("ruler4k", "ruler_4k", "ruler-4k", "4k_unseen", "unseen_4k", "20261215", "45k_parents", "45k/parents",
                 "45k-parents", "gw45k_par", "aime26", "aime_26", "sealed_reserve", "sdar_gt32k")
UNSEEN_MARKERS = ("unseen", "strat100", "humaneval", "parents", "gw90k", "ruler128k", "stage2_confirm", "lbv1_conf")


def lock_status():
    return read(STAGE1_LOCK).get("status") if STAGE1_LOCK.exists() else None


def sealed_guard(*names):
    for name in names:
        low = str(name).lower()
        hit = [m for m in ALWAYS_SEALED if m in low]
        if "parents" in low and low != PARENTS_PANEL:
            hit.append("parents")
        if hit:
            raise SystemExit(f"Gate 2J refuses still-sealed reserve material {name!r} (markers {hit})")
    return True


def dev_guard(*names):
    """Stage 1 guard: exposed dev material only."""
    sealed_guard(*names)
    for name in names:
        hit = [m for m in UNSEEN_MARKERS if m in str(name).lower()]
        if hit:
            raise SystemExit(f"Gate 2J Stage 1 refuses confirmation material {name!r} (markers {hit})")
    return True


def unseen_guard(*panels):
    """Stage 2 guard: only the named panels, and only after the Stage 1 lock."""
    sealed_guard(*panels)
    bad = [p for p in panels if p not in PANELS]
    if bad:
        raise SystemExit(f"Gate 2J refuses panels outside the frozen table: {bad}")
    if lock_status() != "locked":
        raise SystemExit("Gate 2J refuses every confirmation panel before protocol/gate2j_stage1_lock.json is locked")
    return True


def post_lock_guard(*names):
    """Guard handed to the reused harness modules during Stages 2-3."""
    for name in names:
        if str(name) not in PANELS:
            sealed_guard(name)
    if lock_status() != "locked":
        raise SystemExit("Gate 2J refuses confirmation material before the Stage 1 lock")
    return True


# ------------------------------------------------------------------------------------------------ provenance
def git_identity():
    return g2d.git_identity()


def read_only_paths():
    prior = tuple(sorted(f"results/{p.name}" for p in (REPO / "results").iterdir()
                         if p.is_dir() and p.name.startswith("gate2") and not p.name.startswith("gate2j_")))
    frozen = tuple(sorted(str(p.relative_to(REPO)) for pat in ("gate1_*.py", "gate2[a-i]*.py", "gate2s*.py", "gate2m*.py")
                          for p in (REPO / "experiments").glob(pat)))
    return tuple(dict.fromkeys(tuple(FROZEN_FILES) + frozen + prior + ("src", "paper", "Global_Supervisor")))


def read_only_clean():
    """``git diff HEAD`` / tracked ``git status`` of every frozen path must be empty."""
    paths = read_only_paths()
    exist = [p for p in paths if (REPO / p).exists()]
    changed = [x for x in git("status", "--porcelain", "--untracked-files=no", "--", *exist).splitlines() if x.strip()]
    diff = git("diff", "HEAD", "--stat", "--", *exist)
    return dict(paths_checked=len(exist), unchanged=not changed and not diff, changed=changed)


# ------------------------------------------------------------------------------------------------ lease clock
def lease_hours(lease=None):
    started = datetime.fromisoformat(read(Path(lease or LEASE) / "lease.json")["started_utc"])
    return (datetime.now(timezone.utc) - started).total_seconds() / 3600


def checkpoint(stop_hours=SOFT_CUTOFF_HOURS, lease=None):
    lease = Path(lease or LEASE)
    if lease_hours(lease) >= min(stop_hours, SOFT_CUTOFF_HOURS) or (lease / "release_requested.json").exists():
        raise TimeoutError(f"Gate 2J cutoff reached ({lease_hours(lease):.3f} h >= {stop_hours} h)")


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


def item_key(model, item_id):
    return sha_text(f"gate2j:{model}:{item_id}")[:16]


# ------------------------------------------------------------------------------------------------ rebinding
def bind_gate2i(stage="dev"):
    """Re-point ``gate2i_common`` at this study. Call before importing any ``gate2i_*`` runner module: those resolve
    paths, lease clock and guards through ``gate2i_common`` at call time."""
    guard = dev_guard if stage == "dev" else post_lock_guard
    g2i.STUDY, g2i.LEASE, g2i.PRIVATE, g2i.PRIVATE_CACHE = STUDY, LEASE, PRIVATE, PRIVATE_CACHE
    g2i.PROTOCOL, g2i.STAGE2_LOCK, g2i.RECEIPTS, g2i.FINAL = PROTOCOL, STAGE1_LOCK, RECEIPTS, FINAL
    g2i.STAGE1, g2i.STAGE2, g2i.STAGE3, g2i.STAGE4 = STAGE1, STAGE1_DEV, STAGE2, STAGE3
    g2i.TARGET_HOURS, g2i.SOFT_CUTOFF_HOURS, g2i.WATCHDOG_HOURS, g2i.HARD_CAP_HOURS = \
        TARGET_HOURS, SOFT_CUTOFF_HOURS, WATCHDOG_HOURS, HARD_CAP_HOURS
    g2i.sealed_guard, g2i.dev_guard, g2i.unseen_or_dev_guard = sealed_guard if stage == "dev" else guard, guard, guard
    g2i.unseen_guard, g2i.lock_status = unseen_guard, lock_status
    g2i.lease_hours, g2i.checkpoint, g2i.lease_env, g2i.bind_caches = lease_hours, checkpoint, lease_env, bind_caches
    g2i.read_only_clean, g2i.read_only_paths, g2i.run_key, g2i.rel = read_only_clean, read_only_paths, run_key, rel
    return g2i
