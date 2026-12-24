"""Gate 2I (D-092) shared configuration: locking and unseen confirmation of the unified block-diffusion-native
Contribution 3 (roofline-guided inter-block transition + still-masked per-KV-head query-drift refresh) on
SDAR-8B-Chat-b32, LLaDA2.2-mini and DiffusionGemma-26B-A4B.

Contents: study paths, lease clock and cutoffs (target 7.5-9.0 GPU-h, soft cutoff 9.5 h, watchdog 10.1 h, hard
verified release < 10.5 h), the two-mode contamination guard, the read-only guard, the frozen Stage 3 panel table and
the runtime rebinders of the read-only Gate 2E / Gate 3 harnesses.

Contamination guard. ``sealed_guard`` always refuses the still-sealed reserves (RULER 4K, GW-45K parents, GW-90K
parents, AIME26). ``unseen_guard`` additionally refuses every Stage 3 panel until ``protocol/gate2i_stage2_lock.json``
exists with ``status == "locked"``. "Unseen" here means unseen by every Contribution 3 design decision: the panels were
opened once by Gates 2A-1 / 2A-2 / 2S-1 / 2S-2 / 2S-4 for the baselines this gate joins onto.
"""
from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import sys as _sys

from experiments import gate2d_common as g2d
from experiments.gate2d_common import (  # noqa: F401  (re-exported)
    GPU_UUID, append_public, finite, forbidden_keys_in, git, jdump, load_jsonl, paired_bootstrap, pearson,
    private_dir, read, scan_tree, scrub_paths, sha, sha_text, spearman, utc, write_csv, write_private, write_public,
    HOST_PATH_RE, LAYERS, THRESHOLD, MASK_ID, DG_GLOBAL)

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "results/gate2i_dynamic_refresh_confirm_20261221"
GATE2E = REPO / "results/gate2e_hmmx_autosparsity_20261219"
GATE2H = REPO / "results/gate2h_dynamic_refresh_20261221"
GATE2A1 = REPO / "results/gate2a1_longbenchv2_20261212"
GATE2A2 = REPO / "results/gate2a2_ruler_long_20261214"
GATE2S1 = REPO / "results/gate2s1_paper_sota_e2e_20261215"
GATE2S2 = REPO / "results/gate2s2_dg_fair_sota_20261216"
GATE2S4 = REPO / "results/gate2s4_dg_lbv2_complete_20261217"
LEASE = STUDY / "reservation/attempt001"
PRIVATE = STUDY / "private"
PRIVATE_CACHE = STUDY / "private_cache"
PROTOCOL = STUDY / "protocol/gate2i_protocol.json"
STAGE2_LOCK = STUDY / "protocol/gate2i_stage2_lock.json"
RECEIPTS = STUDY / "receipts"
STAGE1 = STUDY / "stage1_kernels/attempt001"
STAGE2 = STUDY / "stage2_dev/attempt001"
STAGE3 = STUDY / "stage3_unseen/attempt001"
STAGE4 = STUDY / "stage4_e2e/attempt001"
FINAL = STUDY / "final_report/attempt001"

TARGET_HOURS = (7.5, 9.0)
P2_START_BEFORE_HOURS = 7.8
SOFT_CUTOFF_HOURS = 9.5
WATCHDOG_HOURS = 10.1
HARD_CAP_HOURS = 10.5
LOCK_MHZ = 1755
BOOT_DRAWS = 10_000
BOOT_SEED = 20261221

PIN_PYTHON = "/home/exouser/miniconda3/envs/ljy_dlm/bin/python"
PIN_OVERLAY = "/home/exouser/dyh/v31_env_20261005/lib/python3.12/site-packages"
if PIN_OVERLAY not in _sys.path:
    _sys.path.append(PIN_OVERLAY)
FROZEN_FILES = g2d.FROZEN_FILES

# Exposed dev cohorts of Gate 2H (Stage 2). Names as used by the Gate 2E / 2D loaders.
DEV_COHORTS = {"sdar": ("lbv1", "ruler16k", "ruler32k"), "llada": ("lbv1", "lbv2", "ruler16k", "ruler32k"),
               "dg": ("gw45k", "lbv1", "lbv2")}
DEV_ITEMS = {"sdar": (42, 26, 26), "llada": (42, 24, 26, 26), "dg": (15, 42, 24)}

# Stage 3 panels: name -> model, planned n, priority, source gate, label.
PANELS = {
    "sdar_lbv2": dict(model="sdar", n=116, priority=1, source="2A-1", label="unseen"),
    "sdar_ruler32k": dict(model="sdar", n=130, priority=1, source="2A-2", label="unseen"),
    "llada_ruler32k": dict(model="llada", n=130, priority=1, source="2A-2", label="unseen"),
    "llada_ruler128k": dict(model="llada", n=65, priority=1, source="2A-2", label="unseen"),
    "dg_gw90k": dict(model="dg", n=26, priority=1, source="2S-2", label="unseen"),
    "llada_lbv2_unseen108": dict(model="llada", n=108, priority=2, source="2A-1", label="unseen"),
    "llada_lbv2_strat100": dict(model="llada", n=100, priority=2, source="2S-1",
                                label="previously_examined_stratified_100"),
    "dg_ruler32k": dict(model="dg", n=130, priority=2, source="2S-2", label="unseen"),
    "dg_ruler128k": dict(model="dg", n=65, priority=2, source="2S-2", label="unseen"),
    "dg_lbv2_strat60": dict(model="dg", n=60, priority=2, source="2S-4",
                            label="previously_examined_stratified_60"),
}

# Never opened by any Gate 2I stage.
ALWAYS_SEALED = ("ruler4k", "ruler_4k", "ruler-4k", "4k_unseen", "unseen_4k", "parents", "aime26", "aime_26",
                 "confirmation_reserve", "sealed_reserve", "sealed_cohort_inventory", "sdar_gt32k")
# Refused until the Stage 2 lock exists.
STAGE3_MARKERS = ("unseen", "20261215", "gw90k", "gw-90k", "90k_bfs", "ruler128k", "long108", "le32k", "strat100",
                  "sdar_lbv2", "stage3_unseen")


def lock_status():
    if not STAGE2_LOCK.exists():
        return None
    return read(STAGE2_LOCK).get("status")


GATE2E = REPO / "results/gate2e_hmmx_autosparsity_20261219"
# Gate 2D / 2H and Gates 2E / 2S-2 / 2S-4 / 2I ran two numerically different compiled DG builds. The dev references
# are the ones of this gate's build (protocol/gate2i_amendment001.json).
DG_DEV_REFERENCE = {"gw45k": GATE2E / "stage2/attempt002/dg_gw45k", "lbv1": GATE2E / "stage1/attempt002/dg_lbv1",
                    "lbv2": GATE2E / "stage1/attempt002/dg_lbv2"}
STAGE2_DG = STUDY / "stage2_dev/attempt002"


def sealed_guard(*names):
    for name in names:
        low = str(name).lower()
        hit = [m for m in ALWAYS_SEALED if m in low]
        if hit:
            raise SystemExit(f"Gate 2I refuses still-sealed reserve material {name!r} (markers {hit})")
    return True


def dev_guard(*names):
    """Stage 1 / 2 guard: exposed dev material only."""
    sealed_guard(*names)
    for name in names:
        low = str(name).lower()
        hit = [m for m in STAGE3_MARKERS if m in low]
        if hit:
            raise SystemExit(f"Gate 2I Stage 2 refuses unseen panel material {name!r} (markers {hit})")
    return True


def unseen_guard(*panels):
    """Stage 3 guard: only the named panels, and only after the Stage 2 candidate lock."""
    sealed_guard(*panels)
    bad = [p for p in panels if p not in PANELS]
    if bad:
        raise SystemExit(f"Gate 2I refuses panels outside the frozen Stage 3 table: {bad}")
    if lock_status() != "locked":
        raise SystemExit("Gate 2I refuses every Stage 3 panel before protocol/gate2i_stage2_lock.json is locked")
    return True


def unseen_or_dev_guard(*names):
    """Guard handed to the reused harness modules during Stage 3: sealed reserves always refused, everything else only
    once the Stage 2 lock exists (``unseen_guard`` checks the panel name itself)."""
    sealed_guard(*names)
    if lock_status() != "locked":
        raise SystemExit("Gate 2I refuses Stage 3 material before the Stage 2 lock")
    return True


# ------------------------------------------------------------------------------------------------ read-only guard
def git_identity():
    return g2d.git_identity()


def prior_gate2_dirs():
    return tuple(sorted(f"results/{p.name}" for p in (REPO / "results").iterdir()
                        if p.is_dir() and p.name.startswith("gate2") and not p.name.startswith("gate2i_")))


def read_only_paths():
    return tuple(FROZEN_FILES) + prior_gate2_dirs()


def read_only_clean():
    """``git diff HEAD`` and tracked ``git status`` of every frozen path and prior Gate 2 tree must be empty."""
    out = {}
    for p in read_only_paths():
        out[p] = dict(diff=git("diff", "HEAD", "--stat", "--", p),
                      status=git("status", "--porcelain", "--untracked-files=no", "--", p))
    ok = all(not v["diff"] and not v["status"] for v in out.values())
    return dict(paths_checked=len(out), unchanged=ok,
                changed={k: v for k, v in out.items() if v["diff"] or v["status"]})


def dev_item_key(model, item_id):
    """Gate 2E / 2H key of an exposed dev item (records pair with Gate 2H)."""
    return sha_text(f"gate2e:{model}:{item_id}")[:16]


# ------------------------------------------------------------------------------------------------ lease clock
def lease_hours(lease=None):
    lease = Path(lease or LEASE)
    started = datetime.fromisoformat(read(lease / "lease.json")["started_utc"])
    return (datetime.now(timezone.utc) - started).total_seconds() / 3600


def checkpoint(stop_hours=SOFT_CUTOFF_HOURS, lease=None):
    lease = Path(lease or LEASE)
    if lease_hours(lease) >= min(stop_hours, SOFT_CUTOFF_HOURS) or (lease / "release_requested.json").exists():
        raise TimeoutError(f"Gate 2I soft cutoff reached ({lease_hours(lease):.3f} h >= {stop_hours} h)")


def bind_caches():
    for env, leaf in (("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                      ("CUDA_CACHE_PATH", "cuda"), ("HF_MODULES_CACHE", "hf_modules"), ("VLLM_CACHE_ROOT", "vllm")):
        os.environ[env] = str(PRIVATE_CACHE / leaf)


def lease_env():
    from scripts.gpu_reservation import environment
    os.environ.update(environment(LEASE), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    bind_caches()


def run_key(out):
    return "_".join(Path(out).resolve().relative_to(STUDY).parts)


def rel(path):
    return str(Path(path).resolve().relative_to(REPO))


# ------------------------------------------------------------------------------------------------ rebinders
def rebind_gate2e(guard=None):
    """Runtime re-point of ``gate2e_common`` at Gate 2I (Gate 2E cohort renders stay read-only)."""
    from experiments import gate2e_common as e
    if getattr(e, "_gate2i_bound", False):
        return e
    e.STUDY, e.LEASE, e.PRIVATE, e.PRIVATE_CACHE = STUDY, LEASE, PRIVATE, PRIVATE_CACHE
    e.PROTOCOL, e.RECEIPTS, e.FINAL, e.STAGE3 = PROTOCOL, RECEIPTS, FINAL, STAGE4
    e.TARGET_HOURS, e.SOFT_CUTOFF_HOURS, e.WATCHDOG_HOURS, e.HARD_CAP_HOURS = \
        TARGET_HOURS, SOFT_CUTOFF_HOURS, WATCHDOG_HOURS, HARD_CAP_HOURS
    e.sealed_guard = guard or dev_guard
    e.read_only_clean, e.read_only_paths, e.prior_gate2_dirs = read_only_clean, read_only_paths, prior_gate2_dirs
    e.lease_hours, e.checkpoint, e.bind_caches, e.lease_env = lease_hours, checkpoint, bind_caches, lease_env
    e.run_key, e.rel, e.git_identity = run_key, rel, git_identity
    e.RENDERED = GATE2E / "private" / "cohorts"
    e._gate2i_bound = e._gate2h_bound = e._gate2g_bound = e._gate2f_bound = True
    return e


def repoint_g3(stage_dir=None):
    """Runtime re-point of ``gate3_common`` at Gate 2I; ``S1`` (the Gate 3 adoption tables) stays read-only."""
    from experiments import gate3_common as g3
    stage = stage_dir or STAGE4
    g3.STUDY, g3.LEASE, g3.PRIVATE, g3.PRIVATE_CACHE = STUDY, LEASE, PRIVATE, PRIVATE_CACHE
    g3.S2, g3.S3, g3.FINAL, g3.QUEUE = stage, stage, FINAL, STUDY / "queue"
    g3.TARGET_HOURS, g3.WORKER_CUTOFF_HOURS, g3.HARD_CAP_HOURS = TARGET_HOURS, SOFT_CUTOFF_HOURS, HARD_CAP_HOURS
    g3.sealed_guard = sealed_guard
    g3.checkpoint = lambda stop_hours=SOFT_CUTOFF_HOURS: checkpoint(stop_hours)
    g3.lease_hours = lambda: lease_hours()
    return g3
