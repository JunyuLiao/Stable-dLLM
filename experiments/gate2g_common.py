"""Gate 2G (D-087) shared configuration: the final 1-day benchmark-free budget-selection sprint (advisor Directions
D1-D3, Excess-Signal Top-p and the ``lam_at`` cap-term audit).

Study paths, the lease clock and cutoffs (target 6.0-8.0 GPU-h, soft cutoff 8.0 h, watchdog 8.6 h, hard verified
release < 9.0 h), the contamination guard and the read-only guard. Gate 2G reuses the exposed dev cohorts of Gates
2D-2F only (SDAR / LLaDA RULER 8K / 16K / 32K dev, LongBench v1 dev, the LLaDA LongBench-v2 slice, DG LongBench v1 dev,
DG LongBench-v2 strat slice, DG GW-45K dev15) plus a compact exposed HumanEval slice (the first items of the Gate 2S-1 /
2S-3 execution order, examined since Gate 0). Sealed / unseen material is refused by name and the sealed inventory is
never opened.

``rebind_gate2e()`` re-points the Gate 2E configuration module (``gate2e_common``) at this study at runtime (output
roots, lease, private dirs, cutoffs) so the Gate 2E harness binders / runners can be reused without editing any file;
``RENDERED`` keeps pointing at the Gate 2E renders (read-only inputs).
"""
from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path

from experiments import gate2d_common as g2d
from experiments.gate2d_common import (  # noqa: F401  (re-exported)
    GPU_UUID, append_public, finite, forbidden_keys_in, git, jdump, load_jsonl, paired_bootstrap, pearson,
    private_dir, read, scan_tree, scrub_paths, sha, sha_text, spearman, utc, write_csv, write_private, write_public,
    HOST_PATH_RE, LAYERS, THRESHOLD, MASK_ID, DG_GLOBAL)

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "results/gate2g_budget_selection_20261221"
GATE2E = REPO / "results/gate2e_hmmx_autosparsity_20261219"
GATE2F = REPO / "results/gate2f_dynamic_sparsity_closeout_20261220"
GATE2D = REPO / "results/gate2d_dynamic_sparsity_20261219"
LEASE = STUDY / "reservation/attempt001"
PRIVATE = STUDY / "private"
PRIVATE_CACHE = STUDY / "private_cache"
PROTOCOL = STUDY / "protocol/gate2g_protocol.json"
RECEIPTS = STUDY / "receipts"
FINAL = STUDY / "final_report/attempt001"
D1 = STUDY / "d1_timing/attempt001"
CAPTURE = STUDY / "capture/attempt001"
TARGET_HOURS = (6.0, 8.0)
SOFT_CUTOFF_HOURS = 8.0
WATCHDOG_HOURS = 8.6
HARD_CAP_HOURS = 9.0
BOOT_DRAWS = 10_000
BOOT_SEED = 20261221

FROZEN_FILES = g2d.FROZEN_FILES
SEALED_MARKERS = g2d.SEALED_MARKERS + ("sealed_cohort_inventory",)
EXPOSED_COHORTS = ("sdar_ruler8k_dev", "llada_ruler8k_dev", "sdar_ruler16k_dev", "llada_ruler16k_dev",
                   "sdar_lbv1_dev", "llada_lbv1_dev", "dg_lbv1_dev", "sdar_ruler32k_dev26", "llada_ruler32k_dev26",
                   "llada_lbv2_seen", "dg_gw45k_dev15", "dg_lbv2_strat60", "humaneval_dev_slice")
HE_ITEMS = 26                      # compact exposed HumanEval slice (first 26 of the frozen 2S-1 / 2S-3 order)


def sealed_guard(*names):
    for name in names:
        low = str(name).lower()
        hit = [m for m in SEALED_MARKERS if m in low]
        if hit:
            raise SystemExit(f"Gate 2G refuses sealed / unseen Gate 2 material {name!r} (markers {hit})")
    return True


def git_identity():
    return g2d.git_identity()


def prior_gate2_dirs():
    return tuple(sorted(f"results/{p.name}" for p in (REPO / "results").iterdir()
                        if p.is_dir() and p.name.startswith("gate2") and not p.name.startswith("gate2g_")))


def read_only_paths():
    return tuple(FROZEN_FILES) + prior_gate2_dirs()


def read_only_clean():
    out = {}
    for p in read_only_paths():
        out[p] = dict(diff=git("diff", "HEAD", "--stat", "--", p),
                      status=git("status", "--porcelain", "--untracked-files=no", "--", p))
    ok = all(not v["diff"] and not v["status"] for v in out.values())
    return dict(paths_checked=len(out), unchanged=ok, changed={k: v for k, v in out.items() if v["diff"] or v["status"]})


def item_key(model, item_id):
    """Same key as Gates 2E / 2F (``gate2e:<model>:<id>``) so items join across the studies."""
    return sha_text(f"gate2e:{model}:{item_id}")[:16]


# ------------------------------------------------------------------------------------------------ lease clock
def lease_hours(lease=None):
    lease = Path(lease or LEASE)
    started = datetime.fromisoformat(read(lease / "lease.json")["started_utc"])
    return (datetime.now(timezone.utc) - started).total_seconds() / 3600


def checkpoint(stop_hours=SOFT_CUTOFF_HOURS, lease=None):
    lease = Path(lease or LEASE)
    if lease_hours(lease) >= min(stop_hours, SOFT_CUTOFF_HOURS) or (lease / "release_requested.json").exists():
        raise TimeoutError("Gate 2G soft cutoff reached")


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


def rebind_gate2e():
    """Runtime re-point of ``gate2e_common`` at this study (no file modified). Inputs (``RENDERED`` cohort renders,
    Gate 2D / 2E records) stay read-only where they are; every output / lease / cache path moves here."""
    from experiments import gate2e_common as e
    if getattr(e, "_gate2g_bound", False):
        return e
    e.STUDY, e.LEASE, e.PRIVATE, e.PRIVATE_CACHE = STUDY, LEASE, PRIVATE, PRIVATE_CACHE
    e.PROTOCOL, e.RECEIPTS, e.FINAL = PROTOCOL, RECEIPTS, FINAL
    e.STAGE3 = D1
    e.TARGET_HOURS, e.SOFT_CUTOFF_HOURS, e.WATCHDOG_HOURS, e.HARD_CAP_HOURS = \
        TARGET_HOURS, SOFT_CUTOFF_HOURS, WATCHDOG_HOURS, HARD_CAP_HOURS
    e.sealed_guard, e.read_only_clean, e.read_only_paths, e.prior_gate2_dirs = \
        sealed_guard, read_only_clean, read_only_paths, prior_gate2_dirs
    e.lease_hours, e.checkpoint, e.bind_caches, e.lease_env = lease_hours, checkpoint, bind_caches, lease_env
    e.run_key, e.rel, e.git_identity = run_key, rel, git_identity
    e.EXPOSED_COHORTS = EXPOSED_COHORTS
    e.RENDERED = GATE2E / "private" / "cohorts"           # read-only Gate 2E renders
    e._gate2g_bound = True
    e._gate2f_bound = True                                 # never let a Gate 2F import re-point it at Gate 2F
    return e


def repoint_g3():
    """Bind the read-only Gate 3 configuration module to this study's lease, private dirs and cutoffs (runtime
    attributes only). ``S1`` (Gate 3's adopted fast-lse / selector tables) is kept: it is read, never written."""
    from experiments import gate3_common as g3
    g3.STUDY, g3.LEASE, g3.PRIVATE, g3.PRIVATE_CACHE = STUDY, LEASE, PRIVATE, PRIVATE_CACHE
    g3.S2, g3.S3, g3.FINAL, g3.QUEUE = D1, D1, FINAL, STUDY / "queue"
    g3.TARGET_HOURS, g3.WORKER_CUTOFF_HOURS, g3.HARD_CAP_HOURS = TARGET_HOURS, SOFT_CUTOFF_HOURS, HARD_CAP_HOURS
    g3.sealed_guard = sealed_guard
    g3.checkpoint = lambda stop_hours=SOFT_CUTOFF_HOURS: checkpoint(stop_hours)
    g3.lease_hours = lambda: lease_hours()
    return g3
