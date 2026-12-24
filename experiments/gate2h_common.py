"""Gate 2H (D-090) shared configuration: Path A overnight opening exploration of dLLM-native dynamic refresh &
commit-coupled block transitions across SDAR-8B-Chat-b32, LLaDA2.2-mini, and DiffusionGemma-26B-A4B.

Study paths, lease clock and cutoffs (target 8.0-9.5 GPU-h, soft cutoff 9.5 h, watchdog 10.1 h, hard verified
release < 10.5 h), contamination guard (EXPOSED dev cohorts only; refuses sealed_cohort_inventory and all unseen
Gate 2 confirmation splits), read-only guard, and runtime rebinders for Gate 2E / Gate 3 read-only harnesses.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path

from experiments import gate2d_common as g2d
from experiments.gate2d_common import (  # noqa: F401  (re-exported)
    GPU_UUID, append_public, finite, forbidden_keys_in, git, jdump, load_jsonl, paired_bootstrap, pearson,
    private_dir, read, scan_tree, scrub_paths, sha, sha_text, spearman, utc, write_csv, write_private, write_public,
    HOST_PATH_RE, LAYERS, THRESHOLD, MASK_ID, DG_GLOBAL)

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "results/gate2h_dynamic_refresh_20261221"
GATE2E = REPO / "results/gate2e_hmmx_autosparsity_20261219"
GATE2F = REPO / "results/gate2f_dynamic_sparsity_closeout_20261220"
GATE2D = REPO / "results/gate2d_dynamic_sparsity_20261219"
GATE2G = REPO / "results/gate2g_budget_selection_20261221"
LEASE = STUDY / "reservation/attempt001"
PRIVATE = STUDY / "private"
PRIVATE_CACHE = STUDY / "private_cache"
PROTOCOL = STUDY / "protocol/gate2h_protocol.json"
RECEIPTS = STUDY / "receipts"
PHASE1_AUDIT = STUDY / "phase1_audit/attempt001"
PHASE1_BENCH = STUDY / "phase1_bench/attempt001"
WAVEA = STUDY / "phase2_waveA/attempt001"
WAVEB = STUDY / "phase2_waveB/attempt001"
PHASE3 = STUDY / "phase3_e2e/attempt001"
FINAL = STUDY / "final_report/attempt001"

TARGET_HOURS = (8.0, 9.5)
SOFT_CUTOFF_HOURS = 9.5
WATCHDOG_HOURS = 10.1
HARD_CAP_HOURS = 10.5
BOOT_DRAWS = 10_000
BOOT_SEED = 20261221

PIN_PYTHON = "/home/exouser/miniconda3/envs/ljy_dlm/bin/python"
PIN_OVERLAY = "/home/exouser/dyh/v31_env_20261005/lib/python3.12/site-packages"
import sys as _sys  # noqa: E402
if PIN_OVERLAY not in _sys.path:
    _sys.path.append(PIN_OVERLAY)
FROZEN_FILES = g2d.FROZEN_FILES
SEALED_MARKERS = g2d.SEALED_MARKERS + ("sealed_cohort_inventory", "ruler32k_unseen", "ruler128k_unseen")
EXPOSED_COHORTS = (
    "sdar_lbv1_dev", "sdar_ruler16k_dev", "sdar_ruler32k_dev26",
    "llada_lbv1_dev", "llada_lbv2_seen", "llada_ruler16k_dev", "llada_ruler32k_dev26",
    "dg_lbv1_dev", "dg_lbv2_strat60", "dg_gw45k_dev15",
)


def sealed_guard(*names):
    for name in names:
        low = str(name).lower()
        hit = [m for m in SEALED_MARKERS if m in low]
        if hit:
            raise SystemExit(f"Gate 2H refuses sealed / unseen Gate 2 material {name!r} (markers {hit})")
    return True


def git_identity():
    return g2d.git_identity()


def prior_gate2_dirs():
    return tuple(sorted(
        f"results/{p.name}" for p in (REPO / "results").iterdir()
        if p.is_dir() and p.name.startswith("gate2") and not p.name.startswith("gate2h_")
    ))


def read_only_paths():
    return tuple(FROZEN_FILES) + prior_gate2_dirs()


def read_only_clean():
    out = {}
    for p in read_only_paths():
        out[p] = dict(
            diff=git("diff", "HEAD", "--stat", "--", p),
            status=git("status", "--porcelain", "--untracked-files=no", "--", p),
        )
    ok = all(not v["diff"] and not v["status"] for v in out.values())
    return dict(paths_checked=len(out), unchanged=ok, changed={k: v for k, v in out.items() if v["diff"] or v["status"]})


def item_key(model, item_id):
    """Matches Gates 2E / 2F / 2G key (``gate2e:<model>:<id>``) so exposed dev items pair cleanly."""
    return sha_text(f"gate2e:{model}:{item_id}")[:16]


def lease_hours(lease=None):
    lease = Path(lease or LEASE)
    started = datetime.fromisoformat(read(lease / "lease.json")["started_utc"])
    return (datetime.now(timezone.utc) - started).total_seconds() / 3600


def checkpoint(stop_hours=SOFT_CUTOFF_HOURS, lease=None):
    lease = Path(lease or LEASE)
    if lease_hours(lease) >= min(stop_hours, SOFT_CUTOFF_HOURS) or (lease / "release_requested.json").exists():
        raise TimeoutError(f"Gate 2H soft cutoff reached ({lease_hours(lease):.3f}h >= {stop_hours}h)")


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
    """Runtime re-point of ``gate2e_common`` at Gate 2H (read-only Gate 2E cohort renders preserved)."""
    from experiments import gate2e_common as e
    if getattr(e, "_gate2h_bound", False):
        return e
    e.STUDY, e.LEASE, e.PRIVATE, e.PRIVATE_CACHE = STUDY, LEASE, PRIVATE, PRIVATE_CACHE
    e.PROTOCOL, e.RECEIPTS, e.FINAL = PROTOCOL, RECEIPTS, FINAL
    e.STAGE3 = PHASE3
    e.TARGET_HOURS, e.SOFT_CUTOFF_HOURS, e.WATCHDOG_HOURS, e.HARD_CAP_HOURS = \
        TARGET_HOURS, SOFT_CUTOFF_HOURS, WATCHDOG_HOURS, HARD_CAP_HOURS
    e.sealed_guard, e.read_only_clean, e.read_only_paths, e.prior_gate2_dirs = \
        sealed_guard, read_only_clean, read_only_paths, prior_gate2_dirs
    e.lease_hours, e.checkpoint, e.bind_caches, e.lease_env = lease_hours, checkpoint, bind_caches, lease_env
    e.run_key, e.rel, e.git_identity = run_key, rel, git_identity
    e.EXPOSED_COHORTS = EXPOSED_COHORTS
    e.RENDERED = GATE2E / "private" / "cohorts"
    e._gate2h_bound = True
    e._gate2g_bound = True
    e._gate2f_bound = True
    return e


def repoint_g3(stage_dir=None):
    """Runtime re-point of ``gate3_common`` at Gate 2H while keeping ``S1`` (Gate 3 adoption tables) read-only."""
    from experiments import gate3_common as g3
    stage = stage_dir or PHASE3
    g3.STUDY, g3.LEASE, g3.PRIVATE, g3.PRIVATE_CACHE = STUDY, LEASE, PRIVATE, PRIVATE_CACHE
    g3.S2, g3.S3, g3.FINAL, g3.QUEUE = stage, stage, FINAL, STUDY / "queue"
    g3.TARGET_HOURS, g3.WORKER_CUTOFF_HOURS, g3.HARD_CAP_HOURS = TARGET_HOURS, SOFT_CUTOFF_HOURS, HARD_CAP_HOURS
    g3.sealed_guard = sealed_guard
    g3.checkpoint = lambda stop_hours=SOFT_CUTOFF_HOURS: checkpoint(stop_hours)
    g3.lease_hours = lambda: lease_hours()
    return g3


def freeze_protocol(notes=None):
    """Write initial frozen Gate 2H exploratory protocol before any GPU work."""
    if PROTOCOL.exists():
        return read(PROTOCOL)
    doc = dict(
        gate="2H",
        decision="D-090",
        status="frozen",
        utc=utc(),
        **git_identity(),
        target_hours=list(TARGET_HOURS),
        soft_cutoff_hours=SOFT_CUTOFF_HOURS,
        watchdog_hours=WATCHDOG_HOURS,
        hard_cap_hours=HARD_CAP_HOURS,
        exposed_cohorts=list(EXPOSED_COHORTS),
        sealed_guard_markers=list(SEALED_MARKERS),
        read_only=read_only_clean(),
        scope="Open-ended starting-stage Path A exploration on exposed dev cohorts ONLY. Zero sealed or unseen "
              "Gate 2 confirmation splits opened. Fair dense controls (including fused-commit dense for A4b) enforced.",
        notes=notes or "Phase 1 mechanistic drift audit + 1755 MHz microbenches -> Phase 2 Wave A & creative Wave B "
                       "live closed-loop validation -> Phase 3 locked-clock 1755 MHz H100 E2E timing.",
    )
    write_public(PROTOCOL, doc)
    return doc
