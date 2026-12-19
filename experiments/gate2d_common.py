"""Gate 2D (D-081) shared configuration: calibration-free dynamic sparsity allocation on top of the frozen
``Stable-dLLM`` allocator (``geo:2:disc=fast``, ``cap = 2B``).

Contents: study paths, the lease clock and cutoffs (target 7.0-9.5 GPU-h, soft cutoff 9.5 h, hard verified release
< 10.5 h), the contamination guard (EXPOSED dev cohorts only), the read-only guard, public item keys and thin re-exports
of the Gate 2M privacy / IO / statistics helpers (imported read-only; no prior file is modified).

Exposed cohorts (the only ones Gate 2D opens):

* ``sdar_ruler32k_dev26`` / ``llada_ruler32k_dev26``: the Gate 1.14 SDAR / Gate 1.8 LLaDA RULER-32K dev renders
  (2 items x 13 tasks; examined in Gates 1.13-1.16 and 2M).
* ``llada_lbv2_seen``: a label-free, length-stratified slice of the Gate 2A-1 ``llada_seen395`` LongBench-v2 render
  (items exposed since the 2026-11-04 LLaDA study; only ``short`` / ``medium`` rows).
* ``dg_gw45k_dev15``: the Study 1d exposed GraphWalks-45K dev graphs (Gates 1.13, 2M).
* ``dg_lbv2_strat60``: the previously examined Gate 2S-2 / 2S-4 DiffusionGemma LongBench-v2 cohort.

Refused by name: RULER 4K / 128K / the 32K seed-20261215 unseen render, GW-45K parents, GW-90K, the LongBench-v2
``unseen108`` / ``sdar_*`` confirmation cohorts, aime26 and any sealed reserve.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path

from experiments import gate2m_common as gm  # noqa: F401  (generic helpers only)
from experiments.gate2a1_common import (  # noqa: F401  (re-exported)
    GPU_UUID, git, git_identity, private_dir, read, sha, sha_text, utc)
from experiments.gate2m_common import (  # noqa: F401  (re-exported, path-independent helpers)
    append_public, forbidden_keys_in, load_jsonl, paired_bootstrap, scan_tree, scrub_paths, spearman, pearson,
    write_csv, write_private, write_public, HOST_PATH_RE)

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "results/gate2d_dynamic_sparsity_20261219"
LEASE = STUDY / "reservation/attempt001"
PRIVATE = STUDY / "private"
PRIVATE_CACHE = STUDY / "private_cache"
PROTOCOL = STUDY / "protocol/gate2d_protocol.json"
RECEIPTS = STUDY / "receipts"
PHASE1 = STUDY / "phase1/attempt001"
WAVEA = STUDY / "phase2_waveA/attempt001"
WAVEB = STUDY / "phase2_waveB/attempt001"
SMOKE = STUDY / "smoke/attempt001"
FINAL = STUDY / "final_report/attempt001"
TARGET_HOURS = (7.0, 9.5)
SOFT_CUTOFF_HOURS = 9.5
WATCHDOG_HOURS = 10.2
HARD_CAP_HOURS = 10.5
BOOT_DRAWS = 10_000
BOOT_SEED = 20261219

MODELS = ("sdar", "llada", "dg")
LAYERS = {"sdar": 36, "llada": 20, "dg": 30}
THRESHOLD = {"sdar": 0.9, "llada": 0.5}         # native M2T acceptance (SDAR low_confidence_dynamic, LLaDA2.2)
MASK_ID = {"sdar": 151669, "llada": 156895}
DG_GLOBAL = (5, 11, 17, 23, 29)
TIERS = (0.97, 0.95, 0.90, 0.85)                # discrete, CUDA-graph-friendly skip tiers (fixed controls)

# ------------------------------------------------------------------------------------------------ guards
FROZEN_FILES = ("experiments/gate1_10_policy.py", "experiments/gate1_11_kernels.py", "experiments/gate1_13_kernels.py",
                "experiments/gate1_13_policy.py", "experiments/gate3_kernels.py", "experiments/gate3_dg_consumer.py",
                "experiments/gate1_15_sota.py",
                "results/gate1_15_protocol_sota_audit_20261209/final_report/attempt001/sealed_cohort_inventory.json",
                "Global_Supervisor")
def git_identity():
    """``git rev-parse HEAD`` + dirty tracked files. Overrides the Gate 2A-1 helper, whose ``strip()`` of the whole
    porcelain output drops the first character of the first path (``AGENTS.md`` -> ``GENTS.md``)."""
    import subprocess
    out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO, capture_output=True,
                         text=True).stdout
    files = sorted(line[3:] for line in out.splitlines() if line.strip())
    return dict(git_commit=git("rev-parse", "HEAD"), branch=git("branch", "--show-current"), dirty_tracked=bool(files),
                dirty_tracked_files=files)


SEALED_MARKERS = ("20261215", "ruler4k", "ruler_4k", "ruler128k", "ruler_128k", "unseen", "parents", "gw90k",
                  "gw-90k", "graphwalks90k", "90k_bfs", "aime26", "sealed_reserve", "sdar_le32k", "sdar_gt32k",
                  "long108", "llada_long")
EXPOSED_COHORTS = ("sdar_ruler32k_dev26", "llada_ruler32k_dev26", "llada_lbv2_seen", "dg_gw45k_dev15",
                   "dg_lbv2_strat60")


def sealed_guard(*names):
    for name in names:
        low = str(name).lower()
        hit = [m for m in SEALED_MARKERS if m in low]
        if hit:
            raise SystemExit(f"Gate 2D refuses sealed / unseen Gate 2 material {name!r} (markers {hit})")
    return True


def prior_gate2_dirs():
    return tuple(sorted(f"results/{p.name}" for p in (REPO / "results").iterdir()
                        if p.is_dir() and p.name.startswith("gate2") and not p.name.startswith("gate2d_")))


def read_only_paths():
    return FROZEN_FILES + prior_gate2_dirs()


def read_only_clean():
    """``git diff HEAD`` + tracked ``git status`` of every frozen path and prior Gate 2 tree: all must be empty."""
    out = {}
    for p in read_only_paths():
        out[p] = dict(diff=git("diff", "HEAD", "--stat", "--", p),
                      status=git("status", "--porcelain", "--untracked-files=no", "--", p))
    ok = all(not v["diff"] and not v["status"] for v in out.values())
    return dict(paths_checked=len(out), unchanged=ok, changed={k: v for k, v in out.items() if v["diff"] or v["status"]})


def item_key(model, item_id):
    """Public per-item key (no raw id published)."""
    return sha_text(f"gate2d:{model}:{item_id}")[:16]


# ------------------------------------------------------------------------------------------------ lease clock
def lease_hours(lease=None):
    lease = Path(lease or LEASE)
    started = datetime.fromisoformat(read(lease / "lease.json")["started_utc"])
    return (datetime.now(timezone.utc) - started).total_seconds() / 3600


def checkpoint(stop_hours=SOFT_CUTOFF_HOURS, lease=None):
    lease = Path(lease or LEASE)
    if lease_hours(lease) >= min(stop_hours, SOFT_CUTOFF_HOURS) or (lease / "release_requested.json").exists():
        raise TimeoutError("Gate 2D soft cutoff reached")


def bind_caches():
    for env, leaf in (("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                      ("CUDA_CACHE_PATH", "cuda"), ("HF_MODULES_CACHE", "hf_modules"), ("VLLM_CACHE_ROOT", "vllm")):
        os.environ[env] = str(PRIVATE_CACHE / leaf)


def lease_env():
    """MPS client environment of the held lease (CUDA_VISIBLE_DEVICES cleared, offline HF, private caches)."""
    from scripts.gpu_reservation import environment
    os.environ.update(environment(LEASE), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    bind_caches()


def run_key(out):
    """Private shard namespace of a run directory (unique per phase / attempt, e.g. ``phase1_attempt002``)."""
    return "_".join(Path(out).resolve().relative_to(STUDY).parts)


def rel(path):
    return str(Path(path).resolve().relative_to(REPO))


def jdump(value):
    return json.dumps(value, sort_keys=True, default=float)


def finite(x):
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)
