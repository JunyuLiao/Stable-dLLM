"""Gate 2E (D-083) shared configuration: hierarchical cross-layer minimax (``H-MMX``) and zero-calibration automatic
working sparsity on a mixed-regime (4K-128K) exposed dev suite.

Study paths, the lease clock and cutoffs (target 8.0-11.0 GPU-h, soft cutoff 11.0 h, hard verified release < 12.0 h),
the contamination guard and the read-only guard. Generic helpers (privacy, IO, statistics, git identity) are imported
read-only from Gate 2D / 2M.

Exposed / newly generated dev cohorts (the only ones Gate 2E opens):

* new: ``{sdar,llada}_ruler8k_dev`` / ``{sdar,llada}_ruler16k_dev`` (official RULER generator ``reference/RULER``
  @ c3f5e3b4, fresh dev seed 20261220, disjoint by seed from the sealed / unseen 20261215 renders; 13 tasks x 2);
  ``{sdar,llada,dg}_lbv1_dev`` (public ``THUDM/LongBench`` v1, label-free length-filtered 4K-16K slice of
  GovReport / MultiNews / LCC / RepoBench-P / HotpotQA / 2WikiMQA / MuSiQue; official metrics);
* inherited exposed: ``sdar_ruler32k_dev26`` / ``llada_ruler32k_dev26``, ``llada_lbv2_seen``, ``dg_gw45k_dev15``,
  ``dg_lbv2_strat60`` (Gate 2D cohorts).

Refused by name (``sealed_guard``): RULER 4K / 128K / anything seed 20261215 / ``unseen``, GW-45K parents, GW-90K,
the LongBench-v2 ``unseen108`` / ``sdar_*`` confirmation cohorts, aime26 and any sealed reserve.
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
STUDY = REPO / "results/gate2e_hmmx_autosparsity_20261219"
LEASE = STUDY / "reservation/attempt001"
PRIVATE = STUDY / "private"
PRIVATE_CACHE = STUDY / "private_cache"
PROTOCOL = STUDY / "protocol/gate2e_protocol.json"
RECEIPTS = STUDY / "receipts"
COHORTS = STUDY / "cohorts"
RENDERED = PRIVATE / "cohorts"
STAGE1 = STUDY / "stage1/attempt002"
STAGE1_ABORTED = STUDY / "stage1/attempt001"   # dynamic-arm budget-mapping bug; fixed-tier records valid
STAGE2 = STUDY / "stage2/attempt002"
STAGE2_A1 = STUDY / "stage2/attempt001"   # stopped (degenerate c3 profile arms); records valid, pooled
STAGE2_W3 = STUDY / "stage2_wave3/attempt001"   # addendum 005: placebo + Call-5 activation at 97%
RUN_ROOTS = (STAGE1, STAGE2_A1, STAGE2, STAGE2_W3)
STAGE3 = STUDY / "stage3_e2e/attempt001"
FINAL = STUDY / "final_report/attempt001"
TARGET_HOURS = (8.0, 11.0)
SOFT_CUTOFF_HOURS = 11.0
WATCHDOG_HOURS = 11.6
HARD_CAP_HOURS = 12.0
BOOT_DRAWS = 10_000
BOOT_SEED = 20261219
DEV_SEED = 20261220

FIXED_TIERS = (0.97, 0.95, 0.90, 0.85, 0.80)
FROZEN_FILES = g2d.FROZEN_FILES
SEALED_MARKERS = g2d.SEALED_MARKERS
EXPOSED_COHORTS = g2d.EXPOSED_COHORTS + (
    "sdar_ruler8k_dev", "llada_ruler8k_dev", "sdar_ruler16k_dev", "llada_ruler16k_dev",
    "sdar_lbv1_dev", "llada_lbv1_dev", "dg_lbv1_dev")


def sealed_guard(*names):
    for name in names:
        low = str(name).lower()
        hit = [m for m in SEALED_MARKERS if m in low]
        if hit:
            raise SystemExit(f"Gate 2E refuses sealed / unseen Gate 2 material {name!r} (markers {hit})")
    return True


def git_identity():
    return g2d.git_identity()


def prior_gate2_dirs():
    return tuple(sorted(f"results/{p.name}" for p in (REPO / "results").iterdir()
                        if p.is_dir() and p.name.startswith("gate2") and not p.name.startswith("gate2e_")))


def read_only_paths():
    return FROZEN_FILES + prior_gate2_dirs()


def read_only_clean():
    out = {}
    for p in read_only_paths():
        out[p] = dict(diff=git("diff", "HEAD", "--stat", "--", p),
                      status=git("status", "--porcelain", "--untracked-files=no", "--", p))
    ok = all(not v["diff"] and not v["status"] for v in out.values())
    return dict(paths_checked=len(out), unchanged=ok, changed={k: v for k, v in out.items() if v["diff"] or v["status"]})


def item_key(model, item_id):
    return sha_text(f"gate2e:{model}:{item_id}")[:16]


# ------------------------------------------------------------------------------------------------ lease clock
def lease_hours(lease=None):
    lease = Path(lease or LEASE)
    started = datetime.fromisoformat(read(lease / "lease.json")["started_utc"])
    return (datetime.now(timezone.utc) - started).total_seconds() / 3600


def checkpoint(stop_hours=SOFT_CUTOFF_HOURS, lease=None):
    lease = Path(lease or LEASE)
    if lease_hours(lease) >= min(stop_hours, SOFT_CUTOFF_HOURS) or (lease / "release_requested.json").exists():
        raise TimeoutError("Gate 2E soft cutoff reached")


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


def bound_gate2d():
    """A namespace copy of ``gate2d_common`` re-pointed at this study (the Gate 2D runner modules are re-bound to it;
    no Gate 2D file is modified)."""
    import types
    ns = types.ModuleType("gate2e_bound_gate2d_common")
    ns.__dict__.update({k: v for k, v in vars(g2d).items() if not k.startswith("__")})
    ns.__dict__.update(STUDY=STUDY, LEASE=LEASE, PRIVATE=PRIVATE, PRIVATE_CACHE=PRIVATE_CACHE, PROTOCOL=PROTOCOL,
                       RECEIPTS=RECEIPTS, FINAL=FINAL, PHASE1=STAGE1, WAVEA=STAGE2, WAVEB=STAGE2, SMOKE=STAGE1,
                       TARGET_HOURS=TARGET_HOURS, SOFT_CUTOFF_HOURS=SOFT_CUTOFF_HOURS, WATCHDOG_HOURS=WATCHDOG_HOURS,
                       HARD_CAP_HOURS=HARD_CAP_HOURS, sealed_guard=sealed_guard, read_only_clean=read_only_clean,
                       read_only_paths=read_only_paths, prior_gate2_dirs=prior_gate2_dirs, item_key=item_key,
                       lease_hours=lease_hours, checkpoint=checkpoint, bind_caches=bind_caches, lease_env=lease_env,
                       run_key=run_key, rel=rel, git_identity=git_identity, EXPOSED_COHORTS=EXPOSED_COHORTS)
    return ns
