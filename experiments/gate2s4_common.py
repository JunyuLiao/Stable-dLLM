"""Gate 2S-4 (D-070) shared configuration: complete DiffusionGemma-26B-A4B LongBench-v2 ``dg_lbv2_strat60`` (60/60 x
15 arms) + clean locked-clock 1755 MHz live B=1 W on the pre-registered first 30 items + 5-GLOBAL H100 E2E
(``Global_Supervisor/GATE2S_4_DG_LONGBENCHV2_HANDOFF.md``).

This gate completes the Gate 2S-2 Stage 5 panel that was guard-stopped at item 41/60. It reuses the following unchanged:

* the frozen Gate 2S-2 private cohort ``dg_lbv2_strat60``, read-only (20 short / 20 medium / 20 long, interleaved
  s0, m0, l0, ..., ``enable_thinking=True``, cap 8192; the first 30 items are the clean-W subset). The public
  ``item_key`` is the Gate 2S-2 key, so records merge item by item;
* the Gate 2S-2 live runtime ``gate2s2_dg_runner`` (``setup`` / ``install_runtime`` / ``build_worker`` / ``set_arm`` /
  ``request``). ``bound_namespace()`` re-points its module-level ``c`` at a copy of ``gate2s2_common`` that carries
  this study's paths, lease clock, cutoff and sealed guard. The arm resolution (``gate2s2_common.Arm`` /
  ``make_sota_route``: Gate 3 ``ResidentPagedFA4`` in-house arms, ``CountedSotaRoute`` + ``flashblock_dg_class``
  with ``qblock = R``, ``DensePrefixLayers5``, and the frozen Gate 1.15 BLASST fit) stays identical to Gate 2S-2;
* Gate 2S-2's completed prefix: ``dense_full_fix51994`` 60/60 audit + 30/30 clean, ``allkept_fa4`` / ``em:2`` /
  ``geo@90`` / ``geo@95`` 41/60 audit (items 0..40), and the 16 real first-refresh keep maps of each map arm.
  Everything is read-only; merges write new public files under this study.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import types

from experiments import gate2s1_common as g2s1
from experiments import gate2s2_common as g2s2
from experiments.gate2a1_common import (  # noqa: F401  (re-exported)
    GPU_UUID, LOCK_MHZ, PIN_OVERLAY, PIN_PYTHON, PRIMAL, git, holm, read, sha, sha_text, split_arm, utc, write)
from experiments.gate2a2_common import pareto_undominated, tree_snapshot  # noqa: F401
from experiments.gate2s1_common import correlation, scan_file, scan_tree  # noqa: F401

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "results/gate2s4_dg_lbv2_complete_20261217"
LEASE = STUDY / "reservation/attempt001"
PRIVATE = STUDY / "private"
PRIVATE_CACHE = STUDY / "private_cache"
PROTOCOL_DIR = STUDY / "protocol"
PROTOCOL = PROTOCOL_DIR / "gate2s4_protocol.json"
COHORTS = STUDY / "cohorts"
SHARDS = PRIVATE / "shards"
S0 = STUDY / "stage0"
S1 = STUDY / "stage1_inhouse/attempt001"
S2 = STUDY / "stage2_clean30/attempt001"
S3 = STUDY / "stage3_sota/attempt001"
S4 = STUDY / "stage4_e2e/attempt001"
MERGED = STUDY / "merged/attempt001"
FINAL = STUDY / "final_report/attempt001"
RECEIPTS = STUDY / "receipts"
TARGET_HOURS = (5.0, 7.0)
WORKER_CUTOFF_HOURS = 9.25             # generation processes (Stages 0C-3)
STAGE4_CUTOFF_HOURS = 10.0             # Stage 4 (0.2 h) may start after the Stage 3 guard; release < 10.5 h
HARD_CAP_HOURS = 10.5
WATCHDOG_HOURS = 10.2
# Pre-registered monotone item-boundary guards (lease hours; ``ItemGuard`` semantics: item i starts only while
# lease_now + running-mean item seconds <= guard). Stages 1 and 2 have generous safety guards that should never fire;
# Stage 3 uses the handoff's 9.25 h.
GUARDS = {"stage1": 3.0, "stage2a": 3.5, "stage2b": 4.0, "stage3": 9.25}
GUARD_INIT_S = {"stage1": 60.0, "stage2a": 16.0, "stage2b": 60.0, "stage3": 470.0}

PANEL = "dg_lbv2_strat60"
LABEL = "previously_examined_stratified_60"
N_ITEMS = 60
BUCKETS = ("short", "medium", "long")
PREFIX_N = 41                          # Gate 2S-2 completed in-house audit prefix: items 0..40
STAGE1_ITEMS = range(41, 60)
CLEAN_ITEMS = range(0, 30)
STAGE3_ITEMS = range(0, 60)

# ------------------------------------------------------------------------------------------------ frozen inputs
GATE2S2 = REPO / "results/gate2s2_dg_fair_sota_20261216"
GATE2S3 = REPO / "results/gate2s3_humaneval164_20261216"
G2S2_PROTOCOL = GATE2S2 / "protocol/gate2s2_protocol.json"
G2S2_MANIFEST = GATE2S2 / "cohorts/cohort_manifest.json"
G2S2_COHORT = GATE2S2 / "private/cohorts/dg_lbv2_strat60.json"
G2S2_GOLD = GATE2S2 / "private/cohorts/dg_lbv2_strat60.gold.json"
G2S2_STAGE5 = GATE2S2 / "stage5_lbv2/attempt001" / PANEL
G2S2_SHARDS = GATE2S2 / "private/shards" / PANEL
G2S2_REAL_MAPS = GATE2S2 / "private/real_maps"
G2S2_SCORES = GATE2S2 / "private/scores"
MODEL = g2s2.MODEL
BLASST_ALPHA, BLASST_BETA = g2s2.BLASST_ALPHA, g2s2.BLASST_BETA
G3_SELECTOR_ADOPTION = g2s2.G3_SELECTOR_ADOPTION

FROZEN_FILES = ("experiments/gate1_11_kernels.py", "experiments/gate1_13_kernels.py", "experiments/gate3_kernels.py",
                "experiments/gate3_dg_consumer.py", "experiments/gate1_15_sota.py",
                "results/gate1_15_protocol_sota_audit_20261209/final_report/attempt001/sealed_cohort_inventory.json")
READ_ONLY = FROZEN_FILES + ("Global_Supervisor", "results/gate2a1_longbenchv2_20261212",
                            "results/gate2a2_ruler_long_20261214", "results/gate2s1_paper_sota_e2e_20261215",
                            "results/gate2s2_dg_fair_sota_20261216", "results/gate2s3_humaneval164_20261216",
                            "experiments/gate2s2_common.py", "experiments/gate2s2_dg_runner.py",
                            "experiments/gate2s2_dg_e2e.py", "experiments/gate2s2_cohorts.py",
                            "experiments/gate2s2_report.py")
SEALED_MARKERS = ("ruler4k", "ruler_4k", "unseen_4k", "4k_unseen", "parents", "aime26", "aime_26", "gw90k_bfs_reserve",
                  "confirmation_reserve")

# ------------------------------------------------------------------------------------------------ arms (D-070 sec. 3)
DENSE_FULL, DENSE_PW = g2s2.DENSE_FULL, g2s2.DENSE_PW
GEO90, GEO95 = g2s2.GEO90, g2s2.GEO95
INHOUSE6 = (DENSE_FULL, DENSE_PW, "allkept_fa4", "em:2", GEO90, GEO95)
LB_SOTA9 = ("sota:allkept_exact", "sota:mage@paper_k1024_d5", "sota:mage@nom95", "sota:sparse_d@paper_r30",
            "sota:flashblock_sparsed@paper_r30", "sota:flashblock@tau2", "sota:step_dllm@paper_d4",
            "sota:risa@paper_def", "sota:blasst@paper_cal70")
ARMS15 = INHOUSE6 + LB_SOTA9
assert len(ARMS15) == 15 == len(set(ARMS15)) and set(LB_SOTA9) == set(g2s2.LB_SOTA9)
AUDIT5 = (DENSE_FULL, "allkept_fa4", "em:2", GEO90, GEO95)          # 60/60 audit arms (in-house + dense)
STAGE1_ARMS = ("allkept_fa4", "em:2", GEO90, GEO95)
CLEAN5 = (DENSE_FULL, DENSE_PW, "em:2", GEO90, GEO95)
STAGE2B_ARMS = (DENSE_PW, "em:2", GEO90, GEO95)
PARITY_ARMS = ("allkept_fa4", GEO95)
SMOKE_SOTA = ("sota:flashblock@tau2", "sota:mage@paper_k1024_d5")
MAP_ARMS = ("em:2", GEO90, GEO95)
REAL_MAP_ITEMS = 16
SCORED_AUDIT14 = AUDIT5 + LB_SOTA9                                   # audit-scored arms (dense_piecewise: clean30)
CONTROLS = g2s2.CONTROLS
PARITY_FIELDS = ("output_sha256", "N", "C", "T", "canvas_calls", "finish_reason")


def Arm(name):
    if name not in ARMS15:
        raise KeyError(f"Gate 2S-4 refuses arm {name}")
    return g2s2.Arm(name)


setting_class = g2s2.setting_class
method_class = g2s2.method_class
effkv_aggregate = g2s2.effkv_aggregate
arm_dir = g2s2.arm_dir


def blasst_constants():
    """Frozen Gate 1.15 DG fit via ``gate2s2_common.blasst_constants`` (the value Gate 2S-2 froze and used)."""
    bl = g2s2.blasst_constants()
    assert abs(bl["c70"] - 48147.54583904056) < 1e-6, bl["c70"]
    return dict(bl, handoff_quoted_c70=48148.94,
                handoff_note="the handoff quotes c70 = 48148.94; alpha * exp(0.70 * beta) on the frozen fit = 48147.55 "
                             "(0.003 % rounding in the handoff text); the frozen formula value used by Gate 2S-2 is "
                             "used")


# ------------------------------------------------------------------------------------------------ public writers
EXTRA_FORBIDDEN = ("output_ids", "prompt_token_ids", "token_ids")


def forbidden_keys_in(obj, path=""):
    hits = g2s1.forbidden_keys_in(obj, path)
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k) in EXTRA_FORBIDDEN:
                hits.append(f"{path}/{k}")
            if isinstance(v, (dict, list, tuple)):
                hits += [h for h in forbidden_keys_in(v, f"{path}/{k}") if h.rsplit("/", 1)[-1] in EXTRA_FORBIDDEN]
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            hits += [h for h in forbidden_keys_in(v, f"{path}/{i}") if h.rsplit("/", 1)[-1] in EXTRA_FORBIDDEN]
    return sorted(set(hits))


def write_public(path, value, exist_ok=False):
    hits = forbidden_keys_in(value)
    if hits:
        raise ValueError(f"forbidden public keys {hits[:5]}")
    return g2s1.write(path, value, exist_ok=exist_ok)


def append_public(path, value):
    hits = forbidden_keys_in(value)
    if hits:
        raise ValueError(f"forbidden public keys {hits[:5]}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")


# ------------------------------------------------------------------------------------------------ guards
def read_only_clean():
    out = {}
    for p in READ_ONLY:
        out[p] = dict(diff=git("diff", "HEAD", "--stat", "--", p),
                      status=git("status", "--porcelain", "--untracked-files=no", "--", p))
    ok = all(not v["diff"] and not v["status"] for v in out.values())
    return dict(paths=out, unchanged=ok, gate2s2_tree=tree_snapshot(GATE2S2), gate2s3_tree=tree_snapshot(GATE2S3))


def assert_read_only():
    rec = read_only_clean()
    if not rec["unchanged"]:
        raise AssertionError(f"read-only Gate 2S-4 inputs changed: {rec['paths']}")
    return rec


def sealed_guard(*names):
    for name in names:
        low = str(name).lower()
        if any(m in low for m in SEALED_MARKERS):
            raise SystemExit(f"Gate 2S-4 refuses sealed reserve material: {name}")


def git_identity():
    return dict(git_commit=git("rev-parse", "HEAD"), branch=git("branch", "--show-current"),
                dirty_tracked=bool(git("status", "--porcelain", "--untracked-files=no")))


# ------------------------------------------------------------------------------------------------ lease clock
def lease_hours(lease=None):
    lease = Path(lease or LEASE)
    started = datetime.fromisoformat(read(lease / "lease.json")["started_utc"])
    return (datetime.now(timezone.utc) - started).total_seconds() / 3600


def release_requested():
    return (LEASE / "release_requested.json").exists() or (STUDY / "release_requested.flag").exists()


def checkpoint(stop_hours=WORKER_CUTOFF_HOURS, cap=WORKER_CUTOFF_HOURS):
    if lease_hours() >= min(stop_hours, cap) or release_requested():
        raise TimeoutError("Gate 2S-4 worker cutoff reached")


def bind_caches(prefix="dg_"):
    for env, leaf in (("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                      ("CUDA_CACHE_PATH", "cuda"), ("HF_MODULES_CACHE", "hf_modules"), ("VLLM_CACHE_ROOT", "vllm")):
        os.environ[env] = str(PRIVATE_CACHE / (prefix + leaf))


# ------------------------------------------------------------------------------------------------ Gate 2S-2 rebinding
def bound_namespace(stop_cap=WORKER_CUTOFF_HOURS):
    """A copy of ``gate2s2_common`` with this study's paths / lease clock / cutoff / sealed guard (arm resolution,
    SOTA routes, EffKV and BLASST unchanged). Assigned to ``gate2s2_dg_runner.c`` / ``gate2s2_dg_e2e.c`` at run
    time; no Gate 2S-2 file is modified."""
    ns = types.ModuleType("gate2s4_bound_gate2s2_common")
    ns.__dict__.update({k: v for k, v in vars(g2s2).items() if not k.startswith("__")})
    ns.__dict__.update(
        STUDY=STUDY, LEASE=LEASE, PRIVATE=PRIVATE, PRIVATE_CACHE=PRIVATE_CACHE, PROTOCOL=PROTOCOL, COHORTS=COHORTS,
        SHARDS=SHARDS, REAL_MAPS=G2S2_REAL_MAPS, S0=S0, S1=S1, S2=S2, S3=S3, S4=S4, S5=S3, FINAL=FINAL,
        QUEUE=STUDY / "queue", TARGET_HOURS=TARGET_HOURS, WORKER_CUTOFF_HOURS=stop_cap, HARD_CAP_HOURS=HARD_CAP_HOURS,
        sealed_guard=sealed_guard, lease_hours=lease_hours,
        checkpoint=lambda stop_hours=stop_cap: checkpoint(stop_hours, stop_cap), bind_caches=bind_caches,
        read_only_clean=read_only_clean, assert_read_only=assert_read_only, git_identity=git_identity,
        PANELS=(PANEL,), PANEL_STAGE={PANEL: MERGED}, ARMS22=ARMS15, Arm=Arm, gate2s4=True)
    return ns


# ------------------------------------------------------------------------------------------------ records / io
def load_jsonl(path):
    path = Path(path)
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def g2s2_records(phase, arm):
    """Gate 2S-2 public Stage 5 records (read-only), keyed by item_key."""
    return {r["item_key"]: r for r in load_jsonl(G2S2_STAGE5 / phase / arm_dir(arm) / "records.jsonl")}


def stage_dir(stage):
    return {"stage1": S1, "stage2a": S2, "stage2b": S2, "stage3": S3}[stage]


def leaf(stage, phase, arm):
    return stage_dir(stage) / PANEL / phase / arm_dir(arm)


def own_records(stage, phase, arm):
    return {r["item_key"]: r for r in load_jsonl(leaf(stage, phase, arm) / "records.jsonl")}


def shard_path(phase, arm, key):
    return SHARDS / PANEL / phase / arm_dir(arm) / f"{key}.json"


def write_private(path, value):
    path = Path(path)
    assert "private" in path.parts, path
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(value, f)
    os.replace(tmp, path)


def json_digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def same_trajectory(a, b, fields=PARITY_FIELDS):
    """Bit-exact output + native trajectory equality of two request records (fields absent from both are skipped)."""
    return all(a.get(f) == b.get(f) for f in fields if f in a or f in b)


# ------------------------------------------------------------------------------------------------ statistics
def bootstrap_ratio(num, den, draws=10_000, seed=20261217):
    """Item-paired bootstrap of sum(num) / sum(den) (95% percentile CI) + geometric-mean per-item ratio."""
    import numpy as np
    x, y = np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)
    assert x.shape == y.shape and x.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(draws, x.size))
    r = x[idx].sum(1) / y[idx].sum(1)
    lo, hi = np.percentile(r, [2.5, 97.5])
    return dict(n=int(x.size), ratio=float(x.sum() / y.sum()), ci_lo=float(lo), ci_hi=float(hi),
                geo_mean_ratio=float(np.exp(np.mean(np.log(x / y)))))


def paired_scores(a, b, draws=10_000, seed=20261215, margin=None):
    """Item-paired bootstrap (x100 pp) + exact McNemar over aligned 0/1 vectors (``gate2s1_common.paired_binary``)."""
    return g2s1.paired_binary(a, b, draws=draws, seed=seed, margin=margin)


def did(sota, sota_ctrl, geo, geo_ctrl, draws=10_000, seed=20261215):
    """Consumer-matched DiD per item ``(SOTA - sota:allkept_exact) - (geo - allkept_fa4)`` (positive = SOTA loses
    less than geo relative to its own consumer control), item-paired bootstrap CI (x100 pp)."""
    from experiments.gate2a1_common import paired_bootstrap
    x = [int(bool(s)) - int(bool(sc)) for s, sc in zip(sota, sota_ctrl, strict=True)]
    y = [int(bool(g)) - int(bool(gc)) for g, gc in zip(geo, geo_ctrl, strict=True)]
    out = paired_bootstrap(x, y, draws=draws, seed=seed)
    out["definition"] = "(SOTA - sota:allkept_exact) - (geo - allkept_fa4), per item, x100 pp; positive = SOTA " \
                        "loses less than geo"
    return out


def percentile_ci(samples, q=(2.5, 97.5)):
    import numpy as np
    lo, hi = np.percentile(np.asarray(samples, dtype=np.float64), q)
    return float(lo), float(hi)


def linear_fit(xs, ys):
    """Least-squares ``y = a + b x``."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.
    return my - b * mx, b


def finite(x):
    return x is not None and isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
