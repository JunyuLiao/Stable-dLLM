"""Gate 5 Stage 2 — Lease 2 (D-106/D-109/D-111/D-112/D-114) shared configuration for DiffusionGemma-26B-A4B
on full official unfiltered ``MATH-500`` (500 items) and 16-task English+Code ``LongBench-v1`` (3,750 items).

Execution host: ``mpk`` (``GPU-c7326dfa-a04b-3ff0-9345-8442439e70ba``).
Branch: ``mpk/gate5-stage2-lease2`` (branched from ``bbee47571``; local commits only, strictly NO ``git push``).
Zero merge collision with ``126`` Lease 1: all Lease 2 outputs live under
``results/gate5_stage2_official_eval_20261228/{lease2_dg_lbv1_math,reservation/lease2,final_report/lease2_attempt001}``.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments import gate2k_common as k  # noqa: E402
from experiments import gate5_stage1a_common as s1a  # noqa: E402
from experiments.gate2k_common import (  # noqa: E402,F401  (re-exported)
    LOCK_MHZ, PIN_PYTHON, append_csv, append_public, git, git_identity, load_jsonl,
    paired_bootstrap, private_dir, read, scan_tree, scrub_paths, utc, write_csv, write_private, write_public)

_DEFAULT_MPK_UUID = "GPU-c7326dfa-a04b-3ff0-9345-8442439e70ba"
_LJY_OVERLAY = "/home/exouser/ljy/v31_env_20261005/lib/python3.12/site-packages"
_DYH_OVERLAY = "/home/exouser/dyh/v31_env_20261005/lib/python3.12/site-packages"


def detect_gpu_uuid() -> str:
    """Resolve local GPU UUID dynamically via passive nvidia-smi (zero CUDA init)."""
    env_uuid = os.environ.get("LEASE2_GPU_UUID", "").strip()
    if env_uuid:
        return env_uuid
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15,
        ).stdout.strip().splitlines()
        if out and out[0].strip().startswith("GPU-"):
            return out[0].strip()
    except Exception:
        pass
    return _DEFAULT_MPK_UUID


GPU_UUID = detect_gpu_uuid()
PIN_OVERLAY = _LJY_OVERLAY if Path(_LJY_OVERLAY).exists() else _DYH_OVERLAY
_PIN_CUTLASS = str(Path(PIN_OVERLAY) / "nvidia_cutlass_dsl/dsl_packages")
for _ov in (_PIN_CUTLASS, PIN_OVERLAY):
    if Path(_ov).exists() and _ov not in sys.path[:3]:
        sys.path.insert(1, _ov)
_ov_entries = [p for p in (PIN_OVERLAY, _PIN_CUTLASS) if Path(p).exists()]
if _ov_entries:
    _cur_pp = [x for x in os.environ.get("PYTHONPATH", "").split(":") if x]
    os.environ["PYTHONPATH"] = ":".join(_ov_entries + [x for x in _cur_pp if x not in _ov_entries])

HOSTNAME = socket.gethostname()
ADVISORY_LOCK = Path(f"/tmp/dllm_gpu_{GPU_UUID}.lock")

# ------------------------------------------------------------------------------------------------ campaign paths
GATE = "5-stage2-lease2"
DECISIONS = ("D-106", "D-109", "D-111", "D-112", "D-114")
DECISION = "D-114"
PARENT_COMMIT = "bbee47571"
BRANCH_NAME = "mpk/gate5-stage2-lease2"

CAMPAIGN_ROOT = REPO / "results/gate5_stage2_official_eval_20261228"
STUDY = CAMPAIGN_ROOT / "lease2_dg_lbv1_math"
LEASES = CAMPAIGN_ROOT / "reservation/lease2"
LEASE = max(LEASES.glob("attempt*"), default=LEASES / "attempt001")
FINAL = CAMPAIGN_ROOT / "final_report/lease2_attempt001"

PRIVATE = STUDY / "private"
PRIVATE_CACHE = STUDY / "private_cache"
COHORTS = STUDY / "cohorts"
PROTOCOL = STUDY / "protocol/lease2_protocol.json"
RECEIPTS = STUDY / "receipts"
BASELINE = RECEIPTS / "read_only_baseline.json"
RUNS = STUDY / "runs"

# ------------------------------------------------------------------------------------------------ budgets & model
TARGET_HOURS = (10.5, 12.0)
SOFT_CUTOFF_HOURS = 12.5
HARD_CAP_HOURS = 13.5
HARD_SAFETY_HOURS = 13.30  # abort inside item loop with 12 min buffer to release cleanly < 13.5 h

MODEL = Path("/home/exouser/.cache/huggingface/hub/models--google--diffusiongemma-26B-A4B-it/snapshots/"
             "f7f5b7f5fa82ffc52addd066915886d497f5517b")
CONTEXT = 131072
RESERVE = 512
GLOBAL_LAYERS = (5, 11, 17, 23, 29)
N_LAYERS = 30
CANVAS = 256
UNITS = 32
SEED = 42
MATH_CAP = 16384
DG_RANKS = 768  # >= 608 (max head_cap at L=131072, s=85%) and >= 280 (MATH-500 s=50%), <= 1024 and % 16 == 0
DG_GPU_MEM_UTIL = 0.88

# Stage 0 & Stage 1B frozen input locations (read-only)
STAGE0_MATH500 = REPO / "results/gate5_stage0_feasibility_20261224/private/data/math500.jsonl"
STAGE1B_SPEC = REPO / "results/gate5_stage1b_dev_freeze_20261227/final_report/attempt001/stage2_frozen_spec.json"
SEALED_INVENTORY = REPO / "results/gate1_15_protocol_sota_audit_20261209/final_report/attempt001/sealed_cohort_inventory.json"
LB_REF = REPO / "reference/LongBench/LongBench"
BLASST_FIT = REPO / "results/gate1_15_protocol_sota_audit_20261209/stage2_exposed_sanity/attempt001/dg_gw45k_b64_attempt003/blasst_calibration_dg_gw45k_b64.json"
GATE2S2_PROTOCOL = REPO / "results/gate2s2_dg_fair_sota_20261216/protocol/gate2s2_protocol.json"
GATE2S3_PROTOCOL = REPO / "results/gate2s3_humaneval164_20261216/protocol/gate2s3_protocol.json"
BLASST_ALPHA = 138.1981573272403
BLASST_BETA = 8.361909812835835

# Frozen Stage 1B method locks
TRACK1_K_MIN = 1536
TRACK2_K_MIN = 0
BOS_MODE = "on"
LBV1_FORMAT = "chat_no_prefill"
DG_EMPTY_THOUGHT = "<|channel>thought\n<channel|>"
DG_EMPTY_THOUGHT_IDS = [100, 45518, 107, 101]

# ------------------------------------------------------------------------------------------------ benchmark definitions
LB_TASKS = {
    "narrativeqa": 200,
    "qasper": 200,
    "multifieldqa_en": 150,
    "hotpotqa": 200,
    "2wikimqa": 200,
    "musique": 200,
    "gov_report": 200,
    "qmsum": 200,
    "multi_news": 200,
    "trec": 200,
    "triviaqa": 200,
    "samsum": 200,
    "passage_count": 200,
    "passage_retrieval_en": 200,
    "lcc": 500,
    "repobench-p": 500,
}
assert sum(LB_TASKS.values()) == 3750

LB_CATEGORIES = {
    "Single-Doc QA": ("narrativeqa", "qasper", "multifieldqa_en"),
    "Multi-Doc QA": ("hotpotqa", "2wikimqa", "musique"),
    "Summarization": ("gov_report", "qmsum", "multi_news"),
    "Few-Shot Learning": ("trec", "triviaqa", "samsum"),
    "Synthetic": ("passage_count", "passage_retrieval_en"),
    "Code": ("lcc", "repobench-p"),
}
TASK_TO_CATEGORY = {t: cat for cat, tasks in LB_CATEGORIES.items() for t in tasks}
assert set(TASK_TO_CATEGORY) == set(LB_TASKS)

# Exact ordered arm lists (Process 1 = FULL vllm, Process 2 = PIECEWISE vllm)
MATH_FULL_ARMS = ("native_dense", "a2:carry:r4@50")
LBV1_FULL_ARMS = ("native_dense", "allkept_fa4", "a2:carry:r4@95", "a2:carry:r4@90", "a2:carry:r4@85")

MATH_SOTA_ARMS = (
    "sota:mage@paper_k512_d5",
    "sota:sparse_d@paper_short",
    "sota:step_dllm@paper_short",
    "sota:flashblock@tau2",
    "sota:risa@paper_def",
    "sota:blasst@paper_cal50",
)
LBV1_SOTA_ARMS = (
    "sota:mage@paper_k1024_d5",
    "sota:sparse_d@paper_r30",
    "sota:step_dllm@paper_d4",
    "sota:flashblock@tau2",
    "sota:risa@paper_def",
    "sota:blasst@paper_cal70",
)

MATH_ARMS = MATH_FULL_ARMS + MATH_SOTA_ARMS
LBV1_ARMS = LBV1_FULL_ARMS + LBV1_SOTA_ARMS
assert len(MATH_ARMS) == 8 and len(LBV1_ARMS) == 11

# Strict scope & sealed-reserve markers forbidden in Lease 2
SEALED_AND_OUT_OF_SCOPE = (
    "aime26", "aime_26", "aime24", "aime25", "aime",
    "ruler4k", "ruler_4k", "ruler-4k", "4k_unseen", "unseen_4k", "20261215",
    "45k_parents", "45k/parents", "45k-parents", "gw45k_par", "90k_parents", "90k_bfs", "parents",
    "sealed_reserve", "sdar_gt32k",
    "livecodebench", "lcb_test", "ruler32k", "ruler128k", "ruler_32k", "ruler_128k",
    "graphwalks", "lbv2", "longbench_v2", "humaneval",
    "sdar", "llada",
)


def sealed_guard(*names) -> bool:
    for name in names:
        low = str(name).lower()
        hit = [m for m in SEALED_AND_OUT_OF_SCOPE if m in low]
        if hit:
            raise SystemExit(f"Gate 5 Stage 2 Lease 2 refuses sealed/out-of-scope material {name!r} (markers {hit})")
    return True


def hsh(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def arm_dir(arm: str) -> str:
    return arm.replace(":", "_").replace("=", "-").replace("@", "_at_")


def blasst_constants() -> dict:
    """Frozen Gate 1.15 DG Algorithm-2 fit verified against committed Gate 2S-2/2S-3 protocols (zero new calibration)."""
    if BLASST_FIT.exists():
        fit = read(BLASST_FIT)["fit"]
        a, b = float(fit["alpha"]), float(fit["beta"])
        src = str(BLASST_FIT.relative_to(REPO))
    else:
        p3 = read(GATE2S3_PROTOCOL)["blasst"]["dg"]
        a, b = float(p3["alpha"]), float(p3["beta"])
        src = str(GATE2S3_PROTOCOL.relative_to(REPO))
    assert (a, b) == (BLASST_ALPHA, BLASST_BETA), (a, b)
    c50 = a * math.exp(b * 0.50)
    c70 = a * math.exp(b * 0.70)
    return dict(
        alpha=a,
        beta=b,
        c50=c50,
        c70=c70,
        source=src,
        rule="c_s = alpha * exp(beta * s); effective lambda = min(1, c / L)",
    )


def arm_spec(panel: str, arm: str) -> dict:
    """Structured metadata & execution parameters for every Lease 2 arm."""
    assert panel in ("dg_math500", "dg_longbench_v1"), panel
    bl = blasst_constants()
    if arm == "native_dense":
        return dict(arm=arm, panel=panel, kind="dense", mode="FULL", layers="vllm",
                    skip=0.0, k_min=0, bos_mode="na", effkv_class="control")
    if arm == "allkept_fa4":
        return dict(arm=arm, panel=panel, kind="allkept", mode="FULL", layers="vllm",
                    skip=0.0, k_min=0, bos_mode="on", effkv_class="control")
    if arm.startswith("a2:carry:r4@"):
        skip_pct = int(arm.split("@")[1])
        k_min = TRACK2_K_MIN if panel == "dg_math500" else TRACK1_K_MIN
        return dict(arm=arm, panel=panel, kind="stable_dllm", mode="FULL", layers="vllm",
                    schedule="a2:carry:r4", skip=skip_pct / 100.0, k_min=k_min,
                    bos_mode="on", refresh="independent_r4", effkv_class="geo")
    if arm.startswith("sota:"):
        base, tag = arm.split("@", 1)
        method = base[5:]
        dense_layers = [5] if tag.endswith("_d5") else []
        info = dict(arm=arm, panel=panel, kind="sota", mode="PIECEWISE", layers="vllm",
                    method=method, tag=tag, dense_layers=dense_layers, effkv_class="sota")
        if method == "blasst":
            c_val = bl["c50"] if tag == "paper_cal50" else bl["c70"]
            info["blasst_c"] = c_val
            info["knob"] = 0.50 if tag == "paper_cal50" else 0.70
        elif method == "mage":
            info["k_tokens"] = 512 if tag == "paper_k512_d5" else 1024
        elif method == "sparse_d":
            info["rho"] = 0.50 if tag == "paper_short" else 0.30
            info["block"] = 32 if tag == "paper_short" else 128
        elif method == "step_dllm":
            info["rho"] = 0.50 if tag == "paper_short" else 0.90
            info["delta"] = 4
            info["block"] = 16
            info["k_min_blocks"] = 1
        elif method == "flashblock":
            info["tau"] = 2
        elif method == "risa":
            info["rho"] = 0.5
            info["block"] = 256
            info["cap_pages"] = 512
            info["cold_pages"] = 128
        else:
            raise KeyError(f"Unknown SOTA method in {arm}")
        return info
    raise KeyError(f"Unknown Lease 2 arm {arm} for {panel}")


def make_sota_method(panel: str, arm: str):
    """Build the exact frozen ``gate1_15_sota`` method object for a Lease 2 SOTA arm."""
    from experiments import gate1_15_sota as S
    from experiments import gate2s2_common as g2s2
    spec = arm_spec(panel, arm)
    assert spec["kind"] == "sota", arm
    m, t = spec["method"], spec["tag"]
    if m == "mage":
        inner = S.Mage(k_tokens=spec["k_tokens"])
        return g2s2.DensePrefixLayers5(inner) if spec["dense_layers"] else inner
    if m == "sparse_d":
        return S.SparseD(rho=spec["rho"], block=spec["block"])
    if m == "step_dllm":
        return S.StepDLLM(rho=spec["rho"], delta=spec["delta"], block=spec["block"], k_min=spec["k_min_blocks"])
    if m == "flashblock":
        return g2s2.flashblock_dg_class()(tau=spec["tau"])
    if m == "risa":
        return S.Risa(rho=spec["rho"], block=spec["block"],
                      cap_pages=spec["cap_pages"], cold_pages=spec["cold_pages"])
    if m == "blasst":
        meth = S.Blasst(c=spec["blasst_c"])
        meth.calibration = spec["blasst_c"]
        return meth
    raise KeyError(arm)


def make_sota_route(panel: str, arm: str, *, audit: bool = True):
    """Build ``CountedSotaRoute`` over DiffusionGemma's 5 GLOBAL layers (``layer0 = 5``, scale 1.0)."""
    from experiments import gate2s1_common as g2s1
    from experiments.gate1_bvsa_selectors import prefix_budget
    spec = arm_spec(panel, arm)
    knob = float(spec.get("knob", 0.50 if panel == "dg_math500" else 0.95))
    route = g2s1.CountedSotaRoute(
        make_sota_method(panel, arm),
        budget_fn=lambda tiles, mand: prefix_budget(tiles, mand, knob),
        scale=1.0,
        audit=audit,
        layers=N_LAYERS,
    )
    route.layer0 = GLOBAL_LAYERS[0]
    return route


# ------------------------------------------------------------------------------------------------ EffKV accounting (D-062)
def effkv_from_counts(kind: str, *, eligible_tiles: float = 0.0, kept_tiles: float = 0.0,
                      refresh_opt_tiles: float = 0.0, eligible_rows: float = 0.0,
                      read_k_rows: float = 0.0, read_v_rows: float = 0.0) -> float:
    """Unified D-062 EffKV/Call over the 5 GLOBAL layers (dense BF16 K + V = 1.000)."""
    if kind in ("dense", "allkept"):
        return 1.0
    if kind == "stable_dllm":
        if eligible_tiles <= 0:
            return 1.0
        return float((kept_tiles + 0.25 * refresh_opt_tiles) / eligible_tiles)
    if kind == "sota":
        if eligible_rows <= 0:
            return 1.0
        return float((0.5 * read_k_rows + 0.5 * read_v_rows) / eligible_rows)
    raise KeyError(kind)


# ------------------------------------------------------------------------------------------------ read-only & lease helpers
def read_only_paths():
    prior = sorted(
        f"results/{p.name}" for p in (REPO / "results").iterdir()
        if p.is_dir() and p.name.startswith("gate") and p.name != CAMPAIGN_ROOT.name
    )
    frozen = sorted(
        str(p.relative_to(REPO)) for p in (REPO / "experiments").glob("gate*.py")
        if not p.name.startswith("gate5_stage2_dg_")
    )
    from experiments.gate2j_common import FROZEN_FILES
    extra = ("src", "paper", "Global_Supervisor", "experiments/gate5_stage1a_kernels", "scripts/gpu_reservation.py")
    if (REPO / "oss_contributions").exists():
        extra = extra + ("oss_contributions",)
    return tuple(dict.fromkeys(tuple(FROZEN_FILES) + tuple(frozen) + tuple(prior) + extra))


def current_lease() -> Path:
    return max(LEASES.glob("attempt*"), default=LEASES / "attempt001")


def current_runtime_mode() -> str:
    lf = current_lease() / "lease.json"
    if lf.exists():
        try:
            d = read(lf)
            if "runtime_mode" in d:
                return str(d["runtime_mode"])
            if d.get("mps_server_pid"):
                return "exclusive_mps"
        except Exception:
            pass
    return "exclusive_mps"


def host_identity() -> dict:
    return dict(hostname=HOSTNAME, gpu_uuid=GPU_UUID, runtime_mode=current_runtime_mode())


def _start_ticks(pid: int) -> int:
    s = Path(f"/proc/{pid}/stat").read_text()
    return int(s[s.rindex(")") + 2:].split()[19])


def _is_direct_cuda_lease(root: Path) -> bool:
    lf = Path(root) / "lease.json"
    if not lf.exists():
        return False
    return read(lf).get("runtime_mode") == "direct_cuda_default_mode"


def _validate_direct_cuda_lease(root: Path) -> dict:
    root = Path(root)
    lf = root / "lease.json"
    assert lf.exists(), f"missing lease.json under {root}"
    lease = read(lf)
    assert lease.get("status") == "held" and not (root / "released.json").exists(), f"lease not held: {lease.get('status')}"
    assert _start_ticks(int(lease["pid"])) == int(lease["pid_start_ticks"]), "stale direct-CUDA lease owner"
    return lease


_GR_PATCHED = False


def install_direct_cuda_shim():
    """In-memory shim for ``scripts.gpu_reservation.{environment,control}`` if fallback ``direct_cuda_default_mode``
    is active. Leaves ``scripts/gpu_reservation.py`` untouched on disk and delegates cleanly for ``exclusive_mps``."""
    global _GR_PATCHED
    if _GR_PATCHED:
        return
    import scripts.gpu_reservation as gr
    orig_env = gr.environment
    orig_ctrl = gr.control

    def env_wrapper(root):
        if _is_direct_cuda_lease(root):
            _validate_direct_cuda_lease(root)
            return {}
        return orig_env(root)

    def ctrl_wrapper(command, env):
        lease_dir = current_lease()
        if _is_direct_cuda_lease(lease_dir) and str(command).startswith("get_client_list "):
            lease = _validate_direct_cuda_lease(lease_dir)
            return f"{lease['keeper_pid']} {os.getpid()}"
        return orig_ctrl(command, env)

    gr.environment = env_wrapper
    gr.control = ctrl_wrapper
    _GR_PATCHED = True


def lease_hours(lease=None) -> float:
    """Total GPU hours across all Lease 2 attempts (finished + active)."""
    now, total = datetime.now(timezone.utc).timestamp(), 0.0
    if not LEASES.exists():
        return 0.0
    for d in sorted(LEASES.glob("attempt*")):
        lf = d / "lease.json"
        if not lf.exists():
            continue
        begin = datetime.fromisoformat(read(lf)["started_utc"]).timestamp()
        ended, failed = d / "released.json", d / "failure.json"
        if ended.exists():
            total += float(read(ended)["elapsed_seconds"])
        elif failed.exists():
            total += max(0.0, float(read(failed)["time"]) - begin)
        else:
            total += max(0.0, now - begin)
    return total / 3600.0


def bind_caches():
    for env, leaf in (("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                      ("CUDA_CACHE_PATH", "cuda"), ("HF_MODULES_CACHE", "hf_modules"),
                      ("VLLM_CACHE_ROOT", "vllm")):
        d = PRIVATE_CACHE / ("dg_" + leaf)
        d.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.environ[env] = str(d)


def lease_env():
    """Bind worker runtime environment for the active Lease 2 reservation (supports both MPS and direct-CUDA)."""
    bind_study()
    install_direct_cuda_shim()
    lease_dir = current_lease()
    if _is_direct_cuda_lease(lease_dir):
        _validate_direct_cuda_lease(lease_dir)
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
        for var in ("CUDA_VISIBLE_DEVICES", "CUDA_MPS_PIPE_DIRECTORY", "CUDA_MPS_LOG_DIRECTORY"):
            os.environ.pop(var, None)
        bind_caches()
        return
    from scripts.gpu_reservation import environment
    os.environ.update(environment(lease_dir), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false")
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    bind_caches()


def bind_study():
    """Re-point frozen common helper modules in memory at Lease 2 paths & local ``GPU_UUID`` without editing disk."""
    global LEASE
    LEASE = current_lease()
    install_direct_cuda_shim()
    overrides = dict(
        GATE=GATE, DECISION=DECISION, STUDY=STUDY, LEASES=LEASES, LEASE=LEASE,
        GPU_UUID=GPU_UUID, PIN_OVERLAY=PIN_OVERLAY,
        PRIVATE=PRIVATE, PRIVATE_CACHE=PRIVATE_CACHE, RENDERED=PRIVATE / "cohorts",
        PROTOCOL=PROTOCOL, RECEIPTS=RECEIPTS, BASELINE=BASELINE,
        S1=RUNS, S2=RUNS, S3=RUNS, FINAL=FINAL,
        TARGET_HOURS=TARGET_HOURS, SOFT_CUTOFF_HOURS=SOFT_CUTOFF_HOURS,
        WATCHDOG_HOURS=HARD_SAFETY_HOURS, HARD_CAP_HOURS=HARD_CAP_HOURS,
        sealed_guard=sealed_guard, read_only_paths=read_only_paths,
        lease_hours=lease_hours, lease_env=lease_env, bind_caches=bind_caches,
    )
    for mod in (k, s1a):
        for name, value in overrides.items():
            if hasattr(mod, name):
                setattr(mod, name, value)
    k.checkpoint.__defaults__ = (SOFT_CUTOFF_HOURS, None)
    s1a.checkpoint.__defaults__ = (SOFT_CUTOFF_HOURS,)
    g2j = k.bind()
    from experiments import gate1_16_common as g16
    from experiments import gate1_18_common as g18
    from experiments import gate2a1_common as g2a1
    from experiments import gate2d_common as g2d
    from experiments import gate2i_common as g2i
    from experiments import gate2m_common as g2m
    from experiments import gate3_common as g3
    for mod in (g2j, g2i, g2m, g2d, g2a1, g3, g16, g18):
        for name in ("GPU_UUID", "PIN_OVERLAY", "STUDY", "LEASE", "PRIVATE", "PRIVATE_CACHE", "FINAL",
                     "lease_hours", "lease_env"):
            if hasattr(mod, name):
                setattr(mod, name, overrides[name])
    return g2j


def soft_cutoff_reached() -> bool:
    lease_dir = current_lease()
    return lease_hours() >= SOFT_CUTOFF_HOURS or (lease_dir / "release_requested.json").exists()


def hard_cap_checkpoint():
    lease_dir = current_lease()
    h = lease_hours()
    if h >= HARD_SAFETY_HOURS or (lease_dir / "release_requested.json").exists():
        raise TimeoutError(f"Lease 2 hard safety guard reached ({h:.3f}h >= {HARD_SAFETY_HOURS:.2f}h)")


def frozen_protocol() -> dict:
    p = read(PROTOCOL)
    assert p.get("status") == "frozen", "Lease 2 GPU work requires frozen lease2_protocol.json"
    return p


def atomic_write_jsonl(path: Path, rows: list[dict], *, private: bool = False):
    path = Path(path)
    if private:
        assert "private" in path.parts, path
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        tmp = path.with_suffix(path.suffix + ".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            for r in rows:
                f.write(json.dumps(r, sort_keys=True) + "\n")
        os.replace(tmp, path)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("w") as f:
            for r in rows:
                f.write(json.dumps(scrub_paths(r), sort_keys=True) + "\n")
        os.replace(tmp, path)


def append_private_jsonl(path: Path, row: dict):
    path = Path(path)
    assert "private" in path.parts, path
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()


read_only_clean = k.read_only_clean
read_only_state = k.read_only_state
assert_read_only = k.assert_read_only
rel = k.rel

bind_study()
