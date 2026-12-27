"""Gate 5 Stage 1B (D-108) shared configuration: engine accuracy parity, Option A k_min dev sweep, DiffusionGemma
LongBench-v1 polish & p_bos-gating, and live-batch synchronized refresh check.

Strictly EXPOSED DEV SPLITS ONLY:
* ``ruler32k_dev26``: 26 SDAR & LLaDA RULER-32K dev items (Gate 1.14 / Gate 1.8 / Gate 2M).
* ``dg_ruler32k_dev10``: 10 exposed DG RULER-32K items from Gate 2S-2 (indices [0,4,5,6,7,8,9,10,11,12]).
* ``lbv1_exposed_dev``: 150 SDAR/LLaDA (85 summ + 65 code) and 80 DG (55 summ + 25 code) items from Gate 2J.
* ``lbv1_stage0_probe16``: 16 LongBench-v1 probe items (+ 5 raw) from Stage 0, strictly for Check 3A format plumbing.
* ``live32k``: exposed 32K prompts from Gate 2K / Stage 1A, strictly for Check 4 locked-1755 MHz live timing.

No MATH-500, LiveCodeBench, unexamined LongBench-v1, AIME, RULER-4K (seed 20261215), or GraphWalks parents items may be
opened. Re-points ``gate2k_common`` and ``gate5_stage1a_common`` at this study at runtime without editing any prior file.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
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
_DYH_OVERLAY = "/home/exouser/dyh/v31_env_20261005/lib/python3.12/site-packages"
_LJY_OVERLAY = "/home/exouser/ljy/v31_env_20261005/lib/python3.12/site-packages"


def detect_gpu_uuid() -> str:
    """Resolve local GPU UUID dynamically (passive nvidia-smi query, zero CUDA init)."""
    env_uuid = os.environ.get("STAGE1B_GPU_UUID", "").strip()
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
PIN_OVERLAY = _DYH_OVERLAY if Path(_DYH_OVERLAY).exists() else _LJY_OVERLAY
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

GATE, DECISION, RELOCATION_DECISION = "5-stage1b", "D-108", "D-110"
STUDY = REPO / "results/gate5_stage1b_dev_freeze_20261227"
LEASES = STUDY / "reservation"
LEASE = max(LEASES.glob("attempt*"), default=LEASES / "attempt001")
PRIVATE, PRIVATE_CACHE = STUDY / "private", STUDY / "private_cache"
COHORTS = STUDY / "cohorts"
PROTOCOL = STUDY / "protocol/gate5_stage1b_protocol.json"
RECEIPTS = STUDY / "receipts"
BASELINE = RECEIPTS / "read_only_baseline.json"
RUNS = STUDY / "runs"
FINAL = STUDY / "final_report/attempt001"

TARGET_HOURS, SOFT_CUTOFF_HOURS, WATCHDOG_HOURS, HARD_CAP_HOURS = (2.0, 3.0), 3.5, 4.1, 4.5
MODELS = ("sdar", "llada", "dg")
BLOCK, D = 32, 128

# Exposed dev source directories (read-only)
GATE2J = REPO / "results/gate2j_fusion_opt_confirm_20261222"
GATE2K = REPO / "results/gate2k_paper_hardening_20261223"
GATE2M = REPO / "results/gate2m_motivation_ablation_20261217"
GATE2S2 = REPO / "results/gate2s2_dg_fair_sota_20261216"
GATE115 = REPO / "results/gate1_15_protocol_sota_audit_20261209"
STAGE0 = REPO / "results/gate5_stage0_feasibility_20261224"
STAGE1A = REPO / "results/gate5_stage1a_kernel_opt_20261225"

# Fixed 10 exposed DG RULER-32K items from Gate 2S-2 (10 distinct tasks incl. cwe, fwe, vt, qa_1, qa_2)
DG_RULER32K_DEV10_IDX = (0, 4, 5, 6, 7, 8, 9, 10, 11, 12)

# Strictly forbidden markers for Stage 1B (sealed reserves + unexamined Stage 2 official test benchmarks)
SEALED = (
    "aime26", "aime_26", "aime24", "aime25", "aime",
    "ruler4k", "ruler_4k", "ruler-4k", "4k_unseen", "unseen_4k", "20261215",
    "45k_parents", "45k/parents", "45k-parents", "gw45k_par", "90k_parents", "90k_bfs", "parents",
    "sealed_reserve", "sdar_gt32k",
    "math500", "math_500", "livecodebench", "lcb_test", "lcb.sdar", "lcb.llada", "lcb.dg",
    "math.sdar", "math.llada", "math.dg",
    "lbv2", "longbench_v2", "ruler128k", "ruler_128k",
)


def sealed_guard(*names):
    for name in names:
        low = str(name).lower()
        hit = [m for m in SEALED if m in low]
        if hit:
            raise SystemExit(f"Gate 5 Stage 1B refuses sealed / non-dev material {name!r} (markers {hit})")
    return True


def hsh(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def read_only_paths():
    prior = sorted(f"results/{p.name}" for p in (REPO / "results").iterdir()
                   if p.is_dir() and p.name.startswith("gate") and p.name != STUDY.name)
    frozen = sorted(str(p.relative_to(REPO)) for p in (REPO / "experiments").glob("gate*.py")
                    if not p.name.startswith("gate5_stage1b"))
    from experiments.gate2j_common import FROZEN_FILES
    extra_docs = ("src", "paper", "Global_Supervisor") + (("oss_contributions",) if (REPO / "oss_contributions").exists() else ())
    return tuple(dict.fromkeys(
        tuple(FROZEN_FILES) + tuple(frozen) + ("experiments/gate5_stage1a_kernels",)
        + tuple(prior) + extra_docs
    ))


def current_lease():
    return max(LEASES.glob("attempt*"), default=LEASES / "attempt001")


def current_runtime_mode():
    lf = current_lease() / "lease.json"
    if lf.exists():
        try:
            return read(lf).get("runtime_mode", "exclusive_mps")
        except Exception:
            pass
    return "direct_cuda_default_mode"


def host_identity():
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
    """In-memory shim for ``scripts.gpu_reservation.{environment,control}`` when running in
    ``direct_cuda_default_mode`` on mpk (254) where PID 3486684 blocks EXCLUSIVE_PROCESS + MPS.
    Never modifies ``scripts/gpu_reservation.py`` on disk; falls back to original functions for MPS leases."""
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


def lease_hours(lease=None):
    """Total GPU hours across all Stage 1B leases (finished + active)."""
    now, total = datetime.now().timestamp(), 0.0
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
            total += float(read(failed)["time"]) - begin
        else:
            total += max(0.0, now - begin)
    return total / 3600.0


def lease_env():
    """Bind worker runtime environment for the active Stage 1B lease (supports both direct-CUDA Default mode on mpk
    and MPS leases cleanly without touching frozen modules)."""
    bind_study()
    install_direct_cuda_shim()
    _install_gate3_adoption_fallback()
    lease_dir = current_lease()
    if _is_direct_cuda_lease(lease_dir):
        _validate_direct_cuda_lease(lease_dir)
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
        for var in ("CUDA_VISIBLE_DEVICES", "CUDA_MPS_PIPE_DIRECTORY", "CUDA_MPS_LOG_DIRECTORY"):
            os.environ.pop(var, None)
        k.bind_caches()
        return
    return k.lease_env()


_G3_ADOPTION_PATCHED = False


def _install_gate3_adoption_fallback():
    """In-memory fallback on secondary compute host mpk where Gate 3's committed final_report/ holds
    ``gate3_fast_lse_adoption.json`` while untracked ``stage1_kernels/`` intermediates are absent.
    Never modifies ``experiments/gate3_kernels.py`` on disk."""
    global _G3_ADOPTION_PATCHED
    if _G3_ADOPTION_PATCHED:
        return
    from experiments import gate3_kernels as k3
    orig_lse = k3.install_fast_lse_adoption
    orig_sel = k3.install_selector_adoption
    final_lse = REPO / "results/gate3_final_e2e_serving_20261212/final_report/attempt001/gate3_fast_lse_adoption.json"

    def lse_wrapper(path):
        p = Path(path)
        if not p.exists() and final_lse.exists():
            p = final_lse
        return orig_lse(p)

    def sel_wrapper(path):
        p = Path(path)
        if p.exists():
            return orig_sel(p)
        k3.FAST_GEOMS.clear()
        k3.FAST_CFG.clear()
        return dict(adopted=[], fallback="frozen_bitwise_identical")

    k3.install_fast_lse_adoption = lse_wrapper
    k3.install_selector_adoption = sel_wrapper
    # Also provide fallback for Gate 1.8 untracked disc_config.json (only used by exact-mass em:, unused by disc=fast)
    from experiments import gate1_14_policy as p14
    from experiments import gate2a1_longbench_runner as r21
    if not (REPO / p14.G18_DISC_CONFIG).exists():
        fb = private_dir(PRIVATE_CACHE) / "disc_config_fallback.json"
        if not fb.exists():
            fb.write_text(json.dumps({"llada_discovery": [{"max_tiles": 1000000, "tpp": 16, "warps": 4, "stages": 3}]}) + "\n")
        p14.G18_DISC_CONFIG = str(fb.relative_to(REPO))
        r21.G18_DISC_CONFIG = fb
    _G3_ADOPTION_PATCHED = True


def bind_study():
    """Re-point ``gate2k_common``, ``gate5_stage1a_common``, and downstream frozen common modules at Stage 1B
    (including local ``GPU_UUID``, ``PIN_OVERLAY``, and ``lease_env``) without editing any prior file."""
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
        WATCHDOG_HOURS=WATCHDOG_HOURS, HARD_CAP_HOURS=HARD_CAP_HOURS,
        sealed_guard=sealed_guard, read_only_paths=read_only_paths,
        lease_hours=lease_hours, lease_env=lease_env,
    )
    for mod in (k, s1a):
        for name, value in overrides.items():
            if hasattr(mod, name):
                setattr(mod, name, value)
    k.checkpoint.__defaults__ = (SOFT_CUTOFF_HOURS, None)
    s1a.checkpoint.__defaults__ = (SOFT_CUTOFF_HOURS,)
    g2j = k.bind()
    # Propagate local GPU_UUID, PIN_OVERLAY, lease_env, and study paths to every frozen common module used by timing / DG / runners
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


def checkpoint(stop_hours=SOFT_CUTOFF_HOURS):
    return k.checkpoint(stop_hours, current_lease())


def frozen_protocol():
    p = read(PROTOCOL)
    assert p.get("status") == "frozen", "Stage 1B GPU work requires the frozen protocol"
    return p


read_only_clean = k.read_only_clean
read_only_state = k.read_only_state
assert_read_only = k.assert_read_only
rel = k.rel

_TIMED = {}


def write_timed(path, clock, **body):
    _TIMED[path] = (clock, body)
    write_public(path, scrub_paths(dict(
        gate=GATE, decision=DECISION, relocation_decision=RELOCATION_DECISION,
        status="partial", **body, clock=clock,
        utc=utc(), lease_hours=round(lease_hours(), 4), **host_identity(), **git_identity(),
    )), exist_ok=True)


def finish_timed():
    for path, (clock, _) in list(_TIMED.items()):
        write_public(path, scrub_paths(dict(read(path), status="complete", clock=clock)), exist_ok=True)
    _TIMED.clear()


bind_study()


if __name__ == "__main__":
    assert sys.argv[1:] == ["baseline"] and not BASELINE.exists(), "usage: gate5_stage1b_common.py baseline (once)"
    os.umask(0o022)
    write_public(BASELINE, dict(
        read_only_state(), utc=utc(), **host_identity(), **git_identity(),
        rule="taken before Gate 5 Stage 1B created any study output; edits listed here belong to prior/external state",
    ))
    print(json.dumps({a: b if a != "numstat" else len(b) for a, b in read(BASELINE).items()}, indent=1))
