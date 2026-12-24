"""Gate 1.16 (D-052) shared configuration: study paths, lease clock and cutoffs, frozen-kernel assertion, sealed-
reserve guard, privacy scanner and file helpers for the Dual-Mode Top-p / explicit-lambda ``R1-Geo`` campaign.

All outputs live under ``results/gate1_16_dual_topp_20261210/``. The frozen kernels ``experiments/gate1_11_kernels.py``
(sha256 ``e4fdf1e8...``) and ``experiments/gate1_13_kernels.py`` (sha256 ``146f1750...``) and every Gate 1.5B-1.15
module are imported read-only; ``assert_frozen()`` checks both hashes and runs in every stage. Workers stop at the
strict 11.5 GPU-hour cutoff from the lease start (or once ``release_requested.json`` exists); the lease is released
and verified before 12.0 GPU-hours. Exposed development cohorts only: every Gate 2 unseen reserve stays sealed.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "results/gate1_16_dual_topp_20261210"
LEASE = STUDY / "reservation/attempt001"
PRIVATE = STUDY / "private"
PRIVATE_CACHE = STUDY / "private_cache"
S0P = STUDY / "stage0_prep/attempt001"
S0F = STUDY / "stage0_forensic/attempt001"
S1 = STUDY / "stage1_kernels/attempt001"
S2A = STUDY / "stage2_screen/attempt001"
S2B = STUDY / "stage2_matrix/attempt001"
S3 = STUDY / "stage3_latency/attempt001"
FINAL = STUDY / "final_report/attempt001"
QUEUE = STUDY / "queue"
TARGET_HOURS = (8.0, 10.5)
WORKER_CUTOFF_HOURS = 11.5
HARD_CAP_HOURS = 12.0
GPU_UUID = "GPU-1ef41b0c-39fa-fea6-ec30-392d06c5e0ee"
PIN_PYTHON = "/home/exouser/miniconda3/envs/ljy_dlm/bin/python"
PIN_OVERLAY = "/home/exouser/dyh/v31_env_20261005/lib/python3.12/site-packages"

FROZEN = {
    "experiments/gate1_11_kernels.py": "e4fdf1e8e2c10324f4066791a68ccf9e01fb495ac0ff12f1ff768e30b5f2e668",
    "experiments/gate1_13_kernels.py": "146f175093389c1414be5d37347a3ed98a8ebd98521fac789813fea28a52593c",
}
G113 = REPO / "results/gate1_13_principled_alloc_fast_lse_20261208"
G114 = REPO / "results/gate1_14_model3_sdar_onboard_20261209"
G115 = REPO / "results/gate1_15_protocol_sota_audit_20261209"
FAST_LSE_ADOPTION = G113 / "stage1_kernels/attempt001/fast_lse_adoption.json"
SDAR_WEIGHTS = G114 / "private/models/sdar_8b_chat_b32"
LLADA_WEIGHTS = REPO / "results/multi_model_value_20261030/attempt001/private/models/llada22"
PRIMAL_ARM = "geo:2:disc=fast"

# Sealed Gate 2 reserves (never opened): GW-45K parents n=31, GW-90K BFS n=26, GW-90K parents n=38, SDAR LongBench-v2,
# fresh unseen RULER seed 20261215. Any path / panel / arm containing one of these markers is refused.
SEALED_MARKERS = ("unseen", "longbench", "graphwalks90k", "gw90k", "gw-90k", "90k", "parents", "confirm", "reserve",
                  "20261215")
# Exposed development cohorts allowed in Gate 1.16 (model, panel) -> n
EXPOSED = {("llada", "ruler32k"): 26, ("llada", "ruler4k"): 130, ("llada", "humaneval"): 164,
           ("sdar", "ruler32k"): 26, ("sdar", "ruler4k"): 130, ("sdar", "humaneval"): 164,
           ("dg", "graphwalks45k"): 15, ("dg", "humaneval"): 164, ("llada", "aime26_probe"): 5}

# Privacy: forbidden public keys (handoff list) plus the Gate 1.7 raw-field rule and credential patterns.
FORBIDDEN_KEYS = ("text", "prompt", "completion", "answer", "gold")
FORBIDDEN_FIELDS = re.compile(r'"(prompt|text|gold|outputs|answer|completion|prediction|answer_prefix)"\s*:\s*["\[]'
                              r'|"(ids|tokens|input_ids|token_ids|output_ids)"\s*:\s*\[\s*\d')
FORBIDDEN_KEY_ANY = re.compile(r'"(text|prompt|completion|answer|gold)"\s*:')
CREDENTIALS = re.compile(r"hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|sk-[A-Za-z0-9]{32,}"
                         r"|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----|xox[abpr]-[A-Za-z0-9-]{20,}")
BINARY_SUFFIX = {".pt", ".pth", ".npy", ".npz", ".safetensors", ".bin", ".pkl", ".pickle", ".parquet", ".arrow"}
PRIVATE_PARTS = {"private", "private_cache", "cache"}
TEXT_SUFFIX = {".json", ".jsonl", ".csv", ".md", ".txt", ".log", ".sh", ".tsv", ".xml"}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value, exist_ok=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w" if exist_ok else "x") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    return path


def utc():
    return datetime.now(timezone.utc).isoformat()


def assert_frozen():
    got = {rel: sha(REPO / rel) for rel in FROZEN}
    bad = {rel: h for rel, h in got.items() if h != FROZEN[rel]}
    if bad:
        raise AssertionError(f"frozen kernel hash mismatch: {bad}")
    return got


def lease_hours(lease=None):
    lease = Path(lease or LEASE)
    started = datetime.fromisoformat(read(lease / "lease.json")["started_utc"])
    return (datetime.now(timezone.utc) - started).total_seconds() / 3600


def checkpoint(stop_hours=WORKER_CUTOFF_HOURS, lease=None):
    lease = Path(lease or LEASE)
    if lease_hours(lease) >= min(stop_hours, WORKER_CUTOFF_HOURS) or (lease / "release_requested.json").exists():
        raise TimeoutError("Gate 1.16 worker cutoff reached")


def sealed_guard(*names):
    for name in names:
        low = str(name).lower()
        if any(m in low for m in SEALED_MARKERS):
            raise SystemExit(f"Gate 1.16 refuses sealed Gate 2 material: {name}")


def private_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.chmod(0o700)
    return path


def bind_caches():
    """Private Triton / CUDA / inductor / HF-modules / vLLM caches under the study (purged before closeout)."""
    for env, leaf in (("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                      ("CUDA_CACHE_PATH", "cuda"), ("HF_MODULES_CACHE", "hf_modules"), ("VLLM_CACHE_ROOT", "vllm")):
        os.environ[env] = str(PRIVATE_CACHE / leaf)


def lease_env():
    """MPS client environment of the held lease (CUDA_VISIBLE_DEVICES cleared, offline HF)."""
    from scripts.gpu_reservation import environment
    os.environ.update(environment(LEASE), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    bind_caches()


# ------------------------------------------------------------------------------------------------ privacy scanner
def scan_file(path, rel=None):
    """Findings of one public file (forbidden keys / raw fields / credentials / binaries / private paths)."""
    path = Path(path)
    rel = rel or str(path)
    parts = set(Path(rel).parts)
    if PRIVATE_PARTS & parts:
        return [dict(file=rel, rule="private_path")]
    if path.is_symlink():
        return [dict(file=rel, rule="symlink")]
    if path.suffix in BINARY_SUFFIX:
        return [dict(file=rel, rule="binary_tensor_or_dataset")]
    data = path.read_bytes()
    if b"\x00" in data[:8192]:
        return [dict(file=rel, rule="binary_content")]
    text = data.decode("utf-8", errors="replace")
    out = []
    hit = FORBIDDEN_FIELDS.search(text)
    if hit:
        out.append(dict(file=rel, rule="raw_text_or_token_field", field=hit.group(1) or hit.group(2)))
    if path.suffix in (".json", ".jsonl"):
        hit = FORBIDDEN_KEY_ANY.search(text)
        if hit:
            out.append(dict(file=rel, rule="forbidden_key", field=hit.group(1)))
    if CREDENTIALS.search(text):
        out.append(dict(file=rel, rule="credential_pattern"))
    return out


def scan_tree(root, *, base=REPO):
    """Zero-exception raw privacy scan of every non-private file under ``root`` and the mode of every private dir."""
    root = Path(root)
    findings, files, bad_modes = [], 0, []
    for p in sorted(root.rglob("*")):
        rel = str(p.relative_to(base))
        if p.is_dir():
            if p.name in ("private", "private_cache") and (p.stat().st_mode & 0o777) != 0o700:
                bad_modes.append(dict(dir=rel, mode=oct(p.stat().st_mode & 0o777)))
            continue
        if PRIVATE_PARTS & set(p.relative_to(root).parts):
            continue
        files += 1
        findings += scan_file(p, rel)
    return dict(files_scanned=files, findings=findings, private_dirs_not_0700=bad_modes,
                passed=not findings and not bad_modes)


def forbidden_keys_in(obj, path=""):
    """Recursive forbidden-key check for a JSON-able object (used before every public write)."""
    hits = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k) in FORBIDDEN_KEYS:
                hits.append(f"{path}/{k}")
            hits += forbidden_keys_in(v, f"{path}/{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            hits += forbidden_keys_in(v, f"{path}[{i}]")
    return hits


def write_public(path, value, exist_ok=False):
    hits = forbidden_keys_in(value)
    if hits:
        raise ValueError(f"forbidden public keys {hits[:5]}")
    return write(path, value, exist_ok=exist_ok)


def source_hashes(paths):
    return {p: sha(REPO / p) for p in paths if (REPO / p).exists()}


# ------------------------------------------------------------------------------------------------ harness re-pointing
SOURCES = ("experiments/gate1_16_common.py", "experiments/gate1_16_kernels.py", "experiments/gate1_16_policy.py",
           "experiments/gate1_16_llada_runner.py", "experiments/gate1_16_sdar_runner.py",
           "experiments/gate1_16_dg_runner.py", "experiments/gate1_16_capture.py")


def repoint_g111():
    """Point ``experiments.gate1_11_common`` (used by the inherited Gate 1.8-1.13 harnesses) at Gate 1.16 and install
    the adopted Gate 1.13 fast-lse launch table (the frozen ``geo:2:disc=fast`` configuration)."""
    from experiments import gate1_11_common as c
    from experiments import gate1_13_kernels as k13
    assert_frozen()
    c.STUDY, c.LEASE, c.FIRST_LEASE = STUDY, LEASE, LEASE
    c.PRIVATE_CACHE = PRIVATE_CACHE
    c.WORKER_CUTOFF_HOURS, c.HARD_CAP_HOURS = WORKER_CUTOFF_HOURS, HARD_CAP_HOURS
    c.FINAL = FINAL
    c.S1, c.S2, c.S3, c.S35 = S1, S2A, S3, S3
    c.gate116 = True
    k13.install_adoption(FAST_LSE_ADOPTION)
    return c


def preimport():
    """Bind every Gate 1.8-1.16 module before an inherited harness swaps the ``experiments`` package."""
    from experiments import gate1_13_common as g13
    g13.preimport()
    import experiments.gate1_14_policy  # noqa: F401
    import experiments.gate1_16_kernels  # noqa: F401
    import experiments.gate1_16_policy  # noqa: F401
    import experiments.numerical_qk_reuse.v27_fa4  # noqa: F401
