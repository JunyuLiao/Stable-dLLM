"""Gate 1.17 (D-054) shared configuration: study paths, lease clock and cutoffs, frozen-kernel / read-only Gate 1.16
assertions, sealed-reserve guard and the re-pointing of the read-only Gate 1.16 harness at the Gate 1.17 study.

All outputs live under ``results/gate1_17_cond_topp_20261210/``. Frozen kernels ``experiments/gate1_11_kernels.py``
(``e4fdf1e8...``) and ``experiments/gate1_13_kernels.py`` (``146f1750...``) are asserted in every stage
(``assert_frozen``), together with the verified Gate 1.16 sources (``experiments/gate1_16_*.py``, read-only, imported
and re-pointed at runtime exactly as Gate 1.16 re-pointed ``gate1_11_common``). Budget: target 3.5-4.5 GPU-h, strict
worker cutoff 5.5 GPU-h from the lease start (or once ``release_requested.json`` exists), hard verified release
< 6.0 GPU-h. Exposed development cohorts only: every Gate 2 unseen reserve stays sealed (``sealed_guard``).
"""
from __future__ import annotations

from pathlib import Path

from experiments import gate1_16_common as g16
from experiments.gate1_16_common import (BINARY_SUFFIX, FORBIDDEN_KEYS, FROZEN, GPU_UUID, PIN_OVERLAY,  # noqa: F401
                                         PIN_PYTHON, PRIVATE_PARTS, SEALED_MARKERS, forbidden_keys_in, private_dir,
                                         read, scan_file, scan_tree, sha, utc, write, write_public)

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "results/gate1_17_cond_topp_20261210"
LEASE = STUDY / "reservation/attempt001"
PRIVATE = STUDY / "private"
PRIVATE_CACHE = STUDY / "private_cache"
S0P = STUDY / "stage0_prep/attempt001"
S1 = STUDY / "stage1_kernels/attempt001"
S2A = STUDY / "stage2_screen/attempt001"
S2B = STUDY / "stage2_matrix/attempt001"
S3 = STUDY / "stage3_frontier/attempt001"
FINAL = STUDY / "final_report/attempt001"
QUEUE = STUDY / "queue"
TARGET_HOURS = (3.5, 4.5)
WORKER_CUTOFF_HOURS = 5.5
HARD_CAP_HOURS = 6.0
PRIMAL_ARM = "geo:2:disc=fast"
G113, G114, G116 = g16.G113, g16.G114, REPO / "results/gate1_16_dual_topp_20261210"
SDAR_WEIGHTS, LLADA_WEIGHTS = g16.SDAR_WEIGHTS, g16.LLADA_WEIGHTS

# Verified Gate 1.16 files (read-only in Gate 1.17; committed locally in Stage 0).
FROZEN16 = {
    "experiments/gate1_16_capture.py": "73171ab527fae78bce9e36886a24a7004700ac719597f59e71fc4e11060039de",
    "experiments/gate1_16_common.py": "5cc64ef4ddde6a6ee11072e4cdf4e475ccc37178ed79d6a20bf39030751acde2",
    "experiments/gate1_16_dg_runner.py": "f49f3a4f9d811bb137456fe13a9bfc79e0f8bfde697904b8e5e9ab10cc854c6e",
    "experiments/gate1_16_e2e.py": "a96d49ad172a9ac1ae1413166af6813028a6c3e15df60c6a267516630e9e2505",
    "experiments/gate1_16_forensic.py": "4c17f93f9aa8ed778f155e63b90b52593a6c15845b118159371ac0272ac1b85b",
    "experiments/gate1_16_git.py": "1a58634d24710bf3ce60c6ebea2d6960dea298dc85cb0b0736a780f29283ff55",
    "experiments/gate1_16_kernels.py": "156fbc36df3120d48df684f0e98a871f241e6e005a483daa85ad581429338d5e",
    "experiments/gate1_16_llada_runner.py": "923daf3a01336ce7214fbaa580d28baae044941e01653ff1aa438bfabcd47946",
    "experiments/gate1_16_policy.py": "f01a5067e330a7503b4fb5a221f0bce53afda42761b7c41d02d62b70e9b0f647",
    "experiments/gate1_16_queue.py": "e93770d79ca6667089a5d99cd08b55c2b399b5181eed9a8bdec04150de9ed7d7",
    "experiments/gate1_16_report.py": "4eb21688cb1e8c1c60ee131015a8cc2feb0df7eaf789c19955725d3ea07dd5b9",
    "experiments/gate1_16_sdar_runner.py": "a0a69862b8057c5fe82138c9143c40a35ddde2094ff9d52355f79df3d67391c8",
    "experiments/gate1_16_stage1.py": "47b9d1d8e41ac50477acec4e155b2e6ad16c4c68de95e2077333bd71bde08d0f",
}

# Exposed development cohorts allowed in Gate 1.17 (model, panel) -> n.
EXPOSED = {("llada", "ruler32k"): 26, ("llada", "ruler4k"): 130, ("llada", "humaneval"): 164,
           ("sdar", "ruler32k"): 26, ("sdar", "ruler4k"): 130, ("sdar", "humaneval"): 164,
           ("dg", "graphwalks45k"): 15, ("dg", "humaneval"): 164}

SOURCES = ("experiments/gate1_17_common.py", "experiments/gate1_17_kernels.py", "experiments/gate1_17_policy.py",
           "experiments/gate1_17_llada_runner.py", "experiments/gate1_17_sdar_runner.py",
           "experiments/gate1_17_dg_runner.py", "experiments/gate1_17_stage1.py", "experiments/gate1_17_e2e.py",
           "experiments/gate1_17_queue.py", "experiments/gate1_17_report.py", "experiments/gate1_17_git.py")


def assert_frozen():
    """Frozen Gate 1.11 / 1.13 kernels and every verified Gate 1.16 source, byte-identical (SHA-256)."""
    got = g16.assert_frozen()
    bad = {rel: sha(REPO / rel) for rel, h in FROZEN16.items() if sha(REPO / rel) != h}
    if bad:
        raise AssertionError(f"read-only Gate 1.16 source changed: {bad}")
    return got


def lease_hours():
    return g16.lease_hours(LEASE)


def checkpoint(stop_hours=WORKER_CUTOFF_HOURS):
    if lease_hours() >= min(stop_hours, WORKER_CUTOFF_HOURS) or (LEASE / "release_requested.json").exists():
        raise TimeoutError("Gate 1.17 worker cutoff reached")


def sealed_guard(*names):
    for name in names:
        low = str(name).lower()
        if any(m in low for m in SEALED_MARKERS):
            raise SystemExit(f"Gate 1.17 refuses sealed Gate 2 material: {name}")


def source_hashes(paths=SOURCES):
    return {p: sha(REPO / p) for p in paths if (REPO / p).exists()}


def install():
    """Re-point the read-only Gate 1.16 configuration module (and through it the Gate 1.8-1.16 harnesses) at the
    Gate 1.17 study, lease, private caches and cutoffs. Runtime attribute binding only; no file is modified."""
    if getattr(g16, "gate117", False):
        return g16
    assert_frozen()
    g16.STUDY, g16.LEASE, g16.PRIVATE, g16.PRIVATE_CACHE = STUDY, LEASE, PRIVATE, PRIVATE_CACHE
    g16.S0P, g16.S1, g16.S2A, g16.S2B, g16.S3, g16.FINAL, g16.QUEUE = S0P, S1, S2A, S2B, S3, FINAL, QUEUE
    g16.TARGET_HOURS, g16.WORKER_CUTOFF_HOURS, g16.HARD_CAP_HOURS = TARGET_HOURS, WORKER_CUTOFF_HOURS, HARD_CAP_HOURS
    g16.EXPOSED = dict(EXPOSED)
    g16.SOURCES = tuple(g16.SOURCES) + tuple(SOURCES)
    g16.sealed_guard = sealed_guard
    g16.gate117 = True
    return g16


def lease_env():
    install()
    g16.lease_env()


def weights_manifest(root):
    """(relative path, size, mtime_ns) of every file of a read-only model directory, plus SHA-256 of the small
    (< 64 MiB) files; the tensor shards are identified by size + mtime (hashing them twice per gate is avoided)."""
    root = Path(root)
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            st = p.stat()
            rec = dict(size=st.st_size, mtime_ns=st.st_mtime_ns)
            if st.st_size < (64 << 20):
                rec["sha256"] = sha(p)
            out[str(p.relative_to(root))] = rec
    return out
