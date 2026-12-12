"""Gate 1.18 (D-056) shared configuration: study paths, lease clock and cutoffs, frozen-kernel / read-only Gate
1.16-1.17 / review-memo / Global_Supervisor assertions, the dev-only RULER cohort registry, the sealed-reserve guard
and the runtime re-pointing of the read-only Gate 1.16 / 1.17 harness modules at the Gate 1.18 study.

All outputs live under ``results/gate1_18_rce_balanced_20261211/``. Frozen kernels ``experiments/gate1_11_kernels.py``
(``e4fdf1e8...``) and ``experiments/gate1_13_kernels.py`` (``146f1750...``), every verified Gate 1.16 and Gate 1.17
source / test (SHA-256 of the public Gate 1.17 receipt) and both independent review memos are asserted in every stage
(``assert_frozen``). Budget: target 6.5-8.5 GPU-h, strict worker cutoff 9.5 GPU-h from the lease start (or once
``release_requested.json`` exists), budget guard 7.0 h (Stage 3 before Tier 2), hard verified release < 10.0 GPU-h.
Exposed development cohorts and the fresh dev-only RULER seeds 202612110..202612113 only: every Gate 2 unseen reserve
stays sealed (``sealed_guard``).
"""
from __future__ import annotations

from pathlib import Path

from experiments import gate1_16_common as g16
from experiments import gate1_17_common as g17
from experiments.gate1_16_common import (BINARY_SUFFIX, FORBIDDEN_KEYS, FROZEN, GPU_UUID, PIN_OVERLAY,  # noqa: F401
                                         PIN_PYTHON, PRIVATE_PARTS, SEALED_MARKERS, forbidden_keys_in, private_dir,
                                         read, scan_file, scan_tree, sha, utc, write, write_public)

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "results/gate1_18_rce_balanced_20261211"
LEASE = STUDY / "reservation/attempt001"
PRIVATE = STUDY / "private"
PRIVATE_CACHE = STUDY / "private_cache"
DEV_COHORTS = PRIVATE / "dev_cohorts"
S0P = STUDY / "stage0_prep/attempt001"
S0F = STUDY / "stage0_forensic/attempt001"
S1 = STUDY / "stage1_kernels/attempt001"
S2 = STUDY / "stage2_eval/attempt001"
S3 = STUDY / "stage3_frontier/attempt001"
FINAL = STUDY / "final_report/attempt001"
QUEUE = STUDY / "queue"
TARGET_HOURS = (6.5, 8.5)
BUDGET_GUARD_HOURS = 7.0
WORKER_CUTOFF_HOURS = 9.5
HARD_CAP_HOURS = 10.0
PRIMAL_ARM = "geo:2:disc=fast"
G113, G114 = g16.G113, g16.G114
G116 = REPO / "results/gate1_16_dual_topp_20261210"
G117 = REPO / "results/gate1_17_cond_topp_20261210"
G115 = REPO / "results/gate1_15_protocol_sota_audit_20261209"
SEALED_INVENTORY = G115 / "final_report/attempt001/sealed_cohort_inventory.json"
REVIEWS = REPO / "results/gate1_18_design_reviews_20261211"
SDAR_WEIGHTS, LLADA_WEIGHTS = g16.SDAR_WEIGHTS, g16.LLADA_WEIGHTS
GATE2_RULER_SEED = 20261215

# Verified Gate 1.17 files (read-only in Gate 1.18; SHA-256 equal to results/gate1_17_.../receipt.json).
FROZEN17 = {
    "experiments/gate1_17_common.py": "f9a61f25606b425068d52f2f720f1c26f6987c117fc50598ae2996bd8b3056b9",
    "experiments/gate1_17_dg_runner.py": "534554d94d74558af3e96652ec6b629ce98675ddd2d274deeb01f5da966ffb58",
    "experiments/gate1_17_e2e.py": "8198b495949822a323b2b1590c8b44b97eccba0cec86659daf5132bfbc8e03d1",
    "experiments/gate1_17_git.py": "76ae39588771d129236a019b2e312ba0d8f5ab7c416357156359399911430894",
    "experiments/gate1_17_kernels.py": "39271b1967ddda56b474b02e37434a0ffed70c71b3ea1b90a57e15e2dd3f78a4",
    "experiments/gate1_17_llada_runner.py": "59d1bf729498e5311bf11fc70faf70ba45d9cdba7808ac15ffb10d988e6ba99a",
    "experiments/gate1_17_policy.py": "e1275ae49cad9f23a1d482c860ef02c6dbbbd7bd7e6f6b9eabe5d14037b433ff",
    "experiments/gate1_17_queue.py": "5b0b3937be7040e2c5f2b739a093aaf70b98fd1f3651513ff89f22b64611fa8a",
    "experiments/gate1_17_report.py": "58ebafd353353f3020d29760e5a0e3b060f5292e43492bad085ebeee1d5e2942",
    "experiments/gate1_17_sdar_runner.py": "27002824625a68adcc9a5ca0a82499d061719864dac8ef1cd00edfbf8f7a92f5",
    "experiments/gate1_17_stage1.py": "61f1950b3ed79e23030bdb7c6f26e63744ebf876f169a22a5cada6269440d3ff",
    "tests/test_gate1_17_e2e.py": "dec4dee789ff2fc4db099f1796efe24a4c53a922dbe0f2087ca454addd93b6a2",
    "tests/test_gate1_17_kernels.py": "7ff83eb286231882c5484b046c5e62d45b1808f24b4ad30a402911ff3be9936f",
    "tests/test_gate1_17_policy.py": "ec03cef854214cf1962f688d9f4df3b79e39f61e54772090093de2e8e288f2e2",
    "tests/test_gate1_17_queue.py": "5413fb0f6ccd86bf3680eea32fe9d7c859e7111ce3d422a3d07d1a8ce73e86a7",
    "tests/test_gate1_17_report.py": "72d6118c9c6b42163eb9271639c55945acd2fd71405142ef78e468f21c9e8c44",
    "tests/test_gate1_17_runners.py": "7edeadcf55ad18aa694ba1b59833f759a906a1d7cc005a21675993351b2a401a",
}
# Independent design reviews (read-only inputs of D-056).
FROZEN_REVIEWS = {
    "results/gate1_18_design_reviews_20261211/reviewer1.md": None,
    "results/gate1_18_design_reviews_20261211/reviewer2.md": None,
}

# Fresh dev-only RULER cohorts (official RULER generator, per-task caps; mode-0700 private/dev_cohorts/).
# name -> (context length, items per task, base seed); per-task generator seed = base + 1000 * task_index.
COHORTS = {
    "ruler32k_cal": (32768, 2, 202612110),
    "ruler32k_dev65": (32768, 5, 202612111),
    "ruler64k_dev39": (65536, 3, 202612112),
    "ruler128k_dev26": (131072, 2, 202612113),
}
COHORT_MODELS = {"ruler32k_cal": ("llada", "sdar"), "ruler32k_dev65": ("llada", "sdar"),
                 "ruler64k_dev39": ("llada",), "ruler128k_dev26": ("llada",)}
# Exposed development cohorts allowed in Gate 1.18 (model, panel) -> n.
EXPOSED = {("llada", "ruler32k_cal"): 26, ("llada", "ruler32k_dev65"): 65, ("llada", "ruler64k_dev39"): 39,
           ("llada", "ruler128k_dev26"): 26, ("llada", "humaneval"): 164, ("llada", "ruler32k"): 26,
           ("sdar", "ruler32k_cal"): 26, ("sdar", "ruler32k_dev65"): 65, ("sdar", "ruler32k"): 26,
           ("sdar", "ruler4k"): 130, ("sdar", "humaneval"): 164,
           ("dg", "graphwalks45k"): 15, ("dg", "humaneval"): 164}

SOURCES = tuple(f"experiments/gate1_18_{n}.py" for n in (
    "common", "git", "cohorts", "kernels", "consumer", "policy", "capture", "screen", "e2e", "llada_runner",
    "sdar_runner", "dg_runner", "stage1", "queue", "report"))


def review_hashes():
    return {rel: sha(REPO / rel) for rel in FROZEN_REVIEWS}


def gs_identity():
    files = sorted(p for p in (REPO / "Global_Supervisor").rglob("*") if p.is_file())
    return {str(p.relative_to(REPO)): sha(p) for p in files}


def assert_frozen():
    """Frozen Gate 1.11 / 1.13 kernels, every verified Gate 1.16 source (``gate1_17_common.assert_frozen``) and every
    verified Gate 1.17 source / test, byte-identical (SHA-256); Global_Supervisor and the two review memos equal the
    Stage 0A snapshot once it exists."""
    got = g17.assert_frozen()
    bad = {rel: sha(REPO / rel) for rel, h in FROZEN17.items() if sha(REPO / rel) != h}
    if bad:
        raise AssertionError(f"read-only Gate 1.17 source changed: {bad}")
    snap = S0P / "readonly_snapshot.json"
    if snap.exists():
        ref = read(snap)
        now_gs, now_rev = gs_identity(), review_hashes()
        if now_gs != ref["global_supervisor_sha256"]:
            raise AssertionError("Global_Supervisor changed since the Stage 0A snapshot")
        if now_rev != ref["review_sha256"]:
            raise AssertionError("design review memos changed since the Stage 0A snapshot")
    return got


def lease_hours():
    return g16.lease_hours(LEASE)


def checkpoint(stop_hours=WORKER_CUTOFF_HOURS):
    if lease_hours() >= min(stop_hours, WORKER_CUTOFF_HOURS) or (LEASE / "release_requested.json").exists():
        raise TimeoutError("Gate 1.18 worker cutoff reached")


def sealed_guard(*names):
    for name in names:
        low = str(name).lower()
        if any(m in low for m in SEALED_MARKERS):
            raise SystemExit(f"Gate 1.18 refuses sealed Gate 2 material: {name}")


def source_hashes(paths=SOURCES):
    return {p: sha(REPO / p) for p in paths if (REPO / p).exists()}


def install():
    """Re-point the read-only Gate 1.16 and Gate 1.17 configuration modules (and through them the Gate 1.8-1.17
    harnesses) at the Gate 1.18 study, lease, private caches and cutoffs. Runtime attribute binding only; no file is
    modified. ``g16.gate117`` is set so that a later ``gate1_17_common.install()`` is a no-op."""
    if getattr(g16, "gate118", False):
        return g16
    assert_frozen()
    for mod in (g16, g17):
        mod.STUDY, mod.LEASE, mod.PRIVATE, mod.PRIVATE_CACHE = STUDY, LEASE, PRIVATE, PRIVATE_CACHE
        mod.S0P, mod.S1, mod.S2A, mod.S2B, mod.S3, mod.FINAL, mod.QUEUE = S0P, S1, S2, S2, S3, FINAL, QUEUE
        mod.TARGET_HOURS, mod.WORKER_CUTOFF_HOURS, mod.HARD_CAP_HOURS = TARGET_HOURS, WORKER_CUTOFF_HOURS, \
            HARD_CAP_HOURS
        mod.EXPOSED = dict(EXPOSED)
        mod.sealed_guard = sealed_guard
    g16.S0F = S0F
    g16.SOURCES = tuple(dict.fromkeys(tuple(g16.SOURCES) + tuple(g17.SOURCES) + SOURCES))
    g17.SOURCES = tuple(dict.fromkeys(tuple(g17.SOURCES) + SOURCES))
    g16.gate117 = True
    g16.gate118 = True
    return g16


def lease_env():
    install()
    g16.lease_env()


def weights_manifest(root):
    return g17.weights_manifest(root)


def cohort_path(name, model):
    if name not in COHORTS or model not in COHORT_MODELS[name]:
        raise KeyError(f"no Gate 1.18 dev cohort {name} for {model}")
    return DEV_COHORTS / f"{name}.{model}.json"
