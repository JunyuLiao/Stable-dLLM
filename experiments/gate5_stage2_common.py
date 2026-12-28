"""Gate 5 Stage 2 (D-112) shared configuration: official full-split confirmation runs, Lease 1 (SDAR + LLaDA).

This module owns the study paths, the lease clock, the panel / arm matrix and two guards, and re-points the frozen common
modules of earlier gates at this study at run time, so none of their files is edited.

Guards
* ``sealed_guard`` refuses names of sealed or out-of-scope material (AIME, RULER-4K, GraphWalks, LongBench-v2, HumanEval).
* ``tripwire`` is a Python audit hook: every file that a Stage 2 process opens is checked against the same markers. A hit
  stops the process, and the number of checked files goes into the audit record.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import socket
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2k_common as k  # noqa: E402
from experiments import gate5_stage1a_common as s1a  # noqa: E402
from experiments.gate2k_common import (  # noqa: E402,F401  (re-exported)
    GPU_UUID, PIN_OVERLAY, PIN_PYTHON, append_public, git, git_identity, private_dir, read, scan_tree, scrub_paths, utc,
    write_csv, write_private, write_public)

GATE, DECISION = "5-stage2", "D-112"
STUDY = REPO / "results/gate5_stage2_official_eval_20261228"
LEASE_NAME = "lease1_sdar_llada"
LEASES = STUDY / "reservation"
LEASE = LEASES / "lease1"
PRIVATE, PRIVATE_CACHE = STUDY / "private", STUDY / "private_cache"
RENDERED, GENERATED = PRIVATE / "cohorts", PRIVATE / "ruler_generated"
COHORTS = STUDY / "cohorts"
MANIFEST = COHORTS / "stage2_cohort_manifest.json"
PROTOCOL = STUDY / "protocol/gate5_stage2_protocol.json"
RECEIPTS = STUDY / "receipts"
BASELINE = RECEIPTS / "read_only_baseline.json"
PUBLIC_OUT, PRIVATE_OUT = STUDY / LEASE_NAME, PRIVATE / LEASE_NAME
FINAL = STUDY / "final_report/lease1_attempt001"

TARGET_HOURS, SOFT_CUTOFF_HOURS, WATCHDOG_HOURS, HARD_CAP_HOURS = (8.5, 10.0), 10.5, 11.3, 11.5
STRETCH_SPARE_HOURS = 1.5
SEED, BOOT_DRAWS, BOOT_SEED, BLOCK = 42, 10_000, 20261228, 32
WINDOW = {"sdar": 32768, "llada": 131072, "dg": 131072}

# ------------------------------------------------------------------------------------------------ frozen arms and panels
CONTROLS = ("native_dense", "allkept_fa4")
STABLE_LONG = ("a4b:c2:r4@85", "a4b:c2:r4@90", "a4b:c2:r4@95")
SOTA_LONG = ("sota:mage@paper_k1024_d2", "sota:sparse_d@paper_r30", "sota:step_dllm@paper_d4", "sota:flashblock@tau2",
             "sota:risa@paper_def", "sota:blasst@paper_cal70")
SOTA_MATCHED = ("sota:sparse_d@nom95", "sota:step_dllm@nom95", "sota:blasst@cal95")
SOTA_SHORT = ("sota:mage@paper_k512_d2", "sota:sparse_d@paper_short", "sota:step_dllm@paper_short", "sota:flashblock@tau2",
              "sota:risa@paper_def", "sota:blasst@paper_cal50")
RULER_ARMS = CONTROLS + STABLE_LONG + SOTA_LONG + SOTA_MATCHED                     # 14
LBV1_ARMS = CONTROLS + STABLE_LONG + SOTA_LONG                                     # 11
SHORT_ARMS = ("native_dense", "a4b:c2:r4@50") + SOTA_SHORT                         # 8
STRETCH_ARMS = ("sota:sparse_d@nom95", "sota:step_dllm@nom95")
K_MIN = {1: 1536, 2: 0}                                                            # Option A floor in tokens, per track

# ``shared``: the arms take turns on the same few requests, so every prompt is written into the cache once.
PANELS = {
    "sdar_ruler32k": dict(order=1, label="S1", model="sdar", cohort="ruler32k", kind="ruler", track=1, n=130, slots=8, arms=RULER_ARMS, shared=True),
    "sdar_longbench_v1": dict(order=2, label="S2", model="sdar", cohort="longbench_v1", kind="longbench", track=1, n=3750, slots=8, arms=LBV1_ARMS, shared=True),
    "sdar_math500": dict(order=3, label="S3", model="sdar", cohort="math500", kind="math", track=2, n=500, slots=8, arms=SHORT_ARMS, shared=False),
    "llada_ruler32k": dict(order=4, label="L1", model="llada", cohort="ruler32k", kind="ruler", track=1, n=130, slots=8, arms=RULER_ARMS, shared=True),
    "llada_ruler128k": dict(order=5, label="L2", model="llada", cohort="ruler128k_official130", kind="ruler", track=1, n=130, slots=4, arms=RULER_ARMS, shared=True),
    "llada_lcb_v6": dict(order=6, label="L3", model="llada", cohort="lcb_v6", kind="lcb", track=2, n=175, slots=8, arms=SHORT_ARMS, shared=False),
    "llada_longbench_v1": dict(order=7, label="L4", model="llada", cohort="longbench_v1", kind="longbench", track=1, n=3750, slots=8, arms=LBV1_ARMS, shared=True),
    "llada_math500": dict(order=8, label="L5", model="llada", cohort="math500", kind="math", track=2, n=500, slots=8, arms=SHORT_ARMS, shared=False),
}
MATH_CAP, LCB_CAP = {"sdar": 4096, "llada": 8192}, {"llada": 8192}
PUBLIC_FIELDS = ("idx", "task", "split_part", "prompt_len", "score", "N", "C", "N_over_C", "T", "eligible_tiles", "kept_tiles", "realized_skip",
                 "eff_kv_per_call", "eff_kv_per_canvas", "empty", "hit_cap", "wall_s")
GUARDS = dict(dense_vs_historical_pp=3.0, allkept_vs_dense_pp=1.5, dense_empty_fraction=0.05, lag_dense_flag_pp=2.0)

# ------------------------------------------------------------------------------------------------ read counts of a request
# Summed over layers, query heads and denoising steps; see ``gate5_stage2_arms``.
TALLY = ("tiles", "kept_tiles", "rows", "k_rows", "v_rows", "refresh_tiles", "dense_steps", "select_steps", "sparse_steps")
REFRESH_WEIGHT = 0.25


def eff_kv(kind, t):
    """EffKV per denoising step from a tally (``dict`` over ``TALLY``)."""
    if kind == "control":
        return 1.
    if kind == "stable":
        return (t["kept_tiles"] + REFRESH_WEIGHT * t["refresh_tiles"]) / t["tiles"]
    return .5 * (t["k_rows"] + t["v_rows"]) / t["rows"]


def kind_of(name):
    return "control" if name in ("native_dense", "allkept_fa4") else "sota" if name.startswith("sota:") else "stable"


# ------------------------------------------------------------------------------------------------ guards
SEALED = ("aime", "ruler4k", "ruler_4k", "ruler-4k", "4k_unseen", "unseen_4k", "45k_parents", "45k/parents", "45k-parents", "gw45k", "90k_parents",
          "90k_bfs", "parents", "graphwalks", "gw90k", "sealed_reserve", "confirmation_reserve", "sdar_gt32k", "lbv2", "longbench_v2", "longbench-v2",
          "humaneval", "lcb_test5")
OUT_OF_SCOPE = ("longbenchv2",)                             # only as a name: the folder of Gate 2A-1 is called so and holds BLASST's frozen constants
# Already published RULER-4K material that the inherited duplicate check reads (Gate 1.15 lists it as exposed). The sealed
# RULER-4K split (seed 20261215) has never been generated, so no file of it exists.
EXPOSED_4K = ("study1a_value/attempt001/cells/ruler4k/s97/exact_mass_b/inputs/private/final.json", "diffusion_gemma_ruler4k_value_direction_s70_v19/",
              "gate1_14_model3_sdar_onboard_20261209/private/rendered/ruler4k")
_SEEN = dict(checked=0, exposed_4k=0, installed=False)


def markers(name, extra_ok=()):
    low = str(name).lower()
    if any(x in low for x in extra_ok):
        return []
    return [m for m in SEALED if m in low]


def sealed_guard(*names):
    for name in names:
        hit = markers(name) + [m for m in OUT_OF_SCOPE if m in str(name).lower()]
        if hit:
            raise SystemExit(f"Gate 5 Stage 2 refuses sealed or out-of-scope material {name!r} (markers {hit})")
    return True


def data_file(path):
    """Files the tripwire looks at: everything under ``results/`` and the dataset cache (not source code or packages)."""
    p = str(path)
    return "/results/" in p or p.startswith("results/") or "/hub/datasets--" in p


def own_audit(path):
    """The report's own audit file carries a marker in its prescribed name (``sealed_reserve_audit.json``); only that exact file is let through."""
    p = Path(os.path.abspath(path))
    return p.parent == FINAL and p.name in ("sealed_reserve_audit.json", "sealed_reserve_audit.json.tmp", "sealed_reserve_audit.tmp")


def tripwire(allow_exposed_4k=False):
    """Stop this process if it opens a sealed or out-of-scope data file. ``allow_exposed_4k``: only for the duplicate check."""
    if _SEEN["installed"]:
        return _SEEN
    ok = EXPOSED_4K if allow_exposed_4k else ()

    def hook(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = os.fsdecode(args[0])
        if not data_file(path):
            return
        _SEEN["checked"] += 1
        if ok and any(x in path.lower() for x in ok):
            _SEEN["exposed_4k"] += 1
            return
        # the panel name of this study's own root never contains a marker, so the whole path can be checked
        hit = [] if own_audit(path) else markers(path)
        if hit:
            raise RuntimeError(f"sealed-reserve tripwire: a Stage 2 process tried to open data with markers {hit}")
    sys.addaudithook(hook)
    _SEEN["installed"] = True
    return _SEEN


def tripwire_record():
    return {a: b for a, b in _SEEN.items()}


def hsh(text):
    return hashlib.sha256(text.encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def slug(arm):
    """File name of an arm: ``sota:mage@paper_k512_d2`` -> ``sota_mage_paper_k512_d2``."""
    return arm.replace(":", "_").replace("@", "_")


# ------------------------------------------------------------------------------------------------ frozen files
def read_only_paths():
    prior = sorted(f"results/{p.name}" for p in (REPO / "results").iterdir()
                   if p.is_dir() and p.name.startswith("gate") and not p.name.startswith("gate5_stage2"))
    frozen = sorted(str(p.relative_to(REPO)) for p in (REPO / "experiments").glob("gate*.py") if not p.name.startswith("gate5_stage2"))
    from experiments.gate2j_common import FROZEN_FILES
    docs = tuple(d for d in ("src", "paper", "Global_Supervisor", "oss_contributions") if (REPO / d).exists())
    return tuple(dict.fromkeys(tuple(FROZEN_FILES) + tuple(frozen) + ("experiments/gate5_stage1a_kernels",) + tuple(prior) + docs))


def untracked_state():
    """Names, sizes and times of the files under the frozen paths that Git does not track (Git cannot show edits to them)."""
    exist = [p for p in read_only_paths() if (REPO / p).exists()]
    names = git("ls-files", "--others", "--", *exist).splitlines()                 # including ignored files, e.g. private/
    rows = []
    for n in sorted(names):
        try:
            s = (REPO / n).stat()
            rows.append(f"{n}\t{s.st_size}\t{s.st_mtime_ns}")
        except OSError:
            rows.append(f"{n}\tmissing")
    return rows


def lease_hours(lease=None):
    """GPU hours of Lease 1 so far (a second reservation of the same lease would be ``lease1_*`` and also counts)."""
    now, total = datetime.now().timestamp(), 0.
    for d in sorted(LEASES.glob("lease1*")):
        lf = d / "lease.json"
        if not lf.exists():
            continue
        begin = datetime.fromisoformat(read(lf)["started_utc"]).timestamp()
        ended, failed = d / "released.json", d / "failure.json"
        total += float(read(ended)["elapsed_seconds"]) if ended.exists() else (float(read(failed)["time"]) if failed.exists() else now) - begin
    return total / 3600


def current_lease():
    held = [d for d in sorted(LEASES.glob("lease1*")) if (d / "lease.json").exists() and not (d / "failure.json").exists()]
    return held[-1] if held else LEASE


def bind_study():
    """Re-point the frozen common modules (paths, lease clock, guards) at this study. Call again after importing a Stage 0
    module, because those re-point ``gate2k_common`` at their own study when they are imported."""
    ours = dict(GATE=GATE, DECISION=DECISION, STUDY=STUDY, LEASES=LEASES, LEASE=current_lease(), PRIVATE=PRIVATE, PRIVATE_CACHE=PRIVATE_CACHE,
                RENDERED=RENDERED, PROTOCOL=PROTOCOL, RECEIPTS=RECEIPTS, BASELINE=BASELINE, S1=STUDY / "runs", S2=STUDY / "runs", S3=STUDY / "runs",
                FINAL=FINAL, TARGET_HOURS=TARGET_HOURS, SOFT_CUTOFF_HOURS=SOFT_CUTOFF_HOURS, WATCHDOG_HOURS=WATCHDOG_HOURS, HARD_CAP_HOURS=HARD_CAP_HOURS,
                sealed_guard=sealed_guard, read_only_paths=read_only_paths, lease_hours=lease_hours)
    for mod in (k, s1a):
        for name, value in ours.items():
            if hasattr(mod, name):
                setattr(mod, name, value)
    k.checkpoint.__defaults__ = (WATCHDOG_HOURS, None)
    s1a.checkpoint.__defaults__ = (WATCHDOG_HOURS,)
    k.bind()
    from experiments import gate1_16_common, gate1_18_common, gate2a1_common, gate2d_common, gate2i_common, gate2j_common, gate2m_common, gate3_common
    for mod in (gate2j_common, gate2i_common, gate2m_common, gate2d_common, gate2a1_common, gate3_common, gate1_16_common, gate1_18_common):
        for name in ("STUDY", "LEASE", "PRIVATE", "PRIVATE_CACHE", "FINAL", "lease_hours"):
            if hasattr(mod, name):
                setattr(mod, name, ours[name])


def lease_env():
    """Environment of a GPU worker: the private MPS service of this lease and this study's caches."""
    bind_study()
    k.lease_env()


def cpu_env():
    """Environment of a CPU process: no GPU, offline model hub, this study's module cache."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", HF_MODULES_CACHE=str(PRIVATE_CACHE / "hf_modules"))


def host_identity():
    return dict(hostname=socket.gethostname(), gpu_uuid=GPU_UUID, runtime_mode="exclusive_process_private_mps")


def frozen_protocol():
    p = read(PROTOCOL)
    assert p.get("status") == "frozen", "GPU work needs the frozen protocol"
    return p


def write_atomic(path, text, mode=None):
    """Write a file so that a reader sees either the old or the complete new version."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    if mode is not None:
        tmp.chmod(mode)
    tmp.replace(path)


def read_jsonl(path):
    """Complete lines of a JSONL file (a line cut off by a crash at the very end is ignored)."""
    path, out = Path(path), []
    if not path.exists():
        return out
    lines = path.read_text().split("\n")
    for i, x in enumerate(lines):
        if x.strip():
            try:
                out.append(json.loads(x))
            except ValueError:
                if any(y.strip() for y in lines[i + 1:]):
                    raise
    return out


rel = k.rel
bind_study()


if __name__ == "__main__":
    assert sys.argv[1:] == ["baseline"] and not BASELINE.exists(), "usage: gate5_stage2_common.py baseline (once)"
    os.umask(0o022)
    private_dir(PRIVATE)
    state, loose = k.read_only_state(), untracked_state()
    write_private(PRIVATE / "read_only_untracked.json", loose)
    write_public(BASELINE, dict(state, untracked_files=len(loose), untracked_listing_sha256=hsh("\n".join(loose)), utc=utc(), **git_identity(),
                                rule="taken before this gate wrote any result; edits listed here belong to others"))
    print(json.dumps({a: b if a != "numstat" else len(b) for a, b in read(BASELINE).items()}, indent=1)[:3000])
