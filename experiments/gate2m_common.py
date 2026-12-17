"""Gate 2M (D-072) shared configuration: Motivation Diagnostics & Unified Component Ablation (M1-M4).

Contents:

* study paths, lease clock and cutoffs (target 1.8-2.5 GPU-h, soft guard 3.25 h, watchdog 3.8 h, hard verified release
  < 4.0 h);
* the read-only guard: ``git diff`` / ``git status`` of the frozen kernels, ``gate1_15_sota.py``, the sealed cohort
  inventory, ``Global_Supervisor/`` and every prior Gate 2 result tree (``results/gate2a1_*`` ... ``gate2s4_*``);
* the contamination guard: Gate 2M only opens the EXPOSED dev cohorts (SDAR / LLaDA RULER-32K dev26 = the Gate 1.14 /
  Gate 1.8 renders; DiffusionGemma GW-45K dev15 = the Study 1d exposed protocol). Every unseen Gate 2 cohort and every
  sealed reserve (RULER 4K / 32K / 128K seed 20261215, GW-45K parents, GW-90K BFS / parents, LongBench-v2, aime26) is
  refused by name; the CPU-only Stage 0C reads public Gate 2S-1 / 2S-2 summary CSVs only;
* item selection (M1 / M3: 5 RULER items; M2: 13 = 1 per task; M4: 26/26; DG: ``gw-639`` + the first 2 other dev15
  ids);
* paired statistics (10,000-draw item-paired bootstrap), Pearson / Spearman, log-log power-law fit, Gini;
* the privacy scanner (raw token fields, forbidden keys, credentials, host paths, binary files) and writers.

Diagnostic hooks and ablation toggles live in ``gate2m_diag`` / ``gate2m_ablation``; frozen kernels, policies and
``gate1_15_sota`` are imported read-only and never modified.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re

from experiments import gate2a1_common as g21
from experiments.gate2a1_common import (  # noqa: F401  (re-exported)
    BINARY_SUFFIX, CREDENTIALS, GPU_UUID, LLADA_DIR, PIN_OVERLAY, PIN_PYTHON, PRIMAL, SDAR_DIR, arm_dir, git,
    git_identity, private_dir, read, sha, sha_text, utc, write)

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "results/gate2m_motivation_ablation_20261217"
LEASE = STUDY / "reservation/attempt001"
PRIVATE = STUDY / "private"
PRIVATE_CACHE = STUDY / "private_cache"
PROTOCOL_DIR = STUDY / "protocol"
PROTOCOL = PROTOCOL_DIR / "gate2m_protocol.json"
S0 = STUDY / "stage0"
S1 = STUDY / "stage1_m1/attempt001"
S2 = STUDY / "stage2_m2/attempt001"
S3 = STUDY / "stage3_m3/attempt001"
S4 = STUDY / "stage4_m4/attempt001"
FINAL = STUDY / "final_report/attempt001"
RECEIPTS = STUDY / "receipts"
TARGET_HOURS = (1.8, 2.5)
SOFT_CUTOFF_HOURS = 3.25
WATCHDOG_HOURS = 3.8
HARD_CAP_HOURS = 4.0
M4DG_MAX_START_HOURS = 2.4            # optional M4-DG stretch only if the lease is below this after SDAR + LLaDA M4
M4DG_STOP_HOURS = 3.15                # M4-DG stops cleanly at an item boundary at / beyond this lease time
BOOT_DRAWS = 10_000
BOOT_SEED = 20261217

MODELS = ("sdar", "llada", "dg")
LAYERS = {"sdar": 36, "llada": 20, "dg": 30}
THRESHOLD = {"sdar": 0.9, "llada": 0.5}
MASK_ID = {"sdar": 151669, "llada": 156895}
DG_GLOBAL = (5, 11, 17, 23, 29)

# ------------------------------------------------------------------------------------------------ read-only guard
FROZEN_FILES = ("experiments/gate1_11_kernels.py", "experiments/gate1_13_kernels.py", "experiments/gate3_kernels.py",
                "experiments/gate3_dg_consumer.py", "experiments/gate1_15_sota.py",
                "results/gate1_15_protocol_sota_audit_20261209/final_report/attempt001/sealed_cohort_inventory.json")
PRIOR_GATE2_PREFIXES = ("gate2a1_", "gate2a2_", "gate2s1_", "gate2s2_", "gate2s3_", "gate2s4_")


def prior_gate2_dirs():
    return tuple(sorted(f"results/{p.name}" for p in (REPO / "results").iterdir()
                        if p.is_dir() and p.name.startswith(PRIOR_GATE2_PREFIXES)))


def read_only_paths():
    return FROZEN_FILES + ("Global_Supervisor",) + prior_gate2_dirs()


def tree_snapshot(root):
    """Cheap file-tree snapshot (count, total bytes, newest mtime) of a result tree (untracked private parts)."""
    root = Path(root)
    n = size = 0
    newest = 0.
    for p in root.rglob("*"):
        try:
            st = p.lstat()
        except FileNotFoundError:
            continue
        if p.is_file():
            n += 1
            size += st.st_size
            newest = max(newest, st.st_mtime)
    return dict(files=n, bytes=size, newest_mtime=newest)


def read_only_clean(snapshots=False):
    """``git diff HEAD`` + ``git status --porcelain`` (tracked AND untracked) of every frozen path: all must be empty."""
    out = {}
    for p in read_only_paths():
        out[p] = dict(diff=git("diff", "HEAD", "--stat", "--", p),
                      status=git("status", "--porcelain", "--untracked-files=no", "--", p))
    ok = all(not v["diff"] and not v["status"] for v in out.values())
    rec = dict(paths_checked=len(out), unchanged=ok,
               changed={k: v for k, v in out.items() if v["diff"] or v["status"]})
    if snapshots:
        rec["prior_gate2_tree_snapshots"] = {p: tree_snapshot(REPO / p) for p in prior_gate2_dirs()}
    return rec


def assert_read_only():
    rec = read_only_clean()
    if not rec["unchanged"]:
        raise AssertionError(f"Gate 2M read-only inputs changed: {rec['changed']}")
    return rec


# ------------------------------------------------------------------------------------------------ contamination
# Refused names / paths (lower-case substring match). The exposed cohorts are named ``ruler32k_dev26`` (Gate 1.14 SDAR /
# Gate 1.8 LLaDA renders) and ``gw45k_dev15`` (Study 1d exposed protocol) and contain none of these markers.
SEALED_MARKERS = ("20261215", "ruler4k", "ruler_4k", "ruler128k", "ruler_128k", "unseen", "parents", "gw90k",
                  "gw-90k", "graphwalks90k", "90k_bfs", "lbv2", "longbench", "aime26", "sealed_reserve")
EXPOSED_COHORTS = ("ruler32k_dev26", "gw45k_dev15")


def sealed_guard(*names):
    for name in names:
        low = str(name).lower()
        hit = [m for m in SEALED_MARKERS if m in low]
        if hit:
            raise SystemExit(f"Gate 2M refuses sealed / unseen Gate 2 material {name!r} (markers {hit})")
    return True


# ------------------------------------------------------------------------------------------------ item selection
M1_TASKS = ("niah_multikey_3", "niah_single_3", "cwe", "vt", "qa_1")       # M1 / M3 RULER items (first of each task)
RULER_TASKS = ("cwe", "fwe", "niah_multikey_1", "niah_multikey_2", "niah_multikey_3", "niah_multiquery",
               "niah_multivalue", "niah_single_1", "niah_single_2", "niah_single_3", "qa_1", "qa_2", "vt")
DG_WARM = "gw-639"


def first_of_tasks(rows, tasks):
    """Indices (dev26 order) of the first row of each task in ``tasks`` (in ``tasks`` order)."""
    out = []
    for t in tasks:
        idx = [i for i, r in enumerate(rows) if r["task"] == t]
        if not idx:
            raise KeyError(f"task {t} missing from the dev26 cohort")
        out.append(idx[0])
    return out


def m1_indices(rows):
    return first_of_tasks(rows, M1_TASKS)


def m2_indices(rows):
    return first_of_tasks(rows, RULER_TASKS)


def dg_items(ids):
    """``gw-639`` + the first 2 other GW-45K dev15 ids (protocol order)."""
    ids = list(ids)
    assert DG_WARM in ids and len(ids) == 15
    return [DG_WARM] + [i for i in ids if i != DG_WARM][:2]


def item_key(model, item_id):
    """Public per-item key (no raw id published)."""
    return sha_text(f"gate2m:{model}:{item_id}")[:16]


# ------------------------------------------------------------------------------------------------ lease clock
def lease_hours(lease=None):
    lease = Path(lease or LEASE)
    started = datetime.fromisoformat(read(lease / "lease.json")["started_utc"])
    return (datetime.now(timezone.utc) - started).total_seconds() / 3600


def checkpoint(stop_hours=SOFT_CUTOFF_HOURS, lease=None):
    lease = Path(lease or LEASE)
    if lease_hours(lease) >= min(stop_hours, SOFT_CUTOFF_HOURS) or (lease / "release_requested.json").exists():
        raise TimeoutError("Gate 2M soft cutoff reached")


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


# ------------------------------------------------------------------------------------------------ statistics
def paired_bootstrap(a, b, draws=BOOT_DRAWS, seed=BOOT_SEED, scale=1.0):
    """Item-paired bootstrap of ``mean(a) - mean(b)`` (``scale`` x) over aligned per-item scores: point estimate and
    two-sided 95% percentile CI. Scores may be 0-100 RULER scores (``scale = 1``) or 0/1 (``scale = 100``)."""
    import numpy as np
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape and a.ndim == 1 and a.size
    d = (a - b) * scale
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(draws, d.size))
    means = d[idx].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return dict(n=int(d.size), delta=float(d.mean()), ci_lo=float(lo), ci_hi=float(hi), draws=draws, seed=seed)


def pearson(x, y):
    import numpy as np
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.size < 3 or x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x, y):
    import numpy as np
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.size < 3:
        return None

    def rank(v):
        order = np.argsort(v, kind="mergesort")
        r = np.empty(v.size, dtype=np.float64)
        r[order] = np.arange(v.size, dtype=np.float64)
        sv = v[order]
        i = 0
        while i < v.size:                         # average ranks over ties
            j = i
            while j + 1 < v.size and sv[j + 1] == sv[i]:
                j += 1
            if j > i:
                r[order[i:j + 1]] = (i + j) / 2
            i = j + 1
        return r
    return pearson(rank(x), rank(y))


def powerlaw_fit(x, y, floor=1e-12):
    """OLS fit of ``log y = gamma log x + log a`` over pairs with ``x, y > floor``: (gamma, a, r2, n)."""
    import numpy as np
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    ok = (x > floor) & (y > floor) & np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return dict(gamma=None, log_a=None, r2=None, n=int(ok.sum()))
    lx, ly = np.log(x[ok]), np.log(y[ok])
    A = np.stack([lx, np.ones_like(lx)], 1)
    coef, *_ = np.linalg.lstsq(A, ly, rcond=None)
    pred = A @ coef
    ss = ((ly - ly.mean()) ** 2).sum()
    r2 = 1 - ((ly - pred) ** 2).sum() / ss if ss > 0 else None
    return dict(gamma=float(coef[0]), log_a=float(coef[1]), r2=None if r2 is None else float(r2), n=int(ok.sum()))


def gini(values):
    """Gini coefficient of non-negative values (0 = equal, -> 1 = concentrated)."""
    import numpy as np
    v = np.sort(np.asarray(values, dtype=np.float64))
    if v.size == 0 or v.sum() <= 0:
        return 0.
    n = v.size
    cum = np.cumsum(v)
    return float((n + 1 - 2 * (cum / cum[-1]).sum()) / n)


def quantiles(values, qs=(0.10, 0.25, 0.50, 0.75, 0.90)):
    import numpy as np
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {f"p{int(q * 100)}": None for q in qs} | dict(max=None, mean=None)
    out = {f"p{int(round(q * 100))}": float(np.quantile(v, q)) for q in qs}
    out.update(max=float(v.max()), mean=float(v.mean()))
    return out


# ------------------------------------------------------------------------------------------------ privacy / io
FORBIDDEN_KEYS = ("text", "prompt", "completion", "answer", "gold", "context", "question", "outputs", "input",
                  "needle", "needles", "answer_prefix", "references", "pred", "_pred", "raw", "ids", "tokens",
                  "input_ids", "token_ids", "output_ids", "prediction", "problem", "code", "id")
FORBIDDEN_KEY_RE = re.compile(r'"(' + "|".join(re.escape(k) for k in FORBIDDEN_KEYS) + r')"\s*:')
RAW_FIELD_RE = g21.RAW_FIELD_RE
HOST_PATH_RE = re.compile(r"/home/[A-Za-z0-9_.-]+/|/data/[A-Za-z0-9_.-]+/|/root/|/tmp/dllm|[A-Z]:[\\/]")
PRIVATE_PARTS = {"private", "private_cache", "cache"}


def forbidden_keys_in(obj, path=""):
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


def _clean(value):
    """JSON-safe copy (non-finite floats -> None)."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def scrub_paths(value):
    """Receipt sanitizer: repository paths -> repository-relative, any other host path -> ``<host>/<basename>``."""
    if isinstance(value, str):
        out = value.replace(str(REPO) + "/", "")
        if HOST_PATH_RE.search(out):
            out = re.sub(r"(/home/|/data/|/root/|/tmp/dllm)[^\s'\",;]*", lambda m: "<host>/" + m.group(0).rstrip("/").rsplit("/", 1)[-1], out)
        return out
    if isinstance(value, dict):
        return {k: scrub_paths(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [scrub_paths(v) for v in value]
    return value


def write_public(path, value, exist_ok=True):
    hits = forbidden_keys_in(value)
    if hits:
        raise ValueError(f"forbidden public keys {hits[:5]}")
    text = json.dumps(_clean(value), indent=1, sort_keys=True, allow_nan=False)
    if HOST_PATH_RE.search(text):
        raise ValueError(f"host path in public value for {path}")
    path = Path(path)
    if path.exists() and not exist_ok:
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text + "\n")
    tmp.replace(path)
    return path


def append_public(path, value):
    hits = forbidden_keys_in(value)
    if hits:
        raise ValueError(f"forbidden public keys {hits[:5]}")
    text = json.dumps(_clean(value), sort_keys=True, allow_nan=False)
    if HOST_PATH_RE.search(text):
        raise ValueError(f"host path in public record for {path}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(text + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_jsonl(path):
    path = Path(path)
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def write_csv(path, rows, columns=None):
    """Public CSV (no forbidden columns; floats with 6 significant digits; None -> empty)."""
    import csv
    rows = list(rows)
    cols = list(columns or (list(rows[0].keys()) if rows else []))
    bad = [c for c in cols if c in FORBIDDEN_KEYS]
    if bad:
        raise ValueError(f"forbidden CSV columns {bad}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def fmt(v):
        if v is None:
            return ""
        if isinstance(v, bool):
            return str(v)
        if isinstance(v, float):
            return "" if not math.isfinite(v) else f"{v:.6g}"
        return v
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([fmt(r.get(c)) for c in cols])
    text = path.read_text()
    if HOST_PATH_RE.search(text):
        raise ValueError(f"host path in public CSV {path}")
    return path


def write_private(path, value):
    path = Path(path)
    private_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value))
    tmp.chmod(0o600)
    tmp.replace(path)
    return path


def scan_file(path, rel=None):
    path = Path(path)
    rel = rel or str(path)
    if PRIVATE_PARTS & set(Path(rel).parts):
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
    hit = RAW_FIELD_RE.search(text)
    if hit:
        out.append(dict(file=rel, rule="raw_token_field", field=hit.group(1)))
    if path.suffix in (".json", ".jsonl"):
        hit = FORBIDDEN_KEY_RE.search(text)
        if hit:
            out.append(dict(file=rel, rule="forbidden_key", field=hit.group(1)))
    if CREDENTIALS.search(text):
        out.append(dict(file=rel, rule="credential_pattern"))
    if HOST_PATH_RE.search(text):
        out.append(dict(file=rel, rule="host_path"))
    return out


def scan_tree(root, *, base=REPO):
    """Privacy scan of every public file under ``root`` (``private`` / ``private_cache`` subtrees skipped; their modes
    must be 0700)."""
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
        if p.name.endswith(".tmp"):
            continue
        files += 1
        findings += scan_file(p, rel)
    return dict(files_scanned=files, findings=findings, private_dirs_not_0700=bad_modes,
                passed=not findings and not bad_modes)


def rel(path):
    """Repository-relative path string (never a host path in public files)."""
    return str(Path(path).resolve().relative_to(REPO))
