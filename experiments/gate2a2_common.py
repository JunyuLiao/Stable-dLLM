"""Gate 2A-2 (D-062) shared configuration: unseen long-context RULER 32K / 128K confirmation of the frozen Gate 3
production stack (``Primal R1-Geo(B) + fast_lse`` = ``geo:2:disc=fast``) on SDAR-8B-Chat-b32 and LLaDA2.2-mini under
the PI-approved Fair SOTA Protocol, plus the 7-item completion of LLaDA LongBench-v2 (503 / 503).

Contents: study paths / lease clock / cutoffs, lightweight git provenance (``git rev-parse HEAD`` + dirty status), the
read-only check of the frozen files (``git diff``), the sealed-reserve guard (only RULER 32K / 128K seed 20261215 are
unblinded here), the official RULER scorer (``reference/RULER`` @ ``c3f5e3b4``, ``string_match_all`` /
``string_match_part``, equal-task average x 100), the 21-arm suite, the unified effective KV-traffic accounting
(``EffKV_per_Call`` / ``EffKV_per_Canvas``, handoff section 2.4), the pre-registered statistics (10,000-draw
task-stratified paired bootstrap, one-sided NI lower bound, Holm) and the privacy scanner.

Every Gate 2A-1 helper that is not study-specific is re-exported from ``gate2a1_common`` (imported read-only), so the
inherited Gate 2A-1 harness classes can be re-pointed at this study by binding ``gate2a1_longbench_runner.c`` to this
module (``gate2a2_ruler_runner.bind_runner``).
"""
from __future__ import annotations

from datetime import datetime, timezone
import math
import os
from pathlib import Path
import re

from experiments import gate2a1_common as g21
from experiments.gate2a1_common import (  # noqa: F401  (re-exported for the inherited Gate 2A-1 harness)
    BINARY_SUFFIX, CREDENTIALS, FROZEN_SHA, G3, G3_FAST_LSE_ADOPTION, G3_SELECTOR_ADOPTION, G115, GPU_UUID,
    LLADA_DIR, LOCK_MHZ, PIN_OVERLAY, PIN_PYTHON, PRIMAL, SDAR_DIR, SEALED_INVENTORY, assert_frozen_sha, arm_dir, git,
    git_identity, holm, id_commitment, knob_value, private_dir, read, sha, sha_text, split_arm, utc, write)

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "results/gate2a2_ruler_long_20261214"
LEASE = STUDY / "reservation/attempt001"
PRIVATE = STUDY / "private"
PRIVATE_CACHE = STUDY / "private_cache"
PROTOCOL_DIR = STUDY / "protocol"
PROTOCOL = PROTOCOL_DIR / "gate2a2_protocol.json"
COHORTS = STUDY / "cohorts"
S0 = STUDY / "stage0"
S0D = STUDY / "stage0_lbv2_complete"
S1 = STUDY / "stage1_sdar_32k/attempt001"
S2 = STUDY / "stage2_llada_32k/attempt001"
S3 = STUDY / "stage3_llada_128k/attempt001"
S4 = STUDY / "stage4_timing/attempt001"
FINAL = STUDY / "final_report/attempt001"
QUEUE = STUDY / "queue"
GENERATED = PRIVATE / "ruler_generated"
RENDERED = PRIVATE / "cohorts"
REAL_MAPS = PRIVATE / "real_maps"
TARGET_HOURS = (6.5, 8.5)
WORKER_CUTOFF_HOURS = 9.5
HARD_CAP_HOURS = 10.5
TIER4_DROP_PROJECTION_HOURS = 8.75     # Stage 3 monotone guard: drop Tier 4 only if the live projection exceeds this

# ------------------------------------------------------------------------------------------------ frozen inputs
GATE2A1 = REPO / "results/gate2a1_longbenchv2_20261212"
GATE2A1_PROTOCOL = GATE2A1 / "protocol/gate2a1_protocol.json"
GATE2A1_SOTA_CAL = GATE2A1 / "final_report/attempt001/sota_calibration_frozen.json"
GATE2A1_SEEN395 = GATE2A1 / "stage2_llada/attempt001/seen395"
GATE2A1_LONG108 = GATE2A1 / "stage2_llada/attempt001/unseen108"
GATE2A1_SDAR = GATE2A1 / "stage1_sdar/attempt001"
G118 = REPO / "results/gate1_18_rce_balanced_20261211"
G118_DEV_COHORTS = G118 / "private/dev_cohorts"
RULER = REPO / "reference/RULER"
RULER_PIN = "c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a"
RULER_METRICS = RULER / "scripts/eval/synthetic/constants.py"
RULER_METRICS_SHA256 = "6740467c17b8dc06b6b30f4f97e54ce8de81db0dd879f1538d0b6b5727f4bd5f"

READ_ONLY = g21.READ_ONLY + ("results/gate2a1_longbenchv2_20261212",)
# Sealed Gate 2 reserves other than RULER 32K / 128K seed 20261215: refused by every Gate 2A-2 entry point.
SEALED_MARKERS = ("ruler4k_unseen", "ruler4k_20261215", "unseen_ruler4k", "ruler_4k", "parents", "gw90k", "gw-90k",
                  "graphwalks90k", "90k_bfs", "gw45k_parents", "aime26")

# ------------------------------------------------------------------------------------------------ RULER cohorts
TASKS = ("niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
         "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe", "qa_1", "qa_2")
GATE2_RULER_SEED = 20261215
# name -> (context, items per task, base seed, generator max_seq_length, models); per-task seed = base + 1000 * ti.
COHORT_SPECS = {
    "ruler32k_unseen": (32768, 10, GATE2_RULER_SEED, 32768 - 512, ("sdar", "llada")),
    "ruler128k_unseen": (131072, 5, GATE2_RULER_SEED + 50000, 131072 - 512, ("llada",)),
}
PANELS = {"sdar_ruler32k": ("sdar", "ruler32k_unseen"), "llada_ruler32k": ("llada", "ruler32k_unseen"),
          "llada_ruler128k": ("llada", "ruler128k_unseen")}
PANEL_STAGE = {"sdar_ruler32k": S1, "llada_ruler32k": S2, "llada_ruler128k": S3}
OFFICIAL_CAPS = {"niah": 128, "variable_tracking": 30, "common_words_extraction": 120, "freq_words_extraction": 50,
                 "qa": 32}
INFERENCE_SEED = 42
SEED = INFERENCE_SEED                  # inherited Gate 2A-1 harness name (LLaDA request seed; greedy, temperature 0)
BLOCK = 32
MODELS = ("sdar", "llada")
LIMITS = {"sdar": 32768, "llada": 131072}

# ------------------------------------------------------------------------------------------------ arms (D-062)
INHOUSE = ("native_dense", "allkept_fa4", "em:1", "em:2", "geo:2:disc=fast@90", "geo:2:disc=fast@95")
SOTA_METHODS = ("sparse_d", "flashblock_sparsed", "mage", "step_dllm", "risa", "blasst")
SELECTING_SOTAS = ("sparse_d", "flashblock_sparsed", "mage", "step_dllm", "risa")
TIER1 = INHOUSE
TIER2 = ("sota:allkept_exact",) + tuple(f"sota:{m}@{'cal95' if m == 'blasst' else 'nom95'}" for m in SOTA_METHODS)
TIER3 = ("sota:mage@paper_k512", "sota:risa@paper_def")
TIER4 = tuple(f"sota:{m}@{'cal90' if m == 'blasst' else 'nom90'}" for m in SOTA_METHODS)
ARMS = TIER1 + TIER2 + TIER3 + TIER4
TIERS = {1: TIER1, 2: TIER2, 3: TIER3, 4: TIER4}
FAITHFUL_SOTAS = tuple(a for a in TIER2 + TIER3 + TIER4 if a != "sota:allkept_exact")   # the 14 Pareto competitors
CONTROLS = ("native_dense", "allkept_fa4", "sota:allkept_exact")
GEO90, GEO95 = "geo:2:disc=fast@90", "geo:2:disc=fast@95"
PAPER_DEFAULTS = {"mage": dict(k_tokens=512), "risa": dict(cap_pages=512, cold_pages=128)}
LBV2_ARMS = INHOUSE                     # Stage 0D: the 6 in-house arms of LLaDA LongBench-v2 previously_examined_395

# ------------------------------------------------------------------------------------------------ statistics
NI_MARGIN = {"sdar_ruler32k": -2.0, "llada_ruler32k": -2.0, "llada_ruler128k": -3.0, "llada_lbv2_full503": -2.0}
BOOT_DRAWS = 10_000
BOOT_SEED = 20261214
NC_COLLAPSE_RATIO = 1.25               # C3 128K: "no N/C collapse" <=> N/C(geo) <= 1.25 x N/C(allkept_fa4)

# Privacy: forbidden public keys (Gate 2A-1 list + RULER input / reference fields) + raw text / token-id patterns.
FORBIDDEN_KEYS = g21.FORBIDDEN_KEYS + ("outputs", "input", "needle", "needles", "answer_prefix", "references", "pred",
                                       "_pred", "raw")
FORBIDDEN_KEY_RE = re.compile(r'"(' + "|".join(re.escape(k) for k in FORBIDDEN_KEYS) + r')"\s*:')
RAW_FIELD_RE = g21.RAW_FIELD_RE
PRIVATE_PARTS = g21.PRIVATE_PARTS


# ------------------------------------------------------------------------------------------------ file helpers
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


def write_public(path, value, exist_ok=False):
    hits = forbidden_keys_in(value)
    if hits:
        raise ValueError(f"forbidden public keys {hits[:5]}")
    return write(path, value, exist_ok=exist_ok)


def append_public(path, value):
    import json
    hits = forbidden_keys_in(value)
    if hits:
        raise ValueError(f"forbidden public keys {hits[:5]}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def item_key(item_id):
    """Public per-item key of a Gate 2A-2 RULER item (private ids never appear in public files)."""
    return sha_text("gate2a2:" + str(item_id))[:16]


def tree_snapshot(root):
    """Lightweight identity of a directory's files (count, bytes, newest mtime): used for the untracked Gate 2A-1
    stage records (Gate 2A-1 committed only its protocol / cohort manifest / final report), which ``git diff`` cannot
    see. Compared between the protocol freeze and the closeout."""
    n = size = newest = 0
    for f in Path(root).rglob("*"):
        if f.is_file() and not f.is_symlink():
            st = f.stat()
            n, size, newest = n + 1, size + st.st_size, max(newest, st.st_mtime_ns)
    return dict(files=n, bytes=size, newest_mtime_ns=newest)


def read_only_clean():
    """``git diff HEAD`` / ``git status`` (tracked files) of every frozen read-only path, plus the untracked-file
    snapshot of the Gate 2A-1 results directory."""
    out = {}
    for p in READ_ONLY:
        out[p] = dict(diff=git("diff", "HEAD", "--stat", "--", p),
                      status=git("status", "--porcelain", "--untracked-files=no", "--", p))
    ok = all(not v["diff"] and not v["status"] for v in out.values())
    return dict(paths=out, unchanged=ok, gate2a1_tree=tree_snapshot(GATE2A1))


def assert_read_only():
    rec = read_only_clean()
    if not rec["unchanged"]:
        raise AssertionError(f"read-only Gate 2A-2 inputs changed: {rec}")
    return rec


def sealed_guard(*names):
    for name in names:
        low = str(name).lower()
        if any(m in low for m in SEALED_MARKERS):
            raise SystemExit(f"Gate 2A-2 refuses sealed Gate 2 material: {name}")


# ------------------------------------------------------------------------------------------------ lease clock
def lease_hours(lease=None):
    lease = Path(lease or LEASE)
    started = datetime.fromisoformat(read(lease / "lease.json")["started_utc"])
    return (datetime.now(timezone.utc) - started).total_seconds() / 3600


def checkpoint(stop_hours=WORKER_CUTOFF_HOURS, lease=None):
    lease = Path(lease or LEASE)
    if lease_hours(lease) >= min(stop_hours, WORKER_CUTOFF_HOURS) or (lease / "release_requested.json").exists():
        raise TimeoutError("Gate 2A-2 worker cutoff reached")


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


# ------------------------------------------------------------------------------------------------ RULER protocol
def per_task_seed(cohort, task_index):
    seed = COHORT_SPECS[cohort][2] + 1000 * task_index
    return seed


def task_base_map():
    import yaml
    cfg = yaml.safe_load((RULER / "scripts/synthetic.yaml").read_text())
    return {t: cfg[t]["task"] for t in TASKS}


def official_caps():
    """Per-task ``tokens_to_generate`` from ``reference/RULER/scripts/data/synthetic/constants.py``."""
    import runpy
    tasks = runpy.run_path(str(RULER / "scripts/data/synthetic/constants.py"))["TASKS"]
    base = task_base_map()
    return {t: int(tasks[base[t]]["tokens_to_generate"]) for t in TASKS}


_METRICS = {}


def metrics():
    """Pinned official RULER metric table (``scripts/eval/synthetic/constants.py`` @ c3f5e3b4)."""
    if not _METRICS:
        import runpy
        assert sha(RULER_METRICS) == RULER_METRICS_SHA256, "official RULER scorer drifted"
        _METRICS.update(runpy.run_path(str(RULER_METRICS))["TASKS"])
    return _METRICS


def postprocess(prediction):
    """RULER ``scripts/eval/evaluate.py::postprocess_pred``."""
    return re.sub(r'[\x00-\x1f]', '\n', prediction.strip()).strip()


def sample_score(task_base, text, refs):
    """Official per-sample RULER score (0-100): ``string_match_all`` = share of references found (case-insensitive
    substring), ``string_match_part`` = 1 if any is found; asserted to round to the pinned metric's own value."""
    fn = metrics()[task_base]["metric_fn"]
    pred = postprocess(text)
    hits = [1.0 if r.lower() in pred.lower() else 0.0 for r in refs]
    if fn.__name__ == "string_match_all":
        value = sum([sum(hits) / len(refs)]) / 1 * 100
    elif fn.__name__ == "string_match_part":
        value = sum([max(hits)]) / 1 * 100
    else:
        raise ValueError(f"unknown RULER metric {fn.__name__}")
    if round(value, 2) != fn([pred], [refs]):
        raise AssertionError("per-sample score disagrees with the pinned RULER metric")
    return value


def judge(text, gold):
    """RULER judge for the item-major loop (``gold`` = ``dict(task_base, outputs)``, private)."""
    s = sample_score(gold["task_base"], text, gold["outputs"])
    return dict(score=s, correct=s, parsed=True)


def equal_task_average(scores_by_task):
    """Official RULER aggregation: the mean per task, then the unweighted mean over tasks (x100 scale kept)."""
    means = [sum(v) / len(v) for v in scores_by_task.values() if v]
    return sum(means) / len(means) if means else None


# ------------------------------------------------------------------------------------------------ EffKV (D-062)
def method_class(arm):
    base, _ = split_arm(arm)
    if arm in CONTROLS or base in CONTROLS:
        return "control"
    if base == PRIMAL:
        return "geo"
    if base in ("em:1", "em:2"):
        return "em"
    if base.startswith("sota:"):
        return "sota"
    raise KeyError(arm)


DISCOVERY_WEIGHT = {"geo": 0.25, "em": 0.50}      # FP8 K-scan (1 B / elem) vs BF16 K-scan (2 B / elem), K+V = 4 B


def effkv_parts(arm, acc):
    """Numerator / denominator of ``EffKV_per_Call`` (dense BF16 K + V of every eligible KV row = 1.000):

    * controls (``native_dense``, ``allkept_fa4``, ``sota:allkept_exact``): 1.000 by definition;
    * ``geo``: ``(kept_tiles + 0.25 * refresh_opt_tiles) / eligible_tiles`` (FP8 K-scan over every optional prefix tile
      on every refresh call);
    * ``em``: ``(kept_tiles + 0.50 * refresh_opt_tiles) / eligible_tiles`` (exact BF16 K-scan);
    * SOTAs: ``0.5 * read_k_rows / eligible_rows + 0.5 * read_v_rows / eligible_rows`` at the method's native row /
      page / block granularity (dense first / anchor / seed calls read every row and count 1.000; BLASST reads every K
      row and its V rows only where a tile is not skipped).
    """
    cls = method_class(arm)
    if cls == "control":
        den = acc.get("eligible_rows") or acc.get("eligible_tiles") or 0.
        return den, den
    if cls in ("geo", "em"):
        return acc["kept_tiles"] + DISCOVERY_WEIGHT[cls] * acc["refresh_opt_tiles"], acc["eligible_tiles"]
    return 0.5 * acc["read_k_rows"] + 0.5 * acc["read_v_rows"], acc["eligible_rows"]


def effkv_per_call(arm, acc):
    num, den = effkv_parts(arm, acc)
    return num / den if den else None


def effkv_per_canvas(effkv_call, N, C):
    """Headline Pareto work axis: ``(N / C) x EffKV_per_Call`` (``N``, ``C`` summed over the cohort)."""
    return None if effkv_call is None or not C else (N / C) * effkv_call


def effkv_aggregate(arm, accs, N, C):
    """Cohort-level EffKV (eligible-weighted: sum of numerators / sum of denominators over items and layer calls)."""
    num = den = 0.
    for a in accs:
        n_, d_ = effkv_parts(arm, a)
        num, den = num + n_, den + d_
    call = num / den if den else None
    return dict(effkv_per_call=call, effkv_per_canvas=effkv_per_canvas(call, N, C),
                effkv_saving=None if call is None else 1 - call)


# ------------------------------------------------------------------------------------------------ statistics
def stratified_bootstrap(a, b, strata, draws=BOOT_DRAWS, seed=BOOT_SEED, margin=None):
    """Task-stratified item-paired bootstrap of the equal-task average difference ``mean_t(mean(a_t - b_t))`` (scores
    already in pp, 0-100): resample items with replacement within every task, average per task, then over tasks.
    Returns point, two-sided 95% percentile CI, one-sided 95% lower bound, two-sided bootstrap p (H0: delta = 0) and,
    with ``margin``, the NI test (``LB > margin``) and its one-sided bootstrap p (share of draws <= margin)."""
    import numpy as np
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape and a.ndim == 1 and a.size and len(strata) == a.size
    d = a - b
    groups = {}
    for i, s in enumerate(strata):
        groups.setdefault(s, []).append(i)
    rng = np.random.default_rng(seed)
    means = np.zeros(draws)
    point = 0.
    for s in sorted(groups):
        dt = d[np.asarray(groups[s])]
        idx = rng.integers(0, dt.size, size=(draws, dt.size))
        means += dt[idx].mean(1)
        point += dt.mean()
    means /= len(groups)
    point /= len(groups)
    lo, hi = np.percentile(means, [2.5, 97.5])
    lb = float(np.percentile(means, 5.0))
    p2 = min(1.0, 2 * min((np.sum(means <= 0) + 1) / (draws + 1), (np.sum(means >= 0) + 1) / (draws + 1)))
    out = dict(n=int(d.size), strata=len(groups), delta_pp=float(point), ci_lo=float(lo), ci_hi=float(hi),
               one_sided_lb95=lb, p_two_sided=float(p2), draws=draws, seed=seed,
               kind="task-stratified item-paired bootstrap of the equal-task average")
    if margin is not None:
        out.update(ni_margin_pp=margin, ni_pass=bool(lb > margin),
                   p_ni_one_sided=float((np.sum(means <= margin) + 1) / (draws + 1)))
    return out


def pareto_undominated(target, points):
    """``target`` = (accuracy, work); ``points`` = {name: (accuracy, work)}. ``target`` is undominated iff no point has
    accuracy >= target's and work <= target's with at least one strict inequality. Returns (ok, dominators)."""
    ta, tw = target
    dom = [k for k, (a, w) in points.items() if a is not None and w is not None and a >= ta and w <= tw and
           (a > ta or w < tw)]
    return not dom, dom


# ------------------------------------------------------------------------------------------------ BLASST c (frozen)
def blasst_constants():
    """Frozen exposed-dev BLASST Algorithm-2 fits (Gate 2A-1 ``sota_calibration_frozen.json``): ``c_95`` as frozen and
    ``c_90 = alpha * exp(beta * 0.90)`` from the same fit (zero extra calibration)."""
    cal = read(GATE2A1_SOTA_CAL)["sota_calibration"]
    out = {}
    for m in MODELS:
        fit = cal[m]["blasst"]["fit"]
        out[m] = dict(c95=float(cal[m]["blasst"]["c"]), c90=float(fit["alpha"] * math.exp(fit["beta"] * 0.90)),
                      alpha=float(fit["alpha"]), beta=float(fit["beta"]), target=fit["target"],
                      source=cal[m]["blasst"]["source"], fit_points_in_bounds=fit.get("points_in_bounds"))
        assert abs(out[m]["alpha"] * math.exp(out[m]["beta"] * 0.95) - out[m]["c95"]) <= 1e-6 * out[m]["c95"]
    return out


# ------------------------------------------------------------------------------------------------ privacy scanner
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
    return out


def scan_tree(root, *, base=REPO):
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
