"""Gate 2A-1 (D-060) shared configuration: LongBench-v2 long-context confirmation of the frozen Gate 3 production
stack (``Primal R1-Geo(B) + fast_lse`` = ``geo:2:disc=fast``) on SDAR-8B-Chat-b32 and LLaDA2.2-mini.

Contents: study paths / lease clock / cutoffs, lightweight git provenance (``git rev-parse HEAD`` + dirty status),
the read-only check of the frozen files (``git diff``), the official LongBench-v2 protocol (``reference/LongBench``
``0shot.txt`` rendering, middle truncation, ``pred.py::extract_answer``, ``result.py`` breakdown), the label-free
cohort construction (SDAR <= 32K unseen, LLaDA ``long`` unseen 108 / previously examined 395), the 0-overlap proofs,
the pre-registered statistics (10,000-draw item-paired bootstrap, exact McNemar, Holm) and the privacy scanner.

All outputs live under ``results/gate2a1_longbenchv2_20261212/``. Budget: target 6.5-8.5 GPU-h, worker soft cutoff
9.5 GPU-h from the lease start (or once ``release_requested.json`` exists), hard verified release < 10.5 GPU-h. Only
LongBench-v2 is unblinded; every other Gate 2 reserve (unseen RULER seed 20261215, DG GW-45K parents, GW-90K BFS)
stays sealed (``sealed_guard``).
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "results/gate2a1_longbenchv2_20261212"
LEASE = STUDY / "reservation/attempt001"
PRIVATE = STUDY / "private"
PRIVATE_CACHE = STUDY / "private_cache"
PROTOCOL_DIR = STUDY / "protocol"
PROTOCOL = PROTOCOL_DIR / "gate2a1_protocol.json"
COHORTS = STUDY / "cohorts"
S0 = STUDY / "stage0"
S1 = STUDY / "stage1_sdar/attempt001"
S2 = STUDY / "stage2_llada/attempt001"
S3 = STUDY / "stage3_timing/attempt001"
FINAL = STUDY / "final_report/attempt001"
QUEUE = STUDY / "queue"
TARGET_HOURS = (6.5, 8.5)
WORKER_CUTOFF_HOURS = 9.5
HARD_CAP_HOURS = 10.5
GPU_UUID = "GPU-1ef41b0c-39fa-fea6-ec30-392d06c5e0ee"
PIN_PYTHON = "/home/exouser/miniconda3/envs/ljy_dlm/bin/python"
PIN_OVERLAY = "/home/exouser/dyh/v31_env_20261005/lib/python3.12/site-packages"
LOCK_MHZ = 1755

# ------------------------------------------------------------------------------------------------ frozen inputs
G3 = REPO / "results/gate3_final_e2e_serving_20261212"
G3_FAST_LSE_ADOPTION = G3 / "final_report/attempt001/gate3_fast_lse_adoption.json"
G3_SELECTOR_ADOPTION = G3 / "stage1_kernels/attempt001/selector_adoption.json"
G115 = REPO / "results/gate1_15_protocol_sota_audit_20261209"
G115_LLADA_BLASST = G115 / "stage2_exposed_sanity/attempt001/llada_ruler32k_95/blasst_calibration_llada_ruler32k.json"
SEALED_INVENTORY = G115 / "final_report/attempt001/sealed_cohort_inventory.json"
OFFICIAL_CONFIG_MATRIX = G115 / "final_report/attempt001/official_config_matrix.json"
LLADA_HIST_MANIFEST = REPO / "results/multimodel_longbench_v2_20261104/attempt002/data/llada22_manifest.json"
SDAR_DIR = REPO / "results/gate1_14_model3_sdar_onboard_20261209/private/models/sdar_8b_chat_b32"
LLADA_DIR = REPO / "results/multi_model_value_20261030/attempt001/private/models/llada22"
DATA = Path("/home/exouser/.cache/huggingface/hub/datasets--THUDM--LongBench-v2/snapshots/"
            "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9/data.json")
DATA_SHA256 = "15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2"
OFFICIAL = REPO / "reference/LongBench"
OFFICIAL_PIN = "2e00731f8d0bff23dc4325161044d0ed8af94c1e"
TEMPLATE = OFFICIAL / "prompts/0shot.txt"
TEMPLATE_SHA256 = "68a162252bc9ff71d5d7abca3d69bb31aac3c35f832d657a2866f2018b8a6950"

READ_ONLY = ("experiments/gate1_11_kernels.py", "experiments/gate1_13_kernels.py", "experiments/gate3_kernels.py",
             "experiments/gate3_dg_consumer.py", "experiments/gate1_15_sota.py", "Global_Supervisor",
             "results/gate1_15_protocol_sota_audit_20261209/final_report/attempt001/sealed_cohort_inventory.json")
FROZEN_SHA = {   # the two frozen kernels also keep their D-047 content hashes (asserted by every inherited harness)
    "experiments/gate1_11_kernels.py": "e4fdf1e8e2c10324f4066791a68ccf9e01fb495ac0ff12f1ff768e30b5f2e668",
    "experiments/gate1_13_kernels.py": "146f175093389c1414be5d37347a3ed98a8ebd98521fac789813fea28a52593c",
}
# Sealed Gate 2 reserves other than LongBench-v2: refused by every Gate 2A-1 entry point.
SEALED_MARKERS = ("20261215", "parents", "gw90k", "gw-90k", "graphwalks90k", "90k_bfs", "ruler_unseen", "unseen_ruler",
                  "aime26")

# ------------------------------------------------------------------------------------------------ model protocol
MODELS = ("sdar", "llada")
LIMITS = {"sdar": 32768, "llada": 131072}
MAX_NEW = 128                    # official 0-shot pred.py max_new_tokens
RESERVE = 32                     # handoff Stage 1: prompt_tokens <= 32,768 - 128 - 32 (one block of headroom)
# chat-templated prompt <= window - 128 - 32 (handoff contract; the historical 20261104 run used window - 128, so
# its truncated inputs differ by at most 32 middle tokens -- counted in the cohort manifest).
MAX_PROMPT = {m: LIMITS[m] - MAX_NEW - RESERVE for m in MODELS}      # sdar 32608, llada 130912
SEED = 42
PRIMAL = "geo:2:disc=fast"
INHOUSE = ("native_dense", "allkept_fa4", "em:1", "em:2", "geo:2:disc=fast@90", "geo:2:disc=fast@95")
SOTA_METHODS = ("sparse_d", "blasst", "flashblock_sparsed", "mage", "step_dllm", "risa")
SELECTING_SOTAS = ("sparse_d", "flashblock_sparsed", "mage", "step_dllm", "risa")
SOTA_NOMINAL = ("sota:allkept_exact",) + tuple(f"sota:{m}@{'cal95' if m == 'blasst' else 'nom95'}"
                                               for m in SOTA_METHODS)
KNOB_GRID = (0.95, 0.97, 0.985, 0.992, 0.997, "max_sparse_1tile")
MATCH_TARGET = 0.949             # geo@95 measured physical skip on exposed RULER-32K (Gate 1.15: 0.9489 / 0.9490)
MATCH_CEILING = 0.960
COHORT_NAMES = ("sdar_le32k", "sdar_gt32k", "llada_long108", "llada_seen395")
NI_MARGIN = {"unseen": -3.0, "llada_full503": -2.0}
BOOT_DRAWS = 10_000
BOOT_SEED = 20261212

# Privacy: forbidden public keys (handoff list) + raw text / token-id field patterns + credentials.
FORBIDDEN_KEYS = ("text", "prompt", "completion", "answer", "gold", "context", "question", "choice_A", "choice_B",
                  "choice_C", "choice_D", "response", "prediction", "tokens", "ids", "input_ids")
FORBIDDEN_KEY_RE = re.compile(r'"(' + "|".join(FORBIDDEN_KEYS) + r')"\s*:')
RAW_FIELD_RE = re.compile(r'"(ids|tokens|input_ids|token_ids|output_ids)"\s*:\s*\[\s*\d')
CREDENTIALS = re.compile(r"hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|sk-[A-Za-z0-9]{32,}"
                         r"|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----|xox[abpr]-[A-Za-z0-9-]{20,}")
BINARY_SUFFIX = {".pt", ".pth", ".npy", ".npz", ".safetensors", ".bin", ".pkl", ".pickle", ".parquet", ".arrow"}
PRIVATE_PARTS = {"private", "private_cache", "cache"}


# ------------------------------------------------------------------------------------------------ file helpers
def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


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


def private_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.chmod(0o700)
    return path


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
    """Public per-item key (dataset ``_id`` values never appear in public files)."""
    return sha_text("gate2a1:" + str(item_id))[:16]


def id_commitment(ids):
    return sha_text("\n".join(sorted(str(i) for i in ids)))


# ------------------------------------------------------------------------------------------------ provenance
def git(*args):
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout.strip()


def git_identity():
    """``git rev-parse HEAD`` + dirty status (lightweight provenance, AGENTS.md)."""
    status = git("status", "--porcelain", "--untracked-files=no")
    return dict(git_commit=git("rev-parse", "HEAD"), branch=git("branch", "--show-current"),
                dirty_tracked=bool(status), dirty_tracked_files=sorted(l[3:] for l in status.splitlines()))


def read_only_clean():
    """``git diff`` / ``git status`` of every frozen read-only path (no working-tree or index change, no untracked)."""
    out = {}
    for p in READ_ONLY:
        out[p] = dict(diff=git("diff", "HEAD", "--stat", "--", p), status=git("status", "--porcelain", "--", p))
    ok = all(not v["diff"] and not v["status"] for v in out.values())
    return dict(paths=out, unchanged=ok)


def assert_read_only():
    rec = read_only_clean()
    if not rec["unchanged"]:
        raise AssertionError(f"read-only Gate 2A-1 inputs changed: {rec}")
    return rec


def assert_frozen_sha():
    got = {rel: sha(REPO / rel) for rel in FROZEN_SHA}
    bad = {rel: h for rel, h in got.items() if h != FROZEN_SHA[rel]}
    if bad:
        raise AssertionError(f"frozen kernel hash mismatch: {bad}")
    return got


def sealed_guard(*names):
    for name in names:
        low = str(name).lower()
        if any(m in low for m in SEALED_MARKERS):
            raise SystemExit(f"Gate 2A-1 refuses sealed Gate 2 material: {name}")


# ------------------------------------------------------------------------------------------------ lease clock
def lease_hours(lease=None):
    lease = Path(lease or LEASE)
    started = datetime.fromisoformat(read(lease / "lease.json")["started_utc"])
    return (datetime.now(timezone.utc) - started).total_seconds() / 3600


def checkpoint(stop_hours=WORKER_CUTOFF_HOURS, lease=None):
    lease = Path(lease or LEASE)
    if lease_hours(lease) >= min(stop_hours, WORKER_CUTOFF_HOURS) or (lease / "release_requested.json").exists():
        raise TimeoutError("Gate 2A-1 worker cutoff reached")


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


# ------------------------------------------------------------------------------------------------ official protocol
FIELDS = (("$DOC$", "context"), ("$Q$", "question"), ("$C_A$", "choice_A"), ("$C_B$", "choice_B"),
          ("$C_C$", "choice_C"), ("$C_D$", "choice_D"))


def render(item, template):
    """Official ``pred.py`` 0-shot prompt: the same replace order, every field ``.strip()``-ed."""
    prompt = template
    for key, field in FIELDS:
        prompt = prompt.replace(key, item[field].strip())
    return prompt


def extract_answer(response):
    """Verbatim ``reference/LongBench/pred.py::extract_answer``."""
    response = response.replace('*', '')
    match = re.search(r'The correct answer is \(([A-D])\)', response)
    if match:
        return match.group(1)
    match = re.search(r'The correct answer is ([A-D])', response)
    if match:
        return match.group(1)
    return None


def judge(text, gold):
    """``pred.py``: ``response = output.strip(); pred = extract_answer(response); judge = pred == answer``."""
    pred = extract_answer(text.strip())
    return dict(pred=pred, correct=bool(pred == gold), parsed=pred is not None)


def result_breakdown(records):
    """``result.py`` (``compensated = False``) over records with ``correct``, ``difficulty``, ``length``, ``domain``
    plus per-domain accuracy; percentages x100, unrounded (``result.py`` rounds to 0.1 only for display)."""
    def acc(rs):
        return 100. * sum(int(r["correct"]) for r in rs) / len(rs) if rs else None
    out = dict(n=len(records), overall=acc(records))
    for key, vals in (("difficulty", ("easy", "hard")), ("length", ("short", "medium", "long"))):
        for v in vals:
            sub = [r for r in records if r[key] == v]
            out[v] = acc(sub)
            out[f"n_{v}"] = len(sub)
    out["domain"] = {d: dict(n=len(sub), acc=acc(sub)) for d in sorted({r["domain"] for r in records})
                     for sub in [[r for r in records if r["domain"] == d]]}
    out["unparsed_count"] = sum(not r["parsed"] for r in records)
    out["eos_count"] = sum(bool(r.get("eos")) for r in records)
    out["cap_count"] = sum(bool(r.get("at_cap")) for r in records)
    out["compensated"] = False
    return out


def chat_ids(tokenizer, text):
    ids = tokenizer.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                        tokenize=True)
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return list(ids)


def middle_truncate(tokenizer, prompt, max_prompt):
    """Official ``pred.py`` middle truncation (keep the first and last halves of the raw prompt tokens, decode with
    ``skip_special_tokens=True``) sized so the chat-templated prompt fits ``max_prompt`` tokens: the historical
    ``scripts/longbench_multimodel.py::fit_prompt`` algorithm verbatim, with ``max_prompt = window - 128 - 32``
    (handoff bound). Returns
    ``(text, ids, original_chat_tokens, truncated)``."""
    original = chat_ids(tokenizer, prompt)
    if len(original) <= max_prompt:
        return prompt, original, len(original), False
    raw = tokenizer.encode(prompt, add_special_tokens=False)
    budget = max_prompt - (len(chat_ids(tokenizer, "")) + 8)
    for _ in range(32):
        left = budget // 2
        right = budget - left
        text = tokenizer.decode(raw[:left] + raw[-right:], skip_special_tokens=True)
        ids = chat_ids(tokenizer, text)
        if len(ids) <= max_prompt:
            return text, ids, len(original), True
        budget -= max(8, len(ids) - max_prompt + 8)
    raise ValueError("middle truncation did not fit the context window")


def load_dataset_checked():
    assert sha(DATA) == DATA_SHA256, "LongBench-v2 data.json drifted"
    assert sha(TEMPLATE) == TEMPLATE_SHA256, "official 0shot.txt drifted"
    data = read(DATA)
    assert len(data) == 503
    return data, TEMPLATE.read_text()


def llada_seen_ids():
    return {r["id"] for r in read(LLADA_HIST_MANIFEST)}


def overlap_proof(unseen_ids, seen_ids):
    inter = set(unseen_ids) & set(seen_ids)
    return dict(unseen_n=len(set(unseen_ids)), exposed_n=len(set(seen_ids)), overlap=len(inter),
                unseen_commitment=id_commitment(unseen_ids), exposed_commitment=id_commitment(seen_ids),
                exposed_source=str(LLADA_HIST_MANIFEST.relative_to(REPO)))


def cohort_order(ids, seed):
    """Pre-registered deterministic execution order: a seeded permutation of the sorted ids (a cutoff then leaves an
    unbiased random subset; the first 16 are the keep-map / clean-timing shard)."""
    import random
    ids = sorted(ids)
    rng = random.Random(seed)
    rng.shuffle(ids)
    return ids


# ------------------------------------------------------------------------------------------------ arm grammar
def split_arm(name):
    """``(base, tag)``: ``geo:2:disc=fast@95`` -> ``("geo:2:disc=fast", "95")``; ``sota:mage@match`` ->
    ``("sota:mage", "match")``; plain names -> ``(name, None)``."""
    if "@" in name:
        base, tag = name.rsplit("@", 1)
        return base, tag
    return name, None


def arm_dir(name):
    return name.replace(":", "_").replace("=", "-").replace("@", "-")


def knob_value(knob):
    """Numeric skip knob of a SOTA arm (``max_sparse_1tile`` -> ``None``: one optional tile, minimal ratio)."""
    return None if knob == "max_sparse_1tile" else float(knob)


# ------------------------------------------------------------------------------------------------ statistics
def paired_bootstrap(a, b, draws=BOOT_DRAWS, seed=BOOT_SEED, margin=None):
    """Item-paired bootstrap of ``mean(a) - mean(b)`` (x100 pp) over aligned 0/1 vectors: point, two-sided 95% CI,
    one-sided 95% lower bound (NI test vs ``margin``)."""
    import numpy as np
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape and a.ndim == 1 and a.size
    d = (a - b) * 100.
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(draws, d.size))
    means = d[idx].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    lb = float(np.percentile(means, 5.0))
    out = dict(n=int(d.size), delta_pp=float(d.mean()), ci_lo=float(lo), ci_hi=float(hi), one_sided_lb95=lb,
               draws=draws, seed=seed)
    if margin is not None:
        out.update(ni_margin_pp=margin, ni_pass=bool(lb > margin))
    return out


def mcnemar_exact(a, b):
    """Exact two-sided McNemar p-value on discordant pairs (binomial, p = 0.5)."""
    n01 = sum(1 for x, y in zip(a, b) if x and not y)
    n10 = sum(1 for x, y in zip(a, b) if y and not x)
    n = n01 + n10
    if n == 0:
        return dict(a_only=0, b_only=0, p=1.0)
    k = min(n01, n10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return dict(a_only=n01, b_only=n10, p=min(1.0, 2 * tail))


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.] * m
    run = 0.
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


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
