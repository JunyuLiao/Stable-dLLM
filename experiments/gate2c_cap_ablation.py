"""Gate 2C (D-078): per-head budget cap sensitivity ablation of the frozen ``Stable-dLLM`` stack on RULER 32K.

Post-hoc sensitivity ablation of the pre-frozen ``cap = 2B`` design (not hyperparameter re-tuning). Five arms share
every frozen component of ``geo:2:disc=fast@95`` (frozen Gate 3 ``fast_lse`` FP8 discovery, ``r = 4`` refresh,
``r1_geo_row`` with ``beta = 0.5``, exact BOS-0 separation + zero-copy fold, ``prefix_budget(tiles, 1, 0.95)`` and the
exact per-layer total ``K = U * quota``); only the per-head (per-unit) cap ``c_h`` changes:

* ``cap_1b``  ``c_h = quota``                              (uniform: every head gets exactly ``quota`` tiles)
* ``cap_2b``  ``c_h = min(m0, max(3, ceil(2 B)))``         (the frozen route: ``Policy3.refresh19`` called verbatim)
* ``cap_3b``  ``c_h = min(m0, max(3, ceil(3 B)))``
* ``cap_4b``  ``c_h = min(m0, max(3, ceil(4 B)))``
* ``cap_inf`` ``c_h = m0``                                  (uncapped; still the layer total ``K = U * quota``)

``B`` = ``prefix_budget(tiles, 1, 0.95)``, ``quota = min(m0, ceil(B))``, ``m0`` = optional prefix tiles. The caps of
``cap_3b`` / ``cap_4b`` come from the frozen ``gate1_10_policy.plan`` with the arm's cap multiplier replaced (same
formula, same rounding). Every selection runs the frozen kernels: ``gate3_kernels.select_principled_fast`` (adopted
fast commit of the geometry, otherwise the frozen ``gate1_13_kernels.select_principled``, which itself switches to the
exact torch commit when ``_pow2(per) * bc > 4096``). Frozen files are imported read-only and never modified.

Free refresh-time diagnostics (per refresh, per layer, over the ``U`` heads): ``k_h`` = optional prefix tiles kept by
head ``h``; ``cap_hit`` = ``k_h == c_h``; ``zero_opt`` = ``k_h == 0``; ``max_h k_h / mean_h k_h``; Gini of ``k_h``;
budget conservation ``sum_h k_h == U * quota`` and ``max_h k_h <= c_h``.

Subcommands: ``protocol`` (freeze, CPU) | ``run`` (GPU, item-major shared prefill, resumable) | ``release`` (GPU
release + verification) | ``report`` (CPU: official RULER scoring, task-stratified paired bootstrap, ``cap_2b`` parity
vs Gate 2A-2, privacy scan, read-only check, closeout files).
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import types

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
# Frozen modules bound at import time (read-only): the inherited LLaDA harness swaps the ``experiments`` package
# during forwards, so nothing below may import them lazily inside ``refresh19``.
import torch  # noqa: E402
from experiments import gate1_10_kernels as k10  # noqa: E402
from experiments import gate1_10_policy as p10  # noqa: E402
from experiments import gate1_13_kernels as k13  # noqa: E402
from experiments import gate1_13_policy as p13  # noqa: E402
from experiments import gate3_kernels as k3  # noqa: E402

# ================================================================================================ configuration
STUDY = REPO / "results/gate2c_cap_ablation_20261218"
LEASE = STUDY / "reservation/attempt001"
PRIVATE = STUDY / "private"
PRIVATE_CACHE = STUDY / "private_cache"
PROTOCOL = STUDY / "protocol/gate2c_protocol.json"
RUNS = STUDY / "runs/attempt001"
SMOKE = STUDY / "runs/smoke_attempt001"
FINAL = STUDY / "final_report/attempt001"
SOFT_CUTOFF_HOURS = 2.5
WATCHDOG_HOURS = 2.75
HARD_CAP_HOURS = 3.0
BOOT_DRAWS = 10_000
BOOT_SEED = 20261218

GATE2A2 = REPO / "results/gate2a2_ruler_long_20261214"
GATE2A2_COHORTS = GATE2A2 / "private/cohorts"
GATE2A2_MANIFEST = GATE2A2 / "cohorts/cohort_manifest.json"
GATE2A2_STAGE = {"sdar": GATE2A2 / "stage1_sdar_32k/attempt001", "llada": GATE2A2 / "stage2_llada_32k/attempt001"}
GATE2A2_FINAL = GATE2A2 / "final_report/attempt001"
COHORT = "ruler32k_unseen"
PANEL = {"sdar": "sdar_ruler32k", "llada": "llada_ruler32k"}
MODELS = ("sdar", "llada")
UNITS = {"sdar": 32, "llada": 16}
PRIMAL = "geo:2:disc=fast"
PRIMAL95 = "geo:2:disc=fast@95"
SKIP = 0.95
CAPS = ("cap_1b", "cap_2b", "cap_3b", "cap_4b", "cap_inf")
CAP_MULT = {"cap_1b": 1, "cap_2b": 2, "cap_3b": 3, "cap_4b": 4, "cap_inf": None}
CAP_RULE = {"cap_1b": "c_h = quota (uniform per-head budget)",
            "cap_2b": "c_h = min(m0, max(3, ceil(2B))) (frozen geo:2:disc=fast@95, Policy3.refresh19 verbatim)",
            "cap_3b": "c_h = min(m0, max(3, ceil(3B)))",
            "cap_4b": "c_h = min(m0, max(3, ceil(4B)))",
            "cap_inf": "c_h = m0 (uncapped; layer total K = U * quota still exact)"}
REFERENCE_ARMS = ("native_dense", "allkept_fa4", "em:1", "em:2")      # read-only Gate 2A-2 controls
SEALED_MARKERS = ("ruler4k", "ruler_4k", "ruler128k", "parents", "gw90k", "gw-90k", "graphwalks90k", "90k_bfs",
                  "gw45k", "aime26", "longbench", "lbv2")
FROZEN_FILES = ("experiments/gate1_10_policy.py", "experiments/gate1_13_policy.py", "experiments/gate1_13_kernels.py",
                "experiments/gate3_kernels.py", "experiments/gate1_15_sota.py",
                "results/gate1_15_protocol_sota_audit_20261209/final_report/attempt001/sealed_cohort_inventory.json",
                "Global_Supervisor")
SCALE = 128 ** -0.5


# ================================================================================================ cap rules
def cap_plan(label, arm, budget, m0):
    """(quota, cap, floor) of one refresh for cap arm ``label``; ``arm`` = the frozen ``geo:2:disc=fast`` Arm113."""
    if label not in CAP_MULT:
        raise KeyError(label)
    quota, cap, floor = p13.plan(arm, budget, m0)
    assert floor == 0, "R1-Geo carries a zero floor"
    if label == "cap_1b":
        cap = quota
    elif label == "cap_inf":
        cap = m0
    elif label != "cap_2b":
        _, cap, _ = p13.plan(replace(arm, cap=float(CAP_MULT[label])), budget, m0)
    return quota, cap, 0


def cap_value(label, budget, m0):
    """Closed form of ``cap_plan``'s cap (used by tests and the protocol)."""
    quota = min(m0, math.ceil(budget - 1e-9))
    if label == "cap_1b":
        return quota
    if label == "cap_inf":
        return m0
    return min(m0, max(3, math.ceil(CAP_MULT[label] * budget)))


def select_cap(log_mass, q, k, scale, mandatory, cap, quota, tiles, *, bos=True, workspace=None):
    """Keep map ``[U, tiles]`` of the frozen ``r1_geo_row`` selector at per-unit cap ``cap`` and total ``U * quota``
    (the frozen ``Policy3`` call with ``cap`` replaced). CUDA: ``k3.select_principled_fast``; CPU: the frozen
    ``k13.select_principled`` (= ``principled_reference`` off-GPU)."""
    units, _, rows = log_mass.shape
    kw = dict(form="r1_geo_row", tiles=tiles, mandatory_tiles=mandatory, bos=bos, q=q, k=k, scale=scale,
              units_per_kv=units // k.shape[0], floor=0)
    if log_mass.is_cuda:
        work = workspace or k10.FloorWorkspace(units, tiles, rows, cap, tiles, log_mass.device)
        return k3.select_principled_fast(log_mass, mandatory, cap, units * quota, workspace=work, **kw)
    return k13.select_principled(log_mass, mandatory, cap, units * quota, **kw)


# ================================================================================================ diagnostics
def head_alloc_stats(keep, m0, cap, quota):
    """Free allocation diagnostics of one refresh from the keep map ``[U, tiles]`` (optional columns ``[0, m0)``)."""
    counts = [int(x) for x in keep[:, :m0].sum(1).tolist()]
    U = len(counts)
    total = sum(counts)
    mean = total / U if U else 0.
    return dict(U=U, cap=int(cap), quota=int(quota), total=total, max=max(counts) if counts else 0,
                cap_hits=sum(1 for x in counts if cap and x == cap), zeros=sum(1 for x in counts if x == 0),
                max_over_mean=(max(counts) / mean) if mean > 0 else None, gini=gini(counts),
                budget_ok=total == U * quota, cap_ok=max(counts, default=0) <= cap)


def gini(values):
    """Gini coefficient of non-negative counts (0 = equal; (n - 1) / n = one head takes all)."""
    v = sorted(float(x) for x in values)
    n, s = len(v), sum(v)
    if n == 0 or s <= 0:
        return 0.
    cum = 0.
    acc = 0.
    for x in v:
        cum += x
        acc += cum
    return (n + 1 - 2 * acc / s) / n


def summarize_diag(diag):
    """Per-item summary of the refresh diagnostics (one entry per refresh layer call with ``m0 > 0``)."""
    if not diag:
        return dict(refreshes=0, unit_refreshes=0, cap_hit_frac=None, zero_opt_head_frac=None,
                    head_max_over_mean_mean=None, head_max_over_mean_p95=None, head_count_gini=None,
                    mean_cap_tiles=None, mean_quota_tiles=None, budget_violations=0, cap_violations=0)
    units = sum(d["U"] for d in diag)
    ratios = [d["max_over_mean"] for d in diag if d["max_over_mean"] is not None]
    return dict(refreshes=len(diag), unit_refreshes=units,
                cap_hit_frac=sum(d["cap_hits"] for d in diag) / units,
                zero_opt_head_frac=sum(d["zeros"] for d in diag) / units,
                head_max_over_mean_mean=sum(ratios) / len(ratios) if ratios else None,
                head_max_over_mean_p95=quantile(ratios, 0.95),
                head_count_gini=sum(d["gini"] for d in diag) / len(diag),
                mean_cap_tiles=sum(d["cap"] for d in diag) / len(diag),
                mean_quota_tiles=sum(d["quota"] for d in diag) / len(diag),
                budget_violations=sum(1 for d in diag if not d["budget_ok"]),
                cap_violations=sum(1 for d in diag if not d["cap_ok"]))


def quantile(values, q):
    """Linear-interpolation quantile (numpy default)."""
    v = sorted(values)
    if not v:
        return None
    pos = (len(v) - 1) * q
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def make_cap_policy(base_cls, label):
    """Subclass of the frozen ``Policy3`` (``gate2a1_longbench_runner.make_policy3()``) for cap arm ``label``: same
    fast-lse discovery, FP8 key cache and ``_record`` accounting. ``cap_2b`` calls the frozen ``refresh19`` verbatim;
    the other caps replicate it with only ``cap`` replaced. Each refresh appends ``head_alloc_stats`` to
    ``self.cap_diag``."""
    if label not in CAP_MULT:
        raise KeyError(label)

    class CapPolicy(base_cls):
        cap_label = label

        def refresh19(self, layer, q, k, length, mandatory, budget, scale, *, discover, pool_discover=None,
                      instrument=True):
            arm = self.arm
            assert getattr(arm, "is_principled", False) and arm.rank == "r1_geo_row" and arm.disc == "fast"
            assert float(arm.cap) == 2.0 and arm.bos, "cap arms start from the frozen geo:2:disc=fast arm"
            diag = self.__dict__.setdefault("cap_diag", [])
            m0 = mandatory.start
            if label == "cap_2b":
                keep = super().refresh19(layer, q, k, length, mandatory, budget, scale, discover=discover,
                                         pool_discover=pool_discover, instrument=instrument)
                quota, cap, _ = p13.plan(arm, budget, m0)
            else:
                units = q.shape[0]
                tiles = k10.tile_count(length)
                quota, cap, floor = cap_plan(label, arm, budget, m0)
                if m0 == 0:
                    keep = torch.zeros((units, tiles), dtype=torch.bool, device=q.device)
                    keep[:, mandatory.start:mandatory.stop] = True
                    cap = 0
                else:
                    log_mass = self.principled_discovery(layer, q, k, length, m0, scale)
                    work = k10.FloorWorkspace(units, tiles, 32, cap, tiles, q.device) if q.is_cuda else None
                    keep = select_cap(log_mass, q, k, scale, mandatory, cap, quota, tiles, bos=arm.bos,
                                      workspace=work).clone()
                p10._record(self, layer, length, m0, budget, cap, keep, "full", units, instrument, floor)
            if instrument and m0:
                diag.append(head_alloc_stats(keep, m0, cap, quota))
            return keep

    CapPolicy.__name__ = CapPolicy.__qualname__ = f"CapPolicy_{label}"
    return CapPolicy


# ================================================================================================ study helpers
def utc():
    return datetime.now(timezone.utc).isoformat()


def sealed_guard(*names):
    for name in names:
        low = str(name).lower()
        hit = [m for m in SEALED_MARKERS if m in low]
        if hit:
            raise SystemExit(f"Gate 2C refuses sealed material {name!r} (markers {hit})")
    return True


def lease_hours(lease=None):
    from experiments.gate2a1_common import read
    lease = Path(lease or LEASE)
    started = datetime.fromisoformat(read(lease / "lease.json")["started_utc"])
    return (datetime.now(timezone.utc) - started).total_seconds() / 3600


def checkpoint(stop_hours=SOFT_CUTOFF_HOURS, lease=None):
    lease = Path(lease or LEASE)
    if lease_hours(lease) >= min(stop_hours, SOFT_CUTOFF_HOURS) or (lease / "release_requested.json").exists():
        raise TimeoutError("Gate 2C soft cutoff reached")


def bind_caches():
    for env, leaf in (("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                      ("CUDA_CACHE_PATH", "cuda"), ("HF_MODULES_CACHE", "hf_modules"), ("VLLM_CACHE_ROOT", "vllm")):
        os.environ[env] = str(PRIVATE_CACHE / leaf)


def lease_env():
    from scripts.gpu_reservation import environment
    os.environ.update(environment(LEASE), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    bind_caches()


def frozen_paths():
    prior = tuple(sorted(f"results/{p.name}" for p in (REPO / "results").iterdir()
                         if p.is_dir() and p.name.startswith("gate2") and not p.name.startswith("gate2c_")))
    return FROZEN_FILES + prior


def read_only_clean():
    """``git diff HEAD`` + ``git status`` (tracked) of every frozen path + an untracked-tree snapshot of Gate 2A-2."""
    from experiments.gate2a1_common import git
    from experiments.gate2a2_common import tree_snapshot
    out = {}
    for p in frozen_paths():
        out[p] = dict(diff=git("diff", "HEAD", "--stat", "--", p),
                      status=git("status", "--porcelain", "--untracked-files=no", "--", p))
    ok = all(not v["diff"] and not v["status"] for v in out.values())
    return dict(paths_checked=len(out), unchanged=ok, changed={k: v for k, v in out.items() if v["diff"] or v["status"]},
                gate2a2_tree=tree_snapshot(GATE2A2))


def item_key(item_id):
    """Same public key as Gate 2A-2 (joins the read-only controls); private ids never appear in public files."""
    from experiments.gate2a1_common import sha_text
    return sha_text("gate2a2:" + str(item_id))[:16]


def load_rows(model):
    """Gate 2A-2's rendered 130-item cohort (read-only, label-free), verified against its public manifest."""
    from experiments.gate2a1_common import read, sha
    sealed_guard(COHORT, model)
    man = read(GATE2A2_MANIFEST)["cohorts"][f"{COHORT}.{model}"]
    path = GATE2A2_COHORTS / f"{COHORT}.{model}.json"
    assert sha(path) == man["file_sha256"], "Gate 2A-2 render drifted from its public manifest"
    rows = read(path)
    assert [item_key(r["id"]) for r in rows] == man["order_item_keys"] and len(rows) == 130
    return rows, man["file_sha256"]


def load_gold():
    from experiments.gate2a1_common import read, sha
    man = read(GATE2A2_MANIFEST)["cohorts"][f"{COHORT}.gold"]
    path = GATE2A2_COHORTS / f"{COHORT}.gold.json"
    assert sha(path) == man["file_sha256"]
    return read(path)


def gate2a2_records(model, arm):
    from experiments.gate2a1_common import arm_dir
    path = GATE2A2_STAGE[model] / arm_dir(arm) / "records.jsonl"
    recs = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    by = {r["idx"]: r for r in recs}
    assert len(by) == 130, (model, arm, len(by))
    return by


def bound_common():
    """A copy of ``gate2a2_common`` with this study's paths / lease clock (arm grammar, EffKV, scorer unchanged);
    assigned to ``gate2a1_longbench_runner.c`` and ``gate2a2_ruler_runner.c`` at run time (no file is modified)."""
    from experiments import gate2a2_common as g
    ns = types.ModuleType("gate2c_bound_gate2a2_common")
    ns.__dict__.update({k: v for k, v in vars(g).items() if not k.startswith("__")})
    ns.__dict__.update(STUDY=STUDY, LEASE=LEASE, PRIVATE=PRIVATE, PRIVATE_CACHE=PRIVATE_CACHE, PROTOCOL=PROTOCOL,
                       WORKER_CUTOFF_HOURS=SOFT_CUTOFF_HOURS, HARD_CAP_HOURS=HARD_CAP_HOURS,
                       lease_hours=lease_hours, checkpoint=lambda stop_hours=SOFT_CUTOFF_HOURS, lease=None:
                       checkpoint(stop_hours), lease_env=lease_env, bind_caches=bind_caches,
                       sealed_guard=sealed_guard, read_only_clean=read_only_clean, gate2c=True)
    return ns


# ------------------------------------------------------------------------------------------------ public io
def write_public(path, value, exist_ok=True):
    from experiments import gate2m_common as gm
    return gm.write_public(path, value, exist_ok=exist_ok)


def append_public(path, value):
    from experiments import gate2m_common as gm
    return gm.append_public(path, value)


def write_private(path, value):
    from experiments import gate2m_common as gm
    return gm.write_private(path, value)


def load_jsonl(path):
    path = Path(path)
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


# ================================================================================================ protocol (CPU)
def cmd_protocol(args):
    os.umask(0o077)
    from experiments.gate2a1_common import git_identity, private_dir, read, sha
    from experiments.gate1_bvsa_selectors import prefix_budget
    if PROTOCOL.exists() and not args.overwrite:
        raise SystemExit("protocol already frozen")
    private_dir(PRIVATE)
    lens = {}
    for m in MODELS:
        rows, file_sha = load_rows(m)
        L = [len(r["ids"]) for r in rows]
        lens[m] = dict(n=len(rows), prompt_tokens_min=min(L), prompt_tokens_max=max(L), render_sha256=file_sha)
    ex = {}
    for tiles in (483, 490, 500):
        m0 = tiles - 1
        B = prefix_budget(tiles, 1, SKIP)
        ex[str(tiles)] = dict(B=B, quota=min(m0, math.ceil(B - 1e-9)), **{a: cap_value(a, B, m0) for a in CAPS})
    proto = dict(
        gate="2C", decision="D-078", status="frozen", utc=utc(), **git_identity(),
        framing="post-hoc sensitivity ablation of the pre-frozen cap = 2B design (not hyperparameter re-tuning)",
        models=dict(sdar="SDAR-8B-Chat-b32 (pin_rmsnorm + RoPE restore, Gate 2A-1 SdarHarness)",
                    llada="LLaDA2.2-mini (Gate 2A-1 LladaHarness)"),
        cohort=dict(name=COHORT, source=str(GATE2A2_COHORTS.relative_to(REPO)), read_only=True, per_model=lens,
                    order="Gate 2A-2 pre-registered round-robin order (identical item indices 0..129)"),
        arms={a: dict(rule=CAP_RULE[a], multiplier=CAP_MULT[a]) for a in CAPS},
        fixed=dict(discovery="gate3_kernels.fast_lse (frozen Gate 1.13 fast lse numerics, native FP8)",
                   selector="r1_geo_row (beta = 0.5), gate3_kernels.select_principled_fast / "
                            "gate1_13_kernels.select_principled", refresh_r=4, bos_separation_and_fold=True,
                   budget="prefix_budget(tiles, 1, 0.95); quota = min(m0, ceil(B)); K = U * quota",
                   sampler="native adaptive samplers, greedy temperature 0, block 32, seed 42, official RULER caps"),
        cap_examples_by_tiles=ex,
        execution=dict(order="item-major shared prefill; arms per item in order " + ", ".join(CAPS),
                       audit="audit pass (instrumented); no latency timing", soft_cutoff_h=SOFT_CUTOFF_HOURS,
                       watchdog_h=WATCHDOG_HOURS, hard_release_h=HARD_CAP_HOURS,
                       parity_gate="cap_2b item 0 must equal Gate 2A-2 geo:2:disc=fast@95 (tokens sha, N, C) or abort"),
        metrics=["official RULER equal-task average (reference/RULER @ c3f5e3b4)", "13-task breakdown",
                 "task-stratified paired bootstrap 95% CI (10,000 draws, seed 20261218) vs cap_2b, cap_1b, Gate 2A-2 "
                 "allkept_fa4 / native_dense", "N, C, N/C, T, eos, at_cap, fa4_tile64_skip, EffKV/call, EffKV/canvas",
                 "cap_hit_frac, zero_opt_head_frac, head_max_over_mean (mean, p95), head_count_gini"],
        reference_controls=dict(arms=list(REFERENCE_ARMS), source=str(GATE2A2_FINAL.relative_to(REPO)),
                        note="read-only Gate 2A-2 controls; not re-run"),
        labels_policy="reference outputs read only after generation and GPU release (CPU scoring)",
        sealed_not_touched=["RULER 4K seed 20261215", "GW-45K parents", "GW-90K parents", "aime26"],
        frozen_paths=list(frozen_paths()))
    write_public(PROTOCOL, proto, exist_ok=args.overwrite)
    print(json.dumps(dict(protocol=str(PROTOCOL.relative_to(REPO)), caps=ex), indent=1))


# ================================================================================================ GPU run
STATE = {}


def bind():
    ns = bound_common()
    from experiments import gate2a1_longbench_runner as r21
    from experiments import gate2a2_ruler_runner as r22
    # pre-import every lazily used module: the LLaDA harness swaps the ``experiments`` package
    from experiments import gate1_15_sota, gate1_bvsa_selectors, gate1_14_policy, gate1_8_kernels  # noqa: F401
    from experiments import gate1_13_kernels, gate1_12_kernels, gate1_10_kernels, gate3_kernels  # noqa: F401
    from experiments import gate1_10_policy, gate1_13_policy, gate2m_common, gate2a1_common  # noqa: F401
    r21.c = ns
    r22.c = ns
    STATE.update(ns=ns, r21=r21, r22=r22)
    return ns, r21, r22


def release_gpu_memory():
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def run_item(h, row, label, policy_cls, prefill_s, panel):
    """One closed-loop native generation of cap arm ``label`` on the prefilled item: (public record, private shard)."""
    import torch
    ns, r21, r22 = STATE["ns"], STATE["r21"], STATE["r22"]
    spec = r22.Arm(PRIMAL95, h.model)
    route = r22.make_route(h, r21, spec, audit=True, record_masks=0, policy_cls=policy_cls)
    pol = route.policy
    assert type(pol).__name__ == f"CapPolicy_{label}", type(pol).__name__
    res = h.generate(row, route)
    acc = r22.accounting(h, r21, spec, route, res)
    rec = r22.public_record(row, spec, res, acc, prefill_s, panel, torch.cuda.max_memory_allocated() / 2 ** 30, None)
    diag = list(getattr(pol, "cap_diag", []))
    rec.update(arm=label, cap_rule=CAP_RULE[label], route_policy=type(pol).__name__, **summarize_diag(diag),
               effkv_class="geo", gate="2C")
    rec.pop("score", None)
    shard = dict(id=row["id"], tokens=res["tokens"], text=res["text"], public=rec,
                 ratios=[d["max_over_mean"] for d in diag])
    return rec, shard


def parity_check(model, idx, rec, ref=None):
    ref = ref if ref is not None else STATE.setdefault(f"ref_{model}", gate2a2_records(model, PRIMAL95))
    r = ref[idx]
    keys = ("output_sha256", "N", "C", "T", "eos")
    same = {k: rec[k] == r[k] for k in keys}
    same["kept_tiles"] = rec["accounting"]["kept_tiles"] == r["accounting"]["kept_tiles"]
    same["refresh_opt_tiles"] = rec["accounting"]["refresh_opt_tiles"] == r["accounting"]["refresh_opt_tiles"]
    return all(same.values()), same


def cmd_run(args):
    os.umask(0o077)
    model = args.model
    sealed_guard(args.out)
    from experiments.gate2a1_common import git_identity, private_dir
    proto = json.loads(PROTOCOL.read_text())
    assert proto.get("status") == "frozen", "Gate 2C runs require the frozen protocol"
    out = Path(args.out).resolve()
    assert out.is_relative_to(STUDY)
    rows, render_sha = load_rows(model)
    n_run = args.limit or len(rows)
    checkpoint()
    lease_env()
    import torch
    torch.set_grad_enabled(False)
    ns, r21, r22 = bind()
    r21.STATE["model"] = model
    from scripts.llada_value_compile_gate import Gate
    mdir = out / model
    mdir.mkdir(parents=True, exist_ok=True)
    shard_root = private_dir(PRIVATE / "shards" / out.name / model)
    logf = private_dir(PRIVATE / "logs") / f"{out.name}_{model}_{int(time.time())}.log"

    def log(msg):
        line = f"[{utc()}] {msg}"
        print(line, flush=True)
        with open(logf, "a") as f:
            f.write(line + "\n")
    t0 = time.perf_counter()
    h = r22.make_harness(r21, model, rows, STUDY)                 # capacity from all 130 rows (as Gate 2A-2)
    policies = {a: make_cap_policy(h.Policy3, a) for a in CAPS}
    log(f"harness {model} built in {time.perf_counter() - t0:.1f}s lease {lease_hours():.3f}h")
    binding = dict(gate="2C", model=model, panel=PANEL[model], out=str(out.relative_to(REPO)), utc=utc(),
                   lease_hours=round(lease_hours(), 4), **git_identity(), gate3=h.gate3,
                   rmsnorm_pin=h.pin_receipt() if model == "sdar" else None, render_sha256=render_sha,
                   items_planned=n_run, arms=list(CAPS), cap_rules=CAP_RULE, read_only=read_only_clean(),
                   harness_build_seconds=time.perf_counter() - t0)
    from experiments import gate2m_common as gm
    write_public(mdir / f"binding_{int(time.time())}.json", gm.scrub_paths(binding))
    status = "complete"
    parity = []
    try:
        with Gate() as gate:
            for idx, row in enumerate(rows[:n_run]):
                pending = [a for a in CAPS if not (shard_root / a / f"item_{idx:03d}.json").exists()]
                if not pending:
                    continue
                checkpoint()
                torch.cuda.reset_peak_memory_stats()
                prefill_s = h.prefill(row)
                if idx < 2 and model == "llada" and row.get("prompt"):
                    assert h.encode_orig(row["prompt"], answer_prefix=row.get("answer_prefix", "")) == row["ids"]
                t_item = time.perf_counter()
                line = {}
                for a in pending:
                    rec, shard = run_item(h, row, a, policies[a], prefill_s, PANEL[model])
                    rec["idx"] = idx
                    rec["lease_hours"] = round(lease_hours(), 4)
                    if a == "cap_2b":
                        ok, same = parity_check(model, idx, rec)
                        rec["parity_vs_gate2a2_geo95"] = dict(ok=ok, **same)
                        parity.append(ok)
                        if not ok and idx == 0:
                            write_private(shard_root / a / f"item_{idx:03d}.json", shard)
                            raise RuntimeError(f"cap_2b parity gate FAILED on item 0: {same}")
                    write_private(shard_root / a / f"item_{idx:03d}.json", shard)
                    append_public(mdir / a / "records.jsonl", rec)
                    line[a] = (rec["N"], rec["T"], round(rec["cap_hit_frac"] or 0, 3),
                               round(rec["zero_opt_head_frac"] or 0, 3), round(rec["head_max_over_mean_mean"] or 0, 2))
                    release_gpu_memory()
                log(f"{model} #{idx} {row['task']} P={len(row['ids'])} prefill={prefill_s:.1f}s "
                    f"arms={time.perf_counter() - t_item:.1f}s lease={lease_hours():.3f}h " + json.dumps(line))
            binding["gate_cumulative"] = gate.snapshot()
    except TimeoutError:
        status = "cutoff"
        log("soft cutoff reached")
    have = {a: len(list((shard_root / a).glob("item_*.json"))) if (shard_root / a).exists() else 0 for a in CAPS}
    fin = dict(gate="2C", model=model, status=status, utc=utc(), lease_hours=round(lease_hours(), 4),
               items=have, items_planned=n_run, parity_this_process=dict(checked=len(parity), ok=sum(parity)),
               rmsnorm_pin_end=h.pin_receipt() if model == "sdar" else None,
               gate_cumulative=binding.get("gate_cumulative"), **git_identity())
    done = status == "complete" and all(v >= n_run for v in have.values())
    write_public(mdir / ("run_complete.json" if done else f"run_partial_{int(time.time())}.json"), gm.scrub_paths(fin))
    log(f"run {model} {status} {json.dumps(have)}")


# ================================================================================================ release (GPU)
def _smi(*q):
    from experiments.gate2a1_common import GPU_UUID
    return subprocess.run(["nvidia-smi", "-i", GPU_UUID, *q], capture_output=True, text=True, timeout=60).stdout.strip()


def gpu_state():
    row = _smi("--query-gpu=compute_mode,memory.used,utilization.gpu,clocks.sm,clocks.max.sm,"
               "ecc.errors.uncorrected.volatile.total", "--format=csv,noheader,nounits")
    mode, mem, util, sm, smax, ecc = [x.strip() for x in row.split(",")]
    apps = [x for x in _smi("--query-compute-apps=pid", "--format=csv,noheader").splitlines() if x.strip()]
    return dict(compute_mode=mode, memory_used_mib=int(mem), utilization_pct=int(util), clocks_sm_mhz=int(sm),
                clocks_max_sm_mhz=int(smax), ecc_uncorrected=int(ecc) if ecc.isdigit() else ecc,
                compute_apps=len(apps))


def _own_pids(pattern):
    out = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True).stdout.split()
    return [int(p) for p in out if int(p) != os.getpid()]


def cmd_release(args):
    """Immediate release after generation: refuse while a worker MPS client remains; graceful lease release (never
    SIGKILL); stop this study's health monitor; fresh ``nvidia-smi`` verification; sanitize lease markers; purge
    ``private_cache/``."""
    os.umask(0o077)
    from experiments import gate2m_common as gm
    from experiments.gate2a1_common import private_dir, read
    from scripts.gpu_reservation import control, environment
    lease = read(LEASE / "lease.json")
    env = dict(os.environ, **environment(LEASE))
    ids = [int(v) for v in control(f"get_client_list {lease['mps_server_pid']}", env).split() if v.isdigit()]
    others = [p for p in ids if p != lease["keeper_pid"]]
    if others:
        raise SystemExit(f"refusing release: {len(others)} worker MPS client(s) still running")
    t_req = lease_hours()
    before = gpu_state()
    rel = subprocess.run([sys.executable, str(REPO / "scripts/gpu_reservation.py"), "release", str(LEASE)],
                         capture_output=True, text=True, timeout=600)
    for _ in range(120):
        if (LEASE / "released.json").exists():
            break
        time.sleep(1)
    released = read(LEASE / "released.json") if (LEASE / "released.json").exists() else None
    time.sleep(3)
    final = gpu_state()
    hm = _own_pids(f"{STUDY.name}/private/health.sh")
    for p in hm:
        os.kill(p, signal.SIGTERM)
    sanitized = []
    if released:
        priv = private_dir(LEASE / "private")
        for f in sorted(LEASE.glob("*.json")):
            text = f.read_text()
            if gm.HOST_PATH_RE.search(text):
                shutil.copy2(f, priv / f.name)
                write_public(f, gm.scrub_paths(json.loads(text)))
                sanitized.append(f.name)
    purged = False
    if PRIVATE_CACHE.exists():
        shutil.rmtree(PRIVATE_CACHE)
        purged = True
    rec = dict(gate="2C", utc=utc(), lease_started_utc=lease["started_utc"],
               lease_hours_at_release_request=round(t_req, 4),
               lease_hours_at_release=round(released["elapsed_seconds"] / 3600, 4) if released else None,
               released_receipt=dict(status=released["status"], utc=released["utc"],
                                     restored_compute_mode=released["restored_compute_mode"]) if released else None,
               release_returncode=rel.returncode, before=before, after=final, compute_mode=final["compute_mode"],
               memory_used_mib=final["memory_used_mib"], utilization_pct=final["utilization_pct"],
               compute_apps=final["compute_apps"], ecc_uncorrected=final["ecc_uncorrected"],
               health_monitor_stopped=dict(signalled=len(hm), signal="SIGTERM"), never_sigkill=True,
               clocks_locked_in_this_gate=False, private_cache_purged=purged or not PRIVATE_CACHE.exists(),
               reservation_markers_sanitized=sanitized,
               rule="release immediately after generation, before CPU scoring / reporting; verify Default / 0 MiB / "
                    "0% / 0 compute apps / 0 ECC")
    rec["verified"] = bool(released) and final["compute_mode"] == "Default" and final["memory_used_mib"] == 0 and \
        final["utilization_pct"] == 0 and final["compute_apps"] == 0 and final["ecc_uncorrected"] == 0
    rec["released_before_hard_cap"] = bool(released) and rec["lease_hours_at_release"] < HARD_CAP_HOURS
    write_public(FINAL / "gpu_release_verification.json", rec)
    print(json.dumps({k: rec[k] for k in ("verified", "lease_hours_at_release", "compute_mode", "memory_used_mib",
                                          "utilization_pct", "compute_apps", "ecc_uncorrected",
                                          "private_cache_purged")}))


# ================================================================================================ report (CPU)
def score_runs(model, gold, ns):
    """Official RULER scores of every private shard -> scored public records ``{arm: {idx: rec}}``."""
    out = {}
    root = PRIVATE / "shards" / RUNS.name / model
    for a in CAPS:
        recs = {}
        for p in sorted((root / a).glob("item_*.json")):
            sh = json.loads(p.read_text())
            rec = dict(sh["public"])
            rec["score"] = float(ns.judge(sh["text"], gold[sh["id"]])["score"])
            rec["_ratios"] = sh["ratios"]
            recs[rec["idx"]] = rec
        out[a] = recs
    return out


def arm_row(model, arm, recs, ns):
    """Cohort summary of one (model, arm) from per-item records (official equal-task average)."""
    items = [recs[i] for i in sorted(recs)]
    by_task = {}
    for r in items:
        by_task.setdefault(r["task"], []).append(r["score"])
    accs = [r["accounting"] for r in items]
    N = sum(r["N"] for r in items)
    C = sum(r["C"] for r in items)
    eff = ns.effkv_aggregate(PRIMAL95, accs, N, C)
    kept = sum(a["kept_tiles"] for a in accs)
    elig = sum(a["eligible_tiles"] for a in accs)
    units = sum(r["unit_refreshes"] for r in items)
    ratios = [x for r in items for x in r.get("_ratios", []) if x is not None]
    refreshes = sum(r["refreshes"] for r in items)
    return dict(model=model, arm=arm, source="gate2c", n=len(items), accuracy=ns.equal_task_average(by_task),
                N=N / len(items), C=C / len(items), N_over_C=N / C, T=sum(r["T"] for r in items) / len(items),
                eos=sum(r["eos"] for r in items), at_cap=sum(r["at_cap"] for r in items),
                fa4_tile64_skip=1 - kept / elig, effkv_per_call=eff["effkv_per_call"],
                effkv_per_canvas=eff["effkv_per_canvas"],
                cap_hit_frac=sum(r["cap_hit_frac"] * r["unit_refreshes"] for r in items) / units,
                zero_opt_head_frac=sum(r["zero_opt_head_frac"] * r["unit_refreshes"] for r in items) / units,
                head_max_over_mean_mean=sum(ratios) / len(ratios), head_max_over_mean_p95=quantile(ratios, 0.95),
                head_count_gini=sum(r["head_count_gini"] * r["refreshes"] for r in items) / refreshes,
                mean_cap_tiles=sum(r["mean_cap_tiles"] * r["refreshes"] for r in items) / refreshes,
                mean_quota_tiles=sum(r["mean_quota_tiles"] * r["refreshes"] for r in items) / refreshes,
                refreshes=refreshes, budget_violations=sum(r["budget_violations"] for r in items),
                cap_violations=sum(r["cap_violations"] for r in items),
                S_audit_mean=sum(r["S_audit_seconds"] for r in items) / len(items)), by_task


def reference_rows(model):
    """Read-only Gate 2A-2 control rows (from its final CSV; flagged ``source = gate2a2_reference``)."""
    import csv
    path = GATE2A2_FINAL / f"{model}_{COHORT}.csv"
    out = []
    with path.open() as f:
        for r in csv.DictReader(f):
            if r["arm"] in REFERENCE_ARMS + (PRIMAL95,):
                fl = lambda k: float(r[k]) if r.get(k) not in (None, "") else None  # noqa: E731
                out.append(dict(model=model, arm=r["arm"], source="gate2a2_reference", n=int(r["n"]),
                                accuracy=fl("accuracy"), N=fl("N"), C=fl("C"), N_over_C=fl("N_over_C"), T=fl("T"),
                                eos=fl("eos"), at_cap=fl("at_cap"), fa4_tile64_skip=fl("fa4_tile64_skip"),
                                effkv_per_call=fl("effkv_per_call"), effkv_per_canvas=fl("effkv_per_canvas")))
    return out


def cmd_report(args):
    os.umask(0o077)
    from experiments import gate2m_common as gm
    from experiments.gate2a1_common import git_identity, private_dir
    ns = bound_common()
    gold = load_gold()
    FINAL.mkdir(parents=True, exist_ok=True)
    summary, per_task, stats, parity, scored = [], [], {}, {}, {}
    for model in MODELS:
        rows, _ = load_rows(model)
        task_of = {i: r["task"] for i, r in enumerate(rows)}
        runs = score_runs(model, gold, ns)
        scored[model] = runs
        complete = all(len(runs[a]) == 130 for a in CAPS)
        idxs = sorted(set.intersection(*[set(runs[a]) for a in CAPS]))
        for a in CAPS:
            row, by_task = arm_row(model, a, {i: runs[a][i] for i in idxs}, ns)
            row["complete"] = complete
            summary.append(row)
            for t in ns.TASKS:
                v = by_task.get(t, [])
                per_task.append(dict(model=model, arm=a, task=t, n=len(v), accuracy=sum(v) / len(v) if v else None))
        refs = {a: gate2a2_records(model, a) for a in REFERENCE_ARMS + (PRIMAL95,)}
        for a in REFERENCE_ARMS:
            by = {}
            for i in idxs:
                by.setdefault(refs[a][i]["task"], []).append(refs[a][i]["score"])
            for t in ns.TASKS:
                v = by.get(t, [])
                per_task.append(dict(model=model, arm=a, task=t, n=len(v), accuracy=sum(v) / len(v) if v else None,
                                     source="gate2a2_reference"))
        summary += reference_rows(model)
        strata = [task_of[i] for i in idxs]
        st = {}
        for a in CAPS:
            sa = [runs[a][i]["score"] for i in idxs]
            for b in ("cap_2b", "cap_1b"):
                if b != a:
                    st[f"{a}_vs_{b}"] = ns.stratified_bootstrap(sa, [runs[b][i]["score"] for i in idxs], strata,
                                                                draws=BOOT_DRAWS, seed=BOOT_SEED)
            for b in ("allkept_fa4", "native_dense"):
                st[f"{a}_vs_gate2a2_{b}"] = ns.stratified_bootstrap(sa, [float(refs[b][i]["score"]) for i in idxs],
                                                                    strata, draws=BOOT_DRAWS, seed=BOOT_SEED)
        stats[model] = st
        # cap_2b parity vs Gate 2A-2 geo@95 (every item) + score parity
        per = []
        for i in idxs:
            ok, same = parity_check(model, i, runs["cap_2b"][i], refs[PRIMAL95])
            same["score"] = runs["cap_2b"][i]["score"] == float(refs[PRIMAL95][i]["score"])
            per.append(ok and same["score"])
        parity[model] = dict(items=len(per), bit_exact=sum(per), all_bit_exact=all(per) and len(per) == 130,
                             fields=["output_sha256", "N", "C", "T", "eos", "kept_tiles", "refresh_opt_tiles",
                                     "score"])
    # ------------------------------------------------------------------ public files
    cols = ["model", "arm", "source", "n", "complete", "accuracy", "N", "C", "N_over_C", "T", "eos", "at_cap",
            "fa4_tile64_skip", "effkv_per_call", "effkv_per_canvas", "mean_quota_tiles", "mean_cap_tiles",
            "cap_hit_frac", "zero_opt_head_frac", "head_max_over_mean_mean", "head_max_over_mean_p95",
            "head_count_gini", "refreshes", "budget_violations", "cap_violations", "S_audit_mean"]
    gm.write_csv(FINAL / "cap_ablation_summary.csv", summary, cols)
    gm.write_csv(FINAL / "cap_ablation_per_task.csv", per_task, ["model", "arm", "source", "task", "n", "accuracy"])
    write_public(FINAL / "paired_stats.json", dict(
        gate="2C", utc=utc(), draws=BOOT_DRAWS, seed=BOOT_SEED,
        method="task-stratified item-paired bootstrap of the equal-task average difference (pp), gate2a2_common."
               "stratified_bootstrap", comparisons=stats))
    # sanitized per-item records (scores attached; no ids / tokens / text)
    for model in MODELS:
        for a in CAPS:
            path = FINAL / "records" / model / f"{a}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                path.unlink()
            for i in sorted(scored[model][a]):
                rec = {k: v for k, v in scored[model][a][i].items() if k != "_ratios"}
                append_public(path, rec)
    ro = read_only_clean()
    priv_ok = []
    for d in (PRIVATE, LEASE / "private"):
        if d.exists():
            priv_ok.append(dict(dir=str(d.relative_to(REPO)), mode=oct(d.stat().st_mode & 0o777)))
    rel = json.loads((FINAL / "gpu_release_verification.json").read_text()) \
        if (FINAL / "gpu_release_verification.json").exists() else None
    receipt = dict(gate="2C", decision="D-078", utc=utc(), **git_identity(), protocol=str(PROTOCOL.relative_to(REPO)),
                   cohort=COHORT, arms=list(CAPS), cap_rules=CAP_RULE, parity_cap2b_vs_gate2a2=parity,
                   read_only=ro, private_dirs=priv_ok, private_cache_present=PRIVATE_CACHE.exists(),
                   gpu_release_verified=rel["verified"] if rel else None,
                   lease_hours_at_release=rel["lease_hours_at_release"] if rel else None,
                   bindings={m: sorted(p.name for p in (RUNS / m).glob("binding_*.json")) for m in MODELS},
                   run_complete={m: (RUNS / m / "run_complete.json").exists() for m in MODELS},
                   scorer="reference/RULER @ c3f5e3b4 string_match_all / string_match_part via gate2a2_common.judge",
                   budget_conservation={r["model"] + "/" + r["arm"]: dict(budget_violations=r["budget_violations"],
                                                                          cap_violations=r["cap_violations"])
                                        for r in summary if r.get("source") == "gate2c"})
    write_public(FINAL / "receipt.json", gm.scrub_paths(receipt))
    verdict = Path(args.verdict).read_text() if args.verdict else None
    write_summary(summary, per_task, stats, parity, ro, rel, verdict)
    scan = gm.scan_tree(STUDY)
    write_public(FINAL / "privacy_scan.json", dict(gate="2C", utc=utc(), root=str(STUDY.relative_to(REPO)), **scan))
    scan = gm.scan_tree(STUDY)                       # include the scan file itself
    write_public(FINAL / "privacy_scan.json", dict(gate="2C", utc=utc(), root=str(STUDY.relative_to(REPO)), **scan))
    ok = (all(p["all_bit_exact"] for p in parity.values()) and ro["unchanged"] and scan["passed"]
          and bool(rel and rel["verified"]) and not PRIVATE_CACHE.exists()
          and all(r["complete"] for r in summary if r.get("source") == "gate2c"))
    write_public(FINAL / "final_complete.json", dict(
        gate="2C", decision="D-078", status="complete" if ok else "incomplete", utc=utc(), **git_identity(),
        protocol=str(PROTOCOL.relative_to(REPO)), parity=parity, privacy_findings=len(scan["findings"]),
        frozen_paths_unchanged=ro["unchanged"], gpu_release_verified=bool(rel and rel["verified"])))
    print(json.dumps(dict(ok=ok, parity=parity, privacy=len(scan["findings"]), read_only=ro["unchanged"]), indent=1))


def _f(x, nd=2):
    return "—" if x is None else f"{x:.{nd}f}"


def write_summary(summary, per_task, stats, parity, ro, rel, verdict=None):
    lines = ["# Gate 2C — per-head budget cap sensitivity (`cap ∈ {1B, 2B, 3B, 4B, ∞}`), RULER 32K unseen (n = 130)",
             "", "Post-hoc sensitivity ablation of the pre-frozen `cap = 2B` design (D-078); not hyperparameter "
             "re-tuning. Every arm runs the frozen `geo:2:disc=fast@95` stack; only the per-head cap `c_h` changes. "
             "Same layer budget `K = U · quota` in every arm.", "",
             "<!-- VERDICT -->", ""]
    for model in MODELS:
        name = "SDAR-8B-Chat-b32" if model == "sdar" else "LLaDA2.2-mini"
        lines += [f"## {name}", "",
                  "| arm | acc % | Δ vs cap_2b [95% CI] | N/C | T | skip | EffKV/call | mean c_h | cap-hit | "
                  "zero-head | max/mean (mean, p95) | Gini |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in [x for x in summary if x["model"] == model and x["source"] == "gate2c"]:
            s = stats[model].get(f"{r['arm']}_vs_cap_2b")
            d = "ref" if s is None else f"{s['delta_pp']:+.2f} [{s['ci_lo']:+.2f}, {s['ci_hi']:+.2f}]"
            lines.append(f"| `{r['arm']}` | {_f(r['accuracy'])} | {d} | {_f(r['N_over_C'], 3)} | {_f(r['T'], 1)} | "
                         f"{_f(r['fa4_tile64_skip'], 4)} | {_f(r['effkv_per_call'], 4)} | {_f(r['mean_cap_tiles'], 1)} "
                         f"| {_f(r['cap_hit_frac'], 3)} | {_f(r['zero_opt_head_frac'], 3)} | "
                         f"{_f(r['head_max_over_mean_mean'], 2)}, {_f(r['head_max_over_mean_p95'], 2)} | "
                         f"{_f(r['head_count_gini'], 3)} |")
        lines += ["", "Read-only Gate 2A-2 controls (same 130 items, not re-run):", "",
                  "| arm | acc % | N/C | EffKV/call |", "|---|---|---|---|"]
        for r in [x for x in summary if x["model"] == model and x["source"] == "gate2a2_reference"]:
            lines.append(f"| `{r['arm']}` | {_f(r['accuracy'])} | {_f(r['N_over_C'], 3)} | "
                         f"{_f(r['effkv_per_call'], 4)} |")
        lines += ["", "Paired deltas vs `cap_1b` and the Gate 2A-2 controls (task-stratified, 10,000 draws):", "",
                  "| arm | vs cap_1b | vs allkept_fa4 | vs native_dense |", "|---|---|---|---|"]
        for a in CAPS:
            cells = []
            for key in (f"{a}_vs_cap_1b", f"{a}_vs_gate2a2_allkept_fa4", f"{a}_vs_gate2a2_native_dense"):
                s = stats[model].get(key)
                cells.append("ref" if s is None else f"{s['delta_pp']:+.2f} [{s['ci_lo']:+.2f}, {s['ci_hi']:+.2f}]")
            lines.append(f"| `{a}` | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Checks", "",
              f"- `cap_2b` bit-exact vs Gate 2A-2 `geo:2:disc=fast@95` (tokens SHA-256, N, C, T, eos, kept / discovery "
              f"tiles, score): SDAR {parity['sdar']['bit_exact']}/{parity['sdar']['items']}, LLaDA "
              f"{parity['llada']['bit_exact']}/{parity['llada']['items']}.",
              f"- Frozen paths unchanged (`git diff` / `git status`): {ro['unchanged']} ({ro['paths_checked']} paths).",
              f"- GPU release verified: {rel['verified'] if rel else None} at lease "
              f"{rel['lease_hours_at_release'] if rel else None} h (Default / 0 MiB / 0% / 0 apps / 0 ECC).",
              "- Privacy scan: see `privacy_scan.json`; raw generations stay in mode-0700 `private/`.", "",
              "## Definitions", "",
              "- `c_h`: per-head cap on optional prefix tiles; `B = prefix_budget(tiles, 1, 0.95)`; `quota = ceil(B)`; "
              "layer total `K = U · quota` (U = 32 SDAR heads, 16 LLaDA heads).",
              "- cap-hit: share of (layer, head) refreshes with `k_h = c_h`; zero-head: share with `k_h = 0`; "
              "max/mean: `max_h k_h / mean_h k_h` per refresh (mean and 95th percentile over refreshes); Gini of `k_h`.",
              "- Accuracy: official RULER equal-task average over 13 tasks × 10 items. Audit pass; no latency timing.",
              ""]
    text = "\n".join(lines)
    text = text.replace("<!-- VERDICT -->", verdict.strip() if verdict else "**Verdict:** pending.")
    (FINAL / "summary.md").write_text(text)


# ================================================================================================ main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("protocol")
    s.add_argument("--overwrite", action="store_true")
    s = sub.add_parser("run")
    s.add_argument("--model", choices=MODELS, required=True)
    s.add_argument("--out", default=str(RUNS))
    s.add_argument("--limit", type=int, default=0)
    sub.add_parser("release")
    s = sub.add_parser("report")
    s.add_argument("--verdict", default=None, help="markdown file with the executive verdict paragraph")
    args = p.parse_args(argv)
    {"protocol": cmd_protocol, "run": cmd_run, "release": cmd_release, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
