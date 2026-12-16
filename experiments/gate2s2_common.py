"""Gate 2S-2 (D-066) shared configuration: DiffusionGemma-26B-A4B unseen long-context Paper-Best Fair SOTA audit and
direct live B=1 H100 E2E serving (``Global_Supervisor/GATE2S_2_DIFFUSIONGEMMA_HANDOFF.md``).

Contents:

* study paths, lease clock and cutoffs (target 6.5-8.5 GPU-h, worker soft cutoff 9.5 h, Stage 5B monotone guard
  9.15 h, hard verified release < 10.5 h);
* the read-only guard (``git diff`` of the frozen kernels / ``gate1_15_sota.py`` / ``Global_Supervisor`` / the sealed
  inventory / the Gate 2A-1, 2A-2 and 2S-1 result trees, plus file-tree snapshots of their untracked parts);
* the sealed-reserve guard (RULER 4K seed 20261215, GW-45K parents, GW-90K parents, aime26 are never generated, opened
  or run) and the GW-90K BFS id-commitment check;
* the 22-arm matrix (D-066 section 3) and its resolution into an in-house policy / native dense / ``sota:*`` route:
  SOTA algorithms come from the frozen ``gate1_15_sota`` constructors only; ``*_d5`` wraps a method in the external
  ``DensePrefixLayers(dense_layers=(5,))`` (the first GLOBAL layer of the hybrid DiffusionGemma stays exact);
* the frozen Gate 1.15 DG BLASST Algorithm-2 fit (``c_s = alpha * exp(beta * s)``, zero new calibration) and the
  effective ``lambda = min(1, c / L)``;
* the unified D-062 / D-064 EffKV accounting over the 5 GLOBAL layers and the same-FA4-backend SOTA schedule
  (``f_call_dense``, ``p_sparse_v``, ``p_sparse_opt``) with the ``dense_layers=(5,)`` share = 1 / 5.

Statistics, Pareto, privacy-scan and write helpers are re-exported from Gate 2S-1 / 2A-2 (read-only imports).
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re

from experiments import gate2a2_common as g22
from experiments import gate2s1_common as g2s1
from experiments.gate2a1_common import (  # noqa: F401  (re-exported)
    BINARY_SUFFIX, CREDENTIALS, GPU_UUID, LOCK_MHZ, PIN_OVERLAY, PIN_PYTHON, PRIMAL, SEALED_INVENTORY, git, holm,
    id_commitment, private_dir, read, sha, sha_text, split_arm, utc, write)
from experiments.gate2a2_common import (  # noqa: F401
    DISCOVERY_WEIGHT, OFFICIAL_CAPS, RULER, RULER_METRICS, RULER_METRICS_SHA256, RULER_PIN, TASKS,
    equal_task_average, pareto_undominated, stratified_bootstrap, tree_snapshot)
from experiments.gate2s1_common import (  # noqa: F401
    append_public, correlation, forbidden_keys_in, paired_binary, pearson, scan_file, scan_tree, spearman,
    write_public)

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "results/gate2s2_dg_fair_sota_20261216"
LEASE = STUDY / "reservation/attempt001"
PRIVATE = STUDY / "private"
PRIVATE_CACHE = STUDY / "private_cache"
PROTOCOL_DIR = STUDY / "protocol"
PROTOCOL = PROTOCOL_DIR / "gate2s2_protocol.json"
COHORTS = STUDY / "cohorts"
RENDERED = PRIVATE / "cohorts"
SHARDS = PRIVATE / "shards"
REAL_MAPS = PRIVATE / "real_maps"
S0 = STUDY / "stage0"
S1 = STUDY / "stage1_ruler32k/attempt001"
S2 = STUDY / "stage2_ruler128k/attempt001"
S3 = STUDY / "stage3_gw90k/attempt001"
S4 = STUDY / "stage4_e2e/attempt001"
S5 = STUDY / "stage5_lbv2/attempt001"
FINAL = STUDY / "final_report/attempt001"
QUEUE = STUDY / "queue"
TARGET_HOURS = (6.5, 8.5)
WORKER_CUTOFF_HOURS = 9.5
S5B_GUARD_HOURS = 9.15
HARD_CAP_HOURS = 10.5

MODEL = Path("/home/exouser/.cache/huggingface/hub/models--google--diffusiongemma-26B-A4B-it/snapshots/"
             "f7f5b7f5fa82ffc52addd066915886d497f5517b")
CONTEXT = 131072
RESERVE = 512
GLOBAL = (5, 11, 17, 23, 29)
N_LAYERS = 30
GLOBAL_UNITS_PER_Q = 16          # query heads; units = 16 x ceil(n / 128)

# ------------------------------------------------------------------------------------------------ frozen inputs
GATE2A1 = REPO / "results/gate2a1_longbenchv2_20261212"
GATE2A2 = REPO / "results/gate2a2_ruler_long_20261214"
GATE2S1 = REPO / "results/gate2s1_paper_sota_e2e_20261215"
GATE2A2_GENERATED = GATE2A2 / "private/ruler_generated"
GW_ROOT = REPO / "results/diffusiongemma_graphwalks_global_20261121"
GW_RESERVE_PREP = GW_ROOT / "preparation/attempt003/rendered"
GW_RESERVE = GW_RESERVE_PREP / "private/confirmation_reserve.json"
GW_PILOT = GW_ROOT / "attempt012/pilot/dense_full_fix51994"
GW_DEV15 = REPO / "results/gate1_bvsa_poc_20261128/study1d_freeze/attempt001/protocols/" \
                  "dg_graphwalks45k_exposed_b64_exact_mass_b.json"
GW90K_COMMITMENT = "f84fc6b6fb7dfe5547dfc8d8b33de8e2337514972c168c276762a059d35bfb0d"
GW_WARM = "gw-639"                    # exposed GW-45K dev15 warm-up item (Gate 3), discarded
LBV2_INPUTS = REPO / "results/diffusiongemma_longbench503_k8192_20261117/attempt001/inputs/attempt001"
LBV2_DENSE_REF = REPO / "results/diffusiongemma_longbench503_k8192_20261117/attempt002/panels/" \
                        "dense_full_native_fix51994/audit"
LBV2_SEED_ORDER = 2026121601
BLASST_FIT = REPO / "results/gate1_15_protocol_sota_audit_20261209/stage2_exposed_sanity/attempt001/" \
                    "dg_gw45k_b64_attempt003/blasst_calibration_dg_gw45k_b64.json"
BLASST_ALPHA, BLASST_BETA = 138.1981573272403, 8.361909812835835
G3 = REPO / "results/gate3_final_e2e_serving_20261212"
G3_SELECTOR_ADOPTION = G3 / "stage1_kernels/attempt001/selector_adoption.json"

READ_ONLY = ("experiments/gate1_11_kernels.py", "experiments/gate1_13_kernels.py", "experiments/gate3_kernels.py",
             "experiments/gate3_dg_consumer.py", "experiments/gate1_15_sota.py", "Global_Supervisor",
             "results/gate1_15_protocol_sota_audit_20261209/final_report/attempt001/sealed_cohort_inventory.json",
             "results/gate2a1_longbenchv2_20261212", "results/gate2a2_ruler_long_20261214",
             "results/gate2s1_paper_sota_e2e_20261215")
# Sealed reserves (refused by every entry point). RULER 32K / 128K seed 20261215 were unblinded by Gate 2A-2 for
# SDAR / LLaDA and are unseen for DiffusionGemma; GW-90K BFS is checked by its id commitment instead of a marker.
SEALED_MARKERS = ("ruler4k", "ruler_4k", "unseen_4k", "4k_unseen", "parents", "aime26", "aime_26")

# ------------------------------------------------------------------------------------------------ panels
PANELS = ("dg_ruler32k", "dg_ruler128k", "dg_gw90k", "dg_lbv2_strat60")
PANEL_LABEL = {"dg_ruler32k": "unseen", "dg_ruler128k": "unseen", "dg_gw90k": "unseen",
               "dg_lbv2_strat60": "previously_examined_stratified_60"}
PANEL_STAGE = {"dg_ruler32k": S1, "dg_ruler128k": S2, "dg_gw90k": S3, "dg_lbv2_strat60": S5}
PLANNED = {"dg_ruler32k": 130, "dg_ruler128k": 65, "dg_gw90k": 26, "dg_lbv2_strat60": 60}
RULER_COHORT = {"dg_ruler32k": "ruler32k_unseen", "dg_ruler128k": "ruler128k_unseen_dg"}
THINKING = {"dg_ruler32k": False, "dg_ruler128k": False, "dg_gw90k": True, "dg_lbv2_strat60": True}
LBV2_CAP, GW_CAP = 8192, 32768
WARM_TOKENS = 1024                     # exposed gw-639 warm-up length (discarded) before every clean pass
# Pre-registered monotone item-boundary guards (lease hours; frozen in the protocol from the Stage 0C smoke timings):
# Stage 2 stops before the item that starts at >= 6.5 h (reserving Stage 3 + Stage 4 + release), Stage 3 at 8.9 h
# (reserving Stage 4 + release), Stage 5 runs only when Stage 4 has finished before 8.4 h (Stage 5B guard 9.15 h).
GUARDS = {"stage1": 6.0, "stage2": 6.5, "stage3": 8.9, "stage5_start_before": 8.4, "stage5b": S5B_GUARD_HOURS}

# ------------------------------------------------------------------------------------------------ arms (D-066)
GEO90, GEO95 = f"{PRIMAL}@90", f"{PRIMAL}@95"
DENSE_FULL, DENSE_PW = "dense_full_fix51994", "dense_piecewise"
INHOUSE6 = (DENSE_FULL, DENSE_PW, "allkept_fa4", "em:2", GEO90, GEO95)
NOMINAL6 = ("sota:sparse_d@nom95", "sota:flashblock_sparsed@nom95", "sota:mage@nom95", "sota:step_dllm@nom95",
            "sota:risa@nom95", "sota:blasst@cal95")
PAPER9 = ("sota:mage@paper_k1024", "sota:mage@paper_k1024_d5", "sota:mage@paper_k512_d5", "sota:sparse_d@paper_r30",
          "sota:flashblock_sparsed@paper_r30", "sota:flashblock@tau2", "sota:step_dllm@paper_d4",
          "sota:risa@paper_def", "sota:blasst@paper_cal70")
ARMS22 = INHOUSE6 + ("sota:allkept_exact",) + NOMINAL6 + PAPER9
assert len(ARMS22) == 22 == len(set(ARMS22))
GW_AUDIT = (DENSE_FULL, "allkept_fa4", "em2b_b128", "primal_b64", "primal_b128")
GW_CLEAN = (DENSE_FULL, DENSE_PW, "em2b_b128", "primal_b64", "primal_b128")
LB_AUDIT = (DENSE_FULL, "allkept_fa4", "em:2", GEO90, GEO95)
LB_CLEAN = (DENSE_FULL, DENSE_PW, "em:2", GEO90, GEO95)
LB_SOTA9 = ("sota:allkept_exact", "sota:mage@paper_k1024_d5", "sota:sparse_d@paper_r30",
            "sota:flashblock_sparsed@paper_r30", "sota:flashblock@tau2", "sota:step_dllm@paper_d4",
            "sota:risa@paper_def", "sota:blasst@paper_cal70", "sota:mage@nom95")
RECORD_MAP_ARMS = {"dg_ruler32k": ("em:2", GEO90, GEO95), "dg_ruler128k": ("em:2", GEO90, GEO95),
                   "dg_gw90k": ("em2b_b128", "primal_b64", "primal_b128"),
                   "dg_lbv2_strat60": ("em:2", GEO90, GEO95)}
REAL_MAP_ITEMS = 16
CONTROLS = (DENSE_FULL, DENSE_PW, "allkept_fa4", "sota:allkept_exact")
SOTA_METHODS = ("sparse_d", "flashblock_sparsed", "flashblock", "mage", "step_dllm", "risa", "blasst")
FAMILY = g2s1.FAMILY
PAPER_TAGS = ("paper_k1024", "paper_k1024_d5", "paper_k512_d5", "paper_r30", "tau2", "paper_d4", "paper_def",
              "paper_cal70")
FIXED_BUDGET = {"em2b_b128": 128, "primal_b64": 64, "primal_b128": 128}


def setting_class(arm):
    base, tag = split_arm(arm)
    if arm in CONTROLS:
        return "control"
    if not base.startswith("sota:"):
        return "in_house"
    return "paper_best" if tag in PAPER_TAGS else "matched_budget"


def method_class(arm):
    """EffKV class: ``control`` (1.000), ``geo`` (FP8 K-scan weight 0.25), ``em`` (BF16 K-scan weight 0.50),
    ``sota`` (exact native K / V rows)."""
    base, _ = split_arm(arm)
    if arm in CONTROLS:
        return "control"
    if base == PRIMAL or arm.startswith("primal_b"):
        return "geo"
    if base == "em:2" or arm.startswith("em2b_b"):
        return "em"
    if base.startswith("sota:"):
        return "sota"
    raise KeyError(arm)


# ------------------------------------------------------------------------------------------------ BLASST (frozen)
def blasst_constants():
    """Frozen Gate 1.15 DG exposed-dev Algorithm-2 fit (asserted equal to the handoff constants); zero calibration."""
    fit = read(BLASST_FIT)["fit"]
    a, b = float(fit["alpha"]), float(fit["beta"])
    assert (a, b) == (BLASST_ALPHA, BLASST_BETA), (a, b)
    return dict(alpha=a, beta=b, c70=a * math.exp(b * 0.70), c95=a * math.exp(b * 0.95),
                source=str(BLASST_FIT.relative_to(REPO)), rule="c_s = alpha * exp(beta * s); lambda = min(1, c / L)")


def blasst_lambda(c, length):
    return min(1.0, c / float(length))


# ------------------------------------------------------------------------------------------------ arm resolution
class Arm:
    """Resolved Gate 2S-2 arm: ``kind`` in {dense, allkept, em, geo, sota}; ``mode`` FULL / PIECEWISE."""

    def __init__(self, name, blasst=None):
        base, tag = split_arm(name)
        self.name, self.base, self.tag = name, base, tag
        self.sota = base.startswith("sota:")
        self.method = base[5:] if self.sota else None
        self.mode = "FULL" if name == DENSE_FULL else "PIECEWISE"
        self.skip, self.knob, self.fixed, self.blasst_c, self.dense_layers = None, 0.95, None, None, ()
        if name in (DENSE_FULL, DENSE_PW):
            self.kind = "dense"
        elif name == "allkept_fa4":
            self.kind = "allkept"
        elif name in FIXED_BUDGET:
            self.kind = "em" if name.startswith("em2b") else "geo"
            self.fixed = FIXED_BUDGET[name]
        elif base == "em:2" and tag is None:
            self.kind, self.skip = "em", 0.95
        elif base == PRIMAL and tag in ("90", "95"):
            self.kind, self.skip = "geo", int(tag) / 100
        elif self.sota:
            self.kind = "sota"
            m = self.method
            if m not in SOTA_METHODS + ("allkept_exact",):
                raise KeyError(name)
            if m == "allkept_exact":
                assert tag is None, name
            elif tag and tag.endswith("_d5"):
                assert m == "mage", name
                self.dense_layers = (5,)
            if m == "blasst":
                key = {"cal95": "c95", "paper_cal70": "c70"}[tag]
                self.blasst_c = float((blasst or blasst_constants())[key])
                self.knob = {"c95": 0.95, "c70": 0.70}[key]
            elif m != "allkept_exact" and tag not in ("nom95",) + PAPER_TAGS:
                raise KeyError(name)
        else:
            raise KeyError(f"Gate 2S-2 refuses arm {name}")

    def budget_rule(self):
        """Optional-tile budget ``B(tiles, mandatory)`` of an in-house arm (fixed B on GW-90K, fractional
        ``prefix_budget(T, mandatory, S)`` on RULER / LongBench-v2)."""
        from experiments.gate1_bvsa_selectors import prefix_budget
        if self.fixed is not None:
            b = self.fixed
            return lambda tiles, mand: min(b, tiles - mand)
        if self.skip is not None:
            s = self.skip
            return lambda tiles, mand: prefix_budget(tiles, mand, s)
        return lambda tiles, mand: min(128, tiles - mand)

    def policy_spec(self):
        if self.kind == "allkept":
            return "allkept"
        if self.kind == "em":
            return "uniform:128" if self.fixed else "uniformx:2"
        if self.kind == "geo":
            return PRIMAL
        return None

    def describe(self):
        d = dict(name=self.name, kind=self.kind, mode=self.mode, setting=setting_class(self.name),
                 effkv_class=method_class(self.name))
        if self.kind in ("em", "geo"):
            d.update(budget=f"fixed B={self.fixed}" if self.fixed else f"prefix_budget(T, mandatory, {self.skip})",
                     policy=self.policy_spec(), refresh="r = 4 (calls 1, 5, 9, ...)",
                     consumer="Gate 3 ResidentPagedFA4" + (" + select_principled_fast" if self.kind == "geo" else ""))
            if self.kind == "em":
                d["quota"] = "128 optional tiles (2B, B = 64)" if self.fixed else "ceil(2 x B) optional tiles"
        elif self.kind == "allkept":
            d.update(consumer="Gate 3 ResidentPagedFA4, every tile kept", refresh="r = 4")
        elif self.kind == "dense":
            d.update(consumer=f"native vLLM FA4 ({self.mode}), FA4_LOCAL_FIX=1, FIX_51994=1")
        else:
            meth = make_method(self)
            d.update(method=self.method, family=FAMILY.get(self.method, "control"), knob=self.knob,
                     blasst_c=self.blasst_c, dense_layers=list(self.dense_layers), constructor=constructor_text(self),
                     params=meth.describe(),
                     consumer="exact FP32 softmax over the method's read set (gate1_15_sota; algorithmic emulation, "
                              "not a kernel-speed claim); route.layer0 = 5")
        return d


def constructor_text(arm):
    m, t = arm.method, arm.tag
    table = {
        ("allkept_exact", None): "AllKept()",
        ("sparse_d", "nom95"): "SparseD(rho=0.05, block=128)",
        ("flashblock_sparsed", "nom95"): "FlashBlockSparseD(rho=0.05, block=128)",
        ("mage", "nom95"): "Mage() + k = B_95 * 64, B_95 = prefix_budget(T, mandatory, 0.95)",
        ("step_dllm", "nom95"): "StepDLLM(rho=0.95, delta=10, block=16, k_min=1)",
        ("risa", "nom95"): "Risa(rho=0.5, block=256, cap_pages=4*B_95, cold_pages=B_95, page=16)",
        ("mage", "paper_k1024"): "Mage(k_tokens=1024)",
        ("mage", "paper_k1024_d5"): "DensePrefixLayers(Mage(k_tokens=1024), dense_layers=(5,))",
        ("mage", "paper_k512_d5"): "DensePrefixLayers(Mage(k_tokens=512), dense_layers=(5,))",
        ("sparse_d", "paper_r30"): "SparseD(rho=0.30, block=128)",
        ("flashblock_sparsed", "paper_r30"): "FlashBlockSparseD(rho=0.30, block=128)",
        ("flashblock", "tau2"): "FlashBlock(tau=2)",
        ("step_dllm", "paper_d4"): "StepDLLM(rho=0.90, delta=4, block=16, k_min=1)",
        ("risa", "paper_def"): "Risa(rho=0.5, block=256, cap_pages=512, cold_pages=128, page=16)",
    }
    if (m, t) in table:
        return table[(m, t)]
    assert m == "blasst"
    return f"Blasst(c={arm.blasst_c:.6g}) (c = alpha * exp(beta * {arm.knob:.2f}))"


class DensePrefixLayers5(g2s1.DensePrefixLayers):
    """``gate2s1_common.DensePrefixLayers`` with ``dense_layers=(5,)``: the first GLOBAL layer of the hybrid
    DiffusionGemma (layers 0..4 are already dense LOCAL layers) always runs exact dense attention; every other GLOBAL
    layer runs the wrapped frozen method unchanged."""

    def __init__(self, inner):
        super().__init__(inner, dense_layers=(5,))

    def describe(self):
        return dict(self.inner.describe(), dense_layers=[5],
                    dense_layers_rule="GLOBAL layer 5 exact dense at every denoising call (1 of 5 GLOBAL layers = "
                                      "20%); external wrapper, gate1_15_sota untouched")


def flashblock_dg_class():
    """``gate1_15_sota.FlashBlock`` with its shared ``[H, 1, L]`` internal / external read sets broadcast over all R
    query rows (``qblock = R``). The frozen ``FlashBlock.call`` passes them to ``exact_attention`` with the default
    ``qblock = 128``, whose ``expand_rows`` indexes row-block ``r // 128`` of a 1-block mask: out of bounds once R > 128
    (DiffusionGemma canvas R = 256: CUDA device-side assert in Gate 2S-2 P2, item 0); LLaDA / SDAR (R = 32) never reach
    it. Shape fix only (identical read sets, reuse rule, merge and accounting); ``gate1_15_sota`` untouched."""
    from experiments import gate1_15_sota as S

    class FlashBlockDG(S.FlashBlock):
        def describe(self):
            return dict(super().describe(), dg_shape_fix="shared [H,1,L] masks broadcast with qblock = R (R = 256)")

        def call(self, ctx):
            H, R = ctx.H, ctx.R
            internal = S.canvas_rows(ctx, (H, 1))
            o_in, l_in, _ = S.exact_attention(ctx.q, ctx.k, ctx.v, ctx.scale, keep=internal, qblock=R)
            reuse = ctx.call > 1 and ctx.layer in self.cache and ctx.changed < self.tau
            if reuse:
                o_out, l_out = self.cache[ctx.layer]
                out, lse = S.merge_lse(o_in, l_in, o_out, l_out)
                return out, lse, "reuse", internal, internal
            o_out, l_out, _ = S.exact_attention(ctx.q, ctx.k, ctx.v, ctx.scale, keep=~internal, qblock=R)
            self.cache[ctx.layer] = (o_out, l_out)
            out, lse = S.merge_lse(o_in, l_in, o_out, l_out)
            return out, lse, "dense_first" if ctx.call == 1 else "recompute", None, None
    return FlashBlockDG


def make_method(arm):
    """The frozen ``gate1_15_sota`` method object of a DG SOTA arm (constructors only; algorithms untouched)."""
    from experiments import gate1_15_sota as S
    m, t = arm.method, arm.tag
    if m == "allkept_exact":
        return S.AllKept()
    if m == "blasst":
        meth = S.Blasst(c=arm.blasst_c)
        meth.calibration = arm.blasst_c
        return meth
    if t == "nom95":
        return S.build(m, model="dg", skip=0.95, block=256, steps_nominal=48)
    if m in ("sparse_d", "flashblock_sparsed"):
        assert t == "paper_r30"
        return (S.SparseD if m == "sparse_d" else S.FlashBlockSparseD)(rho=0.30, block=128)
    if m == "flashblock":
        assert t == "tau2"
        return flashblock_dg_class()(tau=2)
    if m == "mage":
        inner = S.Mage(k_tokens=512 if t == "paper_k512_d5" else 1024)
        return DensePrefixLayers5(inner) if t.endswith("_d5") else inner
    if m == "step_dllm":
        assert t == "paper_d4"
        return S.StepDLLM(rho=0.90, delta=4, block=16, k_min=1)
    if m == "risa":
        assert t == "paper_def"
        return S.Risa(rho=0.5, block=256, cap_pages=512, cold_pages=128)
    raise KeyError(arm.name)


def make_sota_route(arm, *, audit=True):
    """``CountedSotaRoute`` (Gate 2S-1: ``SotaRoute`` + host-side dense-call row counts) over the 5 GLOBAL layers,
    ``layer0 = 5`` (FlashBlock change counter), scale 1.0, budget rule ``prefix_budget(T, mandatory, knob)`` (used by
    the budget-scaled ``@nom95`` MAGE / RISA only)."""
    from experiments.gate1_bvsa_selectors import prefix_budget
    knob = arm.knob
    route = g2s1.CountedSotaRoute(make_method(arm), budget_fn=lambda tiles, mand: prefix_budget(tiles, mand, knob),
                                  scale=1.0, audit=audit, layers=N_LAYERS)
    route.layer0 = GLOBAL[0]
    return route


sota_accounting = g2s1.sota_accounting


# ------------------------------------------------------------------------------------------------ EffKV (D-062)
def effkv_parts(arm, acc):
    """Unified D-062 EffKV numerator / denominator over the 5 GLOBAL layers (dense BF16 K + V = 1.000)."""
    cls = method_class(arm)
    if cls == "control":
        den = acc.get("eligible_rows") or acc.get("eligible_tiles") or 0.
        return den, den
    if cls in ("geo", "em"):
        return acc["kept_tiles"] + DISCOVERY_WEIGHT[cls] * acc["refresh_opt_tiles"], acc["eligible_tiles"]
    return 0.5 * acc["read_k_rows"] + 0.5 * acc["read_v_rows"], acc["eligible_rows"]


def effkv_aggregate(arm, accs, N, C):
    num = den = 0.
    for a in accs:
        n_, d_ = effkv_parts(arm, a)
        num, den = num + n_, den + d_
    call = num / den if den else None
    return dict(effkv_per_call=call, effkv_per_canvas=None if call is None or not C else (N / C) * call,
                effkv_saving=None if call is None else 1 - call)


def schedule_of(arm, accs, N, C):
    """Same-FA4-backend schedule of a DG SOTA arm from its native accounting (cohort sums over the 5 GLOBAL layers):
    ``f_layer_dense`` = dense GLOBAL layer calls / GLOBAL layer calls; ``f_call_dense`` = share of denoising calls
    whose every GLOBAL layer is dense (measured on the last GLOBAL layer 29; for ``*_d5`` layer 5 is dense on every
    call, so its share 1 / 5 is excluded); ``p_sparse_v`` / ``p_sparse_opt`` = exact native V-row keep fraction of the
    sparse (non-dense) layer calls over all / optional rows."""
    lc = sum(a.get("denoise_layer_calls", 0) for a in accs)
    dl = sum(a.get("dense_layer_calls", 0) for a in accs)
    er = sum(a["eligible_rows"] for a in accs)
    eo = sum(a["eligible_optional_rows"] for a in accs)
    rv = sum(a["read_v_rows"] for a in accs)
    ro = sum(a["read_optional_v_rows"] for a in accs)
    dr = sum(a["dense_call_eligible_rows"] for a in accs)
    do = sum(a["dense_call_eligible_optional_rows"] for a in accs)
    f_layer = dl / max(lc, 1)
    p_v = (rv - dr) / (er - dr) if er - dr > 0 else 1.0
    p_o = (ro - do) / (eo - do) if eo - do > 0 else 1.0
    base, tag = split_arm(arm)
    d5 = bool(tag and tag.endswith("_d5"))
    share = 1 / len(GLOBAL) if d5 else 0.
    ll = sum(a.get("last_layer_calls", 0) for a in accs)
    f_call = sum(a.get("last_layer_dense_calls", 0) for a in accs) / ll if ll else \
        ((f_layer - share) / (1 - share) if d5 else f_layer)
    return dict(f_layer_dense=f_layer, f_call_dense=max(0., min(1., f_call)), p_sparse_v=max(0., min(1., p_v)),
                p_sparse_opt=max(0., min(1., p_o)), dense_prefix_layers=1 if d5 else 0,
                mode="blasst" if base == "sota:blasst" else ("mixed_d5" if d5 else "sparse"), N_over_C=N / max(C, 1),
                f_call_source="measured (GLOBAL layer 29 dense calls / layer 29 calls)" if ll else "formula")


def kept_tiles(p_opt, m0):
    """Balanced KV64 optional tiles per unit on a SOTA sparse call: ``ceil(p_sparse_v_opt x m0)`` (D-066)."""
    return int(max(0, min(m0, math.ceil(p_opt * m0 - 1e-9))))


def compose_sota_step(step_dense_ms, step_sparse_ms, f_call_dense):
    """Generous lower bound: dense calls at the dense step, sparse calls at min(sparse, dense); 0 selection cost."""
    return f_call_dense * step_dense_ms + (1 - f_call_dense) * min(step_sparse_ms, step_dense_ms)


def compose_inhouse_step(held_ms, refresh_ms, commit_ms, f, nc):
    return (1 - f) * held_ms + f * refresh_ms + (commit_ms / nc if commit_ms else 0.)


# ------------------------------------------------------------------------------------------------ guards
def read_only_clean():
    out = {}
    for p in READ_ONLY:
        out[p] = dict(diff=git("diff", "HEAD", "--stat", "--", p),
                      status=git("status", "--porcelain", "--untracked-files=no", "--", p))
    ok = all(not v["diff"] and not v["status"] for v in out.values())
    return dict(paths=out, unchanged=ok, gate2a1_tree=tree_snapshot(GATE2A1), gate2a2_tree=tree_snapshot(GATE2A2),
                gate2s1_tree=tree_snapshot(GATE2S1))


def assert_read_only():
    rec = read_only_clean()
    if not rec["unchanged"]:
        raise AssertionError(f"read-only Gate 2S-2 inputs changed: {rec['paths']}")
    return rec


def sealed_guard(*names):
    for name in names:
        low = str(name).lower()
        if any(m in low for m in SEALED_MARKERS):
            raise SystemExit(f"Gate 2S-2 refuses sealed reserve material: {name}")


def git_identity():
    return dict(git_commit=git("rev-parse", "HEAD"), branch=git("branch", "--show-current"),
                dirty_tracked=bool(git("status", "--porcelain", "--untracked-files=no")))


# ------------------------------------------------------------------------------------------------ lease clock
def lease_hours(lease=None):
    lease = Path(lease or LEASE)
    started = datetime.fromisoformat(read(lease / "lease.json")["started_utc"])
    return (datetime.now(timezone.utc) - started).total_seconds() / 3600


def checkpoint(stop_hours=WORKER_CUTOFF_HOURS):
    if lease_hours() >= min(stop_hours, WORKER_CUTOFF_HOURS) or (LEASE / "release_requested.json").exists():
        raise TimeoutError("Gate 2S-2 worker cutoff reached")


def bind_caches():
    for env, leaf in (("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                      ("CUDA_CACHE_PATH", "cuda"), ("HF_MODULES_CACHE", "hf_modules"), ("VLLM_CACHE_ROOT", "vllm")):
        os.environ[env] = str(PRIVATE_CACHE / ("dg_" + leaf))


# ------------------------------------------------------------------------------------------------ keys / io
def item_key(panel, item_id):
    """Public per-item key (private ids / prompts never appear in public files)."""
    return sha_text(f"gate2s2:{panel}:{item_id}")[:16]


def arm_dir(arm):
    return arm.replace(":", "_").replace("=", "-").replace("@", "_at_")


def write_private(path, value):
    path = Path(path)
    assert "private" in path.parts, path
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(value, f)
    os.replace(tmp, path)


def json_digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def load_jsonl(path):
    path = Path(path)
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


FORBIDDEN_PUBLIC = re.compile(r'"(prompt|prompt_token_ids|output_ids|token_ids|ids|gold|answer|outputs|text|'
                              r'completion|context|question|choice_[A-D])"\s*:')
