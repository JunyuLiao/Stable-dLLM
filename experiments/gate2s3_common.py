"""Gate 2S-3 (D-068) shared configuration: complete 3-model HumanEval 164/164 Paper-Best Fair SOTA short-context
stress suite (SDAR-8B-Chat-b32 + LLaDA2.2-mini + DiffusionGemma-26B-A4B-it;
``Global_Supervisor/GATE2S_3_HUMANEVAL_HANDOFF.md``).

Label of every panel: ``previously_examined_short_context_stress_test`` (HumanEval n = 164 was run in Gates 0-2S-1;
``L < L*``, below the serving dense-fallback crossover).

Contents:

* study paths, lease clock, cutoffs (target 7.0-8.5 GPU-h, worker soft cutoff 9.5 h, hard verified release < 10.5 h)
  and the pre-registered monotone item-boundary guards of the three generation stages;
* the read-only guard (``git diff`` of the frozen kernels / ``gate1_15_sota.py`` / ``Global_Supervisor`` / the sealed
  inventory / the Gate 2A-1, 2A-2, 2S-1 and 2S-2 result trees, plus file-tree snapshots of the untracked parts of the
  two merge / reference trees) and the sealed-reserve guard (RULER 4K seed 20261215, GW-45K / GW-90K parents, aime26
  are never generated, opened or run);
* the arm matrices: SDAR / LLaDA = the 16 Gate 2S-1 ``STAGE3_ARMS`` (resolved by ``gate2s1_common.Arm``, imported
  read-only); DiffusionGemma = 17 arms (``DGArm`` below: in-house Gate 3 ``ResidentPagedFA4`` arms at
  ``prefix_budget(T, mandatory, S)``, native dense FULL / PIECEWISE, and the 9 short-context ``sota:*`` arms built from
  the frozen ``gate1_15_sota`` constructors only; ``*_d5`` = ``DensePrefixLayers(dense_layers=(5,))``; FlashBlock via
  the shape-only ``gate2s2_common.flashblock_dg_class`` (``qblock = R``));
* the frozen BLASST constants (SDAR / LLaDA: Gate 2A-1 fits re-derived by ``gate2s1_common.blasst_constants``;
  DiffusionGemma: Gate 1.15 exposed-dev fit, ``c50 = alpha * exp(beta * 0.50)``; zero new calibration);
* the unified D-062 EffKV accounting for DiffusionGemma's 5 GLOBAL layers, ``dense_equivalent`` request flags, the
  item-paired statistics and the consumer-matched difference-in-differences.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path

from experiments import gate2s1_common as g2s1
from experiments.gate2a1_common import (  # noqa: F401  (re-exported)
    BINARY_SUFFIX, CREDENTIALS, GPU_UUID, LOCK_MHZ, PIN_OVERLAY, PIN_PYTHON, PRIMAL, git, holm, id_commitment,
    private_dir, read, sha, sha_text, split_arm, utc, write)
from experiments.gate2a2_common import DISCOVERY_WEIGHT, pareto_undominated, tree_snapshot  # noqa: F401
from experiments.gate2s1_common import (  # noqa: F401
    append_public, forbidden_keys_in, paired_binary, scan_file, scan_tree, write_public)

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "results/gate2s3_humaneval164_20261216"
LEASE = STUDY / "reservation/attempt001"
PRIVATE = STUDY / "private"
PRIVATE_CACHE = STUDY / "private_cache"
PROTOCOL_DIR = STUDY / "protocol"
PROTOCOL = PROTOCOL_DIR / "gate2s3_protocol.json"
COHORTS = STUDY / "cohorts"
RENDERED = PRIVATE / "cohorts"
S0 = STUDY / "stage0"
S1 = STUDY / "stage1_sdar/attempt001"
S2 = STUDY / "stage2_llada/attempt001"
S3 = STUDY / "stage3_dg/attempt001"
SCORING = STUDY / "scoring/attempt001"
FINAL = STUDY / "final_report/attempt001"
RECEIPTS = STUDY / "receipts"
QUEUE = STUDY / "queue"
TARGET_HOURS = (7.0, 8.5)
WORKER_CUTOFF_HOURS = 9.5
HARD_CAP_HOURS = 10.5
# Pre-registered monotone item-boundary guards (lease hours; ``gate2s1_runner.ItemGuard`` semantics: item i starts only
# while lease_now + running-mean item seconds <= guard; once refused the stage stops, leaving a prefix): Stage 1 SDAR
# reserves LLaDA (~2.25 h) + DG (~2.1 h) + release; Stage 2 LLaDA reserves DG; Stage 3 DG = the handoff's 9.25 h.
GUARDS = {"sdar": 5.6, "llada": 7.7, "dg": 9.25}
GUARD_INIT_S = {"sdar": 105.0, "llada": 80.0, "dg": 45.0}      # Gate 2S-1 measured mean item seconds; DG estimate

LABEL = "previously_examined_short_context_stress_test"
LABEL_LONG = ("previously_examined_short_context_stress_test (HumanEval n = 164 was run in Gates 0-2S-1; L < L*, "
              "below the serving dense-fallback crossover, where production serving falls back to dense FA4)")
MODELS = ("sdar", "llada", "dg")
N_ITEMS = 164

# ------------------------------------------------------------------------------------------------ frozen inputs
GATE2A1 = REPO / "results/gate2a1_longbenchv2_20261212"
GATE2A2 = REPO / "results/gate2a2_ruler_long_20261214"
GATE2S1 = REPO / "results/gate2s1_paper_sota_e2e_20261215"
GATE2S2 = REPO / "results/gate2s2_dg_fair_sota_20261216"
GATE2S1_PROTOCOL = GATE2S1 / "protocol/gate2s1_protocol.json"
GATE2S1_COHORTS = GATE2S1 / "cohorts/cohort_manifest.json"
GATE2S1_RENDERED = GATE2S1 / "private/cohorts"
GATE2S1_HE = GATE2S1 / "stage3_humaneval/attempt001"
GATE2S1_PANEL = {"sdar": GATE2S1_HE / "sdar_humaneval", "llada": GATE2S1_HE / "llada_humaneval"}
GATE2S1_PREFIX = {"sdar": 45, "llada": 62}                    # completed paired prefixes (indices 0..44 / 0..61)
GATE2S1_ORDER_SEED = 2026121501
DG_ARCHIVE_PROTOCOL = REPO / "results/gate1_bvsa_poc_20261128/study1d_freeze/attempt001/protocols/" \
                             "dg_humaneval_s50_exact_mass_2b.json"
DG_HE_GOLD = REPO / "results/current_tile_multimodel_20261103/attempt001/private/pools/diffusiongemma/humaneval/" \
                    "gold.json"
DG_G113_REF = REPO / "results/gate1_13_principled_alloc_fast_lse_20261208/stage3_full_verify/attempt001/" \
                     "dg_humaneval_50/geo_2_disc-fast"
DG_SEED_CONTEXT = "humaneval"
DG_CAP = 8192
DG_SEED = 42
SDAR_LLADA_CAP = 1024
DG_MODEL = Path("/home/exouser/.cache/huggingface/hub/models--google--diffusiongemma-26B-A4B-it/snapshots/"
                "f7f5b7f5fa82ffc52addd066915886d497f5517b")
DG_GLOBAL = (5, 11, 17, 23, 29)
DG_N_LAYERS = 30
DG_BLASST_FIT = REPO / "results/gate1_15_protocol_sota_audit_20261209/stage2_exposed_sanity/attempt001/" \
                       "dg_gw45k_b64_attempt003/blasst_calibration_dg_gw45k_b64.json"
DG_BLASST_ALPHA, DG_BLASST_BETA = 138.1981573272403, 8.361909812835835
G3 = REPO / "results/gate3_final_e2e_serving_20261212"
G3_SELECTOR_ADOPTION = G3 / "stage1_kernels/attempt001/selector_adoption.json"

FROZEN_FILES = ("experiments/gate1_11_kernels.py", "experiments/gate1_13_kernels.py", "experiments/gate3_kernels.py",
                "experiments/gate3_dg_consumer.py", "experiments/gate1_15_sota.py",
                "results/gate1_15_protocol_sota_audit_20261209/final_report/attempt001/sealed_cohort_inventory.json")
READ_ONLY = FROZEN_FILES + ("Global_Supervisor", "results/gate2a1_longbenchv2_20261212",
                            "results/gate2a2_ruler_long_20261214", "results/gate2s1_paper_sota_e2e_20261215",
                            "results/gate2s2_dg_fair_sota_20261216")
SEALED_MARKERS = ("ruler4k", "ruler_4k", "unseen_4k", "4k_unseen", "parents", "aime26", "aime_26", "gw90k_bfs_reserve",
                  "confirmation_reserve")

# ------------------------------------------------------------------------------------------------ arms (D-068 sec. 3)
GEO50, GEO35 = f"{PRIMAL}@50", f"{PRIMAL}@35"
DENSE_FULL, DENSE_PW = "dense_full_fix51994", "dense_piecewise"
SDAR_LLADA_ARMS = tuple(g2s1.STAGE3_ARMS)
assert len(SDAR_LLADA_ARMS) == 16
DG_INHOUSE = (DENSE_FULL, DENSE_PW, "allkept_fa4", "em:1@50", "em:2@50", GEO50, GEO35)
DG_SOTA9 = ("sota:sparse_d@paper_short", "sota:flashblock_sparsed@paper_short", "sota:flashblock@tau2",
            "sota:mage@paper_k512_d5", "sota:mage@nom50_d5", "sota:step_dllm@paper_short", "sota:risa@paper_def",
            "sota:risa@nom50", "sota:blasst@paper_cal50")
DG_ARMS17 = DG_INHOUSE + ("sota:allkept_exact",) + DG_SOTA9
assert len(DG_ARMS17) == 17 == len(set(DG_ARMS17))
DG_PIECEWISE16 = tuple(a for a in DG_ARMS17 if a != DENSE_FULL)
DG_SMOKE = (DENSE_FULL, "allkept_fa4", GEO50, "sota:flashblock@tau2", "sota:mage@paper_k512_d5", "sota:risa@nom50",
            "sota:blasst@paper_cal50")
PARITY_ARMS = ("native_dense", GEO50, "sota:allkept_exact")
ARMS = {"sdar": SDAR_LLADA_ARMS, "llada": SDAR_LLADA_ARMS, "dg": DG_ARMS17}
DENSE_REF = {"sdar": "native_dense", "llada": "native_dense", "dg": DENSE_FULL}
DG_CONTROLS = (DENSE_FULL, DENSE_PW, "allkept_fa4", "sota:allkept_exact")
SOTA_METHODS = ("sparse_d", "flashblock_sparsed", "flashblock", "mage", "step_dllm", "risa", "blasst")
FAMILY = dict(g2s1.FAMILY)
DG_PAPER_TAGS = ("paper_short", "tau2", "paper_k512_d5", "paper_def", "paper_cal50")
DG_MATCHED_TAGS = ("nom50_d5", "nom50")


def dg_setting_class(arm):
    base, tag = split_arm(arm)
    if arm in DG_CONTROLS:
        return "control"
    if not base.startswith("sota:"):
        return "in_house"
    return "paper_best" if tag in DG_PAPER_TAGS else "matched_budget"


def setting_class(model, arm):
    return dg_setting_class(arm) if model == "dg" else g2s1.setting_class(arm)


def dg_method_class(arm):
    """EffKV class of a DG arm: ``control`` (1.000), ``geo`` (FP8 K-scan discovery weight 0.25), ``em`` (BF16 K-scan
    0.50), ``sota`` (exact native K / V rows)."""
    base, _ = split_arm(arm)
    if arm in DG_CONTROLS:
        return "control"
    if base == PRIMAL:
        return "geo"
    if base in ("em:1", "em:2"):
        return "em"
    if base.startswith("sota:"):
        return "sota"
    raise KeyError(arm)


def method_class(model, arm):
    return dg_method_class(arm) if model == "dg" else g2s1.method_class(arm)


# ------------------------------------------------------------------------------------------------ BLASST (frozen)
def dg_blasst_constants():
    """Frozen Gate 1.15 DG exposed-dev Algorithm-2 fit (asserted equal to the handoff constants); zero calibration."""
    fit = read(DG_BLASST_FIT)["fit"]
    a, b = float(fit["alpha"]), float(fit["beta"])
    assert (a, b) == (DG_BLASST_ALPHA, DG_BLASST_BETA), (a, b)
    return dict(alpha=a, beta=b, c50=a * math.exp(b * 0.50), source=str(DG_BLASST_FIT.relative_to(REPO)),
                rule="c_s = alpha * exp(beta * s); effective lambda = min(1, c / L)",
                handoff_quoted_c50=9045.80,
                handoff_note="the handoff quotes c50 = 9045.80; alpha * exp(beta * 0.50) on the frozen fit = 9042.07 "
                             "(0.04 % arithmetic rounding in the handoff text); the frozen formula value is used")


def blasst_lambda(c, length):
    return min(1.0, c / float(length))


def sdar_llada_blasst():
    """``gate2s1_common.blasst_constants`` (Gate 2A-1 frozen fits), asserted equal to the frozen Gate 2S-1 protocol."""
    bl = g2s1.blasst_constants()
    ref = read(GATE2S1_PROTOCOL)["blasst"]
    out = {}
    for m in ("sdar", "llada"):
        for k in ("c95", "c90", "c70", "c50"):
            assert abs(bl[m][k] - ref[m][k]) <= 1e-9 * abs(ref[m][k]), (m, k, bl[m][k], ref[m][k])
        out[m] = {k: ref[m][k] for k in ("alpha", "beta", "c95", "c90", "c70", "c50", "source")}
    return out


# ------------------------------------------------------------------------------------------------ DG arm resolution
class DGArm:
    """Resolved Gate 2S-3 DiffusionGemma arm (the ``gate2s2_common.Arm`` interface consumed by the Gate 2S-2 live
    runner): ``kind`` in {dense, allkept, em, geo, sota}; ``mode`` FULL (``dense_full_fix51994`` only) / PIECEWISE."""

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
        elif base in ("em:1", "em:2") and tag == "50":
            self.kind, self.skip = "em", 0.50
        elif base == PRIMAL and tag in ("50", "35"):
            self.kind, self.skip = "geo", int(tag) / 100
        elif self.sota:
            self.kind = "sota"
            m = self.method
            if m not in SOTA_METHODS + ("allkept_exact",):
                raise KeyError(name)
            if m == "allkept_exact":
                if tag is not None:
                    raise KeyError(name)
            elif tag not in DG_PAPER_TAGS + DG_MATCHED_TAGS:
                raise KeyError(name)
            if tag and tag.endswith("_d5"):
                if m != "mage":
                    raise KeyError(name)
                self.dense_layers = (5,)
            if m == "blasst":
                if tag != "paper_cal50":
                    raise KeyError(name)
                self.blasst_c = float((blasst or dg_blasst_constants())["c50"])
                self.knob = 0.50
            elif tag in DG_MATCHED_TAGS:
                self.knob = 0.50
            if name not in DG_ARMS17:
                raise KeyError(f"Gate 2S-3 refuses DG arm {name}")
        else:
            raise KeyError(f"Gate 2S-3 refuses DG arm {name}")

    def budget_rule(self):
        """Optional-tile budget ``B(tiles, mandatory) = prefix_budget(T, mandatory, S)`` of an in-house arm."""
        from experiments.gate1_bvsa_selectors import prefix_budget
        if self.skip is not None:
            s = self.skip
            return lambda tiles, mand: prefix_budget(tiles, mand, s)
        return lambda tiles, mand: min(128, tiles - mand)

    def policy_spec(self):
        if self.kind == "allkept":
            return "allkept"
        if self.kind == "em":
            return "uniformx:1" if self.base == "em:1" else "uniformx:2"
        if self.kind == "geo":
            return PRIMAL
        return None

    def describe(self):
        d = dict(name=self.name, kind=self.kind, mode=self.mode, setting=dg_setting_class(self.name),
                 effkv_class=dg_method_class(self.name))
        if self.kind in ("em", "geo"):
            d.update(budget=f"prefix_budget(T, mandatory, {self.skip})", policy=self.policy_spec(),
                     refresh="r = 4 (calls 1, 5, 9, ...)",
                     consumer="Gate 3 ResidentPagedFA4" + (" + select_principled_fast" if self.kind == "geo" else ""))
            if self.kind == "em":
                d["quota"] = "ceil(1 x B) optional tiles" if self.base == "em:1" else "ceil(2 x B) optional tiles"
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
        ("sparse_d", "paper_short"): "SparseD(rho=0.50, block=32)",
        ("flashblock_sparsed", "paper_short"): "FlashBlockSparseD(rho=0.50, block=32)",
        ("flashblock", "tau2"): "gate2s2_common.flashblock_dg_class()(tau=2) (qblock = R shape fix)",
        ("mage", "paper_k512_d5"): "DensePrefixLayers(Mage(k_tokens=512), dense_layers=(5,))",
        ("mage", "nom50_d5"): "DensePrefixLayers(Mage(), dense_layers=(5,)) + k = B_50 * 64, "
                              "B_50 = prefix_budget(T, mandatory, 0.50)",
        ("step_dllm", "paper_short"): "StepDLLM(rho=0.50, delta=4, block=16, k_min=1)",
        ("risa", "paper_def"): "Risa(rho=0.5, block=256, cap_pages=512, cold_pages=128, page=16) (dense_below=512)",
        ("risa", "nom50"): "Risa(rho=0.5, block=256, cap_pages=4*B_50, cold_pages=B_50, page=16, dense_below=0)",
    }
    if (m, t) in table:
        return table[(m, t)]
    assert m == "blasst"
    return f"Blasst(c={arm.blasst_c:.6g}) (c = alpha * exp(beta * {arm.knob:.2f}))"


def make_method(arm):
    """The frozen ``gate1_15_sota`` method object of a DG HumanEval SOTA arm (constructors only; algorithms
    untouched; ``*_d5`` through the external ``gate2s2_common.DensePrefixLayers5``)."""
    from experiments import gate1_15_sota as S
    from experiments import gate2s2_common as g2s2
    m, t = arm.method, arm.tag
    if m == "allkept_exact":
        return S.AllKept()
    if m == "blasst":
        meth = S.Blasst(c=arm.blasst_c)
        meth.calibration = arm.blasst_c
        return meth
    if m in ("sparse_d", "flashblock_sparsed"):
        assert t == "paper_short"
        return (S.SparseD if m == "sparse_d" else S.FlashBlockSparseD)(rho=0.50, block=32)
    if m == "flashblock":
        assert t == "tau2"
        return g2s2.flashblock_dg_class()(tau=2)
    if m == "mage":
        inner = S.Mage(k_tokens=512) if t == "paper_k512_d5" else S.Mage()
        return g2s2.DensePrefixLayers5(inner)
    if m == "step_dllm":
        assert t == "paper_short"
        return S.StepDLLM(rho=0.50, delta=4, block=16, k_min=1)
    if m == "risa":
        if t == "paper_def":
            return S.Risa(rho=0.5, block=256, cap_pages=512, cold_pages=128)
        assert t == "nom50"
        return S.Risa(rho=0.5, block=256, cap_pages=None, cold_pages=None, dense_below=0)
    raise KeyError(arm.name)


def make_sota_route(arm, *, audit=True):
    """``gate2s1_common.CountedSotaRoute`` over the 5 GLOBAL layers (scale 1.0, ``layer0 = 5``, last layer 29), budget
    rule ``prefix_budget(T, mandatory, knob)`` (used by the budget-scaled ``@nom50*`` MAGE / RISA only)."""
    from experiments.gate1_bvsa_selectors import prefix_budget
    knob = arm.knob
    route = g2s1.CountedSotaRoute(make_method(arm), budget_fn=lambda tiles, mand: prefix_budget(tiles, mand, knob),
                                  scale=1.0, audit=audit, layers=DG_N_LAYERS)
    route.layer0 = DG_GLOBAL[0]
    return route


# ------------------------------------------------------------------------------------------------ EffKV (D-062)
def dg_effkv_parts(arm, acc):
    """Unified D-062 EffKV numerator / denominator over the 5 GLOBAL layers (dense BF16 K + V = 1.000)."""
    cls = dg_method_class(arm)
    if cls == "control":
        den = acc.get("eligible_rows") or acc.get("eligible_tiles") or 0.
        return den, den
    if cls in ("geo", "em"):
        return acc["kept_tiles"] + DISCOVERY_WEIGHT[cls] * acc["refresh_opt_tiles"], acc["eligible_tiles"]
    return 0.5 * acc["read_k_rows"] + 0.5 * acc["read_v_rows"], acc["eligible_rows"]


def effkv_parts(model, arm, acc):
    return dg_effkv_parts(arm, acc) if model == "dg" else g2s1.effkv_parts(arm, acc)


def effkv_per_call(model, arm, acc):
    num, den = effkv_parts(model, arm, acc)
    return num / den if den else None


def effkv_aggregate(model, arm, accs, N, C):
    num = den = 0.
    for a in accs:
        n_, d_ = effkv_parts(model, arm, a)
        num, den = num + n_, den + d_
    call = num / den if den else None
    return dict(effkv_per_call=call, effkv_per_canvas=None if call is None or not C else (N / C) * call,
                effkv_saving=None if call is None else 1 - call)


def dense_equivalent(model, arm, acc):
    """A request whose every eligible K / V row (SOTA: exact native rows) or KV64 tile (in-house) was read: the arm
    did dense work on that request (e.g. MAGE ``k = 512`` or RISA ``dense_below = 512`` on a short prompt)."""
    cls = method_class(model, arm)
    if cls == "control":
        return True
    if cls == "sota":
        e = acc.get("eligible_rows") or 0.
        return bool(e) and acc.get("read_k_rows", 0.) >= e and acc.get("read_v_rows", 0.) >= e
    return acc.get("kept_tiles", 0.) >= (acc.get("eligible_tiles") or 0.) > 0


# ------------------------------------------------------------------------------------------------ statistics
def bootstrap_mean(diffs, draws=10_000, seed=20261216):
    """Percentile bootstrap of the mean of item-level differences (x100 pp for 0/1 inputs)."""
    import numpy as np
    d = np.asarray(diffs, dtype=np.float64)
    n = d.size
    if n == 0:
        return dict(n=0, mean=None, ci95=[None, None])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(draws, n))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return dict(n=int(n), mean=100. * float(d.mean()), ci95=[100. * float(lo), 100. * float(hi)],
                p_two_sided_sign=float(min(1., 2 * min((means <= 0).mean(), (means >= 0).mean()))))


def did(sota, sota_ctrl, geo, geo_ctrl, draws=10_000, seed=20261216):
    """Consumer-matched difference-in-differences ``(SOTA - sota:allkept_exact) - (geo - allkept_fa4)`` on aligned
    0/1 item vectors (each method family against the all-kept control of its own consumer); item bootstrap CI."""
    vals = [int(bool(s)) - int(bool(sc)) - (int(bool(g)) - int(bool(gc)))
            for s, sc, g, gc in zip(sota, sota_ctrl, geo, geo_ctrl, strict=True)]
    out = bootstrap_mean(vals, draws=draws, seed=seed)
    out["definition"] = "(SOTA - sota:allkept_exact) - (geo - allkept_fa4), per item, mean x100 pp"
    return out


# ------------------------------------------------------------------------------------------------ guards
def read_only_clean():
    out = {}
    for p in READ_ONLY:
        out[p] = dict(diff=git("diff", "HEAD", "--stat", "--", p),
                      status=git("status", "--porcelain", "--untracked-files=no", "--", p))
    ok = all(not v["diff"] and not v["status"] for v in out.values())
    return dict(paths=out, unchanged=ok, gate2s1_tree=tree_snapshot(GATE2S1), gate2s2_tree=tree_snapshot(GATE2S2))


def assert_read_only():
    rec = read_only_clean()
    if not rec["unchanged"]:
        raise AssertionError(f"read-only Gate 2S-3 inputs changed: {rec['paths']}")
    return rec


def sealed_guard(*names):
    for name in names:
        low = str(name).lower()
        if any(m in low for m in SEALED_MARKERS):
            raise SystemExit(f"Gate 2S-3 refuses sealed reserve material: {name}")


def git_identity():
    return dict(git_commit=git("rev-parse", "HEAD"), branch=git("branch", "--show-current"),
                dirty_tracked=bool(git("status", "--porcelain", "--untracked-files=no")))


# ------------------------------------------------------------------------------------------------ lease clock
def lease_hours(lease=None):
    lease = Path(lease or LEASE)
    started = datetime.fromisoformat(read(lease / "lease.json")["started_utc"])
    return (datetime.now(timezone.utc) - started).total_seconds() / 3600


def checkpoint(stop_hours=WORKER_CUTOFF_HOURS, lease=None):
    lease = Path(lease or LEASE)
    if lease_hours(lease) >= min(stop_hours, WORKER_CUTOFF_HOURS) or (lease / "release_requested.json").exists() \
            or (STUDY / "release_requested.flag").exists():
        raise TimeoutError("Gate 2S-3 worker cutoff reached")


def bind_caches(prefix=""):
    for env, leaf in (("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                      ("CUDA_CACHE_PATH", "cuda"), ("HF_MODULES_CACHE", "hf_modules"), ("VLLM_CACHE_ROOT", "vllm")):
        os.environ[env] = str(PRIVATE_CACHE / (prefix + leaf))


def lease_env():
    """MPS client environment of the held lease (CUDA_VISIBLE_DEVICES cleared, offline HF, private caches)."""
    from scripts.gpu_reservation import environment
    os.environ.update(environment(LEASE), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    bind_caches()


# ------------------------------------------------------------------------------------------------ keys / io
def item_key(item_id):
    """Public per-item key: the Gate 2S-1 HumanEval key ``sha256("gate2s1:" + id)[:16]`` for ALL three models (the
    HumanEval problem id is the pairing key; SDAR / LLaDA keys equal the frozen Gate 2S-1 keys)."""
    return g2s1.item_key(item_id)


def arm_dir(arm):
    return g2s1.arm_dir(arm)


def write_private(path, value):
    path = Path(path)
    assert "private" in path.parts, path
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(value, f)
    os.replace(tmp, path)


def load_jsonl(path):
    path = Path(path)
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def json_digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def dg_request_seed(dg_id, seed=DG_SEED):
    """GraphWalks / Gate 0 request-seed law with ``GATE0_SEED_CONTEXT = "humaneval"`` (Gate 1.13 ``dg/humaneval/50``)."""
    d = hashlib.sha256(f"{seed}|{DG_SEED_CONTEXT}|{dg_id}".encode()).digest()
    return int.from_bytes(d[:4], "big") % (2 ** 31)
