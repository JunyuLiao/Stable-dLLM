"""Gate 2S-1 (D-064) shared configuration: Paper-Best Fair SOTA audit, real H100 same-FA4-backend E2E SOTA latency
and the EffKV / canvas consistency proof on SDAR-8B-Chat-b32 and LLaDA2.2-mini.

Contents:

* study paths, lease clock, cutoffs (target 6.5-8.5 GPU-h, worker soft cutoff 9.5 h, hard verified release < 10.5 h);
* the read-only guard: ``git diff`` of the frozen kernels / ``gate1_15_sota.py`` / ``Global_Supervisor`` / sealed
  inventory / both prior Gate 2A result trees, plus a file-tree snapshot of their untracked (private) parts;
* the sealed-reserve guard (RULER 4K seed 20261215, DG GW-45K parents, DG GW-90K BFS are never generated or opened);
* the ``@paper_best`` / ``@nom*`` / ``@cal*`` arm constructors (algorithms untouched, budgets via constructors /
  the budget rule only) and the external ``DensePrefixLayers(method, dense_layers=(0, 1))`` wrapper of a frozen
  ``gate1_15_sota.Method`` (MAGE Sec. 5: the first two layers stay exact);
* ``CountedSotaRoute``: a ``gate1_15_sota.SotaRoute`` subclass that additionally counts the eligible rows of every
  dense layer call on the host (no device sync), so the sparse-call-only native V-row keep fraction is exact;
* the frozen BLASST constants ``c_s = alpha * exp(beta * s)`` from Gate 2A-1's exposed-dev Algorithm-2 fits
  (``c_70`` long contexts, ``c_50`` HumanEval; zero new calibration);
* the unified D-062 EffKV accounting (re-exported from Gate 2A-2), the paired statistics, Pearson / Spearman, the
  same-FA4-backend step compositor and the privacy scanner.

Every Gate 2A-1 / 2A-2 helper that is not study-specific is re-exported, so the inherited Gate 2A-1 harness classes
can be re-pointed at this study by binding ``gate2a1_longbench_runner.c`` to this module.
"""
from __future__ import annotations

from datetime import datetime, timezone
import math
import os
from pathlib import Path
import re

from experiments import gate2a1_common as g21
from experiments import gate2a2_common as g22
from experiments.gate2a1_common import (  # noqa: F401  (re-exported for the inherited Gate 2A-1 harness)
    BINARY_SUFFIX, CREDENTIALS, FROZEN_SHA, G3, G3_FAST_LSE_ADOPTION, G3_SELECTOR_ADOPTION, G115, GPU_UUID,
    LLADA_DIR, LOCK_MHZ, MAX_NEW, PIN_OVERLAY, PIN_PYTHON, PRIMAL, SDAR_DIR, SEALED_INVENTORY, arm_dir,
    assert_frozen_sha, git, git_identity, holm, id_commitment, private_dir, read, sha, sha_text, split_arm, utc, write)
from experiments.gate2a2_common import (  # noqa: F401
    DISCOVERY_WEIGHT, equal_task_average, pareto_undominated, sample_score, stratified_bootstrap, tree_snapshot)

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "results/gate2s1_paper_sota_e2e_20261215"
LEASE = STUDY / "reservation/attempt001"
PRIVATE = STUDY / "private"
PRIVATE_CACHE = STUDY / "private_cache"
PROTOCOL_DIR = STUDY / "protocol"
PROTOCOL = PROTOCOL_DIR / "gate2s1_protocol.json"
COHORTS = STUDY / "cohorts"
RENDERED = PRIVATE / "cohorts"
S0 = STUDY / "stage0"
S1 = STUDY / "stage1_ruler/attempt001"
S2 = STUDY / "stage2_longbenchv2/attempt001"
S3 = STUDY / "stage3_humaneval/attempt001"
S4 = STUDY / "stage4_e2e/attempt001"
FINAL = STUDY / "final_report/attempt001"
QUEUE = STUDY / "queue"
TARGET_HOURS = (6.5, 8.5)
WORKER_CUTOFF_HOURS = 9.5
HARD_CAP_HOURS = 10.5
SEED = 42                                   # inherited harness name (request seed; greedy, temperature 0)
BLOCK = 32
MODELS = ("sdar", "llada")
LAYERS = {"sdar": 36, "llada": 20}

# ------------------------------------------------------------------------------------------------ frozen inputs
GATE2A1 = g22.GATE2A1
GATE2A1_PROTOCOL = g22.GATE2A1_PROTOCOL
GATE2A1_COHORTS = GATE2A1 / "cohorts/cohort_manifest.json"
GATE2A1_SOTA_CAL = g22.GATE2A1_SOTA_CAL
GATE2A1_SDAR = GATE2A1 / "stage1_sdar/attempt001"
GATE2A1_SEEN395 = GATE2A1 / "stage2_llada/attempt001/seen395"
GATE2A2 = g22.STUDY
GATE2A2_PROTOCOL = g22.PROTOCOL
GATE2A2_STAGE = {"sdar_ruler32k": g22.S1, "llada_ruler32k": g22.S2, "llada_ruler128k": g22.S3}
GATE2A2_MAPS = {"sdar_ruler32k": g22.REAL_MAPS / "sdar_32k", "llada_ruler32k": g22.REAL_MAPS / "llada_32k",
                "llada_ruler128k": g22.REAL_MAPS / "llada_128k"}
GATE2A1_MAPS = {"sdar": GATE2A1 / "private/real_maps/sdar", "llada": GATE2A1 / "private/real_maps/llada"}
G114_HUMANEVAL = REPO / "results/gate1_14_model3_sdar_onboard_20261209/private/rendered/humaneval.json"
G114_AUDIT = REPO / "results/gate1_14_model3_sdar_onboard_20261209/stage2_dense_sanity/attempt001/" \
                    "prompt_length_audit.json"
LLADA_HUMANEVAL = REPO / "results/multi_model_value_20261030/attempt001/private/data/llada22/humaneval.json"
G3_CROSSOVER = G3 / "stage1_kernels/attempt001/crossover.json"

READ_ONLY = g21.READ_ONLY + ("results/gate2a1_longbenchv2_20261212", "results/gate2a2_ruler_long_20261214")
# Sealed Gate 2 reserves: refused by every Gate 2S-1 entry point (RULER 4K seed 20261215 belongs to Gate 2B; the DG
# GraphWalks reserves to Gate 2S-2). RULER 32K / 128K seed 20261215 were unblinded by Gate 2A-2 and are reused here.
SEALED_MARKERS = ("ruler4k_unseen", "ruler4k_20261215", "unseen_ruler4k", "ruler_4k", "parents", "gw90k", "gw-90k",
                  "graphwalks90k", "90k_bfs", "gw45k_parents", "gw45k", "graphwalks", "aime26")

# ------------------------------------------------------------------------------------------------ panels
RULER_PANELS = ("sdar_ruler32k", "llada_ruler32k", "llada_ruler128k")
PANEL_MODEL = {"sdar_ruler32k": "sdar", "llada_ruler32k": "llada", "llada_ruler128k": "llada",
               "sdar_lbv2": "sdar", "llada_lbv2_strat100": "llada", "sdar_humaneval": "sdar",
               "llada_humaneval": "llada"}
PANEL_LABEL = {"sdar_ruler32k": "unseen", "llada_ruler32k": "unseen", "llada_ruler128k": "unseen",
               "sdar_lbv2": "unseen", "llada_lbv2_strat100": "previously_examined_stratified_100",
               "sdar_humaneval": "previously_examined_short_context_stress_test",
               "llada_humaneval": "previously_examined_short_context_stress_test"}
PLANNED = {"sdar_ruler32k": 130, "llada_ruler32k": 130, "llada_ruler128k": 65, "sdar_lbv2": 116,
           "llada_lbv2_strat100": 100, "sdar_humaneval": 164, "llada_humaneval": 164}
HUMANEVAL_CAP = 1024
HUMANEVAL_ORDER_SEED = 2026121501

# ------------------------------------------------------------------------------------------------ arms (D-064)
GEO = PRIMAL
GEO90, GEO95 = f"{PRIMAL}@90", f"{PRIMAL}@95"
INHOUSE_LONG = ("native_dense", "allkept_fa4", "em:1", "em:2", GEO90, GEO95)
NOMINAL = tuple(f"sota:{m}@{'cal95' if m == 'blasst' else 'nom95'}" for m in
                ("sparse_d", "flashblock_sparsed", "mage", "step_dllm", "risa", "blasst"))
NOMINAL90 = tuple(f"sota:{m}@{'cal90' if m == 'blasst' else 'nom90'}" for m in
                  ("sparse_d", "flashblock_sparsed", "mage", "step_dllm", "risa", "blasst"))
GATE2A2_PAPER = ("sota:mage@paper_k512", "sota:risa@paper_def")
PAPER_LONG7 = ("sota:mage@paper_k1024_d2", "sota:mage@paper_k512_d2", "sota:sparse_d@paper_r30",
               "sota:flashblock_sparsed@paper_r30", "sota:flashblock@tau2", "sota:step_dllm@paper_d4",
               "sota:blasst@paper_cal70")
PAPER_LONG8 = PAPER_LONG7 + ("sota:risa@paper_def",)
GATE2A2_ARMS = g22.ARMS                                                     # the 21 read-only Gate 2A-2 arms
STAGE1_ARMS = PAPER_LONG7
STAGE2_SDAR_ARMS = PAPER_LONG8 + ("sota:mage@nom95", "sota:risa@nom95", "sota:step_dllm@nom95")
STAGE2_LLADA_ARMS = ("sota:allkept_exact",) + PAPER_LONG8 + NOMINAL
INHOUSE_HE = ("native_dense", "allkept_fa4", "em:1@50", "em:2@50", f"{PRIMAL}@50", f"{PRIMAL}@35")
PAPER_SHORT9 = ("sota:sparse_d@paper_short", "sota:flashblock_sparsed@paper_short", "sota:flashblock@tau2",
                "sota:mage@paper_k512_d2", "sota:mage@nom50_d2", "sota:step_dllm@paper_short", "sota:risa@paper_def",
                "sota:risa@nom50", "sota:blasst@paper_cal50")
STAGE3_ARMS = INHOUSE_HE + ("sota:allkept_exact",) + PAPER_SHORT9
STAGE_ARMS = {"sdar_ruler32k": STAGE1_ARMS, "llada_ruler32k": STAGE1_ARMS, "llada_ruler128k": STAGE1_ARMS,
              "sdar_lbv2": STAGE2_SDAR_ARMS, "llada_lbv2_strat100": STAGE2_LLADA_ARMS,
              "sdar_humaneval": STAGE3_ARMS, "llada_humaneval": STAGE3_ARMS}
CONTROLS = ("native_dense", "allkept_fa4", "sota:allkept_exact")
SOTA_METHODS = ("sparse_d", "flashblock_sparsed", "flashblock", "mage", "step_dllm", "risa", "blasst")
# The 6 external SOTA families of D-064 (FlashBlock pure + FlashBlock + SparseD form one family).
FAMILY = {"sparse_d": "SparseD", "flashblock_sparsed": "FlashBlock", "flashblock": "FlashBlock", "mage": "MAGE",
          "step_dllm": "Step-dLLM", "risa": "RISA", "blasst": "BLASST"}
PAPER_TAGS = ("paper_k1024_d2", "paper_k512_d2", "paper_k512", "paper_r30", "paper_short", "tau2", "paper_d4",
              "paper_def", "paper_cal70", "paper_cal50")


def setting_class(arm):
    """``matched_budget`` (``@nom*`` / ``@cal95|90`` / ``@nom50*``), ``paper_best`` or ``control`` / ``in_house``."""
    base, tag = split_arm(arm)
    if arm in CONTROLS or base in CONTROLS:
        return "control"
    if not base.startswith("sota:"):
        return "in_house"
    return "paper_best" if tag in PAPER_TAGS else "matched_budget"


# ------------------------------------------------------------------------------------------------ BLASST c (frozen)
def blasst_constants():
    """``c_s = alpha * exp(beta * s)`` on Gate 2A-1's frozen full-precision exposed-dev Algorithm-2 fits; ``c_95`` is
    asserted equal to the frozen Gate 2A-1 value (zero new calibration)."""
    base = g22.blasst_constants()
    out = {}
    for m, b in base.items():
        a, be = b["alpha"], b["beta"]
        out[m] = dict(b, c70=a * math.exp(be * 0.70), c50=a * math.exp(be * 0.50))
    return out


HANDOFF_FIT = {"sdar": (0.1505060694419818, 11.91909599258339), "llada": (0.04689190385842872, 12.477059418160529)}


# ------------------------------------------------------------------------------------------------ arm resolution
class Arm:
    """Resolved Gate 2S-1 arm.

    * in-house: ``native_dense``, ``allkept_fa4``, ``em:1|em:2[@NN]``, ``geo:2:disc=fast@NN`` (budget skip NN / 100);
    * ``sota:<method>@<tag>``: ``nom95|nom90|nom50*`` budget knob, ``cal95|cal90|paper_cal70|paper_cal50`` BLASST,
      ``paper_*`` / ``tau2`` constructor settings (``*_d2``: ``DensePrefixLayers(dense_layers=(0, 1))``).
    """

    def __init__(self, name, model, blasst=None):
        base, tag = split_arm(name)
        self.name, self.base, self.tag, self.model = name, base, tag, model
        self.sota = base.startswith("sota:")
        self.method = base[5:] if self.sota else None
        self.skip, self.knob, self.blasst_c = 0.95, 0.95, None
        self.ctor = None                             # (description, kwargs) of a paper-best constructor
        self.dense_layers = ()
        if not self.sota:
            if base == PRIMAL:
                self.skip = int(tag) / 100
            elif base in ("em:1", "em:2"):
                self.skip = int(tag) / 100 if tag else 0.95
            elif base not in ("native_dense", "allkept_fa4") or tag:
                raise KeyError(f"Gate 2S-1 refuses arm {name}")
            return
        m = self.method
        if m not in SOTA_METHODS + ("allkept_exact",):
            raise KeyError(name)
        if m == "allkept_exact":
            assert tag is None, name
            return
        if tag and tag.endswith("_d2"):
            assert m == "mage", name
            self.dense_layers = (0, 1)
        if m == "blasst":
            key = {"cal95": "c95", "cal90": "c90", "paper_cal70": "c70", "paper_cal50": "c50"}[tag]
            bl = blasst or blasst_constants()
            self.blasst_c = float(bl[model][key])
            self.knob = {"c95": 0.95, "c90": 0.90, "c70": 0.70, "c50": 0.50}[key]
        elif tag in ("nom95", "nom90", "nom50", "nom50_d2"):
            self.knob = int(tag[3:5]) / 100
        elif tag in PAPER_TAGS:
            pass
        else:
            raise KeyError(name)

    def describe(self):
        d = dict(name=self.name, base=self.base, budget_skip=self.skip, setting=setting_class(self.name),
                 effkv_class=method_class(self.name))
        if self.sota:
            meth = make_method(self)
            d.update(method=self.method, family=FAMILY.get(self.method, "control"), knob=self.knob,
                     blasst_c=self.blasst_c, dense_layers=list(self.dense_layers), constructor=constructor_text(self),
                     params=meth.describe(),
                     consumer="exact FP32 softmax over the method's read set (gate1_15_sota; algorithmic emulation, "
                              "not a kernel-speed claim)")
        elif self.base == PRIMAL:
            d.update(method="Primal R1-Geo(B) + fast_lse (frozen Gate 3 kernels: gate3_kernels.fast_lse + "
                            "select_principled_fast)", refresh="r = 4 (Yuhan V31 cadence)")
        return d


def constructor_text(arm):
    m, t = arm.method, arm.tag
    table = {
        ("sparse_d", "paper_r30"): "SparseD(rho=0.30, block=128)",
        ("sparse_d", "paper_short"): "SparseD(rho=0.50, block=32)",
        ("flashblock_sparsed", "paper_r30"): "FlashBlockSparseD(rho=0.30, block=128)",
        ("flashblock_sparsed", "paper_short"): "FlashBlockSparseD(rho=0.50, block=32)",
        ("flashblock", "tau2"): "FlashBlock(tau=2)",
        ("mage", "paper_k1024_d2"): "DensePrefixLayers(Mage(k_tokens=1024), dense_layers=(0, 1))",
        ("mage", "paper_k512_d2"): "DensePrefixLayers(Mage(k_tokens=512), dense_layers=(0, 1))",
        ("mage", "paper_k512"): "Mage(k_tokens=512)",
        ("mage", "nom50_d2"): "DensePrefixLayers(Mage(), dense_layers=(0, 1)) + prefix_budget(T, 1, 0.50)",
        ("step_dllm", "paper_d4"): "StepDLLM(rho=0.90, delta=4, block=16, k_min=1)",
        ("step_dllm", "paper_short"): "StepDLLM(rho=0.50, delta=4, block=16, k_min=1)",
        ("risa", "paper_def"): "Risa(rho=Gate 1.15 rho, block=32, cap_pages=512, cold_pages=128) (dense_below=512)",
        ("risa", "nom50"): "Risa(rho=Gate 1.15 rho, block=32, cap_pages=4*B_50, cold_pages=B_50, dense_below=0)",
        ("allkept_exact", None): "AllKept()",
    }
    if (m, t) in table:
        return table[(m, t)]
    if m == "blasst":
        return f"Blasst(c={arm.blasst_c:.6g}) (c = alpha * exp(beta * {arm.knob:.2f}))"
    return f"gate1_15_sota.build('{m}', skip={arm.knob}) + prefix_budget(T, 1, {arm.knob})"


def make_method(arm):
    """The frozen ``gate1_15_sota`` method object of a SOTA arm (constructors only; algorithms untouched)."""
    from experiments import gate1_15_sota as S
    m, t = arm.method, arm.tag
    if m == "allkept_exact":
        return S.AllKept()
    if m == "blasst":
        meth = S.Blasst(c=arm.blasst_c)
        meth.calibration = arm.blasst_c
        return meth
    if m in ("sparse_d", "flashblock_sparsed") and t in ("paper_r30", "paper_short"):
        cls = S.SparseD if m == "sparse_d" else S.FlashBlockSparseD
        return cls(rho=0.30, block=128) if t == "paper_r30" else cls(rho=0.50, block=32)
    if m == "flashblock":
        assert t == "tau2"
        return S.FlashBlock(tau=2)
    if m == "mage":
        if t == "paper_k1024_d2":
            return DensePrefixLayers(S.Mage(k_tokens=1024), dense_layers=(0, 1))
        if t == "paper_k512_d2":
            return DensePrefixLayers(S.Mage(k_tokens=512), dense_layers=(0, 1))
        if t == "paper_k512":
            return S.Mage(k_tokens=512)
        if t == "nom50_d2":
            return DensePrefixLayers(S.Mage(), dense_layers=(0, 1))
    if m == "step_dllm" and t in ("paper_d4", "paper_short"):
        return S.StepDLLM(rho=0.90 if t == "paper_d4" else 0.50, delta=4, block=16, k_min=1)
    if m == "risa" and t in ("paper_def", "nom50"):
        ref = S.build("risa", model=arm.model, skip=arm.knob, block=BLOCK, steps_nominal=32)
        if t == "paper_def":
            return S.Risa(rho=ref.rho, block=BLOCK, cap_pages=512, cold_pages=128)
        return S.Risa(rho=ref.rho, block=BLOCK, cap_pages=None, cold_pages=None, dense_below=0)
    return S.build(m, model=arm.model, skip=arm.knob, block=BLOCK, steps_nominal=32)


def make_sota_route(arm, scale, *, audit=True):
    """``CountedSotaRoute`` of one SOTA arm (the budget rule ``prefix_budget(T, 1, knob)`` is used only by the
    budget-scaled constructors: ``@nom*`` MAGE / RISA; every other method ignores ``budget_tiles``)."""
    from experiments.gate1_bvsa_selectors import prefix_budget
    knob = arm.knob
    return CountedSotaRoute(make_method(arm), budget_fn=lambda tiles, mand: prefix_budget(tiles, mand, knob),
                            scale=scale, audit=audit, layers=LAYERS[arm.model])


# ------------------------------------------------------------------------------------------------ wrapper / route
class DensePrefixLayers:
    """External wrapper of a frozen ``gate1_15_sota.Method``: layers in ``dense_layers`` always run exact dense
    attention (``dense_result(ctx, "dense_layer")``: read masks ``None`` -> ``Stats`` counts every K / V row of those
    layer calls, i.e. EffKV 1.000 for layers 0..1, and increments ``dense_layer_calls``); every other layer is the
    wrapped method unchanged (MAGE paper Sec. 5: the first two layers are kept exact)."""

    def __init__(self, inner, dense_layers=(0, 1)):
        self.inner = inner
        self.dense_layers = tuple(int(x) for x in dense_layers)
        self.name = inner.name

    @property
    def qblock(self):
        return getattr(self.inner, "qblock", 128)

    def new_request(self, prompt_len=None):
        self.prompt_len = prompt_len
        self.inner.new_request(prompt_len=prompt_len)

    def new_canvas(self, start, end):
        self.inner.new_canvas(start, end)

    def describe(self):
        return dict(self.inner.describe(), dense_layers=list(self.dense_layers),
                    dense_layers_rule="layers 0..1 exact dense attention at every denoising call (MAGE Sec. 5); "
                                      "external wrapper, gate1_15_sota untouched")

    def call(self, ctx):
        from experiments import gate1_15_sota as S
        if ctx.layer in self.dense_layers:
            return S.dense_result(ctx, "dense_layer")
        return self.inner.call(ctx)


def _route_base():
    from experiments import gate1_15_sota as S
    return S.SotaRoute


def _counted_cls():
    S_route = _route_base()

    class CountedSotaRoute(S_route):
        """``gate1_15_sota.SotaRoute`` + exact host-side row counts of every dense layer call (``Stats`` already
        counts their reads; the subclass records how many eligible rows / optional rows those calls had, so the
        sparse-call-only native V-row keep fraction ``(read_v - dense_rows) / (eligible - dense_rows)`` is exact)."""

        def __init__(self, method, *, budget_fn, scale, layer0=0, audit=True, unit_rows=128, layers=None):
            super().__init__(method, budget_fn=budget_fn, scale=scale, layer0=layer0, audit=audit,
                             unit_rows=unit_rows)
            self.n_layers = layers
            self.dense_rows = self.dense_opt_rows = 0.
            self.dense_calls_last_layer = self.calls_last_layer = 0

        def new_request(self, prompt_len=None):
            super().new_request(prompt_len=prompt_len)
            self.dense_rows = self.dense_opt_rows = 0.
            self.dense_calls_last_layer = self.calls_last_layer = 0

        def __call__(self, layer, q, k, v):
            before = self.stats.dense_layer_calls if self.stats is not None else 0
            out = super().__call__(layer, q, k, v)
            if self.audit:
                dense = self.stats.dense_layer_calls > before
                if dense:
                    H, R = q.shape[:2]
                    units = H * (-(-R // self.unit_rows))
                    self.dense_rows += units * k.shape[1]
                    self.dense_opt_rows += units * self.start
                if self.n_layers is not None and layer == self.n_layers - 1:
                    self.calls_last_layer += 1
                    self.dense_calls_last_layer += int(dense)
            return out

        def summary(self):
            s = super().summary()
            s.update(dense_call_eligible_rows=self.dense_rows, dense_call_eligible_optional_rows=self.dense_opt_rows,
                     last_layer_calls=self.calls_last_layer, last_layer_dense_calls=self.dense_calls_last_layer)
            return s
    return CountedSotaRoute


_COUNTED = []


def CountedSotaRoute(*a, **kw):          # noqa: N802  (factory with the class name; torch imported lazily)
    if not _COUNTED:
        _COUNTED.append(_counted_cls())
    return _COUNTED[0](*a, **kw)


def sota_accounting(route):
    """Public accounting of a ``CountedSotaRoute`` (Gate 2A-2 field names + exact dense-call row counts)."""
    s = route.summary()
    return dict(eligible_tiles=s.get("eligible_tiles", 0.), kept_tiles=s.get("touched_tiles", 0.),
                optional_tiles=s.get("eligible_optional_tiles", 0.),
                kept_optional_tiles=s.get("touched_optional_tiles", 0.), denoise_layer_calls=s.get("layer_calls", 0),
                refresh_layer_calls=s.get("layer_calls", 0), held_layer_calls=0,
                dense_layer_calls=s.get("dense_layer_calls", 0), pv_tiles=s.get("pv_tiles", 0.),
                eligible_rows=s.get("eligible_rows", 0.), eligible_optional_rows=s.get("eligible_optional_rows", 0.),
                read_k_rows=s.get("read_k_rows", 0.), read_v_rows=s.get("read_v_rows", 0.),
                read_optional_v_rows=s.get("read_optional_v_rows", 0.),
                dense_call_eligible_rows=s.get("dense_call_eligible_rows", 0.),
                dense_call_eligible_optional_rows=s.get("dense_call_eligible_optional_rows", 0.),
                last_layer_calls=s.get("last_layer_calls", 0), last_layer_dense_calls=s.get("last_layer_dense_calls", 0),
                nonfinite_layer_calls=s.get("nonfinite_layer_calls", 0))


# ------------------------------------------------------------------------------------------------ records
PANEL_OUT = {"sdar_ruler32k": S1 / "sdar_ruler32k", "llada_ruler32k": S1 / "llada_ruler32k",
             "llada_ruler128k": S1 / "llada_ruler128k", "sdar_lbv2": S2 / "sdar_lbv2",
             "llada_lbv2_strat100": S2 / "llada_lbv2_strat100", "sdar_humaneval": S3 / "sdar_humaneval",
             "llada_humaneval": S3 / "llada_humaneval"}


def reference_paths(panel, arm):
    """Frozen prior-gate records of an arm on a panel (read-only)."""
    d = arm_dir(arm)
    if panel in RULER_PANELS:
        return [GATE2A2_STAGE[panel] / d / "records.jsonl"]
    if panel == "sdar_lbv2":
        return [GATE2A1_SDAR / d / "records.jsonl"]
    if panel == "llada_lbv2_strat100":
        return [GATE2A1_SEEN395 / d / "records.jsonl", GATE2A2 / "stage0_lbv2_complete/attempt001" / d / "records.jsonl"]
    return []


def load_jsonl(paths, keys=None):
    import json
    out = {}
    for p in paths:
        p = Path(p)
        if p.exists():
            for line in p.read_text().splitlines():
                r = json.loads(line)
                if keys is None or r["item_key"] in keys:
                    out[r["item_key"]] = r
    return out


def panel_records(panel, arm, keys=None, *, prefer_own=True):
    """{item key: record} of an arm on a panel: this study's records when the arm is one of the panel's Gate 2S-1
    arms (``prefer_own``), else the frozen prior-gate records (merged tables)."""
    own = PANEL_OUT[panel] / arm_dir(arm) / "records.jsonl"
    if prefer_own and arm in STAGE_ARMS.get(panel, ()) and own.exists():
        return load_jsonl([own], keys)
    return load_jsonl(reference_paths(panel, arm), keys)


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


def effkv_parts(arm, acc):
    """Unified D-062 EffKV numerator / denominator (identical to Gate 2A-2 ``effkv_parts``)."""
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
    return None if effkv_call is None or not C else (N / C) * effkv_call


def effkv_aggregate(arm, accs, N, C):
    num = den = 0.
    for a in accs:
        n_, d_ = effkv_parts(arm, a)
        num, den = num + n_, den + d_
    call = num / den if den else None
    return dict(effkv_per_call=call, effkv_per_canvas=effkv_per_canvas(call, N, C),
                effkv_saving=None if call is None else 1 - call)


def schedule_of(arm, accs, N, C, layers, *, exact=True):
    """Same-FA4-backend schedule of a SOTA arm from its native accounting (cohort sums):

    * ``f_layer_dense`` = dense layer calls / layer calls;
    * ``f_call_dense`` = share of denoising calls whose every layer is dense (``f_layer`` with the
      ``dense_layers=(0, 1)`` share removed for ``*_d2``; equal to ``f_layer`` otherwise);
    * ``p_sparse_v`` / ``p_sparse_opt`` = native V-row keep fraction of the sparse (non-dense) layer calls over all /
      optional (prefix) rows, exact from ``dense_call_eligible_rows`` when recorded, else the Gate 2A-2 approximation
      ``dense rows = f_layer x eligible rows`` (exact up to the < 0.5 % canvas-length drift; flagged).
    """
    lc = sum(a.get("denoise_layer_calls", 0) for a in accs)
    dl = sum(a.get("dense_layer_calls", 0) for a in accs)
    rows = all("eligible_rows" in a for a in accs)
    if rows:
        er = sum(a["eligible_rows"] for a in accs)
        eo = sum(a["eligible_optional_rows"] for a in accs)
        rv = sum(a["read_v_rows"] for a in accs)
        ro = sum(a["read_optional_v_rows"] for a in accs)
    else:                     # Gate 2A-1 SOTA records: KV64-tile counts only (PV tiles = V reads; upper bound)
        er = sum(a["eligible_tiles"] for a in accs)
        eo = sum(a["optional_tiles"] for a in accs)
        rv = sum(a.get("pv_tiles", a["kept_tiles"]) for a in accs)
        ro = sum(a.get("kept_optional_tiles", 0.) for a in accs)
    f_layer = dl / max(lc, 1)
    have = rows and exact and all("dense_call_eligible_rows" in a for a in accs)
    if have:
        dr = sum(a["dense_call_eligible_rows"] for a in accs)
        do = sum(a["dense_call_eligible_optional_rows"] for a in accs)
    else:
        dr, do = f_layer * er, f_layer * eo
    p_v = (rv - dr) / (er - dr) if er - dr > 0 else 1.0
    p_o = (ro - do) / (eo - do) if eo - do > 0 else 1.0
    base, tag = split_arm(arm)
    d2 = bool(tag and tag.endswith("_d2"))
    share = 2 / layers if d2 else 0.
    f_formula = (f_layer - share) / (1 - share) if d2 else f_layer
    ll = sum(a.get("last_layer_calls", 0) for a in accs)
    f_call = sum(a.get("last_layer_dense_calls", 0) for a in accs) / ll if ll and have else f_formula
    return dict(f_layer_dense=f_layer, f_call_dense=max(0., min(1., f_call)), f_call_dense_formula=f_formula,
                f_call_source="measured (last-layer dense calls / last-layer calls)" if ll and have else
                "formula (f_layer minus the 2/L dense-prefix share)",
                p_sparse_v=max(0., min(1., p_v)), p_sparse_opt=max(0., min(1., p_o)),
                dense_prefix_layers=2 if d2 else 0,
                mode="blasst" if base == "sota:blasst" else ("mixed_d2" if d2 else "sparse"),
                N_over_C=N / max(C, 1), exact_dense_rows=have,
                granularity="native rows" if rows else "KV64 tiles (no native rows recorded; upper bound)")


# ------------------------------------------------------------------------------------------------ statistics
def pearson(x, y):
    import numpy as np
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.size < 3 or x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def ranks(x):
    """Average ranks (ties share the mean rank), 1-based."""
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    return pearson(ranks(list(x)), ranks(list(y)))


def correlation(x, y):
    r = pearson(x, y)
    return dict(n=len(x), pearson_r=r, r2=None if r is None else r * r, spearman_rho=spearman(x, y))


def paired_binary(a, b, draws=10_000, seed=20261215, margin=None):
    """Item-paired bootstrap of ``mean(a) - mean(b)`` (x100 pp) over aligned 0/1 vectors + exact McNemar."""
    a, b = [int(bool(x)) for x in a], [int(bool(x)) for x in b]
    out = g21.paired_bootstrap(a, b, draws=draws, seed=seed, margin=margin)
    out["mcnemar"] = g21.mcnemar_exact([bool(x) for x in a], [bool(x) for x in b])
    return out


# ------------------------------------------------------------------------------------------------ E2E compositor
def compose_sota_step(step_dense_ms, step_sparse_ms, f_call_dense, *, fallback=True):
    """Same-FA4-backend amortized step of a SOTA arm: dense / anchor / seed calls at the SplitDenseFused step,
    sparse calls at the arm's FoldedSparse (or mixed / BLASST) step; ZERO selection / pooling / metadata / merge
    overhead. ``fallback``: a sparse step slower than dense is charged the dense step (generous lower bound)."""
    sp = min(step_sparse_ms, step_dense_ms) if fallback else step_sparse_ms
    return f_call_dense * step_dense_ms + (1 - f_call_dense) * sp


def compose_inhouse_step(held_ms, refresh_ms, commit_ms, f, nc):
    """Gate 3 amortized step: ``(1 - f) held + f refresh + FP8 commit / (N / C)``."""
    return (1 - f) * held_ms + f * refresh_ms + (commit_ms / nc if commit_ms else 0.)


def canvas_ms(step_ms, nc):
    return nc * step_ms


def kept_tiles(p_opt, m0):
    """Balanced KV64 optional tiles per unit at a native optional-row keep fraction (rounded; 0 allowed)."""
    return int(max(0, min(m0, round(p_opt * m0))))


# ------------------------------------------------------------------------------------------------ read-only guard
def read_only_clean():
    """``git diff HEAD`` / ``git status`` (tracked) of every frozen read-only path plus file-tree snapshots of both
    prior Gate 2A result directories (their private shards / maps are untracked)."""
    out = {}
    for p in READ_ONLY:
        out[p] = dict(diff=git("diff", "HEAD", "--stat", "--", p),
                      status=git("status", "--porcelain", "--untracked-files=no", "--", p))
    ok = all(not v["diff"] and not v["status"] for v in out.values())
    return dict(paths=out, unchanged=ok, gate2a1_tree=tree_snapshot(GATE2A1), gate2a2_tree=tree_snapshot(GATE2A2))


def assert_read_only():
    rec = read_only_clean()
    if not rec["unchanged"]:
        raise AssertionError(f"read-only Gate 2S-1 inputs changed: {rec}")
    return rec


def sealed_guard(*names):
    for name in names:
        low = str(name).lower()
        if any(m in low for m in SEALED_MARKERS):
            raise SystemExit(f"Gate 2S-1 refuses sealed Gate 2 material: {name}")


# ------------------------------------------------------------------------------------------------ lease clock
def lease_hours(lease=None):
    lease = Path(lease or LEASE)
    started = datetime.fromisoformat(read(lease / "lease.json")["started_utc"])
    return (datetime.now(timezone.utc) - started).total_seconds() / 3600


def checkpoint(stop_hours=WORKER_CUTOFF_HOURS, lease=None):
    lease = Path(lease or LEASE)
    if lease_hours(lease) >= min(stop_hours, WORKER_CUTOFF_HOURS) or (lease / "release_requested.json").exists():
        raise TimeoutError("Gate 2S-1 worker cutoff reached")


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


# ------------------------------------------------------------------------------------------------ privacy
FORBIDDEN_KEYS = g22.FORBIDDEN_KEYS + ("problem", "test", "entry_point", "canonical_solution", "code", "test_result")
FORBIDDEN_KEY_RE = re.compile(r'"(' + "|".join(re.escape(k) for k in FORBIDDEN_KEYS) + r')"\s*:')
RAW_FIELD_RE = g21.RAW_FIELD_RE
PRIVATE_PARTS = g21.PRIVATE_PARTS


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
    """Public per-item key of a Gate 2S-1 HumanEval item (RULER / LongBench-v2 items keep the Gate 2A-2 / 2A-1 keys so
    every merged table is paired by key)."""
    return sha_text("gate2s1:" + str(item_id))[:16]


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
