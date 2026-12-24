"""Gate 2A-1 (D-060) item-major shared-prefill LongBench-v2 runner for SDAR-8B-Chat-b32 and LLaDA2.2-mini.

Every prompt is prefilled ONCE in BF16 (the read-only committed prefix ``[0, floor(P / 32) * 32)``) and every arm then
decodes it back-to-back from that shared prefix in the same process, so all arms of an item are paired on the
identical K/V bytes (``gputest`` proves shared-prefill == fresh-prefill bit-for-bit on exposed dev).

Harnesses (all inherited code imported read-only):

* SDAR: ``gate1_14_sdar_runtime.Engine`` (publisher HF submodules + static K/V, native ``low_confidence_dynamic`` 0.9
  sampler), Gate 1.16 RMSNorm ``num_warps`` pin (``gate1_16_sdar_runner.pin_rmsnorm``, receipt on every process),
  routes ``gate1_14_policy`` (``native_dense`` SDPA, ``allkept_fa4`` / ``em:k`` / ``geo`` through ``FoldedSparse``).
* LLaDA: the Gate 1.8 harness (``scripts/ruler/llada4k`` worker: pinned ModelHarness + native sampler, static K/V pool)
  with the Gate 1.9 ``em:k`` route, the Gate 1.13 ``geo`` route (inherited unsplit block-sparse FA4 + exact BOS-0
  merge), the Gate 1.15 ``allkept_fa4`` route and ``native_dense`` (publisher SDPA, ``enable_gqa``).
* ``geo:2:disc=fast`` runs ``Policy3`` = ``gate1_13_policy.Policy113`` with the frozen Gate 3 serving kernels
  (``gate3_kernels.fast_lse`` + ``select_principled_fast``; adoption tables installed from the Gate 3 report).
* ``sota:<method>`` = ``gate1_15_sota.SotaRoute`` (exact FP32 consumer; SOTA algorithms untouched, budgets passed
  externally: nominal knob 0.95 or the Stage 0C matched-physical-skip knob; BLASST ``c`` from Algorithm 2).

Subcommands: ``prepare`` (CPU, label-free cohorts) | ``run`` | ``calibrate`` (Stage 0C, exposed RULER-32K dev26) |
``gputest`` (Stage 0B GPU parity checks, exposed dev) | ``freeze`` (protocol) | ``timing`` (Stage 3 live B = 1).
Per-item resumable shards: ``<out>/private/shards/<arm>/item_<idx>.json``; sanitized ``<out>/<arm>/records.jsonl``.
"""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2a1_common as c  # noqa: E402

RECORD_ARMS = ("geo:2:disc=fast@90", "geo:2:disc=fast@95", "em:2")
RECORD_LAYERS = {"sdar": 36, "llada": 20}
G18_DISC_CONFIG = REPO / "results/gate1_8_commit_sync_fast_20261205/stage1_kernels_latency/attempt001/disc_config.json"
STATE = {}


# ================================================================================================ prepare (CPU)
_PREP = {}


def _prep_init(path, data, template):
    from transformers import AutoTokenizer
    _PREP.update(tok=AutoTokenizer.from_pretrained(path, trust_remote_code=True), data=data, template=template)


def _prep_one(args):
    """Label-free render of one item (no gold field read): official 0-shot prompt, chat ids, middle truncation."""
    i, max_prompt = args
    item = _PREP["data"][i]
    prompt = c.render(item, _PREP["template"])
    text, ids, original, truncated = c.middle_truncate(_PREP["tok"], prompt, max_prompt)
    return dict(id=item["_id"], prompt=text, ids=ids, length=item["length"], difficulty=item["difficulty"],
                domain=item["domain"], sub_domain=item["sub_domain"], prompt_tokens=len(ids),
                original_prompt_tokens=original, truncated=truncated, input_sha256=c.sha_text(json.dumps(ids)))


def cmd_prepare(args):
    """Label-free cohort rendering (no model run, no gold used or stored): official 0-shot prompt, chat template,
    middle truncation to ``window - 160``; SDAR <= 32K (untruncated) / > 32K; LLaDA long 108 / short+medium 395.
    Items are rendered independently in a process pool (deterministic per item; results kept in dataset order)."""
    import multiprocessing as mp
    os.umask(0o077)
    os.environ.setdefault("HF_MODULES_CACHE", str(c.PRIVATE_CACHE / "hf_modules"))
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    data, template = c.load_dataset_checked()
    c.private_dir(c.PRIVATE / "cohorts")
    seen = c.llada_seen_ids()
    manifest = dict(gate="2A-1", stage="0B_prepare", utc=c.utc(), **c.git_identity(),
                    dataset=dict(path=str(c.DATA), sha256=c.DATA_SHA256, n=len(data),
                                 lengths=dict(Counter(r["length"] for r in data))),
                    template=dict(path=str(c.TEMPLATE.relative_to(REPO)), sha256=c.TEMPLATE_SHA256,
                                  official_pin=c.OFFICIAL_PIN),
                    max_prompt=c.MAX_PROMPT, max_new_tokens=c.MAX_NEW, cohorts={},
                    rule="label-free (no gold read): chat-templated official 0shot prompt; untruncated iff chat "
                         "tokens <= window - 128 - 32 (handoff); else official pred.py middle truncation (first / last "
                         "halves of the raw prompt tokens, decoded with skip_special_tokens) sized to fit window - 160 "
                         "(historical 20261104 fit_prompt algorithm)")
    for model, path in (("sdar", c.SDAR_DIR), ("llada", c.LLADA_DIR)):
        ctx = mp.get_context("fork")
        with ctx.Pool(args.workers, initializer=_prep_init, initargs=(str(path), data, template)) as pool:
            rows = pool.map(_prep_one, [(i, c.MAX_PROMPT[model]) for i in range(len(data))], chunksize=1)
        print(model, "rendered", len(rows), flush=True)
        if model == "sdar":
            groups = {"sdar_le32k": [r for r in rows if not r["truncated"]],
                      "sdar_gt32k": [r for r in rows if r["truncated"]]}
        else:
            groups = {"llada_long108": [r for r in rows if r["length"] == "long"],
                      "llada_seen395": [r for r in rows if r["length"] != "long"]}
        for name, rs in groups.items():
            order = c.cohort_order([r["id"] for r in rs], seed=SEEDS[name])
            by = {r["id"]: r for r in rs}
            ordered = [by[i] for i in order]
            path_p = c.PRIVATE / "cohorts" / f"{name}.json"
            c.write(path_p, ordered, exist_ok=False)
            pub = dict(n=len(ordered), order_seed=SEEDS[name], id_commitment=c.id_commitment(order),
                       private_sha256=c.sha(path_p), order_item_keys=[c.item_key(i) for i in order],
                       lengths=dict(Counter(r["length"] for r in ordered)),
                       difficulty=dict(Counter(r["difficulty"] for r in ordered)),
                       domains=dict(Counter(r["domain"] for r in ordered)),
                       truncated=sum(r["truncated"] for r in ordered),
                       prompt_tokens=dict(min=min(r["prompt_tokens"] for r in ordered),
                                          max=max(r["prompt_tokens"] for r in ordered),
                                          mean=sum(r["prompt_tokens"] for r in ordered) / len(ordered)),
                       original_prompt_tokens_max=max(r["original_prompt_tokens"] for r in ordered),
                       tokenizer_sha256=c.sha(Path(path) / "tokenizer.json"))
            if name == "llada_long108":
                pub["overlap_vs_20261104"] = c.overlap_proof([r["id"] for r in ordered], seen)
                assert pub["overlap_vs_20261104"]["overlap"] == 0 and len(ordered) == 108
            if name == "llada_seen395":
                ids = {r["id"] for r in ordered}
                pub["equals_20261104_manifest"] = ids == seen
                assert ids == seen and len(ordered) == 395
                hist = {r["id"]: r["input_sha256"] for r in c.read(c.LLADA_HIST_MANIFEST)}
                pub["inputs_identical_to_20261104"] = sum(hist[r["id"]] == r["input_sha256"] for r in ordered)
                strat = [i for i in order if by[i]["length"] == "short"][:50] + \
                        [i for i in order if by[i]["length"] == "medium"][:50]
                pub["stretch_c1_slice"] = dict(n=len(strat), rule="first 50 short + first 50 medium in the "
                                               "pre-registered order", item_keys=[c.item_key(i) for i in strat])
            manifest["cohorts"][name] = pub
            print(name, len(ordered), "truncated", pub["truncated"], flush=True)
    manifest["sdar_prior_exposure"] = "0/503 (sealed_cohort_inventory.json: 'sdar: 0/503 runs found')"
    c.write_public(c.COHORTS / "cohort_manifest.json", manifest, exist_ok=args.overwrite)


SEEDS = {"sdar_le32k": 2026121201, "llada_long108": 2026121202, "llada_seen395": 2026121203, "sdar_gt32k": 2026121204}


def load_cohort(name, *, gold=True):
    """Private cohort rows in the pre-registered order; gold labels are attached from ``data.json`` only here (the
    label-free ``prepare`` step never stores them), after the protocol freeze."""
    man = c.read(c.COHORTS / "cohort_manifest.json")["cohorts"][name]
    path = c.PRIVATE / "cohorts" / f"{name}.json"
    assert c.sha(path) == man["private_sha256"], "private cohort drifted from the public manifest"
    rows = c.read(path)
    assert [c.item_key(r["id"]) for r in rows] == man["order_item_keys"]
    if gold:
        assert c.PROTOCOL.exists() and c.read(c.PROTOCOL).get("status") == "frozen", "gold before the freeze"
        data, _ = c.load_dataset_checked()
        labels = {d["_id"]: d["answer"] for d in data}
        for r in rows:
            r["gold"] = labels[r["id"]]
    return rows


# ================================================================================================ shared pieces
def install_gate3():
    """Frozen Gate 1.13 fast-lse adoption (LLaDA rows) + Gate 3 SDAR rows and selector adoption."""
    from experiments import gate1_13_kernels as k13
    from experiments import gate1_14_common as g14
    from experiments import gate3_kernels as k3
    c.assert_frozen_sha()
    k13.install_adoption(g14.FAST_LSE_ADOPTION)
    a = k3.install_fast_lse_adoption(c.G3_FAST_LSE_ADOPTION)
    s = k3.install_selector_adoption(c.G3_SELECTOR_ADOPTION)
    return dict(fast_lse_adoption=str(c.G3_FAST_LSE_ADOPTION.relative_to(REPO)),
                fast_lse_rows=len(a.get("adopted_rows", ())),
                selector_adoption=str(c.G3_SELECTOR_ADOPTION.relative_to(REPO)),
                selector_geometries=len(s.get("adopted", ())), gate113_adoption=str(g14.FAST_LSE_ADOPTION))


def make_policy3():
    """``Policy113`` with the frozen Gate 3 serving kernels (bitwise-identical numerics, Gate 3 launch / commit)."""
    import torch
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_10_policy as p10
    from experiments import gate1_13_kernels as k13
    from experiments import gate1_13_policy as p13
    from experiments import gate3_kernels as k3

    class Policy3(p13.Policy113):
        parity = None                      # gputest: list collecting frozen-vs-Gate-3 diffs per refresh

        def principled_discovery(self, layer, q, k, length, m0, scale):
            arm = self.arm
            assert arm.disc == "fast" and arm.dmode == "lse"
            units, tiles = q.shape[0], k10.tile_count(length)
            f8 = self.fp8keys(layer, k, 64 * m0)
            lm = self._work(("afp8_lm", units, tiles), lambda: torch.empty((units, tiles, 32), device=q.device))
            k13.require_adoption()
            out = k3.fast_lse(q, k, f8.buf, f8.chan, scale, m0, length, out=lm)
            if self.parity is not None:
                ref = k13.llada_fp8_fast_lse_discovery(q, k, f8.buf, f8.chan, scale, m0, length,
                                                       out=torch.empty_like(lm))
                fin = torch.isfinite(ref) & torch.isfinite(out)
                same_inf = bool(torch.equal(torch.isfinite(ref), torch.isfinite(out)))
                d = float((ref[fin] - out[fin]).abs().max()) if bool(fin.any()) else 0.
                self.parity.append(dict(kind="lse", layer=layer, max_abs=d, same_nonfinite=same_inf))
            return out

        def refresh19(self, layer, q, k, length, mandatory, budget, scale, *, discover, pool_discover=None,
                      instrument=True):
            arm = self.arm
            assert getattr(arm, "is_principled", False) and arm.rank == "r1_geo_row"
            units = q.shape[0]
            tiles = k10.tile_count(length)
            m0 = mandatory.start
            quota, cap, floor = p13.plan(arm, budget, m0)
            if m0 == 0:
                keep = torch.zeros((units, tiles), dtype=torch.bool, device=q.device)
                keep[:, mandatory.start:mandatory.stop] = True
                cap = 0
            else:
                log_mass = self.principled_discovery(layer, q, k, length, m0, scale)
                kw = dict(form=arm.rank, tiles=tiles, mandatory_tiles=mandatory, bos=arm.bos, q=q, k=k, scale=scale,
                          units_per_kv=units // k.shape[0], floor=floor)
                work = k10.FloorWorkspace(units, tiles, 32, cap, tiles, q.device)
                keep = k3.select_principled_fast(log_mass, mandatory, cap, units * quota, workspace=work,
                                                 **kw).clone()
                if self.parity is not None:
                    w2 = k10.FloorWorkspace(units, tiles, 32, cap, tiles, q.device)
                    ref = k13.select_principled(log_mass.clone(), mandatory, cap, units * quota, workspace=w2,
                                                **kw).clone()
                    capc = max(0, min(cap, log_mass.shape[1] - len(mandatory)))
                    self.parity.append(dict(kind="keep", layer=layer, mismatched_tiles=int((ref != keep).sum()),
                                            fast_commit=k3.dispatch(units, k13._pow2(max(capc, 1)), 1, arm.rank,
                                                                    floor) or "frozen"))
            p10._record(self, layer, length, m0, budget, cap, keep, "full", units, instrument, floor)
            return keep
    return Policy3


def build_sota(method, *, model, knob, scale, blasst_c=None, calibrate=False):
    """``gate1_15_sota.SotaRoute`` for one SOTA arm (algorithm untouched; budget knob passed externally).
    ``knob`` = skip target (``build(skip=knob)`` + ``prefix_budget(T, mandatory, knob)``) or ``None`` =
    ``max_sparse_1tile`` (one optional tile; ratio knobs at their sparsest: rho -> 0 / skip -> 1)."""
    from experiments import gate1_15_sota as S
    from experiments.gate1_bvsa_selectors import prefix_budget
    if method == "allkept_exact":
        m = S.Blasst(calibrate=True) if calibrate else S.AllKept()
        m.name = "allkept_exact"
    elif method == "blasst":
        assert blasst_c is not None and blasst_c > 0
        m = S.Blasst(c=blasst_c)
        m.calibration = blasst_c
    else:
        m = S.build(method, model=model, skip=1.0 if knob is None else knob, block=32, steps_nominal=32)
    if knob is None:
        budget_fn = lambda tiles, mand: 1                                          # noqa: E731
    else:
        budget_fn = lambda tiles, mand: prefix_budget(tiles, mand, knob)           # noqa: E731
    return S.SotaRoute(m, budget_fn=budget_fn, scale=scale, audit=True)


def blasst_fit(cal, target):
    """Algorithm 2 exactly as Gate 1.15 (``gate1_15_common.blasst_c``: fit ``lambda L = alpha exp(beta s)`` over the
    calibration grid of the dense trajectory, ``c`` at the target skip)."""
    from experiments import gate1_15_common as g15
    g15.blasst_c(cal, target)
    return dict(cal.fit)


class ArmSpec:
    """Resolved arm: base name, budget skip, SOTA method / knob / BLASST c."""

    def __init__(self, name, protocol=None, *, knob=None, blasst_c=None):
        self.name = name
        base, tag = c.split_arm(name)
        self.base, self.tag = base, tag
        self.sota = base.startswith("sota:")
        self.method = base[5:] if self.sota else None
        self.skip = 0.95
        self.knob, self.blasst_c = 0.95, blasst_c
        if base == c.PRIMAL:
            self.skip = int(tag) / 100
        elif self.sota:
            if tag in (None, "nom95", "cal95"):
                self.knob = 0.95
            elif tag == "match":
                self.knob = c.knob_value(protocol["sota_calibration"][STATE["model"]]["matched"][self.method]["knob"])
            elif tag.startswith("k"):                              # calibration sweep arms (exposed dev only)
                self.knob = c.knob_value(tag[1:])
            else:
                raise KeyError(name)
            if knob is not None:
                self.knob = knob
            if self.method == "blasst" and self.blasst_c is None and protocol is not None:
                self.blasst_c = protocol["sota_calibration"][STATE["model"]]["blasst"]["c"]
        elif base not in ("native_dense", "allkept_fa4", "em:1", "em:2"):
            raise KeyError(f"Gate 2A-1 refuses arm {name}")


def repoint():
    """Gate 1.14 re-point of the shared ``gate1_11_common`` (frozen-kernel assertion + Gate 1.13 adoption) at the
    Gate 2A-1 study, with the Gate 2A-1 cutoffs."""
    from experiments import gate1_11_common as c111
    from experiments import gate1_14_common as g14
    g14.configure(c.STUDY)
    c111.WORKER_CUTOFF_HOURS, c111.HARD_CAP_HOURS = c.WORKER_CUTOFF_HOURS, c.HARD_CAP_HOURS
    c111.PRIVATE_CACHE = c.PRIVATE_CACHE


def preimport_all():
    """Bind every module used after an inherited harness swaps the ``experiments`` package."""
    from experiments import gate1_16_common as g16
    g16.preimport()
    import experiments.gate1_9_llada_runner  # noqa: F401
    import experiments.gate1_10_policy  # noqa: F401
    import experiments.gate1_13_llada_runner  # noqa: F401
    import experiments.gate1_14_common  # noqa: F401
    import experiments.gate1_15_common  # noqa: F401
    import experiments.gate1_15_llada_runner  # noqa: F401
    import experiments.gate1_15_sota  # noqa: F401
    import experiments.gate3_kernels  # noqa: F401
    import scripts.llada_value_compile_gate  # noqa: F401
    import experiments.gate1_8_llada_runner  # noqa: F401  (appends the inherited Gate 1.5b archive to sys.path)
    from scripts.ruler import llada4k  # noqa: F401
    import llada  # noqa: F401  (route constructors import it after the harness swaps ``experiments``)


# ================================================================================================ SDAR harness
class SdarHarness:
    model = "sdar"

    def __init__(self, capacity):
        from experiments import gate1_14_sdar_runtime as rt
        from experiments import gate1_16_sdar_runner as s16
        repoint()                                    # asserts the frozen kernels, installs the Gate 1.13 adoption
        self.gate3 = install_gate3()
        self.rt = rt
        self.model_, self.tok = rt.load_model(str(c.SDAR_DIR))
        self.pin = s16.pin_rmsnorm()
        self.s16 = s16
        self.engine = rt.Engine(self.model_, capacity)
        self.Policy3 = make_policy3()
        self.ids = None

    def pin_receipt(self):
        """Gate 1.16 RMSNorm pin receipt (chosen per-key configs once a forward has run)."""
        kern = sys.modules["flash_attn.ops.triton.layer_norm"]._layer_norm_fwd_1pass_kernel
        assert getattr(kern, "gate116_pinned", False), "SDAR RMSNorm num_warps pin not installed"
        configs = self.s16.pin_receipt() if kern.cache else {}
        return dict(self.pin, configs=configs, active=True, description=self.s16.RMSNORM_PIN)

    def prefill(self, row):
        import torch
        ids = torch.tensor(row["ids"], device="cuda")
        first = ids.shape[0] // self.rt.BLOCK
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if first:
            self.engine.prefill(ids, first * self.rt.BLOCK)
        torch.cuda.synchronize()
        self.ids = ids
        return time.perf_counter() - t0

    def route(self, spec, *, audit=True, record_masks=0, policy_cls=None):
        from experiments import gate1_14_policy as p14
        if spec.sota:
            return SdarSota(build_sota(spec.method, model="sdar", knob=spec.knob, scale=self.rt.SCALE,
                                       blasst_c=spec.blasst_c, calibrate=getattr(spec, "calibrate", False)))
        if spec.base == "native_dense":
            return p14.DenseSDPA(audit=audit)
        if spec.base in ("allkept_fa4", "em:1", "em:2"):
            return p14.SparseRoute(spec.base, spec.skip, audit=audit, record_masks=record_masks)
        r = p14.SparseRoute(c.PRIMAL, spec.skip, audit=audit, record_masks=record_masks)
        r.policy = (policy_cls or self.Policy3)(r.arm, kv_heads=self.rt.HKV, record_masks=record_masks)
        return r

    def generate(self, row, route, *, prefilled=True):
        route.new_request(**({"prompt_len": len(row["ids"])} if isinstance(route, SdarSota) else {}))
        res, wall = self.rt.timed(self.engine.generate, self.ids, row["budget"], route, prefilled=prefilled)
        text = self.tok.decode(res["tokens"], skip_special_tokens=True)
        return dict(tokens=res["tokens"], text=text, finished=res["finished"], N=res["N"], C=res["C"],
                    block_calls=res["block_calls"], seconds=wall, accounting=accounting_sdar(route),
                    events=events_of(route))


class SdarSota:
    """``SotaRoute`` behind the Gate 1.14 SDAR route contract (``[n, H, D]`` output); passes the prompt length."""

    def __init__(self, route):
        self.r = route
        self.policy = None

    def new_request(self, prompt_len=None):
        self.r.new_request(prompt_len=prompt_len)

    def new_canvas(self, s, e):
        self.r.new_canvas(s, e)

    def begin_call(self, call):
        self.r.begin_call(call)

    def __call__(self, layer, q, k, v):
        return self.r(layer, q, k, v).transpose(0, 1).contiguous()


def accounting_sdar(route):
    if isinstance(route, SdarSota):
        return sota_accounting(route.r)
    a = route.acc.summary()
    return dict(eligible_tiles=a["eligible_tiles"], kept_tiles=a["kept_tiles"], optional_tiles=a["optional_tiles"],
                kept_optional_tiles=a["kept_optional_tiles"], denoise_layer_calls=a["denoise_layer_calls"],
                refresh_layer_calls=a["refresh_layer_calls"], held_layer_calls=a["held_layer_calls"],
                dense_layer_calls=0, pv_tiles=a["kept_tiles"])


def sota_accounting(sr):
    s = sr.summary()
    return dict(eligible_tiles=s.get("eligible_tiles", 0.), kept_tiles=s.get("touched_tiles", 0.),
                optional_tiles=s.get("eligible_optional_tiles", 0.),
                kept_optional_tiles=s.get("touched_optional_tiles", 0.), denoise_layer_calls=s.get("layer_calls", 0),
                refresh_layer_calls=s.get("layer_calls", 0), held_layer_calls=0,
                dense_layer_calls=s.get("dense_layer_calls", 0), pv_tiles=s.get("pv_tiles", 0.),
                nonfinite_layer_calls=s.get("nonfinite_layer_calls", 0))


def events_of(route):
    pol = getattr(route, "policy", None)
    if isinstance(route, SdarSota):
        return dict(route.r.stats.events) if route.r.stats is not None else {}
    if pol is None or not hasattr(pol, "stats"):
        return {}
    return dict(pol.stats.events)


# ================================================================================================ LLaDA harness
class LladaHarness:
    model = "llada"

    def __init__(self, work_dir, capacity):
        import torch
        preimport_all()
        from experiments import gate1_13_llada_runner as r13
        from experiments import gate1_15_llada_runner as r15
        from experiments import gate1_8_llada_runner as r8
        from experiments import gate1_9_llada_runner as r9
        torch.set_grad_enabled(False)
        repoint()
        self.gate3 = install_gate3()
        r8.STUDY, r8.LEASE, r8.WORKER_CUTOFF_HOURS = c.STUDY, c.LEASE, c.WORKER_CUTOFF_HOURS
        table = sorted(c.read(G18_DISC_CONFIG)["llada_discovery"], key=lambda e: e["max_tiles"])
        r8.KERNELS.update(name="v2", fused=True, disc=tuple(table), disc_config_sha256=c.sha(G18_DISC_CONFIG))
        self.Policy3 = make_policy3()
        r13.POLICY_CLASS = self.Policy3
        self.r8, self.r13, self.r15 = r8, r13, r15
        self.f19 = r9.make_route(r8)                    # Arm19 -> Route19 (exact-discovery Exact Mass)
        self.f113 = r13.make_route(r8, r8.Route)       # Arm110 -> Route113 (Policy3)
        from scripts.ruler import llada4k as base
        from scripts.ruler import llada4k_runtime as rt
        base.LEASE = c.LEASE
        self.base, self.rt = base, rt
        self.h, self.a = base.worker(work_dir, stage_kv=False)
        self.a.pool = rt.local("llada_value_kv_pool").install(self.h, capacity=capacity)
        self.originals = dict(route=self.a.route, reset=self.a.rt.reset, block=self.a.rt.block)
        self.h.cache = SharedPrefix()
        self.encode_orig = self.h.encode
        self.cache_ids = {}
        self.h.encode = lambda text, answer_prefix="", completion=False: list(self.cache_ids[text])
        self.tok = self.h.tokenizer
        self.orig_generate = self.h.generate

    def prefill(self, row, shared=True):
        """Shared prefill of ``[0, floor(P / 32) * 32)``: the harness's own joint-prefill loop (1024-token chunks,
        dense prefill attention, pooled K/V), run once; every arm's ``generate`` then starts from this snapshot."""
        import functools
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel
        h = self.h
        self.cache_ids = {row["prompt"]: row["ids"]}
        h.generate = functools.partial(self.orig_generate, answer_prefix=row.get("answer_prefix", ""))
        h.cache.snapshot = None
        h.cache.clear()
        if not shared:
            return 0.
        p0 = (len(row["ids"]) // 32) * 32
        x = torch.tensor([row["ids"]], device="cuda", dtype=torch.long)
        self.a.audit, self.a.profile = False, False
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            h.runtime.phase = "prefill"
            h.store_cache = True
            for lo in range(0, p0, 1024):
                hi = min(p0, lo + 1024)
                h.query_offset = lo
                h._llada_forward(x[:, lo:hi])
            h.store_cache = False
        torch.cuda.synchronize()
        h.cache.snapshot = dict(h.cache)
        assert not p0 or next(iter(h.cache.snapshot.values()))[0].shape[2] == p0
        return time.perf_counter() - t0

    def _arm_obj(self, spec):
        from experiments import gate1_13_policy as p13
        from experiments import gate1_9_policy as p19
        r15 = self.r15
        if spec.sota:
            arm = r15.SotaArm(spec.name)
            arm.factory = lambda: build_sota(spec.method, model="llada", knob=spec.knob, scale=128 ** -0.5,
                                             blasst_c=spec.blasst_c, calibrate=getattr(spec, "calibrate", False))
            return arm
        if spec.base == "allkept_fa4":
            return r15.AllKeptArm("allkept_fa4")
        if spec.base.startswith("em:"):
            return p19.parse_arm19(spec.base)
        return p13.parse_arm113(c.PRIMAL)

    def route(self, spec, *, audit=True, record_masks=0, policy_cls=None):
        if spec.base == "native_dense":
            return None
        arm = self._arm_obj(spec)
        fa4 = self.a.base.v27_fa4
        if spec.sota:
            return LladaSota(self, arm, spec.skip)
        if spec.base == "allkept_fa4":
            return self.r15.AllKeptRoute(self.h, self.a.rt, arm, spec.skip, None, fa4, 0)
        if spec.base.startswith("em:"):
            return self.f19(self.h, self.a.rt, arm, spec.skip, None, fa4, record_masks)
        old = self.r13.POLICY_CLASS
        self.r13.POLICY_CLASS = policy_cls or self.Policy3
        try:
            return self.f113(self.h, self.a.rt, arm, spec.skip, None, fa4, record_masks)
        finally:
            self.r13.POLICY_CLASS = old

    def generate(self, row, route, *, mode="audit"):
        a, o = self.a, self.originals
        if route is None:                                          # native_dense: publisher SDPA (enable_gqa)
            a.route = o["route"]
            a.rt.reset, a.rt.block = o["reset"], o["block"]
            a.arm = self.rt.DENSE
        else:
            self.r8.install(a, route, o)
        self.r15.ACTIVE["prompt_len"] = len(row["ids"])
        req = dict(id=row["id"], task=row.get("domain", row.get("task", "")), prompt=row["prompt"],
                   budget=row["budget"], seed=row.get("seed", c.SEED), ids=row["ids"], input_sha256=row.get("input_sha256", ""))
        out, raw = self.base.request(self.h, a, req, mode)
        cnt = out["counts"]
        if route is not None and isinstance(route, LladaSota):
            acc = sota_accounting(route.sota)
            events = dict(route.sota.stats.events) if route.sota.stats is not None else {}
        else:
            acc = dict(eligible_tiles=cnt.get("eligible_tiles", 0), kept_tiles=cnt.get("kept_tiles", 0),
                       denoise_layer_calls=cnt.get("denoise_layer_calls", 0),
                       refresh_layer_calls=cnt.get("refresh_layer_calls", 0),
                       held_layer_calls=cnt.get("held_layer_calls", 0), dense_layer_calls=0,
                       pv_tiles=cnt.get("kept_tiles", 0))
            pol = getattr(route, "policy", None)
            events = dict(pol.stats.events) if pol is not None and hasattr(pol.stats, "events") else {}
        return dict(tokens=raw["tokens"], text=raw["prediction"], finished=out["eos"],
                    N=cnt["denoising_forwards"], C=cnt["canvases"], block_calls=out["block_calls"],
                    seconds=out["seconds"], accounting=acc, events=events,
                    native=dict(structural_edit_events=cnt.get("structural_edit_events", 0),
                                commit_model_forwards=cnt.get("commit_model_forwards", 0),
                                prefill_model_forwards=cnt.get("prefill_model_forwards", 0)))


class SharedPrefix(dict):
    """``ModelHarness.cache`` whose ``clear()`` (called at the start of every ``generate``) restores the shared
    prefix snapshot (pool views of ``[0, P0)``), so the harness's joint loop sees ``cached == block_start`` and skips
    its own prefill. Every arm writes only positions ``>= P0``; the prefix bytes are never modified."""
    snapshot = None

    def clear(self):
        super().clear()
        if self.snapshot is not None:
            self.update(self.snapshot)


class LladaSota:
    """``gate1_15_llada_runner.LladaSotaRoute`` with the Gate 2A-1 ``SotaRoute`` (knob / BLASST c injected)."""

    def __init__(self, harness, arm, skip):
        r15 = harness.r15
        arm.skip = skip
        self.rt, self.arm, self.packed = harness.a.rt, arm, {}
        self.sota = arm.factory()
        self.policy = r15._Policy(self)
        self.canvas = None
        self._route = r15.LladaSotaRoute.route

    def route(self, q, k, v, layer, scale, instrument):
        return self._route(self, q, k, v, layer, scale, instrument)


# ================================================================================================ item-major run
def masks_of(route):
    pol = getattr(route, "policy", None)
    m = getattr(pol, "masks", None) if pol is not None else None
    return list(m) if m else []


def make_harness(model, rows, out):
    if model == "sdar":
        cap = max(((len(r["ids"]) + r["budget"] + 31) // 32) * 32 for r in rows)
        return SdarHarness(cap)
    cap = max(-(-(len(r["ids"]) + r["budget"] + 32) // 64) * 64 for r in rows)
    work = c.private_dir(out / "private") / f"worker_{int(time.time())}_{os.getpid()}"
    work.mkdir()
    return LladaHarness(work, cap)


def public_record(row, spec, res, prefill_s, cohort, max_gb):
    sc = c.judge(res["text"], row["gold"]) if "gold" in row else dict(pred=None, correct=None, parsed=None)
    T = len(res["tokens"])
    acc = res["accounting"]
    return dict(item_key=c.item_key(row["id"]), cohort=cohort, arm=spec.name, length=row.get("length"),
                difficulty=row.get("difficulty"), domain=row.get("domain"), prompt_tokens=len(row["ids"]),
                original_prompt_tokens=row.get("original_prompt_tokens"), truncated=row.get("truncated"),
                cap=row["budget"], T=T, N=res["N"], C=res["C"], N_over_C=res["N"] / max(res["C"], 1),
                block_calls=res["block_calls"], eos=bool(res["finished"]),
                at_cap=bool(T >= row["budget"] and not res["finished"]), correct=sc["correct"],
                parsed=sc["parsed"], output_sha256=c.sha_text(json.dumps(res["tokens"])), accounting=acc,
                skip=1 - acc["kept_tiles"] / acc["eligible_tiles"] if acc.get("eligible_tiles") else 0.,
                events=res.get("events", {}), native=res.get("native", {}), S_audit_seconds=res["seconds"],
                prefill_seconds=prefill_s, W_audit_seconds=prefill_s + res["seconds"],
                S_over_N_ms=1000 * res["seconds"] / max(res["N"], 1), max_alloc_gb=max_gb,
                timing="instrumented audit pass (audit=True); not the Stage 3 clean timing")


class BudgetRule:
    """Pre-registered monotone SOTA-coverage rule (protocol ``execution.budget_rule``): every in-house arm runs on
    every item; the ``sota:*`` arms of item ``i`` run only while ``now + c_sota + (remaining in-house items) x c_in +
    later_h + reserve_h <= cutoff_h`` (running-mean per-item costs, seeded from the exposed-dev probe). Once the SOTA
    arms are dropped they stay dropped for the pass (the SOTA subset is a prefix of the seeded random order, hence an
    unbiased random subset); decisions are logged publicly in ``sota_coverage.json``."""

    def __init__(self, out, *, reserve_h, later_h, cutoff_h, sota_init_s, inhouse_init_s):
        self.path = Path(out) / "sota_coverage.json"
        st = c.read(self.path) if self.path.exists() else {}
        self.stopped_at = st.get("stopped_at")
        self.decisions = st.get("decisions", [])
        self.reserve_h, self.later_h, self.cutoff_h = reserve_h, later_h, cutoff_h
        self.c_sota, self.c_in = st.get("c_sota_s", sota_init_s), st.get("c_in_s", inhouse_init_s)
        self.n_sota, self.n_in = st.get("n_sota", 0), st.get("n_in", 0)

    def select(self, idx, pending, remaining_inhouse_items):
        inh = [s for s in pending if not s.sota]
        sota = [s for s in pending if s.sota]
        if not sota:
            return pending
        if self.stopped_at is not None:
            return inh
        need = c.lease_hours() + (self.c_sota + remaining_inhouse_items * self.c_in) / 3600 + self.later_h + \
            self.reserve_h
        ok = need <= self.cutoff_h
        self.decisions.append(dict(idx=idx, sota=ok, projected_finish_h=round(need, 4),
                                   lease_h=round(c.lease_hours(), 4)))
        if not ok:
            self.stopped_at = idx
        self.save()
        return pending if ok else inh

    def observe(self, inhouse_s, sota_s):
        if inhouse_s is not None:
            self.c_in = (self.c_in * self.n_in + inhouse_s) / (self.n_in + 1) if self.n_in else inhouse_s
            self.n_in += 1
        if sota_s is not None:
            self.c_sota = (self.c_sota * self.n_sota + sota_s) / (self.n_sota + 1) if self.n_sota else sota_s
            self.n_sota += 1
        self.save()

    def save(self):
        c.write_public(self.path, dict(stopped_at=self.stopped_at, decisions=self.decisions, c_sota_s=self.c_sota,
                                       c_in_s=self.c_in, n_sota=self.n_sota, n_in=self.n_in,
                                       reserve_h=self.reserve_h, later_h=self.later_h, cutoff_h=self.cutoff_h,
                                       rule=BudgetRule.__doc__.split("\n\n")[0].replace("\n", " ")), exist_ok=True)


def run_items(harness, rows, specs, out, cohort, *, stop_hours, record_items=0, label="run", score=True,
              extra=None, budget=None):
    """Item-major shared-prefill loop with per-(arm, item) resumable shards (``budget``: ``BudgetRule``)."""
    import torch
    shard_root = c.private_dir(out / "private" / "shards")
    for s in specs:
        c.private_dir(shard_root / c.arm_dir(s.name))
        (out / c.arm_dir(s.name)).mkdir(parents=True, exist_ok=True)

    def missing(idx, s):
        return not (shard_root / c.arm_dir(s.name) / f"item_{idx:03d}.json").exists()
    n_done = 0
    for idx, row in enumerate(rows):
        pending = [s for s in specs if missing(idx, s)]
        if not pending:
            continue
        c.checkpoint(stop_hours)
        if budget is not None:
            rem = sum(1 for j in range(idx, len(rows)) if any(missing(j, s) for s in specs if not s.sota))
            pending = budget.select(idx, pending, rem)
            if not pending:
                continue
        t_item = time.perf_counter()
        t_in = t_sota = 0.
        torch.cuda.reset_peak_memory_stats()
        prefill_s = harness.prefill(row)
        if idx < 2 and harness.model == "llada" and row.get("prompt"):
            assert harness.encode_orig(row["prompt"], answer_prefix=row.get("answer_prefix", "")) == row["ids"], \
                "cached ids differ from the harness encode"
        line = {}
        t_in += time.perf_counter() - t_item                         # prefill counts toward the in-house cost
        for s in pending:
            rm = RECORD_LAYERS[harness.model] if (idx < record_items and s.name in RECORD_ARMS) else 0
            t_arm = time.perf_counter()
            route = harness.route(s, audit=True, record_masks=rm)
            res = harness.generate(row, route)
            rec = public_record(row, s, res, prefill_s, cohort, torch.cuda.max_memory_allocated() / 2 ** 30)
            if not score:
                rec.update(correct=None, parsed=None)
            if extra:
                rec.update(extra(s, route))
            if rm:
                m = masks_of(route)
                if m:
                    c.private_dir(c.PRIVATE / "real_maps")
                    mdir = c.private_dir(c.PRIVATE / "real_maps" / harness.model / c.arm_dir(s.name))
                    torch.save(m, mdir / f"masks_{idx:03d}.pt")
            sc = c.judge(res["text"], row["gold"]) if (score and "gold" in row) else {}
            c.write(shard_root / c.arm_dir(s.name) / f"item_{idx:03d}.json",
                    dict(id=row["id"], idx=idx, tokens=res["tokens"], text=res["text"], pred=sc.get("pred"),
                         correct=sc.get("correct"), public=rec), exist_ok=True)
            c.append_public(out / c.arm_dir(s.name) / "records.jsonl", dict(rec, idx=idx))
            line[s.name] = (int(rec["correct"]) if rec["correct"] is not None else "-", round(rec["skip"], 3),
                            res["N"], round(res["seconds"], 1))
            dt = time.perf_counter() - t_arm
            if s.sota:
                t_sota += dt
            else:
                t_in += dt
        if budget is not None:
            budget.observe(t_in if any(not s.sota for s in pending) else None,
                           t_sota if any(s.sota for s in pending) else None)
        n_done += 1
        print(label, idx, f"P={len(row['ids'])}", f"prefill={prefill_s:.1f}s",
              f"lease={c.lease_hours():.3f}h", json.dumps(line), flush=True)
    return n_done


def finalize(out, specs, rows, cohort, meta):
    """Per-arm ``final_complete.json`` (or ``partial.json``) once its shards are counted."""
    shard_root = out / "private" / "shards"
    status = {}
    for s in specs:
        have = sorted(int(p.stem.split("_")[1]) for p in (shard_root / c.arm_dir(s.name)).glob("item_*.json"))
        done = len(have) == len(rows)
        status[s.name] = dict(items=len(have), of=len(rows), complete=done)
        rec = dict(meta, arm=s.name, cohort=cohort, items_complete=len(have), items_planned=len(rows),
                   status="complete" if done else "partial", utc=c.utc(), **c.git_identity())
        c.write_public(out / c.arm_dir(s.name) / ("final_complete.json" if done else "partial.json"), rec,
                       exist_ok=True)
    return status


def cmd_run(args):
    os.umask(0o077)
    c.sealed_guard(args.cohort, args.out, *args.arms)
    protocol = c.read(c.PROTOCOL)
    assert protocol.get("status") == "frozen", "Gate 2A-1 runs require the frozen protocol"
    model = "sdar" if args.cohort.startswith("sdar") else "llada"
    STATE["model"] = model
    allowed = set(protocol["arms"][model][args.cohort])
    bad = [a for a in args.arms if a not in allowed]
    if bad:
        raise SystemExit(f"arms {bad} not pre-registered for {args.cohort}")
    out = Path(args.out).resolve()
    assert out.is_relative_to(c.STUDY)
    rows = load_cohort(args.cohort)
    if args.subset:
        keys = set(protocol["cohorts"]["llada_seen395"]["stretch_c1_slice"]["item_keys"])
        rows = [r for r in rows if c.item_key(r["id"]) in keys]
    if args.limit:
        rows = rows[:args.limit]
    for r in rows:
        r["budget"] = c.MAX_NEW
    specs = [ArmSpec(a, protocol) for a in args.arms]
    c.checkpoint(args.stop_hours)
    c.lease_env()
    import torch
    torch.set_grad_enabled(False)
    from scripts.llada_value_compile_gate import Gate
    out.mkdir(parents=True, exist_ok=True)
    c.private_dir(out / "private")
    h = make_harness(model, rows, out)
    meta = dict(gate="2A-1", model=model, protocol_sha256=c.sha(c.PROTOCOL), gate3=h.gate3,
                rmsnorm_pin=h.pin_receipt() if model == "sdar" else None, max_new_tokens=c.MAX_NEW,
                read_only=c.read_only_clean()["unchanged"], arms={s.name: describe(s) for s in specs})
    c.write_public(out / f"binding_{int(time.time())}.json", dict(meta, cohort=args.cohort, rows=len(rows),
                                                                  started_utc=c.utc(),
                                                                  lease_hours=c.lease_hours()))
    budget = None
    if args.budget_rule:
        budget = BudgetRule(out, reserve_h=args.reserve_hours, later_h=args.later_hours, cutoff_h=c.WORKER_CUTOFF_HOURS,
                            sota_init_s=args.sota_init_s, inhouse_init_s=args.inhouse_init_s)
    status = "complete"
    try:
        with Gate() as gate:
            run_items(h, rows, specs, out, args.cohort, stop_hours=args.stop_hours,
                      record_items=args.record_items, label=args.cohort, budget=budget)
            meta["gate_cumulative"] = gate.snapshot()
    except TimeoutError:
        status = "cutoff"
    if model == "sdar":
        meta["rmsnorm_pin"] = h.pin_receipt()
    st = finalize(out, specs, rows, args.cohort, dict(meta, run_status=status))
    print("run", args.cohort, status, json.dumps({k: v["items"] for k, v in st.items()}), flush=True)


def describe(spec):
    d = dict(name=spec.name, base=spec.base, budget_skip=spec.skip)
    if spec.sota:
        d.update(method=spec.method, knob="max_sparse_1tile" if spec.knob is None else spec.knob,
                 blasst_c=spec.blasst_c, consumer="exact FP32 softmax over the method's read set "
                 "(gate1_15_sota; algorithmic emulation, not a kernel-speed claim)")
    elif spec.base == c.PRIMAL:
        d.update(method="Primal R1-Geo(B) + fast_lse (frozen Gate 3 kernels: gate3_kernels.fast_lse + "
                        "select_principled_fast)", refresh="r = 4 (Yuhan V31 cadence)")
    return d


# ================================================================================================ exposed-dev rows
G118_DEV = {"ruler128k": REPO / "results/gate1_18_rce_balanced_20261211/private/dev_cohorts/ruler128k_dev26.llada.json",
            "ruler64k": REPO / "results/gate1_18_rce_balanced_20261211/private/dev_cohorts/ruler64k_dev39.llada.json"}


def dev_rows(model, n, panel="ruler32k"):
    """Exposed dev rows: RULER-32K dev26 (the Gate 1.14 SDAR / Gate 1.8 LLaDA renders) or, for LLaDA throughput
    probes only, the exposed Gate 1.18 RULER-128K dev26 render; first ``n`` rows (``n = 0``: none)."""
    if not n:
        return [], None
    if panel in G118_DEV:
        assert model == "llada"
        rows = c.read(G118_DEV[panel])
        sha_ = c.sha(G118_DEV[panel])
    elif model == "sdar":
        from experiments import gate1_14_sdar_runner as r14
        repoint()
        rows, sha_ = r14.load_rows("ruler32k")
        rows = [dict(r, prompt="") for r in rows]
    else:
        from scripts.ruler import llada4k  # noqa: F401  (puts the inherited ``llada`` package on sys.path)
        from experiments import gate1_8_llada_runner as r8
        rows, _, _, sha_, _ = r8.ruler_rows("ruler32k")
    rows = [{k: v for k, v in r.items() if k in ("id", "prompt", "ids", "budget", "seed", "answer_prefix", "task")}
            for r in rows]                                       # label-free: no gold / outputs fields
    if panel in G118_DEV:                                        # spread over tasks, longest-first within a task
        by = {}
        for r in sorted(rows, key=lambda r: -len(r["ids"])):
            by.setdefault(r["task"], []).append(r)
        rows = [r for grp in zip(*by.values()) for r in grp]
    return rows[:n], sha_


def cmd_probe(args):
    """Label-free throughput probe on exposed dev (no scorer, no LongBench item): per-arm audit-pass ``S`` / ``N`` /
    prefill seconds at the LongBench output cap (``--budget``), used only to pre-register the execution plan."""
    import torch
    os.umask(0o077)
    c.lease_env()
    torch.set_grad_enabled(False)
    from scripts.llada_value_compile_gate import Gate
    model = args.model
    STATE["model"] = model
    c.sealed_guard(args.out, args.panel)
    out = Path(args.out).resolve()
    assert out.is_relative_to(c.STUDY)
    out.mkdir(parents=True, exist_ok=True)
    rows, input_sha = dev_rows(model, args.items, args.panel)
    for r in rows:
        r["budget"] = args.budget
    proto = dict(sota_calibration={model: dict(blasst=dict(c=args.blasst_c), matched={})})
    specs = [ArmSpec(a, proto) for a in args.arms]
    h = make_harness(model, rows, out)
    with Gate() as gate:
        run_items(h, rows, specs, out, f"{model}_{args.panel}_probe", stop_hours=args.stop_hours, label="probe",
                  score=False)
        snap = gate.snapshot()
    rec = dict(gate="2A-1", stage="0C_throughput_probe", model=model, panel=args.panel, utc=c.utc(),
               **c.git_identity(), input_sha256=input_sha, items=len(rows), budget=args.budget, label_free=True,
               gate_cumulative=snap, lease_hours=c.lease_hours(), arms={})
    for s_ in specs:
        recs = [json.loads(l) for l in (out / c.arm_dir(s_.name) / "records.jsonl").read_text().splitlines()]
        rec["arms"][s_.name] = dict(n=len(recs), prompt_tokens=[r["prompt_tokens"] for r in recs],
                                    S=[r["S_audit_seconds"] for r in recs], N=[r["N"] for r in recs],
                                    prefill=[r["prefill_seconds"] for r in recs],
                                    skip=[r["skip"] for r in recs], max_alloc_gb=[r["max_alloc_gb"] for r in recs])
    c.write_public(out / "probe.json", rec, exist_ok=True)
    print(json.dumps({a: dict(S=v["S"], N=v["N"]) for a, v in rec["arms"].items()}), flush=True)


# ================================================================================================ Stage 0B GPU tests
def cmd_gputest(args):
    """Exposed dev only: (d) SDAR RMSNorm pin + 2-run bit-identical, (e) shared- vs fresh-prefill parity,
    (f) Gate 3 kernel parity (fast_lse lse 0.0 diff, keep maps identical, tokens identical vs frozen Policy113)."""
    import torch
    os.umask(0o077)
    c.lease_env()
    torch.set_grad_enabled(False)
    model = args.model
    STATE["model"] = model
    c.sealed_guard(args.out)
    odir = Path(args.out).resolve().parent
    assert odir.is_relative_to(c.STUDY)
    odir.mkdir(parents=True, exist_ok=True)
    rows, input_sha = dev_rows(model, 1)
    row = rows[0]
    h = make_harness(model, rows, odir)
    from experiments import gate1_13_policy as p13
    geo = ArmSpec("geo:2:disc=fast@95")
    rec = dict(gate="2A-1", stage="0B_gputest", model=model, utc=c.utc(), input_sha256=input_sha,
               dev_item_key=c.item_key(row["id"]), **c.git_identity(), gate3=h.gate3)
    if model == "sdar":
        rec["rmsnorm_pin"] = h.pin_receipt()
    # (e) shared vs fresh prefill
    h.prefill(row)
    shared = h.generate(row, h.route(geo))
    if model == "sdar":
        k_shared = h.engine.kv.k[:, :, :(len(row["ids"]) // 32) * 32].clone()
        fresh = h.generate(row, h.route(geo), prefilled=False)
        k_fresh = h.engine.kv.k[:, :, :(len(row["ids"]) // 32) * 32]
        kv_equal = bool(torch.equal(k_shared, k_fresh))
        del k_shared
    else:
        h.prefill(row, shared=False)
        fresh = h.generate(row, h.route(geo))
        kv_equal = None
        h.prefill(row)
    rec["shared_prefill_parity"] = dict(
        arm=geo.name, shared_sha=c.sha_text(json.dumps(shared["tokens"])), fresh_sha=c.sha_text(
            json.dumps(fresh["tokens"])), tokens_equal=shared["tokens"] == fresh["tokens"],
        N_equal=shared["N"] == fresh["N"], prefix_k_bitwise_equal=kv_equal,
        max_abs_diff=0.0 if shared["tokens"] == fresh["tokens"] else None)
    # (d) / determinism: two more shared-prefill runs of the same arm (bit-identical outputs)
    if model == "sdar":
        h.prefill(row)
    runs = [h.generate(row, h.route(geo)) for _ in range(2)]
    rec["determinism"] = dict(runs=[c.sha_text(json.dumps(r["tokens"])) for r in [shared] + runs],
                              identical=len({json.dumps(r["tokens"]) for r in [shared] + runs}) == 1)
    # (f) Gate 3 kernel parity on every refresh of the item + full-generation parity vs frozen Policy113
    P3 = h.Policy3

    class Par(P3):
        pass
    Par.parity = []
    r_par = h.route(geo, policy_cls=Par)
    g3run = h.generate(row, r_par)
    r_frz = h.route(geo, policy_cls=p13.Policy113)
    frz = h.generate(row, r_frz)
    lse = [p for p in Par.parity if p["kind"] == "lse"]
    keep = [p for p in Par.parity if p["kind"] == "keep"]
    rec["gate3_kernel_parity"] = dict(
        refresh_events=len(keep), lse_max_abs_diff=max((p["max_abs"] for p in lse), default=None),
        lse_same_nonfinite=all(p["same_nonfinite"] for p in lse), keep_mismatched_tiles=sum(
            p["mismatched_tiles"] for p in keep), fast_commits=dict(Counter(p["fast_commit"] for p in keep)),
        tokens_equal_vs_frozen_policy113=g3run["tokens"] == frz["tokens"],
        gate3_sha=c.sha_text(json.dumps(g3run["tokens"])), frozen_sha=c.sha_text(json.dumps(frz["tokens"])))
    if model == "sdar":
        rec["rmsnorm_pin"] = h.pin_receipt()
    gp = rec["gate3_kernel_parity"]
    rec["passed"] = bool(rec["shared_prefill_parity"]["tokens_equal"] and rec["determinism"]["identical"]
                         and gp["lse_max_abs_diff"] == 0.0 and gp["lse_same_nonfinite"]
                         and gp["keep_mismatched_tiles"] == 0 and gp["tokens_equal_vs_frozen_policy113"]
                         and (kv_equal is not False))
    c.write_public(Path(args.out).resolve(), rec, exist_ok=False)
    print(json.dumps({k: rec[k] for k in ("shared_prefill_parity", "determinism", "gate3_kernel_parity",
                                          "passed")}, indent=1), flush=True)


# ================================================================================================ Stage 0C calibration
def cmd_calibrate(args):
    """Exposed RULER-32K dev26 only (label-free, no scorer, zero LongBench items): the ``geo@95`` reference physical
    skip, the matched-physical-skip knob sweep of the 5 selecting SOTAs (``--knobs``; resumable per knob arm) and,
    for SDAR, the BLASST Algorithm-2 refit on the dense trajectory under the RMSNorm pin (``--blasst-items``)."""
    import torch
    os.umask(0o077)
    c.lease_env()
    torch.set_grad_enabled(False)
    from scripts.llada_value_compile_gate import Gate
    model = args.model
    STATE["model"] = model
    c.sealed_guard(args.out)
    out = Path(args.out).resolve()
    assert out.is_relative_to(c.STUDY)
    out.mkdir(parents=True, exist_ok=True)
    rows, input_sha = dev_rows(model, args.items)
    cal_rows = dev_rows(model, args.blasst_items)[0] if args.blasst_items else []
    specs = [ArmSpec("geo:2:disc=fast@95")] if not args.no_geo else []
    for m in (args.methods or c.SELECTING_SOTAS):
        for k in args.knobs:
            specs.append(ArmSpec(f"sota:{m}@k{k}"))
    h = make_harness(model, cal_rows if len(cal_rows) > len(rows) else rows, out)
    fit = None
    with Gate() as gate:
        run_items(h, rows, specs, out, f"{model}_ruler32k_dev", stop_hours=args.stop_hours, label="cal",
                  score=False)
        if cal_rows:
            assert model == "sdar", "LLaDA reuses the frozen Gate 1.15 BLASST calibration"
            # Algorithm 2 accumulates every denoising call of every request in one Blasst(calibrate) object
            bl = build_sota("allkept_exact", model=model, knob=0.95, scale=h.rt.SCALE, calibrate=True)
            route = SdarSota(bl)
            for i, row in enumerate(cal_rows):
                c.checkpoint(args.stop_hours)
                h.prefill(row)
                h.generate(row, route)
                print("blasst-cal", i, f"lease={c.lease_hours():.3f}h", flush=True)
            fit = blasst_fit(bl.method, 0.95)
            c.write_public(out / f"blasst_calibration_{model}_ruler32k.json", dict(
                model=model, target_skip=0.95, fit=fit, grid=fit["grid"], items=len(cal_rows),
                input_sha256=input_sha, rmsnorm_pin=h.pin_receipt(), **c.git_identity(),
                label="transductive: exposed-dev dense (allkept_exact) trajectory under the Gate 1.16 RMSNorm pin, "
                      "label-free (no scores used)"), exist_ok=True)
        snap = gate.snapshot()
    rec = dict(gate="2A-1", stage="0C_calibration", model=model, utc=c.utc(), **c.git_identity(),
               input_sha256=input_sha, items=len(rows), knobs=list(map(str, args.knobs)), gate_cumulative=snap,
               blasst_fit=fit, rmsnorm_pin=h.pin_receipt() if model == "sdar" else None, label_free=True,
               lease_hours=c.lease_hours(), arms={})
    for d in sorted(p_ for p_ in out.iterdir() if (p_ / "records.jsonl").exists()):
        recs = [json.loads(l) for l in (d / "records.jsonl").read_text().splitlines()]
        name = recs[0]["arm"]
        e = sum(r["accounting"]["eligible_tiles"] for r in recs)
        k = sum(r["accounting"]["kept_tiles"] for r in recs)
        pv = sum(r["accounting"].get("pv_tiles", 0) for r in recs)
        dl = sum(r["accounting"].get("dense_layer_calls", 0) for r in recs)
        lc = sum(r["accounting"].get("denoise_layer_calls", 0) for r in recs)
        rec["arms"][name] = dict(n=len(recs), physical_skip=1 - k / e if e else 0., pv_skip=1 - pv / e if e else 0.,
                                 dense_layer_call_fraction=dl / max(lc, 1),
                                 N_over_C=sum(r["N"] for r in recs) / max(sum(r["C"] for r in recs), 1),
                                 mean_S_audit_seconds=sum(r["S_audit_seconds"] for r in recs) / len(recs),
                                 mean_prefill_seconds=sum(r["prefill_seconds"] for r in recs) / len(recs))
    c.write_public(out / "calibration.json", rec, exist_ok=True)
    print(json.dumps({a: round(v["physical_skip"], 4) for a, v in rec["arms"].items()}, indent=1),
          "blasst c", fit and fit["c"], flush=True)


# ================================================================================================ Stage 3 live timing
def cmd_timing(args):
    """Clean ``B = 1`` live generation timing (``audit=False``): first 16 items of the cohort order, 2 warm-up items
    untimed, 14 timed; each item prefilled once (timed, synced) then every in-house arm decodes it (timed, synced);
    ``Gate`` asserts 0 compiles / captures inside every timed span (else the span is retried, at most 3 times)."""
    import torch
    os.umask(0o077)
    protocol = c.read(c.PROTOCOL)
    model = "sdar" if args.cohort.startswith("sdar") else "llada"
    STATE["model"] = model
    out = Path(args.out).resolve()
    rows = load_cohort(args.cohort)[:args.items]
    for r in rows:
        r["budget"] = c.MAX_NEW
    specs = [ArmSpec(a, protocol) for a in args.arms]
    c.lease_env()
    torch.set_grad_enabled(False)
    from scripts.llada_value_compile_gate import Gate
    from experiments.gate3_stage1 import locked_clocks          # sudo -n nvidia-smi -lgc f,f; always -rgc on exit
    import experiments.gate1_18_e2e                            # noqa: F401  locked_clocks' lazy smi() import must
    c.sealed_guard(args.out)                                    # resolve before the LLaDA harness swaps `experiments`
    assert out.is_relative_to(c.STUDY) and protocol["status"] == "frozen"
    out.mkdir(parents=True, exist_ok=True)
    h = make_harness(model, rows, out)
    ref = {}
    for s in specs:                                       # audit-pass output digests (clean replay must match)
        p = Path(args.audit_dir) / c.arm_dir(s.name) / "records.jsonl"
        if p.exists():
            for l in p.read_text().splitlines():
                r = json.loads(l)
                ref[(s.name, r["item_key"])] = r["output_sha256"]
    recs = []
    status = "complete"
    with Gate() as gate, locked_clocks(args.lock_mhz) as clk:
      try:
        for idx, row in enumerate(rows):
            c.checkpoint(args.stop_hours)
            prefill_s = h.prefill(row)
            for s in specs:
                for attempt in range(3):
                    route = h.route(s, audit=False)
                    before = gate.snapshot()
                    if model == "sdar":
                        res = h.generate(row, route)
                    else:
                        res = h.generate(row, route, mode="clean")
                    after = gate.snapshot()
                    if before == after:
                        break
                else:
                    raise RuntimeError("repeated compile / capture in a timed span")
                sha_ = c.sha_text(json.dumps(res["tokens"]))
                recs.append(dict(item_key=c.item_key(row["id"]), idx=idx, arm=s.name, warmup=idx < 2,
                                 prompt_tokens=len(row["ids"]), prefill_seconds=prefill_s,
                                 S_seconds=res["seconds"], W_seconds=prefill_s + res["seconds"], N=res["N"],
                                 C=res["C"], T=len(res["tokens"]),
                                 S_over_N_ms=1000 * res["seconds"] / max(res["N"], 1),
                                 timed_compile_capture={k: after[k] - before[k] for k in after},
                                 discarded_compiling_replays=attempt, output_sha256=sha_,
                                 matches_audit=ref.get((s.name, c.item_key(row["id"])), None) == sha_ if ref else None))
            print("timing", idx, f"P={len(row['ids'])}", f"prefill={prefill_s:.2f}",
                  {r["arm"]: round(r["S_seconds"], 2) for r in recs if r["idx"] == idx}, flush=True)
      except TimeoutError:                                      # worker cutoff: keep every finished item
        status = "cutoff"
      snap = gate.snapshot()
    c.write_public(out / f"live_timing_{model}.json", dict(
        gate="2A-1", stage="3_live_timing", model=model, cohort=args.cohort, utc=c.utc(), **c.git_identity(),
        lock_mhz=args.lock_mhz, clock=clk, audit=False, status=status, items=len(rows),
        items_completed=len({r["idx"] for r in recs}), warmup_items=2, gate_cumulative=snap,
        rmsnorm_pin=h.pin_receipt() if model == "sdar" else None, records=recs), exist_ok=True)


# ================================================================================================ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("prepare")
    s.add_argument("--overwrite", action="store_true")
    s.add_argument("--workers", type=int, default=16)
    s = sub.add_parser("run")
    s.add_argument("cohort", choices=c.COHORT_NAMES)
    s.add_argument("out")
    s.add_argument("--arms", nargs="+", required=True)
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--subset", action="store_true", help="LLaDA seen395 stretch C1 slice (50 short + 50 medium)")
    s.add_argument("--record-items", type=int, default=0)
    s.add_argument("--stop-hours", type=float, default=c.WORKER_CUTOFF_HOURS)
    s.add_argument("--budget-rule", action="store_true", help="pre-registered monotone SOTA-coverage rule")
    s.add_argument("--reserve-hours", type=float, default=1.25)
    s.add_argument("--later-hours", type=float, default=0.)
    s.add_argument("--sota-init-s", type=float, default=0.)
    s.add_argument("--inhouse-init-s", type=float, default=0.)
    s = sub.add_parser("gputest")
    s.add_argument("model", choices=c.MODELS)
    s.add_argument("out")
    s = sub.add_parser("calibrate")
    s.add_argument("model", choices=c.MODELS)
    s.add_argument("out")
    s.add_argument("--items", type=int, default=8)
    s.add_argument("--blasst-items", type=int, default=0)
    s.add_argument("--knobs", nargs="+", default=["0.95", "max_sparse_1tile"])
    s.add_argument("--methods", nargs="+", default=None, choices=c.SELECTING_SOTAS)
    s.add_argument("--no-geo", action="store_true")
    s.add_argument("--stop-hours", type=float, default=c.WORKER_CUTOFF_HOURS)
    s = sub.add_parser("probe")
    s.add_argument("model", choices=c.MODELS)
    s.add_argument("out")
    s.add_argument("--panel", choices=("ruler32k", "ruler64k", "ruler128k"), default="ruler128k")
    s.add_argument("--arms", nargs="+", required=True)
    s.add_argument("--items", type=int, default=1)
    s.add_argument("--budget", type=int, default=c.MAX_NEW)
    s.add_argument("--blasst-c", type=float, default=None)
    s.add_argument("--stop-hours", type=float, default=c.WORKER_CUTOFF_HOURS)
    s = sub.add_parser("timing")
    s.add_argument("cohort", choices=c.COHORT_NAMES)
    s.add_argument("out")
    s.add_argument("--arms", nargs="+", default=list(c.INHOUSE))
    s.add_argument("--items", type=int, default=16)
    s.add_argument("--audit-dir", default="")
    s.add_argument("--lock-mhz", type=int, default=c.LOCK_MHZ)
    s.add_argument("--stop-hours", type=float, default=c.WORKER_CUTOFF_HOURS)
    args = ap.parse_args(argv)
    {"prepare": cmd_prepare, "run": cmd_run, "gputest": cmd_gputest, "calibrate": cmd_calibrate,
     "probe": cmd_probe, "timing": cmd_timing}[args.cmd](args)


if __name__ == "__main__":
    main()
