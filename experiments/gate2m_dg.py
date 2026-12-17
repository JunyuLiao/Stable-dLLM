"""Gate 2M (D-072) DiffusionGemma-26B-A4B runner on the EXPOSED GW-45K dev15 graphs (``gw-639`` + the first 2 other
ids), vLLM PIECEWISE with ``FA4_LOCAL_FIX=1`` / ``FIX_51994=1`` (asserted by the inherited Gate 2S-2 ``setup``),
``ResidentPagedFA4`` consumer, native sampler with ``enable_thinking=True`` (the GW-45K render), GLOBAL layers
{5, 11, 17, 23, 29}, diagnostic cap ``max_tokens = 2048``. One process, stages in order M1 -> M2 -> M3 [-> M4-DG].

* M1 / M3: exact online observer on the ``dense_piecewise`` trajectory (paged K / V gathered per GLOBAL layer call);
  DiffusionGemma has no ``[MASK]`` token, so a row counts as "unmasked / committed" at call ``t`` when the native
  entropy-bound sampler ACCEPTED it at call ``t - 1`` of the same canvas (``eb_mask``, observed through the frozen
  ``diffusiongemma_fresh_20261113.sampler`` extra-return hook; no RNG added).
* M2A: forced-state replay. The dense run records, after every native sample step, the request's full sampler state
  (canvas, argmax canvas, step, encoder flag, confidence flag, self-conditioning embeddings, stability history,
  sampled tokens, draft tokens). Each sparse arm then runs the same request with its own attention / route state;
  after every sample step the sampler state is overwritten with the dense snapshot (so every forward sees the dense
  canvas input; the arm's route history evolves along the dense trajectory). At the measured (canvas, call) states
  the sparse step's acceptance (``eb_mask``), argmax and confidence are compared with dense, and the exact omitted
  mass of every (GLOBAL layer, head, row) is computed from the arm's realized read set. The replayed output must equal
  the dense output token-for-token (receipt).
* M2B: closed-loop free-running native decoding of ``dense_piecewise`` + the 6 sparse arms (``B = 64``).
* M4-DG (optional stretch): ``allkept_fa4``, ``geo_full`` (= frozen ``primal_b64``), ``ablate_r_inf``,
  ``ablate_uniform_em``, ``ablate_geo_nobos`` at ``B = 64``, only if the lease is below 2.4 h when this process starts
  (after SDAR + LLaDA M4) and stopping at an item boundary at >= 3.15 h.
"""
import argparse
from dataclasses import replace
import gc
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import types

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2m_common as c  # noqa: E402

STAGES = ("m1", "m2", "m3", "m4dg")
MAX_TOKENS = 2048
DENSE = "dense_piecewise"
M2_ARMS = ("primal_b64", "em1_b64", "sota:mage@nom95", "sota:sparse_d@nom95", "sota:flashblock_sparsed@nom95",
           "sota:step_dllm@nom95")
M2_CONTROLS = ("allkept_fa4", "sota:allkept_exact")   # addendum 001: dense-kernel numerics floor (all-kept)
M2_ALL = M2_ARMS + M2_CONTROLS
M1_CANVASES = (1, 2, 4, 8)
M2A_STATES = ((1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (2, 5), (4, 5), (6, 5))     # (canvas, 1-based call)
M4DG_ARMS = ("allkept_fa4", "geo_full", "ablate_r_inf", "ablate_uniform_em", "ablate_geo_nobos")
B = 64
STATE = {}
STEP = dict(mode=None)


def stage_dir(stage, smoke=False):
    if smoke:
        return c.STUDY / "smoke" / "dg" / stage
    return {"m1": c.S1, "m2": c.S2, "m3": c.S3, "m4dg": c.S4}[stage] / "dg"


# ================================================================================================ binding
def bound():
    from experiments import gate2s2_common as g
    from experiments import gate2s2_dg_runner as r
    ns = types.ModuleType("gate2m_bound_gate2s2_common")
    ns.__dict__.update({k: v for k, v in vars(g).items() if not k.startswith("__")})
    ns.__dict__.update(
        STUDY=c.STUDY, LEASE=c.LEASE, PRIVATE=c.PRIVATE, PRIVATE_CACHE=c.PRIVATE_CACHE, PROTOCOL=c.PROTOCOL,
        S0=c.S0, S1=c.S1, S2=c.S2, S3=c.S3, S4=c.S4, S5=c.S4, FINAL=c.FINAL, QUEUE=c.STUDY / "queue",
        SHARDS=c.PRIVATE / "dg_shards", REAL_MAPS=c.PRIVATE / "dg_maps", TARGET_HOURS=c.TARGET_HOURS[1],
        WORKER_CUTOFF_HOURS=c.SOFT_CUTOFF_HOURS, HARD_CAP_HOURS=c.HARD_CAP_HOURS, sealed_guard=c.sealed_guard,
        lease_hours=c.lease_hours, checkpoint=lambda stop_hours=c.SOFT_CUTOFF_HOURS: c.checkpoint(stop_hours),
        bind_caches=c.bind_caches, read_only_clean=c.read_only_clean, git_identity=c.git_identity, gate2m=True)
    r.c = ns
    STATE.update(ns=ns, r=r)
    return ns, r


def build_worker():
    """``gate2s2_dg_runner.install_runtime`` (G2S2Runtime) + the Gate 2M observer subclass, PIECEWISE Worker."""
    ns, r = STATE["ns"], STATE["r"]
    runner, gqa = r.install_runtime()
    from experiments.diffusiongemma_longbench_20261117 import kernels, runtime
    from experiments.gate3_dg_consumer import ResidentPagedFA4
    base = runtime.Runtime

    class G2MRuntime(base):
        g2m_hook = None

        def attention(self, impl, layer, query, key, value, cache, md, output, *args, **kwargs):
            out = super().attention(impl, layer, query, key, value, cache, md, output, *args, **kwargs)
            hook = self.g2m_hook
            if hook is not None and self.phase == "denoise":
                index = int(re.search(r"layers\.(\d+)\.", layer.layer_name).group(1))
                if index in runtime.GLOBAL:
                    n, length = md.num_actual_tokens, self.length
                    q = query[:n].transpose(0, 1)
                    k, v = kernels.gather(cache, md.block_table[0], length, 512)      # private buffers (no aliasing)
                    hook(self, index, q, k.transpose(0, 1), v.transpose(0, 1), n, length)
                    del k, v
            return out

        def after_sampler(self, accepted, top, prob):
            STEP["obs"] = (accepted, top, prob)
            return super().after_sampler(accepted, top, prob)

    runtime.Runtime = G2MRuntime
    worker = runner.Worker(ns.LEASE, ns.DENSE_PW, 0., 128)
    worker.rt.resident = ResidentPagedFA4()
    worker.rt.parity = []
    worker.rt.hook_calls = None
    STATE["sampler_receipt"] = install_sampler(worker)
    return worker, runner, gqa


# ================================================================================================ sampler hook
SNAP = ("canvas", "argmax_canvas", "step", "is_encoder_phase", "confident", "sc_embeds", "history", "history_len")
ARG_POS = dict(logits=0, decode_slots=1, decode_idx=2, all_slots=3, valid_canvas_len=4, canvas=5, argmax_canvas=6,
               step=7, is_encoder_phase=8, confident=9, sc_embeds=10, embed_weight=11, normalizer=12, history=13,
               history_len=14, sampled=15, num_sampled=16, draft_tokens=17)


def _arg(args, kwargs, name):
    pos = ARG_POS[name]
    return args[pos] if len(args) > pos else kwargs[name]


def install_sampler(worker):
    """Gate 2M wrapper around the ALREADY-installed frozen ``diffusiongemma_fresh_20261113.sampler`` observer (the
    inherited ``runtime.install`` compiled it with ``Runtime.after_sampler`` as callback; ``G2MRuntime.after_sampler``
    stashes ``(eb_mask, argmax, amax)``). The wrapper observes / records / forces the native sampler state per sample
    step (single-request batches only); the compiled native step itself is untouched."""
    from vllm.model_executor.models import diffusion_gemma as dg
    from experiments.diffusiongemma_fresh_20261113 import sampler
    observed = dg._compiled_sample_step
    if observed.__name__ == "wrapped" and "fresh" in observed.__code__.co_filename:
        receipt = dict(observer="diffusiongemma_fresh_20261113.sampler (inherited install)")
    else:
        # the inherited Worker installs the observer only for its cgate arm; install it once here, before any arm,
        # so every Gate 2M DG arm (dense, sparse, controls, M4-DG) runs the same compiled sampler
        receipt = dict(sampler.install(worker.rt.after_sampler), observer="diffusiongemma_fresh_20261113.sampler "
                       "(installed by Gate 2M once per process, before any arm)")
        observed = dg._compiled_sample_step
    receipt.update(no_rng_added=True, gate2m_wrapper="observe / record / force sampler state; compiled step unchanged")

    def step(*args, **kwargs):
        mode = STEP.get("mode")
        if mode is None:
            return observed(*args, **kwargs)
        slots = _arg(args, kwargs, "decode_slots")
        assert slots.numel() == 1, "Gate 2M sampler hook expects one request"
        slot = int(slots[0])
        entry_commit = bool(_arg(args, kwargs, "is_encoder_phase")[slot])
        rt = worker.rt
        where = (rt.canvas, rt.call)
        STEP["obs"] = None
        result = observed(*args, **kwargs)
        STEP["handler"](args, kwargs, slot, entry_commit, where, result)
        return result
    dg._compiled_sample_step = step
    return receipt


def snapshot(args, kwargs, slot):
    """Host copy of the request's post-step sampler state (exact bytes)."""
    s = {}
    for name in SNAP:
        s[name] = _arg(args, kwargs, name)[slot].detach().to("cpu", copy=True)
    s["sampled"] = _arg(args, kwargs, "sampled").detach().to("cpu", copy=True)
    s["num_sampled"] = _arg(args, kwargs, "num_sampled").detach().to("cpu", copy=True)
    cl = _arg(args, kwargs, "canvas").shape[1]
    s["draft"] = _arg(args, kwargs, "draft_tokens")[slot, :cl].detach().to("cpu", copy=True)
    return s


def force(args, kwargs, slot, s):
    for name in SNAP:
        _arg(args, kwargs, name)[slot].copy_(s[name])
    _arg(args, kwargs, "sampled").copy_(s["sampled"])
    _arg(args, kwargs, "num_sampled").copy_(s["num_sampled"])
    cl = s["draft"].shape[0]
    _arg(args, kwargs, "draft_tokens")[slot, :cl].copy_(s["draft"])


# ================================================================================================ items / arms
def items():
    from experiments import gate3_dg_e2e as e3
    from experiments.diffusiongemma_graphwalks_20261121.runner import request_seed
    c.sealed_guard("dg_gw45k_dev15")
    base, prep, rows = e3.gw45k_items()
    ids = c.dg_items(base["ids"])
    os.environ["GATE0_SEED_CONTEXT"] = "GraphWalks"
    out = []
    for i, qid in enumerate(ids):
        row = dict(rows[qid])
        row["_idx"] = i
        row["item_key"] = c.item_key("dg", qid)
        row["seed"] = request_seed(qid, 42)
        out.append(row)
    return base, prep, out


def tokens_of(prep, row):
    from experiments import gate3_dg_e2e as e3
    return e3.load_tokens(prep, row)


class Scorer:
    """Official GraphWalks F1 (``official_reference`` card) on the final channel, independent / production decoding
    cross-checked (``gate2s2_report.cmd_score`` path). Gold stays private."""

    def __init__(self, prep):
        from tokenizers import Tokenizer
        from transformers import AutoTokenizer
        from experiments.diffusiongemma_graphwalks_20261121.evaluator import official_reference
        from experiments.diffusiongemma_graphwalks_20261121.prepare import CARD_SHA256
        from experiments.gate1_diffusiongemma_cell import CARD
        ns = STATE["ns"]
        self.tok = AutoTokenizer.from_pretrained(ns.MODEL, local_files_only=True)
        self.fast = Tokenizer.from_file(str(Path(ns.MODEL) / "tokenizer.json"))
        self.stop = set(json.loads((Path(ns.MODEL) / "generation_config.json").read_text())["eos_token_id"])
        self.gw, _ = official_reference(CARD, CARD_SHA256)
        self.gold = json.loads((Path(prep) / "private/gold.json").read_text())

    def __call__(self, qid, ids):
        from experiments.diffusiongemma_graphwalks_20261121.evaluator import final_response
        from experiments.diffusiongemma_graphwalks_20261121.rescore import reference_response
        ind = reference_response(self.fast, ids, self.stop)
        prim = final_response(self.tok, ids, self.stop)
        if ind != prim:
            raise ValueError("independent and production final-channel decoding differ")
        res = self.gw(ind, self.gold[qid])
        return dict(score=100. * res.f1, parsed=bool(res.parsed), has_final=bool(ind))


def set_arm(worker, name):
    """Bind an arm: Gate 2S-2 grammar (``dense_piecewise``, ``allkept_fa4``, ``primal_b64``, ``sota:*@nom95``), the
    Gate 2M ``em1_b64`` (uniform Exact Mass @ B = 64, the Gate 1.8 ``uniform:64`` policy, pure pruning, r = 4) or a
    Gate 2M M4-DG ablation arm at B = 64 (frozen Gate 3 DG policy class with the ``Arm2M`` toggles)."""
    ns, r = STATE["ns"], STATE["r"]
    from experiments import gate3_dg_e2e as e3
    from experiments import gate2m_ablation as ab
    rt = worker.rt
    if name == "em1_b64":
        rt.sota_route, rt.budget_rule, rt.epsilon = None, None, None
        rt.policy = e3.make_policy("uniform:64")
        rt.budget_rule = lambda tiles, mand: min(B, tiles - mand)
        rt.mass_optional_budget = B
        worker.arm = name
        return types.SimpleNamespace(name=name, kind="em", fold=False, refresh_r=4)
    if name in ab.SPEC:
        arm = ab.make_arm(name)
        if name == "geo_full":
            return set_arm(worker, "primal_b64")
        if arm.alloc == "uniform":
            arm = replace(arm, select="fsem")
        rt.sota_route, rt.epsilon = None, None
        rt.policy = e3.fast_policy_class()(arm, kv_heads=2, fused=True)
        rt.budget_rule = lambda tiles, mand: min(B, tiles - mand)
        rt.mass_optional_budget = B
        worker.arm = name
        return types.SimpleNamespace(name=name, kind="geo", fold=arm.fold, refresh_r=arm.refresh_r)
    arm = r.set_arm(worker, name)
    kind = arm.kind
    fold = True if kind in ("geo", "allkept") else False
    return types.SimpleNamespace(name=name, kind=kind, fold=fold, refresh_r=4, arm=arm)


def expected_refresh(a, calls):
    if a.kind == "sota":
        return 5 * sum(calls)
    if a.kind == "dense":
        return None
    if a.refresh_r == 0:
        return 5 * len(calls)
    return 5 * sum((n + a.refresh_r - 1) // a.refresh_r for n in calls)


def request(worker, row, tokens, a, *, max_tokens=MAX_TOKENS):
    """One native audit request (``gate2s2_dg_runner.request`` contract; refresh schedule checked per arm)."""
    import numpy as np
    import random
    import torch
    from vllm import SamplingParams
    from experiments.diffusiongemma_graphwalks_20261121.runner import DisabledStore
    from experiments.diffusiongemma_graphwalks_20261121.prepare import digest, json_bytes
    r = STATE["r"]
    seed = row["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    params = SamplingParams(max_tokens=max_tokens, temperature=1.0, skip_special_tokens=False)
    rt = worker.rt
    rt.audit = True
    rt.reset(len(tokens))
    rt.timing_spans = []
    rt.record = None
    worker.native.STATE.update(active=True, calls=DisabledStore())
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        result = worker.model.generate([{"prompt_token_ids": tokens}], params, use_tqdm=False)[0].outputs[0]
        torch.cuda.synchronize()
    finally:
        worker.native.STATE["active"] = False
    W = time.perf_counter() - t0
    output = list(result.token_ids)
    metrics = rt.finish()
    calls = rt.canvas_calls + ([rt.call] if rt.call else [])
    counts = metrics["counts"]
    if not calls or sum(calls) != counts["N"] or len(calls) != counts["C"]:
        raise ValueError("Invalid native trajectory accounting")
    if counts["local_kept"] != counts["local_eligible"]:
        raise ValueError("Unexpected LOCAL sparsity")
    exp = expected_refresh(a, calls)
    if exp is not None and (counts["consumer_paged_calls"] != 5 * counts["N"] or counts["refresh_layer_calls"] != exp):
        raise ValueError(f"Unexpected support dispatch {counts['consumer_paged_calls']} "
                         f"{counts['refresh_layer_calls']} {exp}")
    acc = r.accounting(a, rt, counts)
    rec = dict(T=len(output), finish_reason=result.finish_reason, N=counts["N"], C=counts["C"],
               N_over_C=counts["N"] / max(counts["C"], 1), output_sha256=digest(json_bytes(output)),
               max_tokens=max_tokens, prompt_tokens=len(tokens), W_audit_seconds=W, accounting=acc,
               nonfinite_layer_calls=int(acc.get("nonfinite_layer_calls", 0) or 0))
    return rec, output


def effkv(a, acc):
    """D-062 EffKV per call over the GLOBAL scope: geo 0.25 / em 0.50 FP8 / BF16 discovery weight on the refreshed
    optional tiles; SOTA exact native rows (Gate 2S-2 rule); dense / all-kept 1.0."""
    if a.kind == "sota":
        den = acc.get("eligible_rows") or 0.
        return (0.5 * acc["read_k_rows"] + 0.5 * acc["read_v_rows"]) / den if den else None
    elig = acc.get("eligible_tiles") or 0
    if not elig:
        return None
    if a.kind == "dense":
        return 1.0
    w = {"geo": 0.25, "em": 0.50, "allkept": 0.0}[a.kind]
    return (acc.get("kept_tiles", 0) + w * acc.get("refresh_opt_tiles", 0)) / elig


def public(row, a, rec, score, **extra):
    acc = rec["accounting"]
    e = effkv(a, acc)
    elig = acc.get("eligible_tiles") or 0
    out = dict(item_key=row["item_key"], idx=row["_idx"], model="dg", arm=a.name, bin=row.get("bin"),
               problem_type=row.get("problem_type"), score=score["score"], parsed=score["parsed"],
               has_final=score["has_final"], T=rec["T"], N=rec["N"], C=rec["C"], N_over_C=rec["N_over_C"],
               finish_reason=rec["finish_reason"], output_sha256=rec["output_sha256"], max_tokens=rec["max_tokens"],
               effkv_per_call=e, effkv_per_canvas=None if e is None else e * rec["N_over_C"],
               global_skip=1 - acc.get("kept_tiles", 0) / elig if elig and a.kind != "sota" else None,
               f_refresh=(acc.get("refresh_layer_calls", 0) / acc["denoise_layer_calls"])
               if acc.get("denoise_layer_calls") else None,
               nonfinite_layer_calls=rec["nonfinite_layer_calls"], W_audit_seconds=rec["W_audit_seconds"],
               lease_hours=round(c.lease_hours(), 4), utc=c.utc())
    out.update(extra)
    return out


def capture_reads(route):
    from experiments.gate2m_runner import capture_reads as cr
    cr(route)


def omitted_of(rt, a, index, q, k, n, length):
    """Exact omitted mass ``[16, n]`` of the arm's realized read set at this GLOBAL layer call."""
    from experiments import gate2m_diag as d
    if a.kind == "dense" or a.kind == "allkept":
        return d.omitted_layer(q, k, 1.0)
    if a.kind == "sota":
        sr = rt.sota_route
        read = sr.g2m_reads.get(index)
        if read is None:
            return d.omitted_layer(q, k, 1.0)
        qb = getattr(sr.method, "qblock", 128)
        return d.omitted_layer(q, k, 1.0, read=read, qblock=qb if read.shape[1] > 1 else n, max_heads=8)
    sig = (index, length, n, rt.current_start, rt.current_end)
    keep = rt.maps[sig]["keep"]
    return d.omitted_layer(q, k, 1.0, keep=keep, units_rows=128, fold_bos=a.fold, max_heads=8)


# ================================================================================================ stages
def stage_observe(worker, rows, prep, scorer, stage, out, log):
    from experiments import gate2m_runner as gr
    import torch
    for row in rows:
        key = row["item_key"]
        if (out / "private" / (f"m1_{key}.npz" if stage == "m1" else f"m3_{key}.json")).exists():
            continue
        c.checkpoint()
        toks = tokens_of(prep, row)
        a = set_arm(worker, DENSE)
        obs = gr.Observer("dg", key, stage, c.DG_GLOBAL)
        obs.max_heads, obs.units_rows = 8, 128
        st = dict(prev=None, canvas=None)

        def handler(args, kwargs, slot, entry_commit, where, result):
            if entry_commit or STEP["obs"] is None:
                return
            st["prev"] = (where, STEP["obs"][0].reshape(-1).detach().bool().cpu())

        def hook(rt, index, q, k, v, n, length):
            canvas, call = rt.canvas, rt.call
            if stage == "m1" and canvas not in M1_CANVASES:
                return
            if index == c.DG_GLOBAL[0]:
                prev = st["prev"]
                acc_prev = prev[1][:n] if prev is not None and prev[0] == (canvas, call - 1) else \
                    torch.zeros(n, dtype=torch.bool)
                obs.begin_call(canvas, call, ~acc_prev)
            obs.layer(index, q, k, v, rt.current_start, 1.0)
            if index == c.DG_GLOBAL[-1]:
                obs.end_call()
        STEP.update(mode="observe", handler=handler)
        worker.rt.g2m_hook = hook
        t0 = time.perf_counter()
        try:
            rec, output = request(worker, row, toks, a)
        finally:
            STEP["mode"] = None
            worker.rt.g2m_hook = None
        info = obs.save(out)
        sc = scorer(row["id"], output)
        c.append_public(out / "records.jsonl", dict(item_key=key, idx=row["_idx"], model="dg", stage=stage,
                                                    N=rec["N"], C=rec["C"], T=rec["T"],
                                                    output_sha256=rec["output_sha256"], score=sc["score"],
                                                    observe_seconds=time.perf_counter() - t0,
                                                    lease_hours=round(c.lease_hours(), 4), **info))
        log(f"{stage} dg #{row['_idx']} N {rec['N']} C {rec['C']} T {rec['T']} {time.perf_counter() - t0:.0f}s "
            f"lease {c.lease_hours():.3f}h")
        gc.collect()
        torch.cuda.empty_cache()


def stage_m2(worker, rows, prep, scorer, out, log, arms=M2_ALL):
    import torch
    from experiments import gate2m_diag as d
    done_a = {(r["item_key"], r["arm"]) for r in c.load_jsonl(out / "m2a_items.jsonl")}
    done_b = {(r["item_key"], r["arm"]) for r in c.load_jsonl(out / "m2b_records.jsonl")}
    for row in rows:
        key = row["item_key"]
        if all((key, a) in done_a for a in arms) and all((key, a) in done_b for a in (DENSE,) + arms):
            continue
        c.checkpoint()
        toks = tokens_of(prep, row)
        # ---- dense record run (also the M2B dense closed-loop record)
        snaps, dense_obs, order = [], {}, []

        def rec_handler(args, kwargs, slot, entry_commit, where, result):
            snaps.append(snapshot(args, kwargs, slot))
            order.append((where, entry_commit))
            if not entry_commit and where in M2A_STATES and STEP["obs"] is not None:
                acc, top, prob = (x.reshape(-1).detach().clone() for x in STEP["obs"])
                vl = int(_arg(args, kwargs, "valid_canvas_len")[0])
                dense_obs[where] = (acc[:vl], top[:vl], prob[:vl])
        a_d = set_arm(worker, DENSE)
        STEP.update(mode="record", handler=rec_handler)
        t0 = time.perf_counter()
        try:
            rec_d, out_d = request(worker, row, toks, a_d)
        finally:
            STEP["mode"] = None
        if (key, DENSE) not in done_b:
            c.append_public(out / "m2b_records.jsonl", public(row, a_d, rec_d, scorer(row["id"], out_d)))
        log(f"m2 dg dense #{row['_idx']} N {rec_d['N']} C {rec_d['C']} T {rec_d['T']} steps {len(snaps)} "
            f"{time.perf_counter() - t0:.0f}s")
        # ---- forced replays (M2A)
        for name in arms:
            if (key, name) in done_a:
                continue
            c.checkpoint()
            a = set_arm(worker, name)
            if a.kind == "sota":
                capture_reads(worker.rt.sota_route)
            pos = dict(i=0, mismatch=0)
            om_layers = []
            steps = []

            def rp_handler(args, kwargs, slot, entry_commit, where, result, a=a):
                i = pos["i"]
                if i >= len(snaps) or order[i] != (where, entry_commit):
                    pos["mismatch"] += 1
                    raise RuntimeError(f"forced replay lost alignment at step {i}: {where} vs "
                                       f"{order[i] if i < len(order) else None}")
                if not entry_commit and where in dense_obs and STEP["obs"] is not None:
                    acc_d, top_d, prob_d = dense_obs[where]
                    vl = acc_d.shape[0]
                    acc_s, top_s, prob_s = (x.reshape(-1)[:vl] for x in STEP["obs"])
                    lp = result.reshape(-1, result.shape[-1])[:vl].float().log_softmax(-1)
                    ps_argd = lp.gather(-1, top_d[:, None].to(lp.device))[:, 0].exp()
                    allrows = torch.ones(vl, dtype=torch.bool, device=acc_s.device)
                    m = d.step_metrics(prob_d.to(acc_s.device), top_d.to(acc_s.device), prob_d.to(acc_s.device),
                                       prob_s, top_s, ps_argd, allrows, acc_d.to(acc_s.device), acc_s)
                    m.update(d.rmax_summary(list(om_layers)))
                    steps.append(dict(arm=a.name, canvas=where[0], call=where[1], step=len(steps), **m))
                    del lp
                om_layers.clear()
                force(args, kwargs, slot, snaps[i])
                pos["i"] = i + 1

            def hook(rt, index, q, k, v, n, length, a=a):
                if (rt.canvas, rt.call) in dense_obs:
                    om_layers.append(omitted_of(rt, a, index, q, k, n, length))
            STEP.update(mode="replay", handler=rp_handler)
            worker.rt.g2m_hook = hook
            t1 = time.perf_counter()
            try:
                rec_r, out_r = request(worker, row, toks, a)
            finally:
                STEP["mode"] = None
                worker.rt.g2m_hook = None
            same = rec_r["output_sha256"] == rec_d["output_sha256"] and pos["i"] == len(snaps)
            if not same:
                raise RuntimeError(f"forced replay of {name} did not reproduce the dense trajectory")
            for s_ in steps:
                c.append_public(out / "m2a_steps.jsonl", dict(item_key=key, idx=row["_idx"], model="dg", **s_))
            c.append_public(out / "m2a_items.jsonl", dict(item_key=key, idx=row["_idx"], model="dg", arm=name,
                                                          steps=len(steps), sample_steps=len(snaps),
                                                          replay_reproduces_dense=same,
                                                          seconds=time.perf_counter() - t1))
            log(f"m2a dg {name} #{row['_idx']} steps {len(steps)} {time.perf_counter() - t1:.0f}s "
                f"lease {c.lease_hours():.3f}h")
            gc.collect()
            torch.cuda.empty_cache()
        del snaps
        # ---- closed-loop (M2B)
        for name in arms:
            if (key, name) in done_b:
                continue
            c.checkpoint()
            a = set_arm(worker, name)
            t1 = time.perf_counter()
            rec, output = request(worker, row, toks, a)
            c.append_public(out / "m2b_records.jsonl", public(row, a, rec, scorer(row["id"], output)))
            log(f"m2b dg {name} #{row['_idx']} N {rec['N']} C {rec['C']} T {rec['T']} "
                f"{time.perf_counter() - t1:.0f}s lease {c.lease_hours():.3f}h")
            gc.collect()
            torch.cuda.empty_cache()


def stage_m4dg(worker, rows, prep, scorer, out, log, max_tokens):
    import torch
    done = {(r["item_key"], r["arm"]) for r in c.load_jsonl(out / "records.jsonl")}
    guard = dict(stopped_at=None, rule=f"item-boundary stop at lease >= {c.M4DG_STOP_HOURS} h")
    for row in rows:
        if c.lease_hours() >= c.M4DG_STOP_HOURS:
            guard["stopped_at"] = dict(idx=row["_idx"], lease_hours=round(c.lease_hours(), 4))
            log(f"m4dg guard stop before #{row['_idx']}")
            break
        key = row["item_key"]
        toks = tokens_of(prep, row)
        for name in M4DG_ARMS:
            if (key, name) in done:
                continue
            c.checkpoint()
            a = set_arm(worker, name)
            a.name = name
            rec, output = request(worker, row, toks, a, max_tokens=max_tokens)
            c.append_public(out / "records.jsonl", public(row, a, rec, scorer(row["id"], output)))
            log(f"m4dg {name} #{row['_idx']} N {rec['N']} T {rec['T']} lease {c.lease_hours():.3f}h")
            gc.collect()
            torch.cuda.empty_cache()
    c.write_public(out / "item_guard.json", guard)
    return guard


# ================================================================================================ main
def cmd_run(args):
    os.umask(0o077)
    proto = c.read(c.PROTOCOL)
    assert proto.get("status") == "frozen", "Gate 2M runs require the frozen protocol"
    stages = [s for s in STAGES if s in args.stages]
    start_h = c.lease_hours()
    m4dg_allowed = start_h < c.M4DG_MAX_START_HOURS
    c.checkpoint()
    ns, r = bound()
    binding = r.setup()
    base, prep, rows = items()
    if args.limit:
        rows = rows[:args.limit]
    import torch
    from scripts.llada_value_compile_gate import Gate
    logf = c.private_dir(c.PRIVATE / "logs") / f"dg_{int(time.time())}.log"

    def log(msg):
        line = f"[{c.utc()}] {msg}"
        print(line, flush=True)
        with open(logf, "a") as f:
            f.write(line + "\n")
    rdir = c.RECEIPTS / ("smoke" if args.smoke else "runs")
    rec = dict(gate="2M", model="dg", stages=stages, smoke=bool(args.smoke), **c.git_identity(),
               started_utc=c.utc(), lease_hours_start=round(start_h, 4),
               m4dg_rule=f"M4-DG only if lease < {c.M4DG_MAX_START_HOURS} h at process start (after SDAR + LLaDA "
                         f"M4); item-boundary stop at >= {c.M4DG_STOP_HOURS} h",
               m4dg_allowed=m4dg_allowed,
               fa4_binding={k: binding[k] for k in ("FIX_51994", "FA4_LOCAL_FIX") if k in binding},
               cohort="GW-45K dev15 (exposed; Gate 3 / Study 1d protocol), gw-639 + first 2 other ids",
               max_tokens=MAX_TOKENS, enable_thinking=True, mode="PIECEWISE", global_layers=list(c.DG_GLOBAL),
               read_only=c.read_only_clean()["unchanged"])
    status = "complete"
    t0 = time.time()
    with torch.inference_mode(), Gate() as gate:
        worker, runner, gqa = build_worker()
        rec.update(build_seconds=round(time.time() - t0, 1), captures_after_build=worker.capture_count,
                   sampler_observer=STATE.get("sampler_receipt"), resident="ResidentPagedFA4")
        log(f"built PIECEWISE in {time.time() - t0:.0f}s lease {c.lease_hours():.3f}h")
        scorer = Scorer(prep)
        try:
            for st in stages:
                out = stage_dir(st, args.smoke)
                out.mkdir(parents=True, exist_ok=True)
                c.private_dir(out / "private")
                t1 = time.perf_counter()
                if st in ("m1", "m3"):
                    stage_observe(worker, rows, prep, scorer, st, out, log)
                elif st == "m2":
                    stage_m2(worker, rows, prep, scorer, out, log,
                             arms=tuple(args.arms) if args.arms else M2_ALL)
                else:
                    if not m4dg_allowed:
                        c.write_public(out / "skipped.json", dict(gate="2M", stage="m4dg", skipped=True,
                                                                  lease_hours_at_start=round(start_h, 4),
                                                                  rule=rec["m4dg_rule"], utc=c.utc()))
                        log(f"m4dg skipped (lease {start_h:.3f}h at process start)")
                        continue
                    _, _, all_rows = items()
                    rows_m4 = all_rows if not args.limit else all_rows[:args.limit]
                    rows_m4 = full_dev15(prep, base) if not args.smoke else rows_m4
                    rec["m4dg_guard"] = stage_m4dg(worker, rows_m4, prep, scorer, out, log, args.m4dg_max_tokens)
                c.write_public(out / "stage_complete.json", dict(gate="2M", stage=st, model="dg", utc=c.utc(),
                                                                 lease_hours=round(c.lease_hours(), 4),
                                                                 stage_seconds=time.perf_counter() - t1,
                                                                 **c.git_identity()))
                log(f"stage {st} dg complete in {time.perf_counter() - t1:.0f}s lease {c.lease_hours():.3f}h")
        except TimeoutError as e:
            status = f"cutoff: {e}"
            log(status)
        rec["gate_final"] = gate.snapshot()
    rec.update(status=status, finished_utc=c.utc(), lease_hours_end=round(c.lease_hours(), 4))
    c.write_public(rdir / f"binding_dg_{int(time.time())}.json", c.scrub_paths(rec))
    log(f"process dg {status}")
    sys.stdout.flush()
    os._exit(0 if status == "complete" else 4)


def full_dev15(prep, base):
    """All 15 exposed GW-45K dev15 rows in protocol order (M4-DG)."""
    from experiments import gate3_dg_e2e as e3
    from experiments.diffusiongemma_graphwalks_20261121.runner import request_seed
    _, _, rows = e3.gw45k_items()
    out = []
    for i, qid in enumerate(base["ids"]):
        row = dict(rows[qid])
        row.update(_idx=i, item_key=c.item_key("dg", qid), seed=request_seed(qid, 42))
        out.append(row)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    r.add_argument("--arms", nargs="*", default=None)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--smoke", action="store_true")
    r.add_argument("--m4dg-max-tokens", type=int, default=MAX_TOKENS)
    args = p.parse_args(argv)
    cmd_run(args)


if __name__ == "__main__":
    main()
