"""Gate 2D (D-081) DiffusionGemma-26B-A4B GPU runner (exposed dev cohorts only).

The Gate 2S-2 live runtime is reused unchanged (``gate2s2_dg_runner.setup`` / ``install_runtime``: pinned interpreter
+ overlay, ``FA4_LOCAL_FIX=1`` / ``FIX_51994=1`` asserted, native sampler / stopping, canvas 256, Gate 3
``ResidentPagedFA4`` consumer, vLLM PIECEWISE). A runtime subclass forwards the frozen native-sampler observation
(``diffusiongemma_fresh_20261113.sampler``: ``eb_mask``, argmax, top-1 probability; installed once per process, no
RNG added) to the Gate 2D observer; a thin wrapper of the compiled sample step records the pre-step canvas hash.

Arms: ``allkept_fa4`` (Gate 2S-2 grammar), ``fix@<s>`` and the dynamic ``d1`` / ``d2`` / ``d12`` controllers through
``gate2d_policy.make_policy_dg`` on the Gate 3 ``Policy3DG`` (frozen kernels; ``fix@95`` = Gate 2S-4 ``geo@95``).

Cohorts: ``gw45k`` = GW-45K dev15 (Study 1d exposed protocol, native output limit 32768, GraphWalks seed law);
``lbv2`` = the previously examined Gate 2S-2 / 2S-4 ``dg_lbv2_strat60`` render (interleaved s, m, l; the first ``n``
rows; cap 8192; frozen historical seed law).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import re
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2d_common as c  # noqa: E402
from experiments import gate2d_control as ctl  # noqa: E402

STATE = {}
GW_MAX_TOKENS = 32768
ARG_POS = dict(decode_slots=1, valid_canvas_len=4, canvas=5, is_encoder_phase=8)


def arm_dir(name):
    from experiments.gate2d_runner import arm_dir as ad
    return ad(name)


# ================================================================================================ binding
def bound():
    from experiments import gate2s2_common as g
    from experiments import gate2s2_dg_runner as r
    import types
    ns = types.ModuleType("gate2d_bound_gate2s2_common")
    ns.__dict__.update({k: v for k, v in vars(g).items() if not k.startswith("__")})
    ns.__dict__.update(
        STUDY=c.STUDY, LEASE=c.LEASE, PRIVATE=c.PRIVATE, PRIVATE_CACHE=c.PRIVATE_CACHE, PROTOCOL=c.PROTOCOL,
        S0=c.PHASE1, S1=c.PHASE1, S2=c.PHASE1, S3=c.PHASE1, S4=c.PHASE1, S5=c.PHASE1, FINAL=c.FINAL,
        QUEUE=c.STUDY / "queue", SHARDS=c.PRIVATE / "dg_shards", REAL_MAPS=c.PRIVATE / "dg_maps",
        TARGET_HOURS=c.TARGET_HOURS[1], WORKER_CUTOFF_HOURS=c.SOFT_CUTOFF_HOURS, HARD_CAP_HOURS=c.HARD_CAP_HOURS,
        sealed_guard=c.sealed_guard, lease_hours=c.lease_hours,
        checkpoint=lambda stop_hours=c.SOFT_CUTOFF_HOURS: c.checkpoint(stop_hours), bind_caches=c.bind_caches,
        read_only_clean=c.read_only_clean, git_identity=c.git_identity, gate2d=True)
    r.c = ns
    STATE.update(ns=ns, r=r)
    return ns, r


def build_worker():
    ns, r = STATE["ns"], STATE["r"]
    runner, gqa = r.install_runtime()
    from experiments.diffusiongemma_longbench_20261117 import runtime
    from experiments.gate3_dg_consumer import ResidentPagedFA4
    base = runtime.Runtime

    class G2DRuntime(base):
        def after_sampler(self, accepted, top, prob):
            obs = STATE.get("obs")
            if obs is not None and self.phase == "denoise":
                obs.step(accepted, top, prob, self.canvas, self.call)
            return super().after_sampler(accepted, top, prob)

    runtime.Runtime = G2DRuntime
    worker = runner.Worker(ns.LEASE, ns.DENSE_PW, 0., 128)
    worker.rt.resident = ResidentPagedFA4()
    worker.rt.parity = []
    worker.rt.hook_calls = None
    STATE["sampler_receipt"] = install_sampler(worker) if STATE.get("observer", True) else dict(observer=None)
    return worker, runner, gqa


def install_sampler(worker):
    """Install the frozen fresh-sampler observer once (before any arm) + a pre-step canvas-hash wrapper."""
    from vllm.model_executor.models import diffusion_gemma as dg
    from experiments.diffusiongemma_fresh_20261113 import sampler
    observed = dg._compiled_sample_step
    if observed.__name__ == "wrapped" and "fresh" in observed.__code__.co_filename:
        receipt = dict(observer="diffusiongemma_fresh_20261113.sampler (inherited install)")
    else:
        receipt = dict(sampler.install(worker.rt.after_sampler),
                       observer="diffusiongemma_fresh_20261113.sampler (installed by Gate 2D once per process)")
        observed = dg._compiled_sample_step
    receipt.update(no_rng_added=True, gate2d_wrapper="pre-step canvas hash; compiled step unchanged")

    def arg(args, kwargs, name):
        pos = ARG_POS[name]
        return args[pos] if len(args) > pos else kwargs[name]

    def step(*args, **kwargs):
        obs = STATE.get("obs")
        if obs is not None:
            slots = arg(args, kwargs, "decode_slots")
            assert slots.numel() == 1, "Gate 2D sampler hook expects one request"
            slot = int(slots[0])
            vl = int(arg(args, kwargs, "valid_canvas_len")[slot])
            obs.pre = dict(ids=arg(args, kwargs, "canvas")[slot, :vl].tolist(), vl=vl,
                           enc=bool(arg(args, kwargs, "is_encoder_phase")[slot]))
        return observed(*args, **kwargs)
    dg._compiled_sample_step = step
    return receipt


# ================================================================================================ cohorts
def gw45k_rows(seed_base=42):
    """GW-45K dev15 rows. ``seed_base`` != 42 is a seed replicate (new native-sampler draw on the same exposed items):
    its item keys carry ``:s<base>`` so replicates never pair with, or overwrite, the seed-42 records."""
    from experiments import gate3_dg_e2e as e3
    from experiments.diffusiongemma_graphwalks_20261121.runner import request_seed
    c.sealed_guard("dg_gw45k_dev15")
    base, prep, rows = e3.gw45k_items()
    os.environ["GATE0_SEED_CONTEXT"] = "GraphWalks"
    out = []
    for i, qid in enumerate(base["ids"]):
        row = dict(rows[qid])
        key = c.item_key("dg", qid) + ("" if seed_base == 42 else f":s{seed_base}")
        row.update(_idx=i, item_key=key, seed=request_seed(qid, seed_base), cohort="gw45k", seed_base=seed_base,
                   stratum=row.get("problem_type") or row.get("bin"), max_tokens=GW_MAX_TOKENS, _qid=qid)
        out.append(row)
    return out, prep


def lbv2_rows(n):
    from experiments import gate2s2_cohorts as co
    c.sealed_guard("dg_lbv2_strat60")
    rows = co.load("dg_lbv2_strat60", gold=True)
    out = []
    for r in rows[:n]:
        row = dict(r)
        row.update(item_key=c.item_key("dg", r["id"]), seed=int(r["rng_seed"]), cohort="lbv2", stratum=r["length"],
                   max_tokens=int(r["budget"]), _gold=r["gold"], _qid=r["id"])
        out.append(row)
    return out


def tokens_of(row, prep=None):
    if row["cohort"] == "gw45k":
        from experiments import gate3_dg_e2e as e3
        return e3.load_tokens(prep, row)
    from experiments import gate2s2_cohorts as co
    return co.tokens_of(row)


class Scorer:
    """GW-45K: official GraphWalks F1 on the final channel (independent / production decoding cross-checked, the Gate
    2M rule); LBv2: ``dg_final_response`` + ``v31_official.lb_extract_answer`` (the Gate 2S-4 rule). Gold private."""

    def __init__(self, prep):
        from tokenizers import Tokenizer
        from transformers import AutoTokenizer
        ns = STATE["ns"]
        self.tok = AutoTokenizer.from_pretrained(ns.MODEL, local_files_only=True)
        self.fast = Tokenizer.from_file(str(Path(ns.MODEL) / "tokenizer.json"))
        self.stop = set(json.loads((Path(ns.MODEL) / "generation_config.json").read_text())["eos_token_id"])
        self.gw = self.gold = None
        if prep is not None:
            from experiments.diffusiongemma_graphwalks_20261121.evaluator import official_reference
            from experiments.diffusiongemma_graphwalks_20261121.prepare import CARD_SHA256
            from experiments.gate1_diffusiongemma_cell import CARD
            self.gw, _ = official_reference(CARD, CARD_SHA256)
            self.gold = json.loads((Path(prep) / "private/gold.json").read_text())

    def __call__(self, row, ids):
        if row["cohort"] == "gw45k":
            from experiments.diffusiongemma_graphwalks_20261121.evaluator import final_response
            from experiments.diffusiongemma_graphwalks_20261121.rescore import reference_response
            ind = reference_response(self.fast, ids, self.stop)
            prim = final_response(self.tok, ids, self.stop)
            if ind != prim:
                raise ValueError("independent and production final-channel decoding differ")
            res = self.gw(ind, self.gold[row["_qid"]])
            return 100. * res.f1, bool(res.parsed)
        from experiments.gate2s2_report import dg_final_response
        from scripts.v31_official import lb_extract_answer
        text = dg_final_response(self.tok.decode(ids, skip_special_tokens=False), True)
        pred = lb_extract_answer(text)
        return 100. * (pred == row["_gold"]), pred is not None


# ================================================================================================ observer
class Observer:
    """Per (item, arm): native sampler observation of every denoising call (valid canvas rows only); entry-commit
    sampler steps are recorded but neither chained as history nor fed to the controller."""

    def __init__(self, controller):
        self.ctrl = controller
        self.steps, self.private = [], []
        self.prev, self.cur_canvas, self.pre = None, None, None

    def step(self, accepted, top, prob, canvas, call):
        pre, self.pre = self.pre or {}, None
        vl = pre.get("vl")
        if vl is not None:
            accepted, top, prob = (x.reshape(-1)[:vl] for x in (accepted, top, prob))
        if canvas != self.cur_canvas:
            self.cur_canvas, self.prev = canvas, None
        enc = bool(pre.get("enc", False))
        summ, priv = ctl.dg_step_stats(accepted, top, prob, None if enc else self.prev, canvas_ids=pre.get("ids"))
        summ.update(c=int(canvas), t=int(call), enc=enc)
        priv.update(c=int(canvas), t=int(call), enc=enc)
        self.steps.append(summ)
        self.private.append(priv)
        if enc:
            return
        self.prev = priv
        if self.ctrl is not None:
            self.ctrl.on_step(summ)


# ================================================================================================ arms
def set_arm(worker, name):
    from experiments import gate1_13_policy as p13
    from experiments import gate3_dg_e2e as e3
    from experiments import gate2d_policy as gp
    from experiments.gate1_bvsa_selectors import prefix_budget
    r = STATE["r"]
    rt = worker.rt
    base = name.split("#")[0]
    if base == "allkept_fa4":
        r.set_arm(worker, "allkept_fa4")
        return None, "allkept"
    if base == STATE["ns"].DENSE_PW:                     # matched native dense (no sparse route at all)
        r.set_arm(worker, base)
        return None, "dense"
    ctrl = ctl.build(name.split("#")[0], "dg", c.DG_GLOBAL)
    tier = ctrl.tier if ctrl.family == "fixed" else 0.95
    rt.sota_route, rt.epsilon = None, None
    pol = gp.make_policy_dg(e3.fast_policy_class(), ctrl, c.DG_GLOBAL)
    rt.policy = pol(p13.parse_arm113(STATE["ns"].PRIMAL), kv_heads=2, fused=True)
    rt.budget_rule = lambda tiles, mand: prefix_budget(tiles, mand, tier)
    rt.mass_optional_budget = 128
    worker.arm = name
    return ctrl, "geo"


def request(worker, row, tokens, kind):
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
    params = SamplingParams(max_tokens=row["max_tokens"], temperature=1.0, skip_special_tokens=False)
    rt = worker.rt
    rt.audit = True
    rt.reset(len(tokens))
    rt.timing_spans = []
    rt.record = None
    worker.native.STATE.update(active=True, calls=DisabledStore())
    torch.cuda.reset_peak_memory_stats()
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
    metrics.update(worker.timing.finish(rt))
    calls = rt.canvas_calls + ([rt.call] if rt.call else [])
    counts = metrics["counts"]
    if not calls or sum(calls) != counts["N"] or len(calls) != counts["C"]:
        raise ValueError("Invalid native trajectory accounting")
    if counts["local_kept"] != counts["local_eligible"]:
        raise ValueError("Unexpected LOCAL sparsity")
    if kind != "dense" and counts["consumer_paged_calls"] != 5 * counts["N"]:
        raise ValueError("Unexpected consumer dispatch")
    arm = type("A", (), dict(kind=kind))()
    acc = r.accounting(arm, rt, counts)
    rec = dict(T=len(output), finish_reason=result.finish_reason, N=counts["N"], C=counts["C"],
               N_over_C=counts["N"] / max(counts["C"], 1), canvas_calls=calls,
               output_sha256=digest(json_bytes(output)), max_tokens=row["max_tokens"], prompt_tokens=len(tokens),
               W_audit_seconds=W, accounting=acc, nonfinite_layer_calls=int(acc.get("nonfinite_layer_calls", 0) or 0),
               refresh_layer_calls=counts.get("refresh_layer_calls"), peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
    return rec, output


def effkv(kind, acc):
    elig = acc.get("eligible_tiles") or 0
    if not elig:
        return None
    if kind in ("allkept", "dense"):
        return 1.0
    w = {"geo": 0.25}[kind]
    return (acc.get("kept_tiles", 0) + w * acc.get("refresh_opt_tiles", 0)) / elig


# ================================================================================================ run
def cmd_run(args):
    os.umask(0o077)
    c.sealed_guard(args.out, *args.cohorts)
    out = Path(args.out).resolve()
    assert out.is_relative_to(c.STUDY), out
    proto = json.loads(c.PROTOCOL.read_text())
    assert proto.get("status") == "frozen", "Gate 2D runs require the frozen protocol"
    c.checkpoint()
    ns, r = bound()
    STATE["observer"] = not args.no_observer
    binding = r.setup()
    import torch
    from scripts.llada_value_compile_gate import Gate
    logf = c.private_dir(c.PRIVATE / "logs") / f"{out.name}_dg_{int(time.time())}.log"

    def log(msg):
        line = f"[{c.utc()}] {msg}"
        print(line, flush=True)
        with open(logf, "a") as f:
            f.write(line + "\n")
    cohorts, prep = {}, None
    for name in args.cohorts:
        if name == "gw45k":
            rows, prep = gw45k_rows(args.gw_seed_base)
            cohorts[name] = rows
        elif name == "lbv2":
            cohorts[name] = lbv2_rows(args.lbv2_n)
        else:
            raise SystemExit(f"unknown cohort {name}")
    if prep is None:
        from experiments import gate3_dg_e2e as e3
        _, prep, _ = e3.gw45k_items()
    rec0 = dict(gate="2D", model="dg", out=c.rel(out), arms=list(args.arms), cohorts={k: len(v) for k, v in cohorts.items()},
                **c.git_identity(), started_utc=c.utc(), lease_hours_start=round(c.lease_hours(), 4),
                fa4_binding={k: binding[k] for k in ("FIX_51994", "FA4_LOCAL_FIX") if k in binding},
                mode="PIECEWISE", enable_thinking=True, global_layers=list(c.DG_GLOBAL),
                read_only=c.read_only_clean()["unchanged"])
    status = "complete"
    t0 = time.time()
    with torch.inference_mode(), Gate() as gate:
        worker, runner, gqa = build_worker()
        rec0.update(build_seconds=round(time.time() - t0, 1), sampler_observer=STATE.get("sampler_receipt"),
                    resident="ResidentPagedFA4")
        log(f"built PIECEWISE in {time.time() - t0:.0f}s lease {c.lease_hours():.3f}h")
        scorer = Scorer(prep)
        try:
            for cname, rows in cohorts.items():
                sub = f"dg_{cname}" + ("" if cname != "gw45k" or args.gw_seed_base == 42 else f"_s{args.gw_seed_base}")
                rows = [rows[i] for i in args.items] if args.items else rows
                rows = rows[:args.limit] if args.limit else rows
                shard_root = c.private_dir(c.PRIVATE / "shards" / c.run_key(out) / sub)
                for row in rows:
                    idx = row["_idx"]
                    pending = [a for a in args.arms if not (shard_root / arm_dir(a) / f"item_{idx:03d}.json").exists()]
                    if not pending:
                        continue
                    c.checkpoint(args.stop_hours)
                    toks = tokens_of(row, prep)
                    t_item = time.perf_counter()
                    line = {}
                    for a in pending:
                        ctrl, kind = set_arm(worker, a)
                        obs = Observer(ctrl)
                        STATE["obs"] = obs
                        try:
                            rec, output = request(worker, row, toks, kind)
                        finally:
                            STATE["obs"] = None
                        score, parsed = scorer(row, output)
                        pol = worker.rt.policy if kind == "geo" else None
                        glog = list(getattr(pol, "g2d_log", []) or [])
                        tiers = [e["tier"] for e in glog]
                        acc = rec["accounting"]
                        ek = effkv(kind, acc)
                        pub = dict(item_key=row["item_key"], idx=idx, gate="2D", model="dg", cohort=cname,
                                   stratum=row.get("stratum"), arm=a, kind=kind, score=score, parsed=parsed,
                                   effkv_per_call=ek, effkv_per_canvas=None if ek is None else ek * rec["N_over_C"],
                                   skip=1 - acc["kept_tiles"] / acc["eligible_tiles"] if acc.get("eligible_tiles") else None,
                                   controller=ctrl.describe() if ctrl else dict(name=a.split("#")[0], family="control"),
                                   refreshes=len(glog), forced_refreshes=int(getattr(pol, "g2d_forced_calls", 0) or 0),
                                   vetoed_refreshes=int(getattr(pol, "g2d_vetoed", 0) or 0),
                                   mean_B=sum(e["B"] for e in glog) / len(glog) if glog else None,
                                   mean_tier=(sum(t for t in tiers if isinstance(t, float)) / len(tiers)) if tiers else None,
                                   steps_observed=len(obs.steps), lease_hours=round(c.lease_hours(), 4),
                                   **{k: v for k, v in rec.items() if k != "canvas_calls"},
                                   block_calls=rec["canvas_calls"], **{f"ctrl_{k}": v for k, v in (ctrl.end_request() if ctrl else {}).items()})
                        shard = dict(item=row["_qid"], idx=idx, output_ids=output, public=pub, steps=obs.private,
                                     step_summary=obs.steps, refresh_log=glog,
                                     trace=ctrl.trace if ctrl is not None else None)
                        c.write_private(shard_root / arm_dir(a) / f"item_{idx:03d}.json", shard)
                        c.append_public(out / sub / arm_dir(a) / "records.jsonl", pub)
                        line[a] = (round(score, 1), rec["N"], rec["C"], rec["T"], round(ek or 0, 4), pub["forced_refreshes"])
                        worker.rt.policy = None
                        gc.collect()
                        torch.cuda.empty_cache()
                    log(f"{sub} #{idx} {row.get('stratum')} P={len(toks)} arms={time.perf_counter() - t_item:.1f}s "
                        f"lease={c.lease_hours():.3f}h " + json.dumps(line))
        except TimeoutError as e:
            status = f"cutoff: {e}"
            log(status)
        rec0["gate_final"] = gate.snapshot()
    rec0.update(status=status, finished_utc=c.utc(), lease_hours_end=round(c.lease_hours(), 4))
    c.write_public(c.RECEIPTS / f"binding_{out.name}_dg_{int(time.time())}.json", c.scrub_paths(rec0))
    log(f"process dg {status}")
    sys.stdout.flush()
    os._exit(0 if status == "complete" else 4)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--cohorts", nargs="+", default=["gw45k"])
    r.add_argument("--arms", nargs="+", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--items", type=int, nargs="*", default=None)
    r.add_argument("--lbv2-n", type=int, default=24)
    r.add_argument("--gw-seed-base", type=int, default=42, help="GW-45K seed replicate (42 = the frozen seed law)")
    r.add_argument("--stop-hours", type=float, default=c.SOFT_CUTOFF_HOURS)
    r.add_argument("--no-observer", action="store_true", help="diagnostic: do not install the sampler observer")
    args = p.parse_args(argv)
    {"run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
