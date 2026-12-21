"""Gate 2I (D-092) live DiffusionGemma-26B-A4B runner (vLLM PIECEWISE, ``FIX_51994=1``, ``FA4_LOCAL_FIX=1``, native
sampler and stopping, canvas 256, Gate 3 ``ResidentPagedFA4`` consumer).

``dev``     Stage 2 exposed cohorts (gw45k, lbv1, lbv2).
``unseen``  Stage 3 Gate 2S-2 / 2S-4 panels (Stage 2 lock required).

Every sparse arm (``fix@95`` included) runs through ``gate2i_policy.make_policy_dg``, so arms differ only in the
schedule. ``audit`` passes count tiles and record refresh traces; ``clean`` passes (``--clean-arms``) use the same
kernels without a single CPU-GPU synchronization, at the locked 1755 MHz SM clock, after a discarded warm-up request
per arm; a clean pass that captured, compiled or retried an allocation is discarded and repeated.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2i_common as c  # noqa: E402
from experiments import gate2i_policy as gp  # noqa: E402
from experiments.gate2h_runner import arm_dir  # noqa: E402

CONTROLS = ("allkept_fa4", "dense_piecewise")
BRIDGE = ("dense_piecewise", "primal_b64")          # Gate 2S-2 clean arms repeated to bridge its published wall clock
REFERENCE = {
    "dg_ruler32k": c.GATE2S2 / "stage1_ruler32k/attempt001/dg_ruler32k",
    "dg_ruler128k": c.GATE2S2 / "stage2_ruler128k/attempt001/dg_ruler128k",
    "dg_gw90k": c.GATE2S2 / "stage3_gw90k/attempt001/dg_gw90k",
    "dg_lbv2_strat60": c.GATE2S4 / "merged/attempt001/dg_lbv2_strat60",
}
WARM_TOKENS = 1024


class MaskState:
    """Device-side "never accepted in this canvas" flags of the 256 canvas rows, updated by the native sampler's own
    acceptance mask (extra return value of the compiled step; no RNG, no synchronization)."""

    def __init__(self, torch):
        self.torch, self.canvas, self.live = torch, None, None
        self.steps = 0

    def reset(self):
        self.canvas, self.steps = None, 0

    def step(self, accepted, canvas):
        torch = self.torch
        a = accepted.reshape(-1)[:256].ne(0)
        if self.live is None:
            self.live = torch.ones((1, 256), dtype=torch.uint8, device=a.device)
        if canvas != self.canvas:
            self.canvas = canvas
            self.live.fill_(1)
        self.live[0, :a.numel()] *= (~a).to(torch.uint8)
        self.steps += 1

    def rows(self, n, canvas, device):
        if self.live is None or canvas != self.canvas:                 # first call of the canvas: every row masked
            if self.live is None:
                self.live = self.torch.ones((1, 256), dtype=self.torch.uint8, device=device)
            self.live.fill_(1)
            self.canvas = canvas
        return self.live[:, :n]


def install_hooks(worker, torch):
    """Acceptance-mask update and the Gate 2I GLOBAL-layer attention path on the live runtime object."""
    rt = worker.rt
    mask = MaskState(torch)
    native_attention = rt.attention
    native = worker.native

    def after_sampler(accepted, top, prob):
        if native.STATE.get("active") and rt.phase == "denoise" and rt.policy is not None:
            mask.step(accepted, rt.canvas)

    def attention(impl, layer, query, key, value, cache, md, output, *a, **kw):
        pol = rt.policy
        if rt.phase != "denoise" or getattr(pol, "g2i_spec", None) is None:
            return native_attention(impl, layer, query, key, value, cache, md, output, *a, **kw)
        index = int(re.search(r"layers\.(\d+)\.", layer.layer_name).group(1))
        if index not in c.DG_GLOBAL:
            return None
        n, length = md.num_actual_tokens, rt.length
        assert impl.head_size == 512 and impl.num_heads == 16 and impl.num_kv_heads == 2 and impl.scale == 1.
        assert impl.logits_soft_cap in (None, 0.)
        table = md.block_table[0]
        q = query[:n].transpose(0, 1)
        keep, kind = pol.step(index, q, cache, table, length, rt.current_start, rt.current_end, rt.call,
                              mask.rows(n, rt.canvas, query.device), rt.resident, rt.consumer_splits(impl, query, md),
                              audit=rt.audit)
        if rt.audit:
            rt.counts["consumer_paged_calls"] += 1
            rt.counts["consumer_fa4_launches"] += 1
            if kind == "held":
                rt.counts["held_layer_calls"] += 1
                rt.g2i_entry[index]["held"] += 1
            else:
                tiles, m0 = math.ceil(length / 64), rt.current_start // 64
                j = torch.arange(tiles, device=query.device)
                e = dict(keep=keep, layer=index, length=length, nquery=n, current_start=rt.current_start,
                         current_end=rt.current_end, canvas=rt.canvas, first=int(rt.call == 1),
                         history=int(rt.call > 1), held=0, mandatory=j >= m0)
                rt.entries.append(e)
                rt.g2i_entry[index] = e
                rt.counts["refresh_layer_calls"] += 1
        rt.resident.held(index, query, cache, table, output, n)
        if rt.audit:
            bad = (~torch.isfinite(output[:n])).any().to(torch.int64)
            rt.nonfinite_dev = bad if rt.nonfinite_dev is None else rt.nonfinite_dev + bad
        return output

    rt.g2i_entry = {}
    rt.after_sampler = after_sampler
    rt.attention = attention
    return mask


def set_arm(worker, r, arm):
    """Bind one arm; policy objects (and their static buffers) are reused across requests."""
    from experiments import gate1_13_policy as p13
    from experiments import gate3_dg_e2e as e3
    rt = worker.rt
    if arm in CONTROLS + BRIDGE:
        return r.set_arm(worker, arm).kind
    cache = worker.__dict__.setdefault("g2i_policies", {})
    if arm not in cache:
        cls = gp.make_policy_dg(e3.fast_policy_class(), gp.parse(arm))
        cache[arm] = cls(p13.parse_arm113("geo:2:disc=fast"), kv_heads=2, fused=True)
    rt.sota_route, rt.epsilon, rt.budget_rule = None, None, None
    rt.policy = cache[arm]
    rt.mass_optional_budget = 128
    worker.arm = arm
    return "geo"


def request(worker, r, tokens, *, kind, seed, max_tokens, clean):
    """One native request (the Gate 2S-2 request contract)."""
    import numpy as np
    import torch
    from torch._dynamo.utils import counters
    from vllm import SamplingParams
    from experiments.diffusiongemma_graphwalks_20261121.runner import DisabledStore
    from experiments.diffusiongemma_graphwalks_20261121.prepare import digest, json_bytes
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    params = SamplingParams(max_tokens=max_tokens, temperature=1.0, skip_special_tokens=False)
    rt = worker.rt
    rt.audit = not clean
    rt.reset(len(tokens))
    rt.timing_spans, rt.record, rt.g2i_entry = [], None, {}
    worker.g2i_mask.reset()
    worker.native.STATE.update(active=True, calls=DisabledStore())
    st = torch.cuda.memory_stats()
    before = (worker.capture_count, worker.jit_count, sum(counters["stats"].values()), st["num_alloc_retries"])
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        result = worker.model.generate([{"prompt_token_ids": tokens}], params, use_tqdm=False)[0].outputs[0]
        torch.cuda.synchronize()
        t1 = time.perf_counter()
    finally:
        worker.native.STATE["active"] = False
    after = (worker.capture_count, worker.jit_count, sum(counters["stats"].values()),
             torch.cuda.memory_stats()["num_alloc_retries"])
    output = list(result.token_ids)
    metrics = rt.finish()
    if not clean:
        metrics.update(worker.timing.finish(rt))
    calls = rt.canvas_calls + ([rt.call] if rt.call else [])
    counts = metrics["counts"]
    if not calls or sum(calls) != counts["N"] or len(calls) != counts["C"] or max(calls) > 48:
        raise ValueError("Invalid native trajectory accounting")
    S = t1 - rt.denoise_begin
    rec = dict(T=len(output), finish_reason=result.finish_reason, N=counts["N"], C=counts["C"],
               N_over_C=counts["N"] / max(counts["C"], 1), block_calls=calls, max_tokens=max_tokens,
               output_sha256=digest(json_bytes(output)), prompt_tokens=len(tokens), rng_seed=seed, W_seconds=t1 - t0,
               S_seconds=S, prefill_seconds=t1 - t0 - S, peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
               captures_inside=after[0] - before[0], compiles_inside=after[1] - before[1],
               dynamo_stat_delta=after[2] - before[2], allocation_retries=after[3] - before[3])
    if clean:
        return rec, output, None
    if counts["local_kept"] != counts["local_eligible"]:
        raise ValueError("Unexpected LOCAL sparsity")
    if kind != "dense" and counts["consumer_paged_calls"] != 5 * counts["N"]:
        raise ValueError("Unexpected consumer dispatch")
    acc = r.accounting(type("A", (), dict(kind=kind))(), rt, counts)
    rec.update(accounting=acc, nonfinite_layer_calls=int(acc.get("nonfinite_layer_calls") or 0))
    trace = None
    if kind == "geo":
        pol = rt.policy
        s = pol.summary2i()
        trace = gp.compact_trace(pol.trace, 5)
        ts = gp.trace_stats(trace, 2)
        elig, kept = float(acc["eligible_tiles"]), float(acc["kept_tiles"])
        effkv = (kept + 0.25 * s["disc_opt_tiles"]) / elig
        rec.update(skip=1 - kept / elig, f_layer_refresh=round(s["f_layer_refresh"], 5),
                   f_kv_full=round(s["f_kv_full"], 5), carry_s0_layer_calls=s["carry_s0_layer_calls"],
                   disc_opt_tiles=s["disc_opt_tiles"], effkv_per_call=effkv, effkv_per_canvas=effkv * rec["N_over_C"],
                   refresh_by_call=ts["by_call"], layer_call_kinds={k: ts[k] for k in ("carry", "full", "part", "held")})
        assert ts["layer_calls"] == 5 * counts["N"]
        assert worker.g2i_mask.steps == counts["N"], (worker.g2i_mask.steps, counts["N"])   # one acceptance per call
    return rec, output, trace


# ================================================================================================ rows and scoring
def dev_rows(name, d2, e2dg, prep):
    if name == "lbv1":
        return e2dg.lbv1_rows(), lambda r: list(r["ids"])
    rows = d2.lbv2_rows(24) if name == "lbv2" else d2.gw45k_rows(42)[0]
    return rows, lambda r: d2.tokens_of(r, prep)


def unseen_rows(panel):
    """Frozen Gate 2S-2 render; loaded before the Gate 2S-2 modules are re-bound to this study."""
    c.unseen_guard(panel)
    from experiments import gate2s2_cohorts as co
    from experiments.diffusiongemma_graphwalks_20261121.runner import request_seed
    rows = co.load(panel, gold=True)
    assert len(rows) == c.PANELS[panel]["n"]
    for r in rows:
        if panel == "dg_gw90k":
            os.environ["GATE0_SEED_CONTEXT"] = "GraphWalks"
            r["seed"] = request_seed(r["id"], int(r.get("seed", 42)))
        else:
            r["seed"] = int(r["rng_seed"])
        r["max_tokens"] = int(r["budget"])
        r["_tokens"] = co.tokens_of(r)
    return rows


class UnseenScorer:
    """Gate 2S-2 panel scoring rules (``gate2s2_report.cmd_score``); gold stays private."""

    def __init__(self, model):
        from tokenizers import Tokenizer
        from transformers import AutoTokenizer
        from experiments.diffusiongemma_graphwalks_20261121.evaluator import official_reference
        from experiments.diffusiongemma_graphwalks_20261121.prepare import CARD_SHA256
        from experiments.gate1_diffusiongemma_cell import CARD
        self.tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
        self.fast = Tokenizer.from_file(str(Path(model) / "tokenizer.json"))
        self.stop = set(json.loads((Path(model) / "generation_config.json").read_text())["eos_token_id"])
        self.gw, _ = official_reference(CARD, CARD_SHA256)

    def __call__(self, panel, row, ids):
        from experiments import gate2s2_report as rp
        if panel in ("dg_ruler32k", "dg_ruler128k"):
            from experiments.gate2a2_common import sample_score
            text = rp.cut_at_end(self.tok.decode(ids, skip_special_tokens=False))
            return sample_score(row["gold"]["task_base"], text, row["gold"]["outputs"]), True
        if panel == "dg_gw90k":
            from experiments.diffusiongemma_graphwalks_20261121.evaluator import final_response
            from experiments.diffusiongemma_graphwalks_20261121.rescore import reference_response
            ind = reference_response(self.fast, ids, self.stop)
            if ind != final_response(self.tok, ids, self.stop):
                raise ValueError("independent and production final-channel decoding differ")
            res = self.gw(ind, row["gold"])
            return 100. * res.f1, bool(res.parsed)
        from scripts.v31_official import lb_extract_answer
        pred = lb_extract_answer(rp.dg_final_response(self.tok.decode(ids, skip_special_tokens=False), True))
        return 100. * (pred == row["gold"]), pred is not None


def reference_digests(stage, panel):
    if stage == "dev":                                    # protocol/gate2i_amendment001.json: same compiled DG build
        p = c.DG_DEV_REFERENCE[panel] / "fixat95/records.jsonl"
    else:
        p = REFERENCE[panel] / "audit/geo_2_disc-fast_at_95/records.jsonl"
    return {r["item_key"]: r["output_sha256"] for r in c.load_jsonl(p)} if p.exists() else {}


# ================================================================================================ main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("dev", "unseen"))
    p.add_argument("--panels", nargs="+", required=True)
    p.add_argument("--arms", nargs="+", required=True, help="audit arms")
    p.add_argument("--clean-arms", nargs="*", default=[])
    p.add_argument("--bridge-arms", nargs="*", default=[], help="clean arms run on the first --bridge items only")
    p.add_argument("--bridge", type=int, default=0)
    p.add_argument("--smoke-arms", nargs="*", default=[])
    p.add_argument("--smoke", type=int, default=2)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--stop-hours", type=float, default=c.SOFT_CUTOFF_HOURS)
    args = p.parse_args(argv)
    os.umask(0o077)
    out = Path(args.out).resolve()
    assert out.is_relative_to(c.STUDY) and c.read(c.PROTOCOL).get("status") == "frozen"
    if args.stage == "dev":
        c.dev_guard(out.relative_to(c.STUDY), *args.panels)
        assert set(args.panels) <= set(c.DEV_COHORTS["dg"])
    else:
        c.unseen_guard(*args.panels)
    assert set(args.bridge_arms) <= set(BRIDGE)
    for a in args.arms + args.clean_arms + args.smoke_arms:
        if a not in CONTROLS:
            gp.parse(a)
    c.checkpoint(args.stop_hours)
    data = {}
    if args.stage == "unseen":
        data = {name: (unseen_rows(name), lambda r: r["_tokens"]) for name in args.panels}
    c.rebind_gate2e(c.dev_guard if args.stage == "dev" else c.unseen_or_dev_guard)
    from experiments import gate2d_dg as d2
    from experiments import gate2e_dg as e2dg
    from experiments import gate3_dg_e2e as e3
    ns, r = e2dg.bind()
    d2.STATE["observer"] = False                                       # own zero-sync acceptance observer below
    binding = r.setup()
    import torch
    from experiments.diffusiongemma_fresh_20261113 import sampler
    from experiments.gate3_stage1 import locked_clocks
    from scripts.llada_value_compile_gate import Gate
    logf = c.private_dir(c.PRIVATE / "logs") / f"{args.stage}_dg_{int(time.time())}.log"

    def log(msg):
        line = f"[{c.utc()}] {msg}"
        print(line, flush=True)
        with open(logf, "a") as f:
            f.write(line + "\n")
    _, prep, wrows = e3.gw45k_items()
    if args.stage == "dev":
        data = {name: dev_rows(name, d2, e2dg, prep) for name in args.panels}
    status, t0, smoke, warm, clk_rec = "complete", time.time(), [], [], None
    with torch.inference_mode(), Gate() as gate:
        worker, _, _ = d2.build_worker()
        worker.g2i_mask = install_hooks(worker, torch)
        observer = sampler.install(worker.rt.after_sampler)
        log(f"DG built PIECEWISE in {time.time() - t0:.0f}s lease={c.lease_hours():.3f}h")
        dev_score = e2dg.Scorer(prep) if args.stage == "dev" else None
        un_score = UnseenScorer(ns.MODEL) if args.stage == "unseen" else None
        c.write_public(c.RECEIPTS / f"binding_{args.stage}_dg_{int(time.time())}.json", c.scrub_paths(dict(
            gate="2I", stage=args.stage, model="dg", panels=args.panels, arms=args.arms, clean_arms=args.clean_arms,
            bridge=dict(arms=args.bridge_arms, items=args.bridge), n={k: len(v[0]) for k, v in data.items()},
            fa4_binding={k: binding[k] for k in ("FIX_51994", "FA4_LOCAL_FIX")}, sampler_observer=observer,
            out=c.rel(out), utc=c.utc(), lease_hours=round(c.lease_hours(), 4), read_only=c.read_only_clean(),
            **c.git_identity())))
        any_clean = bool(args.clean_arms or args.bridge_arms)
        try:
            with (locked_clocks(c.LOCK_MHZ) if any_clean else contextlib.nullcontext()) as clk:
                if any_clean:
                    clk_rec = clk
                    wrow = dict(wrows[ns.GW_WARM])
                    wtok = e3.load_tokens(prep, wrow)
                    for a in dict.fromkeys(args.clean_arms + args.bridge_arms):
                        kind = set_arm(worker, r, a)
                        for _ in range(2):
                            w, _, _ = request(worker, r, wtok, kind=kind, seed=42, max_tokens=WARM_TOKENS, clean=True)
                        warm.append(dict(arm=a, W_seconds=w["W_seconds"], N=w["N"], compiles=w["compiles_inside"]))
                    log(f"warm-up {json.dumps(warm)}")
                for name, (rows, tokens_of) in data.items():
                    sub = f"dg_{name}" if args.stage == "dev" else name
                    ref = reference_digests(args.stage, name)
                    root = c.private_dir(c.PRIVATE / "shards" / c.run_key(out) / sub)
                    done = {}
                    for ph in ("audit", "clean"):
                        for a in args.arms + args.smoke_arms + args.clean_arms + args.bridge_arms:
                            done[(ph, a)] = {x["item_key"] for x in c.load_jsonl(
                                out / sub / ph / arm_dir(a) / "records.jsonl")} if (
                                out / sub / ph / arm_dir(a) / "records.jsonl").exists() else set()
                    for pos, row in enumerate(rows[:args.limit] if args.limit else rows):
                        audit = list(args.arms) + (list(args.smoke_arms) if pos < args.smoke else [])
                        clean = list(args.clean_arms) + (list(args.bridge_arms) if pos < args.bridge else [])
                        random.Random(1000003 * (row["_idx"] + 1)).shuffle(clean)
                        work = [("audit", a) for a in audit] + [("clean", a) for a in clean]
                        work = [w for w in work if row["item_key"] not in done[w]]
                        if not work:
                            continue
                        c.checkpoint(args.stop_hours)
                        toks, t1, line = list(tokens_of(row)), time.perf_counter(), {}
                        for ph, a in work:
                            kind = set_arm(worker, r, a)
                            for attempt in range(4):
                                rec, output, trace = request(worker, r, toks, kind=kind, seed=row["seed"],
                                                             max_tokens=row["max_tokens"], clean=ph == "clean")
                                if ph == "audit" or not any(rec[k] for k in (
                                        "captures_inside", "compiles_inside", "dynamo_stat_delta",
                                        "allocation_retries")):
                                    break
                                log(f"clean replay discarded ({attempt}) {sub} {a} #{row['_idx']}")
                            else:
                                raise ValueError("clean request repeatedly captured / compiled / retried")
                            score, parsed = dev_score(row, output) if dev_score else un_score(name, row, output)
                            pub = dict(item_key=row["item_key"], idx=row["_idx"], gate="2I", model="dg", panel=sub,
                                       phase=ph, arm=a, kind=kind, cohort=name, task=row.get("task"),
                                       stratum=row.get("stratum"), length=row.get("length"), score=score,
                                       parsed=parsed, lease_hours=round(c.lease_hours(), 4), utc=c.utc(), **rec)
                            if ph == "clean":
                                pub.update(discarded_replays=attempt, sm_clock_mhz=c.LOCK_MHZ,
                                           clean_order=clean.index(a))
                            elif a == "fix@95" and row["item_key"] in ref:
                                pub["bit_exact_vs_reference"] = rec["output_sha256"] == ref[row["item_key"]]
                                smoke.append(pub["bit_exact_vs_reference"])
                            c.write_private(c.private_dir(root / ph / arm_dir(a)) / f"item_{row['_idx']:03d}.json",
                                            dict(idx=row["_idx"], item_key=row["item_key"], output_ids=output,
                                                 trace=trace, public=pub))
                            c.append_public(out / sub / ph / arm_dir(a) / "records.jsonl", pub)
                            line[f"{ph[0]}|{a}"] = (round(score, 1), rec["N"], rec["C"], rec.get("f_kv_full"),
                                                    round(rec["W_seconds"], 1), pub.get("bit_exact_vs_reference"))
                            gc.collect()
                        log(f"{sub} #{row['_idx']} P={len(toks)} t={time.perf_counter() - t1:.1f}s "
                            f"lease={c.lease_hours():.3f}h " + json.dumps(line))
                        if smoke and not all(smoke):
                            raise SystemExit("fix@95 smoke is not bit-exact against the reference records")
        except TimeoutError:
            status = "cutoff"
            log("cutoff reached")
        snap = gate.snapshot()
    c.write_public(out / f"run_dg_{status}_{int(time.time())}.json", c.scrub_paths(dict(
        gate="2I", stage=args.stage, model="dg", panels=args.panels, arms=args.arms, clean_arms=args.clean_arms,
        status=status, smoke_fix95_bit_exact=smoke, warmup=warm, clock=clk_rec, utc=c.utc(),
        lease_hours=round(c.lease_hours(), 4), gate_cumulative=snap, **c.git_identity())))
    log(f"run {args.stage} dg {status}")
    sys.stdout.flush()
    os._exit(0 if status == "complete" else 4)


if __name__ == "__main__":
    main()
