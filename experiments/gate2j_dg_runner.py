"""Gate 2J (D-094) live DiffusionGemma-26B-A4B runner (vLLM, ``FIX_51994=1``, ``FA4_LOCAL_FIX=1``, native sampler).

``dev``     Stage 1 refresh-period check on exposed lbv1 / lbv2 (r = 6, 8; r = 4 is a bit-exact smoke).
``unseen``  Stage 2 panels, only after the Stage 1 lock.

One vLLM build per process, as in Gate 2S-2: ``--mode FULL`` serves ``dense_full_fix51994`` through the unchanged Gate 2S-2
request path, ``--mode PIECEWISE`` serves every sparse arm through the unchanged Gate 2I policy path. ``audit`` passes
count tiles; ``clean`` passes run with ``audit = False`` at the locked 1755 MHz SM clock after a warm-up, and a pass that
captured, compiled or retried an allocation is discarded and repeated.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2j_common as c  # noqa: E402

STAGE = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ("dev", "unseen") else "dev"
c.bind_gate2i(STAGE)
from experiments import gate2i_common as g2i  # noqa: E402
from experiments import gate2i_dg_runner as d2i  # noqa: E402
from experiments import gate2j_cohorts as co  # noqa: E402
from experiments import gate2j_policy as pol  # noqa: E402

pol.install()
arm_dir = d2i.arm_dir
DENSE_FULL = "dense_full_fix51994"
GATE2I_DG = c.GATE2I / "stage2_dev/attempt002"


def digests(path):
    return {r["item_key"]: r["output_sha256"] for r in c.load_jsonl(path)} if Path(path).exists() else {}


def references(stage, panel):
    if stage == "dev":
        return {a: digests(GATE2I_DG / f"dg_{panel}/audit" / arm_dir(a) / "records.jsonl")
                for a in ("a2:carry:r4", "fix@95")}
    if panel == "dg_humaneval":
        from experiments import gate2s3_common as s3
        root = c.GATE2S3 / "stage3_dg/attempt001/dg_humaneval"
        return {a: digests(root / s3.arm_dir(b) / "records.jsonl")
                for a, b in (("fix@50", "geo:2:disc=fast@50"), (DENSE_FULL, DENSE_FULL))}
    return {}


def smoke_rows():
    """Two exposed lbv1 dev items on which this build must reproduce Gate 2I / 2E ``fix@95`` before any panel."""
    from experiments import gate2e_dg as e2dg
    return e2dg.lbv1_rows()[:2]


def panel_rows(panel):
    c.unseen_guard(panel)
    if panel == "dg_lbv1_unseen":
        return [dict(r, _tokens=list(r["ids"])) for r in co.load_lbv1("dg")]
    if panel == "dg_humaneval":
        from experiments import gate2s3_cohorts as s3
        return [dict(r, _tokens=s3.tokens_of(r), seed=int(r["rng_seed"]), max_tokens=int(r["budget"]), task="humaneval")
                for r in s3.load_dg()]
    assert panel == c.PARENTS_PANEL
    return co.load_parents()


class Scorer:
    """Official per-panel scoring; HumanEval is scored later on CPU in the official sandbox."""

    def __init__(self, model):
        self.un = d2i.UnseenScorer(model)

    def __call__(self, panel, row, ids):
        if panel == "dg_lbv1_unseen":
            from experiments.gate2s2_report import dg_final_response
            text = dg_final_response(self.un.tok.decode(ids, skip_special_tokens=False), False)
            return co.lbv1_score(row["task"], text, row["_gold"]), None
        if panel == "dg_humaneval":
            return 0., None
        return self.un("dg_gw90k", row, ids)                              # official GraphWalks F1


def full_request(r, worker, row, toks, clean):
    """Dense FULL request in the Gate 2S-2 path, reported with this runner's record keys."""
    arm = r.set_arm(worker, DENSE_FULL)
    rec, output, _ = r.request(worker, row, toks, clean=clean, arm=arm, max_tokens=row["max_tokens"], seed=row["seed"])
    rec = dict(rec, block_calls=rec.pop("canvas_calls"), N_over_C=rec["N"] / max(rec["C"], 1), peak_gb=rec.pop("peak_allocated_gb"))
    return rec, output, None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("dev", "unseen"))
    p.add_argument("--mode", choices=("FULL", "PIECEWISE"), default="PIECEWISE")
    p.add_argument("--panels", nargs="+", required=True)
    p.add_argument("--arms", nargs="*", default=[], help="audit arms")
    p.add_argument("--clean-arms", nargs="*", default=[])
    p.add_argument("--smoke-arms", nargs="*", default=[])
    p.add_argument("--smoke", type=int, default=2)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--start", type=int, default=0, help="first row (rows before it are in an earlier attempt)")
    p.add_argument("--attempt", default=c.STAGE2.name, help="a relaunch writes to a new attempt directory")
    p.add_argument("--stop-hours", type=float, default=c.SOFT_CUTOFF_HOURS)
    args = p.parse_args(argv)
    assert args.stage == STAGE
    os.umask(0o077)
    out = c.STAGE1_DEV if args.stage == "dev" else c.STAGE2.parent / args.attempt
    assert c.read(c.PROTOCOL).get("status") == "frozen"
    full = args.mode == "FULL"
    every = args.arms + args.clean_arms + args.smoke_arms
    assert all((a == DENSE_FULL) == full for a in every), "one build mode per process"
    if args.stage == "dev":
        c.dev_guard(out.relative_to(c.STUDY), *args.panels)
        assert set(args.panels) <= set(c.DEV_COHORTS["dg"])
    else:
        c.unseen_guard(*args.panels)
        assert "dg_humaneval" not in args.panels or len(args.panels) == 1, "HumanEval has its own seed context"
    for a in every:
        if a != DENSE_FULL and a not in d2i.CONTROLS:
            pol.parse(a)
    c.checkpoint(args.stop_hours)
    if "dg_humaneval" in args.panels:
        os.environ["GATE0_SEED_CONTEXT"] = "humaneval"
    data = {name: (panel_rows(name), lambda r: r["_tokens"]) for name in args.panels} if args.stage == "unseen" else {}
    g2i.rebind_gate2e(c.dev_guard if args.stage == "dev" else c.post_lock_guard)
    from experiments import gate2d_dg as d2
    from experiments import gate2e_dg as e2dg
    from experiments import gate3_dg_e2e as e3
    ns, r = e2dg.bind()
    d2.STATE["observer"] = False
    binding = r.setup()
    if "dg_humaneval" in args.panels:
        os.environ["GATE0_SEED_CONTEXT"] = "humaneval"
    import torch
    from experiments.diffusiongemma_fresh_20261113 import sampler
    from experiments.gate3_stage1 import locked_clocks
    from scripts.llada_value_compile_gate import Gate
    logf = c.private_dir(c.PRIVATE / "logs") / f"{args.stage}_dg_{args.mode}_{args.panels[0]}_{int(time.time())}.log"

    def log(msg):
        line = f"[{c.utc()}] {msg}"
        print(line, flush=True)
        with open(logf, "a") as f:
            f.write(line + "\n")
    _, prep, wrows = e3.gw45k_items()
    if args.stage == "dev":
        data = {name: d2i.dev_rows(name, d2, e2dg, prep) for name in args.panels}
    status, t0, smoke, warm, clk_rec, build_smoke = "complete", time.time(), [], [], None, []
    with torch.inference_mode(), Gate() as gate:
        if full:
            worker, _, _ = r.build_worker("FULL")
            observer = None
        else:
            worker, _, _ = d2.build_worker()
            worker.g2i_mask = d2i.install_hooks(worker, torch)
            observer = sampler.install(worker.rt.after_sampler)
        log(f"DG built {args.mode} in {time.time() - t0:.0f}s lease={c.lease_hours():.3f}h")

        def run(a, row, toks, clean, max_tokens=None, seed=None):
            row = dict(row, max_tokens=max_tokens or row["max_tokens"], seed=row["seed"] if seed is None else seed)
            if full:
                return full_request(r, worker, row, toks, clean)
            kind = d2i.set_arm(worker, r, a)
            return d2i.request(worker, r, toks, kind=kind, seed=row["seed"], max_tokens=row["max_tokens"], clean=clean)
        dev_score = e2dg.Scorer(prep) if args.stage == "dev" else None
        un_score = Scorer(ns.MODEL) if args.stage == "unseen" else None
        c.write_public(c.RECEIPTS / f"binding_{args.stage}_dg_{args.mode}_{int(time.time())}.json", c.scrub_paths(dict(
            gate="2J", stage=args.stage, model="dg", mode=args.mode, panels=args.panels, arms=args.arms,
            clean_arms=args.clean_arms, n={k: len(v[0]) for k, v in data.items()},
            fa4_binding={k: binding[k] for k in ("FIX_51994", "FA4_LOCAL_FIX")}, sampler_observer=observer, utc=c.utc(),
            seed_context=os.environ.get("GATE0_SEED_CONTEXT"), lease_hours=round(c.lease_hours(), 4),
            read_only=c.read_only_clean(), **c.git_identity())))
        if args.stage == "unseen" and not full:                       # same compiled build as Gates 2E / 2S-2 / 2I?
            seed_ctx = os.environ.get("GATE0_SEED_CONTEXT")
            ref = digests(g2i.DG_DEV_REFERENCE["lbv1"] / "fixat95/records.jsonl")
            for row in smoke_rows():
                rec, _, _ = run("fix@95", row, list(row["ids"]), False)
                build_smoke.append(rec["output_sha256"] == ref.get(row["item_key"]))
            log(f"build smoke fix@95 vs Gate 2E lbv1 dev: {build_smoke} (seed context {seed_ctx})")
            if not all(build_smoke):
                raise SystemExit("this DiffusionGemma build does not reproduce the reference build")
        try:
            with (locked_clocks(c.LOCK_MHZ) if args.clean_arms else contextlib.nullcontext()) as clk:
                if args.clean_arms:
                    clk_rec = clk
                    wrow = dict(wrows[ns.GW_WARM])
                    wtok = e3.load_tokens(prep, wrow)
                    for a in args.clean_arms:
                        for _ in range(2):
                            w, _, _ = run(a, wrow, wtok, True, max_tokens=d2i.WARM_TOKENS, seed=42)
                        warm.append(dict(arm=a, W_seconds=w["W_seconds"], N=w["N"], compiles=w["compiles_inside"]))
                    log(f"warm-up {json.dumps(warm)}")
                for name, (rows, tokens_of) in data.items():
                    sub = f"dg_{name}" if args.stage == "dev" else name
                    refs = references(args.stage, name)
                    root = c.private_dir(c.PRIVATE / "shards" / c.run_key(out) / sub)
                    path = lambda ph, a: out / sub / ph / arm_dir(a) / "records.jsonl"
                    done = {(ph, a): set(digests(path(ph, a))) for ph in ("audit", "clean", "smoke") for a in every}
                    for pos, row in enumerate(rows[:args.limit] if args.limit else rows):
                        if pos < args.start:
                            continue
                        work = [("smoke", a) for a in args.smoke_arms if pos < args.smoke and a not in args.arms]
                        work += [("audit", a) for a in args.arms] + [("clean", a) for a in args.clean_arms]
                        work = [w for w in work if row["item_key"] not in done[w]]
                        if not work:
                            continue
                        c.checkpoint(args.stop_hours)
                        toks, t1, line = list(tokens_of(row)), time.perf_counter(), {}
                        for ph, a in work:
                            for attempt in range(4):
                                rec, output, trace = run(a, row, toks, ph == "clean")
                                if ph != "clean" or not any(rec[k] for k in ("captures_inside", "compiles_inside",
                                                                             "dynamo_stat_delta", "allocation_retries")):
                                    break
                                log(f"clean replay discarded ({attempt}) {sub} {a} #{row['_idx']}")
                            else:
                                raise ValueError("clean request repeatedly captured / compiled / retried")
                            score, parsed = dev_score(row, output) if dev_score else un_score(name, row, output)
                            pub = dict(item_key=row["item_key"], idx=row["_idx"], gate="2J", model="dg", panel=sub,
                                       phase=ph, arm=a, mode=args.mode, cohort=name, task=row.get("task"),
                                       stratum=row.get("stratum"), length=row.get("length"), score=score, parsed=parsed,
                                       lease_hours=round(c.lease_hours(), 4), utc=c.utc(), **rec)
                            if ph == "clean":
                                pub.update(discarded_replays=attempt, sm_clock_mhz=c.LOCK_MHZ)
                            ref = refs.get(a, {}).get(row["item_key"])
                            if ref is not None and pos < args.smoke and ph != "clean":
                                pub["bit_exact_vs_reference"] = rec["output_sha256"] == ref
                                smoke.append((a, row["_idx"], pub["bit_exact_vs_reference"]))
                            c.write_private(c.private_dir(root / ph / arm_dir(a)) / f"item_{row['_idx']:03d}.json",
                                            dict(idx=row["_idx"], item_key=row["item_key"], output_ids=output,
                                                 trace=trace, public=pub))
                            c.append_public(path(ph, a), pub)
                            line[f"{ph[0]}|{a}"] = (round(score, 1), rec["N"], rec["C"], round(rec["W_seconds"], 1),
                                                    pub.get("bit_exact_vs_reference"))
                            gc.collect()
                        log(f"{sub} #{row['_idx']} P={len(toks)} t={time.perf_counter() - t1:.1f}s "
                            f"lease={c.lease_hours():.3f}h " + json.dumps(line))
                        if not all(x[2] for x in smoke):
                            raise SystemExit(f"smoke is not bit-exact against the reference records: {smoke}")
        except TimeoutError:
            status = "cutoff"
            log("cutoff reached")
        snap = gate.snapshot()
    c.write_public(out / f"run_dg_{args.mode}_{args.panels[0]}_{status}_{int(time.time())}.json", c.scrub_paths(dict(
        gate="2J", stage=args.stage, model="dg", mode=args.mode, panels=args.panels, arms=args.arms,
        clean_arms=args.clean_arms, status=status, smoke_bit_exact=smoke, build_smoke_fix95_bit_exact=build_smoke,
        warmup=warm, clock=clk_rec, utc=c.utc(), lease_hours=round(c.lease_hours(), 4), gate_cumulative=snap,
        **c.git_identity())))
    log(f"run {args.stage} dg {status}")
    sys.stdout.flush()
    os._exit(0 if status == "complete" else 4)


if __name__ == "__main__":
    main()
