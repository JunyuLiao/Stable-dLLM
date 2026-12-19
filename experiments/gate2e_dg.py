"""Gate 2E (D-083) DiffusionGemma-26B-A4B GPU runner (exposed / new dev cohorts only).

Reuses the Gate 2D DG runner (``gate2d_dg``: Gate 2S-2 live runtime, vLLM PIECEWISE, ``FA4_LOCAL_FIX=1`` /
``FIX_51994=1``, native sampler / stopping, canvas 256, Gate 3 ``ResidentPagedFA4``, the native sampler observer and
the GW-45K / LBv2 cohorts and scorer) through a namespace re-bound to this study; arms are built by
``gate2e_control.build`` and run through ``gate2e_policy.make_policy_dg`` on the Gate 3 ``Policy3DG``.

DG has no prefill probe here: its Block-1 blind spot is ~1% of the calls of a request (C = 13-100 canvases), so the
H-MMX / auto controllers run with ``act = call1`` (solved from Call 1 of canvas 1, applied from the next scheduled
refresh) and the fine bounded budgets of Gate 2E.

Cohorts: ``lbv1`` (new LongBench v1 4K-16K dev slice; chat template ``enable_thinking=False`` + empty thought block,
official caps, request seed 42, official LongBench metric), ``lbv2`` (``dg_lbv2_strat60``), ``gw45k`` (dev15).
"""
from __future__ import annotations

import argparse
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
from experiments import gate2e_common as c  # noqa: E402
from experiments import gate2e_control as ctl  # noqa: E402
from experiments import gate2e_cohorts as co  # noqa: E402
from experiments import gate2d_dg as d2  # noqa: E402

STATE = {}


def arm_dir(name):
    from experiments.gate2d_runner import arm_dir as ad
    return ad(name)


def bind():
    d2.c = c.bound_gate2d()
    return d2.bound()


def lbv1_rows():
    rows = co.load("lbv1_dev", "dg")
    for r in rows:
        r.update(max_tokens=int(r["budget"]), _qid=r["id"], seed=int(r["seed"]))
    return rows


def set_arm(worker, name):
    from experiments import gate1_13_policy as p13
    from experiments import gate3_dg_e2e as e3
    from experiments import gate2e_policy as gp
    from experiments.gate1_bvsa_selectors import prefix_budget
    r = d2.STATE["r"]
    rt = worker.rt
    if name == "allkept_fa4":
        r.set_arm(worker, "allkept_fa4")
        return None, "allkept"
    if name == d2.STATE["ns"].DENSE_PW:
        r.set_arm(worker, name)
        return None, "dense"
    ctrl = ctl.build(name, "dg", c.DG_GLOBAL)
    if getattr(ctrl, "act", None) == "probe":
        raise SystemExit("DG arms use act=call1 (no prefill probe on the vLLM runtime)")
    tier = ctrl.tier if ctrl.family == "fixed" else 0.95
    rt.sota_route, rt.epsilon = None, None
    pol = gp.make_policy_dg(e3.fast_policy_class(), ctrl, c.DG_GLOBAL)
    rt.policy = pol(p13.parse_arm113(d2.STATE["ns"].PRIMAL), kv_heads=2, fused=True)
    rt.budget_rule = lambda tiles, mand: prefix_budget(tiles, mand, tier)
    rt.mass_optional_budget = 128
    worker.arm = name
    return ctrl, "geo"


class Scorer(d2.Scorer):
    def __call__(self, row, ids):
        if row["cohort"] != "lbv1":
            return super().__call__(row, ids)
        from experiments.gate2s2_report import dg_final_response
        text = dg_final_response(self.tok.decode(ids, skip_special_tokens=False), False)
        return co.lbv1_score(row["task"], text, row["_gold"]), None


def cmd_run(args):
    os.umask(0o077)
    c.sealed_guard(args.out, *args.cohorts)
    out = Path(args.out).resolve()
    assert out.is_relative_to(c.STUDY), out
    assert json.loads(c.PROTOCOL.read_text()).get("status") == "frozen", "Gate 2E runs require the frozen protocol"
    c.checkpoint()
    ns, r = bind()
    d2.STATE["observer"] = True
    binding = r.setup()
    import torch
    from scripts.llada_value_compile_gate import Gate
    logf = c.private_dir(c.PRIVATE / "logs") / f"{out.parent.name}_{out.name}_dg_{int(time.time())}.log"

    def log(msg):
        line = f"[{c.utc()}] {msg}"
        print(line, flush=True)
        with open(logf, "a") as f:
            f.write(line + "\n")
    cohorts = {}
    from experiments import gate3_dg_e2e as e3
    _, prep, _ = e3.gw45k_items()
    for name in args.cohorts:
        if name == "gw45k":
            rows, prep = d2.gw45k_rows(args.gw_seed_base)
        elif name == "lbv2":
            rows = d2.lbv2_rows(args.lbv2_n)
        elif name == "lbv1":
            rows = lbv1_rows()
        else:
            raise SystemExit(f"unknown cohort {name}")
        cohorts[name] = rows
    rec0 = dict(gate="2E", model="dg", out=c.rel(out), arms=list(args.arms), cohorts={k: len(v) for k, v in cohorts.items()},
                **c.git_identity(), started_utc=c.utc(), lease_hours_start=round(c.lease_hours(), 4),
                fa4_binding={k: binding[k] for k in ("FIX_51994", "FA4_LOCAL_FIX") if k in binding},
                mode="PIECEWISE", thinking=dict(gw45k=True, lbv2=True, lbv1=False), global_layers=list(c.DG_GLOBAL),
                read_only=c.read_only_clean()["unchanged"])
    status = "complete"
    t0 = time.time()
    with torch.inference_mode(), Gate() as gate:
        worker, runner, gqa = d2.build_worker()
        rec0.update(build_seconds=round(time.time() - t0, 1), sampler_observer=d2.STATE.get("sampler_receipt"))
        log(f"built PIECEWISE in {time.time() - t0:.0f}s lease {c.lease_hours():.3f}h")
        scorer = Scorer(prep)
        try:
            for cname, rows in cohorts.items():
                sub = f"dg_{cname}" + ("" if cname != "gw45k" or args.gw_seed_base == 42 else f"_s{args.gw_seed_base}")
                if args.profile:
                    log(f"layer profile {ctl.load_profile(args.profile, 'dg', cname)} for {sub}")
                rows = [x for x in rows if x["_idx"] in set(args.items)] if args.items else rows
                rows = rows[:args.limit] if args.limit else rows
                shard_root = c.private_dir(c.PRIVATE / "shards" / c.run_key(out) / sub)
                for row in rows:
                    idx = row["_idx"]
                    pending = [a for a in args.arms if not (shard_root / arm_dir(a) / f"item_{idx:03d}.json").exists()]
                    if not pending:
                        continue
                    c.checkpoint(args.stop_hours)
                    toks = d2.tokens_of(row, prep) if cname != "lbv1" else list(row["ids"])
                    t_item = time.perf_counter()
                    line = {}
                    for a in pending:
                        ctrl, kind = set_arm(worker, a)
                        obs = d2.Observer(ctrl)
                        d2.STATE["obs"] = obs
                        try:
                            rec, output = d2.request(worker, row, toks, kind)
                        finally:
                            d2.STATE["obs"] = None
                        score, parsed = scorer(row, output)
                        pol = worker.rt.policy if kind == "geo" else None
                        glog = list(getattr(pol, "g2d_log", []) or [])
                        acc = rec["accounting"]
                        ek = d2.effkv(kind, acc)
                        end = ctrl.end_request() if ctrl else {}
                        pub = dict(item_key=row["item_key"], idx=idx, gate="2E", model="dg", cohort=cname,
                                   stratum=row.get("stratum"), task=row.get("task"), family=row.get("family"), arm=a,
                                   kind=kind, score=score, parsed=parsed, effkv_per_call=ek,
                                   effkv_per_canvas=None if ek is None else ek * rec["N_over_C"],
                                   skip=1 - acc["kept_tiles"] / acc["eligible_tiles"] if acc.get("eligible_tiles") else None,
                                   controller=ctrl.describe() if ctrl else dict(name=a, family="control"),
                                   refreshes=len(glog), mean_B=sum(e["B"] for e in glog) / len(glog) if glog else None,
                                   steps_observed=len(obs.steps), lease_hours=round(c.lease_hours(), 4),
                                   solve=end.pop("solve", None), sigma=end.pop("sigma", None),
                                   **{k: v for k, v in rec.items() if k != "canvas_calls"},
                                   block_calls=rec["canvas_calls"], **{f"ctrl_{k}": v for k, v in end.items()})
                        slim = [dict(c=e["c"], t=e["t"], l=e["l"], tier=e["tier"], B=e["B"], quota=e["quota"],
                                     cap=e["cap"], kept_opt=e["kept_opt"], spec=e["spec"]) for e in glog]
                        shard = dict(item=row["_qid"], idx=idx, output_ids=output, public=pub, step_summary=obs.steps,
                                     refresh_log=slim)
                        c.write_private(shard_root / arm_dir(a) / f"item_{idx:03d}.json", shard)
                        c.append_public(out / sub / arm_dir(a) / "records.jsonl", pub)
                        line[a] = (round(score, 1), rec["N"], rec["C"], rec["T"], round(ek or 0, 4))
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
    c.write_public(c.RECEIPTS / f"binding_{out.parent.name}_{out.name}_dg_{int(time.time())}.json", c.scrub_paths(rec0))
    log(f"process dg {status}")
    sys.stdout.flush()
    os._exit(0 if status == "complete" else 4)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--cohorts", nargs="+", default=["lbv1"])
    r.add_argument("--profile", default=None, help="layer-profile file for hmmx@..:prof arms (leave-cohort-out)")
    r.add_argument("--arms", nargs="+", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--items", type=int, nargs="*", default=None)
    r.add_argument("--lbv2-n", type=int, default=24)
    r.add_argument("--gw-seed-base", type=int, default=42)
    r.add_argument("--stop-hours", type=float, default=c.SOFT_CUTOFF_HOURS)
    args = p.parse_args(argv)
    {"run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
