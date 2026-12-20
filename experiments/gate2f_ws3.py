"""Gate 2F (D-085) Workstream 3 SDAR / LLaDA accuracy runner: shift-fixed H-MMX with the fused GPU probe.

Gate 2E's runner path (``gate2e_runner``: shared prefill, harness ``generate``, Gate 2E accounting and public record
layout), re-bound to this study, with:

* both prefill probes installed during the shared prefill: Gate 2E's reference ``Probe`` (parity only) and
  ``gate2f_fused.FusedProbe`` (feeds every probe-activated arm). Per item the parity record compares the two
  (max |lam difference| on Gate 2E's budget ladder, and whether the ``hmmx@97:c2`` / ``hmmx@95:c2`` / ``hmmx@97:c1.5``
  allocations solved from each are identical);
* controllers from ``gate2f_control.build`` and policies from ``gate2f_policy.make_policy`` (fixed tiers bit-exact);
* the probe charge in EffKV exactly as Gate 2E (``+ 0.25 x probe_opt_tiles / eligible_tiles`` for probe arms).

Public ``<out>/<model>_<cohort>/<arm_dir>/records.jsonl`` + ``parity.jsonl``; private shards per (item, arm).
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
import torch  # noqa: E402
from experiments import gate1_10_kernels as k10  # noqa: E402,F401
from experiments import gate1_10_policy as p10  # noqa: E402,F401
from experiments import gate1_12_kernels as k12  # noqa: E402,F401
from experiments import gate1_13_kernels as k13  # noqa: E402,F401
from experiments import gate1_13_policy as p13  # noqa: E402,F401
from experiments import gate3_kernels as k3  # noqa: E402,F401
from experiments import gate2f_common as c  # noqa: E402
from experiments import gate2f_control as fc  # noqa: E402,F401  (pre-import: harness swaps packages)
from experiments import gate2f_policy as fp  # noqa: E402,F401
from experiments import gate2f_fused as fz  # noqa: E402,F401
from experiments import gate2e_policy as gp  # noqa: E402,F401
from experiments import gate2d_runner as r2d_  # noqa: E402,F401

STATE = {}
PARITY_ARMS = ("hmmx@97:c2", "hmmx@95:c2", "hmmx@97:c1.5")


def arm_dir(name):
    from experiments.gate2d_runner import arm_dir as ad
    return ad(name)


def bind():
    c.rebind_gate2e()
    from experiments import gate2e_runner as r2e
    nsa, r21, r22 = r2e.bind()
    STATE.update(r2e=r2e, r21=r21, r22=r22)
    return r2e, r21, r22


class Both:
    """Feeds the reference and the fused probe from one prefill."""

    def __init__(self, ref, fused):
        self.ref, self.fused = ref, fused

    def reset(self, p0):
        self.ref.reset(p0)
        self.fused.reset(p0)
        self.p0 = p0

    def on_chunk_layer(self, q, k, start, n):
        self.ref.on_chunk_layer(q, k, start, n)
        self.fused.on_chunk_layer(q, k, start, n)


def parity(model, ref_specs, fz_specs, layers):
    from experiments import gate2f_control as fc
    out = dict(layers_ref=len(ref_specs), layers_fused=len(fz_specs))
    dmax = 0.0
    for l, s in ref_specs.items():
        f = fz_specs.get(l)
        if f is None or not s.get("curve_b"):
            continue
        assert list(s["curve_b"]) == list(f["curve_b"]), (l, s["curve_b"][:5], f["curve_b"][:5])
        dmax = max(dmax, max(abs(a - b) for a, b in zip(s["curve_lam"], f["curve_lam"])))
    out["lam_max_abs_diff"] = dmax
    for arm in PARITY_ARMS:
        a, b = fc.build(arm, model, layers), fc.build(arm, model, layers)
        a.set_probe(ref_specs)
        b.set_probe(fz_specs)
        out[f"{arm}|same_alloc"] = a.alloc0 == b.alloc0
    return out


def run_arm(h, row, arm, prefill_s, panel, fused, cname):
    from experiments import gate2f_control as fc
    from experiments import gate2f_policy as fp
    r2e, r21, r22 = STATE["r2e"], STATE["r21"], STATE["r22"]
    model = h.model
    layers = tuple(range(c.LAYERS[model]))
    ctrl = None
    if arm == "allkept_fa4":
        spec = r22.Arm("allkept_fa4", model)
        route = r22.make_route(h, r21, spec, audit=True)
    else:
        ctrl = fc.build(arm, model, layers)
        tier = ctrl.tier if ctrl.family == "fixed" else 0.95
        spec = r22.Arm(f"geo:2:disc=fast@{int(round(tier * 100))}", model)
        if hasattr(ctrl, "set_probe"):
            ctrl.set_probe(fused.specs)
        pol = fp.make_policy(h.Policy3, ctrl, layers)
        route = r22.make_route(h, r21, spec, audit=True, policy_cls=pol)
        assert type(route.policy).__name__ == pol.__name__, type(route.policy).__name__
    torch.cuda.reset_peak_memory_stats()
    res = h.generate(row, route)
    acc = r22.accounting(h, r21, spec, route, res)
    uses_probe = ctrl is not None and getattr(ctrl, "act", None) == "probe"
    if uses_probe and acc.get("eligible_tiles"):
        acc["probe_opt_tiles"] = float(fused.opt_tiles)
        acc["effkv_per_call_noprobe"] = acc["effkv_per_call"]
        acc["effkv_per_call"] = acc["effkv_per_call"] + 0.25 * fused.opt_tiles / acc["eligible_tiles"]
    rec = r22.public_record(row, spec, res, acc, prefill_s, panel, torch.cuda.max_memory_allocated() / 2 ** 30, None)
    score, parsed = r2e.judge(row, res["text"])
    pol = getattr(route, "policy", None)
    log = list(getattr(pol, "g2d_log", []) or [])
    end = ctrl.end_request() if ctrl else {}
    rec.update(item_key=row["item_key"], arm=arm, base_arm=spec.name, gate="2F", model=model, cohort=cname,
               cohort_name=row.get("cohort_name", cname), stratum=row.get("stratum"), task=row.get("task"),
               family=row.get("family"), length=row.get("length"), score=score, parsed=parsed,
               controller=ctrl.describe() if ctrl else dict(name="allkept_fa4", family="control"),
               refreshes=len(log), mean_B=sum(e["B"] for e in log) / len(log) if log else None,
               probe_curve_seconds=fused.curve_seconds if uses_probe else None, solve=end.pop("solve", None),
               sigma=end.pop("sigma", None), **{f"ctrl_{k}": v for k, v in end.items()})
    rec.pop("panel", None)
    rec["effkv_per_canvas"] = rec["effkv_per_call"] * rec["N_over_C"] if rec.get("effkv_per_call") is not None else None
    slim = [dict(c=e["c"], t=e["t"], l=e["l"], B=e["B"]) for e in log]
    shard = dict(item=row["id"], idx=row["_idx"], tokens=res["tokens"], text=res["text"], public=rec, refresh_log=slim)
    del route, pol
    return rec, shard


def cmd_run(args):
    os.umask(0o077)
    model = args.model
    c.sealed_guard(args.out, *args.cohorts)
    out = Path(args.out).resolve()
    assert out.is_relative_to(c.STUDY), out
    assert c.read(c.PROTOCOL).get("status") == "frozen", "Gate 2F runs require the frozen protocol"
    if not args.no_lease:
        c.checkpoint()
        c.lease_env()
    torch.set_grad_enabled(False)
    r2e, r21, r22 = bind()
    r21.STATE["model"] = model
    from scripts.llada_value_compile_gate import Gate
    from experiments import gate2e_policy as gp
    from experiments import gate2f_fused as fz
    cohorts = {name: r2e.load_cohort(name, model, args.lbv2_per) for name in args.cohorts}
    all_rows = [r for rows, _ in cohorts.values() for r in rows]
    logf = c.private_dir(c.PRIVATE / "logs") / f"{out.parent.name}_{out.name}_{model}_{int(time.time())}.log"

    def log(msg):
        line = f"[{c.utc()}] {msg}"
        print(line, flush=True)
        with open(logf, "a") as f:
            f.write(line + "\n")
    lease_h = (lambda: round(c.lease_hours(), 4)) if not args.no_lease else (lambda: None)
    t0 = time.perf_counter()
    h = r22.make_harness(r21, model, all_rows, c.STUDY)
    scale = h.rt.SCALE if model == "sdar" else 128 ** -0.5
    ref, fused = gp.Probe(scale, bos=True), fz.FusedProbe(scale, bos=True)
    both = Both(ref, fused)
    layers = tuple(range(c.LAYERS[model]))
    log(f"harness {model} built in {time.perf_counter() - t0:.1f}s lease {lease_h()}")
    binding = dict(gate="2F", ws="3", model=model, out=c.rel(out), utc=c.utc(), lease_hours=lease_h(),
                   **c.git_identity(), gate3=h.gate3, rmsnorm_pin=h.pin_receipt() if model == "sdar" else None,
                   cohorts={k: dict(n=len(v[0]), render_sha256=v[1]) for k, v in cohorts.items()},
                   arms=list(args.arms), read_only=c.read_only_clean(),
                   probe="fused (gate2f_fused.FusedProbe) feeds the arms; Gate 2E reference probe for parity only",
                   harness_build_seconds=time.perf_counter() - t0)
    c.write_public(c.RECEIPTS / f"binding_{out.parent.name}_{out.name}_{model}_{int(time.time())}.json",
                   c.scrub_paths(binding))
    status = "complete"
    try:
        with Gate() as gate:
            for cname, (rows, _) in cohorts.items():
                sub = f"{model}_{cname}"
                rows = [r for r in rows if r["_idx"] in set(args.items)] if args.items else rows
                rows = rows[:args.limit] if args.limit else rows
                shard_root = c.private_dir(c.PRIVATE / "shards" / c.run_key(out) / sub)
                for row in rows:
                    idx = row["_idx"]
                    pending = [a for a in args.arms if not (shard_root / arm_dir(a) / f"item_{idx:03d}.json").exists()]
                    if not pending:
                        continue
                    if not args.no_lease:
                        c.checkpoint(args.stop_hours)
                    prefill_s = r2e.prefill_with_probe(h, row, both)
                    fused.finish()
                    par = parity(model, ref.specs, fused.specs, layers)
                    par.update(item_key=row["item_key"], idx=idx, p0=fused.p0, ref_probe_seconds=ref.seconds,
                               fused_curve_seconds=fused.curve_seconds)
                    c.append_public(out / sub / "parity.jsonl", par)
                    c.write_private(shard_root / "probe" / f"item_{idx:03d}.json",
                                    dict(idx=idx, p0=fused.p0, specs={str(k): v for k, v in fused.specs.items()}))
                    fused.drop()
                    t_item = time.perf_counter()
                    line = {}
                    for a in pending:
                        rec, shard = run_arm(h, row, a, prefill_s, sub, fused, cname)
                        rec["idx"] = idx
                        rec["lease_hours"] = lease_h()
                        c.write_private(shard_root / arm_dir(a) / f"item_{idx:03d}.json", shard)
                        c.append_public(out / sub / arm_dir(a) / "records.jsonl", rec)
                        line[a] = (round(rec["score"], 1), rec["N"], rec["C"], round(rec["effkv_per_call"] or 0, 4))
                        gc.collect()
                        torch.cuda.empty_cache()
                    log(f"{sub} #{idx} {row.get('stratum')} P={len(row['ids'])} prefill={prefill_s:.1f}s "
                        f"lamdiff={par['lam_max_abs_diff']:.2e} same97={par['hmmx@97:c2|same_alloc']} "
                        f"arms={time.perf_counter() - t_item:.1f}s lease={lease_h()} " + json.dumps(line))
            binding["gate_cumulative"] = gate.snapshot()
    except TimeoutError:
        status = "cutoff"
        log("soft cutoff reached")
    fin = dict(gate="2F", model=model, out=c.rel(out), status=status, utc=c.utc(), lease_hours=lease_h(),
               rmsnorm_pin_end=h.pin_receipt() if model == "sdar" else None,
               gate_cumulative=binding.get("gate_cumulative"), **c.git_identity())
    c.write_public(out / f"run_{model}_{status}_{int(time.time())}.json", c.scrub_paths(fin))
    log(f"run {model} {status}")
    sys.stdout.flush()
    os._exit(0 if status == "complete" else 4)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", choices=("sdar", "llada"), required=True)
    r.add_argument("--cohorts", nargs="+", default=["ruler8k"], choices=("ruler8k", "ruler16k", "lbv1", "ruler32k",
                                                                         "lbv2"))
    r.add_argument("--arms", nargs="+", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--items", type=int, nargs="*", default=None)
    r.add_argument("--lbv2-per", type=int, default=8)
    r.add_argument("--stop-hours", type=float, default=c.SOFT_CUTOFF_HOURS)
    r.add_argument("--no-lease", action="store_true")
    args = p.parse_args(argv)
    {"run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
