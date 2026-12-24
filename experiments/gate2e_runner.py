"""Gate 2E (D-083) SDAR / LLaDA GPU runner (exposed / new dev cohorts only).

One process per model; cohorts in order, items item-major on a shared prefill, every requested arm per item. The Gate
2D runner (``gate2d_runner``: harness binding, step observer, RULER-32K dev26 and LLaDA LBv2 slices) is reused
read-only through a namespace re-bound to this study; arms are built by ``gate2e_control.build`` and run through
``gate2e_policy.make_policy``.

New here: the zero-extra-pass prefill probe (``gate2e_policy.Probe``, installed only while the shared prefill runs;
its per-layer spectra feed every probe-activated controller and are kept privately for the Stage 1 fidelity audit), the
RULER 8K / 16K and LongBench v1 dev cohorts (``gate2e_cohorts``) and the official LongBench v1 scorer.

Arms: ``allkept_fa4``; ``fix@<s>`` (frozen ``geo:2:disc=fast@s`` + Call-1 budget-curve logging; bit-exact);
``hmmx@<lv>[:c<c>][:call1]``; ``auto:<rule>[:mmx|flat|uni][:c<c>][:call1]``. Public records
``<out>/<model>_<cohort>/<arm_dir>/records.jsonl``; private shards ``private/shards/<run key>/...``.
"""
from __future__ import annotations

import argparse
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
from experiments import gate2e_common as c  # noqa: E402
from experiments import gate2e_control as ctl  # noqa: E402
from experiments import gate2e_policy as gp  # noqa: E402
from experiments import gate2e_cohorts as co  # noqa: E402
from experiments import gate2d_runner as r2d  # noqa: E402

STATE = {}
COHORTS = ("ruler8k", "ruler16k", "lbv1", "ruler32k", "lbv2")


def bind():
    ns = c.bound_gate2d()
    r2d.c = ns
    nsa, r21, r22 = r2d.bind()
    STATE.update(ns=ns, nsa=nsa, r21=r21, r22=r22)
    return nsa, r21, r22


def arm_dir(name):
    return r2d.arm_dir(name)


def load_cohort(name, model, lbv2_per):
    if name in ("ruler8k", "ruler16k", "lbv1"):
        rows = co.load(f"{name}_dev", model)
        return rows, c.sha(c.RENDERED / f"{name}_dev.{model}.json")
    if name == "ruler32k":
        return r2d.ruler_dev26(model)
    if name == "lbv2":
        assert model == "llada"
        return r2d.lbv2_slice(lbv2_per)
    raise SystemExit(f"unknown cohort {name}")


def judge(row, text):
    if row["cohort"] == "lbv1":
        return co.lbv1_score(row["task"], text, row["_gold"]), None
    sc = r2d.judge(row, text)
    return sc if isinstance(sc, tuple) else (sc, None)


# ================================================================================================ probe
def make_probe(h):
    scale = h.rt.SCALE if h.model == "sdar" else 128 ** -0.5
    probe = gp.Probe(scale, bos=True)
    STATE["probe"] = probe
    return probe


def prefill_with_probe(h, row, probe):
    p0 = (len(row["ids"]) // 32) * 32
    probe.reset(p0)
    if h.model == "sdar":
        undo = gp.install_sdar_probe(h.engine, probe)
    else:
        undo = gp.install_llada_probe(h.a.base, probe)
    try:
        prefill_s = h.prefill(row)
    finally:
        undo()
    return prefill_s


# ================================================================================================ one (item, arm)
def run_arm(h, row, arm, prefill_s, panel, probe, record=0):
    r21, r22 = STATE["r21"], STATE["r22"]
    model = h.model
    layers = tuple(range(c.LAYERS[model]))
    ctrl = None
    if arm == "allkept_fa4":
        spec = r22.Arm("allkept_fa4", model)
        route = r22.make_route(h, r21, spec, audit=True)
    else:
        ctrl = ctl.build(arm, model, layers)
        tier = ctrl.tier if ctrl.family == "fixed" else 0.95
        spec = r22.Arm(f"geo:2:disc=fast@{int(round(tier * 100))}", model)
        if hasattr(ctrl, "set_probe"):
            ctrl.set_probe(probe.specs)
        pol = gp.make_policy(h.Policy3, ctrl, layers)
        route = r22.make_route(h, r21, spec, audit=True, policy_cls=pol, record_masks=record)
        assert type(route.policy).__name__ == pol.__name__, type(route.policy).__name__
    obs = r2d.Observer(model, ctrl)
    r2d.STATE["obs"] = obs
    torch.cuda.reset_peak_memory_stats()
    try:
        res = h.generate(row, route)
    finally:
        r2d.STATE["obs"] = None
    acc = r22.accounting(h, r21, spec, route, res)
    uses_probe = ctrl is not None and getattr(ctrl, "act", None) == "probe"
    if uses_probe and acc.get("eligible_tiles"):
        acc["probe_opt_tiles"] = float(probe.opt_tiles)
        acc["effkv_per_call_noprobe"] = acc["effkv_per_call"]
        acc["effkv_per_call"] = acc["effkv_per_call"] + 0.25 * probe.opt_tiles / acc["eligible_tiles"]
    rec = r22.public_record(row, spec, res, acc, prefill_s, panel, torch.cuda.max_memory_allocated() / 2 ** 30, None)
    score, parsed = judge(row, res["text"])
    pol = getattr(route, "policy", None)
    log = list(getattr(pol, "g2d_log", []) or [])
    end = ctrl.end_request() if ctrl else {}
    rec.update(item_key=row["item_key"], arm=arm, base_arm=spec.name, gate="2E", model=model, cohort=row["cohort"],
               cohort_name=row.get("cohort_name", row["cohort"]), stratum=row.get("stratum"), task=row.get("task"),
               family=row.get("family"), length=row.get("length"), score=score, parsed=parsed,
               controller=ctrl.describe() if ctrl else dict(name="allkept_fa4", family="control"),
               refreshes=len(log), mean_B=sum(e["B"] for e in log) / len(log) if log else None,
               steps_observed=len(obs.steps), forced_steps=sum(s.get("forced", 0) for s in obs.steps),
               probe_seconds=probe.seconds if uses_probe else None, solve=end.pop("solve", None),
               sigma=end.pop("sigma", None), **{f"ctrl_{k}": v for k, v in end.items()})
    rec.pop("panel", None)
    rec["effkv_per_canvas"] = rec["effkv_per_call"] * rec["N_over_C"] if rec.get("effkv_per_call") is not None else None
    slim = [dict(c=e["c"], t=e["t"], l=e["l"], tier=e["tier"], B=e["B"], quota=e["quota"], cap=e["cap"],
                 kept_opt=e["kept_opt"], spec=e["spec"]) for e in log]
    shard = dict(item=row["id"], idx=row["_idx"], tokens=res["tokens"], text=res["text"], public=rec,
                 step_summary=obs.steps, refresh_log=slim)
    masks = r21.masks_of(route) if record else []
    del route, pol
    return rec, shard, masks


def maps_dir(out, sub, arm):
    """Stage 3 keep maps (bool tile maps, no tokens) stay under mode-0700 ``private/``; ``gate1_16_e2e.first_events``
    reads ``<leaf>/private/masks_*.pt``."""
    return c.PRIVATE / "stage3_maps" / c.run_key(out) / sub / arm_dir(arm) / "private"


def layers_of(model):
    return tuple(range(c.LAYERS[model]))


def release_gpu():
    import gc
    gc.collect()
    torch.cuda.empty_cache()


# ================================================================================================ run
def cmd_run(args):
    os.umask(0o077)
    model = args.model
    c.sealed_guard(args.out, *args.cohorts)
    out = Path(args.out).resolve()
    assert out.is_relative_to(c.STUDY), out
    proto = json.loads(c.PROTOCOL.read_text())
    assert proto.get("status") == "frozen", "Gate 2E runs require the frozen protocol"
    if not args.no_lease:
        c.checkpoint()
        c.lease_env()
    torch.set_grad_enabled(False)
    nsa, r21, r22 = bind()
    r21.STATE["model"] = model
    from scripts.llada_value_compile_gate import Gate
    cohorts = {name: load_cohort(name, model, args.lbv2_per) for name in args.cohorts}
    all_rows = [r for rows, _ in cohorts.values() for r in rows]
    logf = c.private_dir(c.PRIVATE / "logs") / f"{out.parent.name}_{out.name}_{model}_{int(time.time())}.log"

    def log(msg):
        line = f"[{c.utc()}] {msg}"
        print(line, flush=True)
        with open(logf, "a") as f:
            f.write(line + "\n")
    t0 = time.perf_counter()
    h = r22.make_harness(r21, model, all_rows, c.STUDY)
    r2d.install_step_hook(h)
    probe = make_probe(h)
    lease_h = (lambda: round(c.lease_hours(), 4)) if not args.no_lease else (lambda: None)
    log(f"harness {model} built in {time.perf_counter() - t0:.1f}s lease {lease_h()}")
    binding = dict(gate="2E", model=model, out=c.rel(out), utc=c.utc(), lease_hours=lease_h(), **c.git_identity(),
                   gate3=h.gate3, rmsnorm_pin=h.pin_receipt() if model == "sdar" else None,
                   cohorts={k: dict(n=len(v[0]), render_sha256=v[1]) for k, v in cohorts.items()},
                   arms=list(args.arms), read_only=c.read_only_clean(),
                   probe="last prompt block of the shared prefill (frozen fast_lse, probe-private FP8 keys)",
                   harness_build_seconds=time.perf_counter() - t0, step_hook="instance wrap of the harness forward")
    c.write_public(c.RECEIPTS / f"binding_{out.parent.name}_{out.name}_{model}_{int(time.time())}.json",
                   c.scrub_paths(binding))
    status = "complete"
    try:
        with Gate() as gate:
            for cname, (rows, _) in cohorts.items():
                sub = f"{model}_{cname}"
                if args.profile:
                    log(f"layer profile {ctl.load_profile(args.profile, model, cname)} for {sub}")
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
                    prefill_s = prefill_with_probe(h, row, probe)
                    c.write_private(shard_root / "probe" / f"item_{idx:03d}.json",
                                    dict(idx=idx, p0=probe.p0, seconds=probe.seconds, opt_tiles=probe.opt_tiles,
                                         specs={str(k): v for k, v in probe.specs.items()}))
                    c.append_public(out / sub / "probe.jsonl", dict(item_key=row["item_key"], idx=idx, p0=probe.p0,
                                                                     probe_seconds=probe.seconds,
                                                                     layers=gp.probe_public(probe.specs)))
                    t_item = time.perf_counter()
                    line = {}
                    for a in pending:
                        rec_n = (2 if ":call1" in a else 1) * len(layers_of(model)) \
                            if a in args.record_arms and idx in args.record_items else 0
                        rec, shard, masks = run_arm(h, row, a, prefill_s, sub, probe, record=rec_n)
                        if masks:
                            mdir = c.private_dir(maps_dir(out, sub, a))
                            torch.save(masks, mdir / f"masks_{idx:03d}.pt")
                            rec["masks_recorded"] = len(masks)
                        rec["idx"] = idx
                        rec["lease_hours"] = lease_h()
                        c.write_private(shard_root / arm_dir(a) / f"item_{idx:03d}.json", shard)
                        c.append_public(out / sub / arm_dir(a) / "records.jsonl", rec)
                        line[a] = (round(rec["score"], 1), rec["N"], rec["C"], round(rec["effkv_per_call"] or 0, 4))
                        release_gpu()
                    log(f"{sub} #{idx} {row.get('stratum')} P={len(row['ids'])} prefill={prefill_s:.1f}s "
                        f"probe={probe.seconds:.2f}s arms={time.perf_counter() - t_item:.1f}s lease={lease_h()} "
                        + json.dumps(line))
            binding["gate_cumulative"] = gate.snapshot()
    except TimeoutError:
        status = "cutoff"
        log("soft cutoff reached")
    fin = dict(gate="2E", model=model, out=c.rel(out), status=status, utc=c.utc(), lease_hours=lease_h(),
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
    r.add_argument("--cohorts", nargs="+", default=["ruler8k"], choices=COHORTS)
    r.add_argument("--arms", nargs="+", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--items", type=int, nargs="*", default=None)
    r.add_argument("--lbv2-per", type=int, default=16)
    r.add_argument("--stop-hours", type=float, default=c.SOFT_CUTOFF_HOURS)
    r.add_argument("--no-lease", action="store_true")
    r.add_argument("--profile", default=None, help="layer-profile file for hmmx@..:prof arms (leave-cohort-out)")
    r.add_argument("--record-arms", nargs="*", default=[], help="Stage 3: save the first refresh event's keep maps")
    r.add_argument("--record-items", type=int, nargs="*", default=[])
    args = p.parse_args(argv)
    {"run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
