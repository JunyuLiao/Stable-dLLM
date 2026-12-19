"""Gate 2D (D-081) SDAR / LLaDA GPU runner (exposed dev cohorts only).

One process per model; cohorts run in order, items item-major on a shared prefill (Gate 2C pattern), every requested
arm per item. Arms (``gate2d_control.build`` grammar): ``allkept_fa4`` (matched dense consumer control), ``fix@<s>``
(frozen ``geo:2:disc=fast@s`` through the Gate 2D policy class; bit-exact), ``d1:...`` / ``d2:...`` / ``d12:...``
(dynamic controllers). The frozen kernels / policies / harnesses are imported read-only; the Gate 2A-1 / 2A-2 runner
modules are re-pointed at this study through a namespace copy of ``gate2a2_common`` (no file is modified).

Per (item, arm) the observer records, after every denoising call, the native-sampler step signals of the canvas
(``gate2d_control.step_stats``; private arrays incl. an input-state hash for exact dense-vs-sparse divergence
detection) and feeds the controller; the policy logs every refresh's spectrum / decision / refresh value. Public:
``<out>/<model>_<cohort>/<arm_dir>/records.jsonl`` (no prompts / gold / ids / text). Private (0700):
``private/shards/<out name>/<model>_<cohort>/<arm_dir>/item_<idx>.json`` (tokens, text, step arrays, refresh log).

Cohorts: ``ruler`` = RULER-32K dev26 (Gate 1.14 SDAR / Gate 1.8 LLaDA renders); ``lbv2`` (LLaDA only) = label-free
length-stratified slice of Gate 2A-1 ``llada_seen395`` (strata by prompt tokens [10K, 32K) / [32K, 100K) /
[100K, 131K]; the first ``n`` of each stratum in the pre-registered order, interleaved s, m, l).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import types

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
import torch  # noqa: E402
from experiments import gate1_10_kernels as k10  # noqa: E402,F401  (frozen; bound before the harness swap)
from experiments import gate1_10_policy as p10  # noqa: E402,F401
from experiments import gate1_12_kernels as k12  # noqa: E402,F401
from experiments import gate1_13_kernels as k13  # noqa: E402,F401
from experiments import gate1_13_policy as p13  # noqa: E402,F401
from experiments import gate3_kernels as k3  # noqa: E402,F401
from experiments import gate2d_common as c  # noqa: E402
from experiments import gate2d_control as ctl  # noqa: E402
from experiments import gate2d_policy as gp  # noqa: E402
from experiments import gate2d_spectrum as sp  # noqa: E402,F401

STATE = {}
LBV2_STRATA = (("s", 0, 32768), ("m", 32768, 100000), ("l", 100000, 10 ** 9))


def arm_dir(name):
    return (name.replace("#", "_r").replace("|", "+").replace(":", "_").replace("@", "at").replace("/", "_").replace("=", "")
            .replace(">", "").replace("-", "m"))


# ================================================================================================ binding
def bound_common():
    from experiments import gate2a2_common as g
    ns = types.ModuleType("gate2d_bound_gate2a2_common")
    ns.__dict__.update({k: v for k, v in vars(g).items() if not k.startswith("__")})
    ns.__dict__.update(STUDY=c.STUDY, LEASE=c.LEASE, PRIVATE=c.PRIVATE, PRIVATE_CACHE=c.PRIVATE_CACHE,
                       PROTOCOL=c.PROTOCOL, WORKER_CUTOFF_HOURS=c.SOFT_CUTOFF_HOURS, HARD_CAP_HOURS=c.HARD_CAP_HOURS,
                       lease_hours=c.lease_hours,
                       checkpoint=lambda stop_hours=c.SOFT_CUTOFF_HOURS, lease=None: c.checkpoint(stop_hours),
                       lease_env=c.lease_env, bind_caches=c.bind_caches, sealed_guard=c.sealed_guard,
                       read_only_clean=c.read_only_clean, gate2d=True)
    return ns


def bind():
    ns = bound_common()
    from experiments import gate2a1_longbench_runner as r21
    from experiments import gate2a2_ruler_runner as r22
    from experiments import gate1_15_sota, gate1_bvsa_selectors, gate1_14_policy, gate1_8_kernels  # noqa: F401
    from experiments import gate1_12_kernels, gate2m_common, gate2a1_common, gate2a2_common  # noqa: F401
    r21.c = ns
    r22.c = ns
    STATE.update(ns=ns, r21=r21, r22=r22)
    return ns, r21, r22


# ================================================================================================ cohorts
def ruler_dev26(model):
    """(rows incl. private gold, render sha) of the exposed RULER-32K dev26 render."""
    c.sealed_guard(f"{model}_ruler32k_dev26")
    if model == "sdar":
        from experiments import gate1_14_sdar_runner as r14
        STATE["r21"].repoint()
        raw, sha_ = r14.load_rows("ruler32k")
    else:
        from scripts.ruler import llada4k  # noqa: F401
        from experiments import gate1_8_llada_runner as r8
        raw, _, _, sha_, _ = r8.ruler_rows("ruler32k")
    rows = []
    for i, r in enumerate(raw):
        row = {k: v for k, v in r.items() if k in ("id", "prompt", "ids", "budget", "seed", "answer_prefix", "task")}
        row.setdefault("prompt", "")
        row.update(_idx=i, _gold=dict(task_base=r["task_base"], outputs=list(r["outputs"])), cohort="ruler",
                   stratum=r["task"], item_key=c.item_key(model, r["id"]))
        rows.append(row)
    assert len(rows) == 26 and [r["task"] for r in rows].count("cwe") == 2
    return rows, sha_


def lbv2_slice(n_per):
    """Label-free length-stratified slice of the exposed ``llada_seen395`` render (gold attached privately)."""
    from experiments import gate2a1_common as g21
    c.sealed_guard("llada_lbv2_seen")
    man = g21.read(g21.COHORTS / "cohort_manifest.json")["cohorts"]["llada_seen395"]
    path = g21.PRIVATE / "cohorts" / "llada_seen395.json"
    assert g21.sha(path) == man["private_sha256"], "llada_seen395 render drifted from its manifest"
    raw = g21.read(path)
    assert [g21.item_key(r["id"]) for r in raw] == man["order_item_keys"]
    data, _ = g21.load_dataset_checked()
    gold = {d["_id"]: d["answer"] for d in data}
    picked = {s: [] for s, _, _ in LBV2_STRATA}
    for pos, r in enumerate(raw):
        for s, lo, hi in LBV2_STRATA:
            if lo <= r["prompt_tokens"] < hi and len(picked[s]) < n_per:
                picked[s].append((pos, r))
    rows = []
    for j in range(n_per):
        for s, _, _ in LBV2_STRATA:
            if j < len(picked[s]):
                pos, r = picked[s][j]
                rows.append(dict(id=r["id"], prompt=r["prompt"], ids=r["ids"], budget=g21.MAX_NEW, seed=g21.SEED,
                                 answer_prefix="", task=r["domain"], domain=r["domain"],
                                 input_sha256=r.get("input_sha256", ""), cohort="lbv2", stratum=s, length=r["length"],
                                 difficulty=r["difficulty"], _gold=gold[r["id"]], _src_pos=pos,
                                 item_key=c.item_key("llada", r["id"])))
    for i, r in enumerate(rows):
        r["_idx"] = i
    return rows, man["private_sha256"]


def judge(row, text):
    if row["cohort"] == "ruler":
        from experiments import gate2a2_common as g22
        return float(g22.judge(text, row["_gold"])["score"])
    from experiments import gate2a1_common as g21
    j = g21.judge(text, row["_gold"])
    return 100. * float(j["correct"]), bool(j["parsed"])


# ================================================================================================ observer
class Observer:
    """Per (item, arm) native-sampler observer: step signals after every denoising call + controller feedback."""

    def __init__(self, model, controller):
        self.model, self.ctrl = model, controller
        self.tau = c.THRESHOLD[model]
        self.mask_id = c.MASK_ID[model]
        self.steps, self.private = [], []
        self.canvas_start, self.canvas, self.call, self.prev = None, 0, 0, None

    def step(self, ids, start, logits):
        if start != self.canvas_start:
            self.canvas_start = start
            self.canvas += 1
            self.call = 0
            self.prev = None
        self.call += 1
        masked = ids == self.mask_id
        summ, priv = ctl.step_stats(logits, masked, self.tau, self.prev, in_ids=ids.tolist())
        summ.update(c=self.canvas, t=self.call)
        priv.update(c=self.canvas, t=self.call)
        self.steps.append(summ)
        self.private.append(priv)
        self.prev = priv
        if self.ctrl is not None:
            self.ctrl.on_step(summ)


def install_step_hook(h):
    """Instance-level wrap of the harness forward (SDAR ``Engine.forward`` / LLaDA ``_llada_forward``) feeding the
    active observer; the native computation is unchanged."""
    if getattr(h, "g2d_hooked", False):
        return
    if h.model == "sdar":
        eng = h.engine
        orig = eng.forward

        def forward(ids, start, phase, route=None, logits=True):
            out = orig(ids, start, phase, route, logits)
            obs = STATE.get("obs")
            if obs is not None and phase == "denoise" and out is not None:
                obs.step(ids, start, out)
            return out
        eng.forward = forward
    else:
        hh = h.h
        base = hh._llada_forward

        def forward(input_ids=None, attention_mask=None, position_ids=None, **kw):
            ids_all = input_ids if input_ids is not None else kw.get("inputs")
            joint = bool(hh.in_joint)
            result = base(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, **kw)
            obs = STATE.get("obs")
            if obs is not None and joint and result.logits is not None:
                rt = hh.runtime
                s, e = rt.block_start, rt.block_end
                obs.step(ids_all[0, s:e], s, result.logits.tensor[0])
            return result
        hh._llada_forward = forward
    h.g2d_hooked = True


# ================================================================================================ one (item, arm)
def run_arm(h, row, arm, prefill_s, panel):
    ns, r21, r22 = STATE["ns"], STATE["r21"], STATE["r22"]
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
        pol = gp.make_policy(h.Policy3, ctrl, layers)
        route = r22.make_route(h, r21, spec, audit=True, policy_cls=pol)
        assert type(route.policy).__name__ == pol.__name__, type(route.policy).__name__
    obs = Observer(model, ctrl)
    STATE["obs"] = obs
    torch.cuda.reset_peak_memory_stats()
    try:
        res = h.generate(row, route)
    finally:
        STATE["obs"] = None
    acc = r22.accounting(h, r21, spec, route, res)
    rec = r22.public_record(row, spec, res, acc, prefill_s, panel, torch.cuda.max_memory_allocated() / 2 ** 30, None)
    sc = judge(row, res["text"])
    score, parsed = (sc if isinstance(sc, tuple) else (sc, None))
    pol = getattr(route, "policy", None)
    log = list(getattr(pol, "g2d_log", []) or [])
    tiers = [e["tier"] for e in log]
    rec.update(item_key=row["item_key"], arm=arm, base_arm=spec.name, gate="2D", model=model, cohort=row["cohort"],
               stratum=row.get("stratum"), length=row.get("length"), score=score, parsed=parsed,
               controller=ctrl.describe() if ctrl else dict(name="allkept_fa4", family="control"),
               refreshes=len(log), forced_refreshes=int(getattr(pol, "g2d_forced_calls", 0) or 0),
               vetoed_refreshes=int(getattr(pol, "g2d_vetoed", 0) or 0),
               mean_B=sum(e["B"] for e in log) / len(log) if log else None,
               mean_tier=(sum(t for t in tiers if isinstance(t, float)) / len(tiers)) if tiers else None,
               steps_observed=len(obs.steps), forced_steps=sum(s.get("forced", 0) for s in obs.steps),
               **{f"ctrl_{k}": v for k, v in (ctrl.end_request() if ctrl else {}).items()})
    rec.pop("panel", None)
    shard = dict(item=row["id"], idx=row["_idx"], tokens=res["tokens"], text=res["text"], public=rec,
                 steps=obs.private, step_summary=obs.steps, refresh_log=log,
                 trace=ctrl.trace if ctrl is not None else None)
    del route, pol
    return rec, shard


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
    assert proto.get("status") == "frozen", "Gate 2D runs require the frozen protocol"
    if not args.no_lease:
        c.checkpoint()
        c.lease_env()
    torch.set_grad_enabled(False)
    ns, r21, r22 = bind()
    r21.STATE["model"] = model
    from scripts.llada_value_compile_gate import Gate
    cohorts = {}
    for name in args.cohorts:
        if name == "ruler":
            cohorts[name] = ruler_dev26(model)
        elif name == "lbv2":
            assert model == "llada", "LBv2 slice is LLaDA-only (SDAR LongBench-v2 cohorts are Gate 2 confirmation splits)"
            cohorts[name] = lbv2_slice(args.lbv2_per)
        else:
            raise SystemExit(f"unknown cohort {name}")
    all_rows = [r for rows, _ in cohorts.values() for r in rows]
    logf = c.private_dir(c.PRIVATE / "logs") / f"{out.name}_{model}_{int(time.time())}.log"

    def log(msg):
        line = f"[{c.utc()}] {msg}"
        print(line, flush=True)
        with open(logf, "a") as f:
            f.write(line + "\n")
    t0 = time.perf_counter()
    h = r22.make_harness(r21, model, all_rows, c.STUDY)
    install_step_hook(h)
    lease_h = (lambda: round(c.lease_hours(), 4)) if not args.no_lease else (lambda: None)
    log(f"harness {model} built in {time.perf_counter() - t0:.1f}s lease {lease_h()}")
    binding = dict(gate="2D", model=model, out=c.rel(out), utc=c.utc(), lease_hours=lease_h(), **c.git_identity(),
                   gate3=h.gate3, rmsnorm_pin=h.pin_receipt() if model == "sdar" else None,
                   cohorts={k: dict(n=len(v[0]), render_sha256=v[1]) for k, v in cohorts.items()},
                   arms=list(args.arms), read_only=c.read_only_clean(),
                   harness_build_seconds=time.perf_counter() - t0, step_hook="instance wrap of the harness forward")
    c.write_public(c.RECEIPTS / f"binding_{out.name}_{model}_{int(time.time())}.json", c.scrub_paths(binding))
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
                    prefill_s = h.prefill(row)
                    t_item = time.perf_counter()
                    line = {}
                    for a in pending:
                        rec, shard = run_arm(h, row, a, prefill_s, sub)
                        rec["idx"] = idx
                        rec["lease_hours"] = lease_h()
                        c.write_private(shard_root / arm_dir(a) / f"item_{idx:03d}.json", shard)
                        c.append_public(out / sub / arm_dir(a) / "records.jsonl", rec)
                        line[a] = (round(rec["score"], 1), rec["N"], rec["C"], round(rec["effkv_per_call"] or 0, 4),
                                   rec["forced_refreshes"])
                        release_gpu()
                    log(f"{sub} #{idx} {row.get('stratum')} P={len(row['ids'])} prefill={prefill_s:.1f}s "
                        f"arms={time.perf_counter() - t_item:.1f}s lease={lease_h()} " + json.dumps(line))
            binding["gate_cumulative"] = gate.snapshot()
    except TimeoutError:
        status = "cutoff"
        log("soft cutoff reached")
    fin = dict(gate="2D", model=model, out=c.rel(out), status=status, utc=c.utc(), lease_hours=lease_h(),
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
    r.add_argument("--cohorts", nargs="+", default=["ruler"])
    r.add_argument("--arms", nargs="+", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--items", type=int, nargs="*", default=None, help="restrict to these cohort _idx values")
    r.add_argument("--lbv2-per", type=int, default=8)
    r.add_argument("--stop-hours", type=float, default=c.SOFT_CUTOFF_HOURS)
    r.add_argument("--no-lease", action="store_true", help="CPU/dev only: never used for reported runs")
    args = p.parse_args(argv)
    {"run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
