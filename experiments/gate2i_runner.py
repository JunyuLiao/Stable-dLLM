"""Gate 2I (D-092) live closed-loop runner for SDAR-8B-Chat-b32 and LLaDA2.2-mini.

``dev``     Stage 2: the exposed Gate 2H dev cohorts (guard: exposed material only).
``unseen``  Stage 3: one frozen Gate 2A-1 / 2A-2 / 2S-1 panel per process (guard: Stage 2 lock required), with the
            reference run's harness capacity, renders, seeds and scorers, so records pair bit for bit with the earlier
            dense / ``allkept_fa4`` / ``fix@95`` / SOTA records of the same panel.

Every item is prefilled once; all arms decode it from the same prefix K / V. Arms run through
``gate2i_policy.Controller2I`` (the kernels timed in Stages 1 / 4) inside the unchanged Gate 2H route wrappers.
Public ``<out>/<panel>/<arm>/records.jsonl`` holds no prompt, gold, token id or text; raw shards and numeric refresh
traces stay in mode-0700 ``private/``. ``--parity K`` re-derives every drift refresh of the first K items with the
frozen kernels from the reference queries and records the differences.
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
from experiments import gate1_10_kernels as k10  # noqa: E402
from experiments import gate2i_common as c  # noqa: E402
from experiments import gate2i_policy as gp  # noqa: E402
from experiments import gate2h_runner as h2  # noqa: E402
from experiments import gate3_kernels as k3  # noqa: E402

arm_dir = h2.arm_dir
CONTROLS = ("allkept_fa4", "native_dense")
REFERENCE = {                                                                  # existing records joined per panel
    "sdar_lbv2": c.GATE2A1 / "stage1_sdar/attempt001",
    "sdar_ruler32k": c.GATE2A2 / "stage1_sdar_32k/attempt001",
    "llada_ruler32k": c.GATE2A2 / "stage2_llada_32k/attempt001",
    "llada_ruler128k": c.GATE2A2 / "stage3_llada_128k/attempt001",
    "llada_lbv2_unseen108": c.GATE2A1 / "stage2_llada/attempt001/unseen108",
    "llada_lbv2_strat100": c.GATE2A1 / "stage2_llada/attempt001/seen395",
}


class ParityController(gp.Controller2I):
    """Adds the frozen-path re-derivation of every drift refresh (audit only).

    A head that does not rescan keeps the scores of its last rescan: old queries AND the current block's own keys as
    they were then (the mandatory tail tiles, which change at every denoising step). The reference therefore scores
    every head against a per-head snapshot of those tail keys."""

    checks = None

    def reset_request(self):
        super().reset_request()
        self.tail_ref = {}

    def decide_and_select(self, layer, q, k_src, f8, length, m0, *a, **kw):
        out = super().decide_and_select(layer, q, k_src, f8, length, m0, *a, **kw)
        if m0 > 0 and self.trace[-1][3] == gp.FULL:
            self.tail_ref[layer] = k_src[:, 64 * m0:length].clone()
        return out

    def drift_refresh(self, layer, q, k, f8, length, m0, tiles, mandatory, budget, arm):
        keep, did = super().drift_refresh(layer, q, k, f8, length, m0, tiles, mandatory, budget, arm)
        if did and self.checks is not None:
            from experiments import gate1_13_policy as p13
            act = self.drift_state[layer].active.ne(0)
            self.tail_ref[layer][act] = k[act, 64 * m0:length]
            kk = k.clone()
            kk[:, 64 * m0:length] = self.tail_ref[layer]
            qr, units = self.q_ref[layer], q.shape[0]
            quota, cap, floor = p13.plan(arm, budget, m0)
            lm = k3.fast_lse(qr, kk, f8.buf, f8.chan, self.scale, m0, length,
                             out=torch.empty((units, tiles, q.shape[1]), device=q.device))
            work = k10.FloorWorkspace(units, tiles, q.shape[1], cap, tiles, q.device)
            ref = k3.select_principled_fast(lm, mandatory, cap, units * quota, form=arm.rank, tiles=tiles,
                                            mandatory_tiles=mandatory, bos=arm.bos, q=qr, k=kk, scale=self.scale,
                                            units_per_kv=units // k.shape[0], workspace=work, floor=floor)
            self.checks.append((int((ref != keep).sum()), int((lm != self.lm_cache[layer]).sum())))
        return keep, did


def unseen_rows(panel):
    """(rows with private gold, capacity rows, judge) of a Stage 3 panel; loaded before any runner rebinding."""
    c.unseen_guard(panel)
    from experiments import gate2s1_runner as s1
    from experiments import gate2a1_common as g21
    from experiments import gate2a2_common as g22
    if panel in ("sdar_ruler32k", "llada_ruler32k", "llada_ruler128k"):
        rows, cap = s1.panel_rows(panel, gold=True), s1.capacity_rows(panel)
        for r in rows:
            r["item_key"] = g22.item_key(r["id"])
        return rows, cap, lambda row, text: (g22.judge(text, row["gold"])["score"], True)
    if panel == "llada_lbv2_strat100":
        rows, cap = s1.panel_rows(panel, gold=True), s1.capacity_rows(panel)
    else:
        name = dict(sdar_lbv2="sdar_le32k", llada_lbv2_unseen108="llada_long108")[panel]
        rows, cap = s1.lbv2_rows(name, gold=True), s1.lbv2_rows(name, gold=False)

    def judge(row, text):
        j = g21.judge(text, row["gold"])
        return 100. * j["correct"], j["parsed"]
    for r in rows:
        r["item_key"] = g21.item_key(r["id"])
    return rows, cap, judge


def install_mask_hooks(h, ref):
    """Expose the current block's still-masked rows (``ids == MASK``) to the controller."""
    if h.model == "sdar":
        eng, fwd = h.engine, h.engine.forward

        def forward(ids, start, phase, route=None, logits=True):
            if phase == "denoise":
                ref[0] = ids == c.MASK_ID["sdar"]
            return fwd(ids, start, phase, route, logits)
        eng.forward = forward
        return
    hh, fwd = h.h, h.h._llada_forward

    def forward(input_ids=None, attention_mask=None, position_ids=None, **kw):
        ids = input_ids if input_ids is not None else kw.get("inputs")
        ref[0] = ids[0, hh.runtime.block_start:hh.runtime.block_end] == c.MASK_ID["llada"] \
            if hh.in_joint and ids is not None else None
        return fwd(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, **kw)
    hh._llada_forward = forward


def run_arm(h, r21, r22, row, arm, judge, prefill_s, panel, mask_ref, parity=False):
    model, layers, ctrl = h.model, tuple(range(c.LAYERS[h.model])), None
    if arm in CONTROLS:
        spec = r22.Arm(arm, model)
        route = r22.make_route(h, r21, spec, audit=True)
    else:
        rspec = gp.parse(arm)
        scale = h.rt.SCALE if model == "sdar" else 128 ** -0.5
        ctrl = (ParityController if parity else gp.Controller2I)(rspec, model, layers, 8 if model == "sdar" else 4,
                                                                 128, scale)
        if parity:
            ctrl.checks = []
        spec = r22.Arm(f"geo:2:disc=fast@{int(round(rspec.skip * 100))}", model)
        raw = r22.make_route(h, r21, spec, audit=True, policy_cls=h2.make_g2h_policy(h.Policy3, ctrl))
        route = h2.wrap_route_for_g2h(model, h, raw, ctrl, mask_ref)
    torch.cuda.reset_peak_memory_stats()
    res = h.generate(row, route)
    inner = route.inner if ctrl is not None and model == "sdar" else route
    acc = r22.accounting(h, r21, spec, inner, res)
    rec = r22.public_record(row, spec, res, acc, prefill_s, panel, torch.cuda.max_memory_allocated() / 2 ** 30, None)
    score, parsed = judge(row, res["text"])
    rec.update(item_key=row["item_key"], idx=row["_idx"], gate="2I", arm=arm, base_arm=spec.name, model=model,
               panel=panel, cohort=row.get("cohort"), stratum=row.get("stratum"), task=row.get("task"),
               family=row.get("family"), length=row.get("length"), difficulty=row.get("difficulty"), score=score,
               parsed=parsed, lease_hours=round(c.lease_hours(), 4))
    trace = None
    if ctrl is not None:
        s = ctrl.summary()
        trace = gp.compact_trace(ctrl.trace, len(layers))
        st = gp.trace_stats(trace, ctrl.kv_heads)
        elig, kept = max(float(acc["eligible_tiles"]), 1.), float(acc["kept_tiles"])
        effkv = (kept + 0.25 * s["disc_opt_tiles"]) / elig
        rec.update(f_layer_refresh=round(s["f_layer_refresh"], 5), f_kv_full=round(s["f_kv_full"], 5),
                   dense_s0_layer_calls=s["dense_s0_layer_calls"], carry_s0_layer_calls=s["carry_s0_layer_calls"],
                   disc_opt_tiles=s["disc_opt_tiles"], effkv_per_call=effkv,
                   effkv_per_canvas=effkv * rec["N_over_C"], refresh_by_call=st["by_call"],
                   layer_call_kinds={k: st[k] for k in ("dense", "carry", "full", "part", "held")})
        if parity:
            rec["parity"] = dict(checks=len(ctrl.checks), keep_diff=sum(x for x, _ in ctrl.checks),
                                 log_mass_diff=sum(y for _, y in ctrl.checks))
    return rec, dict(item=row["id"], idx=row["_idx"], tokens=res["tokens"], text=res["text"], trace=trace, public=rec)


def reference_digests(panel, arm="fix@95"):
    """item_key -> output digest of the earlier ``geo@95`` (= ``fix@95``) records of a Stage 3 panel."""
    p = REFERENCE[panel] / "geo_2_disc-fast-95/records.jsonl"
    return {r["item_key"]: r["output_sha256"] for r in c.load_jsonl(p)} if p.exists() else {}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("dev", "unseen"))
    p.add_argument("--model", choices=("sdar", "llada"), required=True)
    p.add_argument("--panels", nargs="+", required=True)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--smoke-arms", nargs="*", default=[], help="extra arms run on the first --smoke items only")
    p.add_argument("--smoke", type=int, default=2)
    p.add_argument("--parity", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--stop-hours", type=float, default=c.SOFT_CUTOFF_HOURS)
    args = p.parse_args(argv)
    os.umask(0o077)
    out = Path(args.out).resolve()
    assert out.is_relative_to(c.STUDY) and c.read(c.PROTOCOL).get("status") == "frozen"
    if args.stage == "dev":
        c.dev_guard(out.relative_to(c.STUDY), *args.panels)
        assert set(args.panels) <= set(c.DEV_COHORTS[args.model])
    else:
        assert len(args.panels) == 1, "one unseen panel per process (reference harness capacity)"
        c.unseen_guard(*args.panels)
        assert c.PANELS[args.panels[0]]["model"] == args.model
    for a in args.arms + args.smoke_arms:
        if a not in CONTROLS:
            gp.parse(a)
    c.checkpoint(args.stop_hours)
    c.lease_env()
    torch.set_grad_enabled(False)
    data = {}
    if args.stage == "unseen":
        rows, cap_rows, judge = unseen_rows(args.panels[0])
        assert len(rows) == c.PANELS[args.panels[0]]["n"], len(rows)
        data[args.panels[0]] = (rows, judge)
    c.rebind_gate2e(c.dev_guard if args.stage == "dev" else c.unseen_or_dev_guard)
    from experiments import gate2e_runner as r2e
    from scripts.llada_value_compile_gate import Gate
    _, r21, r22 = r2e.bind()
    r21.STATE["model"] = args.model
    if args.stage == "dev":
        for name in args.panels:
            data[name] = (r2e.load_cohort(name, args.model, 8)[0], r2e.judge)
        cap_rows = [r for rows, _ in data.values() for r in rows]
    logf = c.private_dir(c.PRIVATE / "logs") / f"{args.stage}_{args.model}_{int(time.time())}.log"

    def log(msg):
        line = f"[{c.utc()}] {msg}"
        print(line, flush=True)
        with open(logf, "a") as f:
            f.write(line + "\n")
    t0 = time.perf_counter()
    h = r22.make_harness(r21, args.model, cap_rows, c.STUDY)
    log(f"harness {args.model} built in {time.perf_counter() - t0:.1f}s lease={c.lease_hours():.3f}h")
    mask_ref = [None]
    install_mask_hooks(h, mask_ref)
    binding = dict(gate="2I", stage=args.stage, model=args.model, out=c.rel(out), utc=c.utc(), panels=args.panels,
                   arms=args.arms, smoke_arms=args.smoke_arms, lease_hours=round(c.lease_hours(), 4),
                   n={k: len(v[0]) for k, v in data.items()}, gate3=h.gate3, read_only=c.read_only_clean(),
                   rmsnorm_pin=h.pin_receipt() if args.model == "sdar" else None, **c.git_identity())
    c.write_public(c.RECEIPTS / f"binding_{args.stage}_{args.model}_{int(time.time())}.json", c.scrub_paths(binding))
    status, smoke = "complete", []
    try:
        with Gate() as gate:
            for panel, (rows, judge) in data.items():
                sub = panel if args.stage == "unseen" else f"{args.model}_{panel}"
                ref = reference_digests(panel) if args.stage == "unseen" else dev_digests(args.model, panel)
                root = c.private_dir(c.PRIVATE / "shards" / c.run_key(out) / sub)
                for pos, row in enumerate(rows[:args.limit] if args.limit else rows):
                    arms = list(args.arms) + (list(args.smoke_arms) if pos < args.smoke else [])
                    todo = [a for a in arms if not (root / arm_dir(a) / f"item_{row['_idx']:03d}.json").exists()]
                    if not todo:
                        continue
                    c.checkpoint(args.stop_hours)
                    prefill_s = h.prefill(row)
                    t1, line = time.perf_counter(), {}
                    for a in todo:
                        rec, shard = run_arm(h, r21, r22, row, a, judge, prefill_s, sub, mask_ref, pos < args.parity)
                        if a == "fix@95" and row["item_key"] in ref:
                            rec["bit_exact_vs_reference"] = rec["output_sha256"] == ref[row["item_key"]]
                            smoke.append(rec["bit_exact_vs_reference"])
                        c.write_private(c.private_dir(root / arm_dir(a)) / f"item_{row['_idx']:03d}.json", shard)
                        c.append_public(out / sub / arm_dir(a) / "records.jsonl", rec)
                        line[a] = (round(rec["score"], 1), rec["N"], rec["C"], rec.get("f_kv_full"),
                                   rec.get("parity", {}).get("keep_diff"), rec.get("bit_exact_vs_reference"))
                        gc.collect()
                        torch.cuda.empty_cache()
                    log(f"{sub} #{row['_idx']} P={len(row['ids'])} pre={prefill_s:.1f}s "
                        f"arms={time.perf_counter() - t1:.1f}s lease={c.lease_hours():.3f}h " + json.dumps(line))
                    if smoke and not all(smoke):
                        raise SystemExit("fix@95 smoke is not bit-exact against the reference records")
            snap = gate.snapshot()
    except TimeoutError:
        status, snap = "cutoff", None
        log("cutoff reached")
    c.write_public(out / f"run_{args.model}_{status}_{int(time.time())}.json", c.scrub_paths(dict(
        gate="2I", stage=args.stage, model=args.model, panels=args.panels, arms=args.arms, status=status, utc=c.utc(),
        lease_hours=round(c.lease_hours(), 4), smoke_fix95_bit_exact=smoke, gate_cumulative=snap, **c.git_identity())))
    log(f"run {args.stage} {args.model} {status}")
    sys.stdout.flush()
    os._exit(0 if status == "complete" else 4)


def dev_digests(model, cohort):
    p = c.GATE2H / f"phase2_wavea/attempt001/{model}_{cohort}/fixat95/records.jsonl"
    return {r["item_key"]: r["output_sha256"] for r in c.load_jsonl(p)} if p.exists() else {}


if __name__ == "__main__":
    main()
