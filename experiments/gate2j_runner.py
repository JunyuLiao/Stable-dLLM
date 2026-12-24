"""Gate 2J (D-094) live closed-loop accuracy runner for SDAR-8B-Chat-b32 and LLaDA2.2-mini.

``dev``     Stage 1 refresh-period check on exposed cohorts (r = 6, 8; r = 4 is a bit-exact smoke against Gate 2I).
``unseen``  Stage 2 panels, one per process, only after the Stage 1 lock.

The controllers, routes, prefill and records are Gate 2I's (``gate2i_runner.run_arm``); this module adds the new panels,
the HumanEval levels, the references that each panel is checked against and the resume rule. Fused and separate
Commit + Step 0 are the same mathematics, so accuracy is measured on the separate exact passes; the fused kernels are
checked against them in Stage 1 and in the Stage 3 live loop.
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
from experiments import gate2j_common as c  # noqa: E402

STAGE = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ("dev", "unseen") else "dev"
c.bind_gate2i(STAGE)
import torch  # noqa: E402
from experiments import gate2i_common as g2i  # noqa: E402
from experiments import gate2i_runner as r2i  # noqa: E402
from experiments import gate2j_cohorts as co  # noqa: E402
from experiments import gate2j_policy as pol  # noqa: E402

pol.install()
arm_dir = r2i.arm_dir
GATE2I_DEV = c.GATE2I / "stage2_dev/attempt001"
HE_ARM = {"fix@50": "geo:2:disc=fast@50", "fix@35": "geo:2:disc=fast@35", "native_dense": "native_dense"}


def digests(path):
    return {r["item_key"]: r["output_sha256"] for r in c.load_jsonl(path)} if Path(path).exists() else {}


def references(stage, model, panel):
    """arm -> {item key: output digest} of earlier records that this process must reproduce bit for bit."""
    if stage == "dev":
        root = GATE2I_DEV / f"{model}_{panel}"
        return {a: digests(root / arm_dir(a) / "records.jsonl") for a in ("a4b:c2:r4", "fix@95")}
    if panel.startswith("llada_lbv2"):
        out = {"fix@95": digests(r2i.REFERENCE[panel] / "geo_2_disc-fast-95/records.jsonl")}
        if panel == "llada_lbv2_unseen108":
            out["a4b:c2:r4"] = digests(c.GATE2I / f"stage3_unseen/attempt001/{panel}/a4b_c2_r4/records.jsonl")
        return out
    if panel.endswith("_humaneval"):
        root = c.GATE2S3 / {"sdar": "stage1_sdar", "llada": "stage2_llada"}[model] / f"attempt001/{panel}/merged164"
        from experiments import gate2s3_common as s3
        return {a: digests(root / s3.arm_dir(b) / "records.jsonl") for a, b in HE_ARM.items()}
    return {}


def panel_rows(panel, model):
    """(rows, capacity rows, judge) of a Stage 2 panel. HumanEval is scored later on CPU in the official sandbox."""
    c.unseen_guard(panel)
    if panel.endswith("_lbv1_unseen"):
        rows = co.load_lbv1(model)
        return rows, rows, lambda row, text: (co.lbv1_score(row["task"], text, row["_gold"]), None)
    if panel.endswith("_humaneval"):
        from experiments import gate2s3_cohorts as s3
        rows = s3.gate2s1_rows(model)
        for r in rows:
            r["item_key"] = s3.c.item_key(r["id"])
        return rows, rows, lambda row, text: (0., None)
    return r2i.unseen_rows(panel)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("dev", "unseen"))
    p.add_argument("--model", choices=("sdar", "llada"), required=True)
    p.add_argument("--panels", nargs="+", required=True)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--smoke-arms", nargs="*", default=[], help="arms run on the first --smoke items only")
    p.add_argument("--smoke", type=int, default=2)
    p.add_argument("--extra-arms", nargs="*", default=[], help="arms run on the first --extra items only")
    p.add_argument("--extra", type=int, default=25)
    p.add_argument("--start", type=int, default=0, help="skip items below this index except for the smoke")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--stop-hours", type=float, default=c.SOFT_CUTOFF_HOURS)
    p.add_argument("--out", default="")
    args = p.parse_args(argv)
    assert args.stage == STAGE
    os.umask(0o077)
    out = Path(args.out or (c.STAGE1_DEV if args.stage == "dev" else c.STAGE2)).resolve()
    assert out.is_relative_to(c.STUDY) and c.read(c.PROTOCOL).get("status") == "frozen"
    if args.stage == "dev":
        c.dev_guard(out.relative_to(c.STUDY), *args.panels)
        assert set(args.panels) <= set(c.DEV_COHORTS[args.model])
    else:
        assert len(args.panels) == 1, "one confirmation panel per process (harness capacity)"
        c.unseen_guard(*args.panels)
        assert c.PANELS[args.panels[0]]["model"] == args.model
    for a in args.arms + args.smoke_arms + args.extra_arms:
        if a not in r2i.CONTROLS:
            pol.parse(a)
    c.checkpoint(args.stop_hours)
    c.lease_env()
    torch.set_grad_enabled(False)
    data = {}
    if args.stage == "unseen":
        panel = args.panels[0]
        rows, cap_rows, judge = panel_rows(panel, args.model)
        want = c.PANELS[panel]["n"] or c.read(co.MANIFEST)["cohorts"][args.model]["n"]
        assert len(rows) == want, len(rows)
        data[panel] = (rows, judge)
    g2i.rebind_gate2e(c.dev_guard if args.stage == "dev" else c.post_lock_guard)
    from experiments import gate2e_runner as r2e
    from scripts.llada_value_compile_gate import Gate
    _, r21, r22 = r2e.bind()
    r21.STATE["model"] = args.model
    if args.stage == "dev":
        for name in args.panels:
            data[name] = (r2e.load_cohort(name, args.model, 8)[0], r2e.judge)
        cap_rows = [r for rows, _ in data.values() for r in rows]
    logf = c.private_dir(c.PRIVATE / "logs") / f"{args.stage}_{args.model}_{args.panels[0]}_{int(time.time())}.log"

    def log(msg):
        line = f"[{c.utc()}] {msg}"
        print(line, flush=True)
        with open(logf, "a") as f:
            f.write(line + "\n")
    t0 = time.perf_counter()
    h = r22.make_harness(r21, args.model, cap_rows, c.STUDY)
    log(f"harness {args.model} built in {time.perf_counter() - t0:.1f}s lease={c.lease_hours():.3f}h")
    mask_ref = [None]
    r2i.install_mask_hooks(h, mask_ref)
    c.write_public(c.RECEIPTS / f"binding_{args.stage}_{args.model}_{int(time.time())}.json", c.scrub_paths(dict(
        gate="2J", stage=args.stage, model=args.model, out=c.rel(out), utc=c.utc(), panels=args.panels, arms=args.arms,
        smoke_arms=args.smoke_arms, extra_arms=args.extra_arms, start=args.start, lease_hours=round(c.lease_hours(), 4),
        n={k: len(v[0]) for k, v in data.items()}, gate3=h.gate3, read_only=c.read_only_clean(),
        rmsnorm_pin=h.pin_receipt() if args.model == "sdar" else None, **c.git_identity())))
    status, smoke, snap = "complete", [], None
    try:
        with Gate() as gate:
            for panel, (rows, judge) in data.items():
                sub = panel if args.stage == "unseen" else f"{args.model}_{panel}"
                refs = references(args.stage, args.model, panel)
                root = c.private_dir(c.PRIVATE / "shards" / c.run_key(out) / sub)
                for pos, row in enumerate(rows[:args.limit] if args.limit else rows):
                    arms = list(args.smoke_arms) if pos < args.smoke else []
                    arms += [a for a in args.arms if pos >= args.start and a not in arms]
                    arms += [a for a in args.extra_arms if pos < args.extra and a not in arms]
                    todo = [a for a in arms if not (root / arm_dir(a) / f"item_{row['_idx']:03d}.json").exists()]
                    if not todo:
                        continue
                    c.checkpoint(args.stop_hours)
                    prefill_s = h.prefill(row)
                    t1, line = time.perf_counter(), {}
                    for a in todo:
                        rec, shard = r2i.run_arm(h, r21, r22, row, a, judge, prefill_s, sub, mask_ref)
                        rec.update(gate="2J", pass_kind="smoke" if pos < args.smoke and a in args.smoke_arms and
                                   (a not in args.arms or pos < args.start) else "panel")
                        ref = refs.get(a, {}).get(row["item_key"])
                        if ref is not None and pos < args.smoke:
                            rec["bit_exact_vs_reference"] = rec["output_sha256"] == ref
                            smoke.append((a, row["_idx"], rec["bit_exact_vs_reference"]))
                        shard["public"] = rec
                        c.write_private(c.private_dir(root / arm_dir(a)) / f"item_{row['_idx']:03d}.json", shard)
                        dst = "smoke" if rec["pass_kind"] == "smoke" else "."
                        c.append_public(out / sub / dst / arm_dir(a) / "records.jsonl", rec)
                        line[a] = (round(rec["score"], 1), rec["N"], rec["C"], rec.get("bit_exact_vs_reference"))
                        gc.collect()
                        torch.cuda.empty_cache()
                    log(f"{sub} #{row['_idx']} P={len(row['ids'])} pre={prefill_s:.1f}s "
                        f"arms={time.perf_counter() - t1:.1f}s lease={c.lease_hours():.3f}h " + json.dumps(line))
                    if not all(x[2] for x in smoke):
                        raise SystemExit(f"smoke is not bit-exact against the reference records: {smoke}")
            snap = gate.snapshot()
    except TimeoutError:
        status = "cutoff"
        log("cutoff reached")
    c.write_public(out / f"run_{args.model}_{args.panels[0]}_{status}_{int(time.time())}.json", c.scrub_paths(dict(
        gate="2J", stage=args.stage, model=args.model, panels=args.panels, arms=args.arms, status=status, utc=c.utc(),
        lease_hours=round(c.lease_hours(), 4), smoke_bit_exact=smoke, gate_cumulative=snap, **c.git_identity())))
    log(f"run {args.stage} {args.model} {status}")
    sys.stdout.flush()
    os._exit(0 if status == "complete" else 4)


if __name__ == "__main__":
    main()
