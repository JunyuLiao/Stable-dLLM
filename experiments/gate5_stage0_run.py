"""Gate 5 Stage 0 (D-104) SDAR / LLaDA live probe: dense generation on the fixed probe items, then a timing-only check.

``dense``   ``native_dense`` on lbv1, lbv1_raw, math, lcb, aime (that order; one greedy native generation per item, not instrumented).
``timing``  dense, the locked Stable-dLLM arm and one FP32 SOTA arm on two math and two code items (capped at ``TIMING_CAP`` tokens), and on the
            gov_report LongBench item with Sparse-dLLM added. Only times and step counts are recorded; these outputs are never scored.

Harness, sampler and routes are the frozen Gate 2 ones. One GPU worker; resumable per item; stops at ``--stop-hours`` of the lease.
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
from experiments import gate5_stage0_common as c  # noqa: E402

c.bind()


def timing_plan(model):
    """[(panel, stratum, arms)]: the first item of each named stratum in cohort order."""
    base = [c.DENSE[model], c.STABLE[model], c.MAGE[model]]
    return [("math", "level4", base), ("math", "level5", base), ("lcb", "medium", base), ("lcb", "hard", base), ("lbv1", "gov_report", base + [c.SPARSED])]


def finished(model, panels, phase, limit):
    """True when every requested item is on disk, so a catch-up run ends before it loads a model."""
    n = {p: len(c.cohort(p, model)) for p in panels}
    dense = all((c.SHARDS / "dense" / p / model / f"item_{i:03d}.json").exists() for p in panels for i in range(min(n[p], limit or n[p])))
    f = c.PROBE / "timing" / f"{model}.jsonl"
    timing = f.exists() and len(c.load_jsonl(f)) >= sum(len(x[2]) for x in timing_plan(model))
    return (dense or phase == "timing") and (timing or phase == "dense")


def record(row, arm, res, prefill_s, phase, model):
    T = len(res["tokens"])
    return dict(item_key=row["item_key"], idx=row["_idx"], gate=c.GATE, model=model, panel=row["panel"], phase=phase, arm=arm, stratum=row["stratum"], task=row["task"],
                prompt_tokens=len(row["ids"]), original_prompt_tokens=row["original_tokens"], truncated=row["truncated"], cap=row["budget"], T=T, N=res["N"], C=res["C"],
                N_over_C=res["N"] / max(res["C"], 1), eos=bool(res["finished"]), at_cap=bool(T >= row["budget"] and not res["finished"]),
                S_seconds=res["seconds"], prefill_seconds=prefill_s, W_seconds=prefill_s + res["seconds"], S_over_N_ms=1e3 * res["seconds"] / max(res["N"], 1),
                output_sha256=c.hsh(json.dumps(res["tokens"])), utc=c.utc(), lease_hours=round(c.lease_hours(), 4))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=("dense", "timing", "both"))
    ap.add_argument("--model", choices=("sdar", "llada"), required=True)
    ap.add_argument("--panels", nargs="+", default=list(c.PANELS), choices=c.PANELS)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stop-hours", type=float, required=True)
    a = ap.parse_args()
    os.umask(0o077)
    c.frozen_protocol()
    c.checkpoint(a.stop_hours)
    if finished(a.model, a.panels, a.phase, a.limit):
        print("nothing left to run")
        return
    c.lease_env()
    import torch
    torch.set_grad_enabled(False)
    from experiments import gate2i_common as g2i
    from experiments import gate2i_runner as r2i
    from experiments import gate2s1_common as g1                      # before the LLaDA harness swaps the ``experiments`` package
    from experiments import gate2j_policy, gate1_15_sota, gate1_bvsa_selectors, gate2a2_common  # noqa: F401
    gate2j_policy.install()
    g2i.rebind_gate2e(c.sealed_guard)
    from experiments import gate2e_runner as r2e
    from scripts.llada_value_compile_gate import Gate
    _, r21, r22 = r2e.bind()
    r21.STATE["model"] = model = a.model
    if not g1._COUNTED:
        g1._COUNTED.append(g1._counted_cls())
    rows = {p: c.cohort(p, model) for p in c.PANELS}
    t0 = time.time()
    h = r22.make_harness(r21, model, [r for v in rows.values() for r in v], c.STUDY)
    mask_ref = [None]
    r2i.install_mask_hooks(h, mask_ref)
    log = lambda m: print(f"[{c.utc()}] {m}", flush=True)
    log(f"{model} harness built in {time.time() - t0:.0f}s lease={c.lease_hours():.3f}h")

    def dense(row):
        if model == "llada":
            return h.generate(row, None, mode="clean")
        return h.generate(row, r22.make_route(h, r21, r22.Arm("native_dense", model), audit=False))

    def sota(row, name):
        arm = g1.Arm(name, model)
        if model == "sdar":
            return h.generate(row, r21.SdarSota(g1.make_sota_route(arm, h.rt.SCALE, audit=True)))
        sa = h.r15.SotaArm(arm.name)
        sa.factory = lambda: g1.make_sota_route(arm, 128 ** -.5, audit=True)
        return h.generate(row, r21.LladaSota(h, sa, arm.skip))

    def one(row, arm, pre, phase):
        torch.cuda.reset_peak_memory_stats()
        extra = {}
        if arm == "native_dense":
            res = dense(row)
        elif arm.startswith("sota:"):
            res = sota(row, arm)
        else:
            r, shard = r2i.run_arm(h, r21, r22, row, arm, lambda *_: (0., None), pre, row["panel"], mask_ref)
            res = dict(tokens=shard["tokens"], N=r["N"], C=r["C"], finished=r["eos"], seconds=r["S_audit_seconds"], text="")
            extra = dict(effkv_per_call=r.get("effkv_per_call"))
        rec = dict(record(row, arm, res, pre, phase, model), max_alloc_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), **extra)
        gc.collect()
        torch.cuda.empty_cache()
        return rec, res

    def run_dense(p):
        root, pub = c.private_dir(c.private_dir(c.SHARDS / "dense" / p) / model), c.PROBE / "dense" / model / f"{p}.jsonl"
        for row in rows[p][:a.limit] if a.limit else rows[p]:
            f = root / f"item_{row['_idx']:03d}.json"
            if f.exists():
                continue
            c.checkpoint(a.stop_hours)
            pre = h.prefill(row)
            rec, res = one(row, "native_dense", pre, "dense")
            c.write_private(f, dict(id=row["id"], idx=row["_idx"], tokens=res["tokens"], raw=res["text"], public=rec))
            c.append_public(pub, rec)
            done[p] = done.get(p, 0) + 1
            log(f"{p} #{row['_idx']} {row['stratum']} P={len(row['ids'])} pre={pre:.1f}s T={rec['T']} N/C={rec['N_over_C']:.1f} eos={rec['eos']} "
                f"S={rec['S_seconds']:.1f}s ms/N={rec['S_over_N_ms']:.0f} lease={c.lease_hours():.3f}h")

    def run_timing():
        pub = c.PROBE / "timing" / f"{model}.jsonl"
        have = {(r["item_key"], r["arm"]) for r in (c.load_jsonl(pub) if pub.exists() else [])}
        for p, stratum, arms in timing_plan(model):
            row = next(r for r in rows[p] if r["stratum"] == stratum)
            row = dict(row, budget=min(row["budget"], c.TIMING_CAP[model]))
            todo = [x for x in arms if (row["item_key"], x) not in have]
            if not todo:
                continue
            c.checkpoint(a.stop_hours)
            pre = h.prefill(row)
            for x in todo:
                rec, _ = one(row, x, pre, "timing")
                c.append_public(pub, rec)
                done["timing"] = done.get("timing", 0) + 1
                log(f"timing {p}/{stratum} {x} T={rec['T']} N={rec['N']} S={rec['S_seconds']:.1f}s ms/N={rec['S_over_N_ms']:.0f} lease={c.lease_hours():.3f}h")

    status, done = "complete", {}
    try:
        with Gate() as gate:
            warm = dict(rows["math"][0], budget=64)                    # discarded: kernels compile and allocators settle here
            h.prefill(warm)
            dense(warm)
            for p in [x for x in a.panels if x != "aime"] if a.phase != "timing" else []:
                run_dense(p)
            if a.phase != "dense":
                run_timing()
            if a.phase != "timing" and "aime" in a.panels:           # longest outputs last
                run_dense("aime")
            snap = gate.snapshot()
    except TimeoutError as e:
        status, snap = "cutoff", None
        log(str(e))
    c.write_public(c.RECEIPTS / f"run_{model}_{a.phase}_{int(time.time())}.json", c.scrub_paths(dict(
        gate=c.GATE, model=model, phase=a.phase, panels=a.panels, status=status, requests=done, seconds=round(time.time() - t0, 1), utc=c.utc(),
        lease_hours=round(c.lease_hours(), 4), arms=dict(dense=c.DENSE[model], timing=[c.STABLE[model], c.MAGE[model], c.SPARSED]), gate3=h.gate3, gate_cumulative=snap,
        rmsnorm_pin=h.pin_receipt() if model == "sdar" else None, read_only=c.read_only_clean(), **c.git_identity())))
    log(f"done {model} {a.phase} {status} {done}")
    sys.stdout.flush()
    os._exit(0 if status == "complete" else 4)


if __name__ == "__main__":
    main()
