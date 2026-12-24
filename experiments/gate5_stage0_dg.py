"""Gate 5 Stage 0 (D-104) DiffusionGemma-26B-A4B live probe (vLLM, FA4_LOCAL_FIX=1, FIX_51994=1, native sampler and stopping).

``dense``   FULL build, ``dense_full_fix51994`` on every probe panel (thinking on for math / code, off for LongBench v1), after a discarded warm-up.
``timing``  PIECEWISE build, timing only: piecewise dense, the locked Stable-dLLM arm, MAGE and Sparse-dLLM on two math items, two code items and one
            LongBench item. These outputs are never scored. ``--settle`` (protocol amendment 001) repeats it with compiled kernels.

One vLLM build per process, as in Gates 2S-2 / 2J; the request paths are theirs. Resumable per item.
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
FULL = c.DENSE["dg"]


def timing_plan():
    base = ["dense_piecewise", c.STABLE["dg"], c.MAGE["dg"]]
    return [("math", "level4", base), ("math", "level5", base), ("lcb", "medium", base), ("lcb", "hard", base), ("lbv1", "gov_report", base + [c.SPARSED])]


def record(row, arm, rec, phase):
    keep = ("T", "N", "C", "W_seconds", "S_seconds", "prefill_seconds", "output_sha256", "captures_inside", "compiles_inside", "allocation_retries",
            "sota_emulation_allocation_retries", "effkv_per_call", "nonfinite_layer_calls")
    out = dict(item_key=row["item_key"], idx=row["_idx"], gate=c.GATE, model="dg", panel=row["panel"], phase=phase, arm=arm, stratum=row["stratum"], task=row["task"],
               prompt_tokens=len(row["ids"]), original_prompt_tokens=row["original_tokens"], truncated=row["truncated"], cap=row["budget"],
               N_over_C=rec["N"] / max(rec["C"], 1), eos=rec["finish_reason"] == "stop", at_cap=rec["finish_reason"] == "length",
               S_over_N_ms=1e3 * rec["S_seconds"] / max(rec["N"], 1), utc=c.utc(), lease_hours=round(c.lease_hours(), 4))
    return dict(out, **{x: rec[x] for x in keep if x in rec})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=("dense", "timing"))
    ap.add_argument("--panels", nargs="+", default=list(c.PANELS), choices=c.PANELS)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--settle", action="store_true", help="amendment 001: run every timing request once unrecorded, then record it (dg_settled.jsonl)")
    ap.add_argument("--stop-hours", type=float, required=True)
    a = ap.parse_args()
    os.umask(0o077)
    c.frozen_protocol()
    c.checkpoint(a.stop_hours)
    from experiments import gate2i_common as g2i
    from experiments import gate2i_dg_runner as d2i
    from experiments import gate2j_policy
    gate2j_policy.install()
    g2i.rebind_gate2e(c.sealed_guard)
    from experiments import gate2d_dg as d2
    from experiments import gate2e_dg as e2dg
    ns, r = e2dg.bind()
    d2.STATE["observer"] = False
    binding = r.setup()
    assert binding["FIX_51994"] == "1" and binding["FA4_LOCAL_FIX"] == "1"
    import torch
    from experiments.diffusiongemma_fresh_20261113 import sampler
    from scripts.llada_value_compile_gate import Gate
    rows = {p: c.cohort(p, "dg") for p in c.PANELS}
    for v in rows.values():
        for x in v:
            assert len(x["ids"]) + x["budget"] + ns.RESERVE <= ns.CONTEXT
    log = lambda m: print(f"[{c.utc()}] {m}", flush=True)
    status, t0, done = "complete", time.time(), {}
    with torch.inference_mode(), Gate() as gate:
        if a.phase == "dense":
            worker, _, _ = r.build_worker("FULL")
        else:
            worker, _, _ = d2.build_worker()
            worker.g2i_mask = d2i.install_hooks(worker, torch)
            sampler.install(worker.rt.after_sampler)
        tok = worker.model.get_tokenizer()
        log(f"dg {a.phase} built in {time.time() - t0:.0f}s lease={c.lease_hours():.3f}h")

        def one(row, arm):
            kw = dict(max_tokens=row["budget"], seed=row["seed"])
            if arm == FULL or arm.startswith("sota:"):                  # Gate 2S-2 request path
                rec, out, _ = r.request(worker, row, list(row["ids"]), clean=arm == FULL, arm=r.set_arm(worker, arm), **kw)
            else:                                                       # Gate 2I request path
                rec, out, _ = d2i.request(worker, r, list(row["ids"]), kind=d2i.set_arm(worker, r, arm), clean=False, **kw)
            gc.collect()
            if arm.startswith("sota:"):
                torch.cuda.empty_cache()
            return rec, out
        for _ in range(2):                                              # discarded warm-up
            one(dict(rows["math"][0], budget=512), FULL if a.phase == "dense" else "dense_piecewise")
        try:
            if a.phase == "dense":
                for p in a.panels:
                    root, pub = c.private_dir(c.private_dir(c.SHARDS / "dense" / p) / "dg"), c.PROBE / "dense/dg" / f"{p}.jsonl"
                    for row in rows[p][:a.limit] if a.limit else rows[p]:
                        f = root / f"item_{row['_idx']:03d}.json"
                        if f.exists():
                            continue
                        c.checkpoint(a.stop_hours)
                        rec, out = one(row, FULL)
                        rec = record(row, FULL, rec, "dense")
                        c.write_private(f, dict(id=row["id"], idx=row["_idx"], tokens=out, raw=tok.decode(out, skip_special_tokens=False), public=rec))
                        c.append_public(pub, rec)
                        done[p] = done.get(p, 0) + 1
                        log(f"{p} #{row['_idx']} {row['stratum']} P={len(row['ids'])} T={rec['T']} N/C={rec['N_over_C']:.1f} eos={rec['eos']} W={rec['W_seconds']:.1f}s "
                            f"ms/N={rec['S_over_N_ms']:.1f} capt={rec['captures_inside']} lease={c.lease_hours():.3f}h")
            else:
                pub = c.PROBE / ("timing/dg_settled.jsonl" if a.settle else "timing/dg.jsonl")
                have = {(x["item_key"], x["arm"]) for x in (c.load_jsonl(pub) if pub.exists() else [])}
                for p, stratum, arms in timing_plan():
                    row = next(x for x in rows[p] if x["stratum"] == stratum)
                    row = dict(row, budget=min(row["budget"], c.TIMING_CAP["dg"]))
                    for x in arms if a.settle else ():
                        c.checkpoint(a.stop_hours)
                        one(row, x)                                     # compiles the kernels of this length and arm
                    for x in arms:
                        if (row["item_key"], x) in have:
                            continue
                        c.checkpoint(a.stop_hours)
                        rec = record(row, x, one(row, x)[0], "timing")
                        c.append_public(pub, rec)
                        done["timing"] = done.get("timing", 0) + 1
                        log(f"timing {p}/{stratum} {x} T={rec['T']} N={rec['N']} S={rec['S_seconds']:.2f}s ms/N={rec['S_over_N_ms']:.1f} lease={c.lease_hours():.3f}h")
        except TimeoutError as e:
            status = "cutoff"
            log(str(e))
        snap = gate.snapshot()
    c.write_public(c.RECEIPTS / f"run_dg_{a.phase}{'_settled' if a.settle else ''}_{int(time.time())}.json", c.scrub_paths(dict(
        gate=c.GATE, model="dg", phase=a.phase, mode="FULL" if a.phase == "dense" else "PIECEWISE", panels=a.panels, status=status, requests=done,
        fa4_binding={x: binding[x] for x in ("FIX_51994", "FA4_LOCAL_FIX")}, seconds=round(time.time() - t0, 1), utc=c.utc(), lease_hours=round(c.lease_hours(), 4),
        gate_cumulative=snap, read_only=c.read_only_clean(), **c.git_identity())))
    log(f"done dg {a.phase} {status} {done}")
    sys.stdout.flush()
    os._exit(0 if status == "complete" else 4)


if __name__ == "__main__":
    main()
