"""Gate 2J (D-094): the Gate 2S-1 SDAR 8 x 32K SOTA step costs, re-timed under the power-headroom protocol.

The cell itself is the unmodified Gate 2S-1 code (``gate2s1_e2e_sota.serve_cell``: same recorded maps, schedules,
composition and zero-overhead lower bounds for every SOTA arm). Only its timing function is replaced by
``gate2j_timing.PowerTimer``: 150 ms idle before every burst and NVML clock verification. The Gate 2S-1 numbers were taken
back to back, where long dense bursts can pull the clock below the 1755 MHz lock and so flatter the sparse arms.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2j_common as c  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--repeats", type=int, default=4)
    args = ap.parse_args(argv)
    os.umask(0o077)
    assert c.read(c.PROTOCOL).get("status") == "frozen"
    c.bind_gate2i("dev")
    c.checkpoint()
    c.lease_env()
    from experiments import gate2s1_common as s1
    s1.STUDY, s1.LEASE, s1.PRIVATE, s1.PRIVATE_CACHE, s1.S4 = c.STUDY, c.LEASE, c.PRIVATE, c.PRIVATE_CACHE, c.STAGE3
    s1.lease_hours, s1.checkpoint = c.lease_hours, lambda stop=c.SOFT_CUTOFF_HOURS: c.checkpoint(stop)
    import torch
    from experiments import gate1_8_kernels, gate1_10_latency, gate1_14_policy, gate1_16_e2e as e16  # noqa: F401
    from experiments import gate2a1_e2e, gate2a2_report, gate3_e2e_suite, gate3_stage1 as g3s  # noqa: F401
    from experiments import gate2i_e2e as e
    from experiments import gate2s1_e2e_sota as sota
    from experiments.gate2j_timing import PowerTimer
    from experiments.gate3_kernels import install_fast_lse_adoption, install_selector_adoption
    from scripts.llada_value_compile_gate import Gate
    torch.set_grad_enabled(False)
    e.setup(c.STAGE3)
    install_fast_lse_adoption(s1.G3_FAST_LSE_ADOPTION)
    install_selector_adoption(s1.G3_SELECTOR_ADOPTION)
    eng, make_step = e.load_engine("sdar")
    cell, phase = "8x32768", [0]
    with torch.inference_mode(), Gate() as gate, g3s.locked_clocks(c.LOCK_MHZ) as clk, PowerTimer("sota") as pt:
        def time_ops(ops, rounds, repeats, gate, *, warmup=2, seed=None):
            graphs = e.capture(ops)
            phase[0] += 1
            pt.scope = f"sota|{phase[0]}"
            n0 = len(pt.bursts)
            pt.time_jobs(graphs, {k: (k, None) for k in graphs}, rounds, repeats, gate, seed=seed or 1729, warmup=warmup)
            samples = {k: [] for k in ops}
            for _, label, _, _, ms in pt.bursts[n0:]:
                samples[label].append(ms * 1000)
            return samples, {k: v[1] for k, v in graphs.items()}, gate.snapshot()
        g3s.time_ops = time_ops
        rows, detail = sota.serve_cell("sdar", eng, make_step, 8, 32768, "sdar_ruler32k",
                                       sota.mapdirs_of("ruler", "sdar", 32768), gate, args)
        clocks = pt.stats(f"sota|{phase[0]}")
    old = {r["arm"]: r for r in c.read(c.REPO / "results/gate2s1_paper_sota_e2e_20261215/stage4_e2e/attempt001/"
                                       "e2e_ruler_sdar.json")["rows"] if r["cell"] == cell}
    for r in rows:
        r["gate2s1_step_ms"], r["gate2s1_canvas_ms"] = old[r["arm"]]["step_amortized_ms"], old[r["arm"]]["canvas_ms"]
        r["gate2s1_speedup_vs_dense_step"] = old[r["arm"]]["speedup_vs_dense_step"]
    c.write_public(c.STAGE3 / "sota_sdar8x32k_power_headroom.json", c.scrub_paths(dict(
        gate="2J", stage="stage3_sota", cell=cell, rows=rows, detail=detail, op_clocks=clocks, clock=clk, gap_ms=c.GAP_MS,
        utc=c.utc(), lease_hours=round(c.lease_hours(), 4), **c.git_identity())))
    c.write_csv(c.STAGE3 / "sota_sdar8x32k_power_headroom.csv", rows)
    for r in rows:
        print(f"{r['arm']:36} step {r['step_amortized_ms']:7.2f} (2S-1 {r['gate2s1_step_ms']:7.2f})  canvas {r['canvas_ms']:8.2f}")
    low = {k: (v["bursts_below_lock"], v["discarded_low_clock"]) for k, v in clocks.items()}
    print("kept-below-lock / discarded", low, flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
