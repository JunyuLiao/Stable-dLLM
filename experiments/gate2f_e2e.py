"""Gate 2F (D-085) Workstream 3 H100 timing at a locked 1755 MHz SM clock (reset with ``-rgc`` on exit).

* ``probe``: per-request prefill probe + H-MMX solve and per-round live re-solve overhead, eager (CUDA-synchronized
  ``perf_counter``, median of ``reps`` after warm-ups) on the real SDAR / LLaDA layer geometries:
  - ``ref``: Gate 2E's probe as implemented (``gate2e_policy.probe_layer`` per layer: FP8 key copy, ``fast_lse``,
    full spectrum with per-budget ``topk`` curves, host sync per layer) + the CPU solve -- re-timed here as the
    same-session reference;
  - ``fused``: ``gate2f_fused.FusedProbe`` (FP8 key copy + ``fast_lse`` + BOS logit per layer, no sync; one batched
    curve pass; one host copy) + CPU solve; ``fused_shared``: the same with the FP8 keys already quantized (the
    policy's own FP8 key cache, which the first decode refresh builds anyway);
  - ``live_round``: one refresh round's curves from the decode discovery masses of every layer (batched) + the CPU
    re-solve (charged once per refresh round of a request).
* ``suite`` / ``dg``: Gate 2E's Stage 3 harness (``gate2e_e2e``: the frozen Gate 3 suite, CUDA-graphed decode steps,
  real recorded keep maps, 0 timed captures) re-pointed at this study at runtime (outputs here; Gate 2E's recorded
  maps read in place).
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2f_common as c  # noqa: E402

CONFIGS = {"sdar": (8192, 32768), "llada": (8192, 32768, 131072)}


def _med(f, reps, warm=3):
    import torch
    for _ in range(warm):
        f()
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        f()
        torch.cuda.synchronize()
        out.append(time.perf_counter() - t0)
    return 1e3 * statistics.median(out), 1e3 * min(out)


def bench(model, length, reps):
    import torch
    from experiments import gate1_16_e2e as e16
    from experiments import gate1_10_kernels as k10
    from experiments import gate3_kernels as k3
    from experiments import gate2e_policy as gp
    from experiments import gate2f_control as fc
    from experiments import gate2f_fused as fz
    G = e16.GEOM[model]
    L, NH, NKV, D = G["layers"], G["NH"], G["NKV"], e16.D
    p0 = max(256, ((length - 64) // 64) * 64)
    gen = torch.Generator(device="cuda").manual_seed(31)
    K = [torch.randn((NKV, p0, D), device="cuda", dtype=torch.bfloat16, generator=gen) for _ in range(L)]
    q = torch.randn((NH, 32, D), device="cuda", dtype=torch.bfloat16, generator=gen) * 3
    scale = D ** -0.5
    m0 = (p0 - 32) // 64
    tiles = k10.tile_count(p0)
    rows = {}

    def ref_probe():
        rows["ref_specs"] = {l: gp.probe_layer(q, K[l], p0, scale)[0] for l in range(L)}

    def ref_solve():
        cc = fc.build("hmmx@97:c2", model, range(L))
        cc.set_probe(rows["ref_specs"])

    fp = fz.FusedProbe(scale)

    def fused_disc():
        fp.reset(p0)
        for l in range(L):
            fp.on_chunk_layer(q, K[l], p0 - 32, 32)

    def fused_full():
        fused_disc()
        rows["fz_specs"] = fp.finish()
        cc = fc.build("hmmx@97:c2", model, range(L))
        cc.set_probe(rows["fz_specs"])

    def fused_curves_only():
        fp._specs = None
        rows["fz_specs"] = fp.finish()

    def solve_only():
        cc = fc.build("hmmx@97:c2", model, range(L))
        cc.set_probe(rows["fz_specs"])

    def solve_rob():
        cc = fc.build("hmmx@97:c2:rob", model, range(L))
        cc.set_probe(rows["fz_specs"])

    f8 = {l: k10.FP8Keys(NKV, p0 + 64, D, "cuda").extend(K[l], 64 * m0) for l in range(L)}
    fps = fz.FusedProbe(scale)
    fps.f8_cache = f8

    def fused_shared():
        fps.reset(p0)
        fps.f8_cache = f8
        for l in range(L):
            fps.on_chunk_layer(q, K[l], p0 - 32, 32)
        sp_ = fps.finish()
        cc = fc.build("hmmx@97:c2", model, range(L))
        cc.set_probe(sp_)

    lm = []
    for l in range(L):
        out = torch.empty((NH, tiles, 32), device="cuda")
        lm.append(k3.fast_lse(q, K[l], f8[l].buf, f8[l].chan, scale, m0, p0, out=out).clone())
    budgets = fc.build("hmmx@97:c2:live", model, range(L)).budgets(tiles, m0)

    def live_round():
        lam, _ = fz.curves_from_masses(lm, range(m0, tiles), m0, tiles, budgets, robust=False)
        specs = {l: dict(m0=m0, tiles=tiles, units=NH, curve_b=budgets, curve_lam=lam[l]) for l in range(L)}
        cc = fc.build("hmmx@97:c2", model, range(L))
        cc.solve(specs)

    def live_round_perlayer():
        specs = {}
        for l in range(L):
            lam, _ = fz.curves_from_masses([lm[l]], range(m0, tiles), m0, tiles, budgets, robust=False)
            specs[l] = dict(m0=m0, tiles=tiles, units=NH, curve_b=budgets, curve_lam=lam[0])
        cc = fc.build("hmmx@97:c2", model, range(L))
        cc.solve(specs)

    def disc_only():
        for l in range(L):
            k3.fast_lse(q, K[l], f8[l].buf, f8[l].chan, scale, m0, p0, out=lm[l])

    res = dict(model=model, length=length, probe_p0=p0, layers=L, heads=NH, kv_heads=NKV, budgets_live=len(budgets))
    res["ref_probe_ms"], _ = _med(ref_probe, max(3, reps // 3), warm=1)
    res["ref_solve_ms"], _ = _med(ref_solve, reps)
    res["ref_total_ms"] = res["ref_probe_ms"] + res["ref_solve_ms"]
    res["fused_disc_ms"], _ = _med(fused_disc, reps)
    res["fused_curves_ms"], _ = _med(fused_curves_only, reps)
    res["solve_ms"], _ = _med(solve_only, reps)
    res["solve_rob_ms"], _ = _med(solve_rob, reps)
    res["fused_total_ms"], res["fused_total_min_ms"] = _med(fused_full, reps)
    res["fused_shared_total_ms"], res["fused_shared_min_ms"] = _med(fused_shared, reps)
    res["discovery_only_ms"], _ = _med(disc_only, reps)
    res["live_round_ms"], _ = _med(live_round, reps)
    res["live_round_perlayer_ms"], _ = _med(live_round_perlayer, reps)
    # parity on this synthetic geometry: fused vs reference curves and allocation
    ref_specs, fz_specs = rows["ref_specs"], rows["fz_specs"]
    res["parity_lam_max_abs_diff"] = max(max(abs(a - b) for a, b in zip(ref_specs[l]["curve_lam"],
                                                                         fz_specs[l]["curve_lam"])) for l in range(L))
    a, b = fc.build("hmmx@97:c2", model, range(L)), fc.build("hmmx@97:c2", model, range(L))
    a.set_probe(ref_specs)
    b.set_probe(fz_specs)
    res["parity_same_alloc"] = a.alloc0 == b.alloc0
    res["target_lt_5ms"] = res["fused_total_ms"] < 5.0
    del K, f8, lm
    torch.cuda.empty_cache()
    return res


def cmd_probe(args):
    import torch
    from experiments.gate3_stage1 import locked_clocks
    from experiments import gate3_common as g3
    out = Path(args.output).resolve()
    c.sealed_guard(out)
    assert out.is_relative_to(c.STUDY)
    out.mkdir(parents=True, exist_ok=True)
    c.checkpoint()
    c.lease_env()
    g3.STUDY, g3.LEASE = c.STUDY, c.LEASE
    rows = []
    with torch.inference_mode(), locked_clocks(args.lock) as clk:
        for model in args.models:
            for length in CONFIGS[model]:
                r = bench(model, length, args.reps)
                rows.append(r)
                print(model, length, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()},
                      flush=True)
    rec = dict(gate="2F", stage="ws3_probe_timing", **c.git_identity(), utc=c.utc(), clock=clk, rows=rows,
               note="eager, CUDA-synchronized perf_counter, median of reps after warm-ups; per request (batch "
                    "independent); synthetic Q / K at the real layer geometry")
    c.write_public(out / "probe_timing.json", rec)
    c.write_csv(out / "probe_timing.csv", rows)


def alias_arms(ee):
    """Suite policy ``"<maps arm>><rates arm>"``: time the recorded Call-1 keep maps of ``<maps arm>`` (Gate 2E) with
    the refresh fraction / calls per canvas / calls per request measured for ``<rates arm>`` (a budget-neutral variant
    whose per-refresh total equals the maps arm's)."""
    orig_ad, orig_rates = ee.arm_dir, ee.rates_of
    ee.arm_dir = lambda name: orig_ad(name.split(">")[0])

    def rates_of(model, cohort, arm, roots, min_tokens=0, fallback=True, _sub=None):
        return orig_rates(model, cohort, arm.split(">")[-1], roots, min_tokens, fallback, _sub)
    ee.rates_of = rates_of


def cmd_suite(args):
    from experiments import gate2e_e2e as ee          # import first: its MAPS constant points at Gate 2E's maps
    c.rebind_gate2e()
    alias_arms(ee)
    ee.cmd_suite(args)


def cmd_dg(args):
    from experiments import gate2e_e2e as ee
    c.rebind_gate2e()
    ee.cmd_dg(args)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("probe")
    pr.add_argument("--output", required=True)
    pr.add_argument("--models", nargs="+", default=["sdar", "llada"])
    pr.add_argument("--reps", type=int, default=15)
    pr.add_argument("--lock", type=int, default=1755)
    s = sub.add_parser("suite")
    s.add_argument("--model", choices=("sdar", "llada"), required=True)
    s.add_argument("--output", required=True)
    s.add_argument("--auto-arm", default=None)
    s.add_argument("--policy", nargs="*", default=None)
    s.add_argument("--rate-roots", nargs="*", default=None)
    s.add_argument("--maps-run", default=None)
    s.add_argument("--rounds", type=int, default=21)
    s.add_argument("--repeats", type=int, default=10)
    s.add_argument("--lock", type=int, default=1755)
    s.add_argument("--only", nargs="*", default=None)
    s.add_argument("--skip-parity", action="store_true")
    s.add_argument("--skip-hygiene", action="store_true")
    d = sub.add_parser("dg")
    d.add_argument("--output", required=True)
    d.add_argument("--cohort", default="lbv1")
    d.add_argument("--auto-arm", default=None)
    d.add_argument("--policy", nargs="*", default=None)
    d.add_argument("--rate-roots", nargs="*", default=None)
    d.add_argument("--rounds", type=int, default=21)
    d.add_argument("--repeats", type=int, default=10)
    d.add_argument("--lock", type=int, default=1755)
    args = p.parse_args(argv)
    {"probe": cmd_probe, "suite": cmd_suite, "dg": cmd_dg}[args.cmd](args)


if __name__ == "__main__":
    main()
