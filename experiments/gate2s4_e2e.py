"""Gate 2S-4 (D-070) Stage 4: DiffusionGemma LongBench-v2 same-FA4-backend real-H100 5-GLOBAL attention E2E timing of
all 15 arms on real LBv2 keep maps (locked 1755 MHz, ``Gate()`` 0 timed captures / compiles, 15 randomized rounds x
10 repeats).

The timing / composition code is Gate 2S-2's ``gate2s2_dg_e2e.bench_cell``, reused unchanged. It is re-bound at run
time:

* ``e.c`` -> ``gate2s4_common.bound_namespace()``: the 15 arms, merged 60/60 records (``merged/attempt001``) and Gate
  2S-2's read-only real maps;
* ``e.real_maps`` -> ``real_maps_at``: the 5-layer first-refresh maps of ONE pre-registered recorded request per cell
  (``em:2`` / ``geo@90`` / ``geo@95`` maps of the same request);
* ``e.arm_inputs`` -> ``arm_inputs``: ``dense_piecewise`` (clean-only control) takes the ``dense_full_fix51994``
  kernel and N / C, justified by 30/30 bit-exact clean parity. ``--preflight`` fills SOTA arms that have no records
  yet with placeholder schedules (debugging only, written under ``stage0/``).

Cells (pre-registered; Gate 2S-2 recorded maps for items 0..15): ``71K`` / ``105K`` = the recorded requests bracketing
the cohort mean prompt length (88,234; 70,815 below / 105,390 above); ``122K`` = the longest recorded request
(``gate1_16_e2e.ragged_batch`` default, longest first).

On top of ``bench_cell``:

* C4 bootstrap: per-op timing samples are resampled (2,000 draws, medians recomposed) into 95% CIs of the 5-GLOBAL
  step ratios ``geo@95 / dense`` and ``geo@95 / em:2``;
* full-model estimate: ``(clean30 dense_full_fix51994 S/N) - 5 x dense layer ms at the N-weighted mean context of the
  clean30 requests`` (least-squares line through the 3 cells) ``+ arm 5-GLOBAL step``. The LOCAL / MoE / norm cost of
  a 256-token canvas is length-independent.

Writes ``stage4_e2e/attempt001/{dg_e2e.json, dg_lbv2_5global_e2e_h100.csv}`` (``--preflight``:
``stage0/e2e_preflight/``).
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2s4_common as c  # noqa: E402

L = 5
CELL_REQUESTS = {"71K": 70815, "105K": 105390, "122K": None}
STATE = dict(preflight=False)


def cell_defs(binding=None):
    """The three cells; mid cells are resolved from the recorded item lengths (public Gate 2S-2 records)."""
    recs = c.g2s2_records("audit", c.GEO95)
    keys = (binding or c.read(c.COHORTS / "cohort_binding.json"))["order_item_keys"][:c.REAL_MAP_ITEMS]
    by_len = {}
    for k in keys:
        by_len.setdefault(recs[k]["prompt_tokens"], []).append(k)
    out = []
    for name, plen in CELL_REQUESTS.items():
        req = None if plen is None else sorted(by_len[plen])[0]
        out.append(dict(cell=name, panel=c.PANEL, sota_panel=c.PANEL, nc_panel=None, request=req, prompt_tokens=plen,
                        maps={c.GEO95: c.GEO95, c.GEO90: c.GEO90, "em:2": "em:2"}))
    return out


def mean_bracket(binding=None):
    """Recorded-map requests bracketing the cohort mean prompt length (pre-registration check)."""
    b = binding or c.read(c.COHORTS / "cohort_binding.json")
    recs = c.g2s2_records("audit", c.GEO95)
    lens = sorted({recs[k]["prompt_tokens"] for k in b["order_item_keys"][:c.REAL_MAP_ITEMS]})
    m = b["prompt_tokens_mean"]
    return dict(mean=m, below=max(x for x in lens if x <= m), above=min(x for x in lens if x > m), longest=max(lens))


# ================================================================================================ re-bindings
def real_maps_at(cell):
    from experiments import gate1_16_e2e as e16
    ns = c.bound_namespace()
    events = {name: e16.first_events(ns.REAL_MAPS / cell["panel"] / c.arm_dir(src), L)
              for name, src in cell["maps"].items()}
    if cell.get("request"):
        events = {name: {cell["request"]: ev[cell["request"]]} for name, ev in events.items()}
    maps, meta = e16.ragged_batch(events, 1, L, order=c.GEO95, mandatory=4)
    if cell.get("prompt_tokens"):
        assert meta["length"] >= cell["prompt_tokens"], (meta["length"], cell["prompt_tokens"])
    return {k: [m.bool() for m in v] for k, v in maps.items()}, meta


def make_arm_inputs(original):
    def arm_inputs(panel, arm, keys=None):
        if arm == c.DENSE_PW:
            base = original(panel, c.DENSE_FULL, keys)
            return None if base is None else dict(
                base, arm=c.DENSE_PW, nc_source="dense_full_fix51994 audit (dense_piecewise == dense_full_fix51994 "
                                                 "30/30 bit-exact clean parity; same native FA4 attention kernel)")
        out = original(panel, arm, keys)
        if out is None and STATE["preflight"] and c.Arm(arm).kind == "sota":
            out = dict(arm=arm, panel=panel, n=0, N=40, C=2, N_over_C=20., effkv_per_call=1., effkv_per_canvas=20.,
                       preflight_placeholder=True,
                       schedule=dict(f_call_dense=0.1, f_layer_dense=0.3 if arm.endswith("_d5") else 0.1,
                                     p_sparse_opt=0.05 if "nom95" in arm else 0.3, p_sparse_v=0.1,
                                     mode="blasst" if "blasst" in arm else ("mixed_d5" if arm.endswith("_d5")
                                                                            else "sparse")))
        return out
    return arm_inputs


def bind_e2e():
    from experiments import gate2s2_dg_e2e as e
    if not getattr(e.c, "gate2s4", False):
        e.c = c.bound_namespace(stop_cap=c.STAGE4_CUTOFF_HOURS)
        e.real_maps = real_maps_at
        e.arm_inputs = make_arm_inputs(e.arm_inputs)
    return e


# ================================================================================================ post-processing
def step_bootstrap(rows, detail, S, draws=2000, seed=20261217):
    """95% CIs of geo@95 / dense and geo@95 / em:2 5-GLOBAL step ratios from resampled per-op medians."""
    import numpy as np
    rng = np.random.default_rng(seed)
    by = {r["arm"]: r for r in rows}
    g, em = by.get(c.GEO95), by.get("em:2")
    if g is None or em is None:
        return None
    sd = detail["dense_split"]
    commit_key = "fp8_commit"

    def med(key, idx):
        return float(np.median(S[key][idx[key]]))

    keys = [sd, commit_key] + [f"{c.GEO95}|{p}|l{l}" for p in ("held", "refresh") for l in range(L)] + \
        [f"em|{p}|l{l}" for p in ("held", "refresh") for l in range(L)]
    out = dict(geo95_over_dense=[], geo95_over_em2=[])
    for _ in range(draws):
        idx = {k: rng.integers(0, len(S[k]), size=len(S[k])) for k in keys}
        dense5 = L * med(sd, idx)
        commit = med(commit_key, idx)
        gs = sum(c.g2s2.compose_inhouse_step(med(f"{c.GEO95}|held|l{l}", idx), med(f"{c.GEO95}|refresh|l{l}", idx),
                                             commit, g["f"], g["N_over_C"]) for l in range(L))
        es = sum((1 - em["f"]) * med(f"em|held|l{l}", idx) + em["f"] * med(f"em|refresh|l{l}", idx)
                 for l in range(L))
        out["geo95_over_dense"].append(gs / dense5)
        out["geo95_over_em2"].append(gs / es)
    res = {}
    for k, v in out.items():
        lo, hi = c.percentile_ci(v)
        res[k] = dict(point=(by[c.GEO95]["step_ms"] / (by[c.DENSE_FULL]["step_ms"] if k.endswith("dense")
                                                         else em["step_ms"])),
                      ci_lo=lo, ci_hi=hi, draws=draws, strictly_faster=bool(hi < 1.0))
    return res


def full_model(rows, cells):
    """Full-model step estimate anchored to the same-lease clean30 dense_full_fix51994 live S/N."""
    recs = c.load_jsonl(c.MERGED / c.PANEL / "clean" / c.arm_dir(c.DENSE_FULL) / "records.jsonl")
    if not recs or len(cells) < 2:
        return None
    sN = 1000. * sum(r["S_seconds"] for r in recs) / sum(r["N"] for r in recs)
    ctx = sum(r["N"] * (r["prompt_tokens"] + r["T"] / 2) for r in recs) / sum(r["N"] for r in recs)
    a, b = c.linear_fit([d["length"] for d in cells], [d["dense_layer_ms"] for d in cells])
    dense5 = L * (a + b * ctx)
    base = sN - dense5
    for r in rows:
        r["full_model_step_ms"] = base + r["step_ms"]
        r["full_model_canvas_ms"] = r["N_over_C"] * r["full_model_step_ms"]
    for r in rows:
        d = next(x for x in rows if x["cell"] == r["cell"] and x["arm"] == c.DENSE_FULL)
        r["full_model_canvas_speedup_vs_dense"] = d["full_model_canvas_ms"] / r["full_model_canvas_ms"]
    return dict(clean30_dense_full_S_per_N_ms=sN, n_weighted_mean_context=ctx, dense_layer_fit=dict(a_ms=a, b_ms=b),
                dense_5global_at_mean_context_ms=dense5, non_global_step_ms=base, items=len(recs),
                rule="(S/N clean30 dense_full) - 5 x dense layer ms (linear fit over the cells) at the N-weighted mean "
                     "context (prompt + T/2) of the clean30 requests, added to every arm's 5-GLOBAL step")


# ================================================================================================ command
def cmd_bench(args):
    import torch
    from experiments.gate3_stage1 import locked_clocks
    from scripts.llada_value_compile_gate import Gate
    from experiments import gate2s4_dg_runner as rn
    os.umask(0o077)
    STATE["preflight"] = bool(args.preflight)
    if not args.preflight:
        assert c.read(c.PROTOCOL)["status"] == "frozen"
    if c.lease_hours() >= c.STAGE4_CUTOFF_HOURS or c.release_requested():
        raise SystemExit("Stage 4 refused: past its cutoff or release requested")
    r = rn.bound()
    binding = r.setup()
    e = bind_e2e()
    torch.set_grad_enabled(False)
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cells = [x for x in cell_defs() if not args.cells or x["cell"] in args.cells]
    rows, details, boots = [], [], {}
    t0 = time.time()
    with torch.inference_mode(), Gate() as gate, locked_clocks(args.lock) as clk:
        for cell in cells:
            c.checkpoint(c.STAGE4_CUTOFF_HOURS, c.STAGE4_CUTOFF_HOURS)
            rws, d, S = e.bench_cell(cell, gate, args)
            d.update(request_prompt_tokens=cell["prompt_tokens"])
            boots[cell["cell"]] = step_bootstrap(rws, d, S)
            rows += rws
            details.append(d)
            print(cell["cell"], d["length"], {x["arm"]: round(x["canvas_ms"], 1) for x in rws}, flush=True)
        final = gate.snapshot()
    fm = full_model(rows, details)
    missing = sorted({a for d in details for a in d["missing_arms"]})
    doc = dict(gate="2S-4", stage="4_dg_lbv2_5global_e2e", preflight=bool(args.preflight), **c.git_identity(),
               utc=c.utc(), lease_hours=round(c.lease_hours(), 4), clock=clk, rounds=args.rounds,
               repeats=args.repeats, fa4_binding={k: binding[k] for k in ("FIX_51994", "FA4_LOCAL_FIX")},
               mean_bracket=mean_bracket(), cells=details, step_ratio_bootstrap=boots, full_model=fm,
               missing_arms=missing, gate_final=final, seconds=time.time() - t0, rows=rows,
               arms_per_cell={d["cell"]: sum(r["cell"] == d["cell"] for r in rows) for d in details})
    c.write_public(out / "dg_e2e.json", doc, exist_ok=True)
    if rows:
        fields = list(dict.fromkeys(k for x in rows for k in x))
        with open(out / "dg_lbv2_5global_e2e_h100.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for x in rows:
                w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in x.items()})
    print("stage4 done", round(time.time() - t0, 1), "missing", missing, json.dumps(boots), flush=True)
    sys.stdout.flush()
    os._exit(0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("bench")
    s.add_argument("--output", default=str(c.S4))
    s.add_argument("--lock", type=int, default=c.LOCK_MHZ)
    s.add_argument("--rounds", type=int, default=15)
    s.add_argument("--repeats", type=int, default=10)
    s.add_argument("--cells", nargs="*", default=[])
    s.add_argument("--preflight", action="store_true")
    args = ap.parse_args(argv)
    if args.preflight:                     # debugging run: never stall the GPU queue on a failure
        try:
            cmd_bench(args)
        except BaseException:              # noqa: BLE001 (logged; the queue continues)
            import traceback
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(5)
    {"bench": cmd_bench}[args.cmd](args)


if __name__ == "__main__":
    main()
