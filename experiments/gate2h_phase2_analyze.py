"""Gate 2H (D-090) Phase 2 CPU analyzer: paired bootstrap CIs, EffKV accounting, per-layer refresh profiles.

Reads public ``records.jsonl`` under one or more Phase 2 output directories (e.g. ``phase2_wavea/attempt001``,
``phase2_waveb/attempt001``), computes paired bootstrap 95% CIs vs ``fix@95`` and ``allkept_fa4``, exports
``phase2_summary.csv`` and ``per_layer_rates.json`` (consumed directly by Phase 3 E2E timing), and prints
concise per-model/cohort diagnostic tables.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2h_common as c  # noqa: E402


def paired_bootstrap_ci(diffs, n_boot=10000, seed=20261221):
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    mean = float(arr.mean())
    if arr.size == 1:
        return (mean, mean, mean)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boots = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return (mean, float(lo), float(hi))


def load_records(roots):
    """Load latest record per (model, cohort, arm, item_key) across one or more wave dirs."""
    by_cell = defaultdict(dict)  # (model, cohort, arm) -> {item_key: rec}
    for root in roots:
        p = Path(root)
        if not p.exists():
            continue
        for rf in sorted(p.rglob("records.jsonl")):
            for line in rf.read_text().splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                model = rec.get("model")
                # Keep ruler16k / ruler32k distinct using directory name <model>_<cohort> when available!
                sub_dir = rf.parent.parent.name
                cohort = sub_dir[len(model) + 1:] if (model and sub_dir.startswith(f"{model}_")) else rec.get("cohort")
                arm = rec.get("arm")
                ik = rec.get("item_key")
                if not (model and cohort and arm and ik):
                    continue
                by_cell[(model, cohort, arm)][ik] = rec
    return by_cell


def _mean_opt(vals):
    xs = [float(v) for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return float(np.mean(xs)) if xs else None


def analyze(roots, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    by_cell = load_records(roots)
    groups = defaultdict(list)  # (model, cohort) -> [arm, ...]
    for (m, co, a) in sorted(by_cell.keys()):
        groups[(m, co)].append(a)

    rows = []
    layer_rates = {}

    for (model, cohort), arms in sorted(groups.items()):
        # Order: controls first, then alphabetical
        ctrl_order = ["native_dense", "dense_piecewise", "allkept_fa4", "fix@95", "fix@95:r8", "fix@95:rinf"]
        arms_sorted = [a for a in ctrl_order if a in arms] + sorted(a for a in arms if a not in ctrl_order)
        ref_fix = by_cell.get((model, cohort, "fix@95"), {})
        ref_all = by_cell.get((model, cohort, "allkept_fa4"), {})

        print(f"\n=== {model.upper()} / {cohort} ===")
        print(f"{'arm':<30} {'n':>3} {'acc':>6} {'d_fix95 [CI95]':>22} {'d_allk':>7} "
              f"{'C':>5} {'N/C':>6} {'f_lay':>6} {'f_kv':>6} {'dS0':>5} {'Eff/c':>6} {'Eff/C':>6}")
        for arm in arms_sorted:
            items = by_cell[(model, cohort, arm)]
            recs = list(items.values())
            n = len(recs)
            acc = _mean_opt([r.get("score") for r in recs])
            C = _mean_opt([r.get("C") for r in recs])
            N = _mean_opt([r.get("N") for r in recs])
            noc = _mean_opt([r.get("N_over_C") for r in recs])
            T_out = _mean_opt([r.get("T") for r in recs])
            f_lay = _mean_opt([r.get("f_layer_refresh") for r in recs])
            f_kv_full = _mean_opt([r.get("f_kv_full") for r in recs])
            f_kv_pool = _mean_opt([r.get("f_kv_pool") for r in recs])
            f_kv_skip = _mean_opt([r.get("f_kv_skip") for r in recs])
            f_kv_eff = _mean_opt([r.get("f_kv_eff_disc") for r in recs])
            ds0 = _mean_opt([r.get("dense_s0_frac") for r in recs])
            eff_c = _mean_opt([r.get("effkv_per_call") for r in recs])
            eff_C = _mean_opt([r.get("effkv_per_canvas") for r in recs])

            # Paired deltas vs fix@95 and allkept_fa4
            common_fix = sorted(set(items.keys()) & set(ref_fix.keys()))
            d_fix, lo_fix, hi_fix = paired_bootstrap_ci(
                [items[k]["score"] - ref_fix[k]["score"] for k in common_fix]
            ) if common_fix else (float("nan"), float("nan"), float("nan"))
            common_all = sorted(set(items.keys()) & set(ref_all.keys()))
            d_all, lo_all, hi_all = paired_bootstrap_ci(
                [items[k]["score"] - ref_all[k]["score"] for k in common_all]
            ) if common_all else (float("nan"), float("nan"), float("nan"))

            # Aggregate per-layer refresh rates across items
            pl_acc = defaultdict(lambda: defaultdict(list))
            for r in recs:
                pl = r.get("per_layer_refresh") or {}
                for l_str, d in pl.items():
                    for k_m, v_m in d.items():
                        pl_acc[l_str][k_m].append(float(v_m))
            pl_mean = {}
            for l_str in sorted(pl_acc.keys(), key=lambda x: int(x)):
                pl_mean[l_str] = {k_m: round(float(np.mean(vs)), 5) for k_m, vs in pl_acc[l_str].items()}
            if pl_mean:
                layer_rates[f"{model}:{cohort}:{arm}"] = dict(
                    model=model, cohort=cohort, arm=arm, n=n, C=C, N=N, N_over_C=noc,
                    f_layer_refresh=f_lay, f_kv_full=f_kv_full, f_kv_pool=f_kv_pool,
                    f_kv_skip=f_kv_skip, f_kv_eff_disc=f_kv_eff, dense_s0_frac=ds0,
                    per_layer=pl_mean,
                )

            fix_eff_c = _mean_opt([ref_fix[k].get("effkv_per_call") for k in common_fix]) if common_fix else None
            eff_ratio = (eff_c / fix_eff_c) if (eff_c and fix_eff_c) else None

            row = dict(
                model=model, cohort=cohort, arm=arm, n=n,
                acc=round(acc, 3) if acc is not None else None,
                n_paired_fix95=len(common_fix),
                delta_vs_fix95=round(d_fix, 3) if not math.isnan(d_fix) else None,
                ci95_lo_fix95=round(lo_fix, 3) if not math.isnan(lo_fix) else None,
                ci95_hi_fix95=round(hi_fix, 3) if not math.isnan(hi_fix) else None,
                n_paired_allkept=len(common_all),
                delta_vs_allkept=round(d_all, 3) if not math.isnan(d_all) else None,
                ci95_lo_allkept=round(lo_all, 3) if not math.isnan(lo_all) else None,
                ci95_hi_allkept=round(hi_all, 3) if not math.isnan(hi_all) else None,
                C=round(C, 3) if C is not None else None,
                N=round(N, 3) if N is not None else None,
                N_over_C=round(noc, 3) if noc is not None else None,
                T=round(T_out, 2) if T_out is not None else None,
                f_layer_refresh=round(f_lay, 4) if f_lay is not None else None,
                f_kv_full=round(f_kv_full, 4) if f_kv_full is not None else None,
                f_kv_pool=round(f_kv_pool, 4) if f_kv_pool is not None else None,
                f_kv_skip=round(f_kv_skip, 4) if f_kv_skip is not None else None,
                f_kv_eff_disc=round(f_kv_eff, 4) if f_kv_eff is not None else None,
                dense_s0_frac=round(ds0, 4) if ds0 is not None else None,
                effkv_per_call=round(eff_c, 5) if eff_c is not None else None,
                effkv_per_canvas=round(eff_C, 4) if eff_C is not None else None,
                effkv_ratio_vs_fix95=round(eff_ratio, 4) if eff_ratio is not None else None,
            )
            rows.append(row)

            def _fmt(v, w=6, d=3):
                return f"{v:{w}.{d}f}" if (v is not None and not (isinstance(v, float) and math.isnan(v))) else f"{'-':>{w}}"

            dfix_s = (f"{d_fix:+6.2f} [{lo_fix:+5.1f},{hi_fix:+5.1f}]" if not math.isnan(d_fix)
                      else f"{'-':>22}")
            dall_s = f"{d_all:+7.2f}" if not math.isnan(d_all) else f"{'-':>7}"
            print(f"{arm:<30} {n:>3} {_fmt(acc, 6, 2)} {dfix_s:>22} {dall_s:>7} "
                  f"{_fmt(C, 5, 2)} {_fmt(noc, 6, 2)} {_fmt(f_lay, 6, 3)} {_fmt(f_kv_eff, 6, 3)} "
                  f"{_fmt(ds0, 5, 2)} {_fmt(eff_c, 6, 4)} {_fmt(eff_C, 6, 3)}")

    c.write_csv(out / "phase2_summary.csv", rows)
    c.write_public(out / "per_layer_rates.json", layer_rates)
    print(f"\nWrote {len(rows)} rows to {out / 'phase2_summary.csv'}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--roots", nargs="+", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    analyze(args.roots, args.out)


if __name__ == "__main__":
    main()
