"""Gate 2H (D-090) Phase 1 CPU analyzer: synthesizes drift audit shards + 1755 MHz microbenches into
``phase1_drift_and_microbench.csv`` and prints sharp decision diagnostics for Phase 2 Wave A!
"""
from __future__ import annotations

import argparse
import csv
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


def _spearman(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5:
        return float("nan")
    return float(c.spearman(x[m], y[m]))


def _auroc(scores, labels):
    """Exact rank-based AUROC for binary ``labels`` (1 = large drift event)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    m = np.isfinite(s)
    s, y = s[m], y[m]
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    # handle ties by average rank
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    if (cnt > 1).any():
        sums = np.bincount(inv, weights=ranks)
        ranks = (sums / cnt)[inv]
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def analyze_audit(audit_priv_root):
    rows_out = []
    models_data = {"sdar": [], "llada": [], "dg": []}
    for f in sorted(Path(audit_priv_root).rglob("item_*.json")):
        d = json.loads(f.read_text())
        models_data[d["model"]].append(d)

    for model in ("sdar", "llada", "dg"):
        items = models_data[model]
        if not items:
            continue
        print(f"\n==================== PHASE 1 AUDIT: {model.upper()} ({len(items)} items) ====================")
        # 1. Within-block drift signal correlation & AUROC vs Jaccard drop and Rmax jump (both vs_s0 and vs_s1!)
        for ref_tag in ("vs_s0", "vs_s1"):
            ev_key, dr_key = f"{ref_tag}_eval", f"{ref_tag}_drift"
            jacc_drop, rmax_jump, unm_arr = [], [], []
            sigs = {}
            steps_arr, layers_arr = [], []
            for it in items:
                for w in it["within"]:
                    if ev_key not in w or dr_key not in w:
                        continue
                    ev = w[ev_key]
                    dr = w[dr_key]
                    kv = len(ev["jacc"])
                    for g in range(kv):
                        jacc_drop.append(1.0 - ev["jacc"][g])
                        rmax_jump.append(ev["rmax_jump_max"][g])
                        unm_arr.append(w["unmasked_frac"])
                        steps_arr.append(w["step"])
                        layers_arr.append(w["layer"])
                        for sk, sv in dr.items():
                            sigs.setdefault(sk, []).append(sv[g])
            if not jacc_drop:
                continue
            jd = np.asarray(jacc_drop)
            rj = np.asarray(rmax_jump)
            bad_j = jd > 0.25       # substantial support shift (Jaccard < 0.75)
            bad_r = rj > 0.03       # substantial Rmax degradation (> +3% omitted mass)
            print(f"  [{ref_tag}] n_kv_obs={len(jd)} mean_jacc_drop={jd.mean():.3f} "
                  f"frac(jacc<0.75)={bad_j.mean():.3f} mean_rmax_jump={rj.mean():.4f} frac(dRmax>0.03)={bad_r.mean():.3f}")
            for sk in ("dz_cov_mean", "dz_std_mean", "dz_rms_mean", "dz_max_mean",
                       "dz_cov_head_max_row_mean", "dz_std_head_max_row_mean", "dz_std_max",
                       "dz_std_masked_mean", "cos_mean", "rel_l2_mean"):
                if sk not in sigs or len(sigs[sk]) != len(jd):
                    continue
                sv = np.asarray(sigs[sk])
                rho_j = _spearman(sv, jd)
                rho_r = _spearman(sv, rj)
                auc_j = _auroc(sv, bad_j)
                auc_r = _auroc(sv, bad_r)
                p25, p50, p75, p90 = [float(np.nanpercentile(sv, q)) for q in (25, 50, 75, 90)]
                rows_out.append(dict(
                    section="drift_signal", model=model, scope=ref_tag, metric=sk, n_obs=len(jd),
                    spearman_jacc_drop=round(rho_j, 4), spearman_rmax_jump=round(rho_r, 4),
                    auroc_jacc_lt75=round(auc_j, 4), auroc_drmax_gt03=round(auc_r, 4),
                    p25=round(p25, 4), p50=round(p50, 4), p75=round(p75, 4), p90=round(p90, 4),
                    mean_jacc_drop=round(float(jd.mean()), 4), mean_rmax_jump=round(float(rj.mean()), 5),
                ))
                if sk in ("dz_cov_mean", "dz_std_mean", "dz_rms_mean", "dz_max_mean", "dz_std_head_max_row_mean", "cos_mean"):
                    print(f"    {sk:26s} rho(jacc)={rho_j:.3f} rho(dRmax)={rho_r:.3f} "
                          f"AUC(jacc<0.75)={auc_j:.3f} AUC(dRmax>0.03)={auc_r:.3f} "
                          f"[p25/50/75/90 = {p25:.3f}/{p50:.3f}/{p75:.3f}/{p90:.3f}]")
            # Compare against V31 unmasked_frac baseline
            unm = np.asarray(unm_arr)
            if np.isfinite(unm).sum() > 10:
                rho_ju, rho_ru = _spearman(unm, jd), _spearman(unm, rj)
                auc_ju, auc_ru = _auroc(unm, bad_j), _auroc(unm, bad_r)
                rows_out.append(dict(
                    section="drift_signal", model=model, scope=ref_tag, metric="unmasked_frac_v31", n_obs=len(jd),
                    spearman_jacc_drop=round(rho_ju, 4), spearman_rmax_jump=round(rho_ru, 4),
                    auroc_jacc_lt75=round(auc_ju, 4), auroc_drmax_gt03=round(auc_ru, 4),
                ))
                print(f"    {'unmasked_frac_v31':26s} rho(jacc)={rho_ju:.3f} rho(dRmax)={rho_ru:.3f} "
                      f"AUC(jacc<0.75)={auc_ju:.3f} AUC(dRmax>0.03)={auc_ru:.3f}")

            # Step-by-step profile (t = 1, 2, 3, 4, 5, 6, 8)
            st_a = np.asarray(steps_arr)
            la_a = np.asarray(layers_arr)
            sv_std = np.asarray(sigs.get("dz_std_mean", [float("nan")] * len(jd)))
            sv_cov = np.asarray(sigs.get("dz_cov_mean", [float("nan")] * len(jd)))
            st_parts = []
            for s in (1, 2, 3, 4, 6, 8):
                mm = st_a == s
                if mm.sum() == 0:
                    continue
                st_parts.append(f"t={s}:jd={jd[mm].mean():.3f}/dR={rj[mm].mean():.4f}/dz={np.nanmedian(sv_std[mm]):.3f}")
                rows_out.append(dict(
                    section="step_profile", model=model, scope=ref_tag, metric=f"step_{s}", n_obs=int(mm.sum()),
                    mean_jacc_drop=round(float(jd[mm].mean()), 4),
                    mean_rmax_jump=round(float(rj[mm].mean()), 5),
                    p50=round(float(np.nanmedian(sv_std[mm])), 4),
                    p90=round(float(np.nanpercentile(sv_std[mm], 90)), 4),
                ))
            if st_parts:
                print("    steps: " + " | ".join(st_parts))

            # Layer heterogeneity summary
            ulayers = sorted(set(layers_arr))
            l_rj = [(l, float(rj[la_a == l].mean()), float(jd[la_a == l].mean()), float(np.nanmedian(sv_cov[la_a == l])))
                    for l in ulayers]
            l_rj_s = sorted(l_rj, key=lambda x: x[1], reverse=True)
            top3 = ", ".join(f"L{l}(dR={r:.4f},jd={j:.2f},cov={z:.2f})" for l, r, j, z in l_rj_s[:3])
            bot3 = ", ".join(f"L{l}(dR={r:.4f},jd={j:.2f},cov={z:.2f})" for l, r, j, z in l_rj_s[-3:])
            print(f"    layers ({len(ulayers)}): busiest=[{top3}] | quietest=[{bot3}]")

            # Threshold sweep for dz_std_mean & dz_cov_mean (showing active fraction vs missed dRmax!)
            for sk in ("dz_std_mean", "dz_cov_mean", "dz_std_head_max_row_mean", "cos_mean"):
                if sk not in sigs:
                    continue
                sv = np.asarray(sigs[sk])
                taus = (0.05, 0.10, 0.15, 0.20, 0.30) if sk == "cos_mean" else (0.15, 0.25, 0.35, 0.50, 0.70, 1.00)
                sw_parts = []
                for tau in taus:
                    act = sv > tau
                    # Residual dRmax when active heads refresh (dRmax -> 0) and inactive heads hold (keep rj)
                    eff_rj = np.where(act, 0.0, rj)
                    eff_jd = np.where(act, 0.0, jd)
                    sw_parts.append(f"{tau:.2f}->act={act.mean():.2f},dR={eff_rj.mean():.4f}")
                    rows_out.append(dict(
                        section="threshold_sweep", model=model, scope=ref_tag, metric=f"{sk}@{tau:.2f}",
                        n_obs=len(jd), active_frac=round(float(act.mean()), 4),
                        mean_jacc_drop=round(float(eff_jd.mean()), 4),
                        mean_rmax_jump=round(float(eff_rj.mean()), 5),
                        p95_rmax_jump=round(float(np.percentile(eff_rj, 95)), 5),
                    ))
                if sk in ("dz_cov_mean", "dz_std_mean"):
                    print(f"    sweep {sk:12s}: " + " | ".join(sw_parts))

        # 2. Cross-block Step-0 alignment (A2 carry_first vs A4a commit_all / commit_tail / commit_last1)
        print(f"  [cross_block Step 0 (c>=2)]")
        for pred_name in ("carry_first", "carry_strict", "commit_all", "commit_tail", "commit_last1"):
            j_list, mr_list, rj_list, rj_mean_list = [], [], [], []
            for it in items:
                for cr in it["cross"]:
                    if pred_name not in cr:
                        continue
                    ev = cr[pred_name]
                    j_list.extend(ev["jacc"])
                    mr_list.extend(ev["mass_recall"])
                    rj_list.extend(ev["rmax_jump_max"])
                    rj_mean_list.extend(ev["rmax_jump_mean"])
            if not j_list:
                continue
            ja, mra, rja, rjm = map(np.asarray, (j_list, mr_list, rj_list, rj_mean_list))
            rows_out.append(dict(
                section="cross_block_s0", model=model, scope="canvas>=2", metric=pred_name, n_obs=len(ja),
                mean_jacc=round(float(ja.mean()), 4), p10_jacc=round(float(np.percentile(ja, 10)), 4),
                mean_mass_recall=round(float(mra.mean()), 4),
                mean_rmax_jump=round(float(rja.mean()), 5), p95_rmax_jump=round(float(np.percentile(rja, 95)), 5),
            ))
            print(f"    {pred_name:16s} n={len(ja):4d} jacc={ja.mean():.3f} (p10={np.percentile(ja,10):.3f}) "
                  f"mrec={mra.mean():.3f} dRmax={rja.mean():.4f} (p95={np.percentile(rja,95):.4f})")

        # Also check cross-block drift correlation with carry_first failure!
        cb_jd, cb_rj, cb_std = [], [], []
        for it in items:
            for cr in it["cross"]:
                if "carry_first" in cr and "drift_vs_prev_last" in cr:
                    ev, dr = cr["carry_first"], cr["drift_vs_prev_last"]
                    for g in range(len(ev["jacc"])):
                        cb_jd.append(1.0 - ev["jacc"][g])
                        cb_rj.append(ev["rmax_jump_max"][g])
                        cb_std.append(dr["dz_std_mean"][g])
        if cb_jd:
            print(f"    cross_block carry_first vs dz_std_mean: rho(jacc_drop)={_spearman(cb_std, cb_jd):.3f} "
                  f"rho(dRmax)={_spearman(cb_std, cb_rj):.3f} med_dz_std={np.median(cb_std):.3f}")

        # 3. Candidate-pool recall (A3: built from Step 0 vs built from Step 1)
        print(f"  [candidate_pool recall (A3)]")
        for src in ("pool_from_s0", "pool_from_s1"):
            for tag in ("p10", "p15", "p20", "p25"):
                tr_list, j_list, rj_list = [], [], []
                for it in items:
                    for pr in it["pools"]:
                        if src not in pr or tag not in pr[src]:
                            continue
                        d_ = pr[src][tag]
                        tr_list.extend(d_["tile_recall"])
                        j_list.extend(d_["jacc"])
                        rj_list.extend(d_["rmax_jump_max"])
                if not tr_list:
                    continue
                tra, ja, rja = map(np.asarray, (tr_list, j_list, rj_list))
                rows_out.append(dict(
                    section="candidate_pool", model=model, scope=src, metric=tag, n_obs=len(tra),
                    tile_recall=round(float(tra.mean()), 4), p10_tile_recall=round(float(np.percentile(tra, 10)), 4),
                    mean_jacc=round(float(ja.mean()), 4),
                    mean_rmax_jump=round(float(rja.mean()), 5), p95_rmax_jump=round(float(np.percentile(rja, 95)), 5),
                ))
                print(f"    {src:14s} {tag:4s} n={len(tra):4d} tile_recall={tra.mean():.4f} "
                      f"(p10={np.percentile(tra,10):.3f}) jacc={ja.mean():.3f} dRmax={rja.mean():.5f}")

    return rows_out


def collect_benches(bench_dir):
    rows = []
    for f in sorted(Path(bench_dir).glob("bench_*.csv")):
        with f.open() as fp:
            for r in csv.DictReader(fp):
                rows.append(dict(section=f"microbench_{r.get('bench', f.stem)}", **r))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audit-priv", default=str(c.PRIVATE / "phase1_audit" / c.run_key(c.PHASE1_AUDIT)))
    ap.add_argument("--bench-dir", default=str(c.PHASE1_BENCH))
    ap.add_argument("--out-csv", default=str(c.FINAL / "phase1_drift_and_microbench.csv"))
    args = ap.parse_args()

    rows = []
    if Path(args.audit_priv).exists():
        rows.extend(analyze_audit(args.audit_priv))
    if Path(args.bench_dir).exists():
        rows.extend(collect_benches(args.bench_dir))
    if rows:
        # Union all fieldnames deterministically
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        out_p = Path(args.out_csv)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow(r)
        print(f"\nWrote {len(rows)} rows to {out_p}")


if __name__ == "__main__":
    main()
