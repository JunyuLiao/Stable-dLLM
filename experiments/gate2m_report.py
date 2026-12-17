"""Gate 2M (D-072) CPU reporting: Stage 0C ``m1_dense_seed_dilution.csv`` (public Gate 2S-1 / 2S-2 summary CSVs only)
and the Stage 5 aggregation of every Gate 2M record into the 10 publication CSVs, ``master_motivation_ablation.md``,
``summary.md``, ``go_no_go.json`` and the closeout receipts.

Subcommands: ``stage0c`` | ``final`` | ``privacy``.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2m_common as c  # noqa: E402

G2S1_FINAL = REPO / "results/gate2s1_paper_sota_e2e_20261215/final_report/attempt001"
G2S2_FINAL = REPO / "results/gate2s2_dg_fair_sota_20261216/final_report/attempt001"
# Public summary CSVs explicitly allowed by the D-072 handoff for Stage 0C (read-only; aggregate rows only).
DILUTION_SOURCES = (
    ("sdar", "ruler32k", G2S1_FINAL / "ruler32k_sdar_full28.csv", "native_dense"),
    ("sdar", "longbench_v2", G2S1_FINAL / "longbenchv2_sdar_fair.csv", "native_dense"),
    ("llada", "ruler32k", G2S1_FINAL / "ruler32k_llada_full28.csv", "native_dense"),
    ("llada", "ruler128k", G2S1_FINAL / "ruler128k_llada_full28.csv", "native_dense"),
    ("llada", "longbench_v2", G2S1_FINAL / "longbenchv2_llada_strat100_fair.csv", "native_dense"),
    ("dg", "ruler32k", G2S2_FINAL / "dg_ruler32k_full22.csv", "dense_full_fix51994"),
    ("dg", "ruler128k", G2S2_FINAL / "dg_ruler128k_full22.csv", "dense_full_fix51994"),
    ("dg", "gw90k_bfs", G2S2_FINAL / "dg_gw90k_bfs_live_e2e.csv", "dense_full_fix51994"),
)
SOTA_F = (("SparseD_f_dense", "sota:sparse_d@nom95"), ("MAGE_f_dense", "sota:mage@nom95"),
          ("StepDLLM_f_dense", "sota:step_dllm@nom95"))
STEP_DELTA = {"sdar": 6, "llada": 6, "dg": 10}      # Step-dLLM dense-anchor period round(0.2 * S_nominal)


def _f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def cmd_stage0c(args):
    """``m1_dense_seed_dilution.csv``: per (model, benchmark) the dense trajectory's ``N / C``, the dense-call share of
    any Call-0-dense one-shot method along it (``f_dense_1call = C / N``), the measured dense layer-call share of the
    SparseD / MAGE / Step-dLLM ``@nom95`` arms (Gate 2S-1 ``dense_layer_call_frac``; Gate 2S-2
    ``dense_layer_call_share``, 5 GLOBAL layers) and ``geo_f_dense = 0`` (Primal never runs a dense call). Where a
    panel has no SOTA rows (DG GW-90K) the SOTA shares are projected from the dense trajectory (SparseD / MAGE
    ``C / N``; Step-dLLM ``ceil((N/C) / Delta) / (N/C)``) and labelled ``projected``."""
    rows = []
    for model, bench, path, dense_arm in DILUTION_SOURCES:
        recs = {r["arm"]: r for r in csv.DictReader(open(path))}
        d = recs[dense_arm]
        nc = _f(d["N_over_C"])
        row = dict(model=model, benchmark=bench, dense_arm=dense_arm, dense_N_over_C=nc,
                   f_dense_1call=None if not nc else 1 / nc)
        sources = []
        for col, arm in SOTA_F:
            r = recs.get(arm)
            v = None
            if r is not None:
                v = _f(r.get("dense_layer_call_frac")) if "dense_layer_call_frac" in r else \
                    _f(r.get("dense_layer_call_share"))
            if v is not None:
                sources.append("measured")
            else:
                if col == "StepDLLM_f_dense":
                    v = math.ceil(nc / STEP_DELTA[model]) / nc
                else:
                    v = 1 / nc
                sources.append("projected")
            row[col] = v
        row["geo_f_dense"] = 0.0
        row["sota_f_source"] = "measured" if set(sources) == {"measured"} else \
            ("projected" if set(sources) == {"projected"} else "mixed")
        row["source_csv"] = str(path.relative_to(REPO))
        row["scope"] = "all layers" if model != "dg" else "5 GLOBAL layers"
        rows.append(row)
    cols = ["model", "benchmark", "dense_N_over_C", "f_dense_1call", "SparseD_f_dense", "MAGE_f_dense",
            "StepDLLM_f_dense", "geo_f_dense", "sota_f_source", "dense_arm", "scope", "source_csv"]
    out = Path(args.out) if args.out else c.S0 / "m1_dense_seed_dilution.csv"
    c.write_csv(out, rows, cols)
    for r in rows:
        print(r["model"], r["benchmark"], round(r["dense_N_over_C"], 3), round(r["f_dense_1call"], 4),
              {k: round(r[k], 4) for k, _ in SOTA_F}, r["sota_f_source"])
    return rows


def cmd_freeze(args):
    """Freeze ``protocol/gate2m_protocol.json`` (written once; refuses to overwrite)."""
    from experiments import gate2m_ablation as ab
    from experiments import gate2m_dg as gd
    from experiments import gate2m_runner as gr
    if c.PROTOCOL.exists():
        raise SystemExit("Gate 2M protocol already frozen")
    ident = c.git_identity()
    proto = dict(
        gate="2M", decision="D-072", status="frozen", frozen_utc=c.utc(), **ident,
        handoff="Global_Supervisor/GATE2M_MOTIVATION_ABLATION_HANDOFF.md (read-only after Stage 0A commit a205f436e)",
        study=c.rel(c.STUDY), lease=c.rel(c.LEASE),
        interpreters="Gate 2S-1 / 2S-2 PIN_PYTHON (ljy_dlm conda env) + PIN_OVERLAY (v31 vLLM / FA4 overlay)",
        cohorts=dict(sdar="RULER 32K dev26 (exposed; Gates 1.13-1.16), 26 items, 2 / task x 13 tasks",
                     llada="RULER 32K dev26 (exposed; Gates 1.13-1.16), 26 items, 2 / task x 13 tasks",
                     dg="GW-45K dev15 (exposed; study1d_freeze dg_graphwalks45k_exposed_b64_exact_mass_b), "
                        "gw-639 + first 2 other ids in protocol order"),
        sealed_markers=list(c.SEALED_MARKERS), read_only=c.read_only_paths() if hasattr(c, "read_only_paths") else None,
        pins=dict(sdar="SDAR-8B-Chat-b32 local untouched weights, Transformers 5.12 RoPE restore, Gate 1.16 flash_attn "
                       "Triton RMSNorm num_warps determinism pin on every invocation (receipt per process)",
                  llada="LLaDA2.2-mini local untouched weights (Gate 1.13-1.16 harness)",
                  dg="google/diffusiongemma-26B-A4B-it @ f7f5b7f5, vLLM PIECEWISE, FA4_LOCAL_FIX=1, FIX_51994=1, "
                     "Gate 3 ResidentPagedFA4, enable_thinking=True, native sampler (unchanged)"),
        execution=dict(
            order="model-major: one process per model runs its stages in order (SDAR M1->M2->M3->M4, LLaDA "
                  "M1->M2->M3->M4, DG M1->M2->M3[->M4-DG]); a documented deviation from strict cross-model stage "
                  "order that avoids redundant model loads; every stage still completes per model before the next",
            time=dict(target_hours=list(c.TARGET_HOURS), soft_cutoff_hours=c.SOFT_CUTOFF_HOURS,
                      watchdog_hours=c.WATCHDOG_HOURS, hard_cap_hours=c.HARD_CAP_HOURS,
                      m4dg_max_start_hours=c.M4DG_MAX_START_HOURS, m4dg_stop_hours=c.M4DG_STOP_HOURS),
            release="graceful H100 release + clock reset immediately after the last GPU stage, before Stage 5"),
        m1=dict(items=dict(sdar=list(c.M1_TASKS), llada=list(c.M1_TASKS), dg="3 graphs (above)"),
                trajectory="exact dense (SDAR native_dense, LLaDA native SDPA, DG dense_piecewise); t = 0..15 "
                           "per canvas (DG canvases 1, 2, 4, 8; max_tokens 2048)",
                unmasked="SDAR / LLaDA: rows [MASK] at t = 0 of the canvas and unmasked at t; DG (no [MASK]): rows "
                         "accepted by the native entropy-bound sampler (eb_mask) at call t - 1",
                metrics="tile-profile mean over rows per head; top-5% / 10% mass recall and Jaccard vs Call 0 and "
                        "vs the last r = 4 refresh; query cosine drift all / unmasked / masked; depth tertiles"),
        m2=dict(arms=dict(sdar=[gr.DENSE] + list(gr.M2_ARMS), llada=[gr.DENSE] + list(gr.M2_ARMS),
                          dg=[gd.DENSE] + list(gd.M2_ARMS)),
                dg_em_note="em1_b64 = Gate 1.8 uniform:64 Exact Mass (DG B = 64; BOS fold off, as in Gate 2S-2)",
                items="SDAR / LLaDA 13 items (1 / task, first occurrence); DG 3 graphs",
                m2a_steps=dict(sdar_llada="first 8 denoising calls of the dense trajectory (Call 0..7 covering "
                                          "Call 0, 1, 2, 3, 4+); each arm's own route history evolves along the "
                                          "dense teacher-forced trajectory",
                               dg=[list(x) for x in gd.M2A_STATES]),
                m2a_metrics="false_reject_rate, false_accept_wrong_rate, top1_flip_on_dense_accept, "
                            "accept_set_jaccard, mean_conf_drop_on_dense_accept, step Rmax (exact omitted mass of the "
                            "arm's realized read set, all heads / rows of the observed layers)",
                rmax_bins=[0, .1, .2, .3, .4, .5, .6, .8, 1.0],
                m2b="closed-loop native decoding of dense + 6 arms; accuracy, N/C, N/C ratio vs dense, T, EffKV"),
        m3=dict(layers=dict(sdar=list(gr.M3_LAYERS["sdar"]), llada=list(gr.M3_LAYERS["llada"]),
                            dg=list(c.DG_GLOBAL)),
                states=[list(x) for x in gr.M3_STATES], skips=list(gr.M3_SKIPS),
                items="SDAR 5, LLaDA 5 (M1 items), DG 3 graphs",
                products="RMS error vs R power law / correlations (R, R / sqrt(R0), R / R0), starvation of R0 > 0.05 "
                        "units under r1 / r1_geo_row / r1_pow_row_075 (frozen FP64 reference, 95% skip), head / BOS "
                        "profile, intra-canvas row heterogeneity (mean / qprobe8 / max-row at matched 95% skip)"),
        m4=dict(arms=list(ab.M4_ARMS), parity_arm=ab.PARITY_ARM, primal=ab.PRIMAL + "@95",
                spec={k: v for k, v in ab.SPEC.items()}, axes=ab.AXIS, descriptions=ab.DESCRIPTION,
                parity_rule="geo_full must reproduce the frozen geo:2:disc=fast@95 route bit-for-bit (output sha, N, C "
                            "per item)",
                effkv="D-062: (kept + 0.25 refresh_opt) / eligible for every Gate 2M in-house arm (shared fast_lse "
                      "FP8 discovery; uniform_em keeps the same discovery so the geo weight applies); allkept 1.0",
                bootstrap=dict(draws=c.BOOT_DRAWS, seed=c.BOOT_SEED, paired_by="item"),
                m4dg=dict(arms=list(gd.M4DG_ARMS), B=gd.B, n=15, cohort="GW-45K dev15",
                          rule=f"optional; only if lease < {c.M4DG_MAX_START_HOURS} h after SDAR + LLaDA M4; "
                               f"item-boundary stop at >= {c.M4DG_STOP_HOURS} h")),
        dilution=dict(output="stage0/m1_dense_seed_dilution.csv",
                      sources="public Gate 2S-1 / 2S-2 final_report CSVs only (aggregate rows)"),
        privacy="no prompts, gold, token ids, completions, credentials or host paths in public files; private/ 0700; "
                "private_cache/ and temporary .pt purged at closeout",
        commit_policy="local commits on multi-models only; no push; never git add -A; CLAUDE.md never staged")
    c.write_public(c.PROTOCOL, proto, exist_ok=False)
    print("frozen", c.rel(c.PROTOCOL), ident)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    s0 = sub.add_parser("stage0c")
    s0.add_argument("--out", default=None)
    sub.add_parser("freeze")
    args = p.parse_args(argv)
    if args.cmd == "stage0c":
        cmd_stage0c(args)
    elif args.cmd == "freeze":
        cmd_freeze(args)


if __name__ == "__main__":
    main()
