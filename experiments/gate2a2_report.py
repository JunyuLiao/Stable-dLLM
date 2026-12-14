"""Gate 2A-2 (D-062) protocol freeze, aggregation and closeout.

Subcommands:

* ``unit-tests``   run ``tests/test_gate2a2_ruler.py`` (CPU, ``-m "not cuda"``) and write the public receipt.
* ``freeze``       write ``protocol/gate2a2_protocol.json`` from the Stage 0B receipts (generation, render manifest,
                   disjointness), the Stage 0C unit-test / GPU-parity receipts and the frozen BLASST fits. Refuses to
                   overwrite; every unseen RULER run asserts ``status == "frozen"``.
* ``lbv2-report``  LLaDA LongBench-v2 503 / 503 (Gate 2A-1 read-only 496 + Stage 0D 7) and the unified fair EffKV
                   re-tabulation of Gate 2A-1 (``@nom95`` / ``@cal95`` SOTAs; ``@match`` dropped from headline claims).
* ``report``       aggregate the per-arm ``records.jsonl`` of Stages 1-3 into the public tables, the paired statistics
                   and the Pareto checks.
* ``closeout``     timing tables (live B = 1 + Gate 3 E2E), ``summary_tables.md``, mechanical ``go_no_go.json``
                   (C1-C5), ``receipt.json``, ``final_complete.json``.
* ``clock-reset`` / ``release-verify`` / ``privacy``  closeout receipts.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics as st
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2a2_common as c  # noqa: E402

UNIT = c.S0 / "unit_tests.json"
GPUTEST = c.S0 / "gputest"
TEST_FILE = "tests/test_gate2a2_ruler.py"
S0D_RUN = c.S0D / "attempt001"


# ================================================================================================ unit tests
def cmd_unit_tests(args):
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", TEST_FILE, "-m", "not cuda", "-p", "no:cacheprovider"],
                       cwd=REPO, capture_output=True, text=True)
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    rec = dict(gate="2A-2", stage="0C_unit_tests", utc=c.utc(), **c.git_identity(), returncode=r.returncode,
               summary=tail, interpreter=sys.executable, test_file=TEST_FILE,
               cuda_tests="GPU parity / determinism / arm smoke run on the lease (stage0/gputest/*.json)")
    c.write_public(UNIT, rec, exist_ok=True)
    print(r.stdout[-3000:])
    sys.exit(r.returncode)


# ================================================================================================ freeze
EXECUTION = dict(
    order=["0D LLaDA LongBench-v2 seen395 items 388-394 (6 in-house arms)",
           "1 sdar_ruler32k: 21 arms x 130 items (item-major, shared prefill, round-robin task order)",
           "2 llada_ruler32k: 21 arms x 130 items", "3 llada_ruler128k: 21 arms x 65 items with the Tier 4 guard",
           "4 clean locked-clock timing (Gate 3 E2E with real unseen maps + live B = 1, 16 items per panel)",
           "5 closeout (clock reset, release, privacy, report)"],
    stage12_rule="all 21 arms on every item, no drop rule (C2 / C3 require 130 / 130); worker soft cutoff 9.5 h",
    tier_guard=dict(limit_h=c.TIER4_DROP_PROJECTION_HOURS, c123_init_s=75.0, c4_init_s=16.0,
                    rule="Stage 3 only: Tiers 1-3 always run; Tier 4 of item i runs only while lease_now + "
                         "remaining_items x (c_123 + c_4) <= 8.75 h (running means; seeded from the Gate 2A-1 "
                         "label-free LLaDA RULER-128K probe: prefill 25 s + in-house 26 s + Tier 2 18 s + Tier 3 5 s "
                         "~ 75 s, Tier 4 ~ 16 s); once dropped it stays dropped (prefix of the pre-registered order)"),
    estimates_h=dict(stage0=0.35, stage1_sdar32k=2.4, stage2_llada32k=1.5, stage3_llada128k=1.7, stage4=1.0,
                     closeout=0.25,
                     source="Gate 2A-1 label-free throughput probes (RULER 32K / 128K, cap 128) and Gate 1.15 "
                            "exposed RULER-32K audit seconds (N ~ 20 SDAR, ~ 8 LLaDA)"),
    record_items=16, record_arms=["geo:2:disc=fast@90", "geo:2:disc=fast@95", "em:2"])


def cmd_freeze(args):
    assert not c.PROTOCOL.exists(), "protocol already frozen (never edit a frozen protocol)"
    ro = c.assert_read_only()
    unit = c.read(UNIT)
    assert unit["returncode"] == 0, "unit tests must pass before the freeze"
    gput = {m: c.read(GPUTEST / f"{m}_gputest.json") for m in c.MODELS}
    assert all(g["passed"] for g in gput.values()), "Stage 0C GPU parity must pass"
    gen = c.read(c.S0 / "ruler_generation.json")
    man = c.read(c.COHORTS / "cohort_manifest.json")
    dis = c.read(c.S0 / "disjointness_receipt.json")
    assert dis["all_zero"], "0-overlap proof failed"
    bl = c.blasst_constants()
    arms = {p: list(c.ARMS) for p in c.PANELS}
    proto = dict(
        gate="2A-2", decision="D-062", status="frozen", frozen_utc=c.utc(), lease_hours_at_freeze=c.lease_hours(),
        **c.git_identity(), read_only=ro, handoff="Global_Supervisor/GATE2A_2_RULER_LONG_HANDOFF.md",
        method=dict(name=c.PRIMAL, description="Frozen Primal R1-Geo(B) + fast_lse discovery + FoldLists / "
                    "FoldedSparse (Gate 3 serving kernels gate3_kernels.fast_lse + select_principled_fast, bitwise "
                    "identical to the frozen gate1_13 kernels; r = 4 refresh cadence inherited from Yuhan's V31 "
                    "cross-step reuse)", budgets={"@90": 0.90, "@95": 0.95},
                    adoption=dict(fast_lse=str(c.G3_FAST_LSE_ADOPTION.relative_to(REPO)),
                                  selector=str(c.G3_SELECTOR_ADOPTION.relative_to(REPO)))),
        models=dict(
            sdar=dict(weights=str(c.SDAR_DIR.relative_to(REPO)) + " (read-only)",
                      sampler="publisher block_diffusion_generate: block 32, 32 steps, low_confidence_dynamic 0.9, "
                              "greedy, stop ids [151645, 151643], mask 151669", window=32768,
                      rmsnorm_pin=gput["sdar"]["rmsnorm_pin"], rope="Transformers 5.12 RoPE restore (gate1_14 runtime)",
                      harness="gate1_14_sdar_runtime.Engine (static K/V) via the Gate 2A-1 SdarHarness"),
            llada=dict(weights=str(c.LLADA_DIR.relative_to(REPO)) + " (read-only)",
                       sampler="publisher generate: block 32, steps 32, threshold 0.5, editing_threshold 0, "
                               "max_post_steps 16, temperature 0, eos_early_stop, eos 156892, mask 156895", window=131072,
                       harness="Gate 1.8 harness (scripts/ruler/llada4k worker, static K/V pool) via the Gate 2A-1 "
                               "LladaHarness")),
        official=dict(ruler_pin=c.RULER_PIN, generator="reference/RULER scripts/data/prepare.py (synthetic, base "
                      "template, LLaDA2.2 HF tokenizer, validation subset)", scorer_sha256=c.RULER_METRICS_SHA256,
                      scorer="string_match_all (niah, vt, cwe, fwe) / string_match_part (qa); per-sample x 100; "
                             "equal-task average", caps=man["per_task_caps"], ruler_identity=gen["ruler"]),
        cohorts=dict(manifest=str((c.COHORTS / "cohort_manifest.json").relative_to(REPO)),
                     specs={k: dict(context_tokens=v[0], per_task=v[1], base_seed=v[2], max_seq_length=v[3], models=v[4],
                                    n=v[1] * len(c.TASKS)) for k, v in c.COHORT_SPECS.items()},
                     render={k: {kk: vv for kk, vv in v.items() if kk not in ("order_item_keys", "order_tasks")}
                             for k, v in man["cohorts"].items()},
                     disjointness=dict(receipt=str((c.S0 / "disjointness_receipt.json").relative_to(REPO)),
                                       all_zero=dis["all_zero"], prior_available=dis["prior_available"],
                                       inventory_overlap=dis["sealed_inventory"][
                                           "overlap_with_any_new_hash_or_commitment"]),
                     labels="renders label-free; reference outputs in a separate private gold file attached only "
                            "after this freeze", panels={p: dict(model=m, cohort=k) for p, (m, k) in c.PANELS.items()}),
        arms=arms, tiers={str(k): list(v) for k, v in c.TIERS.items()},
        sota=dict(nominal={"@nom95": 0.95, "@nom90": 0.90}, rule="gate1_15_sota.build(method, skip=knob) + "
                  "prefix_budget(T, 1, knob) (sparse_d / flashblock_sparsed rho = 1 - knob, block 128; mage k = B * 64; "
                  "step_dllm rho = knob, delta 6, b 16, k_min 1; risa G = 8, page 16, cap 4B, cold B, protect (4, 8))",
                  paper_defaults=dict(mage="Mage(k_tokens=512)", risa="Risa(rho = Gate 1.15 rho, cap_pages=512, "
                                                                      "cold_pages=128)"),
                  retired="@match / max_sparse_1tile (D-062): not run, not reported as a headline"),
        blasst=dict(bl, rule="c_95 as frozen in Gate 2A-1; c_90 = alpha * exp(beta * 0.90) on the same exposed RULER "
                    "32K dev26 Algorithm-2 fit (no new calibration)",
                    handoff_quoted_c90=dict(sdar=6846.84, llada=3530.44),
                    note="the handoff quotes c_90 as approximations; the frozen values are the formula on the full-"
                         "precision fit (sdar 6859.81, +0.19 %; llada 3531.38, +0.03 %)"),
        effkv=dict(definition="1 dense BF16 attention call (K + V of every eligible row) = 1.000",
                   geo="kept_tiles / elig_tiles + 0.25 * refresh_opt_tiles / elig_tiles",
                   em="kept_tiles / elig_tiles + 0.50 * refresh_opt_tiles / elig_tiles",
                   sota="0.50 * read_k_rows / elig_rows + 0.50 * read_v_rows / elig_rows (native granularity)",
                   controls="1.000", per_canvas="(N / C) * EffKV_per_Call", aggregation="cohort sums of numerators "
                   "and denominators over every item and denoising layer call (eligible-weighted)"),
        stage0c=dict(unit_tests=unit["summary"], gputest={m: dict(passed=g["passed"],
                                                                   shared_prefill=g["shared_prefill_parity"],
                                                                   determinism=g["determinism"],
                                                                   gate3_parity=g["gate3_kernel_parity"],
                                                                   arm_smoke_ok=g["arm_smoke_ok"])
                                                          for m, g in gput.items()}),
        stats=dict(ni_margin_pp={k: v for k, v in c.NI_MARGIN.items()},
                   bootstrap=dict(draws=c.BOOT_DRAWS, seed=c.BOOT_SEED,
                                  kind="task-stratified item-paired bootstrap of the equal-task average difference; "
                                       "95 % two-sided percentile CI, one-sided 95 % LB; NI test LB > margin"),
                   primary_family=["sdar_ruler32k: geo@90 vs allkept_fa4 (NI)", "sdar_ruler32k: geo@95 vs allkept_fa4 "
                                   "(NI)", "llada_ruler32k: geo@90 vs allkept_fa4 (NI)", "llada_ruler32k: geo@95 vs "
                                   "allkept_fa4 (NI)"],
                   holm="Holm-Bonferroni over the 4 primary NI tests on their one-sided bootstrap p (share of draws <= "
                        "margin); every other comparison (vs native_dense, em:2, each SOTA, 128K) reported with a "
                        "two-sided bootstrap p and a per-panel secondary Holm family",
                   pareto="undominated on (accuracy up, EffKV_per_Canvas down): no competitor has accuracy >= and "
                          "EffKV_per_Canvas <= with one strict (point estimates)"),
        criteria="handoff section 5 (C1-C5), evaluated mechanically by experiments/gate2a2_report.py closeout",
        criteria_operationalization=dict(
            C1="protocol frozen_utc earlier than every unseen RULER binding; disjointness all_zero; unit tests rc 0; "
               "every SDAR binding / final record carries the active RMSNorm pin; gputest Gate 3 parity (lse 0.0, 0 "
               "keep mismatches, tokens equal) and determinism for both models; Stage 4 timed compile / capture deltas "
               "all 0; git diff of the read-only paths empty; privacy scan 0 findings; clock_reset passed; "
               "gpu_release_verification passed (< 10.5 h); no sealed-reserve material generated; LLaDA LongBench-v2 "
               "503 / 503 in-house items",
            C2="sdar_ruler32k: every one of the 21 arms has 130 / 130 items AND (geo@90 or geo@95 vs allkept_fa4 "
               "one-sided 95% LB > -2.0 pp) AND geo@95 undominated on (accuracy, EffKV_per_Canvas) against the 14 "
               "faithful SOTA arms (6 methods x @nom90 / @nom95 + 2 paper defaults) and em:2",
            C3="llada_ruler32k: 21 arms x 130 / 130 AND NI (as C2) AND geo@95 undominated (as C2); AND "
               "llada_ruler128k: every Tier 1-3 arm 65 / 65 AND (geo@90 or geo@95: point delta vs allkept_fa4 >= -3.0 "
               "pp AND N/C <= 1.25 x allkept_fa4 N/C)",
            C4="Stage 4: 0 timed captures, LLaDA pinned-MoE |residual drift| <= 0.5 %, SDAR RMSNorm pin active, AND "
               "primal@95 speedup_vs_dense > 1.0 AND ratio_vs_em2b CI hi < 1.0 on SDAR 1x / 4x / 8x 32K and LLaDA "
               "4x / 8x 32K and 1x / 4x 128K (real unseen RULER maps, measured f and N/C); live B = 1 reported only",
            C5="every file listed in handoff C5 present in final_report/attempt001/"),
        execution=EXECUTION,
        sealed=dict(untouched=["RULER 4K seed 20261215 (Gate 2B)", "DG GW-45K parents n=31", "DG GW-90K BFS n=26"],
                    unblinded=["RULER 32K seed 20261215 (n=130)", "RULER 128K seed 20261215+50000 (n=65)",
                               "LLaDA LongBench-v2 previously_examined items 388-394 (7)"],
                    guard="gate2a2_common.sealed_guard on every entry point"),
    )
    c.write_public(c.PROTOCOL, proto, exist_ok=False)
    c.PROTOCOL.chmod(0o444)
    print(json.dumps(dict(frozen_utc=proto["frozen_utc"], git_commit=proto["git_commit"], blasst=bl,
                          arms=len(c.ARMS)), indent=1))


# ================================================================================================ aggregation
def load_records(stage_dir, arm):
    p = Path(stage_dir) / c.arm_dir(arm) / "records.jsonl"
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text().splitlines():
        r = json.loads(line)
        out[r["item_key"]] = r
    return out


def arm_summary(arm, recs):
    rs = list(recs.values())
    if not rs:
        return None
    acc = [r["accounting"] for r in rs]
    N, C = sum(r["N"] for r in rs), sum(r["C"] for r in rs)
    eff = c.effkv_aggregate(arm, acc, N, C)
    e = sum(a["eligible_tiles"] for a in acc)
    k = sum(a["kept_tiles"] for a in acc)
    by_task = {}
    for r in rs:
        by_task.setdefault(r["task"], []).append(r["score"])
    out = dict(n=len(rs), score=c.equal_task_average(by_task), per_task={t: sum(v) / len(v) for t, v in by_task.items()},
               n_per_task={t: len(v) for t, v in by_task.items()}, **eff, fa4_tile64_skip=1 - k / e if e else 0.,
               N=N / len(rs), C=C / len(rs), N_over_C=N / max(C, 1), T=sum(r["T"] for r in rs) / len(rs),
               eos=sum(bool(r["eos"]) for r in rs), at_cap=sum(bool(r["at_cap"]) for r in rs),
               S=sum(r["S_audit_seconds"] for r in rs) / len(rs), W=sum(r["W_audit_seconds"] for r in rs) / len(rs),
               S_over_N_ms=1000 * sum(r["S_audit_seconds"] for r in rs) / max(N, 1),
               prefill=sum(r["prefill_seconds"] for r in rs) / len(rs),
               prompt_tokens_mean=sum(r["prompt_tokens"] for r in rs) / len(rs),
               max_alloc_gb=max(r.get("max_alloc_gb", 0) for r in rs), effkv_class=c.method_class(arm),
               timing_label="instrumented audit pass (audit=True)")
    if out["effkv_class"] == "sota" or arm == "sota:allkept_exact":
        er = sum(a.get("eligible_rows", 0) for a in acc)
        out.update(native_v_row_skip=1 - sum(a["read_v_rows"] for a in acc) / er if er else 0.,
                   native_k_row_skip=1 - sum(a["read_k_rows"] for a in acc) / er if er else 0.,
                   dense_layer_call_frac=sum(a.get("dense_layer_calls", 0) for a in acc) / max(
                       1, sum(a.get("denoise_layer_calls", 0) for a in acc)),
                   nonfinite_layer_calls=sum(a.get("nonfinite_layer_calls", 0) for a in acc))
    else:
        out.update(native_v_row_skip=out["fa4_tile64_skip"], native_k_row_skip=None, dense_layer_call_frac=0.,
                   refresh_fraction=sum(a.get("refresh_layer_calls", 0) for a in acc) / max(
                       1, sum(a.get("denoise_layer_calls", 0) for a in acc)),
                   refresh_opt_tiles=sum(a.get("refresh_opt_tiles", 0) for a in acc))
    return out


def paired(tab, a, b, margin=None):
    keys = sorted(set(tab.get(a, {})) & set(tab.get(b, {})))
    if not keys:
        return None
    x = [tab[a][k]["score"] for k in keys]
    y = [tab[b][k]["score"] for k in keys]
    strata = [tab[a][k]["task"] for k in keys]
    return c.stratified_bootstrap(x, y, strata, margin=margin)


def panel_tables():
    out = {}
    for panel, d in c.PANEL_STAGE.items():
        if not d.exists():
            continue
        tab = {}
        for a in c.ARMS:
            r = load_records(d, a)
            if r:
                tab[a] = r
        if tab:
            out[panel] = tab
    return out


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def flat(panel, arm, s, planned):
    return dict(panel=panel, arm=arm, tier=next(t for t, v in c.TIERS.items() if arm in v), n=s["n"],
                n_planned=planned, complete=s["n"] == planned, accuracy=s["score"], effkv_class=s["effkv_class"],
                effkv_per_call=s["effkv_per_call"], effkv_per_canvas=s["effkv_per_canvas"],
                effkv_saving=s["effkv_saving"], native_v_row_skip=s["native_v_row_skip"],
                fa4_tile64_skip=s["fa4_tile64_skip"], dense_layer_call_frac=s["dense_layer_call_frac"],
                refresh_fraction=s.get("refresh_fraction"), N=s["N"], C=s["C"], N_over_C=s["N_over_C"], T=s["T"],
                eos=s["eos"], at_cap=s["at_cap"], S_over_N_ms_audit=s["S_over_N_ms"], S_audit=s["S"],
                W_audit=s["W"], prefill_s=s["prefill"], prompt_tokens_mean=s["prompt_tokens_mean"],
                timing=s["timing_label"])


def comparisons(panel, tab, summaries):
    """Paired statistics of one panel (pre-registered comparisons)."""
    margin = c.NI_MARGIN[panel]
    out = {}
    for g in (c.GEO90, c.GEO95):
        for ref in ("allkept_fa4", "native_dense", "em:2", "em:1"):
            p = paired(tab, g, ref, margin if ref == "allkept_fa4" else None)
            if p:
                out[f"{g} vs {ref}"] = p
    for g in (c.GEO90, c.GEO95):
        for a in c.TIER2 + c.TIER3 + c.TIER4:
            p = paired(tab, g, a)
            if p:
                out.setdefault(f"{g}_vs_every_sota", {})[a] = p
    for ref_pair in (("allkept_fa4", "native_dense"), ("sota:allkept_exact", "allkept_fa4"), ("em:2", "allkept_fa4")):
        p = paired(tab, *ref_pair)
        if p:
            out[f"{ref_pair[0]} vs {ref_pair[1]}"] = p
    return out


def pareto_check(summ, geo=c.GEO95, competitors=c.FAITHFUL_SOTAS + ("em:2",)):
    g = summ.get(geo)
    if not g:
        return None
    pts = {a: (summ[a]["score"], summ[a]["effkv_per_canvas"]) for a in competitors if summ.get(a)}
    ok, dom = c.pareto_undominated((g["score"], g["effkv_per_canvas"]), pts)
    return dict(geo=geo, point=(g["score"], g["effkv_per_canvas"]), competitors=sorted(pts), missing=sorted(
        set(competitors) - set(pts)), undominated=ok and not (set(competitors) - set(pts)), dominators=dom)


def cmd_report(args):
    protocol = c.read(c.PROTOCOL)
    assert protocol["status"] == "frozen"
    tabs = panel_tables()
    planned = {p: protocol["cohorts"]["specs"][k]["n"] for p, (_, k) in c.PANELS.items()}
    c.FINAL.mkdir(parents=True, exist_ok=True)
    summaries, stats, task_rows = {}, {}, []
    for panel, tab in tabs.items():
        summaries[panel] = {a: arm_summary(a, r) for a, r in tab.items()}
        stats[panel] = comparisons(panel, tab, summaries[panel])
        stats[panel]["pareto_geo95"] = pareto_check(summaries[panel])
        stats[panel]["pareto_geo90"] = pareto_check(summaries[panel], c.GEO90)
        for a, s in summaries[panel].items():
            for t in c.TASKS:
                if t in s["per_task"]:
                    task_rows.append(dict(panel=panel, arm=a, task=t, n=s["n_per_task"][t], accuracy=s["per_task"][t]))
    # Holm: primary family (4 NI tests) + per-panel secondary families
    prim = []
    for panel in ("sdar_ruler32k", "llada_ruler32k"):
        for g in (c.GEO90, c.GEO95):
            p = stats.get(panel, {}).get(f"{g} vs allkept_fa4")
            if p:
                prim.append((panel, f"{g} vs allkept_fa4", p["p_ni_one_sided"]))
    for (panel, key, _), h in zip(prim, c.holm([x[2] for x in prim])):
        stats[panel][key].update(holm_p=h, holm_family="primary (4 NI tests)", holm_family_size=len(prim))
    for panel, s in stats.items():
        fam = []
        for k, v in s.items():
            if isinstance(v, dict) and "p_two_sided" in v and v.get("holm_family") is None:
                fam.append((k, None, v["p_two_sided"]))
            elif k.endswith("_vs_every_sota") and isinstance(v, dict):
                fam += [(k, a, vv["p_two_sided"]) for a, vv in v.items()]
        for (k, a, _), h in zip(fam, c.holm([x[2] for x in fam])):
            tgt = s[k] if a is None else s[k][a]
            tgt.update(holm_p_secondary=h, holm_secondary_family=f"secondary:{panel}", holm_family_size=len(fam))
    c.write_public(c.FINAL / "paired_stats.json", dict(gate="2A-2", **c.git_identity(), utc=c.utc(),
                                                       plan=protocol["stats"], panels=stats), exist_ok=True)
    names = {"sdar_ruler32k": "sdar_ruler32k_unseen.csv", "llada_ruler32k": "llada_ruler32k_unseen.csv",
             "llada_ruler128k": "llada_ruler128k_unseen.csv"}
    for panel, sm in summaries.items():
        write_csv(c.FINAL / names[panel], [flat(panel, a, s, planned[panel]) for a, s in sm.items() if s])
    write_csv(c.FINAL / "per_task_breakdown.csv", task_rows)
    c.write_public(c.FINAL / "cohort_summaries.json", dict(gate="2A-2", **c.git_identity(), utc=c.utc(),
                                                           summaries=summaries), exist_ok=True)
    print(json.dumps({p: {a: (round(s["score"], 2), round(s["effkv_per_call"], 4), round(s["effkv_per_canvas"], 3),
                              s["n"]) for a, s in v.items() if s} for p, v in summaries.items()}, indent=1))


# ================================================================================================ LongBench-v2 503
def _lbv2_load(stage_dir, arm, key="item_key"):
    p = Path(stage_dir) / c.arm_dir(arm) / "records.jsonl"
    out = {}
    if p.exists():
        for line in p.read_text().splitlines():
            r = json.loads(line)
            out[r[key]] = r
    return out


def reconstruct_refresh_opt(rec, layers, units, r=4):
    """Gate 2A-1 in-house records lack ``refresh_opt_tiles``: reconstruct it exactly from the recorded ``block_calls``,
    prompt length and the r = 4 cadence (canvas c starts at ``floor(P / 32) * 32 + 32 c``; refresh calls of a canvas
    with n calls = ceil(n / r)); accepted only if the reconstruction reproduces BOTH the recorded
    ``refresh_layer_calls`` and ``eligible_tiles`` exactly, else the proportional estimate
    ``optional_tiles x refresh_layer_calls / denoise_layer_calls`` is used and flagged."""
    acc = rec["accounting"]
    p0 = (rec["prompt_tokens"] // 32) * 32
    refresh = elig = opt_ref = opt = 0
    for ci, n in enumerate(rec.get("block_calls") or []):
        start = p0 + 32 * ci
        m0, J = start // 64, -(-(start + 32) // 64)
        k = -(-n // r)
        refresh += k * layers
        elig += n * layers * units * J
        opt += n * layers * units * m0
        opt_ref += k * layers * units * m0
    if refresh == acc["refresh_layer_calls"] and elig == acc["eligible_tiles"]:
        return float(opt_ref), float(opt), "exact (reconstructed from block_calls / P / r = 4; matches the recorded "\
            "refresh_layer_calls and eligible_tiles)"
    opt_all = acc.get("optional_tiles", acc["eligible_tiles"] - units * acc["denoise_layer_calls"])
    return float(opt_all * acc["refresh_layer_calls"] / max(1, acc["denoise_layer_calls"])), float(opt_all), \
        "proportional estimate (optional_tiles x refresh / denoise layer calls)"


def lbv2_effkv(arm, rs, model):
    """Fair EffKV of one Gate 2A-1 arm. In-house: exact EffKV from reconstructed ``refresh_opt_tiles``. SOTAs: Gate
    2A-1 recorded only KV64-tile counts, so the EffKV is the tile-granularity value ``0.5 * touched_tiles / elig +
    0.5 * pv_tiles / elig`` -- exact for BLASST and dense calls, an over-estimate (tile-rounded) for token / page /
    16-row-block selectors (MAGE, RISA, Step-dLLM)."""
    cls = c.method_class(arm)
    layers, units = (36, 32) if model == "sdar" else (20, 16)
    N, C = sum(r["N"] for r in rs), sum(r["C"] for r in rs)
    accs, how = [], set()
    for r in rs:
        a = dict(r["accounting"])
        if cls in ("geo", "em"):
            a["refresh_opt_tiles"], a["optional_tiles"], h = reconstruct_refresh_opt(r, layers, units)
            how.add(h.split(" (")[0])
        elif cls == "sota":
            e = a["eligible_tiles"]
            a.update(eligible_rows=e, read_k_rows=a["kept_tiles"], read_v_rows=a.get("pv_tiles", a["kept_tiles"]))
            meth = c.split_arm(arm)[0][5:]
            how.add("exact (BLASST skips V at KV64-tile granularity; K fully read)" if meth == "blasst" else
                    "near-exact (128-row blocks = 2 KV64 tiles)" if meth in ("sparse_d", "flashblock_sparsed") else
                    "tile-granularity UPPER BOUND (token / page / 16-row selector; Gate 2A-1 kept no native row counts)")
        accs.append(a)
    eff = c.effkv_aggregate(arm, accs, N, C)
    eff.update(N_over_C=N / max(C, 1), accounting=sorted(how) or ["control = 1.000"])
    return eff


def cmd_lbv2_report(args):
    from experiments import gate2a1_common as g21
    p21 = c.read(c.GATE2A1_PROTOCOL)
    new = {a: _lbv2_load(S0D_RUN, a) for a in c.LBV2_ARMS}
    seen = {a: _lbv2_load(c.GATE2A1_SEEN395, a) for a in c.LBV2_ARMS}
    long_ = {a: _lbv2_load(c.GATE2A1_LONG108, a) for a in c.LBV2_ARMS}
    full, rows, stats = {}, [], {}
    for a in c.LBV2_ARMS:
        overlap = set(new[a]) & set(seen[a])
        assert not overlap, f"Stage 0D re-ran an already-run item for {a}"
        u = dict(long_[a])
        u.update(seen[a])
        u.update(new[a])
        full[a] = u
    planned = 503
    summ = {}
    for cohort, tab in (("llada_seen395", {a: dict(seen[a], **new[a]) for a in c.LBV2_ARMS}),
                        ("llada_full503", full)):
        for a in c.LBV2_ARMS:
            rs = list(tab[a].values())
            b = g21.result_breakdown(rs)
            eff = lbv2_effkv(a, rs, "llada")
            k = sum(r["accounting"]["kept_tiles"] for r in rs)
            e = sum(r["accounting"]["eligible_tiles"] for r in rs)
            summ.setdefault(cohort, {})[a] = dict(b, **{kk: vv for kk, vv in eff.items()},
                                                  fa4_tile64_skip=1 - k / e if e else 0.)
            rows.append(dict(cohort=cohort, arm=a, n=b["n"], n_planned=395 if cohort == "llada_seen395" else planned,
                             overall=b["overall"], easy=b["easy"], hard=b["hard"], short=b["short"],
                             medium=b["medium"], long=b["long"], effkv_per_call=eff["effkv_per_call"],
                             effkv_per_canvas=eff["effkv_per_canvas"], N_over_C=eff["N_over_C"],
                             fa4_tile64_skip=1 - k / e if e else 0., effkv_accounting="; ".join(eff["accounting"]),
                             source="Gate 2A-1 (read-only) + Gate 2A-2 Stage 0D items 388-394"))
        margin = c.NI_MARGIN["llada_lbv2_full503"]
        for g in (c.GEO90, c.GEO95):
            for ref in ("allkept_fa4", "native_dense", "em:2"):
                keys = sorted(set(tab[g]) & set(tab[ref]))
                x = [int(tab[g][k_]["correct"]) for k_ in keys]
                y = [int(tab[ref][k_]["correct"]) for k_ in keys]
                p = g21.paired_bootstrap(x, y, margin=margin if ref == "allkept_fa4" else None)
                p["mcnemar"] = g21.mcnemar_exact(x, y)
                stats.setdefault(cohort, {})[f"{g} vs {ref}"] = p
    # unified fair EffKV re-tabulation of every Gate 2A-1 cohort (SDAR unseen <= 32K, LLaDA unseen_108)
    fair = []
    for cohort, d, model in (("sdar_le32k", c.GATE2A1_SDAR, "sdar"), ("llada_long108", c.GATE2A1_LONG108, "llada")):
        for a in p21["arms"][model][cohort]:
            rs = list(_lbv2_load(d, a).values())
            if not rs:
                continue
            base, tag = c.split_arm(a)
            b = g21.result_breakdown(rs)
            eff = lbv2_effkv(a, rs, model)
            k = sum(r["accounting"]["kept_tiles"] for r in rs)
            e = sum(r["accounting"]["eligible_tiles"] for r in rs)
            fair.append(dict(cohort=cohort, model=model, arm=a, headline=tag != "match", n=b["n"],
                             accuracy=b["overall"], effkv_per_call=eff["effkv_per_call"],
                             effkv_per_canvas=eff["effkv_per_canvas"], effkv_saving=eff["effkv_saving"],
                             N_over_C=eff["N_over_C"], fa4_tile64_skip=1 - k / e if e else 0.,
                             effkv_accounting="; ".join(eff["accounting"]),
                             note="@match retired by D-062 (reported for completeness, not a headline)"
                             if tag == "match" else ""))
    for r in rows:
        if r["cohort"] == "llada_full503":
            fair.append(dict(cohort="llada_full503", model="llada", arm=r["arm"], headline=True, n=r["n"],
                             accuracy=r["overall"], effkv_per_call=r["effkv_per_call"],
                             effkv_per_canvas=r["effkv_per_canvas"], effkv_saving=1 - r["effkv_per_call"],
                             N_over_C=r["N_over_C"], fa4_tile64_skip=r["fa4_tile64_skip"],
                             effkv_accounting=r["effkv_accounting"], note=""))
    c.FINAL.mkdir(parents=True, exist_ok=True)
    write_csv(c.FINAL / "longbenchv2_fair_kv.csv", fair + [dict(r, model="llada", headline=True) for r in rows
                                                           if r["cohort"] == "llada_seen395"])
    c.write_public(c.FINAL / "longbenchv2_full503.json", dict(gate="2A-2", stage="0D_lbv2_report", utc=c.utc(),
                                                              **c.git_identity(), summaries=summ, paired=stats,
                                                              n_full503={a: len(full[a]) for a in c.LBV2_ARMS},
                                                              new_items={a: len(new[a]) for a in c.LBV2_ARMS}),
                   exist_ok=True)
    L = ["# LLaDA2.2-mini LongBench-v2: 503 / 503 completion and unified fair EffKV re-tabulation of Gate 2A-1", "",
         "Generated by `experiments/gate2a2_report.py lbv2-report`. Gate 2A-1 records "
         "(`results/gate2a1_longbenchv2_20261212/`) are read-only; the 7 previously unrun previously_examined items "
         "(cohort indices 388-394 of the frozen seeded order) were run in Gate 2A-2 Stage 0D under the frozen Gate "
         "2A-1 protocol (`stage0_lbv2_complete/`). Accuracy: official `pred.py` scorer, %. `full_503` mixes the "
         "unseen_108 cohort with 395 previously examined items and is never blended into an unseen claim.", "",
         "## LLaDA full_503 and previously_examined_395 (6 in-house arms)", "",
         "| cohort | arm | n | overall | easy | hard | short | medium | long | EffKV/call | EffKV/canvas | N/C | "
         "FA4 tile skip |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['cohort']} | `{r['arm']}` | {r['n']} | {_f(r['overall'])} | {_f(r['easy'])} | {_f(r['hard'])} | "
                 f"{_f(r['short'])} | {_f(r['medium'])} | {_f(r['long'])} | {_f(r['effkv_per_call'], 4)} | "
                 f"{_f(r['effkv_per_canvas'], 3)} | {_f(r['N_over_C'], 2)} | {_f(r['fa4_tile64_skip'], 4)} |")
    L += ["", "| cohort | comparison | n | delta pp | 95% CI | one-sided 95% LB | NI (-2.0 pp) | McNemar p |",
          "|---|---|---|---|---|---|---|---|"]
    for cohort, s in stats.items():
        for k, v in s.items():
            L.append(f"| {cohort} | {k} | {v['n']} | {_f(v['delta_pp'])} | [{_f(v['ci_lo'])}, {_f(v['ci_hi'])}] | "
                     f"{_f(v['one_sided_lb95'])} | {v.get('ni_pass', '-')} | {_f(v['mcnemar']['p'], 4)} |")
    L += ["", "## Unified fair EffKV re-tabulation of Gate 2A-1 (D-062)", "",
          "`EffKV_per_Call`: dense BF16 K + V = 1.000; `geo` charged + 0.25 x optional tiles on every refresh call "
          "(FP8 K-scan), `em` + 0.50 (BF16 K-scan), SOTAs 0.5 x K rows + 0.5 x V rows read. `EffKV_per_Canvas` = "
          "(N / C) x `EffKV_per_Call`. `@match` arms (retired by D-062) are listed last and are not headline rows.", "",
          "**Accounting caveat (Gate 2A-1 SOTAs):** Gate 2A-1 recorded only KV64-tile counts for the SOTA arms, so "
          "their EffKV here is the tile-granularity value `0.5 x touched_tiles / elig + 0.5 x pv_tiles / elig`. It is "
          "exact for BLASST and for dense calls, and nearly exact for SparseD / FlashBlock + SparseD (128-row blocks). "
          "It over-states the traffic of token- / page- / 16-row-granular selectors (MAGE, RISA, Step-dLLM); the Gate "
          "2A-2 RULER tables report their native-row EffKV exactly. In-house `refresh_opt_tiles` are reconstructed "
          "from the recorded `block_calls` (exact; checked against the recorded refresh and eligible counts).", "",
          "| cohort | arm | headline | n | acc | EffKV/call | EffKV/canvas | saving | N/C | FA4 tile skip | accounting |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(fair, key=lambda r: (r["cohort"], not r["headline"], r["effkv_per_canvas"] or 9)):
        L.append(f"| {r['cohort']} | `{r['arm']}` | {r['headline']} | {r['n']} | {_f(r['accuracy'])} | "
                 f"{_f(r['effkv_per_call'], 4)} | {_f(r['effkv_per_canvas'], 3)} | {_f(r['effkv_saving'], 4)} | "
                 f"{_f(r['N_over_C'], 2)} | {_f(r['fa4_tile64_skip'], 4)} | {r['effkv_accounting']} |")
    (c.FINAL / "longbenchv2_llada_full503_and_fair_kv.md").write_text("\n".join(L) + "\n")
    print(json.dumps({a: len(full[a]) for a in c.LBV2_ARMS}),
          json.dumps({a: round(v["overall"], 2) for a, v in summ["llada_full503"].items()}))


# ================================================================================================ timing
def e2e_summary(model):
    d = c.S4 / f"e2e_{model}"
    js = d / f"suite_{model}.json"
    if not js.exists():
        return None
    rec = c.read(js)
    rows = {}
    csvp = d / f"{model}_e2e_serving.csv"
    num = ("speedup_vs_dense", "em2b_ci_hi", "em2b_ci_lo", "ratio_vs_em2b", "step_amortized_ms", "step_ci_lo",
           "step_ci_hi", "f", "calls_per_canvas", "attn_ratio_vs_dense", "N_req", "W_req_s")
    if csvp.exists():
        for r in csv.DictReader(open(csvp)):
            rows.setdefault(r["config"], {})[r["arm"]] = {k: (float(v) if k in num and v not in ("", None) else v)
                                                          for k, v in r.items()}
    hyg = rec.get("hygiene") or {}
    pinned = hyg.get("pinned") if isinstance(hyg.get("pinned"), dict) else None
    drift = pinned.get("max_abs_rel_variation") if pinned else None
    cfgs = rec.get("configs", {})
    ok_cfgs = {k: isinstance(v, dict) and v.get("status") not in ("oom", "error") for k, v in cfgs.items()}
    return dict(status=rec.get("status"), rows=rows, configs=list(cfgs), config_ok=ok_cfgs,
                pinned_moe_max_abs_residual_drift=drift,
                hygiene_ok=(drift is not None and drift <= 0.005) if model == "llada" else True,
                native_routing_drift=(hyg.get("native") or {}).get("max_abs_rel_variation"),
                gate_final=rec.get("gate_final"), clock_locked=(rec.get("clock") or {}).get("locked"),
                rmsnorm_pin_active=bool((rec.get("rmsnorm_pin") or {}).get("active")) if model == "sdar" else None,
                parity=rec.get("parity"),
                timed_compile_capture_zero=rec.get("status") == "complete" and bool(ok_cfgs) and all(ok_cfgs.values()))


def live_summary(panel):
    found = sorted(c.S4.glob(f"live_{panel}*/live_timing_{panel}.json"))
    if not found:
        return None
    rec = c.read(found[-1])
    timed = [r for r in rec["records"] if not r["warmup"]]
    by = {}
    for r in timed:
        by.setdefault(r["arm"], {})[r["item_key"]] = r
    out = dict(source=str(found[-1].relative_to(REPO)), status=rec.get("status", "complete"),
               items_timed=len({r["item_key"] for r in timed}), lock_mhz=rec["lock_mhz"],
               clock_locked=(rec.get("clock") or {}).get("locked"), arms={})
    for a, rs in by.items():
        v = list(rs.values())
        out["arms"][a] = dict(S_median=st.median(r["S_seconds"] for r in v), W_median=st.median(r["W_seconds"] for r in v),
                              SN_ms_median=st.median(r["S_over_N_ms"] for r in v), N_mean=st.mean(r["N"] for r in v),
                              C_mean=st.mean(r["C"] for r in v), T_mean=st.mean(r["T"] for r in v),
                              prefill_median=st.median(r["prefill_seconds"] for r in v),
                              matches_audit=sum(bool(r["matches_audit"]) for r in v), n=len(v))
    for ref in ("allkept_fa4", "native_dense"):
        g, a = by.get(c.GEO95, {}), by.get(ref, {})
        keys = sorted(set(g) & set(a))
        if keys:
            out[f"geo95_vs_{ref}_SN_ratio_median"] = st.median(g[k]["S_over_N_ms"] / a[k]["S_over_N_ms"] for k in keys)
            out[f"geo95_vs_{ref}_W_ratio_median"] = st.median(g[k]["W_seconds"] / a[k]["W_seconds"] for k in keys)
    out["timed_compile_capture_zero"] = all(not any(r["timed_compile_capture"].values()) for r in timed)
    out["rmsnorm_pin_active"] = bool((rec.get("rmsnorm_pin") or {}).get("active")) if rec["model"] == "sdar" else None
    return out


C4_CELLS = (("sdar", "1x32768"), ("sdar", "4x32768"), ("sdar", "8x32768"), ("llada", "4x32768"), ("llada", "8x32768"),
            ("llada", "1x131072"), ("llada", "4x131072"))


# ================================================================================================ closeout
def smi_state():
    q = subprocess.run(["nvidia-smi", "-i", c.GPU_UUID, "--query-gpu=compute_mode,memory.used,clocks.sm,clocks.max.sm,"
                        "clocks.applications.graphics,ecc.errors.uncorrected.volatile.total,utilization.gpu",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=60).stdout.strip()
    apps = subprocess.run(["nvidia-smi", "-i", c.GPU_UUID, "--query-compute-apps=pid", "--format=csv,noheader"],
                          capture_output=True, text=True, timeout=60).stdout.split()
    f = [x.strip() for x in q.split(",")]
    return dict(compute_mode=f[0], memory_used_mib=int(f[1]), clocks_sm_mhz=int(f[2]), clocks_max_sm_mhz=int(f[3]),
                clocks_applications_graphics_mhz=f[4], ecc_uncorrected_volatile=int(f[5]), utilization_pct=int(f[6]),
                compute_apps=len(apps), utc=c.utc())


def cmd_clock_reset(args):
    import time
    r = subprocess.run(["sudo", "-n", "nvidia-smi", "-i", c.GPU_UUID, "-rgc"], capture_output=True, text=True,
                       timeout=60)
    samples = []
    for _ in range(20):
        q = subprocess.run(["nvidia-smi", "-i", c.GPU_UUID, "--query-gpu=clocks.sm", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=60).stdout.strip()
        samples.append(int(q))
        time.sleep(0.5)
    s = smi_state()
    unlocked = not all(x == c.LOCK_MHZ for x in samples) and all(345 <= x <= 1980 for x in samples)
    rec = dict(gate="2A-2", stage="5_clock_reset", command="sudo -n nvidia-smi -i <uuid> -rgc", returncode=r.returncode,
               stdout=r.stdout.strip()[-300:], state=s, lease_hours=c.lease_hours(), expected_range_mhz=[345, 1980],
               locked_mhz_during_timing=c.LOCK_MHZ, idle_sm_mhz_samples_10s=samples,
               passed=r.returncode == 0 and s["clocks_max_sm_mhz"] == 1980 and unlocked)
    c.write_public(c.FINAL / "clock_reset.json", rec, exist_ok=True)
    print(json.dumps(rec, indent=1))


def cmd_release_verify(args):
    from datetime import datetime
    lease = c.LEASE
    rel = lease / "released.json"
    s = smi_state()
    started = c.read(lease / "lease.json")["started_utc"]
    released = c.read(rel) if rel.exists() else None
    hours = None
    if released and released.get("utc"):
        hours = (datetime.fromisoformat(released["utc"]) - datetime.fromisoformat(started)).total_seconds() / 3600
        if released.get("elapsed_seconds") is not None:
            hours = max(hours, released["elapsed_seconds"] / 3600)
    rec = dict(gate="2A-2", stage="5_release_verification", lease_started_utc=started, released=released is not None,
               released_receipt={k: v for k, v in (released or {}).items() if k in ("utc", "status", "elapsed_seconds",
                                                                                    "restored_compute_mode")},
               lease_hours_at_release=hours, gpu_seconds=hours * 3600 if hours is not None else None, state=s,
               passed=bool(released) and released.get("status") == "released" and
               released.get("restored_compute_mode") == "DEFAULT" and s["compute_mode"] == "Default" and
               s["memory_used_mib"] == 0 and s["compute_apps"] == 0 and s["ecc_uncorrected_volatile"] == 0 and
               hours is not None and hours < c.HARD_CAP_HOURS)
    c.write_public(c.FINAL / "gpu_release_verification.json", rec, exist_ok=True)
    print(json.dumps(rec, indent=1))


def evaluate(protocol, stats, summaries, timing, e2e):
    """Mechanical C2-C4 (protocol ``criteria_operationalization``)."""
    out = {}

    def complete(panel, arms, n):
        sm = summaries.get(panel, {})
        return {a: bool(sm.get(a)) and sm[a]["n"] == n for a in arms}

    def ni(panel):
        s = stats.get(panel, {})
        return {g: bool(s.get(f"{g} vs allkept_fa4") and s[f"{g} vs allkept_fa4"]["ni_pass"]) for g in (c.GEO90, c.GEO95)}

    for key, panel in (("C2", "sdar_ruler32k"), ("C3_32k", "llada_ruler32k")):
        comp = complete(panel, c.ARMS, 130)
        nis = ni(panel)
        par = (stats.get(panel) or {}).get("pareto_geo95") or {}
        r = dict(panel=panel, complete=all(comp.values()), incomplete_arms={a: (summaries.get(panel, {}).get(a) or {})
                                                                           .get("n", 0) for a, v in comp.items() if not v},
                 ni_pass=nis, ni_lb={g: (stats.get(panel, {}).get(f"{g} vs allkept_fa4") or {}).get("one_sided_lb95")
                                     for g in (c.GEO90, c.GEO95)},
                 geo95_pareto_undominated=bool(par.get("undominated")), pareto_dominators=par.get("dominators"))
        r["status"] = "PASS" if r["complete"] and any(nis.values()) and r["geo95_pareto_undominated"] else "FAIL"
        out[key] = r
    p = "llada_ruler128k"
    sm = summaries.get(p, {})
    comp = complete(p, c.TIER1 + c.TIER2 + c.TIER3, 65)
    comp4 = complete(p, c.TIER4, 65)
    ak = sm.get("allkept_fa4")
    geo_ok = {}
    for g in (c.GEO90, c.GEO95):
        d = (stats.get(p, {}).get(f"{g} vs allkept_fa4") or {}).get("delta_pp")
        nc_ok = bool(sm.get(g) and ak and sm[g]["N_over_C"] <= c.NC_COLLAPSE_RATIO * ak["N_over_C"])
        geo_ok[g] = dict(delta_pp=d, nc_ratio=(sm[g]["N_over_C"] / ak["N_over_C"]) if sm.get(g) and ak else None,
                         ok=bool(d is not None and d >= -3.0 and nc_ok))
    r128 = dict(panel=p, complete_tier123=all(comp.values()), complete_tier4=all(comp4.values()),
                incomplete_arms={a: (sm.get(a) or {}).get("n", 0) for a, v in {**comp, **comp4}.items() if not v},
                geo=geo_ok)
    r128["status"] = "PASS" if r128["complete_tier123"] and any(v["ok"] for v in geo_ok.values()) else "FAIL"
    out["C3_128k"] = r128
    out["C3"] = dict(ruler32k=out["C3_32k"], ruler128k=r128,
                     status="PASS" if out["C3_32k"]["status"] == "PASS" and r128["status"] == "PASS" else "FAIL")
    cells = {}
    for m, cfg in C4_CELLS:
        r = ((e2e.get(m) or {}).get("rows") or {}).get(cfg, {}).get("primal@95")
        cells[f"{m} {cfg}"] = dict(speedup_vs_dense=r and r.get("speedup_vs_dense"),
                                   ratio_vs_em2b=r and r.get("ratio_vs_em2b"), em2b_ci_hi=r and r.get("em2b_ci_hi"),
                                   ok=bool(r and r["speedup_vs_dense"] > 1.0 and r["em2b_ci_hi"] < 1.0))
    caps = {f"e2e_{m}": (e2e.get(m) or {}).get("timed_compile_capture_zero") for m in c.MODELS}
    caps.update({f"live_{p_}": (timing.get(p_) or {}).get("timed_compile_capture_zero") for p_ in c.PANELS})
    hyg = (e2e.get("llada") or {}).get("hygiene_ok")
    pin = bool((e2e.get("sdar") or {}).get("rmsnorm_pin_active")) and bool(
        (timing.get("sdar_ruler32k") or {}).get("rmsnorm_pin_active"))
    c4 = dict(cells=cells, zero_timed_captures=caps, llada_pinned_moe_drift_ok=hyg,
              llada_pinned_moe_drift=(e2e.get("llada") or {}).get("pinned_moe_max_abs_residual_drift"),
              sdar_rmsnorm_pin_active=pin,
              live_B1_reported={p_: {k: v for k, v in (timing.get(p_) or {}).items() if "ratio" in k}
                                for p_ in c.PANELS})
    c4["status"] = "PASS" if all(v["ok"] for v in cells.values()) and hyg and pin and all(
        v is True for v in caps.values()) else "FAIL"
    out["C4"] = c4
    return out


def cmd_closeout(args):
    protocol = c.read(c.PROTOCOL)
    stats = c.read(c.FINAL / "paired_stats.json")["panels"]
    summaries = c.read(c.FINAL / "cohort_summaries.json")["summaries"]
    timing = {p: live_summary(p) for p in c.PANELS}
    e2e = {m: e2e_summary(m) for m in c.MODELS}
    rows = []
    for p, t in timing.items():
        if t:
            for a, v in t["arms"].items():
                rows.append(dict(panel=p, level="live_B1_generation", config="B=1 real unseen RULER (14 timed items)",
                                 arm=a, S_median_s=v["S_median"], W_median_s=v["W_median"],
                                 SN_median_ms=v["SN_ms_median"], prefill_median_s=v["prefill_median"], N_mean=v["N_mean"],
                                 C_mean=v["C_mean"], T_mean=v["T_mean"],
                                 matches_audit_outputs=f"{v['matches_audit']}/{v['n']}", lock_mhz=t["lock_mhz"]))
    for m, e in e2e.items():
        if e:
            for cfg, arms in e["rows"].items():
                for a, r in arms.items():
                    rows.append(dict(panel=r.get("panel"), model=m, level="cuda_graph_e2e_step", config=cfg, arm=a,
                                     step_amortized_ms=r.get("step_amortized_ms"),
                                     speedup_vs_dense=r.get("speedup_vs_dense"), step_ci_lo=r.get("step_ci_lo"),
                                     step_ci_hi=r.get("step_ci_hi"), ratio_vs_em2b=r.get("ratio_vs_em2b"),
                                     em2b_ci_lo=r.get("em2b_ci_lo"), em2b_ci_hi=r.get("em2b_ci_hi"), f=r.get("f"),
                                     calls_per_canvas=r.get("calls_per_canvas"), map_source=r.get("map_source"),
                                     lock_mhz=c.LOCK_MHZ))
    write_csv(c.FINAL / "clean_timing_ruler.csv", rows)
    c.write_public(c.FINAL / "timing_summary.json", dict(gate="2A-2", live=timing, e2e=e2e), exist_ok=True)
    write_tables(protocol, stats, summaries, timing, e2e)
    crit = evaluate(protocol, stats, summaries, timing, e2e)
    # C1
    bindings = sorted(p for d in c.PANEL_STAGE.values() if d.exists() for p in d.glob("binding_*.json"))
    first_bind = min((c.read(p)["started_utc"] for p in bindings), default=None)
    sdar_pin = all((c.read(p).get("rmsnorm_pin") or {}).get("active") for p in bindings
                   if c.read(p).get("model") == "sdar") and any(c.read(p).get("model") == "sdar" for p in bindings)
    gput = protocol["stage0c"]["gputest"]
    lb = c.read(c.FINAL / "longbenchv2_full503.json") if (c.FINAL / "longbenchv2_full503.json").exists() else {}
    priv = c.read(c.FINAL / "privacy_scan.json") if (c.FINAL / "privacy_scan.json").exists() else {}
    clk = c.read(c.FINAL / "clock_reset.json") if (c.FINAL / "clock_reset.json").exists() else {}
    rel = c.read(c.FINAL / "gpu_release_verification.json") if (c.FINAL / "gpu_release_verification.json").exists() \
        else {}
    ro_now = c.read_only_clean()
    c1 = dict(frozen_before_first_unseen_ruler=bool(first_bind and protocol["frozen_utc"] < first_bind),
              protocol_frozen_utc=protocol["frozen_utc"], first_ruler_binding_utc=first_bind,
              disjointness_all_zero=bool(protocol["cohorts"]["disjointness"]["all_zero"]),
              unit_tests_pass=c.read(c.S0 / "unit_tests.json")["returncode"] == 0,
              sdar_rmsnorm_pin_every_binding=sdar_pin,
              gate3_kernel_parity=all(g["gate3_parity"]["lse_max_abs_diff"] == 0.0 and
                                      g["gate3_parity"]["keep_mismatched_tiles"] == 0 and
                                      g["gate3_parity"]["tokens_equal_vs_frozen_policy113"] and
                                      g["determinism"]["identical"] for g in gput.values()),
              stage4_zero_timed_captures=all(v is True for v in crit["C4"]["zero_timed_captures"].values()),
              frozen_files_unchanged=ro_now["unchanged"] and ro_now["gate2a1_tree"] == protocol["read_only"][
                  "gate2a1_tree"], privacy_zero_findings=bool(priv.get("passed")),
              clocks_reset=bool(clk.get("passed")), released_under_hard_cap=bool(rel.get("passed")),
              sealed_reserves_untouched=not any((c.GENERATED / x).exists() for x in ("ruler4k_unseen",)) and set(
                  p.name for p in c.GENERATED.iterdir()) == set(c.COHORT_SPECS),
              lbv2_llada_full503=bool(lb) and all(v == 503 for v in lb.get("n_full503", {}).values()))
    c1["status"] = "PASS" if all(v for k, v in c1.items() if k not in ("protocol_frozen_utc",
                                                                         "first_ruler_binding_utc")) else "FAIL"
    required = ["README.md", "summary.md", "summary_tables.md", "paired_stats.json", "sdar_ruler32k_unseen.csv",
                "llada_ruler32k_unseen.csv", "llada_ruler128k_unseen.csv", "per_task_breakdown.csv",
                "longbenchv2_llada_full503_and_fair_kv.md", "longbenchv2_fair_kv.csv", "clean_timing_ruler.csv",
                "exploration_log.md", "go_no_go.json", "privacy_scan.json", "clock_reset.json",
                "gpu_release_verification.json", "receipt.json", "final_complete.json"]
    present = {f: (c.FINAL / f).exists() or f in ("go_no_go.json", "final_complete.json", "receipt.json")
               for f in required}
    c5 = dict(files=present, note="go_no_go.json / receipt.json / final_complete.json are written by this step")
    c5["status"] = "PASS" if all(present.values()) else "FAIL"
    gng = dict(gate="2A-2", decision="D-062", utc=c.utc(), **c.git_identity(), mechanical=True,
               protocol=str(c.PROTOCOL.relative_to(REPO)), C1=c1, C2=crit["C2"], C3=crit["C3"], C4=crit["C4"], C5=c5,
               summary={k: v["status"] for k, v in (("C1", c1), ("C2", crit["C2"]), ("C3", crit["C3"]),
                                                     ("C4", crit["C4"]), ("C5", c5))})
    gng["overall"] = "GO" if all(v == "PASS" for v in gng["summary"].values()) else "NO-GO"
    gng["overall_rule"] = "GO iff C1-C5 all PASS (mechanical; clean negatives beat forced positives)"
    c.write_public(c.FINAL / "go_no_go.json", gng, exist_ok=True)
    lease = c.read(c.LEASE / "lease.json")
    files = sorted(str(p.relative_to(c.FINAL)) for p in c.FINAL.rglob("*") if p.is_file())
    receipt = dict(gate="2A-2", decision="D-062", utc=c.utc(), **c.git_identity(),
                   protocol_frozen_utc=protocol["frozen_utc"], protocol_git_commit=protocol["git_commit"],
                   lease=dict(started_utc=lease["started_utc"], gpu_uuid=c.GPU_UUID,
                              hours_at_release=rel.get("lease_hours_at_release"), gpu_seconds=rel.get("gpu_seconds")),
                   stages={p: sorted(str(q.relative_to(REPO)) for q in d.glob("*/final_complete.json"))
                           for p, d in list(c.PANEL_STAGE.items()) + [("lbv2_stage0d", S0D_RUN)] if d.exists()},
                   partial_arms={p: sorted(q.parent.name for q in d.glob("*/partial.json"))
                                 for p, d in c.PANEL_STAGE.items() if d.exists()},
                   go_no_go=gng["summary"], files=files, read_only=c.read_only_clean(), sealed=protocol.get("sealed"))
    c.write_public(c.FINAL / "receipt.json", receipt, exist_ok=True)
    c.write_public(c.FINAL / "final_complete.json", dict(gate="2A-2", decision="D-062", status="complete", utc=c.utc(),
                                                         **c.git_identity(), go_no_go=gng["summary"],
                                                         overall=gng["overall"],
                                                         receipt="receipt.json"), exist_ok=True)
    print(json.dumps(gng["summary"]))


def _f(x, d=2):
    if x is None:
        return "-"
    if isinstance(x, float):
        return "nan" if math.isnan(x) else f"{x:.{d}f}"
    return str(x)


def write_tables(protocol, stats, summaries, timing, e2e):
    L = ["# Gate 2A-2 (D-062) summary tables", "",
         "Generated by `experiments/gate2a2_report.py closeout` from `cohort_summaries.json`, `paired_stats.json` and "
         "`timing_summary.json`. Accuracy: official RULER scorer (equal-task average, %). EffKV: unified effective KV "
         "traffic (dense BF16 K + V = 1.000; geo + 0.25 x optional tiles per refresh call, em + 0.50, SOTAs 0.5 K rows "
         "+ 0.5 V rows at native granularity); EffKV/canvas = (N / C) x EffKV/call. `FA4 tile skip` is the KV64-tile "
         "skip of the consumer; `native V-row skip` the method's own V-row skip. S/N is from the instrumented audit "
         "pass (not clean timing).", ""]
    titles = {"sdar_ruler32k": "SDAR-8B-Chat-b32, unseen RULER 32K (n = 130, primary)",
              "llada_ruler32k": "LLaDA2.2-mini, unseen RULER 32K (n = 130, primary)",
              "llada_ruler128k": "LLaDA2.2-mini, unseen RULER 128K (n = 65, secondary)"}
    for panel, title in titles.items():
        sm = summaries.get(panel)
        if not sm:
            continue
        L += [f"## {title}", "", "| tier | arm | n | acc | EffKV/call | EffKV/canvas | saving | native V-row skip | "
              "FA4 tile skip | dense-call frac | N | N/C | T | S/N ms (audit) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for a in c.ARMS:
            v = sm.get(a)
            if v:
                tier = next(t for t, x in c.TIERS.items() if a in x)
                L.append(f"| {tier} | `{a}` | {v['n']} | {_f(v['score'])} | {_f(v['effkv_per_call'], 4)} | "
                         f"{_f(v['effkv_per_canvas'], 3)} | {_f(v['effkv_saving'], 4)} | {_f(v['native_v_row_skip'], 4)} "
                         f"| {_f(v['fa4_tile64_skip'], 4)} | {_f(v['dense_layer_call_frac'], 3)} | {_f(v['N'], 1)} | "
                         f"{_f(v['N_over_C'], 2)} | {_f(v['T'], 1)} | {_f(v['S_over_N_ms'], 1)} |")
        s = stats.get(panel, {})
        pairs = [(k, v) for k, v in s.items() if " vs " in k and isinstance(v, dict) and "delta_pp" in v]
        if pairs:
            L += ["", "| comparison | n | delta pp | 95% CI | one-sided 95% LB | NI | p (two-sided) | Holm p |",
                  "|---|---|---|---|---|---|---|---|"]
            for k, v in pairs:
                hp = v.get("holm_p", v.get("holm_p_secondary"))
                L.append(f"| {k} | {v['n']} | {_f(v['delta_pp'])} | [{_f(v['ci_lo'])}, {_f(v['ci_hi'])}] | "
                         f"{_f(v['one_sided_lb95'])} | {v.get('ni_pass', '-')} | {_f(v['p_two_sided'], 4)} | "
                         f"{_f(hp, 4)} ({v.get('holm_family', v.get('holm_secondary_family', '-'))}) |")
        for g in (c.GEO90, c.GEO95):
            every = s.get(f"{g}_vs_every_sota") or {}
            if every:
                L += ["", f"| {g} vs SOTA | n | delta pp | 95% CI | p (two-sided) |", "|---|---|---|---|---|"]
                for k, v in every.items():
                    L.append(f"| {k} | {v['n']} | {_f(v['delta_pp'])} | [{_f(v['ci_lo'])}, {_f(v['ci_hi'])}] | "
                             f"{_f(v['p_two_sided'], 4)} |")
        for key in ("pareto_geo95", "pareto_geo90"):
            par = s.get(key)
            if par:
                L.append(f"\nPareto ({key}): undominated = **{par['undominated']}**; dominators = "
                         f"{par['dominators'] or 'none'}; missing competitors = {par['missing'] or 'none'}.")
        L.append("")
    L += ["## Per-task accuracy (%)", ""]
    for panel in titles:
        sm = summaries.get(panel)
        if not sm:
            continue
        L += [f"### {panel}", "", "| arm | " + " | ".join(c.TASKS) + " |", "|---|" + "---|" * len(c.TASKS)]
        for a in c.ARMS:
            v = sm.get(a)
            if v:
                L.append(f"| `{a}` | " + " | ".join(_f(v["per_task"].get(t), 1) for t in c.TASKS) + " |")
        L.append("")
    L += ["## Clean timing, live B = 1 (locked 1755 MHz, audit off, 2 warm-up + 14 timed items)", "",
          "| panel | arm | S median s | W median s | S/N median ms | prefill median s | N | N/C | T | outputs = audit |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for p, t in timing.items():
        if not t:
            continue
        for a, v in t["arms"].items():
            L.append(f"| {p} | `{a}` | {_f(v['S_median'])} | {_f(v['W_median'])} | {_f(v['SN_ms_median'], 1)} | "
                     f"{_f(v['prefill_median'])} | {_f(v['N_mean'], 1)} | {_f(v['N_mean'] / max(v['C_mean'], 1e-9))} | "
                     f"{_f(v['T_mean'], 1)} | {v['matches_audit']}/{v['n']} |")
        L.append(f"| {p} | geo@95 / allkept_fa4 S/N, W (median paired ratios) | "
                 f"{_f(t.get('geo95_vs_allkept_fa4_SN_ratio_median'), 3)} | {_f(t.get('geo95_vs_allkept_fa4_W_ratio_median'), 3)} "
                 f"| geo@95 / native_dense S/N | {_f(t.get('geo95_vs_native_dense_SN_ratio_median'), 3)} | | | | |")
    L += ["", "## CUDA-graphed full-model E2E step (Gate 3 suite, real unseen RULER maps, measured f and N/C)", "",
          "| model | config | map source | arm | amortized step ms | speedup vs dense | 95% CI (step ratio) | ratio vs em2b | "
          "em2b CI | f | N/C |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, e in e2e.items():
        if not e:
            continue
        for cfg, arms in e["rows"].items():
            for a, r in arms.items():
                L.append(f"| {m} | {cfg} | {r.get('map_source')} | {a} | {_f(r.get('step_amortized_ms'))} | "
                         f"{_f(r.get('speedup_vs_dense'), 3)} | [{_f(r.get('step_ci_lo'), 3)}, {_f(r.get('step_ci_hi'), 3)}] "
                         f"| {_f(r.get('ratio_vs_em2b'), 3)} | [{_f(r.get('em2b_ci_lo'), 3)}, {_f(r.get('em2b_ci_hi'), 3)}] "
                         f"| {_f(r.get('f'), 4)} | {_f(r.get('calls_per_canvas'))} |")
    (c.FINAL / "summary_tables.md").write_text("\n".join(L) + "\n")


# ================================================================================================ privacy
def cmd_privacy(args):
    rec = c.scan_tree(c.STUDY)
    extra = []
    for p in (REPO / "experiments/gate2a2_common.py", REPO / "experiments/gate2a2_ruler_runner.py",
              REPO / "experiments/gate2a2_report.py", REPO / TEST_FILE):
        extra += [f for f in c.scan_file(p, str(p.relative_to(REPO))) if f["rule"] == "credential_pattern"]
    rec.update(gate="2A-2", utc=c.utc(), **c.git_identity(), code_credential_findings=extra,
               forbidden_keys=list(c.FORBIDDEN_KEYS), passed=rec["passed"] and not extra)
    c.write_public(Path(args.out), rec, exist_ok=True)
    print(json.dumps({k: rec[k] for k in ("files_scanned", "passed")}), len(rec["findings"]), "findings",
          json.dumps(rec["findings"][:5]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("unit-tests", "freeze", "lbv2-report", "report", "closeout", "clock-reset", "release-verify"):
        sub.add_parser(name)
    s = sub.add_parser("privacy")
    s.add_argument("out")
    args = ap.parse_args(argv)
    {"unit-tests": cmd_unit_tests, "freeze": cmd_freeze, "lbv2-report": cmd_lbv2_report, "report": cmd_report,
     "closeout": cmd_closeout, "clock-reset": cmd_clock_reset, "release-verify": cmd_release_verify,
     "privacy": cmd_privacy}[args.cmd](args)


if __name__ == "__main__":
    main()
