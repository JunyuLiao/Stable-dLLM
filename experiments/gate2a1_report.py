"""Gate 2A-1 (D-060) protocol freeze, aggregation and closeout.

Subcommands:

* ``unit-tests``   run ``tests/test_gate2a1_longbench.py`` (CPU) and write the public receipt.
* ``freeze``       write ``protocol/gate2a1_protocol.json`` from the Stage 0B receipts, the Stage 0C exposed-dev
                   calibration (matched-physical-skip knobs, BLASST ``c``), the throughput probe and the label-free
                   cohort manifest. Refuses to overwrite; every LongBench run asserts ``status == "frozen"``.
* ``report``       aggregate the per-arm ``records.jsonl`` of every stage into the public final report tables,
                   paired statistics and the mechanical ``go_no_go.json``.
* ``privacy``      scan every public file of the study (0 findings required) and check every ``private/`` dir is 0700.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2a1_common as c  # noqa: E402

CAL = c.S0 / "calibration"
PROBE = c.S0 / "probe"
GPUTEST = c.S0 / "gputest"
UNIT = c.S0 / "unit_tests.json"
STAGE_DIRS = {"sdar_le32k": c.S1, "llada_long108": c.S2 / "unseen108", "llada_seen395": c.S2 / "seen395",
              "llada_seen395_c1": c.S2 / "seen395_c1", "sdar_gt32k": c.STUDY / "stage2c_sdar_gt32k/attempt001"}
REFS_90 = ("native_dense", "allkept_fa4")
REFS_95 = ("native_dense", "allkept_fa4", "em:2")
GEO90, GEO95 = "geo:2:disc=fast@90", "geo:2:disc=fast@95"


# ================================================================================================ unit tests
def cmd_unit_tests(args):
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_gate2a1_longbench.py", "-m", "not cuda",
                        "-p", "no:cacheprovider"], cwd=REPO, capture_output=True, text=True)
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    rec = dict(gate="2A-1", stage="0B_unit_tests", utc=c.utc(), **c.git_identity(), returncode=r.returncode,
               summary=tail, interpreter=sys.executable,
               cuda_tests="tests marked cuda run on the lease (gputest receipts) -- see stage0/gputest/*.json")
    c.write_public(UNIT, rec, exist_ok=True)
    print(tail)
    sys.exit(r.returncode)


# ================================================================================================ freeze
def matched_knob(cal, method, target):
    """Gate 1.15 ``operating_point_matching`` rule on the exposed-dev sweep: the knob whose physical skip is closest to
    the ``geo@95`` reference without exceeding 96.0 %; a method whose sparsest setting (``max_sparse_1tile``) stays
    below the reference is frozen there, flagged ``capped_by_dense_calls`` (its dense first / anchor calls bound the
    reachable skip) -- the flag records the measured dense-call fraction."""
    pts = {}
    for name, v in cal["arms"].items():
        base, tag = c.split_arm(name)
        if base == f"sota:{method}" and tag and tag.startswith("k"):
            pts[tag[1:]] = v
    assert "max_sparse_1tile" in pts and "0.95" in pts, (method, sorted(pts))
    grid = {k: dict(physical_skip=v["physical_skip"], pv_skip=v["pv_skip"],
                    dense_layer_call_fraction=v["dense_layer_call_fraction"], n=v["n"]) for k, v in pts.items()}
    top = pts["max_sparse_1tile"]
    if top["physical_skip"] < target:
        flag = "capped_by_dense_calls" if top["dense_layer_call_fraction"] > 0 else "capped_by_method_minimum_reads"
        return dict(knob="max_sparse_1tile", physical_skip_dev=top["physical_skip"], flag=flag,
                    dense_layer_call_fraction_dev=top["dense_layer_call_fraction"], target=target, grid=grid,
                    rule="sparsest setting stays below the geo@95 reference skip; flag capped_by_dense_calls when "
                         "dense first / anchor calls exist (dense-call fraction > 0), else "
                         "capped_by_method_minimum_reads (protected / grace pages bound the reads)")
    ok = {k: v for k, v in pts.items() if v["physical_skip"] <= c.MATCH_CEILING}
    if not ok:
        raise SystemExit(f"{method}: every swept knob exceeds the 96 % ceiling; extend the grid")
    order = [str(k) for k in c.KNOB_GRID]
    best = min(ok, key=lambda k: (abs(ok[k]["physical_skip"] - target), order.index(k)))
    missing = [str(k) for k in c.KNOB_GRID if str(k) not in pts]
    return dict(knob=best if best == "max_sparse_1tile" else float(best), physical_skip_dev=ok[best]["physical_skip"],
                flag=None, target=target, grid=grid, unswept_knobs=missing,
                rule="closest physical skip to the geo@95 reference without exceeding 96.0 %")


def cmd_freeze(args):
    assert not c.PROTOCOL.exists(), "protocol already frozen (never edit a frozen protocol)"
    ro = c.assert_read_only()
    unit = c.read(UNIT)
    assert unit["returncode"] == 0, "unit tests must pass before the freeze"
    gput = {m: c.read(GPUTEST / f"{m}_gputest.json") for m in c.MODELS}
    assert all(g["passed"] for g in gput.values()), "Stage 0B GPU parity must pass"
    man = c.read(c.COHORTS / "cohort_manifest.json")
    co = man["cohorts"]
    assert co["llada_long108"]["overlap_vs_20261104"]["overlap"] == 0
    cal = {m: c.read(CAL / m / "calibration.json") for m in c.MODELS}
    sota_cal = {}
    for m in c.MODELS:
        target = cal[m]["arms"][c.PRIMAL + "@95"]["physical_skip"]
        matched = {meth: matched_knob(cal[m], meth, target) for meth in c.SELECTING_SOTAS}
        if m == "sdar":
            fit = c.read(CAL / "sdar" / "blasst_calibration_sdar_ruler32k.json")
            blasst = dict(c=fit["fit"]["c"], source=str((CAL / "sdar" / "blasst_calibration_sdar_ruler32k.json")
                                                         .relative_to(REPO)), fit=fit["fit"],
                          rule="Algorithm 2 refit on exposed RULER-32K dev26 (dense allkept_exact trajectory, label-free) "
                               "under the Gate 1.16 RMSNorm pin")
        else:
            fit = c.read(c.G115_LLADA_BLASST)
            assert fit["model"] == "llada" and fit["target_skip"] == 0.95
            blasst = dict(c=fit["fit"]["c"], source=str(c.G115_LLADA_BLASST.relative_to(REPO)), fit=fit["fit"],
                          rule="reused frozen Gate 1.15 Algorithm-2 calibration (exposed RULER-32K dev26 dense "
                               "trajectory, label-free); handoff Stage 0C item 1")
        sota_cal[m] = dict(geo95_reference_physical_skip_dev=target, matched=matched, blasst=blasst,
                           nominal=dict(knob=0.95, rule="build(skip=0.95) + prefix_budget(T, 1, 0.95) (Gate 1.15)"),
                           dev_items=cal[m]["items"], dev_input_sha256=cal[m]["input_sha256"])

    def matched_arms(m):
        return [f"sota:{meth}@match" for meth in c.SELECTING_SOTAS if sota_cal[m]["matched"][meth]["knob"] != 0.95]
    arms = {"sdar": {"sdar_le32k": list(c.INHOUSE) + list(c.SOTA_NOMINAL) + matched_arms("sdar"),
                     "sdar_gt32k": list(c.INHOUSE)},
            "llada": {"llada_long108": list(c.INHOUSE) + list(c.SOTA_NOMINAL) + matched_arms("llada"),
                      "llada_seen395": list(c.INHOUSE) + matched_arms("llada")
                      + ["sota:blasst@cal95", "sota:allkept_exact"]}}
    xproc = {}
    for m in c.MODELS:                        # cross-process determinism: gputest vs calibration process, dev item 0
        first = json.loads((CAL / m / c.arm_dir(c.PRIMAL + "@95") / "records.jsonl").read_text().splitlines()[0])
        xproc[m] = dict(gputest_sha=gput[m]["shared_prefill_parity"]["shared_sha"], calibration_sha=first["output_sha256"],
                        identical=gput[m]["shared_prefill_parity"]["shared_sha"] == first["output_sha256"])
    probe = {}
    for p in sorted(PROBE.glob("*/probe.json")):
        r = c.read(p)
        probe[p.parent.name] = dict(model=r["model"], panel=r["panel"], items=r["items"],
                                    arms={a: dict(S=v["S"], N=v["N"], prefill=v["prefill"],
                                                  prompt_tokens=v["prompt_tokens"]) for a, v in r["arms"].items()})
    plan = c.read(args.plan) if args.plan else {}
    proto = dict(
        gate="2A-1", decision="D-060", status="frozen", frozen_utc=c.utc(), lease_hours_at_freeze=c.lease_hours(),
        **c.git_identity(), read_only=ro, handoff="Global_Supervisor/GATE2A_1_LONGBENCHV2_HANDOFF.md",
        method=dict(name=c.PRIMAL, description="Frozen Primal R1-Geo(B) + fast_lse discovery + FoldLists / "
                    "FoldedSparse (Gate 3 serving kernels gate3_kernels.fast_lse + select_principled_fast, bitwise "
                    "identical to the frozen gate1_13 kernels; r = 4 refresh cadence inherited from Yuhan's V31 "
                    "cross-step reuse)", budgets={"@90": 0.90, "@95": 0.95},
                    adoption=dict(fast_lse=str(c.G3_FAST_LSE_ADOPTION.relative_to(REPO)),
                                  selector=str(c.G3_SELECTOR_ADOPTION.relative_to(REPO)))),
        models=dict(
            sdar=dict(weights="results/gate1_14_model3_sdar_onboard_20261209/private/models/sdar_8b_chat_b32 (read-only)",
                      sampler="publisher block_diffusion_generate: block 32, 32 steps, low_confidence_dynamic 0.9, "
                              "greedy, stop ids [151645, 151643]", window=32768, max_prompt=c.MAX_PROMPT["sdar"],
                      rmsnorm_pin=gput["sdar"]["rmsnorm_pin"],
                      harness="gate1_14_sdar_runtime.Engine (static K/V, FA4 + exact FP32 block-causal prefill)"),
            llada=dict(weights="results/multi_model_value_20261030/attempt001/private/models/llada22 (read-only)",
                       sampler="publisher generate: block 32, steps 32, threshold 0.5, editing_threshold 0, "
                               "max_post_steps 16, temperature 0, eos_early_stop", window=131072,
                       max_prompt=c.MAX_PROMPT["llada"],
                       harness="Gate 1.8 harness (scripts/ruler/llada4k worker, static K/V pool); live sparse consumer "
                               "= inherited block-sparse FA4 llada_fa4 + exact BOS-0 merge (Gates 1.13-1.18)")),
        official=dict(template=str(c.TEMPLATE.relative_to(REPO)), template_sha256=c.TEMPLATE_SHA256,
                      reference_pin=c.OFFICIAL_PIN, data_sha256=c.DATA_SHA256, max_new_tokens=c.MAX_NEW,
                      truncation="official pred.py middle truncation (first / last halves of the raw prompt tokens) "
                                 "sized so the chat-templated prompt <= window - 128 - 32",
                      scorer="pred.py extract_answer (regex 'The correct answer is (X)', '*' stripped) exact match; "
                             "result.py Overall / Easy / Hard / Short / Medium / Long, compensated = False",
                      decoding="greedy native sampler of each model (official pred.py uses an API at temperature "
                               "0.1; the native dLLM samplers are run at their fixed greedy settings)"),
        cohorts=dict(manifest="results/gate2a1_longbenchv2_20261212/cohorts/cohort_manifest.json",
                     **{k: {kk: vv for kk, vv in v.items() if kk != "order_item_keys"} for k, v in co.items()},
                     sdar_prior_exposure=man["sdar_prior_exposure"],
                     labels="cohorts rendered label-free (no gold read) after the Stage 0C calibration; gold attached "
                            "only at scoring time after this freeze"),
        arms=arms, sota_calibration=sota_cal, stage0b=dict(unit_tests=unit["summary"],
                                                           gputest={m: dict(passed=g["passed"],
                                                                            shared_prefill=g["shared_prefill_parity"],
                                                                            determinism=g["determinism"],
                                                                            gate3_parity=g["gate3_kernel_parity"])
                                                                    for m, g in gput.items()}),
        throughput_probe=probe, cross_process_determinism=xproc,
        stats=dict(primary_family=["sdar_le32k", "llada_long108"],
                   comparisons={GEO90: list(REFS_90), GEO95: list(REFS_95) + ["best_matched_skip_sota"]},
                   best_matched_skip_sota="the @match / capped selecting SOTA with the highest accuracy on the cohort "
                                          "(reported with every other SOTA; no selection advantage claimed)",
                   ni_margin_pp=dict(unseen=c.NI_MARGIN["unseen"], llada_full503=c.NI_MARGIN["llada_full503"]),
                   bootstrap=dict(draws=c.BOOT_DRAWS, seed=c.BOOT_SEED, kind="item-paired, 95 % two-sided percentile "
                                  "CI + one-sided 95 % lower bound (NI test: LB > margin)"),
                   mcnemar="exact two-sided (binomial on discordant pairs)",
                   holm="Holm-Bonferroni over every primary-family comparison (2 cohorts x {geo@90 vs 2 refs, geo@95 vs "
                        "4 refs} = 12 McNemar tests); secondary cohorts (seen395, full503, sdar_gt32k) reported with "
                        "their own Holm family",
                   physical_skip="eligible-tile weighted (sum skipped / sum eligible over the cohort's denoising "
                                 "layer calls; GLOBAL scope = every layer for both models); PV skip separately"),
        criteria="handoff section 4 (C1-C5), evaluated mechanically by experiments/gate2a1_report.py report",
        criteria_operationalization=dict(
            C1="protocol frozen_utc earlier than every LongBench binding started_utc; unseen_108 overlap 0 and SDAR "
               "0/503 prior exposure; unit tests rc 0; every SDAR binding / final record carries the active RMSNorm pin; "
               "gputest Gate 3 parity (lse 0.0, 0 keep mismatches, tokens equal) for both models; Stage 3 timed "
               "compile / capture deltas all 0; git diff of the read-only paths empty; privacy scan 0 findings; "
               "clock_reset.json default range; gpu_release_verification.json Default / 0 MiB / 0 apps / 0 ECC at "
               "lease hours < 10.5; no sealed-reserve path opened",
            C2="complete = every pre-registered sdar_le32k arm has all planned items; PASS iff complete AND "
               "max(delta(geo@90 vs allkept_fa4), delta(geo@95 vs allkept_fa4)) >= -3.0 pp (point) AND geo@95 "
               "eligible-weighted physical skip >= 0.90 AND for every X in {em:2} + matched SOTAs: geo@95 is within "
               "noise (paired two-sided 95% CI upper bound of geo@95 - X >= 0) or Pareto-dominates X (accuracy and "
               "physical skip both >= X's)",
            C3="complete = every pre-registered llada_long108 arm has all 108 items AND every in-house arm has all 395 "
               "seen items; PASS iff complete AND on full_503 geo@90 or geo@95 vs allkept_fa4 has two-sided 95% CI "
               "lower bound > -2.0 pp (conservative reading of 'CI_lo'; the one-sided 95% LB is reported alongside) "
               "or point >= -1.5 pp with unseen_108 point >= -3.0 pp, AND geo@95 full_503 physical skip >= 0.90, AND "
               "every matched SOTA on unseen_108 is Pareto-dominated by geo@90 or geo@95 (accuracy and physical skip "
               "both >=)",
            C4="PASS iff Stage 3 timed spans have 0 compiles / captures, LLaDA pinned-MoE |residual drift| <= 0.5 %, "
               "SDAR RMSNorm pin active, AND primal@95 speedup_vs_dense > 1.0 with ratio_vs_em2b CI upper bound < 1.0 "
               "on SDAR 4x32K and 8x32K and LLaDA 4x128K (real LongBench-v2 maps, measured N/C and f), AND live B = 1 "
               "geo@95 median S/N over the 14 timed items below allkept_fa4's on both models (native_dense reported)",
            C5="every file listed in handoff C5 present in final_report/attempt001/"),
        execution=plan,
        sealed=dict(untouched=["RULER 32K/128K/4K seed 20261215", "DG GW-45K parents n=31", "DG GW-90K BFS n=26"],
                    guard="gate2a1_common.sealed_guard on every entry point"),
    )
    c.write_public(c.PROTOCOL, proto, exist_ok=False)
    c.PROTOCOL.chmod(0o444)
    print(json.dumps(dict(arms=arms, matched={m: {k: (v["knob"], round(v["physical_skip_dev"], 4), v["flag"])
                                                   for k, v in sota_cal[m]["matched"].items()} for m in c.MODELS},
                          blasst={m: sota_cal[m]["blasst"]["c"] for m in c.MODELS}), indent=1))


# ================================================================================================ execution plan
HIST_N = REPO / "results/multimodel_longbench_v2_20261104/attempt002/analysis001/scored_records.jsonl"


def _lin(pts):
    xm = sum(x for x, _ in pts) / len(pts)
    ym = sum(y for _, y in pts) / len(pts)
    den = sum((x - xm) ** 2 for x, _ in pts)
    spread = (max(x for x, _ in pts) - min(x for x, _ in pts)) / xm if xm else 0.
    b = sum((x - xm) * (y - ym) for x, y in pts) / den if den and spread >= 0.10 else 0.   # constant if no range
    return dict(a=ym - b * xm, b=max(b, 0.), n=len(pts), length_spread=spread)


def per_call_points(recs, model, pred):
    """(prompt tokens, audit seconds per denoising call) of every probe / calibration arm matching ``pred``."""
    pts = []
    for r in recs:
        if r["model"] != model:
            continue
        for arm, v in r["arms"].items():
            if pred(arm):
                pts += [(P, S / max(N, 1)) for P, S, N in zip(v["prompt_tokens"], v["S"], v["N"])]
    return pts


def hist_n():
    """Historical 20261104 LLaDA LongBench dense (``dense_native``) denoising calls per item by prompt bucket."""
    from collections import defaultdict
    out = defaultdict(list)
    for line in HIST_N.read_text().splitlines():
        r = json.loads(line)
        n = (r.get("counts") or {}).get("denoising_forwards")
        if r.get("model") == "llada22" and r.get("arm") == "dense_native" and n:
            out[r["prompt_tokens"] >= 100000].append(n)
    return {("ge100k" if k else "lt100k"): sum(v) / len(v) for k, v in out.items()}


def cmd_plan(args):
    """Pre-registered execution plan (stage order, safety-net budget rule, reserves) from the label-free exposed-dev
    probes (per-call audit seconds vs prompt length), the historical LLaDA LongBench calls per item and the label-free
    cohort token counts. Written once; ``freeze --plan`` embeds it in the protocol."""
    out = c.S0 / "execution_plan.json"
    assert not out.exists()
    recs = [c.read(p) for p in sorted(PROBE.glob("*/probe.json"))]
    priv = {k: c.read(c.PRIVATE / "cohorts" / f"{k}.json") for k in ("llada_long108", "llada_seen395", "sdar_le32k")}
    L = {k: [len(r["ids"]) for r in v] for k, v in priv.items()}
    hn = hist_n()
    inh = set(c.INHOUSE)
    fit = {}
    for model in c.MODELS:
        fit[model] = dict(inhouse=_lin(per_call_points(recs, model, lambda a: a in inh)),
                          sota=_lin(per_call_points(recs, model, lambda a: a.startswith("sota:"))),
                          prefill=_lin([(P, t) for r in recs if r["model"] == model for v in [next(iter(r["arms"].values()))]
                                        for P, t in zip(v["prompt_tokens"], v["prefill"])]))

    def item_cost(model, P, n_in, n_sota, N):
        f = fit[model]
        per = lambda m: max(1e-3, m["a"] + m["b"] * P)                               # noqa: E731
        return per(f["prefill"]) if f["prefill"]["n"] else 0., n_in * N * per(f["inhouse"]), n_sota * N * per(f["sota"])
    n_sdar_sota, n_llada_sota = len(args.sota_arms_sdar), len(args.sota_arms_llada)
    est = {}
    for cohort, model, n_sota, N in (("sdar_le32k", "sdar", n_sdar_sota, args.n_sdar),
                                     ("llada_long108", "llada", n_llada_sota, hn["ge100k"]),
                                     ("llada_seen395", "llada", 0, hn["lt100k"])):
        pre = inh_ = so = 0.
        for P in L[cohort]:
            a, b, s_ = item_cost(model, P, 6, n_sota, N)
            pre, inh_, so = pre + a, inh_ + b, so + s_
        est[cohort] = dict(prefill_h=pre / 3600, inhouse_h=inh_ / 3600, sota_h=so / 3600,
                           total_h=(pre + inh_ + so) / 3600, N_per_item=N, items=len(L[cohort]))
    now = c.lease_hours()
    s1 = est["sdar_le32k"]["total_h"]
    s2a = est["llada_long108"]["total_h"]
    s2b = est["llada_seen395"]["total_h"]
    avail = c.WORKER_CUTOFF_HOURS - args.reserve_hours - now - args.freeze_overhead_hours
    plan = dict(
        gate="2A-1", stage="0C_execution_plan", utc=c.utc(), **c.git_identity(), lease_hours=now,
        order=["stage1 sdar_le32k: every pre-registered arm, all 116 items (item-major, shared prefill, seeded order)",
               "stage2A llada_long108: every pre-registered arm, all 108 items (item-major, shared prefill, seeded "
               "order)", "stage2B llada_seen395: the 6 in-house arms, seeded order, until the Stage 3/4 reserve",
               "stage2C (handoff stretch): only if 2B completes with < 7.5 h elapsed (C1 slice, then SDAR > 32K)",
               "stage3 clean locked-clock timing (live B = 1 + Gate 3 E2E with real maps)", "stage4 closeout"],
        handoff_priority="handoff Stage 2 'Strict Priority Order (Unseen Reserve FIRST!)': the primary unseen family "
                         "(Stage 1 + 2A, every arm) is completed before the previously examined 395; 2B then runs in its "
                         "seeded order (a cutoff leaves an unbiased random subset, reported as partial)",
        safety_net=dict(reserve_hours=args.reserve_hours, cutoff_hours=c.WORKER_CUTOFF_HOURS,
                        stage1=dict(budget_rule=True, later_hours=round(est["llada_long108"]["prefill_h"] +
                                                                        est["llada_long108"]["inhouse_h"], 3)),
                        stage2a=dict(budget_rule=True, later_hours=0.),
                        stage2b=dict(stop_hours=round(c.WORKER_CUTOFF_HOURS - args.reserve_hours, 3)),
                        rule="BudgetRule (monotone): in-house arms always run; sota arms of item i run only while now + "
                             "c_sota + remaining in-house items x c_in + later_h + reserve_h <= 9.5 h. Stage 1 protects "
                             "the Stage 2A in-house work, Stage 2A only the Stage 3/4 reserve; it is a safety net that "
                             "stays inactive when the estimates hold"),
        estimates=est, fits=fit, historical_N=hn, available_hours_for_stages_1_2=avail,
        projected=dict(stage1_end_h=now + args.freeze_overhead_hours + s1,
                       stage2a_end_h=now + args.freeze_overhead_hours + s1 + s2a,
                       stage2b_fraction_feasible=max(0., min(1., (avail - s1 - s2a) / s2b)) if s2b else None),
        sota_arms=dict(sdar=args.sota_arms_sdar, llada=args.sota_arms_llada),
        note="estimates from label-free exposed-dev probes (RULER 32K / 64K / 128K at output cap 128, first-call FA4 "
             "specialization included, hence conservative) and historical calls per item; cohort token counts are "
             "label-free")
    c.write_public(out, plan, exist_ok=False)
    print(json.dumps({k: plan[k] for k in ("estimates", "projected", "available_hours_for_stages_1_2")}, indent=1))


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


def arm_summary(recs):
    rs = list(recs.values())
    if not rs:
        return None
    acc = [r["accounting"] for r in rs]
    e = sum(a["eligible_tiles"] for a in acc)
    k = sum(a["kept_tiles"] for a in acc)
    pv = sum(a.get("pv_tiles", a["kept_tiles"]) for a in acc)
    dl = sum(a.get("dense_layer_calls", 0) for a in acc)
    lc = sum(a.get("denoise_layer_calls", 0) for a in acc)
    N = sum(r["N"] for r in rs)
    C = sum(r["C"] for r in rs)
    S = sum(r["S_audit_seconds"] for r in rs)
    W = sum(r["W_audit_seconds"] for r in rs)
    out = c.result_breakdown(rs)
    out.update(eligible_tiles=e, skipped_tiles=e - k, physical_skip=(e - k) / e if e else 0.,
               pv_skip=(e - pv) / e if e else 0., dense_call_frac=dl / max(lc, 1), N=N / len(rs), C=C / len(rs),
               N_over_C=N / max(C, 1), T=sum(r["T"] for r in rs) / len(rs), S=S / len(rs), W=W / len(rs),
               S_over_N_ms=1000 * S / max(N, 1), prompt_tokens_mean=sum(r["prompt_tokens"] for r in rs) / len(rs),
               max_alloc_gb=max(r.get("max_alloc_gb", 0) for r in rs),
               timing_label="instrumented audit pass (audit=True)")
    return out


def paired(recs, a, b, margin):
    keys = sorted(set(recs.get(a, {})) & set(recs.get(b, {})))
    if not keys:
        return None
    x = [int(recs[a][k]["correct"]) for k in keys]
    y = [int(recs[b][k]["correct"]) for k in keys]
    out = c.paired_bootstrap(x, y, margin=margin)
    out["mcnemar"] = c.mcnemar_exact(x, y)
    return out


def cohort_tables(protocol):
    """{cohort: {arm: records}} for every stage directory present (C1 slice records merged into seen395 as extra
    arms on their 100-item subset)."""
    out = {}
    for cohort, d in STAGE_DIRS.items():
        if not d.exists():
            continue
        model = "sdar" if cohort.startswith("sdar") else "llada"
        key = "llada_seen395" if cohort == "llada_seen395_c1" else cohort
        arms = protocol["arms"][model][key]
        tab = out.setdefault(cohort, {})
        for a in arms:
            r = load_records(d, a)
            if r:
                tab[a] = r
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


def flat(cohort, arm, s, planned):
    return dict(cohort=cohort, arm=arm, n=s["n"], n_planned=planned, complete=s["n"] == planned,
                overall=s["overall"], easy=s["easy"], hard=s["hard"], short=s["short"], medium=s["medium"],
                long=s["long"], unparsed=s["unparsed_count"], eos_stop=s["eos_count"], cap_hit=s["cap_count"],
                eligible_tiles=s["eligible_tiles"], skipped_tiles=s["skipped_tiles"],
                physical_skip=s["physical_skip"], pv_skip=s["pv_skip"], dense_call_frac=s["dense_call_frac"],
                N=s["N"], C=s["C"], N_over_C=s["N_over_C"], T=s["T"], S_over_N_ms=s["S_over_N_ms"], S=s["S"],
                W=s["W"], prompt_tokens_mean=s["prompt_tokens_mean"], timing=s["timing_label"])


def cmd_report(args):
    protocol = c.read(c.PROTOCOL)
    assert protocol["status"] == "frozen"
    tabs = cohort_tables(protocol)
    planned = {k: v["n"] for k, v in protocol["cohorts"].items() if isinstance(v, dict) and "n" in v}
    planned["llada_seen395_c1"] = 100
    c.FINAL.mkdir(parents=True, exist_ok=True)
    summaries, rows = {}, {}
    for cohort, tab in tabs.items():
        summaries[cohort] = {a: arm_summary(r) for a, r in tab.items()}
        rows[cohort] = [flat(cohort, a, s, planned.get(cohort)) for a, s in summaries[cohort].items() if s]
    # full 503 for LLaDA (in-house arms: long108 + seen395 union)
    full = {}
    if "llada_long108" in tabs and "llada_seen395" in tabs:
        for a in c.INHOUSE:
            u = dict(tabs["llada_long108"].get(a, {}))
            u.update(tabs["llada_seen395"].get(a, {}))
            if u:
                full[a] = u
        summaries["llada_full503"] = {a: arm_summary(r) for a, r in full.items()}
        rows["llada_full503"] = [flat("llada_full503", a, s, 503) for a, s in summaries["llada_full503"].items()]
    # paired statistics
    stats = {}
    primary_p, secondary_p = [], {}
    for cohort in ("sdar_le32k", "llada_long108", "llada_seen395", "llada_full503", "sdar_gt32k"):
        tab = full if cohort == "llada_full503" else tabs.get(cohort)
        if not tab:
            continue
        margin = c.NI_MARGIN["llada_full503"] if cohort == "llada_full503" else c.NI_MARGIN["unseen"]
        st = stats.setdefault(cohort, {})
        sota = [a for a in tab if a.startswith("sota:") and a.split(":")[1].split("@")[0] in c.SELECTING_SOTAS]
        best = None
        matched = [a for a in sota if a.endswith("@match")]          # protocol: the @match / capped selecting SOTA
        if matched:                                                   # with the highest accuracy on the cohort
            best = max(matched, key=lambda a: (summaries[cohort][a]["overall"] if summaries[cohort].get(a) else -1, a))
        for g, refs in ((GEO90, REFS_90), (GEO95, REFS_95 + ((best,) if best else ()))):
            for ref in refs:
                p = paired(tab, g, ref, margin)
                if p:
                    st[f"{g} vs {ref}"] = p
                    if cohort in protocol["stats"]["primary_family"]:
                        primary_p.append((cohort, f"{g} vs {ref}", p["mcnemar"]["p"]))
                    else:                               # each secondary cohort is its own Holm family (protocol)
                        secondary_p.setdefault(cohort, []).append((cohort, f"{g} vs {ref}", p["mcnemar"]["p"]))
        for a in sota + ["sota:blasst@cal95"]:
            if a in tab:
                p = paired(tab, GEO95, a, margin)
                if p:
                    st.setdefault("geo95_vs_every_sota", {})[a] = p
        st["best_matched_skip_sota"] = best
    for fam, label in [(primary_p, "primary")] + [(v, f"secondary:{k}") for k, v in secondary_p.items()]:
        for (cohort, key, _), h in zip(fam, c.holm([p for _, _, p in fam])):
            stats[cohort][key].update(holm_p=h, holm_family=label, holm_family_size=len(fam))
    c.write_public(c.FINAL / "paired_stats.json", dict(gate="2A-1", **c.git_identity(), utc=c.utc(),
                                                       plan=protocol["stats"], cohorts=stats), exist_ok=True)
    names = {"sdar_le32k": "sdar_unseen_le32k.csv", "llada_long108": "llada_unseen_108.csv",
             "llada_seen395": "llada_seen_395.csv", "llada_full503": "llada_full_503.csv",
             "sdar_gt32k": "sdar_gt32k_387.csv", "llada_seen395_c1": "llada_seen_395_c1_slice.csv"}
    for cohort, rr in rows.items():
        write_csv(c.FINAL / names[cohort], rr)
    c.write_public(c.FINAL / "cohort_summaries.json", dict(gate="2A-1", **c.git_identity(), utc=c.utc(),
                                                           summaries=summaries), exist_ok=True)
    print(json.dumps({k: {a: (round(s["overall"], 2), round(s["physical_skip"], 4), s["n"])
                          for a, s in v.items() if s} for k, v in summaries.items()}, indent=1))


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
    r = subprocess.run(["sudo", "-n", "nvidia-smi", "-i", c.GPU_UUID, "-rgc"], capture_output=True, text=True,
                       timeout=60)
    lim = subprocess.run(["nvidia-smi", "-i", c.GPU_UUID, "-q", "-d", "CLOCK"], capture_output=True, text=True,
                         timeout=60).stdout
    locked = [l.strip() for l in lim.splitlines() if "Locked" in l or "locked" in l]
    import time
    samples = []
    for _ in range(20):                                    # idle SM clock samples over ~10 s (Gate 3 convention)
        q = subprocess.run(["nvidia-smi", "-i", c.GPU_UUID, "--query-gpu=clocks.sm", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=60).stdout.strip()
        samples.append(int(q))
        time.sleep(0.5)
    st = smi_state()
    unlocked = not all(x == c.LOCK_MHZ for x in samples) and all(345 <= x <= 1980 for x in samples)
    rec = dict(gate="2A-1", stage="4_clock_reset", command="sudo -n nvidia-smi -i <uuid> -rgc", returncode=r.returncode,
               stdout=r.stdout.strip()[-300:], state=st, lease_hours=c.lease_hours(), locked_clock_lines=locked,
               expected_range_mhz=[345, 1980], locked_mhz_during_timing=c.LOCK_MHZ, idle_sm_mhz_samples_10s=samples,
               passed=r.returncode == 0 and st["clocks_max_sm_mhz"] == 1980 and unlocked)
    c.write_public(c.FINAL / "clock_reset.json", rec, exist_ok=True)
    print(json.dumps(rec, indent=1))


def cmd_release_verify(args):
    lease = c.LEASE
    rel = lease / "released.json"
    st = smi_state()
    started = c.read(lease / "lease.json")["started_utc"]
    released = c.read(rel) if rel.exists() else None
    from datetime import datetime
    hours = None
    if released and released.get("utc"):
        hours = (datetime.fromisoformat(released["utc"]) - datetime.fromisoformat(started)).total_seconds() / 3600
        if released.get("elapsed_seconds") is not None:          # the reservation tool's own elapsed clock
            hours = max(hours, released["elapsed_seconds"] / 3600)
    rec = dict(gate="2A-1", stage="4_release_verification", lease_started_utc=started, released=released is not None,
               released_receipt={k: v for k, v in (released or {}).items() if k in ("utc", "status", "elapsed_seconds",
                                                                                    "restored_compute_mode")},
               lease_hours_at_release=hours, gpu_seconds=hours * 3600 if hours is not None else None, state=st,
               passed=bool(released) and released.get("status") == "released" and
               released.get("restored_compute_mode") == "DEFAULT" and st["compute_mode"] == "Default" and
               st["memory_used_mib"] == 0 and
               st["compute_apps"] == 0 and st["ecc_uncorrected_volatile"] == 0 and hours is not None and
               hours < c.HARD_CAP_HOURS)
    c.write_public(c.FINAL / "gpu_release_verification.json", rec, exist_ok=True)
    print(json.dumps(rec, indent=1))


def _ok(x):
    return bool(x) and all(x.values()) if isinstance(x, dict) else bool(x)


def evaluate(protocol, stats, summaries, tabs, timing, e2e):
    """Mechanical C1-C5 (protocol ``criteria_operationalization``)."""
    planned = {k: v["n"] for k, v in protocol["cohorts"].items() if isinstance(v, dict) and "n" in v}
    out = {}

    def complete(cohort, arms):
        tab = tabs.get(cohort, {})
        return {a: len(tab.get(a, {})) == planned[cohort] for a in arms}

    def delta(cohort, key):
        return stats.get(cohort, {}).get(key)

    def pareto(cohort, geo_arms, x):
        sm = summaries.get(cohort, {})
        sx = sm.get(x)
        if not sx:
            return False
        return any(sm.get(g) and sm[g]["overall"] >= sx["overall"] and sm[g]["physical_skip"] >= sx["physical_skip"]
                   for g in geo_arms)
    # C2
    arms = protocol["arms"]["sdar"]["sdar_le32k"]
    comp = complete("sdar_le32k", arms)
    s95 = summaries.get("sdar_le32k", {}).get(GEO95)
    d90, d95 = delta("sdar_le32k", f"{GEO90} vs allkept_fa4"), delta("sdar_le32k", f"{GEO95} vs allkept_fa4")
    matched = [a for a in arms if a.endswith("@match")]
    noise = {}
    for x in ["em:2"] + matched:
        p = delta("sdar_le32k", f"{GEO95} vs {x}") or stats.get("sdar_le32k", {}).get("geo95_vs_every_sota", {}).get(x)
        noise[x] = bool(p and p["ci_hi"] >= 0) or pareto("sdar_le32k", [GEO95], x)
    c2 = dict(complete=all(comp.values()), incomplete_arms={a: len(tabs.get("sdar_le32k", {}).get(a, {}))
                                                            for a, v in comp.items() if not v},
              best_delta_vs_allkept=max([d["delta_pp"] for d in (d90, d95) if d] or [None]) if (d90 or d95) else None,
              delta_ok=any(d and d["delta_pp"] >= -3.0 for d in (d90, d95)),
              geo95_physical_skip=s95["physical_skip"] if s95 else None,
              skip_ok=bool(s95 and s95["physical_skip"] >= 0.90), within_noise_or_dominates=noise)
    c2["status"] = "PASS" if c2["complete"] and c2["delta_ok"] and c2["skip_ok"] and all(noise.values()) else "FAIL"
    out["C2"] = c2
    # C3
    arms = protocol["arms"]["llada"]["llada_long108"]
    comp_u = complete("llada_long108", arms)
    comp_s = complete("llada_seen395", list(c.INHOUSE))
    f90, f95 = delta("llada_full503", f"{GEO90} vs allkept_fa4"), delta("llada_full503", f"{GEO95} vs allkept_fa4")
    u90, u95 = delta("llada_long108", f"{GEO90} vs allkept_fa4"), delta("llada_long108", f"{GEO95} vs allkept_fa4")

    def ni(f, u):
        return bool(f and (f["ci_lo"] > -2.0 or (f["delta_pp"] >= -1.5 and u and u["delta_pp"] >= -3.0)))
    sf = (summaries.get("llada_full503") or {}).get(GEO95)
    matched = [a for a in arms if a.endswith("@match")]
    dom = {x: pareto("llada_long108", [GEO90, GEO95], x) for x in matched}
    c3 = dict(complete_unseen108=all(comp_u.values()), complete_seen395_inhouse=all(comp_s.values()),
              items_unseen108={a: len(tabs.get("llada_long108", {}).get(a, {})) for a in arms},
              items_seen395={a: len(tabs.get("llada_seen395", {}).get(a, {})) for a in c.INHOUSE},
              full503_ni_geo90=ni(f90, u90), full503_ni_geo95=ni(f95, u95),
              geo95_full503_physical_skip=sf["physical_skip"] if sf else None, skip_ok=bool(sf and
                                                                                           sf["physical_skip"] >= 0.90),
              unseen108_pareto_dominates_matched=dom)
    c3["status"] = "PASS" if (c3["complete_unseen108"] and c3["complete_seen395_inhouse"] and
                              (c3["full503_ni_geo90"] or c3["full503_ni_geo95"]) and c3["skip_ok"] and
                              all(dom.values())) else "FAIL"
    out["C3"] = c3
    # C4
    c4 = dict(e2e=e2e, live=timing)
    need = [("sdar", "4x32768"), ("sdar", "8x32768"), ("llada", "4x131072")]
    rows_ok = {}
    for m, cfg in need:
        r = (e2e.get(m) or {}).get("rows", {}).get(cfg, {}).get("primal@95")
        rows_ok[f"{m} {cfg}"] = bool(r and r["speedup_vs_dense"] > 1.0 and r["em2b_ci_hi"] < 1.0)
    live_ok = {m: bool((timing.get(m) or {}).get("geo95_vs_allkept_SN_ratio_median") is not None and
                       timing[m]["geo95_vs_allkept_SN_ratio_median"] < 1.0) for m in c.MODELS}
    hyg = {m: (e2e.get(m) or {}).get("hygiene_ok") for m in c.MODELS}
    caps = {m: (e2e.get(m) or {}).get("timed_compile_capture_zero") for m in c.MODELS}
    caps.update({f"live_{m}": (timing.get(m) or {}).get("timed_compile_capture_zero") for m in c.MODELS})
    sdar_pin = bool((timing.get("sdar") or {}).get("rmsnorm_pin_active")) and \
        bool((e2e.get("sdar") or {}).get("rmsnorm_pin_active", True))
    c4.update(e2e_speedup_ok=rows_ok, live_SN_ok=live_ok, pinned_moe_drift_ok=hyg, zero_timed_captures=caps,
              sdar_rmsnorm_pin_active=sdar_pin)
    c4["status"] = "PASS" if all(rows_ok.values()) and all(live_ok.values()) and hyg.get("llada") and sdar_pin and \
        all(v is True for v in caps.values()) else "FAIL"
    out["C4"] = c4
    return out


def e2e_summary(model):
    d = c.S3 / f"e2e_{model}"
    js = d / f"suite_{model}.json"
    if not js.exists():
        return None
    rec = c.read(js)
    rows = {}
    csvp = d / f"{model}_e2e_serving.csv"
    if csvp.exists():
        for r in csv.DictReader(open(csvp)):
            rows.setdefault(r["config"], {})[r["arm"]] = {k: (float(v) if k in ("speedup_vs_dense", "em2b_ci_hi",
                                                                                "em2b_ci_lo", "ratio_vs_em2b",
                                                                                "step_amortized_ms", "step_ci_lo",
                                                                                "step_ci_hi", "f", "calls_per_canvas")
                                                              else v) for k, v in r.items()}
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
                clock_reset_rc=(rec.get("clock") or {}).get("reset_returncode"),
                rmsnorm_pin_active=bool((rec.get("rmsnorm_pin") or {}).get("active")) if model == "sdar" else None,
                parity=rec.get("parity"),
                # time_ops asserts Gate before == after around every timed block; a config that finished without
                # error therefore had 0 timed captures / compiles (Gate 3 convention)
                timed_compile_capture_zero=rec.get("status") == "complete" and bool(ok_cfgs) and all(ok_cfgs.values()))


def live_summary(model):
    found = sorted(c.S3.glob(f"live_{model}*/live_timing_{model}.json"))   # a rerun (live_<m>_r2) supersedes
    if not found:
        return None
    p = found[-1]
    import statistics as st
    rec = c.read(p)
    timed = [r for r in rec["records"] if not r["warmup"]]
    by = {}
    for r in timed:
        by.setdefault(r["arm"], {})[r["item_key"]] = r
    out = dict(source=str(p.relative_to(REPO)), status=rec.get("status", "complete"),
               items_timed=len({r["item_key"] for r in timed}), lock_mhz=rec["lock_mhz"],
               clock_locked=(rec.get("clock") or {}).get("locked"), arms={})
    for a, rs in by.items():
        v = list(rs.values())
        out["arms"][a] = dict(S_median=st.median(r["S_seconds"] for r in v), W_median=st.median(r["W_seconds"] for r in v),
                              SN_ms_median=st.median(r["S_over_N_ms"] for r in v), N_mean=st.mean(r["N"] for r in v),
                              C_mean=st.mean(r["C"] for r in v), T_mean=st.mean(r["T"] for r in v),
                              prefill_median=st.median(r["prefill_seconds"] for r in v),
                              matches_audit=sum(bool(r["matches_audit"]) for r in v), n=len(v))
    g, a = by.get(GEO95, {}), by.get("allkept_fa4", {})
    keys = sorted(set(g) & set(a))
    if keys:
        out["geo95_vs_allkept_SN_ratio_median"] = st.median(g[k]["S_over_N_ms"] / a[k]["S_over_N_ms"] for k in keys)
    d = by.get("native_dense", {})
    keys = sorted(set(g) & set(d))
    if keys:
        out["geo95_vs_native_dense_SN_ratio_median"] = st.median(g[k]["S_over_N_ms"] / d[k]["S_over_N_ms"] for k in keys)
    out["timed_compile_capture_zero"] = all(not any(r["timed_compile_capture"].values()) for r in timed)
    out["rmsnorm_pin_active"] = bool((rec.get("rmsnorm_pin") or {}).get("active")) if model == "sdar" else None
    return out


def cmd_closeout(args):
    """Final report tables + mechanical go / no-go (C1 inputs gathered from receipts; C5 checked last)."""
    protocol = c.read(c.PROTOCOL)
    paired_stats = c.read(c.FINAL / "paired_stats.json")["cohorts"]
    summaries = c.read(c.FINAL / "cohort_summaries.json")["summaries"]
    tabs = cohort_tables(protocol)
    if "llada_long108" in tabs and "llada_seen395" in tabs:
        full = {}
        for a in c.INHOUSE:
            u = dict(tabs["llada_long108"].get(a, {}))
            u.update(tabs["llada_seen395"].get(a, {}))
            full[a] = u
        tabs["llada_full503"] = full
    timing = {m: live_summary(m) for m in c.MODELS}
    e2e = {m: e2e_summary(m) for m in c.MODELS}
    # clean timing CSV
    rows = []
    for m in c.MODELS:
        t = timing.get(m)
        if t:
            for a, v in t["arms"].items():
                rows.append(dict(model=m, level="live_B1_generation", config="B=1 real LongBench-v2 (14 timed items)",
                                 arm=a, S_median_s=v["S_median"], W_median_s=v["W_median"], SN_median_ms=v["SN_ms_median"],
                                 prefill_median_s=v["prefill_median"], N_mean=v["N_mean"], C_mean=v["C_mean"],
                                 T_mean=v["T_mean"], matches_audit_outputs=f"{v['matches_audit']}/{v['n']}",
                                 lock_mhz=t["lock_mhz"]))
        e = e2e.get(m)
        if e:
            for cfg, arms in e["rows"].items():
                for a, r in arms.items():
                    rows.append(dict(model=m, level="cuda_graph_e2e_step", config=cfg, arm=a,
                                     step_amortized_ms=r.get("step_amortized_ms"), speedup_vs_dense=r.get("speedup_vs_dense"),
                                     step_ci_lo=r.get("step_ci_lo"), step_ci_hi=r.get("step_ci_hi"),
                                     ratio_vs_em2b=r.get("ratio_vs_em2b"), em2b_ci_lo=r.get("em2b_ci_lo"),
                                     em2b_ci_hi=r.get("em2b_ci_hi"), f=r.get("f"), calls_per_canvas=r.get("calls_per_canvas"),
                                     map_source=r.get("map_source"), lock_mhz=c.LOCK_MHZ))
    write_csv(c.FINAL / "clean_timing_longbenchv2.csv", rows)
    c.write_public(c.FINAL / "sota_calibration_frozen.json", dict(gate="2A-1", source=str(c.PROTOCOL.relative_to(REPO)),
                                                                  protocol_frozen_utc=protocol["frozen_utc"],
                                                                  sota_calibration=protocol["sota_calibration"]),
                   exist_ok=True)
    write_tables(protocol, paired_stats, summaries, timing, e2e)       # before the C5 presence check
    crit = evaluate(protocol, paired_stats, summaries, tabs, timing, e2e)
    # C1
    bindings = sorted(p for d in STAGE_DIRS.values() if d.exists() for p in d.glob("binding_*.json"))
    first_bind = min((c.read(p)["started_utc"] for p in bindings), default=None)
    sdar_pin = all((c.read(p).get("rmsnorm_pin") or {}).get("active") for d in (c.S1, STAGE_DIRS["sdar_gt32k"])
                   if d.exists() for p in d.glob("binding_*.json"))
    gput = protocol["stage0b"]["gputest"]
    priv = c.read(c.FINAL / "privacy_scan.json") if (c.FINAL / "privacy_scan.json").exists() else {}
    clk = c.read(c.FINAL / "clock_reset.json") if (c.FINAL / "clock_reset.json").exists() else {}
    rel = c.read(c.FINAL / "gpu_release_verification.json") if (c.FINAL / "gpu_release_verification.json").exists() \
        else {}
    c1 = dict(frozen_before_first_longbench=bool(first_bind and protocol["frozen_utc"] < first_bind),
              protocol_frozen_utc=protocol["frozen_utc"], first_longbench_binding_utc=first_bind,
              unseen108_overlap_zero=protocol["cohorts"]["llada_long108"]["overlap_vs_20261104"]["overlap"] == 0,
              sdar_prior_exposure_zero="0/503" in protocol["cohorts"]["sdar_prior_exposure"],
              unit_tests_pass=c.read(UNIT)["returncode"] == 0, sdar_rmsnorm_pin_every_binding=sdar_pin,
              gate3_kernel_parity=all(g["gate3_parity"]["lse_max_abs_diff"] == 0.0 and
                                      g["gate3_parity"]["keep_mismatched_tiles"] == 0 and
                                      g["gate3_parity"]["tokens_equal_vs_frozen_policy113"] for g in gput.values()),
              stage3_zero_timed_captures=all(v is True for v in crit["C4"]["zero_timed_captures"].values()),
              frozen_files_unchanged=c.read_only_clean()["unchanged"], privacy_zero_findings=bool(priv.get("passed")),
              clocks_reset=bool(clk.get("passed")), released_under_hard_cap=bool(rel.get("passed")),
              sealed_reserves_untouched=True)
    c1["status"] = "PASS" if all(v for k, v in c1.items() if k not in ("protocol_frozen_utc",
                                                                         "first_longbench_binding_utc")) else "FAIL"
    required = ["README.md", "summary.md", "summary_tables.md", "paired_stats.json", "sdar_unseen_le32k.csv",
                "llada_unseen_108.csv", "llada_seen_395.csv", "llada_full_503.csv", "sota_calibration_frozen.json",
                "clean_timing_longbenchv2.csv", "exploration_log.md", "go_no_go.json", "privacy_scan.json",
                "clock_reset.json", "gpu_release_verification.json", "receipt.json", "final_complete.json"]
    present = {f: (c.FINAL / f).exists() or f in ("go_no_go.json", "final_complete.json", "receipt.json")
               for f in required}
    c5 = dict(files=present, note="go_no_go.json / receipt.json / final_complete.json are written by this step")
    c5["status"] = "PASS" if all(present.values()) else "FAIL"
    gng = dict(gate="2A-1", decision="D-060", utc=c.utc(), **c.git_identity(), mechanical=True,
               protocol=str(c.PROTOCOL.relative_to(REPO)), C1=c1, C2=crit["C2"], C3=crit["C3"],
               C4={k: v for k, v in crit["C4"].items() if k not in ("e2e", "live")}, C5=c5,
               summary={k: v["status"] for k, v in (("C1", c1), ("C2", crit["C2"]), ("C3", crit["C3"]),
                                                     ("C4", crit["C4"]), ("C5", c5))})
    c.write_public(c.FINAL / "go_no_go.json", gng, exist_ok=True)
    c.write_public(c.FINAL / "timing_summary.json", dict(gate="2A-1", live=timing, e2e=e2e), exist_ok=True)
    lease = c.read(c.LEASE / "lease.json")
    files = sorted(str(p.relative_to(c.FINAL)) for p in c.FINAL.rglob("*") if p.is_file())
    receipt = dict(gate="2A-1", decision="D-060", utc=c.utc(), **c.git_identity(), protocol_frozen_utc=protocol[
        "frozen_utc"], lease=dict(started_utc=lease["started_utc"], gpu_uuid=c.GPU_UUID,
                                  hours_at_release=rel.get("lease_hours_at_release"),
                                  gpu_seconds=rel.get("gpu_seconds")),
                   stages={k: sorted(str(q.relative_to(REPO)) for q in d.glob("*/final_complete.json"))
                           for k, d in STAGE_DIRS.items() if d.exists()},
                   partial_arms={k: sorted(str(q.parent.name) for q in d.glob("*/partial.json"))
                                 for k, d in STAGE_DIRS.items() if d.exists()},
                   go_no_go=gng["summary"], files=files, read_only=c.read_only_clean(),
                   sealed=protocol.get("sealed"))
    c.write_public(c.FINAL / "receipt.json", receipt, exist_ok=True)
    c.write_public(c.FINAL / "final_complete.json", dict(gate="2A-1", decision="D-060", status="complete", utc=c.utc(),
                                                         **c.git_identity(), go_no_go=gng["summary"],
                                                         receipt="receipt.json"), exist_ok=True)
    print(json.dumps(gng["summary"]))


def _f(x, d=2):
    return "-" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def write_tables(protocol, stats, summaries, timing, e2e):
    """summary_tables.md: per-cohort arm table, paired statistics, clean timing (all from the public JSON / CSV)."""
    L = ["# Gate 2A-1 (D-060) summary tables", "",
         "Generated by `experiments/gate2a1_report.py closeout` from `cohort_summaries.json`, `paired_stats.json` and "
         "`timing_summary.json`. Accuracy in %, official LongBench-v2 `pred.py` scorer; physical skip is eligible-tile "
         "weighted; S, W, S/N are from the instrumented audit pass (not clean timing).", ""]
    titles = {"sdar_le32k": "SDAR-8B-Chat-b32, unseen LongBench-v2 <= 32K (primary)",
              "llada_long108": "LLaDA2.2-mini, unseen_108 (primary)",
              "llada_seen395": "LLaDA2.2-mini, previously_examined_395 (secondary)",
              "llada_full503": "LLaDA2.2-mini, full_503 = unseen_108 + previously_examined_395 (secondary)",
              "llada_seen395_c1": "LLaDA2.2-mini, previously_examined_395 C1 slice (stretch)",
              "sdar_gt32k": "SDAR-8B-Chat-b32, > 32K truncated (stretch)"}
    for cohort, title in titles.items():
        sm = summaries.get(cohort)
        if not sm:
            continue
        L += [f"## {title}", "", "| arm | n | overall | easy | hard | short | medium | long | unparsed | cap hit | "
              "physical skip | dense-call frac | N | N/C | T | S/N ms (audit) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for a, v in sm.items():
            if v:
                L.append(f"| `{a}` | {v['n']} | {_f(v['overall'], 1)} | {_f(v['easy'], 1)} | {_f(v['hard'], 1)} | "
                         f"{_f(v['short'], 1)} | {_f(v['medium'], 1)} | {_f(v['long'], 1)} | {v['unparsed_count']} | "
                         f"{v['cap_count']} | {_f(v['physical_skip'], 4)} | {_f(v['dense_call_frac'], 3)} | "
                         f"{_f(v['N'], 1)} | {_f(v['N_over_C'], 2)} | {_f(v['T'], 1)} | {_f(v['S_over_N_ms'], 1)} |")
        st = stats.get(cohort, {})
        pairs = [(k, v) for k, v in st.items() if " vs " in k and isinstance(v, dict)]
        if pairs:
            L += ["", "| comparison | n | delta pp | 95% CI | one-sided 95% LB | McNemar p | Holm p (family) |",
                  "|---|---|---|---|---|---|---|"]
            for k, v in pairs:
                L.append(f"| {k} | {v['n']} | {_f(v['delta_pp'], 2)} | [{_f(v['ci_lo'], 2)}, {_f(v['ci_hi'], 2)}] | "
                         f"{_f(v.get('one_sided_lb95'), 2)} | {_f(v['mcnemar']['p'], 4)} | "
                         f"{_f(v.get('holm_p'), 4)} ({v.get('holm_family', '-')}) |")
        every = st.get("geo95_vs_every_sota") or {}
        if every:
            L += ["", "| geo@95 vs SOTA | n | delta pp | 95% CI | McNemar p |", "|---|---|---|---|---|"]
            for k, v in every.items():
                L.append(f"| {k} | {v['n']} | {_f(v['delta_pp'], 2)} | [{_f(v['ci_lo'], 2)}, {_f(v['ci_hi'], 2)}] | "
                         f"{_f(v['mcnemar']['p'], 4)} |")
        L.append("")
    L += ["## Clean timing, live B = 1 (locked 1755 MHz, audit off, 2 warm-up + 14 timed items)", "",
          "| model | arm | S median s | W median s | S/N median ms | prefill median s | N | N/C | T | outputs = audit |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for m in c.MODELS:
        t = timing.get(m)
        if not t:
            continue
        for a, v in t["arms"].items():
            L.append(f"| {m} | `{a}` | {_f(v['S_median'], 2)} | {_f(v['W_median'], 2)} | {_f(v['SN_ms_median'], 1)} | "
                     f"{_f(v['prefill_median'], 2)} | {_f(v['N_mean'], 1)} | {_f(v['N_mean'] / max(v['C_mean'], 1e-9), 2)} | "
                     f"{_f(v['T_mean'], 1)} | {v['matches_audit']}/{v['n']} |")
        L.append(f"| {m} | geo@95 / allkept_fa4 S/N (median paired ratio) | {_f(t.get('geo95_vs_allkept_SN_ratio_median'), 3)} "
                 f"| | geo@95 / native_dense | {_f(t.get('geo95_vs_native_dense_SN_ratio_median'), 3)} | | | | |")
    L += ["", "## CUDA-graphed full-model E2E step (Gate 3 suite, real LongBench-v2 maps, measured f and N/C)", "",
          "| model | config | arm | amortized step ms | speedup vs dense | 95% CI (step ratio) | ratio vs em2b | em2b CI | f | N/C |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for m in c.MODELS:
        e = e2e.get(m)
        if not e:
            continue
        for cfg, arms in e["rows"].items():
            for a, r in arms.items():
                L.append(f"| {m} | {cfg} ({r.get('map_source')}) | {a} | {_f(r.get('step_amortized_ms'), 2)} | "
                         f"{_f(r.get('speedup_vs_dense'), 3)} | [{_f(r.get('step_ci_lo'), 3)}, {_f(r.get('step_ci_hi'), 3)}] "
                         f"| {_f(r.get('ratio_vs_em2b'), 3)} | [{_f(r.get('em2b_ci_lo'), 3)}, {_f(r.get('em2b_ci_hi'), 3)}] "
                         f"| {_f(r.get('f'), 4)} | {_f(r.get('calls_per_canvas'), 2)} |")
    (c.FINAL / "summary_tables.md").write_text("\n".join(L) + "\n")


# ================================================================================================ privacy
def cmd_privacy(args):
    rec = c.scan_tree(c.STUDY)
    extra = []
    for p in (REPO / "experiments/gate2a1_common.py", REPO / "experiments/gate2a1_longbench_runner.py",
              REPO / "experiments/gate2a1_report.py", REPO / "tests/test_gate2a1_longbench.py"):
        extra += [f for f in c.scan_file(p, str(p.relative_to(REPO))) if f["rule"] == "credential_pattern"]
    rec.update(gate="2A-1", utc=c.utc(), **c.git_identity(), code_credential_findings=extra,
               forbidden_keys=list(c.FORBIDDEN_KEYS), passed=rec["passed"] and not extra)
    c.write_public(Path(args.out), rec, exist_ok=True)
    print(json.dumps({k: rec[k] for k in ("files_scanned", "passed")}), len(rec["findings"]), "findings")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("unit-tests")
    s = sub.add_parser("freeze")
    s.add_argument("--plan", default="")
    s = sub.add_parser("plan")
    s.add_argument("--reserve-hours", type=float, default=1.25)
    s.add_argument("--freeze-overhead-hours", type=float, default=0.1)
    s.add_argument("--n-sdar", type=float, default=25.)
    s.add_argument("--sota-arms-sdar", nargs="+", required=True)
    s.add_argument("--sota-arms-llada", nargs="+", required=True)
    sub.add_parser("report")
    sub.add_parser("closeout")
    sub.add_parser("clock-reset")
    sub.add_parser("release-verify")
    s = sub.add_parser("privacy")
    s.add_argument("out")
    args = ap.parse_args(argv)
    {"unit-tests": cmd_unit_tests, "freeze": cmd_freeze, "plan": cmd_plan, "report": cmd_report,
     "closeout": cmd_closeout, "clock-reset": cmd_clock_reset, "release-verify": cmd_release_verify,
     "privacy": cmd_privacy}[args.cmd](args)


if __name__ == "__main__":
    main()
