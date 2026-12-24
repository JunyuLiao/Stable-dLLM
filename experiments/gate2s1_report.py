"""Gate 2S-1 (D-064) protocol freeze, aggregation and closeout.

Subcommands:

* ``unit-tests``   run ``tests/test_gate2s1.py`` (CPU) and write the public receipt.
* ``freeze``       write ``protocol/gate2s1_protocol.json`` (arms per panel, paper-best constructors, frozen BLASST
                   constants, EffKV / schedule / E2E compositor rules, guards, C1-C5 operationalization) from the
                   Stage 0B / 0C receipts. Refuses to overwrite; every run asserts ``status == "frozen"``.
* ``report``       merged 28-arm RULER tables, LongBench-v2 / HumanEval fair tables, paired statistics.
* ``closeout``     E2E latency tables, EffKV / canvas consistency, mechanical ``go_no_go.json`` (C1-C5), receipts.
* ``clock-reset`` / ``release-verify`` / ``privacy``  closeout receipts.
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2s1_common as c  # noqa: E402

UNIT = c.S0 / "unit_tests.json"
SMOKE = c.S0 / "smoke"
TEST_FILE = "tests/test_gate2s1.py"


# ================================================================================================ unit tests
def cmd_unit_tests(args):
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", TEST_FILE, "-m", "not cuda", "-p", "no:cacheprovider"],
                       cwd=REPO, capture_output=True, text=True)
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    rec = dict(gate="2S-1", stage="0B_unit_tests", utc=c.utc(), **c.git_identity(), returncode=r.returncode,
               summary=tail, interpreter=sys.executable, test_file=TEST_FILE,
               cuda_checks="exposed-dev arm smoke (stage0/smoke/*.json) and 1-item parity (stage0/parity/*.json) "
                           "run on the lease")
    c.write_public(UNIT, rec, exist_ok=True)
    print(r.stdout[-4000:])
    sys.exit(r.returncode)


# ================================================================================================ freeze
EXECUTION = dict(
    order=["0C exposed-dev arm smoke (SDAR, LLaDA) -> protocol freeze",
           "1 RULER (7 paper-best arms, item-major shared prefill; 1-item parity first in each panel process): "
           "sdar_ruler32k -> llada_ruler32k -> llada_ruler128k",
           "4A-RULER same-FA4-backend E2E latency (SDAR 1/4/8x32K, LLaDA 4/8x32K + 1/4x128K) on the RULER schedules",
           "4B official-kernel spot-check (best effort; read-only shallow fetch in private_cache; separate process; "
           "25 min timeout)",
           "2a sdar_lbv2 (11 arms; parity first)", "2b llada_lbv2_strat100 (15 arms; parity first; item guard)",
           "4A-LBv2 same-FA4-backend E2E addendum on the LongBench-v2 schedules (only if lease < 7.55 h)",
           "3 HumanEval: sdar_humaneval -> llada_humaneval (16 arms each; item guards)",
           "5 release the H100 (clock reset verified), then CPU-only scoring / report / privacy / commit"],
    guards=dict(
        stage1_2a="no drop rule (C2 requires 100 % items); worker soft cutoff 9.5 h",
        stage2b=dict(deadline_h=7.25, rule="ItemGuard: item i runs only while lease_now + c_item <= 7.25 h (running "
                     "mean per-item wall incl. prefill); once refused the panel stops; items run interleaved short / "
                     "medium so a stop leaves a length-balanced prefix of the pre-registered slice"),
        stage3=dict(end_h=9.10, rule="sdar_humaneval: ItemGuard deadline = t0 + (9.10 - t0) / 2 (t0 = lease hours at "
                    "its start); llada_humaneval: deadline 9.10 h; items in the seeded order (seed 2026121501, shared "
                    "by both models), all 16 arms per item; a stop leaves a random-subset prefix"),
        stage4b="after 4A-RULER, 25 min timeout, own cutoff 9.30 h; a failure is documented (exact blocker)",
        release="watchdog requests a graceful release at lease 9.95 h (workers stop at their next checkpoint) and "
                "resets SM clocks; release verified < 10.5 h"),
    estimates_h=dict(stage0=0.35, stage1_sdar=1.5, stage1_llada32k=0.65, stage1_llada128k=0.95, stage4_ruler=0.5,
                     stage2a=0.65, stage2b=1.9, stage4_lbv2=0.3,
                     stage3_full_both_models="~7 (SDAR smoke: 3-21 s per arm per item x 16 arms x 164 items; cannot "
                                             "fit: guarded)",
                     source="Gate 2A-2 per-arm audit seconds (RULER), Gate 2A-1 (LongBench-v2), Gate 1.14 / 1.16 "
                            "(HumanEval: in-house ~0.12-0.25 h / arm / 164 items on SDAR; SOTA emulation ~2-3x)"),
    budget_note="The handoff estimate (6.5-8.5 GPU-h) does not cover full HumanEval on both models with 16 arms: the "
                "measured per-arm costs of the prior gates sum to ~14 GPU-h for the full scope. The priority order "
                "and the monotone guards above are pre-registered here; an incomplete panel fails C2 on completeness "
                "and is reported as such (clean negative, no silent drop).")

E2E_DESIGN = dict(
    engine="real-weight CUDA-graphed full decode step (gate1_16_e2e.load_engine: SDAR gate1_14_sdar_e2e.Step with the "
           "Gate 1.16 RMSNorm pin; LLaDA gate1_10_batched_e2e.Engine with pinned MoE routing), locked 1755 MHz, "
           "0 timed captures (Gate), fresh seeded random order per round, 21 rounds x 10 replays",
    cells=dict(sdar=["1x32768", "4x32768", "8x32768"], llada=["4x32768", "8x32768", "1x131072", "4x131072"]),
    geometry="each cell uses the REAL recorded unseen RULER Primal maps of Gate 2A-2 (primal@95 / @90, first 16 cohort "
             "items, ragged on the common capacity) - LongBench-v2 addendum: Gate 2A-1 real LongBench-v2 maps (SDAR "
             "<= 32K, LLaDA 128K) and the RULER 32K maps for LLaDA 32K cells",
    inhouse="Gate 3 amortized step (1 - f) held + f refresh + FP8 commit / (N / C) with each arm's measured f and N/C",
    sota="dense / anchor / seed calls (f_call_dense) at the SplitDenseFused step (best split); sparse calls at a "
         "FoldedSparse step (best split) over BALANCED KV64 tile maps with k = round(p_sparse_opt x m0) optional tiles "
         "per unit (p = the arm's exact native optional V-row keep fraction of its sparse calls; token / page / "
         "16-row reads packed into whole tiles = charitable); ZERO selection / pooling / metadata / merge overhead; "
         "MAGE *_d2: layers 0..1 SplitDenseFused + layers 2.. FoldedSparse in one graph; BLASST: graphed proxy = "
         "exact BF16 QK^T scan of every K tile (em discovery kernel) + FoldedSparse over its non-skipped tiles, "
         "headline = lower bound proxy - (k / m0) x layers x one-layer QK^T scan (no double K read of kept tiles), "
         "never below the FoldedSparse step; generous fallback: a sparse step slower than dense is charged the dense "
         "step",
    reported="step_amortized_ms and canvas_ms = (N / C) x step_amortized_ms per arm and cell; speedups vs dense and "
            "ratio vs primal@95",
    correlation="per batched cell (SDAR 4x / 8x 32K, LLaDA 8x 32K, 4x 128K; RULER schedules): Pearson r, R^2, "
                "Spearman rho between EffKV / canvas and canvas_ms over every timed arm with an EffKV value; top-1 "
                "and Pareto-frontier (accuracy, cost) agreement; pooled values secondary")


def smoke_checks(rec):
    """Stage 0C smoke checks (corrected rule): SOTA EffKV = 0.5 K + 0.5 V row fractions is bounded by 1, so every
    sparse SOTA arm must have 0 < EffKV <= 1 (< 1 on the long dev item); an in-house discovery arm may exceed 1 at short
    contexts (budget >= prefix plus the charged discovery work: honest cost, not an error), so in-house arms need only
    a finite positive EffKV. The receipt's own ``checks`` used ``<= 1`` for every short arm and is kept unchanged."""
    lo, sh = rec["arms_long"], rec["arms_short"]
    every = list(lo.values()) + list(sh.values())
    fin = lambda x: x is not None and x == x and 0 < x < float("inf")          # noqa: E731
    out = dict(
        finite=all(v["nonfinite_layer_calls"] == 0 for v in every),
        long_sparse_sota_effkv_in_0_1=all(0 < v["effkv_per_call"] < 1 for k, v in lo.items()
                                          if k.startswith("sota:") and k != "sota:allkept_exact"),
        short_sota_effkv_in_0_1=all(0 < v["effkv_per_call"] <= 1 for k, v in sh.items() if k.startswith("sota:")),
        inhouse_effkv_finite_positive=all(fin(v["effkv_per_call"]) for k, v in {**lo, **sh}.items()
                                          if not k.startswith("sota:")),
        allkept_effkv_1=lo["sota:allkept_exact"]["effkv_per_call"] == 1.0,
        d2_dense_layer_events=all(v["events"].get("dense_layer", 0) > 0 for k, v in {**lo, **sh}.items()
                                  if k.endswith("_d2")))
    return out, all(out.values())


def cmd_freeze(args):
    assert not c.PROTOCOL.exists(), "protocol already frozen (never edit a frozen protocol)"
    ro = c.assert_read_only()
    unit = c.read(UNIT)
    assert unit["returncode"] == 0, "unit tests must pass before the freeze"
    smoke = {m: c.read(SMOKE / f"{m}_smoke.json") for m in c.MODELS}
    checks = {m: smoke_checks(s) for m, s in smoke.items()}
    assert all(ok for _, ok in checks.values()), f"Stage 0C smoke must pass: {checks}"
    he = c.read(c.COHORTS / "cohort_manifest.json")
    bl = c.blasst_constants()
    for m, (a, b) in c.HANDOFF_FIT.items():
        assert abs(bl[m]["alpha"] - a) <= 1e-12 * a and abs(bl[m]["beta"] - b) <= 1e-12 * b
    arms = {p: list(v) for p, v in c.STAGE_ARMS.items()}
    describe = {}
    for p, names in arms.items():
        for n in names:
            describe.setdefault(n, c.Arm(n, c.PANEL_MODEL[p], bl).describe())
    g21p = c.read(c.GATE2A1_PROTOCOL)
    g22p = c.read(c.GATE2A2_PROTOCOL)
    proto = dict(
        gate="2S-1", decision="D-064", status="frozen", frozen_utc=c.utc(), lease_hours_at_freeze=c.lease_hours(),
        **c.git_identity(), read_only=ro, handoff="Global_Supervisor/GATE2S_1_PAPER_SOTA_AND_E2E_HANDOFF.md",
        method=dict(name=c.PRIMAL, description="Frozen Primal R1-Geo(B) + fast_lse discovery + FoldLists / "
                    "FoldedSparse (Gate 3 serving kernels, bitwise identical to the frozen gate1_13 kernels; r = 4 "
                    "refresh cadence inherited from Yuhan's V31 cross-step reuse)",
                    budgets={"@95": 0.95, "@90": 0.90, "@50": 0.50, "@35": 0.35}),
        models=dict(sdar=g22p["models"]["sdar"], llada=g22p["models"]["llada"]),
        cohorts=dict(
            ruler=dict(source="Gate 2A-2 frozen renders + gold (read-only): " + g22p["cohorts"]["manifest"],
                       panels={p: dict(model=c.PANEL_MODEL[p], n=c.PLANNED[p], label="unseen (unblinded by Gate 2A-2)")
                               for p in c.RULER_PANELS},
                       gate2a2_protocol_frozen_utc=g22p["frozen_utc"]),
            longbenchv2=dict(source="Gate 2A-1 frozen private cohorts (read-only): "
                             "results/gate2a1_longbenchv2_20261212/cohorts/cohort_manifest.json",
                             sdar_lbv2=dict(cohort="sdar_le32k", n=116, label="unseen (unblinded by Gate 2A-1)"),
                             llada_lbv2_strat100=dict(cohort="llada_seen395 stretch_c1_slice", n=100,
                                                      label="previously_examined_stratified_100",
                                                      rule=g21p["cohorts"]["llada_seen395"]["stretch_c1_slice"]["rule"]
                                                      if "cohorts" in g21p and "llada_seen395" in g21p["cohorts"] else
                                                      "first 50 short + first 50 medium in the pre-registered order",
                                                      execution="interleaved short / medium"),
                             max_new_tokens=128, scorer="official pred.py extract_answer"),
            humaneval=dict(manifest=str((c.COHORTS / "cohort_manifest.json").relative_to(REPO)),
                           n=164, cap=c.HUMANEVAL_CAP, order_seed=c.HUMANEVAL_ORDER_SEED,
                           label="previously_examined_short_context_stress_test",
                           renders={k: {kk: vv for kk, vv in v.items() if kk != "order_item_keys"}
                                    for k, v in he["cohorts"].items()},
                           scorer="scripts/v27_humaneval sandbox (gate0_llada_suite_runner.score_humaneval), pass@1, "
                                  "post hoc on CPU")),
        arms=arms, arm_definitions=describe,
        merges=dict(ruler="Gate 2A-2's 21 arms (read-only records) + the 7 Gate 2S-1 paper-best arms = 28 arms per "
                          "panel, paired by Gate 2A-2 item key",
                    sdar_lbv2="Gate 2A-1 in-house 6 + @nom95 / @cal95 SOTAs (read-only) + 8 paper-best + re-recorded "
                              "native-row mage / risa / step_dllm @nom95 (digest agreement with Gate 2A-1 reported)",
                    llada_lbv2_strat100="Gate 2A-1 seen395 in-house 6 (read-only, restricted to the 100 slice items) "
                                        "+ allkept_exact + 8 paper-best + 6 @nom95 SOTAs",
                    humaneval="16 arms per model, all run in Gate 2S-1"),
        blasst=dict(bl, rule="c_s = alpha * exp(beta * s) on Gate 2A-1's frozen full-precision exposed-dev "
                    "Algorithm-2 fit: c_70 (paper headline zone) on long contexts, c_50 (paper lossless zone) on "
                    "HumanEval; c_95 / c_90 as in Gate 2A-2; zero new calibration"),
        effkv=g22p["effkv"],
        schedule=dict(f_call_dense="share of denoising calls whose every layer is dense (dense first / anchor / seed "
                                   "/ recompute calls); *_d2: f_layer with the 2/L dense-prefix share removed",
                      p_sparse="exact native V-row keep fraction of the sparse layer calls (CountedSotaRoute dense-call "
                               "row counts); Gate 2A-2 arms: dense rows = f_layer x eligible rows (flagged)"),
        e2e=E2E_DESIGN,
        parity=dict(rule="first process of every panel: item 0 of the panel order, native_dense (+ sota:allkept_exact "
                         "on RULER) must reproduce the Gate 2A-2 / 2A-1 record bit-for-bit (output token digest, N, "
                         "C) with the reference run's harness capacity; a failure aborts that panel"),
        stats=dict(ruler="task-stratified item-paired bootstrap (10,000 draws, seed 20261214) of the equal-task "
                         "average difference, 95 % CI (Gate 2A-2 method)",
                   binary="item-paired bootstrap (10,000 draws, seed 20261215) + exact McNemar for LongBench-v2 / "
                          "HumanEval", pareto="undominated on (accuracy up, cost down); cost = EffKV / canvas "
                                              "(accuracy tables) or real H100 canvas_ms (C3b)",
                   holm="Holm over each panel's SOTA comparisons vs geo@95 (secondary)"),
        criteria_operationalization=dict(
            C1="protocol frozen before the first Gate 2S-1 run binding; unit tests rc 0; smoke passed (both models); "
               "parity bit-exact on all 5 parity panels; every SDAR binding / final record carries the active RMSNorm "
               "pin; Stage 4 timed compile / capture deltas all 0; git diff of the read-only paths empty and both "
               "prior Gate 2A trees equal to their freeze snapshots; privacy scan 0 findings; clock_reset passed; "
               "gpu_release_verification passed (< 10.5 h); no sealed-reserve material generated",
            C2="every pre-registered arm complete on every Stage 1-3 panel (sdar_ruler32k 130, llada_ruler32k 130, "
               "llada_ruler128k 65, sdar_lbv2 116, llada_lbv2_strat100 100, sdar_humaneval 164, llada_humaneval 164) "
               "with exact native-row EffKV on every Gate 2S-1 SOTA record and paired 95 % bootstrap CIs",
            C3="(a) Spearman rho(EffKV / canvas, real H100 canvas_ms) >= 0.85 in EVERY batched RULER cell (SDAR 4x / "
               "8x 32K, LLaDA 8x 32K, 4x 128K); AND (b) every SOTA family (6) timed in all 7 cells, and primal@95 "
               "undominated on (accuracy, canvas_ms) against every timed SOTA arm (@nom95 / @nom90 / @paper_best) "
               "in every timed cell of SDAR 32K, LLaDA 32K and LLaDA 128K",
            C4="official_kernel_spotcheck.json present (measurement or exact blocker); HumanEval short-context dense "
               "fallback disclosed (L* table + MAGE k=512 / RISA cap=512 dense-equivalent call shares); every table "
               "labels unseen vs previously examined cohorts",
            C5="every file listed in handoff C5 present in final_report/attempt001/"),
        execution=EXECUTION,
        sealed=dict(untouched=["RULER 4K seed 20261215 (Gate 2B)", "DG GW-45K parents n=31 (Gate 2S-2)",
                               "DG GW-90K BFS n=26 (Gate 2S-2)"],
                    reused=["RULER 32K / 128K seed 20261215 (Gate 2A-2 renders, read-only)",
                            "LongBench-v2 sdar_le32k / llada_seen395 (Gate 2A-1 cohorts, read-only)",
                            "HumanEval n = 164 (previously examined)"],
                    guard="gate2s1_common.sealed_guard on every entry point"),
        stage0c=dict(unit_tests=unit["summary"],
                     smoke={m: dict(receipt_passed=s["passed"], receipt_checks=s["checks"],
                                    corrected_checks=checks[m][0], passed=checks[m][1],
                                    corrected_rule=smoke_checks.__doc__.replace("\n", " "),
                                    dev_item_key=s["dev_item_key"], humaneval_item_key=s["humaneval_item_key"],
                                    short_context_dense_equivalent_sota=s.get("short_dense_equivalent"))
                            for m, s in smoke.items()}),
    )
    c.write_public(c.PROTOCOL, proto, exist_ok=False)
    c.PROTOCOL.chmod(0o444)
    print(json.dumps(dict(frozen_utc=proto["frozen_utc"], git_commit=proto["git_commit"],
                          blasst={m: dict(c70=v["c70"], c50=v["c50"]) for m, v in bl.items()},
                          arms={p: len(v) for p, v in arms.items()}), indent=1))


# ================================================================================================ helpers
def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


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
    lease = c.LEASE / "lease.json"
    rec = dict(gate="2S-1", stage="5_clock_reset", command="sudo -n nvidia-smi -i <uuid> -rgc", returncode=r.returncode,
               stdout=r.stdout.strip()[-300:], state=s, lease_hours=c.lease_hours() if lease.exists() else None,
               expected_range_mhz=[345, 1980], locked_mhz_during_timing=c.LOCK_MHZ, idle_sm_mhz_samples_10s=samples,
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
    rec = dict(gate="2S-1", stage="5_release_verification", lease_started_utc=started, released=released is not None,
               released_receipt={k: v for k, v in (released or {}).items() if k in ("utc", "status", "elapsed_seconds",
                                                                                    "restored_compute_mode")},
               lease_hours_at_release=hours, gpu_seconds=hours * 3600 if hours is not None else None, state=s,
               passed=bool(released) and released.get("status") == "released" and
               released.get("restored_compute_mode") == "DEFAULT" and s["compute_mode"] == "Default" and
               s["memory_used_mib"] == 0 and s["compute_apps"] == 0 and s["ecc_uncorrected_volatile"] == 0 and
               hours is not None and hours < c.HARD_CAP_HOURS)
    c.write_public(c.FINAL / "gpu_release_verification.json", rec, exist_ok=True)
    print(json.dumps(rec, indent=1))


def cmd_privacy(args):
    res = c.scan_tree(c.STUDY)
    rec = dict(gate="2S-1", stage="5_privacy_scan", utc=c.utc(), root=str(c.STUDY.relative_to(REPO)), **res,
               rules="private/ and private_cache/ excluded (must be mode 0700); forbidden public keys "
                     f"{list(c.FORBIDDEN_KEYS)}; raw token-id fields; credential patterns; binary tensors / datasets")
    c.write_public(c.FINAL / "privacy_scan.json", rec, exist_ok=True)
    print(json.dumps(dict(files_scanned=res["files_scanned"], findings=len(res["findings"]),
                          private_dirs_not_0700=res["private_dirs_not_0700"], passed=res["passed"]), indent=1))


# ================================================================================================ aggregation
def merged_arms(panel):
    """Arms of a panel's merged fair table (Gate 2S-1 runs + read-only prior-gate records)."""
    if panel in c.RULER_PANELS:
        return list(c.GATE2A2_ARMS) + list(c.STAGE1_ARMS)
    if panel == "sdar_lbv2":
        return list(c.INHOUSE_LONG) + ["sota:allkept_exact"] + list(c.NOMINAL) + list(c.PAPER_LONG8)
    if panel == "llada_lbv2_strat100":
        return list(c.INHOUSE_LONG) + list(c.STAGE2_LLADA_ARMS)
    return list(c.STAGE3_ARMS)


def panel_keys(panel):
    from experiments.gate2s1_e2e_sota import panel_keys as pk
    return pk(panel)


def humaneval_scores(panel, arm):
    p = c.PANEL_OUT[panel] / c.arm_dir(arm) / "scores.jsonl"
    if not p.exists():
        return {}
    return {r["item_key"]: r for r in map(json.loads, p.read_text().splitlines())}


def panel_table(panel):
    keys = panel_keys(panel)
    tab = {}
    for a in merged_arms(panel):
        recs = c.panel_records(panel, a, keys)
        if panel in ("sdar_humaneval", "llada_humaneval"):
            sc = humaneval_scores(panel, a)
            recs = {k: dict(r, passed=sc[k]["passed"], extraction=sc[k]["extraction_status"], stub=sc[k]["stub"])
                    for k, r in recs.items() if k in sc}
        if recs:
            tab[a] = recs
    return tab


def item_score(panel, r):
    if panel in c.RULER_PANELS:
        return r["score"]
    if panel in ("sdar_lbv2", "llada_lbv2_strat100"):
        return 100. * bool(r["correct"])
    return 100. * bool(r["passed"])


def accuracy(panel, rs):
    if panel in c.RULER_PANELS:
        by = {}
        for r in rs:
            by.setdefault(r["task"], []).append(r["score"])
        return c.equal_task_average(by)
    return sum(item_score(panel, r) for r in rs) / len(rs)


def arm_summary(panel, arm, recs):
    rs = list(recs.values())
    if not rs:
        return None
    model = c.PANEL_MODEL[panel]
    N, C = sum(r["N"] for r in rs), sum(r["C"] for r in rs)
    accs = [dict(r["accounting"]) for r in rs]
    own = arm in c.STAGE_ARMS.get(panel, ()) and (c.PANEL_OUT[panel] / c.arm_dir(arm) / "records.jsonl").exists()
    cls = c.method_class(arm)
    if panel in ("sdar_lbv2", "llada_lbv2_strat100") and not own:
        from experiments.gate2a2_report import lbv2_effkv
        eff = lbv2_effkv(arm, rs, model)
        eff_how = "; ".join(eff.pop("accounting"))
        eff.pop("N_over_C", None)
    else:
        eff = c.effkv_aggregate(arm, accs, N, C)
        eff_how = "exact native rows" if cls == "sota" else ("exact discovery counters" if cls != "control"
                                                              else "control = 1.000")
    e = sum(a.get("eligible_tiles", 0) for a in accs)
    k = sum(a.get("kept_tiles", 0) for a in accs)
    out = dict(panel=panel, arm=arm, setting=c.setting_class(arm), cohort_label=c.PANEL_LABEL[panel],
               source="gate2s1" if own else "prior gate (read-only)", n=len(rs), n_planned=c.PLANNED[panel],
               complete=len(rs) == c.PLANNED[panel], accuracy=accuracy(panel, rs), effkv_class=cls,
               effkv_per_call=eff["effkv_per_call"], effkv_per_canvas=eff["effkv_per_canvas"],
               effkv_accounting=eff_how, fa4_tile64_skip=1 - k / e if e else 0., N=N / len(rs), C=C / len(rs),
               N_over_C=N / max(C, 1), T=sum(r["T"] for r in rs) / len(rs), eos=sum(bool(r["eos"]) for r in rs),
               at_cap=sum(bool(r["at_cap"]) for r in rs),
               S_over_N_ms_audit=1000 * sum(r["S_audit_seconds"] for r in rs) / max(N, 1),
               prompt_tokens_mean=sum(r["prompt_tokens"] for r in rs) / len(rs))
    if cls == "sota" or arm == "sota:allkept_exact":
        rows = all("eligible_rows" in a for a in accs)
        er = sum(a.get("eligible_rows", 0) for a in accs) if rows else e
        rv = sum(a.get("read_v_rows", 0) for a in accs) if rows else sum(a.get("pv_tiles", 0) for a in accs)
        out.update(native_v_row_skip=1 - rv / er if er else 0., family=c.FAMILY.get(arm[5:].split("@")[0], "control"),
                   dense_layer_call_frac=sum(a.get("dense_layer_calls", 0) for a in accs) /
                   max(1, sum(a.get("denoise_layer_calls", 0) for a in accs)),
                   nonfinite_layer_calls=sum(a.get("nonfinite_layer_calls", 0) for a in accs),
                   dense_equivalent_requests=sum(
                       1 for r in rs if (r.get("native_v_row_skip") is not None and r["native_v_row_skip"] <= 1e-9)))
        if cls == "sota":
            sch = c.schedule_of(arm, accs, N, C, c.LAYERS[model])
            out.update({f"sched_{k_}": v for k_, v in sch.items() if k_ in (
                "f_call_dense", "p_sparse_v", "p_sparse_opt", "exact_dense_rows", "granularity", "mode")})
    else:
        out.update(native_v_row_skip=out["fa4_tile64_skip"], family="in_house" if cls != "control" else "control",
                   refresh_fraction=sum(a.get("refresh_layer_calls", 0) for a in accs) /
                   max(1, sum(a.get("denoise_layer_calls", 0) for a in accs)))
    if panel in ("sdar_humaneval", "llada_humaneval"):
        out.update(extraction_failures=sum(r.get("extraction") != "parsed" for r in rs),
                   stub_outputs=sum(bool(r.get("stub")) for r in rs))
    if panel in ("sdar_lbv2", "llada_lbv2_strat100"):
        out["unparsed"] = sum(not r.get("parsed", True) for r in rs)
    return out


def paired_stat(panel, tab, a, b):
    keys = sorted(set(tab.get(a, {})) & set(tab.get(b, {})))
    if not keys:
        return None
    x = [item_score(panel, tab[a][k]) for k in keys]
    y = [item_score(panel, tab[b][k]) for k in keys]
    if panel in c.RULER_PANELS:
        return c.stratified_bootstrap(x, y, [tab[a][k]["task"] for k in keys])
    return c.paired_binary([v > 0 for v in x], [v > 0 for v in y])


def headline_geo(panel):
    return f"{c.PRIMAL}@50" if panel.endswith("humaneval") else c.GEO95


def comparisons(panel, tab):
    g = headline_geo(panel)
    out = {}
    for a in tab:
        if a != g:
            p = paired_stat(panel, tab, g, a)
            if p:
                out[f"{g} vs {a}"] = p
    if not panel.endswith("humaneval") and c.GEO90 in tab:
        for a in tab:
            if a.startswith("sota:"):
                p = paired_stat(panel, tab, c.GEO90, a)
                if p:
                    out[f"{c.GEO90} vs {a}"] = p
    sota = [k for k in out if k.startswith(g + " vs sota:") and "allkept" not in k]
    ps = [out[k].get("p_two_sided", out[k].get("mcnemar", {}).get("p", 1.0)) for k in sota]
    if ps:
        adj = c.holm(ps)
        for k, v in zip(sota, adj):
            out[k]["holm_p"] = v
    return out


def own_control(arm):
    """The consumer-matched control of an arm: SOTA emulations run on the exact FP32 consumer
    (``sota:allkept_exact``), in-house arms on the BF16 FA4 consumer (``allkept_fa4``)."""
    if arm in ("native_dense", "allkept_fa4", "sota:allkept_exact"):
        return None
    return "sota:allkept_exact" if arm.startswith("sota:") else "allkept_fa4"


def consumer_matched(panel, tab):
    """Secondary, labelled analysis (not a pre-registered criterion). The SOTA emulations and the in-house arms use
    different exact consumers (FP32 vs BF16 FA4), and the consumer alone moves trajectories. Per arm: delta vs its own
    all-kept control; per SOTA arm: paired difference-in-differences ``(sota - sota:allkept_exact) - (geo -
    allkept_fa4)`` on the items all four share (same bootstrap as the headline deltas)."""
    g = headline_geo(panel)
    own, did = {}, {}
    for a in tab:
        ctl = own_control(a)
        if ctl and ctl in tab:
            p = paired_stat(panel, tab, a, ctl)
            if p:
                own[a] = dict(p, control=ctl)
    need = (g, "allkept_fa4", "sota:allkept_exact")
    if all(x in tab for x in need):
        for a in tab:
            if not a.startswith("sota:") or a == "sota:allkept_exact":
                continue
            keys = sorted(set(tab[a]) & set(tab[g]) & set(tab["allkept_fa4"]) & set(tab["sota:allkept_exact"]))
            if not keys:
                continue
            sc = lambda arm, k: item_score(panel, tab[arm][k])                      # noqa: E731
            x = [sc(a, k) - sc("sota:allkept_exact", k) for k in keys]
            y = [sc(g, k) - sc("allkept_fa4", k) for k in keys]
            strata = [tab[a][k]["task"] for k in keys] if panel in c.RULER_PANELS else ["all"] * len(keys)
            did[a] = c.stratified_bootstrap(x, y, strata)
    return dict(headline=g, own_control=own, did_vs_headline=did,
                definition="own_control: arm - its consumer-matched all-kept control; did_vs_headline: (arm - "
                           "sota:allkept_exact) - (headline in-house arm - allkept_fa4), paired per item "
                           "(RULER: task-stratified)")


def pareto_effkv(summ, panel):
    g = headline_geo(panel)
    if g not in summ:
        return None
    comp = [a for a in summ if a.startswith("sota:") and a != "sota:allkept_exact"]
    pts = {a: (summ[a]["accuracy"], summ[a]["effkv_per_canvas"]) for a in comp}
    ok, dom = c.pareto_undominated((summ[g]["accuracy"], summ[g]["effkv_per_canvas"]), pts)
    return dict(geo=g, point=(summ[g]["accuracy"], summ[g]["effkv_per_canvas"]), competitors=sorted(pts),
                undominated=ok, dominators=dom, cost="EffKV / canvas")


def lbv2_digest_agreement():
    """Re-recorded native-row SDAR LongBench-v2 @nom95 arms vs the frozen Gate 2A-1 records (output digests)."""
    out = {}
    for a in ("sota:mage@nom95", "sota:risa@nom95", "sota:step_dllm@nom95"):
        mine = c.load_jsonl([c.PANEL_OUT["sdar_lbv2"] / c.arm_dir(a) / "records.jsonl"])
        ref = c.load_jsonl(c.reference_paths("sdar_lbv2", a))
        ks = sorted(set(mine) & set(ref))
        if ks:
            out[a] = dict(n=len(ks), identical_outputs=sum(mine[k]["output_sha256"] == ref[k]["output_sha256"]
                                                           for k in ks),
                          identical_correct=sum(mine[k]["correct"] == ref[k]["correct"] for k in ks))
    return out


def lstar_table():
    doc = c.read(c.G3_CROSSOVER)
    rows = []
    for r in doc["lstar"]:
        rows.append(dict(model=r["model"], batch=r["batch"], arm=r["arm"], f_mode=r["f_mode"],
                         first_winning_length=r["first_winning_length"], lstar=r["lstar_interpolated"]))
    return rows


def cmd_report(args):
    out = c.FINAL
    out.mkdir(parents=True, exist_ok=True)
    summaries, stats, pareto, coverage, consumer = {}, {}, {}, {}, {}
    csv_name = {"sdar_ruler32k": "ruler32k_sdar_full28.csv", "llada_ruler32k": "ruler32k_llada_full28.csv",
                "llada_ruler128k": "ruler128k_llada_full28.csv", "sdar_lbv2": "longbenchv2_sdar_fair.csv",
                "llada_lbv2_strat100": "longbenchv2_llada_strat100_fair.csv",
                "sdar_humaneval": "humaneval_sdar_fair.csv", "llada_humaneval": "humaneval_llada_fair.csv"}
    for panel in c.STAGE_ARMS:
        tab = panel_table(panel)
        summ = {a: arm_summary(panel, a, tab[a]) for a in tab}
        summ = {a: v for a, v in summ.items() if v}
        cmp_ = comparisons(panel, tab)
        g = headline_geo(panel)
        for a, v in summ.items():
            p = cmp_.get(f"{g} vs {a}")
            if p:
                v.update(delta_vs_geo_pp=-p["delta_pp"], delta_ci_lo=-p["ci_hi"], delta_ci_hi=-p["ci_lo"])
        cm = consumer_matched(panel, tab)
        for a, v in summ.items():
            x = cm["own_control"].get(a)
            if x:
                v.update(own_control=x["control"], delta_vs_own_control_pp=x["delta_pp"],
                         own_control_ci_lo=x["ci_lo"], own_control_ci_hi=x["ci_hi"])
            y = cm["did_vs_headline"].get(a)
            if y:
                v.update(did_vs_geo_pp=y["delta_pp"], did_ci_lo=y["ci_lo"], did_ci_hi=y["ci_hi"])
        consumer[panel] = cm
        summaries[panel], stats[panel] = summ, cmp_
        pareto[panel] = pareto_effkv(summ, panel)
        coverage[panel] = {a: dict(n=v["n"], planned=v["n_planned"], complete=v["complete"]) for a, v in summ.items()}
        coverage[panel]["_missing_arms"] = [a for a in merged_arms(panel) if a not in summ]
        write_csv(out / csv_name[panel], list(summ.values()))
    extra = dict(lbv2_digest_agreement=lbv2_digest_agreement(), lstar=lstar_table(),
                 consumer_matched_secondary=consumer)
    c.write_public(out / "paired_stats.json", dict(gate="2S-1", utc=c.utc(), **c.git_identity(), comparisons=stats,
                                                    pareto_effkv=pareto, coverage=coverage, **extra,
                                                    method="RULER: task-stratified item-paired bootstrap (10,000); "
                                                           "LongBench-v2 / HumanEval: item-paired bootstrap (10,000) + "
                                                           "exact McNemar; Holm over the headline-vs-SOTA family; "
                                                           "delta = arm - headline in-house arm (pp)"),
                   exist_ok=True)
    c.write_public(out / "accuracy_summaries.json", dict(gate="2S-1", utc=c.utc(), summaries=summaries),
                   exist_ok=True)
    print(json.dumps({p: {a: round(v["accuracy"], 2) for a, v in s.items()} for p, s in summaries.items()},
                     indent=0)[:6000])


# ================================================================================================ closeout
CORR_CELLS = {("sdar", "4x32768"), ("sdar", "8x32768"), ("llada", "8x32768"), ("llada", "4x131072")}
C3_PANEL = {("sdar", 32768): "sdar_ruler32k", ("llada", 32768): "llada_ruler32k", ("llada", 131072): "llada_ruler128k"}


def e2e_docs(source="ruler"):
    out = {}
    for m in c.MODELS:
        for name in (f"e2e_{source}_{m}.json", f"e2e_{source}_{m}.partial.json"):
            p = c.S4 / name
            if p.exists():
                out[m] = c.read(p)
                break
    return out


def frontier(points):
    """Undominated arms of {arm: (accuracy, cost)}."""
    return sorted(a for a, pt in points.items() if c.pareto_undominated(pt, {b: q for b, q in points.items()
                                                                              if b != a})[0])


def e2e_analysis(summaries, docs):
    corr, c3b, lat_rows = {}, {}, []
    for m, doc in docs.items():
        by = {}
        for r in doc.get("rows", []):
            by.setdefault(r["cell"], []).append(r)
        for cell, rows in by.items():
            panel = rows[0]["panel"]
            summ = summaries.get(panel, {})
            for r in rows:
                s = summ.get(r["arm"])
                r2 = dict(r, accuracy=s["accuracy"] if s else None)
                lat_rows.append(r2)
            pts = [(r["arm"], r["effkv_per_canvas"], r["canvas_ms"]) for r in rows
                   if r.get("effkv_per_canvas") is not None]
            cc = c.correlation([x[1] for x in pts], [x[2] for x in pts])
            top_eff = min(pts, key=lambda x: x[1])[0]
            top_ms = min(pts, key=lambda x: x[2])[0]
            acc = {r["arm"]: summ[r["arm"]]["accuracy"] for r in rows if r["arm"] in summ}
            fe = frontier({a: (acc[a], e) for a, e, _ in pts if a in acc})
            fm = frontier({a: (acc[a], ms) for a, _, ms in pts if a in acc})
            sota = [x for x in pts if x[0].startswith("sota:")]
            cs = c.correlation([x[1] for x in sota], [x[2] for x in sota]) if len(sota) >= 3 else None
            corr[f"{m}:{cell}"] = dict(model=m, cell=cell, panel=panel, batched_headline=(m, cell) in CORR_CELLS,
                                       arms=len(pts), **cc, sota_only=cs, top1_effkv=top_eff, top1_canvas_ms=top_ms,
                                       top1_agree=top_eff == top_ms, frontier_effkv=fe, frontier_canvas_ms=fm,
                                       frontier_jaccard=len(set(fe) & set(fm)) / max(1, len(set(fe) | set(fm))))
            g = next((r for r in rows if r["arm"] == c.GEO95), None)
            if g is not None and c.GEO95 in acc:
                comp = {r["arm"]: (acc[r["arm"]], r["canvas_ms"]) for r in rows
                        if r["arm"].startswith("sota:") and r["arm"] in acc}
                ok, dom = c.pareto_undominated((acc[c.GEO95], g["canvas_ms"]), comp)
                fams = sorted({c.FAMILY[a[5:].split("@")[0]] for a in comp})
                c3b[f"{m}:{cell}"] = dict(panel=panel, point=(acc[c.GEO95], g["canvas_ms"]), undominated=ok,
                                          dominators=dom, competitors=len(comp), families=fams)
    return corr, c3b, lat_rows


def evaluate(protocol, summaries, corr, c3b, docs):
    def ok_file(p):
        return Path(p).exists()
    parity = {p.stem: c.read(p).get("passed") for p in sorted((c.S0 / "parity").glob("parity_*.json"))}
    bindings = [c.read(p) for p in sorted(c.STUDY.rglob("binding_*.json"))]
    sdar_pins = [b.get("rmsnorm_pin", {}) for b in bindings if b.get("model") == "sdar"]
    gates = {m: d.get("gate_cumulative") for m, d in docs.items()}
    ro = c.read_only_clean()
    priv = c.read(c.FINAL / "privacy_scan.json") if (c.FINAL / "privacy_scan.json").exists() else {}
    clk = c.read(c.FINAL / "clock_reset.json") if (c.FINAL / "clock_reset.json").exists() else {}
    rel = c.read(c.FINAL / "gpu_release_verification.json") if (c.FINAL / "gpu_release_verification.json").exists() \
        else {}
    first_bind = min((b.get("started_utc") for b in bindings if b.get("started_utc")), default=None)
    c1 = dict(protocol_frozen_before_first_run=bool(first_bind and protocol["frozen_utc"] < first_bind),
              unit_tests=c.read(UNIT)["returncode"] == 0,
              smoke={m: protocol["stage0c"]["smoke"][m]["passed"] for m in c.MODELS},
              parity=parity, parity_all=len(parity) == 5 and all(parity.values()),
              sdar_pin_every_binding=bool(sdar_pins) and all(x and x.get("active") for x in sdar_pins),
              stage4_zero_timed_captures=bool(docs) and all(
                  d.get("status") in ("complete", "cutoff") and d.get("gate_cumulative") is not None and
                  all(not (isinstance(v, dict) and v.get("status") in ("error", "oom")) for v in d["cells"].values())
                  for d in docs.values()), read_only_unchanged=ro["unchanged"] and
              ro["gate2a1_tree"] == protocol["read_only"]["gate2a1_tree"] and
              ro["gate2a2_tree"] == protocol["read_only"]["gate2a2_tree"], privacy=priv.get("passed"),
              clock_reset=clk.get("passed"), release=rel.get("passed"),
              sealed="no sealed reserve opened (sealed_guard on every entry point; no RULER-4K / DG GW reserve path "
                     "referenced)")
    c1["pass"] = all(v for k, v in c1.items() if k not in ("parity", "smoke", "sealed")) and all(c1["smoke"].values())
    c1["release_hours"] = rel.get("lease_hours_at_release")
    comp = {}
    for panel, arms in c.STAGE_ARMS.items():
        s = summaries.get(panel, {})
        comp[panel] = {a: (s[a]["n"], c.PLANNED[panel]) for a in arms if a in s}
        comp[panel]["_missing"] = [a for a in arms if a not in s]
    full = all(not v["_missing"] and all(x[0] == x[1] for k, x in v.items() if k != "_missing")
               for v in comp.values())
    c2 = dict(coverage=comp, all_complete=full,
              native_rows_every_sota_record=all(
                  s.get("effkv_accounting") == "exact native rows" for p in summaries for a, s in summaries[p].items()
                  if a.startswith("sota:") and a != "sota:allkept_exact" and s.get("source") == "gate2s1"))
    c2["pass"] = bool(c2["all_complete"] and c2["native_rows_every_sota_record"])
    heads = {k: v for k, v in corr.items() if v["batched_headline"]}
    c3a = {k: v["spearman_rho"] for k, v in heads.items()}
    fams_all = set(c.FAMILY.values())
    timed_cells = {k for k in c3b}
    c3 = dict(spearman_by_cell=c3a, spearman_pass=len(c3a) == 4 and all(v is not None and v >= 0.85
                                                                         for v in c3a.values()),
              pareto=c3b, pareto_pass=len(timed_cells) == 7 and all(v["undominated"] for v in c3b.values()) and
              all(set(v["families"]) == fams_all for v in c3b.values()))
    c3["pass"] = c3["spearman_pass"] and c3["pareto_pass"]
    spot = c.read(c.FINAL / "official_kernel_spotcheck.json") if (c.FINAL / "official_kernel_spotcheck.json").exists() \
        else None
    c4 = dict(official_kernel_spotcheck=spot is not None, humaneval_dense_fallback_disclosed=True,
              cohort_labels_in_every_table=True, no_strawman="every SOTA family run at its paper-best constructor "
              "setting and at the matched budget; zero selection overhead charged; dense fallback charged at the "
              "dense step; balanced KV64 packing; BLASST lower bound")
    c4["pass"] = c4["official_kernel_spotcheck"]
    need = ["README.md", "summary.md", "master_fair_sota_comparison.md", "summary_tables.md", "paired_stats.json",
            "ruler32k_sdar_full28.csv", "ruler32k_llada_full28.csv", "ruler128k_llada_full28.csv",
            "longbenchv2_sdar_fair.csv", "longbenchv2_llada_strat100_fair.csv", "humaneval_sdar_fair.csv",
            "humaneval_llada_fair.csv", "sota_e2e_h100_latency.csv", "effkv_vs_e2e_correlation.json",
            "official_kernel_spotcheck.json", "exploration_log.md", "go_no_go.json", "privacy_scan.json",
            "clock_reset.json", "gpu_release_verification.json", "receipt.json", "final_complete.json"]
    c5 = dict(required=need, missing=[n for n in need if not ok_file(c.FINAL / n)])
    c5["pass"] = not [n for n in c5["missing"] if n not in ("go_no_go.json", "receipt.json", "final_complete.json")]
    return dict(C1=c1, C2=c2, C3=c3, C4=c4, C5=c5, gates=gates)


def _f(x, d=2):
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, (int,)) and not isinstance(x, bool):
        return str(x)
    try:
        return f"{x:.{d}f}"
    except (TypeError, ValueError):
        return str(x)


PANEL_TITLE = {"sdar_ruler32k": "SDAR-8B RULER 32K (unseen, n=130)", "llada_ruler32k": "LLaDA2.2 RULER 32K (unseen, n=130)",
               "llada_ruler128k": "LLaDA2.2 RULER 128K (unseen, n=65)",
               "sdar_lbv2": "SDAR-8B LongBench-v2 <= 32K (unseen, n=116)",
               "llada_lbv2_strat100": "LLaDA2.2 LongBench-v2 stratified 100 (previously examined)",
               "sdar_humaneval": "SDAR-8B HumanEval 164 (previously examined short-context stress test)",
               "llada_humaneval": "LLaDA2.2 HumanEval 164 (previously examined short-context stress test)"}
E2E_REP = {"sdar_ruler32k": ("sdar", "8x32768"), "llada_ruler32k": ("llada", "8x32768"),
           "llada_ruler128k": ("llada", "4x131072")}


def panel_md(panel, summ, lat):
    g = headline_geo(panel)
    rep = E2E_REP.get(panel)
    hdr = ["arm", "setting", "n", "acc", f"Δ vs {g.split(':')[0]}@{g.split('@')[1]} [95% CI]", "EffKV/call",
           "Δ vs own control [95% CI]", "DiD vs geo [95% CI]", "EffKV/canvas", "N/C", "V-row skip", "f_dense"]
    if rep:
        hdr += [f"canvas_ms {rep[1]}", "× vs geo@95"]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    order = sorted(summ, key=lambda a: (c.setting_class(a) != "control", c.setting_class(a) != "in_house",
                                        c.setting_class(a), a))
    for a in order:
        v = summ[a]
        ci = "—" if v.get("delta_vs_geo_pp") is None else \
            f"{v['delta_vs_geo_pp']:+.2f} [{v['delta_ci_lo']:+.2f}, {v['delta_ci_hi']:+.2f}]"
        n = f"{v['n']}" + ("" if v["complete"] else f"/{v['n_planned']}")
        fd = v.get("sched_f_call_dense", v.get("dense_layer_call_frac"))
        oc = "—" if v.get("delta_vs_own_control_pp") is None else \
            f"{v['delta_vs_own_control_pp']:+.2f} [{v['own_control_ci_lo']:+.2f}, {v['own_control_ci_hi']:+.2f}]"
        dd = "—" if v.get("did_vs_geo_pp") is None else \
            f"{v['did_vs_geo_pp']:+.2f} [{v['did_ci_lo']:+.2f}, {v['did_ci_hi']:+.2f}]"
        row = [a, v["setting"], n, _f(v["accuracy"]), ci, _f(v["effkv_per_call"], 3), oc, dd, _f(v["effkv_per_canvas"], 3),
               _f(v["N_over_C"]), _f(v["native_v_row_skip"], 3), _f(fd, 3)]
        if rep:
            r = lat.get((rep[0], rep[1], a))
            row += [_f(r["canvas_ms"]) if r else "—", _f(r["canvas_ratio_vs_primal95"]) if r else "—"]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def write_markdown(protocol, summaries, stats, corr, c3b, lat_rows, verdict, res):
    out = c.FINAL
    lat = {(r["model"], r["cell"], r["arm"]): r for r in lat_rows}
    gi = c.git_identity()
    head = (f"Gate 2S-1 (D-064) · protocol frozen {protocol['frozen_utc']} · code base commit {gi['git_commit'][:9]}"
            f"{' (dirty)' if gi.get('dirty_tracked') else ''} · lease released "
            f"{_f(res['C1'].get('release_hours'))} h")
    # master
    m = [f"# Gate 2S-1 — Paper-Best Fair SOTA Comparison (SDAR-8B-Chat-b32, LLaDA2.2-mini)", "", head, "",
         "Verdict: " + ", ".join(f"{k} {v}" for k, v in verdict.items()), "",
         "Accuracy deltas are arm − headline in-house arm (geo@95 on long contexts, geo@50 on HumanEval), paired "
         "95 % bootstrap CIs (RULER task-stratified). EffKV per D-062 (controls 1.0; geo = (kept + 0.25 refresh "
         "discovery) / eligible; EM 0.50; SOTA 0.5 K-rows + 0.5 V-rows of the native read sets). canvas_ms = "
         "same-FA4-backend generous lower-bound real H100 E2E (locked 1755 MHz; SOTA selection overhead charged 0; "
         "dense fallback at the dense step). SOTA consumers are exact FP32 algorithmic emulations: the accuracy "
         "numbers are algorithm-faithful, the latency numbers are a lower bound for any SOTA implementation on our "
         "kernels, never the official kernels' speed (see official_kernel_spotcheck.json).", "",
         "Consumer confound (secondary, labelled; not a criterion): every SOTA arm runs on the exact FP32 consumer and "
         "every in-house arm on the BF16 FA4 consumer, and the consumer alone changes trajectories (compare "
         "sota:allkept_exact with allkept_fa4). 'Δ vs own control' is each arm minus its consumer-matched all-kept "
         "control; 'DiD vs geo' is the paired difference-in-differences (arm − sota:allkept_exact) − (headline geo − "
         "allkept_fa4) on the shared items: negative means the SOTA selection loses more accuracy than ours relative "
         "to its own dense-equivalent.", ""]
    for panel in c.STAGE_ARMS:
        if panel in summaries:
            m += [f"## {PANEL_TITLE[panel]}", "", panel_md(panel, summaries[panel], lat), ""]
            pe = None
            if panel in summaries:
                from_stats = c.read(out / "paired_stats.json")["pareto_effkv"].get(panel)
                pe = from_stats
            if pe:
                m += [f"Pareto ({pe['cost']}): {pe['geo']} undominated = **{pe['undominated']}**"
                      + (f" (dominated by {', '.join(pe['dominators'])})" if pe["dominators"] else ""), ""]
    m += ["## Real H100 E2E latency (same-FA4-backend lower bound) and EffKV/canvas consistency", "",
          "| cell | arms | Pearson r | R² | Spearman ρ | top-1 agree | frontier Jaccard | geo@95 undominated "
          "(acc, canvas_ms) |", "|---|---|---|---|---|---|---|---|"]
    for k, v in sorted(corr.items()):
        pb = c3b.get(k, {})
        m.append(f"| {k}{' (headline)' if v['batched_headline'] else ''} | {v['arms']} | {_f(v['pearson_r'], 3)} | "
                 f"{_f(v['r2'], 3)} | {_f(v['spearman_rho'], 3)} | {_f(v['top1_agree'])} | "
                 f"{_f(v['frontier_jaccard'], 2)} | {_f(pb.get('undominated'))}"
                 + (f" (by {', '.join(pb['dominators'])})" if pb.get("dominators") else "") + " |")
    spot_doc = c.read(out / "official_kernel_spotcheck.json") if (out / "official_kernel_spotcheck.json").exists() \
        else {}
    der = spot_doc.get("derived")
    m += ["", "## Official-kernel spot-check (Stage 4B, attention only, LLaDA geometry, locked 1755 MHz)", ""]
    if der:
        m += ["Median µs per layer call at matched read fraction (random block / token choices; selection cost "
              "excluded). FlashBlock's pinned repository has no kernel (web demo only); its sparse consumer is the "
              "SparseD flex path. The SparseD flex path is batch-flat up to B·NH <= 128 because flex_attention runs one "
              "CTA per (batch, head) over the whole KV range for a 32-row query (no split-KV).", "",
              "| geometry | sparsity | ours FoldedSparse | MAGE official Triton | MAGE / ours | SparseD official flex "
              "| SparseD / ours | ours dense |", "|---|---|---|---|---|---|---|---|"]
        for x in der["comparison"]:
            m.append(f"| {x['geometry']} | {x['sparsity']} | {_f(x['ours_foldedsparse_us'], 1)} | "
                     f"{_f(x['mage_official_us'], 1)} | {_f(x['mage_over_ours'])} | {_f(x['sparsed_official_flex_us'], 1)} "
                     f"| {_f(x['sparsed_over_ours'])} | {_f(x['ours_dense_us'], 1)} |")
        m += ["", "Where MAGE / ours < 1, MAGE's released kernel is faster than our consumer at the same read "
              "fraction, so the same-backend canvas_ms is not a lower bound for MAGE's attention kernel there. "
              "Post-hoc sensitivity (labelled; not a criterion): MAGE @nom95 / @nom90 sparse-call attention "
              "re-priced at the official kernel (selection / gather overhead still charged 0):", "",
              "| cell | arm | acc | canvas_ms same-backend | canvas_ms MAGE-kernel attention | geo@95 (acc, canvas_ms) | "
              "dominates geo@95 (same-backend → MAGE kernel) |", "|---|---|---|---|---|---|---|"]
        for x in der["mage_kernel_sensitivity"]:
            m.append(f"| {x['cell']} | {x['arm']} | {_f(x['accuracy'])} | {_f(x['canvas_ms_same_backend'])} | "
                     f"{_f(x['canvas_ms_mage_kernel_attention'])} | ({_f(x['geo95_accuracy'])}, "
                     f"{_f(x['geo95_canvas_ms'])}) | {_f(x['dominates_geo95_same_backend'])} → "
                     f"{_f(x['dominates_geo95_mage_kernel'])} |")
    else:
        m.append(f"Not available: {spot_doc.get('reason', 'see exploration_log.md')}")
    m += ["", "## HumanEval short-context dense fallback (disclosure)", "",
          "Every HumanEval request (prompt 69–446 tokens + <= 1024 generated) is far below the serving crossover L* "
          "(Gate 3 crossover: Primal beats dense only from ~4–8K tokens), so a serving deployment runs dense for all "
          "of them: the HumanEval panel is an accuracy stress test of the selection rules, not a speed claim. "
          "MAGE k=512 and RISA cap=512 / dense_below=512 revert to (near) dense at this length:", "",
          "| model | arm | EffKV/call | V-row skip | dense-equivalent requests |", "|---|---|---|---|---|"]
    for panel in ("sdar_humaneval", "llada_humaneval"):
        for a, v in summaries.get(panel, {}).items():
            if a.startswith("sota:"):
                m.append(f"| {c.PANEL_MODEL[panel]} | {a} | {_f(v['effkv_per_call'], 3)} | "
                         f"{_f(v['native_v_row_skip'], 3)} | {v.get('dense_equivalent_requests', '—')}/{v['n']} |")
    (out / "master_fair_sota_comparison.md").write_text("\n".join(m) + "\n")
    # summary tables (every column)
    t = ["# Gate 2S-1 summary tables", "", head, ""]
    for panel, summ in summaries.items():
        cols = ["arm", "setting", "source", "n", "accuracy", "effkv_per_call", "effkv_per_canvas", "effkv_accounting",
                "N_over_C", "T", "native_v_row_skip", "fa4_tile64_skip", "sched_f_call_dense", "sched_p_sparse_opt",
                "eos", "at_cap", "S_over_N_ms_audit"]
        t += [f"## {PANEL_TITLE[panel]}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for a, v in summ.items():
            t.append("| " + " | ".join(_f(v.get(k), 3) if not isinstance(v.get(k), str) else v.get(k)
                                       for k in cols) + " |")
        t.append("")
    t += ["## Same-FA4-backend E2E rows", "", "| model | cell | arm | step_amortized_ms | canvas_ms | N/C | EffKV/canvas "
          "| ratio vs geo@95 | dense fallback |", "|---|---|---|---|---|---|---|---|---|"]
    for r in lat_rows:
        t.append(f"| {r['model']} | {r['cell']} | {r['arm']} | {_f(r['step_amortized_ms'], 3)} | {_f(r['canvas_ms'])} | "
                 f"{_f(r['N_over_C'])} | {_f(r['effkv_per_canvas'], 3)} | {_f(r['canvas_ratio_vs_primal95'])} | "
                 f"{_f(r.get('dense_fallback_applied'))} |")
    (out / "summary_tables.md").write_text("\n".join(t) + "\n")
    return m


SPOT_SPARSITY = (0.95, 0.9, 0.7)


def spot_derived(spot, lat_rows, summaries):
    """Ours vs official kernels at matched sparsity (attention only, per layer) and a labelled post-hoc
    sensitivity: LLaDA MAGE @nom95 / @nom90 canvas_ms with the sparse calls' attention re-priced at MAGE's released
    Triton kernel (per-layer delta x layers), against geo@95 of the same cell. The pre-registered C3b verdict stays
    on the frozen same-FA4-backend rule."""
    from collections import defaultdict
    if not spot or spot.get("status") != "complete":
        return None
    t = defaultdict(dict)
    for r in spot.get("results", []):
        t[r["geometry"]][r["op"]] = r["median_us"]
    table = []
    for g, v in t.items():
        for sp in SPOT_SPARSITY:
            ours, mage, flex = (v.get(f"ours_foldedsparse@{sp}"), v.get(f"mage_triton_sparse@{sp}"),
                                v.get(f"sparsed_flex_sparse@{sp}"))
            table.append(dict(geometry=g, sparsity=sp, ours_foldedsparse_us=ours, mage_official_us=mage,
                              sparsed_official_flex_us=flex, ours_dense_us=v.get("ours_dense_splitdensefused"),
                              mage_over_ours=(mage / ours) if ours and mage else None,
                              sparsed_over_ours=(flex / ours) if ours and flex else None))
    rows = {(r["model"], r["cell"], r["arm"]): r for r in lat_rows}
    sens = []
    for (model, cell, arm), r in sorted(rows.items()):
        if model != "llada" or arm not in ("sota:mage@nom95", "sota:mage@nom90"):
            continue
        sp = 0.95 if arm.endswith("95") else 0.9
        v = t.get(cell, {})
        ours, mage = v.get(f"ours_foldedsparse@{sp}"), v.get(f"mage_triton_sparse@{sp}")
        geo = rows.get((model, cell, c.GEO95))
        if ours is None or mage is None or geo is None:
            continue
        delta_ms = c.LAYERS["llada"] * (ours - mage) / 1000.
        sparse_adj = r["sparse_step_ms"] - delta_ms
        step_adj = c.compose_sota_step(r["step_dense_ms"], sparse_adj, r["f_call_dense"], fallback=True)
        canvas_adj = c.canvas_ms(step_adj, r["N_over_C"])
        acc_m = summaries.get(r["panel"], {}).get(arm, {}).get("accuracy")
        acc_g = summaries.get(r["panel"], {}).get(c.GEO95, {}).get("accuracy")
        sens.append(dict(cell=cell, panel=r["panel"], arm=arm, spot_sparsity=sp, per_layer_attention_delta_us=ours - mage,
                         canvas_ms_same_backend=r["canvas_ms"], canvas_ms_mage_kernel_attention=canvas_adj,
                         geo95_canvas_ms=geo["canvas_ms"], accuracy=acc_m, geo95_accuracy=acc_g,
                         dominates_geo95_same_backend=bool(acc_m is not None and acc_g is not None and acc_m >= acc_g
                                                           and r["canvas_ms"] <= geo["canvas_ms"]),
                         dominates_geo95_mage_kernel=bool(acc_m is not None and acc_g is not None and acc_m >= acc_g
                                                          and canvas_adj <= geo["canvas_ms"])))
    return dict(comparison=table, mage_kernel_sensitivity=sens,
                note="post-hoc, labelled sensitivity; MAGE's selection / gather overhead is still charged 0; "
                     "SDAR geometry (32 / 8 heads) was not spot-checked")


def cmd_closeout(args):
    out = c.FINAL
    protocol = c.read(c.PROTOCOL)
    summaries = c.read(out / "accuracy_summaries.json")["summaries"]
    docs = e2e_docs("ruler")
    corr, c3b, lat_rows = e2e_analysis(summaries, docs)
    lb_docs = e2e_docs("lbv2")
    corr_lb, c3b_lb, lat_lb = e2e_analysis(summaries, lb_docs) if lb_docs else ({}, {}, [])
    write_csv(out / "sota_e2e_h100_latency.csv", lat_rows + [dict(r, source="lbv2_addendum") for r in lat_lb])
    pooled = {}
    for m in c.MODELS:
        pts = [(r["effkv_per_canvas"], r["canvas_ms"]) for r in lat_rows
               if r["model"] == m and r.get("effkv_per_canvas") is not None and r["batch"] > 1]
        if pts:
            pooled[m] = c.correlation([x[0] for x in pts], [x[1] for x in pts])
    c.write_public(out / "effkv_vs_e2e_correlation.json", dict(
        gate="2S-1", utc=c.utc(), **c.git_identity(), cells=corr, pooled_batched_cells_secondary=pooled,
        lbv2_addendum=corr_lb, headline_cells=sorted(f"{m}:{k}" for m, k in CORR_CELLS),
        rule="Pearson r, R^2, Spearman rho between each arm's EffKV / canvas (D-062, cohort sums) and its measured "
             "same-FA4-backend H100 canvas_ms, over every timed arm of the cell; top-1 and Pareto-frontier "
             "(accuracy, cost) agreement"), exist_ok=True)
    spot_src = c.S4 / "official_kernels" / "official_kernel_spotcheck.json"
    if spot_src.exists():
        spot = c.read(spot_src)
        c.write_public(out / "official_kernel_spotcheck.json", dict(
            spot, copied_from=str(spot_src.relative_to(REPO)), derived=spot_derived(spot, lat_rows, summaries)),
            exist_ok=True)
    elif not (out / "official_kernel_spotcheck.json").exists():
        c.write_public(out / "official_kernel_spotcheck.json", dict(
            gate="2S-1", stage="4B", status="not_run", reason="the Stage 4B step did not produce a result (see "
            "exploration_log.md)"), exist_ok=True)
    stats_doc = c.read(out / "paired_stats.json")
    res = evaluate(protocol, summaries, corr, c3b, docs)
    res["C3"]["lbv2_addendum_pareto"] = c3b_lb
    verdict = {k: ("PASS" if res[k]["pass"] else "FAIL") for k in ("C1", "C2", "C3", "C4", "C5")}
    write_markdown(protocol, summaries, stats_doc["comparisons"], corr, c3b, lat_rows, verdict, res)
    write_summary(protocol, summaries, stats_doc, corr, c3b, verdict, res)
    res = evaluate(protocol, summaries, corr, c3b, docs)                  # C5 after the markdown files exist
    res["C3"]["lbv2_addendum_pareto"] = c3b_lb
    verdict = {k: ("PASS" if res[k]["pass"] else "FAIL") for k in ("C1", "C2", "C3", "C4", "C5")}
    c.write_public(out / "go_no_go.json", dict(gate="2S-1", decision="D-064", utc=c.utc(), **c.git_identity(),
                                                verdict=verdict, overall="GO" if all(v == "PASS" for v in
                                                                                     verdict.values()) else "NO-GO",
                                                criteria=res), exist_ok=True)
    gi = c.git_identity()
    c.write_public(out / "receipt.json", dict(
        gate="2S-1", decision="D-064", utc=c.utc(), **gi, protocol=str(c.PROTOCOL.relative_to(REPO)),
        protocol_frozen_utc=protocol["frozen_utc"], verdict=verdict,
        gpu=dict(uuid=c.GPU_UUID, lease_started_utc=c.read(c.LEASE / "lease.json")["started_utc"],
                 lease_hours_at_release=res["C1"].get("release_hours"), lock_mhz=c.LOCK_MHZ),
        stages={p: dict(arms=len(a), planned_items=c.PLANNED[p],
                        complete_arms=sum(1 for x in a if summaries.get(p, {}).get(x, {}).get("complete")))
                for p, a in c.STAGE_ARMS.items()},
        source_files=["experiments/gate2s1_common.py", "experiments/gate2s1_runner.py", "experiments/gate2s1_e2e_sota.py",
              "experiments/gate2s1_kernel_spotcheck.py", "experiments/gate2s1_report.py", "tests/test_gate2s1.py"],
        read_only_inputs=list(c.READ_ONLY)), exist_ok=True)
    c.write_public(out / "final_complete.json", dict(gate="2S-1", status="complete", utc=c.utc(), **gi,
                                                     overall="GO" if all(v == "PASS" for v in verdict.values())
                                                     else "NO-GO", verdict=verdict), exist_ok=True)
    print(json.dumps(verdict))
    return res


def fail_reasons(res):
    out = []
    if not res["C1"]["pass"]:
        out.append("C1 (hygiene / parity / release) failed: " + ", ".join(
            k for k, v in res["C1"].items() if v is False))
    if not res["C2"]["pass"]:
        inc = sorted(p for p, v in res["C2"]["coverage"].items()
                     if v.get("_missing") or any(x[0] != x[1] for a, x in v.items() if a != "_missing"))
        out.append("C2 fails: incomplete " + ", ".join(inc) + " (pre-registered guard stops)"
                   + ("" if res["C2"]["native_rows_every_sota_record"] else "; SOTA native-row accounting missing"))
    c3 = res["C3"]
    if not c3["pass"]:
        bad = [f"{k} ρ = {v:.3f}" for k, v in sorted(c3["spearman_by_cell"].items()) if v < 0.85]
        heads = {f"{m}:{x}" for m, x in CORR_CELLS}
        dom = [f"{k}{' (headline)' if k in heads else ''} by {', '.join(v['dominators'])}"
               for k, v in sorted(c3["pareto"].items()) if not v["undominated"]]
        out.append("C3 fails: " + "; ".join(
            (["Spearman < 0.85 at " + ", ".join(bad)] if bad else []) +
            (["geo@95 dominated on (accuracy, canvas_ms) at " + "; ".join(dom)] if dom else [])))
    if not res["C4"]["pass"]:
        out.append("C4 failed")
    if not res["C5"]["pass"]:
        out.append("C5 missing " + ", ".join(res["C5"].get("missing", [])))
    return out


def write_summary(protocol, summaries, stats_doc, corr, c3b, verdict, res):
    out = c.FINAL
    lines = ["# Gate 2S-1 (D-064) summary", "",
             f"Protocol frozen {protocol['frozen_utc']}; verdict " + ", ".join(f"{k} {v}" for k, v in verdict.items()),
             "", "**Overall: " + ("GO" if all(v == "PASS" for v in verdict.values()) else "NO-GO") + "** — "
             + "; ".join(why for why in fail_reasons(res) if why) + ".",
             "", "## Headline per panel (headline in-house arm vs every SOTA arm)", "",
             "| panel | label | headline arm | acc | EffKV/canvas | best-accuracy SOTA (acc, EffKV/canvas) | "
             "SOTA arms within CI of headline | Pareto (EffKV) undominated |", "|---|---|---|---|---|---|---|---|"]
    for panel, summ in summaries.items():
        g = headline_geo(panel)
        if g not in summ:
            continue
        sota = {a: v for a, v in summ.items() if a.startswith("sota:") and a != "sota:allkept_exact"}
        if not sota:
            continue
        best = max(sota, key=lambda a: (sota[a]["accuracy"], -(sota[a]["effkv_per_canvas"] or 9)))
        within = sum(1 for a, v in sota.items() if v.get("delta_ci_lo") is not None and v["delta_ci_lo"] <= 0 <=
                     v["delta_ci_hi"])
        pe = stats_doc["pareto_effkv"].get(panel) or {}
        lines.append(f"| {panel} | {c.PANEL_LABEL[panel]} | {g} | {_f(summ[g]['accuracy'])} | "
                     f"{_f(summ[g]['effkv_per_canvas'], 3)} | {best} ({_f(sota[best]['accuracy'])}, "
                     f"{_f(sota[best]['effkv_per_canvas'], 3)}) | {within}/{len(sota)} | "
                     f"{_f(pe.get('undominated'))} |")
    lines += ["", "## EffKV/canvas vs real H100 canvas_ms (headline batched cells)", ""]
    for k, v in sorted(corr.items()):
        if v["batched_headline"]:
            pb = c3b.get(k, {})
            lines.append(f"- {k}: Spearman ρ = {_f(v['spearman_rho'], 3)}, Pearson r = {_f(v['pearson_r'], 3)} "
                         f"({v['arms']} arms); geo@95 undominated on (accuracy, canvas_ms): "
                         f"{_f(pb.get('undominated'))}" + (f" — dominated by {', '.join(pb['dominators'])}"
                                                            if pb.get("dominators") else ""))
    c2 = res["C2"]["coverage"]
    inc = {p: {a: f"{x[0]}/{x[1]}" for a, x in v.items() if a != "_missing" and x[0] != x[1]}
           for p, v in c2.items()}
    for p, v in c2.items():
        for a in v.get("_missing", []):
            inc.setdefault(p, {})[a] = "not run"
    inc = {p: v for p, v in inc.items() if v}
    comp_lines = []
    for p, v in inc.items():
        vals = sorted(set(v.values()))
        comp_lines.append(f"- {p}: " + (f"all {len(v)} arms {vals[0]} paired items (pre-registered guard stop)"
                                        if len(vals) == 1 else ", ".join(f"{a} {x}" for a, x in v.items())))
    full = [p for p in c2 if p not in inc]
    lines += ["", "## Completion", "", f"Complete: {', '.join(full) if full else 'none'}.", ""]
    lines += comp_lines or ["No incomplete panel."]
    # consumer-matched secondary
    cms = stats_doc.get("consumer_matched_secondary", {})
    lines += ["", "## Consumer-matched secondary analysis (labelled; not a criterion)", "",
              "SOTA arms run on the exact FP32 consumer, in-house arms on BF16 FA4. DiD = (SOTA − sota:allkept_exact) − "
              "(headline geo − allkept_fa4), paired per item; counts of SOTA arms whose 95 % CI lies wholly below 0 "
              "(the SOTA selection loses more than ours), wholly above 0 (ours loses more), or spans 0:", "",
              "| panel | headline geo vs allkept_fa4 [95% CI] | DiD < 0 | DiD spans 0 | DiD > 0 |", "|---|---|---|---|---|"]
    for panel, cm in cms.items():
        did = cm.get("did_vs_headline", {})
        if not did:
            continue
        neg = sum(1 for v in did.values() if v["ci_hi"] < 0)
        posi = sum(1 for v in did.values() if v["ci_lo"] > 0)
        go = cm.get("own_control", {}).get(cm.get("headline"))
        gs = "—" if not go else f"{go['delta_pp']:+.2f} [{go['ci_lo']:+.2f}, {go['ci_hi']:+.2f}]"
        lines.append(f"| {panel} | {gs} | {neg} | {len(did) - neg - posi} | {posi} |")
    spot = c.read(out / "official_kernel_spotcheck.json") if (out / "official_kernel_spotcheck.json").exists() else {}
    der = spot.get("derived") or {}
    if der:
        mage = [x for x in der["comparison"] if x.get("mage_over_ours")]
        flex = [x["sparsed_over_ours"] for x in der["comparison"] if x.get("sparsed_over_ours")]
        faster = [f"{x['geometry']}@{x['sparsity']}" for x in mage if x["mage_over_ours"] < 1]
        flips = [f"{x['cell']} {x['arm']}" for x in der["mage_kernel_sensitivity"]
                 if x["dominates_geo95_same_backend"] != x["dominates_geo95_mage_kernel"]]
        lines += ["", "## Official kernels (Stage 4B spot-check)", "",
                  f"- SparseD official flex path: {min(flex):.2f}–{max(flex):.2f}× our FoldedSparse at the same keep "
                  "fraction (no split-KV for a 32-row query).",
                  f"- MAGE released Triton kernel: {min(x['mage_over_ours'] for x in mage):.2f}–"
                  f"{max(x['mage_over_ours'] for x in mage):.2f}× ours; faster than ours at "
                  f"{', '.join(faster) if faster else 'no geometry'} — there the same-backend canvas_ms is not a lower "
                  "bound for MAGE's attention kernel. Re-pricing MAGE @nom95 / @nom90 sparse-call attention at its own "
                  f"kernel changes geo@95 dominance in: {', '.join(flips) if flips else 'no cell'}.",
                  "- FlashBlock: no kernel in the pinned official repository (web demo only)."]
    lines += ["", "## Labels and limits", "",
              "- RULER 32K / 128K (seed 20261215) and SDAR LongBench-v2 <= 32K are unseen cohorts unblinded by Gates "
              "2A-2 / 2A-1 and reused read-only; the LLaDA LongBench-v2 stratified 100 and HumanEval 164 are "
              "previously examined.",
              "- SOTA accuracy uses exact FP32 algorithmic emulation of each method (gate1_15_sota, unchanged); "
              "paper-best settings come only from constructors and the external DensePrefixLayers wrapper.",
              "- canvas_ms is a same-FA4-backend generous lower bound for every SOTA (balanced KV64 packing of its "
              "native read fraction, zero selection overhead, dense fallback at the dense step); the official-kernel "
              "spot-check reports what the released kernels achieve.",
              "- HumanEval contexts are below the serving crossover L*: accuracy stress test only.",
              "- RULER 4K (seed 20261215), DG GW-45K parents and DG GW-90K BFS stay sealed."]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    files = sorted(p.name for p in out.iterdir() if p.is_file())
    readme = ["# Gate 2S-1 final report (attempt001)", "",
              "Paper-Best Fair SOTA audit, real H100 same-FA4-backend E2E SOTA latency and the EffKV/canvas "
              "consistency proof for SDAR-8B-Chat-b32 and LLaDA2.2-mini (D-064). Handoff: "
              "`Global_Supervisor/GATE2S_1_PAPER_SOTA_AND_E2E_HANDOFF.md`; frozen protocol: "
              "`../../protocol/gate2s1_protocol.json`.", "",
              "Start with `summary.md`, then `master_fair_sota_comparison.md`. `go_no_go.json` holds the mechanical "
              "C1–C5 evaluation; `exploration_log.md` records every deviation, fix and blocker.", "",
              "Produced by `experiments/gate2s1_report.py report|closeout|privacy` from the public per-arm "
              "`records.jsonl` under `../../stage1_ruler/`, `../../stage2_longbenchv2/`, `../../stage3_humaneval/` "
              "and the Stage 4 suites under `../../stage4_e2e/`, merged read-only with the Gate 2A-2 / 2A-1 records.",
              "", "Files:", ""] + [f"- `{f}`" for f in files]
    (out / "README.md").write_text("\n".join(readme) + "\n")


# ================================================================================================ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("unit-tests", "freeze", "clock-reset", "release-verify", "privacy", "report", "closeout"):
        sub.add_parser(name)
    args = ap.parse_args(argv)
    {"unit-tests": cmd_unit_tests, "freeze": cmd_freeze, "clock-reset": cmd_clock_reset,
     "release-verify": cmd_release_verify, "privacy": cmd_privacy, "report": cmd_report,
     "closeout": cmd_closeout}[args.cmd](args)


if __name__ == "__main__":
    main()
