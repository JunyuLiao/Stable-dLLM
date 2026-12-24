"""Gate 2S-4 (D-070) protocol freeze (Stage 0C, CPU, after the cohort binding / prefix verification / smoke receipts).

``python experiments/gate2s4_protocol.py freeze`` writes ``protocol/gate2s4_protocol.json`` (status ``frozen``). It
does so only when the read-only guard is clean, the Gate 2S-2 cohort binding and prefix verification passed, and the
Stage 0C smoke passed: bit-exact item-0 parity of ``allkept_fa4`` / ``geo@95`` vs Gate 2S-2 Stage 5A, the
``flashblock_dg_class`` (``qblock = R``) and ``dense_layers=(5,)`` checks, 0 OOM / nonfinite / retries, and
FA4_LOCAL_FIX=1 / FIX_51994=1. The frozen protocol is never edited afterwards; an addendum is a new file.
"""
import argparse
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2s4_common as c  # noqa: E402


def stage0_receipts():
    binding = c.read(c.COHORTS / "cohort_binding.json")
    prefix = c.read(c.S0 / "prefix_verification.json")
    smoke = c.read(c.S0 / "smoke" / "dg_smoke_piecewise.json")
    checks = dict(cohort_bound=binding["file_sha256"] == binding["manifest_file_sha256"] and binding["n"] == 60,
                  prefix_verified=bool(prefix["passed"]), smoke_passed=bool(smoke["passed"]),
                  **{f"smoke_{k}": bool(v) for k, v in smoke["checks"].items()})
    return binding, prefix, smoke, checks


def build_protocol():
    binding, prefix, smoke, checks = stage0_receipts()
    ro = c.read_only_clean()
    stage_def = {}
    from experiments.gate2s4_dg_runner import STAGES
    for k, v in STAGES.items():
        stage_def[k] = dict(mode=v["mode"], phase=v["phase"], arms=list(v["arms"]),
                            items=[min(v["items"]), max(v["items"])], clean=v["clean"])
    return dict(
        gate="2S-4", decision="D-070", status="frozen", frozen_utc=c.utc(),
        lease_hours_at_freeze=round(c.lease_hours(), 4), **c.git_identity(),
        handoff="Global_Supervisor/GATE2S_4_DG_LONGBENCHV2_HANDOFF.md", panel=c.PANEL, label=c.LABEL,
        budget=dict(target_gpu_hours=list(c.TARGET_HOURS), worker_soft_cutoff_hours=c.WORKER_CUTOFF_HOURS,
                    stage4_cutoff_hours=c.STAGE4_CUTOFF_HOURS, watchdog_release_hours=c.WATCHDOG_HOURS,
                    hard_verified_release_hours=c.HARD_CAP_HOURS),
        cohort=dict(binding=str((c.COHORTS / "cohort_binding.json").relative_to(c.REPO)),
                    binding_sha256=c.sha(c.COHORTS / "cohort_binding.json"), file_sha256=binding["file_sha256"],
                    n=binding["n"], strata=binding["strata"], clean30=binding["clean30"],
                    order_rule=binding["order_rule"], cap=8192, thinking=True, seed_law=binding["seed_law"]),
        reuse=dict(
            gate2s2_prefix=str((c.S0 / "prefix_verification.json").relative_to(c.REPO)),
            dense_full_fix51994="Gate 2S-2 60/60 audit + 30/30 clean, read-only",
            inhouse_prefix="Gate 2S-2 allkept_fa4 / em:2 / geo@90 / geo@95 audit items 0..40, read-only",
            real_maps="Gate 2S-2 16 first-refresh keep maps (items 0..15) per map arm, read-only (no new maps)",
            merge="public records of Gate 2S-2 (items 0..40 / dense 0..59) + Gate 2S-4 (41..59, SOTA 0..59) copied "
                  "into merged/attempt001/ (CPU, after Stage 3); private shards are read in place"),
        runtime=dict(python=c.PIN_PYTHON, overlay=c.PIN_OVERLAY, model_snapshot=c.MODEL.name, FA4_LOCAL_FIX=1,
                     FIX_51994=1, max_model_len=131072, kv_cache_memory_bytes=6 * 1024 ** 3, canvas=256,
                     max_denoising_steps=48, enable_thinking=True, max_tokens=8192, seed="row rng_seed (historical "
                     "LongBench-v2 503 law)", vllm_mode="FULL for dense_full_fix51994, PIECEWISE for every other arm",
                     live_runtime="gate2s2_dg_runner (unchanged) re-bound by gate2s4_common.bound_namespace",
                     inhouse_consumer="Gate 3 ResidentPagedFA4 (+ select_principled_fast for geo); allocation "
                                      "retries == 0 asserted per clean request",
                     sota_route="gate2s1 CountedSotaRoute over the 5 GLOBAL layers, layer0 = 5; FlashBlock via "
                                "gate2s2_common.flashblock_dg_class (qblock = R); *_d5 via DensePrefixLayers5; "
                                "gate1_15_sota untouched"),
        arms=list(c.ARMS15), arm_definitions={a: c.Arm(a).describe() for a in c.ARMS15},
        blasst={k: v for k, v in c.blasst_constants().items()},
        stages=stage_def,
        execution=dict(
            order=["stage0C smoke (this freeze)", "stage1 PIECEWISE audit 4 in-house arms x items 41..59",
                   "stage2a FULL clean dense_full_fix51994 items 0..29 @1755 MHz",
                   "stage2b PIECEWISE clean dense_piecewise / em:2 / geo@90 / geo@95 items 0..29 @1755 MHz "
                   "(counterbalanced)", "stage3 PIECEWISE audit LB_SOTA9 x items 0..59 (guard 9.25 h)",
                   "merge public records (CPU)", "stage4 5-GLOBAL E2E @1755 MHz (15 arms, 3 real-map geometries)",
                   "release H100 (rgc, graceful MPS exit, gpu_reservation release, verify) BEFORE CPU scoring",
                   "CPU official scoring + report + privacy + commit (no push)"],
            guards=dict(c.GUARDS), guard_init_s=dict(c.GUARD_INIT_S),
            guard_rule="monotone item-boundary guard: item i starts only while lease_now + running-mean item seconds "
                       "<= guard (lease hours); once refused the stage stops at a length-balanced prefix",
            worker_checkpoint=f"every item: lease >= {c.WORKER_CUTOFF_HOURS} h or release requested -> stop",
            stage4_checkpoint=f"Stage 4 starts only before {c.STAGE4_CUTOFF_HOURS} h",
            watchdog=f"lease >= {c.WATCHDOG_HOURS} h -> graceful release request (never SIGKILL)",
            clean_rule="audit=False, locked 1755 MHz, exposed gw-639 warm-up 1024 tokens per arm (discarded), a "
                       "request that captured / compiled / retried is discarded and replayed (<= 2, counted)",
            counterbalance="Gate 2S-2 rule: random.Random(1000003 * (idx + 1) + len(panel)).shuffle(arms)"),
        stage4=dict(
            module="experiments/gate2s4_e2e.py (gate2s2_dg_e2e.bench_cell re-bound)", lock_mhz=c.LOCK_MHZ,
            rounds=15, repeats=10,
            cells="3 real-map geometries from Gate 2S-2's 16 recorded first-refresh maps: the two requests bracketing "
                  "the cohort mean prompt length (88,234: 70,815 below / 105,390 above) and the longest (122,360)",
            inputs="N / C, refresh fraction f and SOTA schedules (f_call_dense, p_sparse_v / opt) from the merged "
                   "60/60 audit records; dense_piecewise = dense_full_fix51994 kernel and N / C (30/30 parity)",
            ci="per-op timing samples bootstrapped (2,000 draws) to a 95% CI of the 5-GLOBAL step ratio",
            full_model="(clean30 dense_full S/N) - 5 x dense layer ms at the N-weighted mean context of clean30 "
                       "(linear fit over the 3 cells) + arm 5-GLOBAL step"),
        scoring=dict(
            rule="official LongBench-v2 final channel: decode immutable output ids with skip_special_tokens=False, "
                 "historical DG final-channel extractor (gate2s2_report.dg_final_response, thinking ON: an unclosed "
                 "thought is unparsed) + scripts.v31_official.lb_extract_answer ('The correct answer is (X)')",
            parity="100% re-score parity vs the Gate 2S-2 private scores on its 41-item in-house prefix and the 60 "
                   "dense items",
            dense_piecewise="scored on its clean30 outputs (bit-identical to dense_full_fix51994 required)"),
        stats=dict(
            raw_paired="item-paired bootstrap (10,000 draws, seed 20261215) + exact McNemar: every arm vs "
                       "dense_full_fix51994, allkept_fa4, em:2, sota:allkept_exact; overall and per length bucket",
            did="consumer-matched DiD (SOTA - sota:allkept_exact) - (geo - allkept_fa4) vs geo@90 and geo@95, "
                "item bootstrap 95% CI",
            live="clean30 paired W / S ratios (item bootstrap of sum ratio, 10,000 draws) vs dense_full_fix51994, "
                 "dense_piecewise, em:2",
            correlation="Spearman rho / Pearson r of EffKV/canvas vs 5-GLOBAL ms/canvas (and full-model ms/canvas) "
                        "per cell over 14 arms (dense_piecewise excluded: same kernel as dense_full); Pareto of "
                        "geo@95 on (acc, 5G ms) and (acc, EffKV)",
            note="previously examined stratified benchmark: descriptive; nonsignificance is not noninferiority"),
        criteria=dict(
            C1="0 diff on frozen files; FA4_LOCAL_FIX=1 & FIX_51994=1 on every run; bit-exact item-0 parity vs Gate "
               "2S-2 (allkept_fa4, geo@95); 30/30 clean<->audit parity & dense_piecewise == dense_full_fix51994; 0 "
               "nonfinite; 0 timed captures / compiles / retries (Stage 2, Stage 4); sealed reserves untouched; "
               "clock reset + verified release < 10.5 h",
            C2="5 audit arms 60/60, 5 clean arms 30/30, 9 SOTA arms 60/60, Stage 4 15 arms on every cell (a Stage 3 "
               "guard stop fails C2 and the exact length-balanced prefix is reported)",
            C3="60/60 overall + short/medium/long accuracy, raw paired CIs, DiD vs geo@90 / geo@95, EffKV/canvas, "
               "Spearman / Pearson: all computed with zero missing / NaN entries",
            C4="Stage 2 live W & S ratios (n = 30) and Stage 4 5G ms/canvas (15 arms) complete with 0 captures / "
               "compiles / retries; geo@95 5-GLOBAL step strictly faster than dense FA4 and em:2 (bootstrap CI hi "
               "< 1.0) on every Stage 4 cell",
            C5="clean local commit (no push), 0 privacy findings, private/ mode 0700, final_complete.json"),
        stage0c=dict(binding_checks=dict(strata=binding["strata"], clean30=binding["clean30"]),
                     prefix=dict(passed=prefix["passed"], arms=prefix["arms"],
                                 dense_full_clean30=prefix["dense_full_clean30"], real_maps=prefix["real_maps"]),
                     smoke=dict(passed=smoke["passed"], checks=smoke["checks"],
                                cases=[{k: v for k, v in x.items() if k not in ("error", "describe")}
                                       for x in smoke["cases"]]),
                     checks=checks),
        read_only=dict(unchanged=ro["unchanged"], gate2s2_tree=ro["gate2s2_tree"], gate2s3_tree=ro["gate2s3_tree"],
                       paths=list(c.READ_ONLY)),
        sealed=dict(markers=list(c.SEALED_MARKERS), reserves=["RULER 4K seed 20261215", "GW-45K parents",
                                                              "GW-90K parents", "aime26"], untouched=True))


def cmd_freeze(args):
    os.umask(0o077)
    assert not c.PROTOCOL.exists(), "protocol already frozen (an addendum is a new file)"
    proto = build_protocol()
    bad = [k for k, v in proto["stage0c"]["checks"].items() if not v]
    if bad or not proto["read_only"]["unchanged"]:
        raise SystemExit(f"freeze refused: failed checks {bad}, read_only={proto['read_only']['unchanged']}")
    c.write_public(c.PROTOCOL, proto)
    print("frozen", c.sha(c.PROTOCOL), json.dumps(proto["stage0c"]["checks"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze")
    args = ap.parse_args(argv)
    {"freeze": cmd_freeze}[args.cmd](args)


if __name__ == "__main__":
    main()
