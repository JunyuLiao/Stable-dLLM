"""Gate 2S-3 (D-068) protocol freeze (Stage 0C, CPU, after the parity / smoke receipts).

``python experiments/gate2s3_protocol.py freeze`` writes ``protocol/gate2s3_protocol.json`` (status ``frozen``) only
when: the read-only guard is clean; the cohort manifest exists; SDAR and LLaDA item-0 parity receipts are bit-exact
vs Gate 2S-1 on (``native_dense``, ``geo:2:disc=fast@50``, ``sota:allkept_exact``) with the SDAR RMSNorm pin active;
both DG smoke receipts (PIECEWISE + FULL) passed (0 nonfinite, 0 retries, ``dense_layers=(5,)`` verified,
FA4_LOCAL_FIX=1 / FIX_51994=1). The frozen protocol is never edited afterwards (an addendum is a new file).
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
from experiments import gate2s3_common as c  # noqa: E402


def stage0c_receipts():
    par = {m: c.read(c.S0 / "parity" / f"parity_{m}_humaneval.json") for m in ("sdar", "llada")}
    smoke = {m: c.read(c.S0 / "smoke" / f"dg_smoke_{m}.json") for m in ("piecewise", "full")}
    arms_smoked = [x["arm"] for s in smoke.values() for x in s["cases"]]
    checks = dict(
        sdar_parity=par["sdar"]["passed"] and set(par["sdar"]["arms"]) == set(c.PARITY_ARMS),
        sdar_rmsnorm_pin=bool(par["sdar"].get("rmsnorm_pin_active")),
        llada_parity=par["llada"]["passed"] and set(par["llada"]["arms"]) == set(c.PARITY_ARMS),
        dg_smoke_piecewise=smoke["piecewise"]["passed"], dg_smoke_full=smoke["full"]["passed"],
        dg_smoke_arms=sorted(arms_smoked) == sorted(c.DG_SMOKE))
    return par, smoke, checks


def build_protocol():
    from experiments import gate2s1_common as g2s1
    par, smoke, checks = stage0c_receipts()
    ro = c.read_only_clean()
    man = c.read(c.COHORTS / "cohort_manifest.json")
    dgb = c.dg_blasst_constants()
    arms = {"sdar": list(c.SDAR_LLADA_ARMS), "llada": list(c.SDAR_LLADA_ARMS), "dg": list(c.DG_ARMS17)}
    defs = {"sdar": {a: g2s1.Arm(a, "sdar").describe() for a in c.SDAR_LLADA_ARMS},
            "llada": {a: g2s1.Arm(a, "llada").describe() for a in c.SDAR_LLADA_ARMS},
            "dg": {a: c.DGArm(a).describe() for a in c.DG_ARMS17}}
    return dict(
        gate="2S-3", decision="D-068", status="frozen", frozen_utc=c.utc(), lease_hours_at_freeze=round(
            c.lease_hours(), 4), **c.git_identity(),
        handoff="Global_Supervisor/GATE2S_3_HUMANEVAL_HANDOFF.md", label=c.LABEL_LONG,
        budget=dict(target_gpu_hours=list(c.TARGET_HOURS), worker_soft_cutoff_hours=c.WORKER_CUTOFF_HOURS,
                    hard_verified_release_hours=c.HARD_CAP_HOURS),
        cohorts=dict(manifest=str((c.COHORTS / "cohort_manifest.json").relative_to(c.REPO)),
                     manifest_sha256=c.sha(c.COHORTS / "cohort_manifest.json"), n=c.N_ITEMS,
                     order_seed=c.GATE2S1_ORDER_SEED, id_commitment=man["id_commitment"],
                     problems_identical_across_models=man["problems_identical_across_models"],
                     sdar_remaining=[c.GATE2S1_PREFIX["sdar"], c.N_ITEMS - 1],
                     llada_remaining=[c.GATE2S1_PREFIX["llada"], c.N_ITEMS - 1], dg_items=[0, c.N_ITEMS - 1]),
        models=dict(
            sdar=dict(model="SDAR-8B-Chat-b32", harness="Gate 2S-1 shared-prefill (gate2s1_runner via gate2a1 "
                      "SdarHarness)", block_length=32, steps=32, remasking="low_confidence_dynamic", threshold=0.9,
                      greedy=True, cap=c.SDAR_LLADA_CAP, rmsnorm_pin="Gate 1.16 flash_attn Triton RMSNorm num_warps "
                      "pin (mandatory; receipt in every process)", capacity_rows=c.N_ITEMS),
            llada=dict(model="LLaDA2.2-mini", harness="Gate 2S-1 shared-prefill (gate2s1_runner via gate2a1 "
                       "LladaHarness, preimport_all())", block_length=32, threshold=0.5, editing=0.0, max_post=16,
                       temperature=0.0, eos_early_stop=True, cap=c.SDAR_LLADA_CAP, capacity_rows=c.N_ITEMS),
            dg=dict(model="DiffusionGemma-26B-A4B-it", runtime="Gate 2S-2 pinned vLLM (gate2s2_dg_runner)",
                    FA4_LOCAL_FIX=1, FIX_51994=1, max_model_len=131072, kv_cache_memory_bytes=6 * 1024 ** 3,
                    canvas=256, max_denoising_steps=48, enable_thinking=True, max_tokens=c.DG_CAP, seed=c.DG_SEED,
                    GATE0_SEED_CONTEXT=c.DG_SEED_CONTEXT, consumer="Gate 3 ResidentPagedFA4",
                    processes=dict(P3A="FULL: dense_full_fix51994", P3B="ONE PIECEWISE process: the other 16 arms"))),
        arms=arms, arm_definitions=defs,
        blasst=dict(sdar_llada=c.sdar_llada_blasst(), dg=dgb, sdar=c.sdar_llada_blasst()["sdar"],
                    llada=c.sdar_llada_blasst()["llada"],
                    rule="c50 = alpha * exp(beta * 0.50) on the frozen exposed-dev fits; zero new calibration; "
                         "effective lambda = min(1, c / L) disclosed per DG request"),
        execution=dict(
            order=["stage1 SDAR items 45..163 x 16 (in-process parity re-check first)",
                   "stage2 LLaDA items 62..163 x 16 (in-process parity re-check first)",
                   "stage3A DG FULL dense_full_fix51994 x 164", "stage3B DG ONE PIECEWISE process 16 arms x 164",
                   "release H100 (rgc, graceful MPS exit, gpu_reservation release, verify) BEFORE CPU scoring",
                   "CPU official sandbox scoring + report"],
            guards=dict(c.GUARDS), guard_init_s=dict(c.GUARD_INIT_S),
            guard_rule="monotone item-boundary guard: item i starts only while lease_now + running-mean item "
                       "seconds <= guard (lease hours); once refused the stage stops at a prefix",
            worker_checkpoint=f"every item: lease >= {c.WORKER_CUTOFF_HOURS} h or release requested -> stop",
            watchdog="lease >= 10.2 h -> graceful release request (never SIGKILL)",
            timing="instrumented audit pass for every arm (accuracy stress test); no clean-timing claims"),
        scoring=dict(
            sdar_llada="scripts/v27_humaneval isolated sandbox via gate0_llada_suite_runner.score_humaneval "
                       "(Gate 2S-1 scorer); 100% re-score parity required on the Gate 2S-1 prefixes (45 SDAR + 62 "
                       "LLaDA x 16 arms)",
            dg="decode immutable output ids with skip_special_tokens=False (AutoTokenizer == independent "
               "tokenizers.Tokenizer asserted) and score via gate1_diffusiongemma_cell.humaneval_scores "
               "(gate0_attempt004_report.humaneval_score -> scripts/v27_humaneval sandbox)"),
        stats=dict(
            raw_paired="item-paired bootstrap (10,000 draws, seed 20261215) + exact McNemar of geo@50 / geo@35 vs "
                       "allkept_fa4, dense, em:1@50 and every SOTA arm, and of every arm vs dense",
            did="consumer-matched DiD (SOTA - sota:allkept_exact) - (geo@50 - allkept_fa4), item bootstrap 95% CI "
                "(10,000 draws, seed 20261216), every SOTA arm, every model",
            note="previously examined short-context stress test: descriptive; nonsignificance is not noninferiority"),
        criteria=dict(
            C1="0 diff on frozen files; RMSNorm pin on all SDAR runs; FA4_LOCAL_FIX=1 & FIX_51994=1 on all DG runs; "
               "bit-exact item-0 parity SDAR & LLaDA; DG dense_piecewise == dense_full_fix51994 on 164/164; 0 "
               "nonfinite; sealed reserves untouched; clean release + clock reset < 10.5 h",
            C2="SDAR 164x16, LLaDA 164x16, DG 164x17 complete and officially scored (0 missing)",
            C3="paired + DiD tables computed with zero NaN / missing contrasts on all 3 models",
            C4="official re-score parity 100% on the Gate 2S-1 prefixes; DG dense_full / geo@50 within ~94-96% "
               "(Gate 1.13 sanity band)",
            C4_band_pct=[93.0, 97.0],
            C4_band_rule="DG dense_full_fix51994 and geo:2:disc=fast@50 Pass@1 in [93.0, 97.0] % = the ~94-96 % "
                         "Gate 1.13 band with a +-1 pp tolerance (cap 8192 here vs the native runner's 32768 there; "
                         "ResidentPagedFA4 consumer vs the Gate 1.13 paged consumer)",
            C5="clean local commit (no push), 0 privacy findings, private/ mode 0700, final_complete.json"),
        stage0c=dict(parity=par, smoke={k: dict(passed=v["passed"], checks=v["checks"],
                                                cases=[{kk: vv for kk, vv in x.items() if kk != "error"}
                                                       for x in v["cases"]]) for k, v in smoke.items()},
                     checks=checks),
        read_only=dict(unchanged=ro["unchanged"], gate2s1_tree=ro["gate2s1_tree"], gate2s2_tree=ro["gate2s2_tree"],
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
