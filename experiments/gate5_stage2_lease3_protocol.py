"""Gate 5 Stage 2, Lease 3 (D-117): write the frozen protocol (once, before any generation; CPU only)."""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json  # noqa: E402
import sys  # noqa: E402

from experiments import gate5_stage2_lease3_common as c  # noqa: E402

SOTA_SETTINGS = {                                           # constructor calls of ``gate1_15_sota`` as frozen in Gates 2S-2 (long prompts) and 2S-3 (short prompts)
    "sota:mage@paper_k1024_d5": "DensePrefixLayers(Mage(k_tokens=1024), dense_layers=(5,))", "sota:mage@paper_k512_d5": "DensePrefixLayers(Mage(k_tokens=512), dense_layers=(5,))",
    "sota:sparse_d@paper_r30": "SparseD(rho=0.30, block=128)", "sota:sparse_d@nom95": "SparseD(rho=0.05, block=128)", "sota:sparse_d@paper_short": "SparseD(rho=0.50, block=32)",
    "sota:step_dllm@paper_d4": "StepDLLM(rho=0.90, delta=4, block=16, k_min=1)", "sota:step_dllm@nom95": "StepDLLM(rho=0.95, delta=10, block=16, k_min=1)",
    "sota:step_dllm@paper_short": "StepDLLM(rho=0.50, delta=4, block=16, k_min=1)", "sota:flashblock@tau2": "FlashBlock(tau=2)",
    "sota:risa@paper_def": "Risa(rho=0.5, block=256, cap_pages=512, cold_pages=128, page=16)", "sota:blasst@paper_cal70": "Blasst(c = alpha exp(0.70 beta))",
    "sota:blasst@cal95": "Blasst(c = alpha exp(0.95 beta))", "sota:blasst@paper_cal50": "Blasst(c = alpha exp(0.50 beta))"}


def body():
    manifest = c.read(c.MANIFEST)
    panels = {}
    for name, s in c.PANELS.items():
        m = manifest["cohorts"][s["cohort"]]
        panels[name] = dict({k: v for k, v in s.items() if k != "arms"}, arms={k: list(v) for k, v in s["arms"].items()}, k_min_tokens=c.K_MIN[s["track"]], cohort_sha256=m["file_sha256"],
                            item_order_sha256=m["item_order_sha256"], longest_prompt_plus_output=m["longest_prompt_plus_output"], middle_truncated=m["middle_truncated"])
    return dict(
        status="frozen", gate=c.GATE, decision=c.DECISION, lease="lease3", utc=c.utc(), **c.git_identity(), host=c.host_identity(), base_commit="4235a31f7 (Stage 2 Lease 1)",
        runtime=dict(interpreter="ljy_dlm Python 3.12 with the pinned v31 package overlay", engine="vLLM, one request at a time, layers = vLLM's own (sparse.backbone = None) for every accuracy panel",
                     processes=["FULL graph build: controls and Stable-dLLM", "PIECEWISE build: published methods, after a check that its dense outputs equal those of the FULL build"],
                     flags=dict(FIX_51994=1, FA4_LOCAL_FIX=1), softmax_block_sizes="fixed (gate5_stage1a_dg.fix_softmax_blocks)", ranks_per_unit=640,
                     gpu="driver default clocks for accuracy, 1755 MHz lock for timing; EXCLUSIVE_PROCESS plus private MPS for the whole lease"),
        frozen_method=dict(schedule=c.STABLE, meaning="first canvas: tiles are selected at calls 1, 5, 9, ...; every later canvas: call 1 reuses the last map of the canvas before, then tiles are selected at calls 2, 6, 10, ...",
                           track1=dict(skip=[.95, .90, .85], k_min_tokens=1536), track2=dict(skip=[.50, .75], k_min_tokens=0), keep="max(1 - skip, k_min / length)", bos_fold="unconditional",
                           layers="the five GLOBAL layers 5, 11, 17, 23, 29; LOCAL layers stay dense"),
        published_methods=SOTA_SETTINGS, blasst_constants=dict(alpha=c.BLASST_ALPHA, beta=c.BLASST_BETA, rule="lambda = min(1, alpha exp(beta s) / length)"),
        decoding="native sampler, acceptance, re-noising, self-conditioning and stopping rule; at most 48 calls per canvas of 256 tokens; temperature schedule unchanged; request seed 42 for every arm",
        panels=panels, subsampling="none", output_caps=dict(lcb_v6=c.LCB_CAP, ruler="official per-task limits"),
        deviations_from_the_handoff=[
            "RULER-128K prompts are cut to 131072 - max_gen - 512 tokens, not 131072 - max_gen: 64 prompts instead of 60. vLLM shortens a canvas that would pass the end of the window and pads it, so the "
            "native stopping test cannot fire there, and the sparse path does not run on a shortened canvas. Gate 2S-2 kept the same 512 tokens free. A diagnostic on four prompts "
            "(ruler128k_literal_limit_probe.json, not scored) measures native decoding under the literal limit.",
            "RULER-128K cannot be compared with Gate 2S-2 item by item: that gate ran 65 other prompts of the same tasks and length. The audit compares panel means there and is labelled so. RULER-32K is the same 130 prompts.",
            f"The published arms stop starting at {c.SOFT_CUTOFF_HOURS - c.TIMING_RESERVE_HOURS:.1f} h so that the timing suite fits before the limits. Arms still missing then run after the timing suite if time is left; "
            "otherwise they are listed in resume_state.json. No arm is reported on a part of its items."],
        diagnostics=dict(literal_limit_probe="4 prompts of RULER-128K under the literal limit, native_dense, never scored", build_parity="10 items each of RULER-32K and LiveCodeBench"),
        timing=dict(lock_mhz=c.LOCK_MHZ, live_arms=list(c.LIVE_CORE), live_geometries={m: [f"{b}x{n}" for b, n in v] for m, v in c.LIVE.items()}, live_tokens=256, k_min_tokens=1536,
                    pareto_geometries={m: [f"{b}x{n}" for b, n in v] for m, v in c.PARETO_CELLS.items()}, pareto_published_arms=list(c.LIVE_SOTA),
                    composed="sum over the passes of a decode of the replay cost of that kind of pass; the replays use up to 4 recorded states per kind, drawn from the middle of the same decode, with at most 10% "
                             "end-of-text tokens in the live blocks",
                    live="device time of a decode with rests between passes (clock at the lock) plus host time of the same decode without rests",
                    dg=dict(layers=["native", "vllm"], prompt_lengths=list(c.DG_LENGTHS), arms=["native_dense", "allkept_fa4", *(f"{c.STABLE}@{round(100 * s)}" for s in c.DG_SKIPS)], k_min_tokens=1536),
                    dg_published="attention of the five GLOBAL layers on the same FlashAttention-4 kernel with the read share recorded in the accuracy panel, plus one exact key scan per selecting call; ranking is not charged",
                    rule="0 graph captures and compilations inside timed work; a burst or decode below the lock is repeated, and what remains below it is reported"),
        statistics=dict(headline=dict(ruler="mean over the 13 tasks of the task means", lcb="pass@1 over the 175 problems"), difference="paired by item, first arm minus comparator",
                        interval=f"95% percentile bootstrap, {c.BOOT_DRAWS} draws, seed {c.BOOT_SEED}; items resampled within tasks (RULER) or difficulties (LiveCodeBench)",
                        family="one Holm family per panel: every Stable-dLLM arm against native_dense and every published arm of that panel",
                        wording="a difference whose interval contains 0 is 'not resolved', not 'equal'"),
        guards=c.GUARDS, limits_hours=dict(target=list(c.TARGET_HOURS), soft=c.SOFT_CUTOFF_HOURS, worker_stop=c.WATCHDOG_HOURS, hard=c.HARD_CAP_HOURS, reserved_for_timing=c.TIMING_RESERVE_HOURS),
        sealed_or_out_of_scope=dict(sealed=["AIME26", "RULER-4K seed 20261215", "GraphWalks-45K parents"], path_markers=list(c.SEALED),
                                    not_run=["GraphWalks", "AIME", "LongBench-v2", "HumanEval", "DG MATH-500", "DG LongBench-v1", "SDAR and LLaDA accuracy panels"]),
        examined_before="the 130 RULER-32K prompts were run in Gate 2S-2 and Lease 1, the 130 RULER-128K problems in Lease 1; two LiveCodeBench problems were in the Stage 0 probe. Method settings were frozen before this lease.")


def main():
    assert sys.argv[1:] == ["freeze"] and not c.PROTOCOL.exists(), "usage: gate5_stage2_lease3_protocol.py freeze (once)"
    os.umask(0o022)
    c.cpu_env()
    c.tripwire("protocol")
    b = body()
    assert b["git_commit"].startswith(c.BASE_COMMIT)
    c.write_public(c.PROTOCOL, c.scrub_paths(b))
    c.save_tripwire()
    print(json.dumps({k: b[k] for k in ("status", "git_commit", "limits_hours")}), c.sha(c.PROTOCOL)[:16])


if __name__ == "__main__":
    main()
