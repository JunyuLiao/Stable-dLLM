"""Freeze the Gate 5 Stage 1B (D-108) protocol before any GPU work."""
from __future__ import annotations

import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments import gate5_stage1b_common as c  # noqa: E402

PROTOCOL = dict(
    gate=c.GATE,
    decision=c.DECISION,
    relocation_decision=c.RELOCATION_DECISION,
    status="frozen",
    branch="mpk/gate5-stage1b",
    hostname=c.HOSTNAME,
    gpu_uuid=c.GPU_UUID,
    runtime_mode="direct_cuda_default_mode",
    pin_overlay=c.PIN_OVERLAY,
    stage1a_basis="b0c202c33",
    study_goal="Verify Stage 1A engine accuracy parity on exposed RULER-32K dev26 & DG FULL, calibrate ONE universal Option A k_min floor on exposed dev cohorts, finalize DiffusionGemma LongBench-v1 prompt plumbing & p_bos-gating, evaluate live-batch synchronized refresh, and freeze stage2_frozen_spec.json.",
    models=dict(sdar="SDAR-8B-Chat-b32", llada="LLaDA2.2-mini", dg="DiffusionGemma-26B-A4B-it"),
    budget_hours=dict(target=list(c.TARGET_HOURS), soft_cutoff=c.SOFT_CUTOFF_HOURS, watchdog=c.WATCHDOG_HOURS, hard=c.HARD_CAP_HOURS),
    scope="EXPOSED DEV SPLITS ONLY (RULER-32K dev26, DG RULER-32K dev10 from Gate 2S-2, Gate 2J LongBench-v1 150/150/80, Stage 0 LongBench-v1 probe16 strictly for Check 3A, Gate 2K live32k prompts strictly for Check 4 timing). ZERO MATH-500, LiveCodeBench, unexamined LongBench-v1, AIME, RULER-4K seed 20261215, or GraphWalks parents.",
    checks=dict(
        check1_parity=dict(
            sdar_llada="Stage 1A B=8 compiled engine vs audited reference runner & historical Gate 2M/1.15 records on ruler32k_dev26 across native_dense, a4b:c2:r4@95, fix@95, and all 6 SOTA arms (@paper_* + supported @nom95).",
            hard_gate="Zero systematic accuracy distortion across all arms, specifically verifying LLaDA Stable-dLLM and SDAR FlashBlock.",
            dg="DG FULL (vllm + native layers) vs DG PIECEWISE & Gate 2S-2 reference on 10 exposed DG RULER-32K items across dense, allkept_fa4, a2:carry:r4@95, fix@95.",
        ),
        check2_option_a=dict(
            rule="keep = max(1 - s, k_min / L), mapped zero-launch-cost into tile_budget table entry",
            grid=dict(k_min_tokens=[0, 1024, 1536, 2048], skip_levels=[0.85, 0.90, 0.95]),
            cohorts=dict(sdar="lbv1_exposed_dev (150) + ruler32k_dev26 (26)", llada="lbv1_exposed_dev (150) + ruler32k_dev26 (26)", dg="lbv1_exposed_dev (80)"),
            timing_1755mhz=dict(sdar=["8x8K", "8x16K", "8x32K"], llada=["8x8K", "8x16K", "8x32K", "4x128K"], dg=["1x8K", "1x16K", "1x32K", "1x128K"]),
            selection_rule="Select ONE single universal k_min across all 3 models for Track 1 long-context serving that recovers SDAR 8K-16K repo-code loss cleanly (delta vs dense within ~1-2 pp at s=90%-95%) while keeping 32K-128K physical skip and latency essentially identical to k_min=0. Track 2 (MATH-500 / LiveCodeBench) stays locked at k_min=0, fixed 50% skip (+75% on DG LCB).",
        ),
        check3_dg_polish=dict(
            check3a="Test official THUDM/LongBench per-task prompt formatting (chat on 11 tasks, raw completion on trec/triviaqa/samsum/lcc/repobench-p) across all 3 models on Stage 0 probe16, and verify DG empty-turn fix (goal: 0/16 empty turns).",
            check3b="Compare BOS-0 folding ON vs OFF vs p_bos > 0.10 gating on DG lbv1_exposed_dev (80) and SDAR/LLaDA ruler32k_dev26 (26). Keep rule: keep p_bos-gating or BOS OFF ONLY for a clear, clean dev win at zero launch cost and zero harm to SDAR/LLaDA; otherwise keep unconditional zero-copy BOS-0 folding.",
        ),
        check4_batch_sync=dict(
            variants=["unsync (independent per-request r=4)", "sync_align_ongoing (ongoing refreshes aligned to pass_idx % 4 == 0, new blocks refresh immediately)", "sync_defer_to_phase (ongoing + new block >= 2 deferred as DENSE until pass_idx % 4 == 0)"],
            accuracy="ruler32k_dev26 (B=8 slots) on SDAR & LLaDA",
            timing="Locked 1755 MHz live 8x32K decode on live32k prompts (0 timed captures, paced + continuous)",
            keep_rule="Keep ONLY if dev26 accuracy stays within +-0.5 pp of unsynchronized AND live 8x32K equal-step speedup improves materially (>= +10% on SDAR 8x32K); otherwise retain independent per-request refresh.",
        ),
    ),
    dg_flags=dict(FA4_LOCAL_FIX=1, FIX_51994=1),
    gpu_policy="Polite GPU coordination on mpk (254): never disturb permanently resident rootless container PID 3486684 or any peer GPU workload; wait until 2 consecutive passive nvidia-smi checks 60s apart show 0% util, <=4000 MiB used, no non-resident compute apps, and no active peer GPU worker; hold advisory lock /tmp/dllm_gpu_GPU-c7326dfa-a04b-3ff0-9345-8442439e70ba.lock in direct_cuda_default_mode (Default compute mode, no MPS); lock/reset SM clocks (-lgc 1755 / -rgc) around every timed pass; verify clean release (Default / 0% util / 0 own CUDA apps / memory_used_mib <= pre_run_resident_mib + 64 / 0 ECC / -rgc rc 0).",
)


if __name__ == "__main__":
    os.umask(0o022)
    assert not c.PROTOCOL.exists(), "Stage 1B protocol already frozen; changes require a dated protocol addendum"
    assert c.BASELINE.exists(), "capture read_only_baseline.json via gate5_stage1b_common.py baseline first"
    c.write_public(c.PROTOCOL, c.scrub_paths(dict(PROTOCOL, utc=c.utc(), read_only=c.read_only_clean(), **c.git_identity())))
    print("frozen", c.rel(c.PROTOCOL))
