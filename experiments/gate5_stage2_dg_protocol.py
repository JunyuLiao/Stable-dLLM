"""Gate 5 Stage 2 — Lease 2 (CPU only): snapshot read-only baseline hashes and freeze ``lease2_protocol.json``."""
from __future__ import annotations

import os
if "CUDA_VISIBLE_DEVICES" not in os.environ and __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments import gate5_stage2_dg_common as c  # noqa: E402


def build_protocol() -> dict:
    bl = c.blasst_constants()
    stage1b = c.read(c.STAGE1B_SPEC)
    return dict(
        gate=c.GATE,
        decisions=list(c.DECISIONS),
        status="frozen",
        hostname=c.HOSTNAME,
        gpu_uuid=c.GPU_UUID,
        branch=c.git("branch", "--show-current"),
        git_commit=c.PARENT_COMMIT,
        git_commit_full=c.git("rev-parse", "HEAD"),
        pushed=False,
        model=dict(name="DiffusionGemma-26B-A4B-it", canvas_length=c.CANVAS, max_denoising_steps=48,
                   max_model_len=c.CONTEXT, global_layers=list(c.GLOBAL_LAYERS), total_layers=c.N_LAYERS),
        backbone_parity_rule=dict(
            rule="100% bit-exact matched vLLM layers across Process 1 (FULL vllm) and Process 2 (PIECEWISE vllm)",
            process1_mode="FULL",
            process1_layers="vllm",
            process2_mode="PIECEWISE",
            process2_layers="vllm",
            FIX_51994=1,
            FA4_LOCAL_FIX=1,
            fix_softmax_blocks=True,
            router_tie_break="lower_expert_index (e41850ccf)",
            native_layers_forbidden=True,
            parity_gate="10-item bit-exact SHA-256 hash parity on dg_math500 and dg_longbench_v1 (PIECEWISE dense == FULL dense)",
            gpu_memory_utilization=c.DG_GPU_MEM_UTIL,
            ranks=c.DG_RANKS,
        ),
        frozen_stage1b_spec=dict(
            source=c.rel(c.STAGE1B_SPEC),
            sha256=c.file_sha256(c.STAGE1B_SPEC),
            track1_k_min_tokens=stage1b["track1_long_context"]["k_min_tokens"],
            track2_k_min_tokens=stage1b["track2_reasoning_code"]["k_min_tokens"],
            bos_rule=stage1b["bos_rule"]["selected_bos_rule"],
            refresh_sync_rule=stage1b["refresh_sync_rule"]["selected_refresh_sync_rule"],
            dg_longbench_v1_format=stage1b["longbench_v1_prompt_rules"]["per_model_frozen_format"]["dg"],
        ),
        cohorts=dict(
            dg_math500=dict(
                n=500,
                unfiltered=True,
                source="HuggingFaceH4/MATH-500 (results/gate5_stage0_feasibility_20261224/private/data/math500.jsonl)",
                enable_thinking=True,
                max_new_tokens=c.MATH_CAP,
                seed=c.SEED,
                scorer="official math_verify (gate5_stage0_score.py logic)",
                arms_process1=list(c.MATH_FULL_ARMS),
                arms_process2=list(c.MATH_SOTA_ARMS),
                guardrail="native_dense empty_rate < 5% and accuracy in ~85-95% ballpark",
            ),
            dg_longbench_v1=dict(
                n=3750,
                tasks=16,
                unfiltered=True,
                source="THUDM/LongBench data.zip (16 official English+Code tasks)",
                enable_thinking=False,
                prompt_format="chat_no_prefill (DO NOT append <|channel>thought\\n<channel|>)",
                middle_truncation="131072 - max_gen",
                output_caps="official reference/LongBench/LongBench/config/dataset2maxlen.json",
                seed=c.SEED,
                scorer="official reference/LongBench/LongBench/metrics.py (first-line rule for trec/triviaqa/samsum)",
                arms_process1=list(c.LBV1_FULL_ARMS),
                arms_process2=list(c.LBV1_SOTA_ARMS),
                guardrail="native_dense empty_rate < 5% (first 100 & overall); allkept_fa4 within +-1.0 pp of native_dense and empty_rate < 5%",
            ),
        ),
        arm_specs=dict(
            dg_math500={a: c.arm_spec("dg_math500", a) for a in c.MATH_ARMS},
            dg_longbench_v1={a: c.arm_spec("dg_longbench_v1", a) for a in c.LBV1_ARMS},
        ),
        blasst_frozen_fit=bl,
        budget_hours=dict(
            target=list(c.TARGET_HOURS),
            soft_cutoff=c.SOFT_CUTOFF_HOURS,
            hard_safety=c.HARD_SAFETY_HOURS,
            hard_cap=c.HARD_CAP_HOURS,
        ),
        scope_exclusions=[
            "LiveCodeBench", "RULER-32K", "RULER-128K", "GraphWalks", "AIME24/25/26",
            "LongBench-v2", "HumanEval", "SDAR", "LLaDA",
            "SEALED: AIME26, RULER-4K seed 20261215, GW-45K parents",
        ],
        utc=c.utc(),
        read_only=c.read_only_clean(),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("baseline", "freeze", "all"), default="all", nargs="?")
    a = ap.parse_args()
    os.umask(0o022)
    c.private_dir(c.PRIVATE)
    c.private_dir(c.PRIVATE_CACHE)
    if a.cmd in ("baseline", "all"):
        if not c.BASELINE.exists():
            c.write_public(c.BASELINE, dict(
                c.read_only_state(),
                utc=c.utc(),
                hostname=c.HOSTNAME,
                gpu_uuid=c.GPU_UUID,
                **c.git_identity(),
                rule="snapshot taken before Gate 5 Stage 2 Lease 2 created any study output",
            ))
            print(f"wrote {c.rel(c.BASELINE)} (paths_checked={c.read(c.BASELINE)['paths_checked']})")
        else:
            print(f"exists {c.rel(c.BASELINE)}")
    if a.cmd in ("freeze", "all"):
        assert c.BASELINE.exists(), "capture read_only_baseline.json first"
        assert not c.PROTOCOL.exists(), "lease2_protocol.json already frozen; never edit a frozen protocol"
        proto = build_protocol()
        c.write_public(c.PROTOCOL, c.scrub_paths(proto))
        print(f"frozen {c.rel(c.PROTOCOL)} sha256={c.file_sha256(c.PROTOCOL)[:16]}")


if __name__ == "__main__":
    main()
