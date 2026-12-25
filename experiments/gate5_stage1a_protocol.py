"""Freeze the Gate 5 Stage 1A (D-106) protocol; written and committed before any GPU work."""
from pathlib import Path
import os
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate5_stage1a_common as c  # noqa: E402

PROTOCOL = dict(
    gate=c.GATE, decision=c.DECISION, status="frozen", branch="multi-models", method_tuning="none",
    study_goal="How fast can the kernels and the shared decode backbone be made on one H100, for dense decoding and Stable-dLLM alike, without changing what they compute?",
    models=dict(sdar="SDAR-8B-Chat-b32", llada="LLaDA2.2-mini", dg="DiffusionGemma-26B-A4B-it"),
    budget_hours=dict(target=c.TARGET_HOURS, soft_convergence_check=c.SOFT_CUTOFF_HOURS, watchdog=c.WATCHDOG_HOURS, hard=c.HARD_CAP_HOURS),
    scope="synthetic states and prompts that earlier gates already examined; no official test-set evaluation",
    sealed=["AIME26", "RULER-4K (its own generation seed)", "GraphWalks-45K parents"],
    method=dict(sdar_llada="a4b:c2:r4 and fix@95 as locked by Gate 2J", dg="a2:carry:r4 as locked by Gate 2J",
                k_min="keep = max(1 - s, k_min / L); a table entry of the pass, no extra launch; k_min = 0 must be bit-identical to the frozen selection"),
    geometries=dict(sdar=c.CELLS["sdar"], llada=c.CELLS["llada"], dg=c.CELLS["dg"], consumer=dict(batch=[1, 4, 8], length=[32768, 65536, 131072], skip=[.7, .9, .95])),
    parity=dict(
        selection="0 mismatches of log masses, kept tiles and work tables against the frozen Triton chain",
        store="K, V and FP8 rows in the cache equal to the model code's operations",
        products="matrix products and attention: cosine >= 0.99999 against FP32 / FP64 and an error no more than 10% above the existing kernel's error on the same input",
        sampler="0 token, step-count and random-draw differences against the publishers' rules",
        dg="identical outputs of FULL, PIECEWISE and the frozen sparse path at identical step counts",
        full_model="one full step on real states: predicted tokens and confidences against the existing engines, next to the noise of the existing engine when only the batch shape changes"),
    timing=dict(clock_mhz=c.LOCK_MHZ, rule="bursts of at most 50 ms after 150 ms idle gaps; a burst that leaves the clock lock is repeated; medians over rounds in random order",
                captures="graph captures and kernel compilations are counted and must be 0 inside timed sections",
                before="the best variant per pass of Gate 2J, measured again in this lease", after="the native stack"),
    fairness=["every change of the shared backbone serves dense decoding and Stable-dLLM through the same code path",
              "dense keeps the fastest attention kernel we have",
              "other methods get the fastest implementation available to us (official kernels where they exist, native scans otherwise)"],
    keep_rule="a change stays only if it passes its parity checks and lowers locked-clock time; everything else is removed from the code and recorded in exploration_log.md",
    stop_rule="stop when all six objectives are final (or at a shown hardware limit) and two rounds in a row give < 1% full-model gain on all three models",
    stage2_parity="compiled runner against the audited runner on Stage 0 probe items (MATH-500: 5, LongBench-v1: 4 tasks, LiveCodeBench: 3); differences are reported next to the audited runner's own sensitivity to BF16 rounding; outputs are not scored",
    dg_flags=dict(FA4_LOCAL_FIX=1, FIX_51994=1),
    gpu="reservation after two idle checks 60 s apart; other users' jobs are never touched; clocks are reset at release")

if __name__ == "__main__":
    os.umask(0o022)
    assert not c.PROTOCOL.exists(), "already frozen; a change needs an amendment file"
    c.write_public(c.PROTOCOL, dict(PROTOCOL, utc=c.utc(), read_only=c.read_only_clean(), **c.git_identity()))
    print("frozen", c.rel(c.PROTOCOL))
