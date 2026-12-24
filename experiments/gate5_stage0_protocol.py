"""Freeze the Gate 5 Stage 0 (D-104) protocol; written and committed before any GPU work."""
from pathlib import Path
import os
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate5_stage0_common as c  # noqa: E402

PROTOCOL = dict(
    gate=c.GATE, decision=c.DECISION, status="frozen", branch="multi-models", mode="dense-only, zero-tuning probe",
    asks=["Do the official datasets, prompts and scorers work?", "Is dense accuracy above the floor?", "How long are the answers compared with L*?", "What will Stage 1 cost?"],
    budget_hours=dict(target=c.TARGET_HOURS, soft=c.SOFT_CUTOFF_HOURS, watchdog=c.WATCHDOG_HOURS, hard=c.HARD_CAP_HOURS),
    sealed=["AIME26", "RULER-4K (its own generation seed)", "GraphWalks-45K parents"], native_sampler=True, seed=c.SEED,
    dense_arms=c.DENSE, dg_flags=dict(FA4_LOCAL_FIX=1, FIX_51994=1), caps=c.CAPS, windows=c.WINDOW, thinking=dict(math=True, lcb=True, aime=True, lbv1=False),
    panels=dict(math="25 items, 5 per level", aime="first 5 of each year in file order; LLaDA: the first 5 of the interleaved list (3 of 2024, 2 of 2025)", lcb="15 items, 5 per difficulty, release_v6 problems from 2024-08-01",
                lbv1="16 items, the median-length item per task, chat template", lbv1_raw="5 of them again without chat template, as official pred.py sends them (plumbing and cost only)"),
    timing=dict(items="first level-4 and level-5 math item, first medium and hard code item, gov_report item", cap=c.TIMING_CAP, arms=dict(stable=c.STABLE, sota=c.MAGE, sota_longbench=c.SPARSED),
                use="step-time ratio to dense for the cost projection; outputs are never scored and nothing is tuned",
                note="paper_k1024_d2 is MAGE k = 1024 with two dense layers, the paper setting registered for SDAR / LLaDA since Gate 2S-1"),
    cost_model="item cost = prefill(P) + N * step(L); step(L) linear in L, fitted per model and arm on this probe and on earlier runs with the same runner",
    aime_rule="include AIME 24+25 if fewer than half of the thinking model's MATH-500 answers reach 4K tokens and AIME answers are clearly longer (roadmap rule)",
    small_n="n = 25 / 15 / 10 / 16 per model: accuracy is a floor check, not a result",
    order=["DiffusionGemma dense", "DiffusionGemma timing", "SDAR", "LLaDA", "release", "scoring and report on the CPU"])

if __name__ == "__main__":
    os.umask(0o022)
    assert not c.PROTOCOL.exists(), "already frozen; a change needs an amendment file"
    c.write_public(c.PROTOCOL, dict(PROTOCOL, utc=c.utc(), read_only=c.read_only_clean(), probe_manifest_sha256=c.hsh((c.STUDY / "cohorts/probe_manifest.json").read_text()), **c.git_identity()))
    print("frozen", c.rel(c.PROTOCOL))
