"""Freeze the Gate 2K protocol (written and committed before any GPU work). ``python experiments/gate2k_protocol.py``."""
from pathlib import Path
import os
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2k_common as c  # noqa: E402
from experiments import gate2k_dg as dg  # noqa: E402
from experiments import gate2k_live as live  # noqa: E402
from experiments import gate2k_replay as rp  # noqa: E402
from experiments import gate2k_report as rep  # noqa: E402
from experiments import gate2k_roofline as rf  # noqa: E402

PROTOCOL = dict(
    gate="2K", decision="D-099", status="frozen", branch="multi-models",
    asks="Which theory claims of the Stable-dLLM paper survive measurement, and what does the repaired live timing show?",
    budget_hours=dict(target=c.TARGET_HOURS, last_new_job=c.SOFT_CUTOFF_HOURS, watchdog=c.WATCHDOG_HOURS, hard=c.HARD_CAP_HOURS),
    data="every cohort was opened by an earlier gate, so all results are diagnostics on previously examined items; sealed material stays closed",
    sealed=["AIME26", "RULER-4K (its own generation seed)", "GraphWalks-45K parents", "GraphWalks-90K untouched reserve rows"],
    locked_method=c.LOCKED, production_method_changed=False, native_sampler=True,
    timing=dict(lock_mhz=c.LOCK_MHZ, rule="median of synchronized bursts of at most 50 ms; bursts below the lock are discarded; no graph capture or "
                "compile while timing; live runs below the lock are repeated and only at-lock runs are reported", mps=True),
    keep_or_kill=rep.CRITERIA, bootstrap=dict(draws=c.BOOT_DRAWS, seed=c.BOOT_SEED, unit="item; RULER differences are resampled within task"),
    stage1=dict(
        roofline=dict(cells={p: len(rf.cells(p)) for p in ("main", "few", "dg")}, blocks=rf.BLOCKS, groups=rf.GROUPS, lengths=rf.LENGTHS,
                      kv_heads=rf.KV_FULL, note="64 KV heads so that one separate pass already fills the GPU, as the formula assumes; 'few' (8 KV heads) and "
                      "'dg' (width 512) are checks outside the fit"),
        live=dict(arms=live.ARMS, blocks=8, lengths=[16384, 32768], batches=[1, 8], step_cost_snapshots=live.SNAPSHOTS, idle_gaps_ms=[1e3 * g for g in live.GAPS],
                  prompts_32k="LongBench v1 government reports joined under the official template, middle-truncated, never scored",
                  prefill="exact block-causal prefill, 512 rows per model pass"),
        adakv=dict(arm="fm_fp8", against="geo_fp8", skip=.95, cohorts=["RULER-32K dev26", "RULER-32K n = 130 if time allows"]),
        mage=dict(arm="mage_sparse_first_matched", against="recorded sota:mage@nom50_d2", items=164, rule="equal prefix rows read per block at the recorded 3.49 calls per block"),
        c2=dict(arms=rp.C2_ARMS, dg_arms=dg.C2_ARMS, max_calls=rp.MAX_CALLS, dg_blocks=dg.C2_BLOCKS, dg_calls=dg.C2_CALLS,
                definitions=dict(false_reject="dense accepts, sparse does not, same input state", wrong_accept="sparse accepts a token that is not the dense top token",
                                 stale="map chosen at the first call of the block and never refreshed"))),
    stage2=dict(keys=dict(arms=["geo_fp8", "geo_bf16"], cohort="RULER-32K dev26"), dg_closed=dict(arms=dg.CLOSED, cohort="GW-45K dev15", budget_tiles=64),
                dg_factorial=dict(arms=dg.FACTOR, cohort="LongBench-v2 strat60, 20 short items", budget="prefix_budget at 90% for all eight arms"),
                observations=dict(layers=rp.OBS_LAYERS, dg_layers=dg.GLOBAL, calls=rp.OBS_CALLS, blocks=rp.OBS_BLOCKS, caps=[str(x) for x in rp.CAPS],
                                  sharpest_heads="the eighth of the heads with the largest single prefix-tile probability")),
    stage3=dict(sdar_code_items=dict(arms=["a4b:c2:r4@90", "a4b:c2:r4@85"], items=65), masked_rows=dict(arms=["geo_fp8_masked", "geo_fp8_r1", "geo_fp8_r1_masked", "geo_bf16_r1"],
                cohort="RULER-32K dev26"), drift="dz_std against |omega(t) - omega(t0)|, t = 1..8"),
    parity="each closed-loop run must first reproduce recorded outputs of an earlier gate (SDAR, LLaDA) or of the frozen arm in the same process (DiffusionGemma)",
    order=["roofline", "live", "adakv + mage", "same-state replay", "allocator keys, beta, factorial, observations", "code, masked rows, drift"],
)

if __name__ == "__main__":
    os.umask(0o022)
    assert not c.PROTOCOL.exists(), "already frozen; a change needs an amendment file"
    c.write_public(c.PROTOCOL, rep.clean(dict(PROTOCOL, utc=c.utc(), read_only=c.read_only_clean(), **c.git_identity())))
    print("frozen", c.rel(c.PROTOCOL))
