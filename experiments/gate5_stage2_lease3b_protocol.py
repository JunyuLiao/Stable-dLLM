"""Gate 5 Stage 2, Lease 3B (D-120): write the frozen protocol (once, before any generation; CPU only)."""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json  # noqa: E402
import sys  # noqa: E402

from experiments import gate5_stage2_lease3b_common as c  # noqa: E402
from experiments.gate5_stage2_lease3_protocol import SOTA_SETTINGS  # noqa: E402


def body():
    lease3 = c.read(c.LEASE3 / "protocol/lease3_protocol.json")
    panel = lease3["panels"][c.PANEL]
    assert tuple(panel["arms"][c.PIECEWISE][-4:]) == c.ARMS and panel["cohort_sha256"] == c.sha(c.c3.RENDERED / f"{c.PANEL}.tokens.json"), "not the prompts or the arms of Lease 3"
    return dict(
        status="frozen", gate=c.GATE, decision=c.DECISION, lease="lease3b", utc=c.utc(), **c.git_identity(), host=c.host_identity(), base_commit=c.BASE_COMMIT,
        purpose="the four published arms of DiffusionGemma's LiveCodeBench panel that Lease 3 did not reach on host 126",
        panel={x: panel[x] for x in ("cohort", "kind", "label", "n", "track", "thinking", "cohort_sha256", "item_order_sha256", "longest_prompt_plus_output")}, arms=list(c.ARMS),
        arms_taken_from_lease3=list(c.LEASE3_ARMS), settings={a: SOTA_SETTINGS[a] for a in c.ARMS}, blasst_constants=lease3["blasst_constants"], decoding=lease3["decoding"], output_cap=c.c3.LCB_CAP, subsampling="none",
        runtime=dict(engine="one vLLM PIECEWISE build, one request at a time, vLLM's own layers", flags=dict(FIX_51994=1, FA4_LOCAL_FIX=1), softmax_block_sizes="fixed (gate5_stage1a_dg.fix_softmax_blocks)",
                     gpu_memory_utilization=c.GPU_MEMORY_UTILIZATION, kv_cache_gib=6, ranks_per_unit=640, implementation="Lease 3's functions, imported and re-pointed in memory", interpreter=lease3["runtime"]["interpreter"]),
        cross_host_gate=dict(before="the first of the four arms, in the same build", dense=dict(arm="native_dense", items=c.PARITY_DENSE_ITEMS, equal=["output_sha256", "N", "T"], reference="Lease 3 full_vs_piecewise_parity.json"),
                             sparse=dict(arm=c.PARITY_SPARSE_ARM, items=list(c.PARITY_SPARSE_ITEMS), equal=list(c.PARITY_SPARSE_FIELDS), reference="Lease 3 public per-item file"),
                             rule="any difference stops the lease before the first arm; there is no tolerance"),
        checks_per_arm=["175 of 175 items, each once", "0 CUDA graph captures inside requests", "0 layer calls with values that are not finite", "eligible tiles of the route == tiles counted by the runtime",
                        "layer calls of the route == 5 N"],
        scorer=dict(grader="official LiveCodeBench check_correctness, one bwrap sandbox per problem without network", grader_commit="28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24", metric="pass@1 over 175 problems"),
        statistics=dict(difference="paired by problem, Stable-dLLM arm minus comparator", interval=f"95% percentile bootstrap, {c.BOOT_DRAWS} draws, seed {c.BOOT_SEED}, problems resampled within difficulties",
                        family="Holm over the 14 comparisons of the panel: two Stable-dLLM arms against native_dense and the six published arms", wording="a difference whose interval contains 0 is 'not resolved', not 'equal'"),
        limits_hours=dict(target=list(c.TARGET_HOURS), soft=c.SOFT_CUTOFF_HOURS, worker_stop=c.WATCHDOG_HOURS, hard=c.HARD_CAP_HOURS, clock="only reservations named lease3b*; Lease 3's 11.374 h are added in a second figure"),
        timing="none: no speed is measured or claimed; wall times in the per-item files are logs",
        exception_to_one_host_per_panel="AGENTS.md wants all arms of a panel on one host. D-120 allows this split because the panel reports accuracy and read counts only, and only after the check above passed.",
        sealed_or_out_of_scope=dict(sealed=["AIME26", "RULER-4K seed 20261215", "GraphWalks-45K parents"], not_run="everything except the four arms and the 12 requests of the check"))


def main():
    assert sys.argv[1:] == ["freeze"] and not c.PROTOCOL.exists(), "usage: gate5_stage2_lease3b_protocol.py freeze (once)"
    os.umask(0o022)
    c.cpu_env()
    c.tripwire("protocol")
    c.write_public(c.PROTOCOL, c.scrub_paths(body()))
    c.save_tripwire()
    b = c.read(c.PROTOCOL)
    print(json.dumps({k: b[k] for k in ("status", "git_commit", "host", "limits_hours")}), c.sha(c.PROTOCOL)[:16])


if __name__ == "__main__":
    main()
