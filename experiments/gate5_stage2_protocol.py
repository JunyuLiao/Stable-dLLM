"""Gate 5 Stage 2 (D-112): write the frozen protocol of Lease 1 (once, before any generation; CPU only)."""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json  # noqa: E402
import sys  # noqa: E402

from experiments import gate5_stage2_common as c  # noqa: E402

CATEGORIES = {"Single-Doc QA": ("narrativeqa", "qasper", "multifieldqa_en"), "Multi-Doc QA": ("hotpotqa", "2wikimqa", "musique"),
              "Summarization": ("gov_report", "qmsum", "multi_news"), "Few-Shot": ("trec", "triviaqa", "samsum"),
              "Synthetic": ("passage_count", "passage_retrieval_en"), "Code": ("lcc", "repobench-p")}
STATISTICS = dict(
    headline=dict(ruler="mean over the 13 tasks of the task means", longbench="mean over the 16 tasks of the task means (the item mean is reported next to it)",
                  math="share of the 500 problems", lcb="pass@1 over the 175 problems"),
    difference="paired by item: Stable-dLLM arm minus comparator",
    interval="95% percentile bootstrap, 10,000 draws, seed 20261228; items are resampled within tasks (RULER, LongBench), within levels (MATH-500) or within difficulties "
             "(LiveCodeBench), and the statistic is the headline score",
    family="one Holm family per panel: every Stable-dLLM arm against native_dense and against every published arm of that panel; two-sided bootstrap p-values",
    flags="a panel is flagged if the best Stable-dLLM arm scores below the best published arm, if a published arm is at least as accurate at no more EffKV per canvas, or if a "
          "Stable-dLLM arm is more than 2 pp below dense decoding",
    wording="a difference whose interval contains 0 is 'not resolved', not 'equal'")


def main():
    assert sys.argv[1:] == ["freeze"] and not c.PROTOCOL.exists(), "usage: gate5_stage2_protocol.py freeze (once)"
    os.umask(0o022)
    c.cpu_env()
    c.tripwire()
    from experiments import gate5_stage2_arms as ar
    manifest = c.read(c.MANIFEST)
    identity = c.git_identity()
    assert identity["git_commit"].startswith("bbee47571"), "the campaign starts from the accepted Stage 1B commit"
    panels = {}
    for name, s in c.PANELS.items():
        m = manifest["cohorts"][s["cohort"]]["models"][s["model"]]
        panels[name] = dict(s, arms=list(s["arms"]), k_min_tokens=c.K_MIN[s["track"]], cohort_sha256=m["file_sha256"], item_order_sha256=m["item_order_sha256"],
                            longest_prompt_plus_output=m["longest_prompt_plus_output"], order_of_work="arms take turns on groups of requests" if s["shared"] else "arm after arm")
    models = ("sdar", "llada")
    arms = {m: {n: ar.describe(ar.build(n, m, 0)) for n in dict.fromkeys(c.RULER_ARMS + c.SHORT_ARMS)} for m in models}
    for m in models:
        for n in arms[m]:
            if ar.kind_of(n) == "stable":
                arms[m][n]["k_min"] = 0 if n.endswith("@50") else 1536
    body = dict(
        status="frozen", gate=c.GATE, decision=c.DECISION, lease="lease1", utc=c.utc(), **identity, host=c.host_identity(),
        base_commit="bbee47571 (Stage 1B accepted), fast-forward from b0c202c33 (Stage 1A)",
        runtime=dict(interpreter="ljy_dlm Python 3.12 with the pinned v31 package overlay (Torch 2.13)", engine="gate5_stage1a_engine, native Stage 1A kernels", graph_mode="CUDA graphs per arm",
                     gpu="GPU driver default clocks; EXCLUSIVE_PROCESS plus private MPS (scripts/gpu_reservation.py)",
                     kernel_sources_sha256=c.hsh("".join(c.sha(p) for p in sorted((c.REPO / "experiments/gate5_stage1a_kernels/csrc").iterdir())))),
        frozen_method=dict(track1=dict(schedule="a4b:c2:r4", skip=[.85, .90, .95], k_min_tokens=1536, keep="max(1 - skip, 1536 / length)", bos_fold="unconditional", refresh="every 4th step, per request"),
                           track2=dict(schedule="a4b:c2:r4", skip=[.50], k_min_tokens=0, bos_fold="unconditional", refresh="every 4th step, per request")),
        prompts=dict(longbench_v1=dict(sdar="all_chat", llada="official_lb: chat template on 11 tasks, plain text on trec, triviaqa, samsum, lcc, repobench-p"),
                     truncation="keep the first and last half of the prompt's tokens; limit = window - output limit", ruler="chat template + official answer prefix",
                     math500="problem + the step-by-step / boxed line, chat template", lcb_v6="official generic template"),
        output_caps=dict(math500=c.MATH_CAP, lcb_v6=c.LCB_CAP, longbench_v1="official dataset2maxlen.json", ruler="official per-task limits"),
        sampler="native block-diffusion samplers, greedy; SDAR threshold 0.9, LLaDA2.2 threshold 0.5 (unchanged)", panels=panels, arms=arms,
        stretch=dict(arms=list(c.STRETCH_ARMS), panels=["sdar_longbench_v1", "llada_longbench_v1"], condition="all 8 panels done with at least 1.5 h left before the soft limit"),
        subsampling="none", statistics=STATISTICS, longbench_categories={a: list(b) for a, b in CATEGORIES.items()}, guards=c.GUARDS,
        limits_hours=dict(target=list(c.TARGET_HOURS), soft=c.SOFT_CUTOFF_HOURS, worker_stop=c.WATCHDOG_HOURS, hard=c.HARD_CAP_HOURS),
        sealed_or_out_of_scope=dict(sealed=["AIME26", "RULER-4K seed 20261215", "GraphWalks-45K parents"], not_run=["GraphWalks", "AIME", "LongBench-v2", "SDAR LiveCodeBench", "HumanEval"],
                                    path_markers=list(c.SEALED)),
        notes=[
            "allkept_fa4 is Stable-dLLM's own path (selection, schedule, sparse attention) with every tile kept. Its attention kernel is Stage 1A's native Hopper kernel, like that of every "
            "other arm here, not the FlashAttention-4 build that carried this name in Gates 2A-2 and 2S-1.",
            "The first LLaDA / SDAR block pass of every arm after a graph capture is not timed; this lease makes no speed claims. wall_s is the time a request spends in its slot while up to 7 others run.",
            "The published methods run as re-implementations on one common engine with the settings frozen in Gate 2S-1; they are not the authors' code.",
            "Earlier records put native_dense on the 130 RULER-32K items at 67.22 (SDAR) and 89.15 (LLaDA). The handoff quotes about 65 and 91. The 3 pp guard compares with the records, and the report names both.",
            "60 of the 130 RULER-128K problems need more than 131,072 tokens under DiffusionGemma's tokenizer. They are rendered in full; Lease 3 has to decide how to run them."])
    assert manifest["cohorts"]["ruler128k_official130"]["models"]["dg"]["items_over_the_window"] == 60
    c.write_public(c.PROTOCOL, c.scrub_paths(body))
    print(json.dumps({k: body[k] for k in ("status", "git_commit", "limits_hours")}), c.sha(c.PROTOCOL)[:16])


if __name__ == "__main__":
    main()
