"""Gate 5 Stage 1B (D-108) Phase A (CPU only): read-only dev-cohort binding & zero-leakage verification.

Binds ONLY already-exposed dev cohorts (strictly ZERO MATH-500, LiveCodeBench, unexamined LongBench-v1, AIME,
RULER-4K seed 20261215, or GraphWalks parents items):

1. ``ruler32k_dev26`` (26 items each for SDAR & LLaDA): exact Gate 1.14 / Gate 1.8 / Gate 2M dev renders + gold.
2. ``dg_ruler32k_dev10`` (10 items for DG): exposed Gate 2S-2 ``dg_ruler32k`` items at fixed indices
   ``[0, 4, 5, 6, 7, 8, 9, 10, 11, 12]`` spanning 10 distinct tasks, plus historical Gate 2S-2 PIECEWISE scores.
3. ``lbv1_exposed_dev`` (150 items SDAR & LLaDA [85 summ + 65 code]; 80 items DG [55 summ + 25 code]): exact Gate 2J
   ``lbv1_conf.*`` renders + gold (SHA-256 verified against Gate 2J's frozen manifest).
4. ``lbv1_stage0_probe16`` (16 items × 3 models + 5 ``lbv1_raw`` items): exact Stage 0 probe renders + gold (SHA-256
   verified against Stage 0's manifest), strictly for Check 3A DG empty-turn / official prompt format plumbing.
5. ``live32k`` (24 exposed 32K prompts × 2 models): Gate 2K / Stage 1A live timing prompts for Check 4.

Never prints prompts, gold answers, token IDs, or generated text. Writes public ``cohorts/dev_cohort_binding.json``
(counts, lengths, hashes, historical reference summaries, zero-overlap proofs only).
"""
from __future__ import annotations

import os
if "CUDA_VISIBLE_DEVICES" not in os.environ and __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse  # noqa: E402
from collections import Counter  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments import gate5_stage1b_common as c  # noqa: E402

BINDING = c.COHORTS / "dev_cohort_binding.json"
RAW_TASKS = ("trec", "triviaqa", "samsum", "lcc", "repobench-p")
DG_EMPTY_THOUGHT = "<|channel>thought\n<channel|>"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def length_stats(lengths) -> dict:
    v = sorted(int(x) for x in lengths)
    q = lambda p: v[min(len(v) - 1, int(p * (len(v) - 1) + 0.5))]
    return dict(n=len(v), min=v[0], p25=q(0.25), p50=q(0.50), p75=q(0.75), max=v[-1], mean=round(sum(v) / len(v), 1))


# ------------------------------------------------------------------------------------------------ loaders (read-only)
def load_ruler32k_dev26(model: str):
    """Load exact Gate 2M / Gate 1.14 / Gate 1.8 exposed ``ruler32k_dev26`` (26 items) + private gold."""
    assert model in ("sdar", "llada")
    c.sealed_guard(f"{model}_ruler32k_dev26")
    if model == "sdar":
        path = c.REPO / "results/gate1_14_model3_sdar_onboard_20261209/private/rendered/ruler32k.json"
        raw = json.loads(path.read_text())
        render_sha = file_sha256(path)
    else:
        path = c.REPO / "results/gate1_bvsa_poc_20261128/study1d_freeze/attempt001/private/ruler32k_rendered.json"
        raw = json.loads(path.read_text())
        render_sha = file_sha256(path)
    gold = {r["id"]: dict(task_base=r["task_base"], outputs=list(r["outputs"])) for r in raw}
    rows = []
    for i, r in enumerate(raw):
        row = {k: v for k, v in r.items() if k in ("id", "prompt", "ids", "budget", "seed", "answer_prefix", "task")}
        row.setdefault("prompt", "")
        row.setdefault("answer_prefix", "")
        row.setdefault("seed", 42)
        row["_idx"] = i
        row["item_key"] = c.hsh(f"gate2m:{model}:{r['id']}")[:16]
        row["max_tokens"] = int(row["budget"])
        row["stratum"] = row["task"]
        row["_gold"] = gold[r["id"]]
        rows.append(row)
    assert len(rows) == 26 and [r["task"] for r in rows].count("cwe") == 2, f"unexpected dev26 layout for {model}"
    return rows, gold, render_sha


def load_dg_ruler32k_dev10():
    """Load 10 exposed DG RULER-32K items from Gate 2S-2 (fixed indices covering 10 distinct tasks) + gold + historical
    Gate 2S-2 scores & output digests."""
    cohort_path = c.GATE2S2 / "private/cohorts/dg_ruler32k.json"
    gold_path = c.GATE2S2 / "private/cohorts/dg_ruler32k.gold.json"
    manifest = c.read(c.GATE2S2 / "cohorts/cohort_manifest.json")["cohorts"]["dg_ruler32k"]
    assert file_sha256(cohort_path) == manifest["file_sha256"], "Gate 2S-2 dg_ruler32k render drifted"
    all_rows = json.loads(cohort_path.read_text())
    gold = json.loads(gold_path.read_text())
    rows = []
    for pos, idx in enumerate(c.DG_RULER32K_DEV10_IDX):
        r = dict(all_rows[idx])
        r["_orig_idx"] = idx
        r["_idx"] = pos
        r["item_key"] = manifest["order_item_keys"][idx]
        r["max_tokens"] = int(r.get("max_tokens", r.get("budget", 128)))
        r["budget"] = r["max_tokens"]
        r["stratum"] = r["task"]
        r["_gold"] = gold[r["id"]]
        rows.append(r)
    # Historical Gate 2S-2 reference scores & output digests on the exact same 10 items
    hist = {}
    for arm in ("dense_full_fix51994", "dense_piecewise", "allkept_fa4", "geo_2_disc-fast_at_95"):
        sc_map = json.loads((c.GATE2S2 / f"private/scores/dg_ruler32k__{arm}.json").read_text())["scores"]
        recs = c.load_jsonl(c.GATE2S2 / f"stage1_ruler32k/attempt001/dg_ruler32k/audit/{arm}/records.jsonl")
        items = []
        for pos, idx in enumerate(c.DG_RULER32K_DEV10_IDX):
            rec = recs[idx]
            ik = rec["item_key"]
            items.append(dict(
                pos=pos, orig_idx=idx, item_key=ik, task=rec["task"],
                score=float(sc_map[ik]["score"]), N=int(rec["N"]), C=int(rec["C"]), T=int(rec["T"]),
                output_sha256=rec["output_sha256"],
            ))
        hist[arm] = dict(
            n=len(items), mean_score=round(sum(x["score"] for x in items) / len(items), 4),
            items=items,
        )
    return rows, gold, file_sha256(cohort_path), hist


def load_lbv1_exposed_dev(model: str):
    """Load exact Gate 2J exposed ``lbv1`` items (150 SDAR/LLaDA [85 summ + 65 code], 80 DG [55 summ + 25 code])."""
    assert model in c.MODELS
    c.sealed_guard(f"{model}_lbv1_exposed_dev")
    manifest = c.read(c.GATE2J / "cohorts/lbv1_confirmation_manifest.json")["cohorts"][model]
    path = c.GATE2J / f"private/cohorts/lbv1_conf.{model}.json"
    gold_path = c.GATE2J / "private/cohorts/lbv1_conf.gold.json"
    assert file_sha256(path) == manifest["file_sha256"], f"Gate 2J lbv1.{model} drifted from manifest"
    raw = json.loads(path.read_text())
    gold = json.loads(gold_path.read_text())
    rows = []
    for i, r in enumerate(raw):
        row = dict(r)
        row.setdefault("prompt", "")
        row.setdefault("answer_prefix", "")
        row["_idx"] = i
        row["item_key"] = manifest["order_item_keys"][i]
        row["stratum"] = row["task"]
        row["max_tokens"] = int(row["budget"])
        row["_gold"] = gold[row["id"]]
        rows.append(row)
    expected_n = 80 if model == "dg" else 150
    assert len(rows) == expected_n, (model, len(rows), expected_n)
    return rows, gold, manifest["file_sha256"]


def load_lbv1_stage0_probe16(model: str, panel: str = "lbv1"):
    """Load Stage 0's 16 LongBench-v1 probe items (or 5 ``lbv1_raw`` items), strictly for Check 3A format plumbing."""
    assert model in c.MODELS and panel in ("lbv1", "lbv1_raw")
    c.sealed_guard(f"{model}_{panel}_stage0_probe")
    manifest = c.read(c.STAGE0 / "cohorts/probe_manifest.json")["panels"][panel][model]
    path = c.STAGE0 / f"private/cohorts/{panel}.{model}.json"
    gold_path = c.STAGE0 / f"private/cohorts/{panel}.gold.json"
    assert file_sha256(path) == manifest["file_sha256"], f"Stage 0 {panel}.{model} drifted from manifest"
    raw = json.loads(path.read_text())
    gold = json.loads(gold_path.read_text())
    rows = []
    for i, r in enumerate(raw):
        row = dict(r)
        row["_gold"] = gold[row["id"]]
        rows.append(row)
    return rows, gold, manifest["file_sha256"]


def load_live32k(model: str):
    """Load exposed 32K prompts used by Gate 2K / Stage 1A for locked-1755 MHz live 8x32K speed checks."""
    assert model in ("sdar", "llada")
    c.sealed_guard(f"{model}_live32k")
    path = c.GATE2K / f"private/cohorts/live32k.{model}.json"
    prompts = json.loads(path.read_text())
    return prompts, file_sha256(path)


# ------------------------------------------------------------------------------------------------ historical refs
def historical_dev26_refs():
    """Read historical audited reference scores on ``ruler32k_dev26`` from Gate 2M M4 (n=26), Gate 2M M2B (n=13),
    Gate 1.15 exposed_sota_sanity (n=26), and Gate 2H phase2 (n=26)."""
    out = dict(sdar={}, llada={})
    # Gate 2M M4 (26 items): allkept_fa4, geo_full (= fix@95), ablate_geo_nobos
    m4_csv = c.GATE2M / "final_report/attempt001/m4_unified_ablation.csv"
    with m4_csv.open() as f:
        for r in csv.DictReader(f):
            m = r["model"]
            if m in out and r["arm"] in ("allkept_fa4", "geo_full", "geo_frozen_ref", "ablate_geo_nobos"):
                out[m][f"gate2m_m4:{r['arm']}"] = dict(
                    n=int(r["n"]), accuracy=float(r["accuracy"]), N_over_C=float(r["N_over_C"]),
                    global_skip=float(r["global_skip"]), source="gate2m_m4",
                )
    # Gate 1.15 exposed_sota_sanity (26 items): sota:*@nom95 + sota:flashblock (SDAR)
    g115_csv = c.GATE115 / "final_report/attempt001/exposed_sota_sanity.csv"
    with g115_csv.open() as f:
        for r in csv.DictReader(f):
            if r["cell"] in ("sdar_ruler32k_95", "sdar_ruler32k_95_blasst", "llada_ruler32k_95"):
                m = r["model"]
                key = f"gate1_15:{r['arm']}"
                if r["cell"] == "sdar_ruler32k_95_blasst" and r["arm"] != "sota:blasst":
                    continue
                out[m][key] = dict(
                    n=int(r["n"]), accuracy=float(r["accuracy_item_mean"]),
                    N_over_C=float(r["N_over_C"]), physical_skip=float(r["physical_skip"]),
                    source=f"gate1_15:{r['cell']}",
                )
    # Gate 2H phase2 (26 items): a4b:c2:p20_r4, fix@95
    g2h_csv = c.REPO / "results/gate2h_dynamic_refresh_20261221/final_report/attempt001/phase2_live_refresh_results.csv"
    if g2h_csv.exists():
        with g2h_csv.open() as f:
            for r in csv.DictReader(f):
                if r.get("cohort") == "ruler32k" and r.get("model") in out and r.get("arm") in ("fix@95", "allkept_fa4"):
                    out[r["model"]][f"gate2h:{r['arm']}"] = dict(
                        n=int(r["n"]), accuracy=float(r["acc"]), source="gate2h_phase2",
                    )
    return out


def historical_lbv1_refs():
    """Read historical Gate 2J LongBench-v1 scores (SDAR/LLaDA 150 items, DG 80 items) for reference."""
    csv_path = c.GATE2J / "final_report/attempt001/stage2_multiblock_accuracy.csv"
    out = dict(sdar={}, llada={}, dg={})
    with csv_path.open() as f:
        for r in csv.DictReader(f):
            if r["panel"] in ("sdar_lbv1_unseen", "llada_lbv1_unseen", "dg_lbv1_unseen") and r["subset"] in ("all", "summarization", "code"):
                m = r["model"]
                sub_key = "code_completion" if r["subset"] == "code" else r["subset"]
                out[m].setdefault(r["arm"], {})[sub_key] = dict(
                    n=int(r["n"]), score=float(r["score"]), N_over_C=float(r["N_over_C"]), T=float(r["T"]),
                )
    return out


# ------------------------------------------------------------------------------------------------ DG prompt variants (Check 3A)
def render_stage0_probe_variants(model: str):
    """Build Check 3A prompt variants for ``lbv1_stage0_probe16`` (CPU-only, offline tokenizers).

    * For ``sdar`` / ``llada``:
      - ``all_chat``: exact Stage 0 ``lbv1`` chat-templated prompts on all 16 tasks.
      - ``official_lb``: official ``THUDM/LongBench`` rule — chat template on 11 QA/Summ/Synthetic tasks,
        raw completion (Stage 0 ``lbv1_raw``) on the 5 official completion/few-shot tasks
        ``(trec, triviaqa, samsum, lcc, repobench-p)``.
    * For ``dg``:
      - ``chat_empty_thought``: Stage 0 ``lbv1`` baseline (chat ``enable_thinking=False`` + ``<|channel>thought\\n<channel|>``).
      - ``chat_no_prefill``: Gemma 4 canonical ``enable_thinking=False`` WITHOUT empty-thought prefill.
      - ``official_empty_thought``: official ``THUDM/LongBench`` split (chat + empty-thought on 11 tasks, raw on 5 tasks).
      - ``official_no_prefill``: official ``THUDM/LongBench`` split (chat without prefill on 11 tasks, raw on 5 tasks).
    """
    chat_rows, _, _ = load_lbv1_stage0_probe16(model, "lbv1")
    raw_rows, _, _ = load_lbv1_stage0_probe16(model, "lbv1_raw")
    raw_by_task = {r["stratum"]: r for r in raw_rows}
    if model in ("sdar", "llada"):
        official = [dict(raw_by_task[r["stratum"]], _idx=r["_idx"], item_key=r["item_key"], panel="lbv1_official")
                    if r["stratum"] in RAW_TASKS else dict(r, panel="lbv1_official") for r in chat_rows]
        return dict(all_chat=chat_rows, official_lb=official)
    # DG: strip the trailing 4 empty-thought token IDs [100, 45518, 107, 101] when forming no_prefill
    empty_ids = [100, 45518, 107, 101]
    no_prefill = []
    for r in chat_rows:
        ids = list(r["ids"])
        assert ids[-4:] == empty_ids, f"unexpected DG tail ids on {r['stratum']}: {ids[-6:]}"
        no_prefill.append(dict(r, ids=ids[:-4], panel="lbv1_no_prefill"))
    official_empty = [dict(raw_by_task[r["stratum"]], _idx=r["_idx"], item_key=r["item_key"], panel="lbv1_official_empty")
                      if r["stratum"] in RAW_TASKS else dict(r, panel="lbv1_official_empty") for r in chat_rows]
    official_nopre = [dict(raw_by_task[r["stratum"]], _idx=r["_idx"], item_key=r["item_key"], panel="lbv1_official_nopre")
                      if r["stratum"] in RAW_TASKS else dict(r, panel="lbv1_official_nopre") for r in no_prefill]
    return dict(
        chat_empty_thought=chat_rows,
        chat_no_prefill=no_prefill,
        official_empty_thought=official_empty,
        official_no_prefill=official_nopre,
    )


# ------------------------------------------------------------------------------------------------ bind CLI
def cmd_bind():
    os.umask(0o022)
    c.private_dir(c.PRIVATE)
    c.private_dir(c.PRIVATE_CACHE)
    sealed_inv = c.read(c.REPO / "results/gate1_15_protocol_sota_audit_20261209/final_report/attempt001/sealed_cohort_inventory.json")

    cohorts = {}
    # 1. ruler32k_dev26
    cohorts["ruler32k_dev26"] = {}
    for m in ("sdar", "llada"):
        rows, _, rsha = load_ruler32k_dev26(m)
        cohorts["ruler32k_dev26"][m] = dict(
            n=len(rows), source=f"exposed Gate 1.14/1.8/2M ruler32k_dev26", render_sha256=rsha,
            tasks=dict(Counter(r["task"] for r in rows)),
            prompt_tokens=length_stats([len(r["ids"]) for r in rows]),
            item_keys=[r["item_key"] for r in rows],
        )

    # 2. dg_ruler32k_dev10
    dg10_rows, _, dg10_sha, dg10_hist = load_dg_ruler32k_dev10()
    cohorts["dg_ruler32k_dev10"] = dict(
        n=len(dg10_rows), source="exposed Gate 2S-2 dg_ruler32k (10 fixed distinct-task indices)",
        indices=list(c.DG_RULER32K_DEV10_IDX), render_sha256=dg10_sha,
        tasks=[r["task"] for r in dg10_rows],
        prompt_tokens=length_stats([len(r["ids"]) for r in dg10_rows]),
        item_keys=[r["item_key"] for r in dg10_rows],
        historical_gate2s2={a: dict(n=v["n"], mean_score=v["mean_score"]) for a, v in dg10_hist.items()},
    )

    # 3. lbv1_exposed_dev
    cohorts["lbv1_exposed_dev"] = {}
    lbv1_ids_by_model = {}
    for m in c.MODELS:
        rows, _, rsha = load_lbv1_exposed_dev(m)
        lbv1_ids_by_model[m] = {r["id"] for r in rows}
        fam_counts = Counter("code_completion" if r["family"] == "code" else "summarization" for r in rows)
        cohorts["lbv1_exposed_dev"][m] = dict(
            n=len(rows), source="exposed Gate 2J lbv1_conf", render_sha256=rsha,
            families=dict(fam_counts),
            per_task=dict(Counter(r["task"] for r in rows)),
            prompt_tokens=length_stats([len(r["ids"]) for r in rows]),
            prompt_tokens_summ=length_stats([len(r["ids"]) for r in rows if r["family"] == "summ"]),
            prompt_tokens_code=length_stats([len(r["ids"]) for r in rows if r["family"] == "code"]),
            item_keys=[r["item_key"] for r in rows],
        )

    # 4. lbv1_stage0_probe16 (Check 3A only)
    cohorts["lbv1_stage0_probe16"] = {}
    probe_ids_by_model = {}
    for m in c.MODELS:
        rows, _, rsha = load_lbv1_stage0_probe16(m, "lbv1")
        raw_rows, _, raw_sha = load_lbv1_stage0_probe16(m, "lbv1_raw")
        probe_ids_by_model[m] = {r["id"] for r in rows}
        cohorts["lbv1_stage0_probe16"][m] = dict(
            n=len(rows), n_raw=len(raw_rows), source="exposed Stage 0 lbv1 probe16 (Check 3A format plumbing only)",
            render_sha256=rsha, raw_render_sha256=raw_sha,
            tasks=[r["stratum"] for r in rows], raw_tasks=[r["stratum"] for r in raw_rows],
            prompt_tokens=length_stats([len(r["ids"]) for r in rows]),
            item_keys=[r["item_key"] for r in rows],
        )

    # 5. live32k (Check 4 locked-1755 MHz live 8x32K speed)
    cohorts["live32k"] = {}
    for m in ("sdar", "llada"):
        prompts, rsha = load_live32k(m)
        cohorts["live32k"][m] = dict(
            n=len(prompts), source="exposed Gate 2K / Stage 1A live32k prompts (Check 4 timing only)",
            render_sha256=rsha, prompt_tokens=length_stats([len(p) for p in prompts]),
        )

    # Verify zero sealed/unexamined touches
    overlap_probe_vs_2j = {m: len(probe_ids_by_model[m] & lbv1_ids_by_model[m]) for m in c.MODELS}
    binding = dict(
        gate=c.GATE, decision=c.DECISION, relocation_decision=c.RELOCATION_DECISION,
        utc=c.utc(), **c.host_identity(), **c.git_identity(),
        scope="EXPOSED DEV SPLITS ONLY",
        forbidden_excluded=["MATH-500 (0 items)", "LiveCodeBench (0 items)", "unexamined LongBench-v1 (0 items)",
                            "AIME24/25/26 (0 items)", "RULER-4K seed 20261215 (0 items)", "GraphWalks-45K parents (0 items)"],
        sealed_inventory_sha256=file_sha256(c.REPO / "results/gate1_15_protocol_sota_audit_20261209/final_report/attempt001/sealed_cohort_inventory.json"),
        sealed_reserves_untouched=list(sealed_inv.keys()),
        probe16_overlap_with_gate2j_dev=overlap_probe_vs_2j,
        cohorts=cohorts,
        historical_dev26_refs=historical_dev26_refs(),
        historical_lbv1_refs=historical_lbv1_refs(),
    )
    c.write_public(BINDING, binding, exist_ok=True)
    print(f"bound {c.rel(BINDING)} OK")
    print("  ruler32k_dev26:", {m: cohorts["ruler32k_dev26"][m]["n"] for m in ("sdar", "llada")})
    print("  dg_ruler32k_dev10:", cohorts["dg_ruler32k_dev10"]["n"], cohorts["dg_ruler32k_dev10"]["historical_gate2s2"])
    print("  lbv1_exposed_dev:", {m: (cohorts["lbv1_exposed_dev"][m]["n"], cohorts["lbv1_exposed_dev"][m]["families"]) for m in c.MODELS})
    print("  lbv1_stage0_probe16:", {m: cohorts["lbv1_stage0_probe16"][m]["n"] for m in c.MODELS})
    print("  probe16 overlap with Gate 2J:", overlap_probe_vs_2j)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("bind",), default="bind", nargs="?")
    ap.parse_args()
    cmd_bind()
