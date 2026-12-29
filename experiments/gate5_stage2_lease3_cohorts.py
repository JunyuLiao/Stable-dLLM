"""Gate 5 Stage 2, Lease 3 (D-117) Phase A, CPU only: DiffusionGemma's three official cohorts and the prompts of the timing suite.

``render``    token ids and answers in mode-0700 ``private/cohorts/`` (one or several cohorts; they do not depend on each other)
``manifest``  public manifest: counts, lengths, limits, truncation counts and file hashes; no text and no token ids

``dg_ruler32k``   the 130 prompts of Gate 2S-2, the same problems in the same order as Lease 1
``dg_ruler128k``  the 130 prompts that Lease 1 rendered for DiffusionGemma, middle-truncated where they do not fit
``dg_lcb_v6``     the 175 problems of LiveCodeBench v6 (2025-01-04 to 2025-04-06), official prompt, thinking on
``timing``        joined 32K timing prompts of Gate 2K for lengths above 32K; never scored

Truncation of RULER-128K. A request needs its prompt, its output limit, and two whole canvases (512 tokens): vLLM starts the next
canvas while the last one finishes. Gate 2S-2 kept those 512 tokens free. Without them vLLM shortens the canvas near the end of the
window and pads it with rows of maximal entropy, so the confidence test that ends a canvas cannot pass and every canvas takes 48 calls;
the sparse path would not run on such a canvas at all. So the limit here is ``131072 - max_gen - 512`` (64 prompts are cut), not
``131072 - max_gen`` (60 prompts). It is the same for every arm.
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse  # noqa: E402
from collections import Counter  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate5_stage2_lease3_common as c  # noqa: E402

c.cpu_env()
GATE2S2 = c.REPO / "results/gate2s2_dg_fair_sota_20261216/private/cohorts"
STAGE0 = c.REPO / "results/gate5_stage0_feasibility_20261224"
LEASE1_COHORTS = c.STAGE2 / "private/cohorts"
LIVE32K = c.REPO / "results/gate2k_paper_hardening_20261223/private/cohorts"
RESERVE = 2 * c.CANVAS
COHORTS = ("dg_ruler32k", "dg_ruler128k", "dg_lcb_v6")
SDAR_LLADA_TIMING = {"sdar": {65536: 4}, "llada": {65536: 8, 131072: 4}}          # prompts needed above 32K


def limit_of(budget):
    """Longest prompt for an output limit of ``budget`` tokens."""
    return c.WINDOW - budget - RESERVE


def path_of(cohort, part="tokens"):
    return c.RENDERED / f"{cohort}.{part}.json"


def save(cohort, rows, gold):
    c.private_dir(c.PRIVATE)
    c.private_dir(c.RENDERED)
    c.write_atomic(path_of(cohort), json.dumps(rows), 0o600)
    if gold is not None:
        c.write_atomic(path_of(cohort, "gold"), json.dumps(gold), 0o600)


def row(idx, item_id, task, ids, budget, *, part, original, difficulty=None, **more):
    return dict(idx=idx, id=item_id, key=c.hsh(f"gate5s2:{item_id}")[:16], task=task, split_part=part, difficulty=difficulty, ids=list(map(int, ids)), budget=int(budget),
                seed=c.SEED, original_tokens=original, truncated=len(ids) < original, **more)


def load(cohort, check=True):
    c.sealed_guard(cohort)
    p = path_of(cohort)
    if check:
        assert c.sha(p) == c.read(c.MANIFEST)["cohorts"][cohort]["file_sha256"], f"{p.name} differs from the manifest"
    return c.read(p)


def lcb_rows():
    rows = c.read_jsonl(STAGE0 / "private/data/lcb_test6.jsonl")
    assert len(rows) == 175 and len({r["question_id"] for r in rows}) == 175
    dates = [str(r["contest_date"])[:10] for r in rows]
    assert (min(dates), max(dates)) == ("2025-01-04", "2025-04-06"), (min(dates), max(dates))
    return rows


def gold(cohort):
    c.sealed_guard(cohort)
    if cohort == "dg_lcb_v6":                               # the official file itself; its hidden tests are too large to copy
        return {r["question_id"]: {x: r[x] for x in ("public_test_cases", "private_test_cases", "metadata")} for r in lcb_rows()}
    return c.read(path_of(cohort, "gold"))


# ------------------------------------------------------------------------------------------------ renders
def render_dg_ruler32k():
    old, answers = c.read(GATE2S2 / "dg_ruler32k.json"), c.read(GATE2S2 / "dg_ruler32k.gold.json")
    one = c.read(LEASE1_COHORTS / "ruler32k.sdar.json")
    assert len(old) == 130 and [r["id"] for r in old] == [r["id"] for r in one], "not the problems of Lease 1"
    assert [(r["task"], r["budget"], r["prompt_sha256"]) for r in old] == [(r["task"], r["budget"], r["prompt_sha256"]) for r in one]
    assert answers == c.read(LEASE1_COHORTS / "ruler32k.gold.json") and all(r["rng_seed"] == c.SEED for r in old)
    assert max(len(r["ids"]) + r["budget"] + RESERVE for r in old) <= c.WINDOW
    save("dg_ruler32k", [row(i, r["id"], r["task"], r["ids"], r["budget"], part="unseen130", original=len(r["ids"]), input_sha256=r["input_sha256"]) for i, r in enumerate(old)], answers)
    return dict(source="results/gate2s2_dg_fair_sota_20261216 dg_ruler32k, token for token", same_problems_order_and_answers_as_lease1=True, prompt_format="chat template without thinking + answer prefix")


def render_dg_ruler128k():
    old, answers = c.read(LEASE1_COHORTS / "ruler128k_official130.dg.json"), c.read(LEASE1_COHORTS / "ruler128k_official130.gold.json")
    assert c.sha(LEASE1_COHORTS / "ruler128k_official130.dg.json") == c.read(c.STAGE2 / "cohorts/stage2_cohort_manifest.json")["cohorts"]["ruler128k_official130"]["models"]["dg"]["file_sha256"]
    rows = [row(i, r["id"], r["task"], c.middle_truncate(r["ids"], limit_of(r["budget"])), r["budget"], part=r["split_part"], original=len(r["ids"])) for i, r in enumerate(old)]
    assert Counter(r["split_part"] for r in rows) == dict(orig65=65, topup65=65) and [r["id"] for r in rows] == [r["id"] for r in old]
    assert all(len(r["ids"]) + r["budget"] + RESERVE <= c.WINDOW for r in rows)
    assert all(a["ids"][:64] == b["ids"][:64] and a["ids"][-64:] == b["ids"][-64:] for a, b in zip(rows, old))
    save("dg_ruler128k", rows, answers)
    literal = [r for r in old if len(r["ids"]) + r["budget"] > c.WINDOW]
    pilot = [dict(idx=r["idx"], id=r["id"], ids=c.middle_truncate(r["ids"], c.WINDOW - r["budget"]), budget=r["budget"], seed=c.SEED) for r in literal[:4]]
    c.write_atomic(path_of("literal_limit_probe"), json.dumps(pilot), 0o600)               # measures what the limit without the reserve does
    # Gate 2S-2 ran 65 other prompts of this length (its own generator run), so there is no item-level comparison at 128K
    other = c.read(GATE2S2 / "dg_ruler128k.json")
    same = len({c.hsh(json.dumps(r["ids"])) for r in other} & {c.hsh(json.dumps(r["ids"])) for r in old})
    return dict(source="Lease 1 ruler128k_official130 rendered for DiffusionGemma", items_over_window_without_reserve=len(literal), prompts_shared_with_gate2s2_dg_ruler128k=same,
                truncation="keep the first and the last half of 131072 - max_gen - 512 tokens")


def render_dg_lcb_v6():
    from experiments import gate5_stage2_cohorts as lease1
    c.bind_study()
    d = lease1.data()
    c.cpu_env()
    tok, code = lease1.tokenizer("dg"), lcb_rows()
    rows = [row(i, r["question_id"], r["difficulty"], ids, c.LCB_CAP, part="official175", original=len(ids), difficulty=r["difficulty"])
            for i, r in enumerate(code) for ids in [d.chat(tok, "dg", d.lcb_messages(r), True)]]
    assert Counter(r["difficulty"] for r in rows) == dict(easy=43, medium=52, hard=80) and max(len(r["ids"]) + r["budget"] + RESERVE for r in rows) <= c.WINDOW
    probe = {r["id"]: r["ids"] for r in c.read(STAGE0 / "private/cohorts/lcb.dg.json")}
    both = [r for r in rows if r["id"] in probe]
    assert both and all(r["ids"] == probe[r["id"]] for r in both), "the prompts differ from Stage 0"
    save("dg_lcb_v6", rows, None)
    return dict(source="LiveCodeBench test6.jsonl, contest dates 2025-01-04 to 2025-04-06", prompt_format="official generic template, chat template with thinking",
                same_tokens_as_stage0_probe=dict(compared=len(both), identical=len(both)))


def render_timing():
    """Prompts above 32K for SDAR and LLaDA: 32K timing prompts joined. No prompt is used twice for one length."""
    out = {}
    for model, need in SDAR_LLADA_TIMING.items():
        base = c.read(LIVE32K / f"live32k.{model}.json")
        assert len(base) == 48 and all(len(r) == 32768 for r in base)
        rows = {}
        for length, n in need.items():
            m = length // 32768
            rows[str(length)] = [sum(base[m * i:m * i + m], []) for i in range(n)]
            assert all(len(r) == length for r in rows[str(length)])
        c.write_atomic(path_of(f"timing_{model}"), json.dumps(rows), 0o600)
        out[model] = {length: len(r) for length, r in rows.items()}
    return dict(source="results/gate2k_paper_hardening_20261223 live32k prompts (LongBench v1 government reports), joined; timing only", prompts=out)


STEPS = dict(dg_ruler32k=render_dg_ruler32k, dg_ruler128k=render_dg_ruler128k, dg_lcb_v6=render_dg_lcb_v6, timing=render_timing)


def cmd_render(names):
    os.umask(0o077)
    c.tripwire("cohort_render_" + "_".join(names))
    c.private_dir(c.PRIVATE)
    c.private_dir(c.RENDERED)
    for name in names:
        c.write_atomic(c.PRIVATE / f"render_{name}.json", json.dumps(STEPS[name]()), 0o600)
        print("rendered", name, flush=True)
    c.save_tripwire()


def dist(v):
    v = sorted(v)
    q = lambda p: v[min(len(v) - 1, int(p * (len(v) - 1) + .5))]
    return dict(min=v[0], p10=q(.1), p50=q(.5), p90=q(.9), max=v[-1], mean=round(sum(v) / len(v), 1))


def describe(cohort, rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["task"], []).append(r)
    cut = [r for r in rows if r["truncated"]]
    return dict(items=len(rows), file_sha256=c.sha(path_of(cohort)), item_order_sha256=c.hsh("\n".join(r["id"] for r in rows)), prompt_tokens=dist([len(r["ids"]) for r in rows]),
                prompt_tokens_before_truncation=dist([r["original_tokens"] for r in rows]), middle_truncated=len(cut), middle_truncated_by_part=dict(Counter(r["split_part"] for r in cut)),
                tokens_removed=dist([r["original_tokens"] - len(r["ids"]) for r in cut]) if cut else None, parts=dict(Counter(r["split_part"] for r in rows)),
                longest_prompt_plus_output=max(len(r["ids"]) + r["budget"] for r in rows), window=c.WINDOW, tokens_kept_free=RESERVE,
                tasks={t: dict(items=len(v), max_new_tokens=sorted({r["budget"] for r in v}), prompt_tokens=dist([len(r["ids"]) for r in v]), middle_truncated=sum(r["truncated"] for r in v))
                       for t, v in groups.items()})


def cmd_manifest():
    os.umask(0o022)
    c.tripwire("cohort_manifest")
    pub = {}
    for cohort in COHORTS:
        rows = c.read(path_of(cohort))
        pub[cohort] = dict(c.read(c.PRIVATE / f"render_{cohort}.json"), **describe(cohort, rows))
        assert pub[cohort]["items"] == c.PANELS[cohort]["n"] and pub[cohort]["longest_prompt_plus_output"] <= c.WINDOW
    assert all(v["items"] == 10 for name in COHORTS[:2] for v in pub[name]["tasks"].values()) and len(pub["dg_ruler32k"]["tasks"]) == 13
    c.write_public(c.MANIFEST, c.scrub_paths(dict(c.stamp(), cohorts=pub, timing_prompts=c.read(c.PRIVATE / "render_timing.json"), request_seed=c.SEED, subsampling="none: every item is used",
                                                  privacy="counts, lengths and hashes only; prompts, answers and token ids stay in private/")), exist_ok=True)
    c.save_tripwire()
    print(json.dumps({n: {x: v[x] for x in ("items", "prompt_tokens", "middle_truncated", "middle_truncated_by_part", "tokens_removed", "longest_prompt_plus_output")} for n, v in pub.items()}, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("render", "manifest"))
    p.add_argument("--only", nargs="*", choices=tuple(STEPS), default=list(STEPS))
    a = p.parse_args()
    cmd_render(a.only) if a.cmd == "render" else cmd_manifest()
