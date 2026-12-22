"""Gate 2J post-hoc diagnostic (CPU): are the LongBench v1 code-task gaps answer-format effects? Aggregates only.

The official code metric grades one line: the first that has no backtick, '#' or '//'. This script re-reads the private
Stage 2 outputs and reports how often that line is blank or missing, plus the best score over all lines. ``best_line`` is
an oracle upper bound that favours longer answers; it is never a headline score. Written after the scores were seen."""
from __future__ import annotations

import collections
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2j_common as c  # noqa: E402

CODE = ("lcc", "repobench-p")


def kind(text):
    """Why the official metric has (or lacks) a line to grade."""
    if not text.strip():
        return "answer_blank"
    lines = text.lstrip("\n").split("\n")
    ok = [x for x in lines if "`" not in x and "#" not in x and "//" not in x]
    if not any(x.strip() for x in ok):
        return "no_gradable_line"
    return "graded" if ok[0].strip() else "blank_line_graded_first"


def main(models):
    from experiments import gate2j_cohorts as co
    rows = []
    for m in models:
        panel, gold = f"{m}_lbv1_unseen", {r["_idx"]: r for r in co.load_lbv1(m)}
        shards = c.PRIVATE / "shards" / "_".join(c.STAGE2.relative_to(c.STUDY).parts) / panel
        for arm in sorted(p.name for p in shards.iterdir()):
            public = {r["idx"]: r for r in map(json.loads, open(c.STAGE2 / panel / arm / "records.jsonl"))}
            agg = collections.defaultdict(lambda: collections.defaultdict(list))
            for f in sorted(shards.joinpath(arm).glob("item_*.json")):
                d = json.loads(f.read_text())
                r, t = gold[d["idx"]], d["text"]
                if r["task"] not in CODE:
                    continue
                score = lambda x: co.lbv1_score(r["task"], x, r["_gold"])
                a, k = agg[r["task"]], kind(t)
                a["official"].append(score(t))
                assert abs(a["official"][-1] - public[d["idx"]]["score"]) < 1e-6
                a["official_when_graded"] += [a["official"][-1]] if k == "graded" else []
                for name in ("graded", "answer_blank", "no_gradable_line", "blank_line_graded_first"):
                    a[f"pct_{name}"].append(100. * (k == name))
                a["best_line"].append(max([score(x) for x in t.split("\n") if x.strip() and "`" not in x] or [0.]))
                a["blocks"].append(public[d["idx"]]["C"])
            for task, a in agg.items():
                rows.append(dict(model=m, task=task, arm=public[0]["arm"], n=len(a["official"]),
                                 **{k: round(sum(v) / len(v), 2) if v else "" for k, v in a.items()}))
                print(rows[-1])
    keys = list(dict.fromkeys(k for r in rows for k in r))
    c.write_csv(c.STAGE2 / "analysis/code_answer_format_posthoc.csv", [{k: r.get(k, "") for k in keys} for r in rows])


if __name__ == "__main__":
    main(sys.argv[1:])
