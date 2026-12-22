"""Gate 2J (D-094) CPU analysis: refresh-period lock, decode-time composition from exact call counts, joined Stage 2
accuracy tables with paired bootstrap intervals."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2i_policy as gp  # noqa: E402
from experiments import gate2j_common as c  # noqa: E402
from experiments import gate2j_policy as pol  # noqa: E402
from experiments.gate2h_runner import arm_dir  # noqa: E402

MODELS = ("sdar", "llada", "dg")
LOSS_MAX, GAIN_MIN = 0.3, 0.03


def mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def load(path):
    return {r["item_key"]: r for r in c.load_jsonl(path)} if Path(path).exists() else {}


# ================================================================================================ composition
def calls(arm, block_calls):
    """Counter of step kinds over one request: ``dense | held | full | carry | fused | commit``. The last block is never
    committed; ``a4b:c2`` Step 0 passes of blocks >= 2 run inside the fused commit."""
    n, blocks = Counter(), list(block_calls)
    if arm in ("dense_std", "dense_std_opt"):
        return Counter(dense=sum(blocks), commit=len(blocks) - 1)
    if arm == "allkept_fa4":
        return Counter(allkept=sum(blocks), commit=len(blocks) - 1)
    if arm == "dense_fused":
        return Counter(dense=sum(blocks) - (len(blocks) - 1), fused=len(blocks) - 1)
    spec = pol.parse(arm)
    for i, k in enumerate(blocks, 1):
        for t in range(1, k + 1):
            act = gp.action(spec, i, t)
            n["fused" if act == "dense" else act] += 1
    n["commit"] = 0 if spec.s0_mode == "dense_c2" else len(blocks) - 1
    return +n


def decode_ms(arm, block_calls, cost):
    """Decode milliseconds after prefill: exact call counts x step costs. ``cost``: step kind -> ms."""
    return float(sum(k * cost[name] for name, k in calls(arm, block_calls).items()))


def step_costs(stats, model):
    """Arm -> {step kind: ms} from one ablation / Stage 3 record. ``before`` = Gate 2I kernels, ``after`` = Gate 2J."""
    s = {k: v["ms"] for k, v in stats.items()}
    fp8 = s["commit_fp8_pass"]
    dense = min((s[k], k) for k in ("dense_0_before", "dense_1_native_attention", "dense_2_store"))
    commit = min((s[k], k) for k in ("commit_0_before", "commit_1_prune", "commit_2_all"))
    fused = min((s[k], k) for k in ("fused_3_store_fp8", "fused_3_gqa_all"))
    commit8 = min((s["commit_2_all_fp8"], "commit_2_all_fp8"), (s["commit_1_prune"] + fp8, "commit_1_prune + commit_fp8_pass"))
    held, ref = (min((s[f"{k}_{i}"], f"{k}_{i}") for i in ("0_before", "1_store")) for k in ("held", "refresh"))
    before = dict(dense=s["dense_0_before"], commit=s["commit_0_before"] + fp8, fused=s["fused_0_before"] + fp8,
                  held=s["held_0_before"], full=s["refresh_0_before"])
    after = dict(dense=dense[0], commit=commit8[0], commit_nofp8=commit[0], fused=fused[0], held=held[0], full=ref[0])
    return before, after, dict(dense=dense[1], commit=commit[1], commit_fp8=commit8[1], fused=fused[1], held=held[1], full=ref[1])


# ================================================================================================ refresh period
def period_lock(ref, cands):
    """The pre-registered rule. ``ref`` / each candidate = (model -> accuracy, model -> projected ms)."""
    acc0, ms0 = ref
    rows, passed = {}, []
    for name, (acc, ms) in cands.items():
        loss = {m: acc0[m] - acc[m] for m in acc0}
        gain = {m: 1 - ms[m] / ms0[m] for m in ms0}
        ok = all(v <= LOSS_MAX + 1e-9 for v in loss.values()) and all(v >= GAIN_MIN for v in gain.values())
        rows[name] = dict(accuracy_loss_points=loss, decode_time_cut=gain, passes=ok)
        if ok:
            passed.append((mean(gain.values()), name))
    return dict(locked=max(passed)[1] if passed else "r4", candidates=rows)


def dev_records(model, cohort, period):
    arm = ("a2:carry:" if model == "dg" else "a4b:c2:") + period
    if period == "r4":
        root = c.GATE2I / ("stage2_dev/attempt002" if model == "dg" else "stage2_dev/attempt001")
    else:
        root = c.STAGE1_DEV
    d = root / f"{model}_{cohort}"
    return load((d / "audit" if model == "dg" else d) / arm_dir(arm) / "records.jsonl"), arm


def cohort_score(recs, cohort):
    if "ruler" not in cohort:
        return mean(r["score"] for r in recs)
    by = defaultdict(list)
    for r in recs:
        by[r["task"]].append(r["score"])
    return mean(mean(v) for v in by.values())


def paired(a, b, *, by_task=False, draws=c.BOOT_DRAWS, seed=c.BOOT_SEED):
    """Paired bootstrap of ``mean(a - b)``: items resampled within task; ``by_task`` averages task means equally."""
    keys = sorted(set(a) & set(b))
    if not keys:
        return None
    d, groups = np.array([a[k]["score"] - b[k]["score"] for k in keys], dtype=float), defaultdict(list)
    for i, k in enumerate(keys):
        groups[a[k].get("task") or "all"].append(i)
    rng, n = np.random.default_rng(seed), len(keys)
    boot, point = np.zeros(draws), 0.
    for g in groups.values():
        x = d[np.array(g)]
        w = 1 / len(groups) if by_task else len(x) / n
        boot += w * x[rng.integers(0, len(x), (draws, len(x)))].mean(1)
        point += w * x.mean()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(n=n, delta=float(point), lo=float(lo), hi=float(hi), wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                ties=int((d == 0).sum()))


def cmd_period(args):
    acc, ms, rows = defaultdict(dict), defaultdict(dict), []
    costs = json.loads(Path(args.costs).read_text())                 # model -> {fused, commit, held, full[, carry]}
    for p in ("r4", "r6", "r8"):
        for m in MODELS:
            cells, w = [], []
            for co in c.DEV_COHORTS[m]:
                recs, arm = dev_records(m, co, p)
                ref, _ = dev_records(m, co, "r4")
                assert set(recs) == set(ref) and recs, (m, co, p, len(recs), len(ref))
                cells.append(cohort_score(recs.values(), co))
                w.append(mean(decode_ms(arm, r["block_calls"], costs[m]) for r in recs.values()))
                d = paired(recs, ref, by_task="ruler" in co)
                rows.append(dict(model=m, cohort=co, period=p, n=len(recs), score=round(cells[-1], 3),
                                 delta_vs_r4=round(d["delta"], 3), lo=round(d["lo"], 3), hi=round(d["hi"], 3),
                                 N_over_C=round(mean(r["N"] / r["C"] for r in recs.values()), 3),
                                 C=round(mean(r["C"] for r in recs.values()), 2), projected_decode_ms=round(w[-1], 2)))
            acc[p][m], ms[p][m] = mean(cells), mean(w)
    res = period_lock((acc["r4"], ms["r4"]), {p: (acc[p], ms[p]) for p in ("r6", "r8")})
    c.write_csv(c.STAGE1_DEV / "analysis/period_cells.csv", rows)
    c.write_public(c.STAGE1_DEV / "analysis/period_decision.json", dict(
        gate="2J", utc=c.utc(), model_mean=acc, projected_decode_ms=ms, costs_ms=costs, **res, **c.git_identity()))
    for r in rows:
        print(r)
    print(json.dumps(res, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("period")
    s.add_argument("--costs", required=True)
    args = ap.parse_args(argv)
    dict(period=cmd_period)[args.cmd](args)


if __name__ == "__main__":
    main()
