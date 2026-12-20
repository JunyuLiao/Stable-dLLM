"""Gate 2F (D-085) offline analysis -> ``final_report/attempt001`` CSVs (public, sanitized: numbers and item keys only).

Inputs (read-only): Gate 2E public records via ``gate2e_analysis.merged`` (Gate 2E Stage 1/2 + Gate 2D fixed tiers
joined only where Gate 2E reproduced them bit for bit; SDAR / LLaDA trajectories are deterministic), Gate 2F public
records and Gate 2F private per-step shards (mode 0700; never copied out).

Workstream 1
* ``bifurcation_rows``: every arm vs all-kept per cell (mean delta, mean |delta|, changed / identical shares, ups,
  downs) -- a numerically different but information-complete arm (publisher dense SDPA, all-kept + seeded noise)
  measures how much of fix@95's item damage is trajectory bifurcation rather than missing attention mass;
* ``agreement_rows``: overlap of damaged / changed item sets between arms (phi, conditional rate);
* ``autopsy_rows``: per item, the first step where fix@95's decision differs from dense attention on the same state
  (SDAR exact via the shadow forward; LLaDA / DG censored: last identical input state), the margins of the flipped rows
  and the single-layer rescue / cause counts;
* ``coupled_rows``: step-level AUROC of attention perturbation, decision margin and their ratio for decision flips.

Workstream 2: ``counterfactual_rows`` (Canvas 1 Call 1 two-budget disagreement vs item damage / oracle lossless skip /
cell ranking) and ``routing_rows`` (request-level verify-then-route, simulated exactly offline vs random routing).

Workstream 3: ``hmmx_rows`` (accuracy / EffKV per cell, paired contrasts vs fix@95 and fix@97, probe parity).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
import numpy as np  # noqa: E402

from experiments import gate2f_common as c  # noqa: E402

TAU = {"sdar": 0.9, "llada": 0.5}
CHANGED = 10.0                      # points (0-100): an item counts as changed / damaged at |delta| >= 10
CELLS = {"sdar": ("ruler8k", "ruler16k", "lbv1", "ruler32k"), "llada": ("ruler8k", "ruler16k", "ruler32k", "lbv1"),
         "dg": ("lbv1",)}
SDAR_RUNS = ("ws12_sdar/attempt001", "ws12_sdar/attempt002")      # attempt001 stopped by OOM at RULER-32K #12
LLADA_RUN = "ws12_llada/attempt002"                                # attempt001 stopped (2 items, superseded)
F_RUNS = ("ws12_sdar/attempt001", "ws12_sdar/attempt002", "ws12_llada/attempt002", "ws_dg/attempt001", "ws1b/attempt001",
          "ws3_acc/attempt001", "ws3_acc/attempt002", "ws_dg/attempt002")
TIERS = ("fix@97", "fix@95", "fix@90", "fix@85")
G2D_PUB = c.GATE2D / "phase1/attempt002"
G2D_SHARDS = c.GATE2D / "private/shards/phase1_attempt002"
G2D_CELLS = {"llada_lbv2": "lbv2g2d", "dg_lbv2": "lbv2g2d", "dg_gw45k": "gw45kg2d"}
WS2_CELLS = {"sdar": CELLS["sdar"], "llada": CELLS["llada"] + ("lbv2g2d",), "dg": CELLS["dg"] + ("lbv2g2d", "gw45kg2d")}


# ================================================================================================ stats
def auroc(scores, labels):
    """Mann-Whitney AUROC with average ranks for ties; None if a class is empty."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(s.size)
    sv = s[order]
    i = 0
    while i < s.size:
        j = i
        while j + 1 < s.size and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def fa_at_recall(scores, labels, recall):
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    if y.sum() == 0 or (~y).sum() == 0:
        return None
    thr = np.quantile(s[y], 1 - recall, method="lower")
    return float((s[~y] >= thr).mean())


def phi(a, b):
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    n11, n10, n01, n00 = (a & b).sum(), (a & ~b).sum(), (~a & b).sum(), (~a & ~b).sum()
    den = math.sqrt(float((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00)))
    return float((n11 * n00 - n10 * n01) / den) if den else None


def strat_boot(groups, draws=c.BOOT_DRAWS, seed=c.BOOT_SEED):
    """Cell-stratified item bootstrap of the pooled mean of paired differences. ``groups``: list of 1-D arrays."""
    groups = [np.asarray(g, dtype=np.float64) for g in groups if len(g)]
    if not groups:
        return dict(n=0, delta=None, ci_lo=None, ci_hi=None)
    rng = np.random.default_rng(seed)
    n = sum(g.size for g in groups)
    tot = np.zeros(draws)
    for g in groups:
        idx = rng.integers(0, g.size, size=(draws, g.size))
        tot += g[idx].sum(1)
    means = tot / n
    lo, hi = np.percentile(means, [2.5, 97.5])
    return dict(n=int(n), delta=float(np.concatenate(groups).mean()), ci_lo=float(lo), ci_hi=float(hi))


def spearman(x, y):
    return c.spearman(x, y)


# ================================================================================================ loading
def load_root(root):
    out = defaultdict(lambda: defaultdict(dict))
    root = Path(root)
    if not root.exists():
        return out
    for f in sorted(root.glob("*_*/*/records.jsonl")):
        sub = f.parent.parent.name
        model, cohort = sub.split("_", 1)
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[(model, cohort)][r["arm"]][int(r["idx"])] = r
    return out


def load_all():
    """``data[(model, cohort)][arm][idx] = record``: Gate 2E merged (SDAR / LLaDA) + every Gate 2F run (Gate 2F wins
    on overlap; DG from Gate 2F only -- DG does not reproduce across processes)."""
    from experiments import gate2e_analysis as ea
    g2e, parity = ea.merged()
    data = defaultdict(lambda: defaultdict(dict))
    for key, arms in g2e.items():
        if key[0] == "dg":
            continue
        for arm, recs in arms.items():
            data[key][arm].update({i: dict(r, source=r.get("source", "gate2e")) for i, r in recs.items()})
    for sub, label in G2D_CELLS.items():                    # Gate 2D multi-block cells (same-process labels)
        model = sub.split("_")[0]
        for f in sorted((G2D_PUB / sub).glob("*/records.jsonl")):
            for line in f.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    data[(model, label)][r["arm"]][int(r["idx"])] = dict(r, source="gate2d_phase1")
    for run in F_RUNS:
        for key, arms in load_root(c.STUDY / run).items():
            for arm, recs in arms.items():
                for i, r in recs.items():
                    if "score" not in r:                 # C1T1-only records
                        continue
                    old = data[key][arm].get(i)
                    if old and old.get("output_sha256") and old.get("output_sha256") == r.get("output_sha256"):
                        # bit-identical re-run of an earlier record: keep its accounting fields the WS1 runner omits
                        data[key][arm][i] = dict({k: v for k, v in old.items() if r.get(k) is None}, **r,
                                                 source="gate2f (identical to " + str(old.get("source")) + ")")
                    else:
                        data[key][arm][i] = dict(r, source="gate2f")
    return data, parity


def shard_dirs(run, sub):
    root = c.PRIVATE / "shards" / c.run_key(c.STUDY / run) / sub
    return root if root.exists() else None


def load_shard(run, sub, arm, idx):
    from experiments.gate2d_runner import arm_dir as ad
    d = shard_dirs(run, sub)
    arm_dir = (lambda n: ad(n).replace("+", "_"))
    if d is None:
        return None
    p = d / arm_dir(arm) / f"item_{idx:03d}.json"
    return json.loads(p.read_text()) if p.exists() else None


def load_any(runs, sub, arm, idx):
    for run in runs:
        sh = load_shard(run, sub, arm, idx)
        if sh is not None:
            return sh
    return None


def score(r):
    return float(r["score"])


# ================================================================================================ WS1 bifurcation
def ws1_arms(arms):
    out = [a for a in TIERS if a in arms]
    out += sorted(a for a in arms if a in ("native_dense", "dense_piecewise") or a.startswith(("pert@", "splice@",
                                                                                                "head@"))
                  or a.endswith("#r2") or a == "fix@95+sh")
    return out


def delta_stats(ref, arm):
    common = sorted(set(ref) & set(arm))
    d = np.array([score(arm[i]) - score(ref[i]) for i in common])
    same = [ref[i].get("output_sha256") == arm[i].get("output_sha256") for i in common]
    if not common:
        return None
    ups, downs = int((d >= CHANGED).sum()), int((d <= -CHANGED).sum())
    return dict(n=len(common), mean_delta=float(d.mean()), mean_abs_delta=float(np.abs(d).mean()),
                share_changed=float((np.abs(d) >= CHANGED).mean()), share_identical_output=float(np.mean(same)),
                ups=ups, downs=downs, downs_share=downs / (ups + downs) if ups + downs else None,
                rms_delta=float(np.sqrt((d ** 2).mean())))


def bifurcation_rows(data):
    rows = []
    for model, cells in CELLS.items():
        pooled = defaultdict(list)
        for cohort in cells:
            arms = data.get((model, cohort), {})
            ref = arms.get("allkept_fa4", {})
            if not ref:
                continue
            for arm in ws1_arms(arms):
                st = delta_stats(ref, arms[arm])
                if st is None:
                    continue
                rows.append(dict(model=model, cohort=cohort, arm=arm, ref="allkept_fa4", **st))
                common = sorted(set(ref) & set(arms[arm]))
                pooled[arm].append(np.array([score(arms[arm][i]) - score(ref[i]) for i in common]))
        for arm, groups in pooled.items():
            d = np.concatenate(groups)
            b = strat_boot(groups)
            rows.append(dict(model=model, cohort="pooled", arm=arm, ref="allkept_fa4", n=int(d.size),
                             mean_delta=float(d.mean()), mean_abs_delta=float(np.abs(d).mean()),
                             share_changed=float((np.abs(d) >= CHANGED).mean()), ci_lo=b["ci_lo"], ci_hi=b["ci_hi"],
                             ups=int((d >= CHANGED).sum()), downs=int((d <= -CHANGED).sum()),
                             rms_delta=float(np.sqrt((d ** 2).mean())), cells=len(groups)))
    return rows


AGREE_PAIRS = (("fix@95", "PERT1"), ("fix@95", "PERT2"), ("PERT1", "PERT2"), ("fix@95", "DENSE"), ("PERT1", "DENSE"),
               ("fix@95", "fix@90"), ("fix@95", "fix@97"), ("fix@95", "fix@85"), ("fix@95", "fix@95#r2"),
               ("fix@90", "fix@85"))


def resolve(arms, a):
    if a == "DENSE":
        return next((x for x in ("native_dense", "dense_piecewise") if x in arms), None)
    if a.startswith("PERT"):
        s = ":s" + a[4:]             # the main (largest) perturbation level of that seed
        cand = [x for x in arms if x.startswith("pert@") and x.endswith(s)]
        return max(cand, key=lambda x: float(x[5:].split(":")[0])) if cand else None
    return a if a in arms else None


def agreement_rows(data):
    rows = []
    for model, cells in CELLS.items():
        acc = defaultdict(lambda: defaultdict(list))
        for cohort in cells:
            arms = data.get((model, cohort), {})
            ref = arms.get("allkept_fa4", {})
            extra = [(x, y) for x in sorted(arms) if x.startswith("pert@") for y in ("fix@95", "fix@97", "DENSE")]
            seen = set()
            for pa, pb in tuple(AGREE_PAIRS) + tuple(extra):
                a, b = resolve(arms, pa), resolve(arms, pb)
                if not a or not b or not ref or (a, b) in seen or (b, a) in seen:
                    continue
                seen.add((a, b))
                common = sorted(set(ref) & set(arms[a]) & set(arms[b]))
                da = [score(ref[i]) - score(arms[a][i]) for i in common]
                db = [score(ref[i]) - score(arms[b][i]) for i in common]
                key = f"{a}|{b}"
                acc[key]["da"] += da
                acc[key]["db"] += db
        for key, v in acc.items():
            da, db = np.array(v["da"]), np.array(v["db"])
            if not da.size:
                continue
            a, b = key.split("|")
            for kind, fa, fb in (("damaged", da >= CHANGED, db >= CHANGED),
                                 ("changed", np.abs(da) >= CHANGED, np.abs(db) >= CHANGED)):
                rows.append(dict(model=model, arm_a=a, arm_b=b, set=kind, n=int(da.size), n_a=int(fa.sum()),
                                 n_b=int(fb.sum()), n_both=int((fa & fb).sum()),
                                 p_b_given_a=float(fb[fa].mean()) if fa.any() else None, p_b=float(fb.mean()),
                                 phi=phi(fa, fb), delta_corr=c.pearson(da, db)))
    return rows


# ================================================================================================ WS1 autopsy
def decision_margin(conf, masked, tr, tau):
    """Distance of the native decision to its boundary on one state: threshold mode -> min |conf - tau| over masked
    rows; forced top-k mode -> min(that, gap between the k-th and (k+1)-th masked confidences)."""
    cm = [conf[i] for i in range(len(conf)) if masked[i]]
    if not cm:
        return None
    m = min(abs(v - tau) for v in cm)
    k = sum(1 for i in range(len(conf)) if tr[i])
    high = sum(1 for v in cm if v > tau)
    if k and high < k:
        s = sorted(cm, reverse=True)
        if k < len(s):
            m = min(m, s[k - 1] - s[k])
    return m


def token_margin(lmargin, tr):
    v = [lmargin[i] for i in range(len(lmargin)) if tr[i]]
    return min(v) if v else None


def layer_feats(layers):
    if not layers:
        return {}
    L = [r for r in layers if r and all(isinstance(x, (int, float)) and math.isfinite(x) for x in r[:6])]
    if not L:
        return {}
    return dict(err_max=max(r[0] for r in L), err_med=statistics.median(r[1] for r in L),
                miss_max=max(r[2] for r in L), miss_mean=statistics.mean(r[3] for r in L),
                est_max=max(r[4] for r in L), est_mean=statistics.mean(r[5] for r in L))


def sdar_steps(data):
    """Step records of SDAR fix@95+sh trajectories (exact flip labels from the dense shadow)."""
    out = []
    for cohort in CELLS["sdar"]:
        arms = data.get(("sdar", cohort), {})
        for idx in sorted(arms.get("fix@95+sh", {})):
            sh = load_any(SDAR_RUNS, f"sdar_{cohort}", "fix@95+sh", idx)
            if sh is None:
                continue
            for j, st in enumerate(sh["steps"]):
                if not st.get("sh"):
                    continue
                masked, tr = st["masked"], st["tr"]
                f = layer_feats(st.get("layers"))
                d = st["sh"][0]
                flipped = [i for i in range(len(tr)) if tr[i] != d["tr"][i] or (tr[i] and st["x0"][i] != d["x0"][i])]
                out.append(dict(model="sdar", cohort=cohort, idx=idx, j=j, c=st["c"], t=st["t"],
                                y=not d["same"], y85=not st["sh"][1]["same"] if len(st["sh"]) > 1 else None,
                                acc_flip=any(tr[i] != d["tr"][i] for i in range(len(tr))),
                                M=decision_margin(st["conf"], masked, tr, TAU["sdar"]),
                                Mtok=token_margin(st["lmargin"], tr), kl_max=max(d.get("kl") or [0.0]),
                                flip_margin=min((abs(st["conf"][i] - TAU["sdar"]) for i in flipped), default=None),
                                n_masked=sum(masked), **f))
    return out


def censored_steps(model, data, run, arm_main="fix@95", arm_ref="allkept_fa4", tau=None):
    """Censored exact counterfactual: steps of ``arm_main`` whose input state equals ``arm_ref``'s (in_hash) up to and
    including the first step whose next input differs (label 1 there, 0 before). Later steps are dropped."""
    out = []
    for cohort in CELLS[model]:
        arms = data.get((model, cohort), {})
        for idx in sorted(set(arms.get(arm_main, {})) & set(arms.get(arm_ref, {}))):
            a = load_shard(run, f"{model}_{cohort}", arm_main, idx)
            b = load_shard(run, f"{model}_{cohort}", arm_ref, idx)
            if a is None or b is None:
                continue
            sa = [s for s in a["steps"] if not s.get("enc")]
            sb = [s for s in b["steps"] if not s.get("enc")]
            n = min(len(sa), len(sb))
            for j in range(n):
                if sa[j].get("in_hash") != sb[j].get("in_hash"):
                    break
                nxt_same = j + 1 < n and sa[j + 1].get("in_hash") == sb[j + 1].get("in_hash")
                last = j + 1 >= n
                y = (not nxt_same) and not (last and len(sa) == len(sb))
                st = sa[j]
                acc = st.get("acc", st.get("accepted"))
                rec = dict(model=model, cohort=cohort, idx=idx, j=j, c=st["c"], t=st["t"], y=y)
                if tau is not None and "masked" in st:
                    rec["M"] = decision_margin(st["conf"], st["masked"], acc, tau)
                    rec["Mtok"] = token_margin(st["lmargin"], acc) if "lmargin" in st else None
                rec.update(layer_feats(st.get("layers")))
                out.append(rec)
                if y:
                    break
    return out


FEATURES = (("est_max", 1), ("est_mean", 1), ("miss_max", 1), ("miss_mean", 1), ("err_max", 1), ("err_med", 1),
            ("M", -1), ("Mtok", -1), ("z_est", 1), ("z_miss", 1), ("z_err", 1), ("z_errmed", 1), ("z_tok", 1),
            ("y85", 1))


def add_ratios(steps):
    for s in steps:
        M = s.get("M")
        for k, a in (("z_est", "est_max"), ("z_miss", "miss_max"), ("z_err", "err_max"), ("z_errmed", "err_med")):
            if s.get(a) is not None and M is not None:
                s[k] = s[a] / max(M, 1e-4)
        if s.get("err_med") is not None and s.get("Mtok") is not None:
            s["z_tok"] = s["err_med"] / max(s["Mtok"], 1e-3)
    return steps


def coupled_rows(steps_by_model):
    rows = []
    for model, steps in steps_by_model.items():
        add_ratios(steps)
        y = [bool(s["y"]) for s in steps]
        for feat, sign in FEATURES:
            v = [(sign * float(s[feat])) if s.get(feat) is not None else float("nan") for s in steps]
            if all(math.isnan(x) for x in v):
                continue
            arr, ya = np.asarray(v), np.asarray(y, dtype=bool)
            binary = set(np.unique(arr[np.isfinite(arr)])) <= {0.0, 1.0}
            extra = dict(tpr=float(arr[ya].mean()), fpr=float(arr[~ya].mean())) if binary and ya.any() and \
                (~ya).any() else dict(fa_at_recall80=fa_at_recall(v, y, 0.8), fa_at_recall90=fa_at_recall(v, y, 0.9))
            rows.append(dict(model=model, label="dense_decision_flip", feature=feat, n_steps=len(steps),
                             n_flip=int(sum(y)), flip_rate=float(np.mean(y)) if y else None, auroc=auroc(v, y), **extra,
                             design="exact (dense shadow on every state)" if model == "sdar"
                             else "censored (identical input state up to the first divergence)"))
    return rows


def autopsy_rows(data):
    """Per-item first-divergence autopsy (SDAR exact) + outcome."""
    rows = []
    for cohort in CELLS["sdar"]:
        arms = data.get(("sdar", cohort), {})
        ref = arms.get("allkept_fa4", {})
        for idx, r in sorted(arms.get("fix@95+sh", {}).items()):
            sh = load_any(SDAR_RUNS, f"sdar_{cohort}", "fix@95+sh", idx)
            if sh is None:
                continue
            steps = [s for s in sh["steps"] if s.get("sh")]
            flips = [j for j, s in enumerate(steps) if not s["sh"][0]["same"]]
            rec = dict(model="sdar", cohort=cohort, item_key=r["item_key"], idx=idx, steps=len(steps),
                       flip_steps=len(flips), flip_share=len(flips) / max(len(steps), 1),
                       score_allkept=score(ref[idx]) if idx in ref else None, score_fix95=score(r))
            if idx in ref:
                d = score(r) - score(ref[idx])
                rec.update(delta=d, outcome="damaged" if d <= -CHANGED else "improved" if d >= CHANGED else "same",
                           identical_output=r["output_sha256"] == ref[idx].get("output_sha256"))
            native = arms.get("native_dense", {}).get(idx)
            if native and idx in ref:
                rec["delta_native_dense"] = score(native) - score(ref[idx])
            for p in ("PERT1", "PERT2"):
                a = resolve(arms, p)
                if a and idx in arms[a] and idx in ref:
                    rec[f"delta_{p.lower()}"] = score(arms[a][idx]) - score(ref[idx])
            if flips:
                s = steps[flips[0]]
                d0 = s["sh"][0]
                tr, masked = s["tr"], s["masked"]
                fl = [i for i in range(len(tr)) if tr[i] != d0["tr"][i] or (tr[i] and s["x0"][i] != d0["x0"][i])]
                mm = [abs(s["conf"][i] - TAU["sdar"]) for i in range(len(tr)) if masked[i]]
                fm = [abs(s["conf"][i] - TAU["sdar"]) for i in fl]
                rec.update(first_flip_canvas=s["c"], first_flip_call=s["t"], first_flip_rows=len(fl),
                           first_flip_kind="accept_set" if any(tr[i] != d0["tr"][i] for i in fl) else "token",
                           flip_row_margin=min(fm) if fm else None, min_masked_margin=min(mm) if mm else None,
                           flip_row_is_min_margin=bool(fm and mm and min(fm) <= min(mm) + 1e-9),
                           flip_dconf=max((abs(s["conf"][i] - d0["conf"][i]) for i in fl), default=None),
                           n_masked=sum(masked))
                rec.update({k: v for k, v in layer_feats(s.get("layers")).items()})
            for k in ("autopsy_rescue_layers", "autopsy_sufficient_layers", "autopsy_exact_cause_layers"):
                rec[k] = r.get(k)
            for sp in ("splice@2", "splice@3", "splice@5", "head@2"):
                a = arms.get(sp, {}).get(idx)
                if a and idx in ref:
                    rec[f"delta_{sp.replace('@', '')}"] = score(a) - score(ref[idx])
            rows.append(rec)
    return rows


def autopsy_summary(rows):
    out = []
    for grp in ("all", "damaged", "improved", "same"):
        R = [r for r in rows if grp == "all" or r.get("outcome") == grp]
        if not R:
            continue
        F = [r for r in R if r.get("first_flip_call") is not None]

        def med(k, rr=F):
            v = [r[k] for r in rr if r.get(k) is not None]
            return statistics.median(v) if v else None

        def mean(k, rr=F):
            v = [r[k] for r in rr if r.get(k) is not None]
            return statistics.mean(v) if v else None
        out.append(dict(model="sdar", group=grp, n=len(R), share_any_flip=len(F) / len(R),
                        flip_share_mean=mean("flip_share", R), first_flip_canvas_median=med("first_flip_canvas"),
                        first_flip_call_median=med("first_flip_call"),
                        share_first_flip_c1t1=sum(1 for r in F if r["first_flip_canvas"] == 1 and
                                                  r["first_flip_call"] == 1) / max(len(F), 1),
                        share_accept_set_flip=sum(1 for r in F if r["first_flip_kind"] == "accept_set") / max(len(F), 1),
                        flip_row_margin_median=med("flip_row_margin"), min_masked_margin_median=med("min_masked_margin"),
                        share_flip_row_is_min_margin=sum(1 for r in F if r.get("flip_row_is_min_margin")) /
                        max(len(F), 1),
                        rescue_layers_mean=mean("autopsy_rescue_layers"),
                        share_single_layer_rescue=sum(1 for r in F if (r.get("autopsy_rescue_layers") or 0) > 0) /
                        max(len(F), 1),
                        sufficient_layers_mean=mean("autopsy_sufficient_layers"),
                        exact_cause_layers_mean=mean("autopsy_exact_cause_layers"),
                        err_med_at_flip_median=med("err_med"), miss_max_at_flip_median=med("miss_max")))
    return out


def divergence_rows(steps_by_model, data):
    """Censored designs (LLaDA / DG): per item, does fix@95's trajectory leave all-kept's, and when (first step whose
    next input differs); split by outcome."""
    rows = []
    for model, steps in steps_by_model.items():
        if model == "sdar":
            continue
        items = defaultdict(list)
        for s in steps:
            items[(s["cohort"], s["idx"])].append(s)
        per = []
        for (cohort, idx), ss in items.items():
            arms = data.get((model, cohort), {})
            ak, fx = arms.get("allkept_fa4", {}).get(idx), arms.get("fix@95", {}).get(idx)
            div = next((s for s in ss if s["y"]), None)
            d = score(fx) - score(ak) if ak and fx else None
            per.append(dict(diverged=div is not None, step=div["j"] if div else None, c=div["c"] if div else None,
                            t=div["t"] if div else None, d=d,
                            outcome=None if d is None else "damaged" if d <= -CHANGED else "improved" if d >= CHANGED
                            else "same"))
        for grp in ("all", "damaged", "improved", "same"):
            P = [x for x in per if grp == "all" or x["outcome"] == grp]
            if not P:
                continue
            D = [x for x in P if x["diverged"]]
            rows.append(dict(model=model, group=grp, n=len(P), share_diverged=len(D) / len(P),
                             share_diverged_c1t1=sum(1 for x in D if x["c"] == 1 and x["t"] == 1) / len(P),
                             first_div_step_median=statistics.median(x["step"] for x in D) if D else None,
                             first_div_canvas_median=statistics.median(x["c"] for x in D) if D else None))
    return rows


# ================================================================================================ WS2 counterfactual
def c1t1_pair(a, b, masked):
    idx = [i for i, v in enumerate(masked) if v]
    A = {i for i in idx if a["acc"][i]}
    B = {i for i in idx if b["acc"][i]}
    U = A | B
    out = dict(accept_jacc_dist=1 - len(A & B) / len(U) if U else 0.0, accept_sym=len(A ^ B),
               transfer_same=int(A == B and all(a["x0"][i] == b["x0"][i] for i in A)),
               argmax_flip=sum(a["x0"][i] != b["x0"][i] for i in idx) / max(len(idx), 1),
               dconf_max=max((abs(a["conf"][i] - b["conf"][i]) for i in idx), default=0.0),
               dconf_mean=statistics.mean(abs(a["conf"][i] - b["conf"][i]) for i in idx) if idx else 0.0)
    return out


C1_PAIRS = (("fix@97", "fix@90"), ("fix@95", "fix@85"), ("fix@95", "allkept_fa4"), ("fix@97", "allkept_fa4"),
            ("fix@90", "allkept_fa4"), ("fix@85", "allkept_fa4"), ("native_dense", "allkept_fa4"))


def c1t1_records(data):
    """``{(model, cohort): {idx: {signal: value}}}`` of Canvas 1 Call 1 audits."""
    out = defaultdict(dict)
    for cohort in CELLS["sdar"]:                                       # SDAR: public c1t1.jsonl
        for run in SDAR_RUNS:
            f = c.STUDY / run / f"sdar_{cohort}" / "c1t1.jsonl"
            if f.exists():
                for line in f.read_text().splitlines():
                    r = json.loads(line)
                    out[("sdar", cohort)][int(r["idx"])] = {k: v for k, v in r.items() if "|" in k}
    for cohort in CELLS["llada"]:                                      # LLaDA: private step 0 of the c1@ arms
        sub = f"llada_{cohort}"
        arms = load_root(c.STUDY / LLADA_RUN).get(("llada", cohort), {})
        for idx in sorted(arms.get("allkept_fa4", {})):
            st = {}
            for a in ("allkept_fa4", "fix@97", "fix@95", "fix@90", "fix@85", "native_dense"):
                name = a if a == "allkept_fa4" else f"c1@{a}"
                sh = load_shard(LLADA_RUN, sub, name, idx)
                if sh and sh["steps"]:
                    st[a] = sh["steps"][0]
            if "allkept_fa4" not in st:
                continue
            masked = st["allkept_fa4"]["masked"]
            rec = {}
            for x, y in C1_PAIRS:
                if x in st and y in st:
                    for k, v in c1t1_pair(st[x], st[y], masked).items():
                        rec[f"{x}|{y}|{k}"] = v
            for x in st:
                kl = st[x].get("kl")
                if kl:
                    mk = [kl[i] for i in range(len(kl)) if masked[i]]
                    rec[f"{x}|kl_mean"] = statistics.mean(mk) if mk else 0.0
                    rec[f"{x}|kl_max"] = max(mk, default=0.0)
            fx = load_shard(LLADA_RUN, sub, "fix@95", idx)
            if fx and fx["steps"] and fx["steps"][0].get("layers"):
                f = layer_feats(fx["steps"][0]["layers"])
                rec.update({f"fix@95|{k}": v for k, v in f.items()})
            out[("llada", cohort)][idx] = rec
    from experiments.gate2d_runner import arm_dir
    for sub, label in G2D_CELLS.items():                          # Gate 2D: step 0 of every fixed tier (same process)
        model = sub.split("_")[0]
        ak_dir = G2D_SHARDS / sub / "allkept_fa4"
        for f in sorted(ak_dir.glob("item_*.json")) if ak_dir.exists() else []:
            idx = int(f.stem.split("_")[1])
            st = {}
            for a in ("allkept_fa4", "fix@97", "fix@95", "fix@90", "fix@85"):
                p = G2D_SHARDS / sub / arm_dir(a) / f.name
                if p.exists():
                    s0 = next((x for x in json.loads(p.read_text())["steps"] if not x.get("enc")), None)
                    if s0:
                        st[a] = dict(acc=s0["accepted"], x0=s0["x0"], conf=s0["conf"],
                                     masked=s0.get("masked") or [True] * len(s0["accepted"]))
            if "allkept_fa4" not in st:
                continue
            masked = st["allkept_fa4"]["masked"]
            rec = {}
            for x, y in C1_PAIRS:
                if x in st and y in st and len(st[x]["acc"]) == len(st[y]["acc"]):
                    for k, v in c1t1_pair(st[x], st[y], masked).items():
                        rec[f"{x}|{y}|{k}"] = v
            out[(model, label)][idx] = rec
    arms = load_root(c.STUDY / "ws_dg/attempt001").get(("dg", "lbv1"), {})   # DG: step 0 of full runs
    for idx in sorted(arms.get("allkept_fa4", {})):
        st = {}
        for a in ("allkept_fa4", "fix@97", "fix@95", "fix@90", "fix@85", "dense_piecewise", "fix@95#r2"):
            sh = load_shard("ws_dg/attempt001", "dg_lbv1", a, idx)
            if sh and sh["steps"]:
                s0 = next((s for s in sh["steps"] if not s.get("enc")), None)
                if s0:
                    st[a] = dict(acc=s0["accepted"], x0=s0["x0"], conf=s0["conf"])
        if "allkept_fa4" not in st:
            continue
        masked = [True] * len(st["allkept_fa4"]["acc"])
        rec = {}
        for x, y in C1_PAIRS + (("dense_piecewise", "allkept_fa4"), ("fix@95#r2", "fix@95")):
            if x in st and y in st and len(st[x]["acc"]) == len(st[y]["acc"]):
                for k, v in c1t1_pair(st[x], st[y], masked).items():
                    rec[f"{x}|{y}|{k}"] = v
        out[("dg", "lbv1")][idx] = rec
    return out


def oracle_skip(arms, idx, tol=1.0):
    ref = arms.get("allkept_fa4", {}).get(idx)
    tiers = [t for t in TIERS if idx in arms.get(t, {})]
    if ref is None or len(tiers) < 2:
        return None
    for t in tiers:
        if score(arms[t][idx]) >= score(ref) - tol:
            return int(t[4:]) / 100
    return 0.0


SIGNALS = ("fix@95|fix@85|accept_jacc_dist", "fix@95|fix@85|argmax_flip", "fix@95|fix@85|dconf_max",
           "fix@97|fix@90|accept_jacc_dist", "fix@97|fix@90|dconf_max", "fix@95|allkept_fa4|accept_jacc_dist",
           "fix@95|allkept_fa4|dconf_max", "fix@95|allkept_fa4|transfer_same", "fix@95|kl_mean", "fix@95|kl_max",
           "native_dense|allkept_fa4|accept_jacc_dist", "native_dense|allkept_fa4|dconf_max",
           "native_dense|kl_mean", "fix@95|err_med", "fix@95|miss_mean", "fix@95|est_max")


def counterfactual_rows(data, c1):
    rows, cell_sig = [], defaultdict(dict)
    for model, cells in WS2_CELLS.items():
        pooled = defaultdict(lambda: ([], [], []))
        for cohort in cells:
            arms = data.get((model, cohort), {})
            recs = c1.get((model, cohort), {})
            ref, f95 = arms.get("allkept_fa4", {}), arms.get("fix@95", {})
            for sig in SIGNALS:
                xs, dmg, ors = [], [], []
                for idx, r in recs.items():
                    v = r.get(sig)
                    if v is None or idx not in ref or idx not in f95:
                        continue
                    if sig.endswith("transfer_same"):
                        v = 1 - v
                    xs.append(float(v))
                    dmg.append(score(ref[idx]) - score(f95[idx]) >= CHANGED)
                    ors.append(oracle_skip(arms, idx))
                if not xs:
                    continue
                ok = [(x, o) for x, o in zip(xs, ors) if o is not None]
                rows.append(dict(model=model, cohort=cohort, signal=sig, n=len(xs), mean_signal=float(np.mean(xs)),
                                 share_nonzero=float(np.mean([x > 0 for x in xs])), n_damaged=int(sum(dmg)),
                                 auroc_damage=auroc(xs, dmg),
                                 spearman_oracle_skip=spearman([x for x, _ in ok], [o for _, o in ok]) if len(ok) >= 5
                                 else None))
                pooled[sig][0].extend(xs)
                pooled[sig][1].extend(dmg)
                pooled[sig][2].extend(ors)
                cell_sig[sig][(model, cohort)] = (float(np.mean(xs)), float(np.mean(
                    [score(ref[i]) - score(f95[i]) for i in recs if i in ref and i in f95])))
        for sig, (xs, dmg, ors) in pooled.items():
            ok = [(x, o) for x, o in zip(xs, ors) if o is not None]
            rows.append(dict(model=model, cohort="pooled", signal=sig, n=len(xs), mean_signal=float(np.mean(xs)),
                             share_nonzero=float(np.mean([x > 0 for x in xs])), n_damaged=int(sum(dmg)),
                             auroc_damage=auroc(xs, dmg),
                             spearman_oracle_skip=spearman([x for x, _ in ok], [o for _, o in ok]) if len(ok) >= 5
                             else None))
    for sig, cells in cell_sig.items():
        if len(cells) >= 4:
            ms = list(cells.values())
            rows.append(dict(model="all", cohort="cells", signal=sig, n=len(cells),
                             cell_rank_agreement=spearman([m[0] for m in ms], [m[1] for m in ms])))
    return rows


def routing_rows(data, c1, signal="fix@95|fix@85|dconf_max", pairs=(("fix@95", "fix@85"), ("fix@97", "fix@90"))):
    """Request-level verify-then-route, exact offline for SDAR / LLaDA: the C1T1 forward of both budgets is shared
    state, so routing to the denser tier yields exactly that tier's recorded trajectory. Cost: the routed tier's own
    EffKV/canvas + one extra C1T1 forward at the denser budget per request (charged per canvas)."""
    rows = []
    for model in ("sdar", "llada"):
        for sparse, dense in pairs:
            sig = signal if sparse == "fix@95" else signal.replace("fix@95|fix@85", "fix@97|fix@90")
            items = []
            for cohort in CELLS[model]:
                arms = data.get((model, cohort), {})
                recs = c1.get((model, cohort), {})
                A, B, ref = arms.get(sparse, {}), arms.get(dense, {}), arms.get("allkept_fa4", {})
                for idx, r in recs.items():
                    if idx in A and idx in B and r.get(sig) is not None and A[idx].get("effkv_per_canvas") and \
                            B[idx].get("effkv_per_canvas"):
                        items.append(dict(cell=cohort, s=float(r[sig]), a=score(A[idx]), b=score(B[idx]),
                                          ka=A[idx]["effkv_per_canvas"], kb=B[idx]["effkv_per_canvas"],
                                          verify=B[idx]["effkv_per_call"] / max(A[idx]["C"], 1),
                                          ak=score(ref[idx]) if idx in ref else None))
            if len(items) < 10:
                continue
            S = np.array([x["s"] for x in items])
            for q in (0.0, 0.5, 0.7, 0.8, 0.9, 1.0):
                thr = np.quantile(S, q) if 0 < q < 1 else (-np.inf if q == 0.0 else np.inf)
                route = S > thr if q < 1 else np.zeros(len(items), dtype=bool)
                share = float(route.mean())
                acc = np.array([x["b"] if rt else x["a"] for x, rt in zip(items, route)])
                rnd = np.array([share * x["b"] + (1 - share) * x["a"] for x in items])
                cost = np.array([(x["kb"] if rt else x["ka"]) + (x["verify"] if 0 < q < 1 else 0.0)
                                 for x, rt in zip(items, route)])
                cells = defaultdict(list)
                for x, a_, r_ in zip(items, acc, rnd):
                    cells[x["cell"]].append(a_ - r_)
                b = strat_boot(list(cells.values()))
                rows.append(dict(model=model, sparse=sparse, dense=dense, signal=sig, quantile=q, n=len(items),
                                 share_routed_dense=share, acc_routed=float(acc.mean()), acc_random_same_share=float(
                                     rnd.mean()), gain_vs_random=b["delta"], gain_ci_lo=b["ci_lo"],
                                 gain_ci_hi=b["ci_hi"], acc_sparse=float(np.mean([x["a"] for x in items])),
                                 acc_dense=float(np.mean([x["b"] for x in items])),
                                 effkv_per_canvas=float(cost.mean()),
                                 oracle_acc_same_share=_oracle(items, share)))
    return rows


def _oracle(items, share):
    gain = sorted(((x["b"] - x["a"]) for x in items), reverse=True)
    k = int(round(share * len(items)))
    return float(np.mean([x["a"] for x in items]) + sum(gain[:k]) / len(items))


# ================================================================================================ WS3
WS3_REF = ("fix@95", "fix@97")


def hmmx_rows(data):
    rows = []
    pooled = defaultdict(lambda: defaultdict(list))
    for model, cells in (("sdar", CELLS["sdar"]), ("llada", CELLS["llada"] + ("lbv2",)), ("dg", ("lbv1", "lbv2"))):
        for cohort in cells:
            arms = data.get((model, cohort), {})
            for arm in sorted(arms):
                if not (arm.startswith("hmmx@") or arm in WS3_REF or arm == "allkept_fa4"):
                    continue
                R = arms[arm]
                rec = dict(model=model, cohort=cohort, arm=arm, n=len(R), score=float(np.mean([score(r) for r in
                                                                                              R.values()])),
                           effkv_per_call=_mean(R, "effkv_per_call"), effkv_per_canvas=_mean(R, "effkv_per_canvas"),
                           N=_mean(R, "N"), N_over_C=_mean(R, "N_over_C"), T=_mean(R, "T"),
                           source=",".join(sorted({r.get("source", "") for r in R.values()})))
                for ref in WS3_REF + ("allkept_fa4",):
                    if ref == arm or ref not in arms:
                        continue
                    common = sorted(set(R) & set(arms[ref]))
                    if not common:
                        continue
                    d = np.array([score(R[i]) - score(arms[ref][i]) for i in common])
                    rec[f"delta_vs_{ref}"] = float(d.mean())
                    rec[f"n_vs_{ref}"] = len(common)
                    ek = [R[i].get("effkv_per_canvas") for i in common]
                    er = [arms[ref][i].get("effkv_per_canvas") for i in common]
                    if all(x is not None for x in ek + er) and sum(er):
                        rec[f"effkv_canvas_ratio_vs_{ref}"] = sum(ek) / sum(er)
                    if model != "dg":
                        pooled[(arm, ref)][model].append(d)
                live = [r.get("ctrl_live_solves") for r in R.values() if r.get("ctrl_live_solves") is not None]
                if live:
                    rec["live_solves_mean"] = float(np.mean(live))
                    sh = [r.get("ctrl_live_shift_mean") for r in R.values() if r.get("ctrl_live_shift_mean") is not None]
                    rec["live_shift_mean"] = float(np.mean(sh)) if sh else None
                rows.append(rec)
    for (arm, ref), by_model in pooled.items():
        allg = [g for gs in by_model.values() for g in gs]
        b = strat_boot(allg)
        row = dict(model="sdar+llada", cohort="pooled", arm=arm, contrast=f"vs_{ref}", n=b["n"], delta=b["delta"],
                   ci_lo=b["ci_lo"], ci_hi=b["ci_hi"], cells=len(allg))
        for m, gs in by_model.items():
            bm = strat_boot(gs)
            row[f"delta_{m}"] = bm["delta"]
            row[f"ci_lo_{m}"], row[f"ci_hi_{m}"] = bm["ci_lo"], bm["ci_hi"]
            row[f"cells_{m}"] = len(gs)
        rows.append(row)
    return rows


def _mean(R, k):
    v = [r.get(k) for r in R.values() if r.get(k) is not None]
    return float(np.mean(v)) if v else None


def parity_rows():
    rows = []
    for run in ("ws3_acc/attempt001", "ws3_acc/attempt002"):
        for f in sorted((c.STUDY / run).glob("*_*/parity.jsonl")):
            P = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
            if not P:
                continue
            rows.append(dict(run=run, cell=f.parent.name, items=len(P),
                             lam_max_abs_diff=max(p["lam_max_abs_diff"] for p in P),
                             same_alloc_97=float(np.mean([p["hmmx@97:c2|same_alloc"] for p in P])),
                             same_alloc_95=float(np.mean([p["hmmx@95:c2|same_alloc"] for p in P])),
                             same_alloc_97_c15=float(np.mean([p["hmmx@97:c1.5|same_alloc"] for p in P])),
                             ref_probe_ms_median=1e3 * statistics.median(p["ref_probe_seconds"] for p in P),
                             fused_curve_ms_median=1e3 * statistics.median(p["fused_curve_seconds"] for p in P)))
    return rows


# ================================================================================================ main
def build(write=True):
    data, parity = load_all()
    out = {}
    out["bifurcation"] = bifurcation_rows(data)
    out["agreement"] = agreement_rows(data)
    out["autopsy_items"] = autopsy_rows(data)
    out["autopsy_summary"] = autopsy_summary(out["autopsy_items"])
    steps = {"sdar": sdar_steps(data),
             "llada": censored_steps("llada", data, LLADA_RUN, tau=TAU["llada"]),
             "dg": censored_steps("dg", data, "ws_dg/attempt001")}
    out["coupled"] = coupled_rows({k: v for k, v in steps.items() if v})
    out["divergence"] = divergence_rows(steps, data)
    # item-level: does the trajectory's own flip count (an oracle signal) predict damage?
    items = out["autopsy_items"]
    lab = [r for r in items if r.get("outcome")]
    if lab:
        out["coupled"].append(dict(model="sdar", label="item_damaged", feature="oracle_flip_steps (exact count)",
                                   n_steps=len(lab), n_flip=sum(r["outcome"] == "damaged" for r in lab),
                                   auroc=auroc([r["flip_steps"] for r in lab], [r["outcome"] == "damaged" for r in lab]),
                                   design="item-level, exact flips of the whole trajectory"))
        out["coupled"].append(dict(model="sdar", label="item_changed", feature="oracle_flip_steps (exact count)",
                                   n_steps=len(lab), n_flip=sum(r["outcome"] != "same" for r in lab),
                                   auroc=auroc([r["flip_steps"] for r in lab], [r["outcome"] != "same" for r in lab]),
                                   design="item-level, exact flips of the whole trajectory"))
    c1 = c1t1_records(data)
    out["counterfactual"] = counterfactual_rows(data, c1)
    out["routing"] = routing_rows(data, c1)
    out["hmmx"] = hmmx_rows(data)
    out["parity"] = parity_rows()
    out["steps_n"] = {k: len(v) for k, v in steps.items()}
    out["gate2e_parity"] = parity
    if write:
        F = c.FINAL
        F.mkdir(parents=True, exist_ok=True)
        c.write_csv(F / "ws1_failure_autopsy.csv", _union(
            [dict(table="arm_vs_allkept", **r) for r in out["bifurcation"]] +
            [dict(table="set_agreement", **r) for r in out["agreement"]] +
            [dict(table="autopsy_summary", **r) for r in out["autopsy_summary"]] +
            [dict(table="censored_divergence", **r) for r in out["divergence"]] +
            [dict(table="autopsy_item", **r) for r in out["autopsy_items"]]))
        c.write_csv(F / "ws1_coupled_signal_audit.csv", _union(out["coupled"]))
        c.write_csv(F / "ws2_counterfactual_audit.csv", _union(
            [dict(table="c1t1_signal", **r) for r in out["counterfactual"]] +
            [dict(table="offline_routing", **r) for r in out["routing"]]))
        c.write_csv(F / "ws3_hmmx_refined.csv", _union(
            [dict(table="arm", **r) for r in out["hmmx"]] + [dict(table="probe_parity", **r) for r in out["parity"]]))
    return out


def _union(rows):
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    return [{k: r.get(k) for k in cols} for r in rows]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--no-write", action="store_true")
    p.add_argument("--show", nargs="*", default=None)
    args = p.parse_args(argv)
    out = build(write=not args.no_write)
    for k in (args.show or []):
        for r in out.get(k, []):
            print(json.dumps({a: (round(b, 4) if isinstance(b, float) else b) for a, b in r.items()}))
    print(json.dumps(out["steps_n"]))


if __name__ == "__main__":
    main()
