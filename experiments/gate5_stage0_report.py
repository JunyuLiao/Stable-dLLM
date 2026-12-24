"""Gate 5 Stage 0 (D-104) tables and Stage 1 cost projection (CPU only; public records in, public aggregates out).

Cost model. One item costs ``prefill(P) + N * step``. Thinking panels: dense seconds per item are the probe's own, weighted by the official
stratum counts; every other arm is dense times its step-time ratio (same number of steps assumed). LongBench v1: steps per item come from each
task's earlier Gate 2F / 2J records plus this probe, step time and prefill are fits in the prompt length, summed over all 3,750 real prompt lengths.
Arms timed in this probe use the measured ratio; the others use their ratio to MAGE in earlier gates, which ran on the same runners.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import collections  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate5_stage0_common as c  # noqa: E402

RES = REPO / "results"
S1, S2, S3 = (RES / x for x in ("gate2s1_paper_sota_e2e_20261215", "gate2s2_dg_fair_sota_20261216", "gate2s3_humaneval164_20261216"))
THINK = ("math", "lcb", "aime")
MATH_SUBSET = 100                                                 # MATH-500 items (official level mix) for the baselines on SDAR / LLaDA
SUBSET = 50                                                        # LongBench items per task in the cheaper baseline option
OFFICIAL = dict(math=dict(level1=43, level2=90, level3=105, level4=128, level5=134), aime=dict(aime24=30, aime25=30),
                lcb_v6_increment_175=dict(easy=43, medium=52, hard=80), lcb_v5_window_279=dict(easy=67, medium=89, hard=123), lcb_full_window_454=dict(easy=110, medium=141, hard=203))
# Length from which the locked sparse step beats dense at B = 1: Gate 3 crossover table (LLaDA interpolated); DG has only a
# bracket: on matched LongBench v2 items (Gate 2S-2) the sparse step costs 1.16x dense below 60K, 1.05x at 60-100K and 0.87x above 100K.
LSTAR = dict(sdar=4096, llada=7074, dg=None)
DG_BRACKET = (60000, 100000)
FAMILIES = {"MAGE": ("sota:mage@paper_k1024_d2", "sota:mage@paper_k1024"), "Sparse-dLLM": ("sota:sparse_d@paper_r30",), "Step-dLLM": ("sota:step_dllm@paper_d4",),
            "FlashBlock": ("sota:flashblock@tau2",), "RISA": ("sota:risa@paper_def",), "BLASST": ("sota:blasst@paper_cal70",)}
SHORT = {"MAGE": ("sota:mage@paper_k512_d2", "sota:mage@paper_k512_d5"), "Sparse-dLLM": ("sota:sparse_d@paper_short",), "Step-dLLM": ("sota:step_dllm@paper_short",),
         "FlashBlock": ("sota:flashblock@tau2",), "RISA": ("sota:risa@paper_def",), "BLASST": ("sota:blasst@paper_cal50",)}
PRIOR = dict(sdar=dict(short=S3 / "stage1_sdar/attempt001", l32=S1 / "stage1_ruler/attempt001/sdar_ruler32k"),
             llada=dict(short=S3 / "stage2_llada/attempt001", l32=S1 / "stage1_ruler/attempt001/llada_ruler32k", l128=S1 / "stage1_ruler/attempt001/llada_ruler128k"),
             dg=dict(short=S3 / "stage3_dg/attempt001", l32=S2 / "stage1_ruler32k/attempt001/dg_ruler32k", l128=S2 / "stage2_ruler128k/attempt001/dg_ruler128k"))


def seconds(r):
    return next((r[k] for k in ("S_seconds", "S_audit_seconds", "seconds") if r.get(k) is not None), None)


def prior(model, where):
    """arm -> (median L, median step ms) of one earlier panel."""
    out = {}
    for f in sorted(PRIOR[model][where].glob("**/records.jsonl")):
        if "/private/" in str(f) or "failed" in str(f):
            continue
        rows = [r for r in c.load_jsonl(f) if r.get("N")]
        if rows and (rows[0]["arm"] not in out or len(rows) > out[rows[0]["arm"]][2]):
            out[rows[0]["arm"]] = (float(np.median([r["prompt_tokens"] + r["T"] / 2 for r in rows])), float(np.median([1e3 * seconds(r) / r["N"] for r in rows])), len(rows))
    return out


def dense_rows(model, panel):
    p = c.PROBE / "dense" / model / f"{panel}.jsonl"
    if not p.exists():
        return []
    rows, s = c.load_jsonl(p), c.STUDY / "scoring/attempt001" / model / f"{panel}.jsonl"
    score = {r["item_key"]: r for r in c.load_jsonl(s)} if s.exists() else {}
    return [dict(r, score=score.get(r["item_key"], {}).get("score"), has_final=score.get(r["item_key"], {}).get("has_final_answer")) for r in rows]


def weights(rows, counts):
    """Per-row weights so that strata count as in the official split; strata without a probe item are dropped and reported."""
    n = collections.Counter(r["stratum"] for r in rows)
    w = np.array([counts[r["stratum"]] / n[r["stratum"]] for r in rows], float)
    return w / w.sum(), sorted(set(counts) - set(n))


def wmean(x, w):
    return float(np.dot(x, w))


def boot(rows, counts, fn, n=2000):
    """Stratified bootstrap 90% interval of a weighted statistic."""
    g, by = np.random.default_rng(0), collections.defaultdict(list)
    for r in rows:
        by[r["stratum"]].append(r)
    vals = []
    for _ in range(n):
        s = [v[i] for v in by.values() for i in g.integers(0, len(v), len(v))]
        vals.append(fn(s, weights(s, counts)[0]))
    return [round(float(x), 2) for x in np.percentile(vals, (5, 95))]


# ================================================================================================ dense table
def dense_table():
    out = []
    for m in c.MODELS:
        for p in THINK:
            rows = dense_rows(m, p)
            if not rows:
                continue
            counts = OFFICIAL["lcb_v6_increment_175" if p == "lcb" else p]
            w, missing = weights(rows, counts)
            T, N, C, P = (np.array([r[k] for r in rows], float) for k in ("T", "N", "C", "prompt_tokens"))
            L = P + T
            row = dict(model=m, panel=p, n=len(rows), cap=rows[0]["cap"], raw_accuracy=float(np.mean([r["score"] for r in rows])) if rows[0]["score"] is not None else None,
                       official_mix_accuracy=wmean([r["score"] for r in rows], w) if rows[0]["score"] is not None else None, strata_missing=missing,
                       T_mean=float(T.mean()), **{f"T_p{q}": float(np.percentile(T, q)) for q in (50, 75, 90)}, share_T_ge_4K=float((T >= 4096).mean()), share_T_ge_8K=float((T >= 8192).mean()),
                       C_mean=float(C.mean()), N_mean=float(N.mean()), N_over_C=float(N.sum() / C.sum()), cap_hit=float(np.mean([r["at_cap"] for r in rows])),
                       no_final_answer=float(np.mean([not r["has_final"] for r in rows])) if rows[0]["has_final"] is not None else None,
                       s_per_item=float(np.mean([r["W_seconds"] for r in rows])), S_over_N_ms=float(1e3 * sum(r["S_seconds"] for r in rows) / N.sum()), L_max=float(L.max()))
            star = LSTAR[m] or DG_BRACKET[0]
            grown = np.clip((L - star) / np.maximum(T, 1), 0, 1)                         # share of the answer decoded beyond L*
            row.update(L_star=star, L_star_is="lower end of a bracket" if m == "dg" else "Gate 3 crossover, B = 1", share_items_past_L_star=float((L > star).mean()),
                       share_steps_past_L_star=float((grown * N).sum() / N.sum()))
            out.append({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})
    return out


def longbench_table():
    out = []
    for m in c.MODELS:
        for p in ("lbv1", "lbv1_raw"):
            rows = dense_rows(m, p)
            if rows:
                L = np.array([r["prompt_tokens"] + r["T"] for r in rows])
                out.append(dict(model=m, panel=p, n=len(rows), mean_score=round(float(np.mean([r["score"] for r in rows])), 1) if rows[0]["score"] is not None else None,
                                T_mean=round(float(np.mean([r["T"] for r in rows])), 1), N_over_C=round(sum(r["N"] for r in rows) / sum(r["C"] for r in rows), 2),
                                cap_hit=round(float(np.mean([r["at_cap"] for r in rows])), 3), s_per_item=round(float(np.mean([r["W_seconds"] for r in rows])), 2),
                                share_past_L_star=round(float((L > (LSTAR[m] or DG_BRACKET[0])).mean()), 3), truncated=sum(r["truncated"] for r in rows)))
    return out


# ================================================================================================ arm ratios
def timing_file(model):
    return c.PROBE / "timing" / ("dg_settled.jsonl" if model == "dg" else f"{model}.jsonl")       # amendment 001


def timing_ratios(model):
    """(panel kind, arm) -> step-time ratio to the dense arm of the same item, median over items (robust to a first-use compile)."""
    f = timing_file(model)
    rows = [r for r in (c.load_jsonl(f) if f.exists() else []) if not r.get("compiles_inside")]
    base, out = {}, collections.defaultdict(list)
    ref = "dense_piecewise" if model == "dg" else c.DENSE[model]
    for r in rows:
        if r["arm"] == ref:
            base[r["item_key"]] = r
    for r in rows:
        if r["arm"] != ref and r["item_key"] in base:
            out["lbv1" if r["panel"] == "lbv1" else "think", r["arm"]].append(r["S_over_N_ms"] / base[r["item_key"]]["S_over_N_ms"])
    return {k: float(np.median(v)) for k, v in out.items()}, base


def full_over_piecewise(base):
    """DG only: the timing check runs under PIECEWISE; dense FULL on the same items gives the runner factor."""
    v = []
    for p in ("math", "lcb", "lbv1"):
        full = {r["item_key"]: r for r in dense_rows("dg", p)}
        v += [b["S_over_N_ms"] / full[k]["S_over_N_ms"] for k, b in base.items() if k in full]
    return float(np.exp(np.mean(np.log(v)))) if v else 1.25


def pick(table, names):
    return next((table[n] for n in names if n in table), None)


def stable_ratio(model):
    """Locked arm over dense, pooled step time on the paired LongBench items of Gate 2J (150 / 150 / 80 items, same runner and arm)."""
    d = lb_data(model)
    ms = lambda a: sum(x[4] for x in d[a] if x[6] == "gate2j") / sum(x[3] for x in d[a] if x[6] == "gate2j")
    return float(ms(c.STABLE[model]) / ms(c.DENSE[model]))


def think_ratios(model):
    """family -> decode-time ratio to the headline dense arm at the short lengths of thinking panels."""
    t, base = timing_ratios(model)
    runner = full_over_piecewise(base) if model == "dg" else 1.
    short, l32 = prior(model, "short"), prior(model, "l32")
    dense = "dense_piecewise" if model == "dg" else "native_dense"
    earlier = {f: pick(short, SHORT[f])[1] / short[dense][1] for f in FAMILIES}
    mage = t.get(("think", c.MAGE[model]))
    scale = mage / earlier["MAGE"] if mage else 1.
    out = {f: runner * (mage if f == "MAGE" and mage else earlier[f] * scale) for f in FAMILIES}
    probe, pooled = t.get(("think", c.STABLE[model])), stable_ratio(model)
    return dict(stable=runner * probe if model == "dg" and probe else pooled, stable_probe_median=runner * probe if probe else None, stable_earlier_pooled=pooled, sota=out, runner_factor=runner,
                mage_probe_over_earlier=scale, timed=dict(stable=bool(probe), mage=bool(mage)))


# ================================================================================================ projection
def think_cost(model, panel, split):
    rows = dense_rows(model, panel)
    if not rows:
        return None
    counts, r = OFFICIAL[split], think_ratios(model)
    n, (w, missing) = sum(counts.values()), weights(rows, counts)
    dense = wmean([x["W_seconds"] for x in rows], w) * n / 3600
    lo, hi = boot(rows, counts, lambda s, v: wmean([x["W_seconds"] for x in s], v) * n / 3600)
    total = dense * (1 + 3 * r["stable"] + sum(r["sota"].values()))
    return dict(items=n, dense_h=dense, dense_h_90=[lo, hi], stable_each_h=dense * r["stable"], stable_3_h=3 * dense * r["stable"], sota_h={f: dense * v for f, v in r["sota"].items()},
                sota_6_h=dense * sum(r["sota"].values()), total_h=total, total_h_90=[lo * total / dense, hi * total / dense], strata_without_probe_items=missing)


def lb_data(model):
    """Per-item (task, P, T, N, S, prefill) of the dense and Stable arms: Gate 2F / 2J records plus this probe, one row per item."""
    out = collections.defaultdict(dict)
    files = [f for g in sorted(RES.glob("gate2[fj]_*")) for f in sorted(g.glob("**/records.jsonl")) if "/private" not in str(f) and f"{model}_lbv1" in str(f)]
    for f in files:
        for r in c.load_jsonl(f):
            if r["arm"] in (c.DENSE[model], c.STABLE[model]) and r.get("N") and r.get("prefill_seconds") is not None and seconds(r) is not None:
                out[r["arm"]].setdefault(r["item_key"], (r["task"], r["prompt_tokens"], r["T"], r["N"], seconds(r), r["prefill_seconds"], "gate2j"))
    for r in dense_rows(model, "lbv1"):
        out[r["arm"]]["probe" + r["item_key"]] = (r["task"], r["prompt_tokens"], r["T"], r["N"], r["S_seconds"], r["prefill_seconds"], "probe")
    return collections.defaultdict(list, {a: list(v.values()) for a, v in out.items()})


def fit(x, y, deg):
    x = np.asarray(x, float) / 1e4
    k = np.polyfit(x, y, deg)
    return lambda q: np.maximum(np.polyval(k, np.asarray(q, float) / 1e4), .02)


def lb_cost(model):
    data, lengths = lb_data(model), c.read(c.PRIVATE / "lbv1_lengths.json")
    D = data[c.DENSE[model]]
    dense_step = fit([d[1] for d in D], [d[4] / d[3] for d in D], 1)
    prefill = fit([d[1] for d in D], [d[5] for d in D], 2 if model != "sdar" else 1)
    known = {t: np.mean([d[3] for d in D if d[0] == t]) for t in {d[0] for d in D}}
    stable = stable_ratio(model)
    anchors = [prior(model, w) for w in PRIOR[model]]
    limit = c.WINDOW[model] - c.RESERVE[model]

    def sota_step(f):
        pts = sorted(x[:2] for x in (pick(a, FAMILIES[f] + SHORT[f]) for a in anchors) if x)
        arm = c.MAGE[model] if f == "MAGE" else c.SPARSED if f == "Sparse-dLLM" else c.MAGE[model]
        ref = f if f in ("MAGE", "Sparse-dLLM") else "MAGE"
        rp = sorted(x[:2] for x in (pick(a, FAMILIES[ref] + SHORT[ref]) for a in anchors) if x)
        rec = [r for r in (c.load_jsonl(timing_file(model)) if timing_file(model).exists() else []) if r["panel"] == "lbv1" and r["arm"] == arm]
        scale = rec[0]["S_over_N_ms"] / np.interp(rec[0]["prompt_tokens"], *zip(*rp)) if rec else 1.
        return (lambda L: scale * np.interp(L, *zip(*pts)) / 1e3), float(scale)
    out, tot = {}, collections.Counter()
    steps = {f: sota_step(f) for f in FAMILIES}
    for task, by in lengths.items():
        P = np.minimum(np.asarray(by[model], float), limit)
        N = known.get(task, np.mean(list(known.values())))
        d = N * dense_step(P)
        row = dict(items=len(P), steps_per_item=float(N), prefill_h=float(prefill(P).sum() / 3600), dense_h=float(d.sum() / 3600), stable_each_h=float(stable * d.sum() / 3600),
                   sota_h={f: float((N * s(P)).sum() / 3600) for f, (s, _) in steps.items()})
        out[task] = row
        for k in ("items", "prefill_h", "dense_h", "stable_each_h"):
            tot[k] += row[k]
        for f, v in row["sota_h"].items():
            tot["sota_" + f] += v
    arms, sota = 10, sum(tot["sota_" + f] for f in FAMILIES)
    count = collections.Counter(d[0] for d in D)
    cv = float(np.median([np.std([d[3] for d in D if d[0] == t], ddof=1) / known[t] for t in known if count[t] >= 5]))
    cost = {t: r["dense_h"] + 3 * r["stable_each_h"] + sum(r["sota_h"].values()) for t, r in out.items()}
    rel = float(np.sqrt(sum((v * cv / np.sqrt(max(1, count[t]))) ** 2 for t, v in cost.items())) / (sum(cost.values()) + tot["prefill_h"]))
    sub = {t: min(1., SUBSET / r["items"]) for t, r in out.items()}      # baselines on at most SUBSET items per task
    sota_sub = sum(sub[t] * (sum(r["sota_h"].values()) + (6 * r["prefill_h"] if model == "dg" else 0)) for t, r in out.items())
    shared = model != "dg"                                             # the vLLM worker prefills every request again
    decode = tot["dense_h"] + 3 * tot["stable_each_h"] + sota
    check = [d for d in D if d[6] == "probe"]
    pred = float(sum(d[3] * dense_step(d[1]) + prefill(d[1]) for d in check))
    real = float(sum(d[4] + d[5] for d in check))
    return dict(items=tot["items"], prefill_once_h=tot["prefill_h"], dense_h=tot["dense_h"] + tot["prefill_h"], stable_each_h=tot["stable_each_h"] + (0 if shared else tot["prefill_h"]),
                stable_3_h=3 * (tot["stable_each_h"] + (0 if shared else tot["prefill_h"])), sota_h={f: tot["sota_" + f] + (0 if shared else tot["prefill_h"]) for f in FAMILIES},
                sota_6_h=sota + (0 if shared else 6 * tot["prefill_h"]), total_h=decode + tot["prefill_h"] * (1 if shared else arms), total_without_shared_prefill_h=decode + arms * tot["prefill_h"],
                items_seen_per_task=dict(count), steps_cv_within_task=cv, relative_standard_error=rel, sota_6_h_on_subset=sota_sub, subset_items=int(sum(sub[t] * r["items"] for t, r in out.items())),
                prefill_shared=shared, step_model_vs_probe_items=round(pred / real, 3) if real else None, sota_scale_from_probe={f: round(s, 3) for f, (_, s) in steps.items()}, per_task=out)


def ruler_topup(model):
    """+65 RULER-128K items from the earlier 65 (prefill shared on LLaDA, repeated per arm on DG)."""
    out, root = {}, PRIOR[model]["l128"]
    for f in root.glob("**/records.jsonl"):
        if "/private/" not in str(f):
            r = [x for x in c.load_jsonl(f) if x.get("N")]
            out[r[0]["arm"]] = (float(np.mean([seconds(x) for x in r])), float(np.mean([x["prefill_seconds"] for x in r])))
    names = [next(n for n in FAMILIES[f] if n in out) for f in FAMILIES if any(n in out for n in FAMILIES[f])]
    pre = float(np.mean([v[1] for v in out.values()]))
    dense = out[c.DENSE[model]][0] if c.DENSE[model] in out else out["sota:mage@paper_k1024_d2"][0] * .75
    arms = 4 + len(names)
    sec = dense * 4 + sum(out[n][0] for n in names) + pre * (arms if model == "dg" else 1)
    return dict(items=65, arms=arms, families_with_records=len(names), total_h=65 * sec / 3600, prefill_share=pre * (arms if model == "dg" else 1) / sec)


def batching():
    import csv
    rows, w = list(csv.DictReader(open(RES / "gate2k_paper_hardening_20261223/stage1/live_32k_multiblock.csv"))), {}
    for r in rows:
        w[r["model"], int(r["batch"]), int(r["length"]), r["arm"]] = float(r["W_ms"]) / float(r["blocks"])
    return {f"{m}_{L // 1024}K_{a}": round(8 * v / w[m, 8, L, a], 2) for (m, b, L, a), v in w.items() if b == 1 and (m, 8, L, a) in w and a in ("dense_std", "locked")}


def options(cost):
    """Hours of the full grid and of the recommended cut, per model and panel."""
    full = {p: {m: v["total_h"] for m, v in cost[p].items()} for p in ("longbench_v1_3750", "math_500", "lcb_v6_increment_175", "aime24_25_60")}
    lb, math = cost["longbench_v1_3750"], cost["math_500"]
    cut = dict(longbench_v1_3750={m: v["dense_h"] + v["stable_3_h"] + v["sota_6_h_on_subset"] for m, v in lb.items()},
               math_500={m: v["dense_h"] + v["stable_3_h"] + v["sota_6_h"] * (1. if m == "dg" else MATH_SUBSET / 500) for m, v in math.items()},
               lcb_v6_increment_175={m: full["lcb_v6_increment_175"][m] for m in ("llada", "dg")}, aime24_25_60=dict(dg=full["aime24_25_60"]["dg"]))
    ours = {m: lb[m]["dense_h"] - lb[m]["prefill_once_h"] + lb[m]["stable_3_h"] + math[m]["dense_h"] + math[m]["stable_3_h"] for m in ("sdar", "llada")}
    ours["llada"] += cost["lcb_v6_increment_175"]["llada"]["dense_h"] + cost["lcb_v6_increment_175"]["llada"]["stable_3_h"]
    total = lambda g: dict(per_panel=g, per_model={m: sum(v.get(m, 0.) for v in g.values()) for m in c.MODELS}, total_h=sum(x for v in g.values() for x in v.values()))
    return dict(full_grid=total(full), recommended=dict(total(cut), rule="dense and the three Stable-dLLM levels on every item; the six baselines on 50 LongBench items per task and on 100 MATH-500 items for SDAR and "
                "LLaDA; LiveCodeBench without SDAR; AIME on DiffusionGemma only"), dense_and_stable_decode_hours_in_recommended=ours)


def rounded(x):
    return {k: rounded(v) for k, v in x.items()} if isinstance(x, dict) else [rounded(v) for v in x] if isinstance(x, list) else round(x, 3) if isinstance(x, float) else x


def cmd_cost():
    panels = dict(math_500=("math", "math"), aime24_25_60=("aime", "aime"), lcb_v6_increment_175=("lcb", "lcb_v6_increment_175"), lcb_v5_window_279=("lcb", "lcb_v5_window_279"),
                  lcb_full_window_454=("lcb", "lcb_full_window_454"))
    cost = {name: {m: think_cost(m, *a) for m in c.MODELS} for name, a in panels.items()}
    cost["longbench_v1_3750"] = {m: lb_cost(m) for m in c.MODELS}
    out = dict(gate=c.GATE, utc=c.utc(), **c.git_identity(), options=options(cost), unit="H100 hours, one seed, one request at a time, audited runners", method=" ".join(__doc__.split("\n\n")[1].split()),
               arms="dense + 3 Stable-dLLM skip levels + 6 SOTA families at the paper setting = 10", step_time_ratios={m: think_ratios(m) for m in c.MODELS}, panels=cost,
               ruler128k_topup={m: ruler_topup(m) for m in ("llada", "dg")}, batching_throughput_gain_at_8=batching(),
               batching_note="Gate 2K compiled runtime at 1755 MHz; the audited SOTA runners and the DG worker have no batch path today, so none of this is in the hours above")
    c.write_public(c.FINAL / "cost_projection.json", rounded(out), exist_ok=True)
    for name, by in cost.items():
        print(name, {m: (round(v["dense_h"], 2), round(v["stable_3_h"], 1), round(v["sota_6_h"], 1), round(v["total_h"], 1)) for m, v in by.items() if v})
    for m in c.MODELS:
        v = cost["longbench_v1_3750"][m]
        print("lb", m, {k: rounded(v[k]) for k in ("prefill_once_h", "step_model_vs_probe_items", "sota_scale_from_probe", "total_without_shared_prefill_h")})
    print("options", json.dumps(rounded(out["options"]), indent=1))
    print("ratios", rounded(out["step_time_ratios"]), "\nruler", rounded(out["ruler128k_topup"]), "\nbatch", out["batching_throughput_gain_at_8"])


def cmd_tables():
    d, lb = dense_table(), longbench_table()
    c.write_public(c.FINAL / "dense_probe_table.json", dict(gate=c.GATE, utc=c.utc(), thinking_panels=d, longbench_v1=lb), exist_ok=True)
    for r in d + lb:
        print(json.dumps(r))


if __name__ == "__main__":
    os.umask(0o022)
    dict(cost=cmd_cost, tables=cmd_tables)[sys.argv[1]]()
