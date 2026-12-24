"""Gate 1.17 pre-registration, Stage 2A decisions (DG adaptive rule, fast-fail, Cond-Winner freeze), the generated
Stage 2B / 3 queue plan, and the mechanical 4-criterion GO / NO-GO.

Reads only public per-arm files (LLaDA ``audit.jsonl`` / ``score.json``; SDAR ``records.jsonl`` / ``score.json``;
DiffusionGemma ``<id>_audit.json`` / ``official_scores.json``) through the read-only Gate 1.16 / 1.7 loaders and the
Stage 1 / 3 JSONs; never opens ``private/``. Item-paired, task-stratified 10,000-draw bootstrap.

Subcommands
* ``prereg``  -> ``stage2_screen/attempt001/wave2a_plan.json`` (every pre-registered rule, written BEFORE any Stage 2A
               result exists) and ``queue/plans/stage1_2a.json``.
* ``dgrule``  -> ``stage2_screen/attempt001/dg_rule.json`` + ``queue/plans/stage2a_dg.json`` (after LLaDA / SDAR 32K).
* ``freeze``  -> ``stage2_screen/attempt001/cond_freeze.json`` + ``queue/plans/stage2b3.json`` (empty on fast-fail).
* ``final``   -> the complete ``final_report/attempt001`` set (see ``final``).
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate1_17_common as g  # noqa: E402

PRIMAL = "geo:2:disc=fast"
DRAWS, SEED = 10000, 20261210
RUNAWAY_T = 32768
LLADA = "experiments/gate1_17_llada_runner.py"
SDAR = "experiments/gate1_17_sdar_runner.py"
DGR = "experiments/gate1_17_dg_runner.py"
E2E = "experiments/gate1_17_e2e.py"
REP = "experiments/gate1_17_report.py"
G13 = g.G113
G16 = g.G116
DG_PRIMAL_MASKS = G13 / "stage3_full_verify/attempt001/dg_graphwalks45k_64/geo_2_disc-fast"
DG_EM_LEAF = REPO / ("results/gate1_7_dllm_native_alg_20261205/stage1_attribution_latency/attempt001/"
                     "dg_graphwalks45k_64_blat/uniformx_1.28125_plain")
LL_CURVE = (0.40, 0.50, 0.65)
SD_CURVE = (0.45, 0.55, 0.65)
LL4K_POINTS = (0.50, 0.80)
DG_LAMS = (0.75, 0.80)
VARIANTS = ("rel", "damp")


def arm(fam, lam, cap="c128"):
    return f"cond:{fam}:{lam:.2f}:{cap}"


def arm_dir(name):
    return name.replace(":", "_").replace("=", "-")


def rel(p):
    p = Path(p).resolve()
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else p.name


# ----------------------------------------------------------------------------- pre-registered rules
RULES = dict(
    pre_registered="Gate 1.17 (D-054) Wave 2A rules, written by `gate1_17_report.py prereg` before the lease and "
                   "before any Stage 2A result exists; the queue applies them mechanically",
    cohorts="exposed development only: LLaDA RULER 32K (26), SDAR RULER 32K (26, RMSNorm pin), LLaDA RULER 4K (130), "
            "DG GW-45K dev15 (15); Stage 2B LLaDA / SDAR / DG HumanEval (164), SDAR RULER 4K (130). Gate 2 reserves "
            "sealed",
    fast_fail="ABORT after Stage 2A (skip 2B / 3) unless at least one cond variant (rel_topp c128, rel_damp c128, "
              "rel_topp sq4) reaches >= 87.5 % on LLaDA RULER 32K at lambda = 0.50 AND at least one reaches >= 83.0 % "
              "at lambda = 0.65 (each bar must be met by some variant)",
    dg_adaptive="after LLaDA / SDAR 32K: m(v) = mean accuracy over LLaDA 32K (0.50, 0.65) + SDAR 32K (0.55, 0.65) "
                "for v in {rel_topp c128, rel_damp c128}; if |m(rel) - m(damp)| > 1.5 pp only the leader runs DG "
                "GW-45K (lambda_dg in {0.75, 0.80}, c128), else both variants run",
    winner="score(v) = mean accuracy over LLaDA 32K (0.50, 0.65) + SDAR 32K (0.55, 0.65) + LLaDA 4K (0.50) for v in "
           "{rel_topp c128, rel_damp c128}; Cond-Winner = argmax; if |score difference| <= 0.3 pp the winner is the "
           "zero-extra-constant rel_topp UNLESS rel_damp has clearly lower work: its mean physical optional keep "
           "fraction (1 - GLOBAL skip) over the four 32K cells is <= 0.90 x rel_topp's",
    cap="c128 is primary; if the winner is rel_topp and rel_topp sq4's mean LLaDA 32K accuracy over lambda (0.50, "
        "0.65) exceeds rel_topp c128's by > 0.3 pp the cap law becomes sq4 (its missing SDAR / LLaDA 4K / DG cells are "
        "then run in Stage 2B); rel_damp keeps c128",
    lambda_r32="ONE shared lambda_r32 in {0.50, 0.55} for every LLaDA and SDAR task: acc_L(lambda) = LLaDA 32K "
               "accuracy (0.50 measured; 0.55 linearly interpolated between 0.50 and 0.65), acc_S(lambda) = SDAR 32K "
               "accuracy (0.55 measured; 0.50 interpolated between 0.45 and 0.55); margin(lambda) = min(acc_L - 88.5, "
               "acc_S - 61.5) (the C3 bars); lambda_r32 = argmax margin (ties -> 0.50); the unmeasured cell(s) at "
               "lambda_r32 (LLaDA 32K / 4K at 0.55 or SDAR 32K at 0.50) are run in Stage 2B and the measured value is "
               "what the criteria use",
    lambda_dg="ONE lambda_dg in {0.75, 0.80} (winner variant, its cap): among values with <= 4 / 15 runaways (T >= "
              "32768) maximize GW-45K accuracy, ties within 0.3 pp -> 0.80 (sparser); if none has <= 4 / 15 runaways "
              "maximize accuracy; a winner without DG arms gets them in Stage 2B first",
    stage2b="frozen Cond-Winner at (lambda_r32, cap) on LLaDA HumanEval, SDAR RULER 4K + HumanEval (+ allkept_fa4 in "
            "session), at (lambda_dg, cap) on DG HumanEval; full mode (audit + clean replays, 0 timed captures / "
            "compiles); zero per-benchmark tuning",
    stage3_masks="Primal real maps: LLaDA 32K @95 (Wave 2A, in session), @90 / @97 (Stage 2B in session, record 20); "
                 "SDAR 32K @95 (Wave 2A), @90 (Stage 2B, record 36); DG GW-45K B=64 (Gate 1.13, read-only, as Gate "
                 "1.16). Cond maps: Wave 2A curve points (+ lambda_r32 when it is not on the curve)",
    order="Stage 3 runs after the mask-recording steps and before the Stage 2B accuracy matrix so the core frontier "
          "is protected by the time cutoffs; every step has an admission limit (lease hours) below the 5.5 h cutoff",
)


def stage2a_steps():
    S2A = rel(g.S2A)
    ll32 = [arm(v, x) for x in (0.50, 0.65) for v in VARIANTS] + [arm(v, 0.40) for v in VARIANTS] + \
           [arm("rel", 0.50, "sq4"), arm("rel", 0.65, "sq4"), PRIMAL]
    sd32 = [arm(v, x) for x in SD_CURVE for v in VARIANTS] + [PRIMAL, "allkept_fa4"]
    ll4k = [arm(v, x) for x in LL4K_POINTS for v in VARIANTS]
    return [
        dict(label="s1_all", limit=1.0, argv=["experiments/gate1_17_stage1.py", "all"]),
        dict(label="s2a_llada_ruler32k", limit=2.0, stop=5.5,
             argv=[LLADA, "ruler32k", "95", f"{S2A}/llada_ruler32k", "--mode", "screen", "--record-masks", "20",
                   "--arms", *ll32]),
        dict(label="s2a_sdar_ruler32k", limit=2.5, stop=5.5,
             argv=[SDAR, "run", "ruler32k", "95", f"{S2A}/sdar_ruler32k", "--mode", "audit", "--record-masks", "36",
                   "--arms", *sd32]),
        dict(label="s2a_include_fix1", include=str(g.QUEUE / "plans" / "fix1.json"), halt_on_error=False),
        dict(label="s2a_dgrule", limit=4.0, cpu=True, argv=[REP, "dgrule"]),
        dict(label="s2a_llada_ruler4k", limit=3.0, stop=5.5,
             argv=[LLADA, "ruler4k", "95", f"{S2A}/llada_ruler4k", "--mode", "screen", "--arms", *ll4k]),
        dict(label="s2a_include_dg", include=str(g.QUEUE / "plans" / "stage2a_dg.json")),
        dict(label="s2a_freeze", limit=4.5, cpu=True, argv=[REP, "freeze"]),
        dict(label="s2b3_include", include=str(g.QUEUE / "plans" / "stage2b3.json")),
        dict(label="final_include_fix", include=str(g.QUEUE / "plans" / "fix_final.json"), halt_on_error=False),
    ]


def prereg(args):
    steps = stage2a_steps()
    for st in steps:
        g.sealed_guard(*st.get("argv", []))
    doc = dict(gate="1.17", stage="2A", decision="D-054", rules=RULES,
               curves=dict(llada_ruler32k=LL_CURVE, sdar_ruler32k=SD_CURVE, llada_ruler4k=LL4K_POINTS,
                           dg_gw45k=DG_LAMS),
               primal_references=dict(llada_ruler32k={"90": 89.49, "95": 89.10, "97": 87.18},
                                      llada_ruler4k={"95": 75.90, "97": 71.79, "allkept": 81.63},
                                      dg_gw45k={"B64": 43.02, "B64_runaways": 4, "dense": 53.05},
                                      source="Global_Supervisor/R1_GEO_FAST_LSE_METHOD_SPEC.md 4.1 / handoff D-054"),
               steps=[dict(label=s["label"], argv=s.get("argv", [])[1:], include=s.get("include")) for s in steps],
               report_source_sha256=g.sha(Path(__file__)), utc=g.utc())
    g.write_public(g.S2A / "wave2a_plan.json", doc, exist_ok=args.force)
    qp = g.QUEUE / "plans" / "stage1_2a.json"
    qp.parent.mkdir(parents=True, exist_ok=True)
    with qp.open("w" if args.force else "x") as fh:
        json.dump(steps, fh, indent=1)
    print("prereg written:", [s["label"] for s in steps])


# ----------------------------------------------------------------------------- loaders (read-only Gate 1.16 / 1.7)
CELLS = {"llada_ruler32k": ("llada", "ruler32k", "ruler"), "llada_ruler4k": ("llada", "ruler4k", "ruler"),
         "llada_humaneval": ("llada", "humaneval", "humaneval"), "sdar_ruler32k": ("sdar", "ruler32k", "ruler"),
         "sdar_ruler4k": ("sdar", "ruler4k", "ruler"), "sdar_humaneval": ("sdar", "humaneval", "humaneval"),
         "dg_gw45k": ("dg", "gw45k", "graphwalks"), "dg_humaneval": ("dg", "humaneval", "dg_humaneval")}


def cell_kind(cell):
    base = next(c for c in sorted(CELLS, key=len, reverse=True) if cell.startswith(c))
    return CELLS[base]


def load_arm(cell, d):
    from experiments import gate1_16_report as r16
    model, _, kind = cell_kind(cell)
    items = r16.load(model, kind, d)
    return items, r16.summary(items, kind)


def cell_arms(root, cell):
    """{arm name: (items, summary, dir)} of the completed arms under ``root/cell``."""
    from experiments import gate1_16_report as r16
    out = {}
    base = Path(root) / cell
    if not base.exists():
        return out
    for d in sorted(p for p in base.iterdir() if p.is_dir() and (p / "final_complete.json").exists()):
        try:
            items, s = load_arm(cell, d)
        except (ValueError, FileNotFoundError, KeyError):
            continue
        if items:
            out[r16.arm_name(d)] = (items, s, d)
    return out


def all_arms(cell):
    """Arms of ``cell`` across Stage 2A and 2B (and the per-lambda DG / Primal-mask sub-cells), keyed by arm name;
    Primal at other budgets is keyed ``primal@0.90`` / ``primal@0.97``."""
    out = {}
    for root in (g.S2A, g.S2B):
        if not root.exists():
            continue
        for sub in sorted(p.name for p in root.iterdir() if p.is_dir() and p.name.startswith(cell)):
            suffix = sub[len(cell):]
            for name, v in cell_arms(root, sub).items():
                key = name
                if name == PRIMAL and suffix in ("_p90", "_p97"):
                    key = f"primal@0.{suffix[2:]}"
                out.setdefault(key, v)
    return out


def paired(a, b):
    from experiments import gate1_16_report as r16
    return r16.paired(a, b)


def acc(arms, name):
    return arms[name][1]["accuracy"] if name in arms else None


def interp(x, x0, y0, x1, y1):
    if None in (y0, y1):
        return None
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


# ----------------------------------------------------------------------------- Stage 2A decisions
def fast_fail(ll):
    best50 = max((acc(ll, arm(v, 0.50, c)) or -1) for v, c in (("rel", "c128"), ("damp", "c128"), ("rel", "sq4")))
    best65 = max((acc(ll, arm(v, 0.65, c)) or -1) for v, c in (("rel", "c128"), ("damp", "c128"), ("rel", "sq4")))
    ok = best50 >= 87.5 and best65 >= 83.0
    return dict(best_at_0_50=best50, best_at_0_65=best65, bars=dict(at_0_50=87.5, at_0_65=83.0), passed=ok,
                abort=not ok)


def m32(ll, sd, v):
    xs = [acc(ll, arm(v, 0.50)), acc(ll, arm(v, 0.65)), acc(sd, arm(v, 0.55)), acc(sd, arm(v, 0.65))]
    return None if None in xs else sum(xs) / 4


def dg_steps(variants, cap="c128", root=None, prefix="s2a"):
    root = rel(root or g.S2A)
    steps = []
    for lam in DG_LAMS:
        tag = f"l{int(round(lam * 100)):03d}"
        steps.append(dict(label=f"{prefix}_dg_gw45k_{tag}", limit=3.8, stop=5.5, halt_on_error=False,
                          argv=[DGR, "graphwalks45k", "64", f"{root}/dg_gw45k_{tag}", "--mode", "screen",
                                "--record-masks", "5", "--arms", *[arm(v, lam, cap) for v in variants]]))
    return steps


def dgrule(args):
    ll, sd = all_arms("llada_ruler32k"), all_arms("sdar_ruler32k")
    m = {v: m32(ll, sd, v) for v in VARIANTS}
    if None in m.values():
        variants, why = list(VARIANTS), "a 32K cell is missing; both variants run DG"
    elif abs(m["rel"] - m["damp"]) > 1.5:
        lead = max(VARIANTS, key=lambda v: m[v])
        variants, why = [lead], f"|diff| = {abs(m['rel'] - m['damp']):.2f} pp > 1.5: only the leader {lead} runs DG"
    else:
        variants, why = list(VARIANTS), f"|diff| = {abs(m['rel'] - m['damp']):.2f} pp <= 1.5: both variants run DG"
    steps = dg_steps(variants)
    doc = dict(gate="1.17", stage="2A", rule=RULES["dg_adaptive"], mean_32k=m, dg_variants=variants, reason=why,
               fast_fail_preview=fast_fail(ll), steps=[s["label"] for s in steps], utc=g.utc())
    g.write_public(g.S2A / "dg_rule.json", doc, exist_ok=args.force)
    with (g.QUEUE / "plans" / "stage2a_dg.json").open("w" if args.force else "x") as fh:
        json.dump(steps, fh, indent=1)
    print(json.dumps(doc, indent=1))


def _keep_frac(arms, names):
    xs = [1 - arms[n][1]["skip"] for n in names if n in arms]
    return sum(xs) / len(xs) if len(xs) == len(names) else None


def pick_lambda_dg(dg, fam, cap):
    rows = {}
    for lam in DG_LAMS:
        a = arm(fam, lam, cap)
        if a in dg:
            s = dg[a][1]
            rows[lam] = dict(arm=a, accuracy=s["accuracy"], runaways=s.get("runaways"), skip=s["skip"],
                             N_over_C=s["N_over_C"])
    if len(rows) < len(DG_LAMS):
        return None, rows
    ok = [l for l in DG_LAMS if rows[l]["runaways"] is not None and rows[l]["runaways"] <= 4]
    pool = ok or list(DG_LAMS)
    best = max(rows[l]["accuracy"] for l in pool)
    ties = [l for l in pool if rows[l]["accuracy"] >= best - 0.3]
    return max(ties), rows


def freeze(args):
    ll, sd, l4 = all_arms("llada_ruler32k"), all_arms("sdar_ruler32k"), all_arms("llada_ruler4k")
    dg = all_arms("dg_gw45k")
    ff = fast_fail(ll)
    score, table = {}, {}
    for v in VARIANTS:
        cells = {"llada_ruler32k@0.50": acc(ll, arm(v, 0.50)), "llada_ruler32k@0.65": acc(ll, arm(v, 0.65)),
                 "sdar_ruler32k@0.55": acc(sd, arm(v, 0.55)), "sdar_ruler32k@0.65": acc(sd, arm(v, 0.65)),
                 "llada_ruler4k@0.50": acc(l4, arm(v, 0.50))}
        table[v] = cells
        score[v] = None if None in cells.values() else sum(cells.values()) / len(cells)
    keep = {v: (_keep_frac(ll, [arm(v, 0.50), arm(v, 0.65)]), _keep_frac(sd, [arm(v, 0.55), arm(v, 0.65)]))
            for v in VARIANTS}
    keep_mean = {v: (None if None in k else sum(k) / 2) for v, k in keep.items()}
    if None in score.values():
        raise SystemExit(f"freeze needs every Wave 2A cell: {table}")
    diff = score["rel"] - score["damp"]
    damp_less_work = keep_mean["damp"] is not None and keep_mean["damp"] <= 0.90 * keep_mean["rel"]
    if abs(diff) <= 0.3:
        fam = "damp" if damp_less_work else "rel"
        why = f"tie (|diff| = {abs(diff):.2f} <= 0.3 pp) -> " + ("rel_damp (clearly lower work)" if fam == "damp"
                                                                 else "rel_topp (zero extra constant)")
    else:
        fam = "rel" if diff > 0 else "damp"
        why = f"argmax score (diff rel - damp = {diff:+.2f} pp)"
    cap, cap_why = "c128", "c128 primary"
    sq = [acc(ll, arm("rel", x, "sq4")) for x in (0.50, 0.65)]
    c1 = [acc(ll, arm("rel", x)) for x in (0.50, 0.65)]
    if fam == "rel" and None not in sq + c1 and sum(sq) / 2 > sum(c1) / 2 + 0.3:
        cap, cap_why = "sq4", f"rel_topp sq4 LLaDA 32K mean {sum(sq) / 2:.2f} > c128 {sum(c1) / 2:.2f} + 0.3"
    elif None not in sq + c1:
        cap_why = f"rel_topp sq4 LLaDA 32K mean {sum(sq) / 2:.2f} vs c128 {sum(c1) / 2:.2f} (no > 0.3 pp gain)"
    # lambda_r32
    aL = {0.50: acc(ll, arm(fam, 0.50, cap)),
          0.55: interp(0.55, 0.50, acc(ll, arm(fam, 0.50, cap)), 0.65, acc(ll, arm(fam, 0.65, cap)))}
    aS = {0.55: acc(sd, arm(fam, 0.55, cap)),
          0.50: interp(0.50, 0.45, acc(sd, arm(fam, 0.45, cap)), 0.55, acc(sd, arm(fam, 0.55, cap)))}
    margin = {x: (None if None in (aL[x], aS[x]) else min(aL[x] - 88.5, aS[x] - 61.5)) for x in (0.50, 0.55)}
    if None in margin.values():                     # sq4 cap without SDAR points: decide on LLaDA only
        lam_r32 = 0.50
        lam_why = "SDAR points missing at the frozen cap -> 0.50 (LLaDA measured point)"
    else:
        lam_r32 = 0.55 if margin[0.55] > margin[0.50] else 0.50
        lam_why = f"margins {margin}; argmax (ties -> 0.50)"
    lam_dg, dg_rows = pick_lambda_dg(dg, fam, cap)
    winner = arm(fam, lam_r32, cap)
    frz = dict(gate="1.17", stage="2A", decision="D-054", rules=RULES, fast_fail=ff, aborted=ff["abort"],
               scores=score, cells=table, score_diff_rel_minus_damp=diff, keep_fraction_32k=keep,
               keep_fraction_32k_mean=keep_mean, damp_clearly_less_work=damp_less_work, winner_family=fam,
               winner_mode="rel_topp" if fam == "rel" else "rel_damp", winner_reason=why, cap_law=cap,
               cap_reason=cap_why, lambda_r32=lam_r32, lambda_r32_reason=lam_why,
               lambda_r32_estimates=dict(llada_32k=aL, sdar_32k=aS, margin=margin),
               lambda_dg=lam_dg, lambda_dg_rows=dg_rows, cond_winner=winner,
               cond_winner_dg=None if lam_dg is None else arm(fam, lam_dg, cap),
               curves=dict(llada=[arm(fam, x, cap) for x in LL_CURVE], sdar=[arm(fam, x, cap) for x in SD_CURVE]),
               sources={c: {a: rel(v[2]) for a, v in arms.items()} for c, arms in
                        (("llada_ruler32k", ll), ("sdar_ruler32k", sd), ("llada_ruler4k", l4), ("dg_gw45k", dg))},
               report_source_sha256=g.sha(Path(__file__)), utc=g.utc())
    g.write_public(g.S2A / "cond_freeze.json", frz, exist_ok=args.force)
    steps = [] if ff["abort"] else plan_2b3(frz, ll, sd, l4, dg)
    for st in steps:
        g.sealed_guard(*st.get("argv", []))
    with (g.QUEUE / "plans" / "stage2b3.json").open("w" if args.force else "x") as fh:
        json.dump(steps, fh, indent=1)
    g.write_public(g.S2B / "stage2b3_plan.json", dict(gate="1.17", aborted=ff["abort"], cond_winner=winner,
                                                      steps=[dict(label=s["label"], argv=s.get("argv", [])[1:])
                                                             for s in steps], utc=g.utc()), exist_ok=args.force)
    print(json.dumps({k: frz[k] for k in ("fast_fail", "scores", "winner_reason", "cap_law", "lambda_r32",
                                          "lambda_r32_reason", "lambda_dg", "cond_winner")}, indent=1, default=str))


def plan_2b3(frz, ll, sd, l4, dg):
    fam, cap, lr, ldg = frz["winner_family"], frz["cap_law"], frz["lambda_r32"], frz["lambda_dg"]
    W = arm(fam, lr, cap)
    S2B = rel(g.S2B)
    steps = [
        dict(label="s2b_llada_ruler32k_p90", limit=3.4, stop=5.5,
             argv=[LLADA, "ruler32k", "90", f"{S2B}/llada_ruler32k_p90", "--mode", "screen", "--record-masks", "20",
                   "--arms", PRIMAL]),
        dict(label="s2b_llada_ruler32k_p97", limit=3.5, stop=5.5,
             argv=[LLADA, "ruler32k", "97", f"{S2B}/llada_ruler32k_p97", "--mode", "screen", "--record-masks", "20",
                   "--arms", PRIMAL]),
        dict(label="s2b_sdar_ruler32k_p90", limit=3.6, stop=5.5,
             argv=[SDAR, "run", "ruler32k", "90", f"{S2B}/sdar_ruler32k_p90", "--mode", "audit", "--record-masks",
                   "36", "--arms", PRIMAL]),
    ]
    need_ll = [a for a in [arm(fam, x, cap) for x in sorted(set(LL_CURVE) | {lr})] if a not in ll]
    need_l4 = [a for a in [W] if a not in l4]
    need_sd = [a for a in [arm(fam, x, cap) for x in sorted(set(SD_CURVE) | {lr})] if a not in sd]
    if need_ll:
        steps.append(dict(label="s2b_llada_ruler32k_extra", limit=3.7, stop=5.5,
                          argv=[LLADA, "ruler32k", "95", f"{S2B}/llada_ruler32k_extra", "--mode", "screen",
                                "--record-masks", "20", "--arms", *need_ll]))
    if need_sd:
        steps.append(dict(label="s2b_sdar_ruler32k_extra", limit=3.8, stop=5.5,
                          argv=[SDAR, "run", "ruler32k", "95", f"{S2B}/sdar_ruler32k_extra", "--mode", "audit",
                                "--record-masks", "36", "--arms", *need_sd]))
    if need_l4:
        steps.append(dict(label="s2b_llada_ruler4k_extra", limit=3.8, stop=5.5,
                          argv=[LLADA, "ruler4k", "95", f"{S2B}/llada_ruler4k_extra", "--mode", "screen",
                                "--arms", *need_l4]))
    if ldg is None:                                  # winner (or its cap) has no DG GW-45K arms yet
        steps += dg_steps([fam], cap, root=g.S2B, prefix="s2b")
        steps.append(dict(label="s2b_refreeze_dg", limit=4.4, cpu=True, argv=[REP, "refreeze-dg"]))
    steps += plan_stage3(frz)
    smoke = g.STUDY / "stage3_smoke/attempt001/sdar_e2e/e2e_sdar.json"
    if g.STUDY.exists() and not smoke.exists():                   # fix1 SDAR E2E smoke failed: re-check first
        S2A_ = rel(g.S2A)
        steps.insert(0, dict(label="smoke_sdar_e2e_r2", limit=3.4, stop=5.5, halt_on_error=False, argv=[
            E2E, "e2e", "sdar", f"{rel(g.STUDY)}/stage3_smoke/attempt002/sdar_e2e", "--arms",
            f"primal@0.95={S2A_}/sdar_ruler32k/{arm_dir(PRIMAL)}",
            f"cond:rel:0.55:c128={S2A_}/sdar_ruler32k/cond_rel_0.55_c128", "--configs", "1xreal", "--rounds", "2",
            "--repeats", "2", "--parity-arm", "cond:rel:0.55:c128"]))
    HE = [dict(label="s2b_llada_humaneval", limit=4.6, stop=5.5,
               argv=[LLADA, "humaneval", "50", f"{S2B}/llada_humaneval", "--mode", "full", "--arms", W]),
          dict(label="s2b_dg_humaneval", limit=4.9, stop=5.5, halt_on_error=False,
               argv=[DGR, "humaneval", "50", f"{S2B}/dg_humaneval", "--mode", "full", "--arms",
                     "@LAMBDA_DG_ARM@"]),
          dict(label="s2b_sdar_ruler4k", limit=4.9, stop=5.5,
               argv=[SDAR, "run", "ruler4k", "95", f"{S2B}/sdar_ruler4k", "--mode", "full", "--arms", W,
                     "allkept_fa4"]),
          dict(label="s2b_sdar_humaneval", limit=4.75, stop=5.5,
               argv=[SDAR, "run", "humaneval", "50", f"{S2B}/sdar_humaneval", "--mode", "full", "--arms", W,
                     "allkept_fa4"])]
    if ldg is not None:
        HE[1]["argv"][-1] = arm(fam, ldg, cap)
    else:
        HE[1] = dict(label="s2b_dg_humaneval_include", include=str(g.QUEUE / "plans" / "stage2b_dg_he.json"))
    return steps + HE


def plan_stage3(frz):
    """Stage 3 steps (core Accuracy-Latency Joint Frontier) from the frozen winner and the recorded maps."""
    fam, cap, lr, ldg = frz["winner_family"], frz["cap_law"], frz["lambda_r32"], frz["lambda_dg"]
    S3 = rel(g.S3)
    S2A, S2B = g.S2A, g.S2B
    ll_pts = sorted(set(LL_CURVE) | {lr})
    sd_pts = sorted(set(SD_CURVE) | {lr})

    def cond_spec(cell, pts):
        out = []
        for x in pts:
            a = arm(fam, x, cap)
            src = frz.get("sources", {}).get(cell, {}).get(a)          # recorded in Wave 2A, else planned extra
            out.append(f"{a}={src if src else rel(S2B / f'{cell}_extra' / arm_dir(a))}")
        return out
    ll_arms = [f"primal@0.90={rel(S2B / 'llada_ruler32k_p90' / arm_dir(PRIMAL))}",
               f"primal@0.95={rel(S2A / 'llada_ruler32k' / arm_dir(PRIMAL))}",
               f"primal@0.97={rel(S2B / 'llada_ruler32k_p97' / arm_dir(PRIMAL))}", *cond_spec("llada_ruler32k", ll_pts)]
    sd_arms = [f"primal@0.90={rel(S2B / 'sdar_ruler32k_p90' / arm_dir(PRIMAL))}",
               f"primal@0.95={rel(S2A / 'sdar_ruler32k' / arm_dir(PRIMAL))}", *cond_spec("sdar_ruler32k", sd_pts)]
    common = ["--rounds", "20", "--repeats", "10"]
    steps = [
        dict(label="s3_llada_latency", limit=4.3, stop=5.5, halt_on_error=False,
             argv=[E2E, "latency", "llada", f"{S3}/llada_latency", "--arms", *ll_arms,
                   "--configs", "1xreal", "4xreal", "8xreal", "8x65536", "1x131072", "4x131072", *common]),
        dict(label="s3_sdar_latency", limit=4.3, stop=5.5, halt_on_error=False,
             argv=[E2E, "latency", "sdar", f"{S3}/sdar_latency", "--arms", *sd_arms,
                   "--configs", "1xreal", "4xreal", "8xreal", "4x65536", *common]),
        dict(label="s3_llada_e2e", limit=4.4, stop=5.5, halt_on_error=False,
             argv=[E2E, "e2e", "llada", f"{S3}/llada_e2e", "--arms", *ll_arms,
                   "--configs", "1xreal", "4xreal", "8xreal", "8x65536", "1x131072", "4x131072", *common,
                   "--parity-arm", arm(fam, lr, cap)]),
        dict(label="s3_sdar_e2e", limit=4.5, stop=5.5, halt_on_error=False,
             argv=[E2E, "e2e", "sdar", f"{S3}/sdar_e2e", "--arms", *sd_arms,
                   "--configs", "1xreal", "4xreal", "8xreal", "4x65536", *common, "--parity-arm", arm(fam, lr, cap)]),
    ]
    if ldg is not None:
        steps.append(dg_latency_step(fam, ldg, cap))
    return steps


def dg_latency_step(fam, ldg, cap):
    """DG real-mask attention: Primal tiles:64 (Gate 1.13 maps) + the winner family's DG curve (lambda_dg first, then
    the other recorded DG lambda point when its maps exist)."""
    def leaf(lam):
        sub = f"dg_gw45k_l{int(round(lam * 100)):03d}"
        d = g.S2A / sub / arm_dir(arm(fam, lam, cap))            # where the DG step of lambda writes
        if not d.exists() and (g.S2B / sub / arm_dir(arm(fam, lam, cap))).exists():
            d = g.S2B / sub / arm_dir(arm(fam, lam, cap))
        return d
    arms_ = [f"{arm(fam, ldg, cap)}={rel(leaf(ldg))}"]
    for lam in DG_LAMS:
        if lam != ldg and (leaf(lam) / "private").exists():
            arms_.append(f"{arm(fam, lam, cap)}={rel(leaf(lam))}")
    return dict(label="s3_dg_latency", limit=4.6, stop=5.5, halt_on_error=False,
                argv=[E2E, "dg", f"{rel(g.S3)}/dg_latency", "--arms", f"primal@64={rel(DG_PRIMAL_MASKS)}", *arms_,
                      "--em-rates", rel(DG_EM_LEAF), "--states", "real", "131072", "--rounds", "20", "--repeats",
                      "10"])


def refreeze_dg(args):
    """Winner had no DG GW-45K arms in Wave 2A: apply the pre-registered lambda_dg rule to the Stage 2B DG cells and
    emit the DG latency + DG HumanEval steps (``stage2b_dg_he.json``); ``cond_freeze.json`` is not rewritten."""
    frz = json.loads((g.S2A / "cond_freeze.json").read_text())
    fam, cap = frz["winner_family"], frz["cap_law"]
    lam_dg, rows = pick_lambda_dg(all_arms("dg_gw45k"), fam, cap)
    doc = dict(gate="1.17", stage="2B", rule=RULES["lambda_dg"], lambda_dg=lam_dg, rows=rows,
               cond_winner_dg=None if lam_dg is None else arm(fam, lam_dg, cap), utc=g.utc())
    g.write_public(g.S2B / "cond_freeze_dg.json", doc, exist_ok=args.force)
    steps = [] if lam_dg is None else [
        dg_latency_step(fam, lam_dg, cap),
        dict(label="s2b_dg_humaneval", limit=4.9, stop=5.5, halt_on_error=False,
             argv=[DGR, "humaneval", "50", f"{rel(g.S2B)}/dg_humaneval", "--mode", "full", "--arms",
                   arm(fam, lam_dg, cap)])]
    with (g.QUEUE / "plans" / "stage2b_dg_he.json").open("w" if args.force else "x") as fh:
        json.dump(steps, fh, indent=1)
    print(json.dumps(doc, indent=1, default=str))


# ----------------------------------------------------------------------------- Stage 4 (pre-registered C2 reading)
C2_RULE = dict(
    pre_registered="written by `gate1_17_report.py prereg-criteria` before any Stage 2A accuracy or Stage 3 latency "
                   "was read; `final` applies it mechanically",
    latency="E2E = median CUDA-graphed full decode step, amortized (1 - f) held + f refresh + FP8 commit / (N/C) with "
            "each arm's measured f and N/C; ratio = median ratio with the paired-round 95 % bootstrap interval "
            "(gate1_7_latency.ratio_ci); 'strictly faster than EM@2B' = ratio CI_hi < 1.0; '<= 1.00x Primal' and "
            "'faster than Primal 97 %' = median ratio <= 1.00 / < 1.00; dense bars = median speedup; DG = real-mask "
            "GLOBAL-layer attention module (5 layers, amortized) with median ratios",
    accuracy="paired item-stratified 10,000-draw bootstrap (seed 20261210) of Cond - in-session Primal @95 on the "
             "model's RULER 32K cohort; 'CI upper bound >= 0' = not significantly worse",
    llada=dict(point="lambda_r32", configs=["8xreal", "8x65536", "4x131072"], acc_min=88.5, ci_hi_vs_primal95_min=0.,
               em2b_ci_hi_lt=1.0, primal95_ratio_max=1.0, dense_min={"8x65536": 1.20, "4x131072": 1.28},
               aggressive=dict(lam=0.65, acc_min=85.0, primal97_ratio_lt=1.0, configs=["8xreal", "8x65536",
                                                                                         "4x131072"])),
    sdar=dict(point="lambda_r32; else any Cond-Winner SDAR curve point (0.45, 0.55, 0.65, lambda_r32) meeting every "
                    "SDAR check (the 'Pareto point' clause)", configs=["1xreal", "4xreal", "8xreal", "4x65536"],
              acc_min=62.0, ci_hi_vs_primal95_min=0., em2b={"1xreal": "median <= 1.00", "4xreal": "CI_hi < 1.0",
                                                           "8xreal": "CI_hi < 1.0"},
              dense_min={"4xreal": 1.28, "8xreal": 1.48, "4x65536": 1.50}, primal95_ratio_max=1.0),
    dg=dict(point="lambda_dg", real="attention / dense median < 0.50 and attention / EM@2B median < 1.00",
            stress_128k="attention / dense median <= 0.30 and attention / EM@2B median < 1.00", gw45k_acc_min=43.0),
    c3=dict(llada={"llada_ruler32k": 88.5, "llada_ruler4k": 80.5, "llada_humaneval": 81.0},
            sdar={"sdar_ruler32k": 61.5, "sdar_ruler4k": 85.0, "sdar_humaneval": 70.0},
            dg={"dg_humaneval": 94.5, "dg_gw45k": 43.0}, dg_runaways_max=4, nc_ratio_max=1.05,
            nc_rule="N/C <= 1.05x the matched allkept control on HumanEval (where the spec places it; LLaDA: archived "
                    "allkept_fa4, SDAR: in-session allkept_fa4); the N/C ratio is reported for every cell with an "
                    "allkept control"),
)


def prereg_criteria(args):
    doc = dict(gate="1.17", c2_c3_reading=C2_RULE, report_source_sha256=g.sha(Path(__file__)), utc=g.utc())
    g.write_public(g.S2A / "criteria_interpretation.json", doc, exist_ok=args.force)
    print("criteria interpretation written")


def _j(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def _r16():
    g.install()
    from experiments import gate1_16_report as r16
    return r16


def cited(model, panel, label):
    try:
        return _r16().cited(model, panel, label)
    except (FileNotFoundError, KeyError, ValueError):
        return None


def frozen_winner():
    frz = _j(g.S2A / "cond_freeze.json")
    if frz is None:
        raise SystemExit("no cond_freeze.json")
    dgf = _j(g.S2B / "cond_freeze_dg.json")
    if frz.get("lambda_dg") is None and dgf:
        frz = dict(frz, lambda_dg=dgf.get("lambda_dg"), cond_winner_dg=dgf.get("cond_winner_dg"))
    return frz


def matrix_rows():
    """Every Gate 1.17 arm (+ cited / archived references) of every cell."""
    rows, data = [], {}
    for cell in CELLS:
        arms = all_arms(cell)
        data[cell] = {a: (v[0], v[1], dict(kind="in-session", dir=rel(v[2]))) for a, v in arms.items()}
    model_panel = {"llada_ruler32k": ("llada", "ruler32k"), "llada_ruler4k": ("llada", "ruler4k"),
                   "llada_humaneval": ("llada", "humaneval"), "dg_gw45k": ("dg", "gw45k"),
                   "dg_humaneval": ("dg", "humaneval")}
    for cell, (m, p) in model_panel.items():
        for label in ("primal@0.90", "primal@0.95", "primal@0.97", "primal@0.50", "primal@0.35", "primal@64",
                      "allkept"):
            key = f"cited:{label}"
            c = cited(m, p, label)
            if c is not None:
                data[cell][key] = (c[0], c[1], c[2])
    for cell, arms in data.items():
        for a, (items, s, src) in sorted(arms.items()):
            rows.append(dict(cell=cell, arm=a, source=src.get("kind"), n=s.get("n"), accuracy=s.get("accuracy"),
                             physical_skip=s.get("skip"), N=s.get("N"), C=s.get("C"), N_over_C=s.get("N_over_C"),
                             T=s.get("T"), S=s.get("S"), S_over_N=s.get("S_over_N"), W=s.get("W"),
                             runaways=s.get("runaways"), dir=src.get("dir") or src.get("marker")))
    return rows, data


def _write_csv(path, rows):
    if not rows:
        path.write_text("")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _cfg(c, key):
    src = (c.get("map_source") or {}).get("kind", "")
    return f"{c['batch']}xreal" if src.startswith("real") else key


def stage3_rows():
    """(module rows, e2e rows, parity docs) from the Stage 3 JSONs."""
    lat, e2e, par = [], [], {}
    for model in ("llada", "sdar"):
        d = _j(g.S3 / f"{model}_latency" / f"latency_{model}.json") or {}
        for key, c in (d.get("configs") or {}).items():
            if c.get("status") != "complete":
                lat.append(dict(model=model, config=key, status=c.get("status")))
                continue
            for a, v in c["module"].items():
                ms = (c.get("map_stats") or {}).get(a, {})
                row = dict(model=model, config=_cfg(c, key), config_key=key, status="complete", arm=a,
                           module_us=v["module_us"], layer_us_min=v["layer_us_min"],
                           layer_us_median=v["layer_us_median"], layer_us_max=v["layer_us_max"],
                           optional_skip=ms.get("optional_skip"), cap_hit_rate=ms.get("cap_hit_rate"))
                for k, rc in v.items():
                    if k.startswith("ratio_vs_"):
                        row[k] = rc["ratio"]
                        row[k + "_ci_hi"] = rc["ci_hi"]
                lat.append(row)
        d = _j(g.S3 / f"{model}_e2e" / f"e2e_{model}.json") or {}
        if d.get("parity"):
            par[model] = d["parity"]
        for key, c in (d.get("configs") or {}).items():
            if c.get("status") != "complete":
                e2e.append(dict(model=model, config=key, status=c.get("status")))
                continue
            for a in c["step_ms"]:
                ms = (c.get("map_stats") or {}).get(a, {})
                row = dict(model=model, config=_cfg(c, key), config_key=key, status="complete", arm=a,
                           step_ms=c["step_ms"][a], speedup_vs_dense=c["speedup_vs_dense"][a],
                           attention_ms=c["attention_ms"][a], attention_speedup_vs_dense=c[
                               "attention_speedup_vs_dense"][a], optional_skip=ms.get("optional_skip"),
                           cap_hit_rate=ms.get("cap_hit_rate"), dense_attention_share=c.get("dense_attention_share"))
                for k, rc in (c["ratio_ci"].get(a) or {}).items():
                    if k.startswith("step_over_"):
                        row[k] = rc["ratio"]
                        row[k + "_ci_lo"] = rc["ci_lo"]
                        row[k + "_ci_hi"] = rc["ci_hi"]
                e2e.append(row)
    d = _j(g.S3 / "dg_latency" / "latency_dg.json") or {}
    for key, c in (d.get("states") or {}).items():
        state = "real" if key.endswith("_real") else str(c.get("length"))
        for a, v in c["module"].items():
            ms = (c.get("map_stats") or {}).get(a, {})
            row = dict(model="dg", config=state, config_key=key, status="complete", arm=a, module_us=v["module_us"],
                       layer_us_min=v["layer_us_min"], layer_us_median=v["layer_us_median"],
                       layer_us_max=v["layer_us_max"], optional_skip=ms.get("optional_skip"),
                       cap_hit_rate=ms.get("cap_hit_rate"))
            for k, rc in v.items():
                if k.startswith("ratio_vs_"):
                    row[k] = rc["ratio"]
                    row[k + "_ci_hi"] = rc["ci_hi"]
            lat.append(row)
    return lat, e2e, par


def _pick(rows, model, config, arm_):
    for r in rows:
        if r.get("model") == model and r.get("config") == config and r.get("arm") == arm_ and \
                r.get("status") == "complete":
            return r
    return None


def acc_lookup(data, model, name):
    """Accuracy summary of a Stage 3 arm name on the model's frontier cohort (RULER 32K / GW-45K)."""
    cell = {"llada": "llada_ruler32k", "sdar": "sdar_ruler32k", "dg": "dg_gw45k"}[model]
    arms = data.get(cell, {})
    key = {"primal@0.95": PRIMAL}.get(name, name)
    if key in arms:
        return arms[key]
    if f"cited:{name}" in arms:
        return arms[f"cited:{name}"]
    if name == "dense" and "allkept_fa4" in arms:
        return arms["allkept_fa4"]
    if name == "dense" and "cited:allkept" in arms:
        return arms["cited:allkept"]
    return None


def frontier_rows(data, lat, e2e):
    rows = []
    for model, src in (("llada", e2e), ("sdar", e2e), ("dg", lat)):
        configs = sorted({r["config"] for r in src if r.get("model") == model and r.get("status") == "complete"})
        for cfg in configs:
            pts = []
            for r in src:
                if r.get("model") != model or r.get("config") != cfg or r.get("status") != "complete":
                    continue
                a = acc_lookup(data, model, r["arm"])
                base = acc_lookup(data, model, "primal@0.95") if model != "dg" else None
                cmp_ = paired(a[0], base[0]) if (a and base and r["arm"] != "primal@0.95") else None
                t = r.get("step_ms") if model != "dg" else r.get("module_us")
                pts.append(dict(model=model, config=cfg, arm=r["arm"], accuracy=a[1]["accuracy"] if a else None,
                                accuracy_source=a[2].get("kind") if a else None,
                                diff_vs_primal95=cmp_["diff"] if cmp_ else None,
                                ci_lo_vs_primal95=cmp_["ci_lo"] if cmp_ else None,
                                ci_hi_vs_primal95=cmp_["ci_hi"] if cmp_ else None,
                                latency=t, latency_unit="E2E step ms" if model != "dg" else "attention module us",
                                speedup_vs_dense=r.get("speedup_vs_dense") or (
                                    1 / r["ratio_vs_dense"] if r.get("ratio_vs_dense") else None),
                                ratio_vs_em2b=r.get("step_over_em2b") or r.get("ratio_vs_em2b"),
                                ratio_vs_em2b_ci_hi=r.get("step_over_em2b_ci_hi") or r.get("ratio_vs_em2b_ci_hi"),
                                ratio_vs_primal95=r.get("step_over_primal@0.95") or r.get("ratio_vs_primal@0.95"),
                                optional_skip=r.get("optional_skip")))
            for p in pts:
                if p["accuracy"] is None or p["latency"] is None:
                    p["pareto"] = None
                    continue
                p["pareto"] = not any(q is not p and q["accuracy"] is not None and q["latency"] is not None and
                                      q["accuracy"] >= p["accuracy"] and q["latency"] <= p["latency"] and
                                      (q["accuracy"] > p["accuracy"] or q["latency"] < p["latency"]) for q in pts)
            rows += pts
    return rows


def comparisons(data, frz):
    out = {}
    W, fam, cap = frz["cond_winner"], frz["winner_family"], frz["cap_law"]

    def cmp_(cell, a, b):
        A, B = data.get(cell, {}).get(a), data.get(cell, {}).get(b)
        if A is None or B is None:
            return None
        p = paired(A[0], B[0])
        return dict(p, a=a, b=b, a_accuracy=A[1]["accuracy"], b_accuracy=B[1]["accuracy"],
                    a_N_over_C=A[1]["N_over_C"], b_N_over_C=B[1]["N_over_C"],
                    nc_ratio_a_over_b=A[1]["N_over_C"] / B[1]["N_over_C"] if B[1]["N_over_C"] else None)
    for cell in ("llada_ruler32k", "sdar_ruler32k"):
        refs = [PRIMAL, "primal@0.90", "primal@0.97", "cited:primal@0.90", "cited:primal@0.97", "allkept_fa4",
                "cited:allkept"]
        for a in sorted(x for x in data.get(cell, {}) if x.startswith("cond:")):
            for b in refs:
                c = cmp_(cell, a, b)
                if c:
                    out[f"{cell}|{a}|vs|{'primal@0.95' if b == PRIMAL else b}"] = c
            other = a.replace(":rel:", ":damp:") if ":rel:" in a else a.replace(":damp:", ":rel:")
            if other != a and a.split(":")[1] == "rel":
                c = cmp_(cell, a, other)
                if c:
                    out[f"{cell}|{a}|vs|{other}"] = c
    for cell, refs in (("llada_ruler4k", ["cited:primal@0.95", "cited:primal@0.97", "cited:allkept"]),
                       ("llada_humaneval", ["cited:allkept", "cited:primal@0.50", "cited:primal@0.35"]),
                       ("sdar_ruler4k", ["allkept_fa4"]), ("sdar_humaneval", ["allkept_fa4"]),
                       ("dg_gw45k", ["cited:primal@64"]), ("dg_humaneval", ["cited:primal@0.50"])):
        for a in sorted(x for x in data.get(cell, {}) if x.startswith("cond:")):
            for b in refs:
                c = cmp_(cell, a, b)
                if c:
                    out[f"{cell}|{a}|vs|{b}"] = c
    return dict(rule="paired item-stratified 10,000-draw bootstrap, seed 20261210 (gate1_7_analysis); diff = a - b "
                     "in accuracy points", winner=W, comparisons=out)


def criterion1(frz, e2e_par):
    s1 = g.S1
    git = _j(g.S0P / "git_commits.json") or {}
    cuda = _j(s1 / "cuda_tests.json") or {}
    cpu = _j(g.FINAL / "cpu_tests.json") or {}
    rec = _j(s1 / "recompile_audit.json") or {}
    chain = _j(s1 / "chain_capture.json") or {}
    ptx = _j(s1 / "ptx_audit.json") or {}
    sel = _j(s1 / "selector_bench.json") or {}
    mode = frz["winner_mode"]
    ratios = {st: (sel.get("ratios_at_go_states") or {}).get(st, {}).get(f"{mode}_{frz['cap_law']}")
              for st in ("sdar_33856_b1", "llada_131072_b1")}
    pins = []
    for root in (g.S2A, g.S2B):
        for f in root.glob("sdar_*/*/final_complete.json"):
            pins.append(bool((_j(f) or {}).get("rmsnorm_pin_active")))
    models_in_chain = {k.split("_")[2] for k in (chain.get("chains") or {})}
    checks = dict(
        gate116_commits_landed=bool(git.get("commits")) and git.get("privacy_findings_total") == 0 and
        git.get("pushed") is False and not git.get("private_files_committed"),
        sdar_rmsnorm_pin_active=bool(pins) and all(pins) and bool(((e2e_par.get("sdar") or {}) and True)),
        cuda_parity_tests=cuda.get("returncode") == 0,
        cpu_parity_tests=bool(cpu) and all(r.get("returncode") == 0 for k, r in (cpu.get("runs") or {}).items()
                                           if not k.endswith("informational")),
        zero_unseen_recompiles=bool(rec.get("zero_recompiles_unseen")),
        one_graph_capture_three_models=bool(chain.get("all_captured") and chain.get("all_replays_bitwise_equal") and
                                            chain.get("all_zero_replay_capture_compile")) and
        {"llada", "sdar", "dg"} <= models_in_chain,
        e2e_graph_parity_bitwise=all((e2e_par.get(m) or {}).get("pass") for m in ("llada", "sdar")),
        zero_ptx_spills=bool(ptx.get("zero_spills") and ptx.get("ptxas_ok")),
        selector_le_080_principled=all(v is not None and v <= 0.80 for v in ratios.values()))
    return dict(passed=all(checks.values()), checks=checks, selector_ratios=ratios, sdar_arms_pinned=len(pins),
                e2e_parity={m: dict(pass_=(e2e_par.get(m) or {}).get("pass"),
                                    max_abs=(e2e_par.get(m) or {}).get("max_abs")) for m in ("llada", "sdar")})


def _e2e(e2e, model, cfg, a, key):
    r = _pick(e2e, model, cfg, a)
    return None if r is None else r.get(key)


def criterion2(data, frz, lat, e2e):
    R = C2_RULE
    fam, cap, lr, ldg = frz["winner_family"], frz["cap_law"], frz["lambda_r32"], frz.get("lambda_dg")
    W = arm(fam, lr, cap)
    out = {}
    # LLaDA
    ll = data.get("llada_ruler32k", {})
    c = paired(ll[W][0], ll[PRIMAL][0]) if W in ll and PRIMAL in ll else None
    chk = dict(acc=bool(W in ll and ll[W][1]["accuracy"] >= R["llada"]["acc_min"]),
               ci_hi_vs_primal95=bool(c and c["ci_hi"] >= 0))
    for cfg in R["llada"]["configs"]:
        em = _e2e(e2e, "llada", cfg, W, "step_over_em2b_ci_hi")
        pr = _e2e(e2e, "llada", cfg, W, "step_over_primal@0.95")
        chk[f"{cfg}_em2b_ci_hi_lt_1"] = em is not None and em < 1.0
        chk[f"{cfg}_le_primal95"] = pr is not None and pr <= 1.0
    for cfg, bar in R["llada"]["dense_min"].items():
        sp = _e2e(e2e, "llada", cfg, W, "speedup_vs_dense")
        chk[f"{cfg}_dense_speedup_ge_{bar}"] = sp is not None and sp >= bar
    A = arm(fam, 0.65, cap)
    chk["aggressive_0.65_acc_ge_85"] = bool(A in ll and ll[A][1]["accuracy"] >= R["llada"]["aggressive"]["acc_min"])
    for cfg in R["llada"]["aggressive"]["configs"]:
        p97 = _e2e(e2e, "llada", cfg, A, "step_over_primal@0.97")
        chk[f"aggressive_{cfg}_faster_than_primal97"] = p97 is not None and p97 < 1.0
    out["llada"] = dict(passed=all(chk.values()), checks=chk, arm=W, accuracy=ll[W][1]["accuracy"] if W in ll else None,
                        vs_primal95=c)
    # SDAR: lambda_r32 first, then any curve point
    sd = data.get("sdar_ruler32k", {})

    def sdar_checks(a):
        c = paired(sd[a][0], sd[PRIMAL][0]) if a in sd and PRIMAL in sd else None
        ck = dict(acc=bool(a in sd and sd[a][1]["accuracy"] >= R["sdar"]["acc_min"]),
                  ci_hi_vs_primal95=bool(c and c["ci_hi"] >= 0))
        r1 = _e2e(e2e, "sdar", "1xreal", a, "step_over_em2b")
        ck["1xreal_le_em2b"] = r1 is not None and r1 <= 1.0
        for cfg in ("4xreal", "8xreal"):
            h = _e2e(e2e, "sdar", cfg, a, "step_over_em2b_ci_hi")
            ck[f"{cfg}_em2b_ci_hi_lt_1"] = h is not None and h < 1.0
        for cfg, bar in R["sdar"]["dense_min"].items():
            sp = _e2e(e2e, "sdar", cfg, a, "speedup_vs_dense")
            ck[f"{cfg}_dense_speedup_ge_{bar}"] = sp is not None and sp >= bar
        for cfg in R["sdar"]["configs"]:
            pr = _e2e(e2e, "sdar", cfg, a, "step_over_primal@0.95")
            ck[f"{cfg}_le_primal95"] = pr is not None and pr <= 1.0
        return ck, c
    cands = [W] + [arm(fam, x, cap) for x in sorted(set(SD_CURVE) | {lr}) if arm(fam, x, cap) != W]
    per = {a: sdar_checks(a) for a in cands}
    passing = [a for a in cands if all(per[a][0].values())]
    used = passing[0] if passing else W
    out["sdar"] = dict(passed=bool(passing), arm=used, at_lambda_r32=used == W, checks=per[used][0],
                       vs_primal95=per[used][1], all_points={a: v[0] for a, v in per.items()},
                       accuracy=sd[used][1]["accuracy"] if used in sd else None)
    # DG
    if ldg is None:
        out["dg"] = dict(passed=False, checks=dict(lambda_dg_frozen=False))
    else:
        D = arm(fam, ldg, cap)
        dg = data.get("dg_gw45k", {})
        rr = _pick(lat, "dg", "real", D)
        st = next((r for r in lat if r.get("model") == "dg" and r.get("config") not in ("real",) and
                   r.get("arm") == D and r.get("status") == "complete"), None)
        ck = dict(real_lt_050_dense=bool(rr and rr.get("ratio_vs_dense") is not None and rr["ratio_vs_dense"] < 0.50),
                  real_lt_em2b=bool(rr and rr.get("ratio_vs_em2b") is not None and rr["ratio_vs_em2b"] < 1.0),
                  stress128k_le_030_dense=bool(st and st.get("ratio_vs_dense") is not None and
                                               st["ratio_vs_dense"] <= 0.30),
                  stress128k_lt_em2b=bool(st and st.get("ratio_vs_em2b") is not None and st["ratio_vs_em2b"] < 1.0),
                  gw45k_acc_ge_43=bool(D in dg and dg[D][1]["accuracy"] >= R["dg"]["gw45k_acc_min"]))
        out["dg"] = dict(passed=all(ck.values()), checks=ck, arm=D,
                         real=dict(ratio_vs_dense=(rr or {}).get("ratio_vs_dense"),
                                   ratio_vs_em2b=(rr or {}).get("ratio_vs_em2b")),
                         stress=dict(ratio_vs_dense=(st or {}).get("ratio_vs_dense"),
                                     ratio_vs_em2b=(st or {}).get("ratio_vs_em2b")),
                         accuracy=dg[D][1]["accuracy"] if D in dg else None)
    return dict(passed=all(v["passed"] for v in out.values()), models=out)


def criterion3(data, frz):
    R = C2_RULE["c3"]
    fam, cap, lr, ldg = frz["winner_family"], frz["cap_law"], frz["lambda_r32"], frz.get("lambda_dg")
    W = arm(fam, lr, cap)
    D = arm(fam, ldg, cap) if ldg is not None else None
    cells = {}
    allk = {"llada_humaneval": "cited:allkept", "sdar_humaneval": "allkept_fa4", "sdar_ruler4k": "allkept_fa4",
            "sdar_ruler32k": "allkept_fa4", "llada_ruler32k": "cited:allkept", "llada_ruler4k": "cited:allkept"}
    for group in ("llada", "sdar", "dg"):
        for cell, bar in R[group].items():
            a = D if group == "dg" else W
            arms = data.get(cell, {})
            if a is None or a not in arms:
                cells[cell] = dict(arm=a, status="missing", passed=False, bar=bar)
                continue
            s = arms[a][1]
            ok = s["accuracy"] >= bar
            row = dict(arm=a, accuracy=s["accuracy"], bar=bar, n=s["n"], skip=s["skip"], N_over_C=s["N_over_C"])
            ref = allk.get(cell)
            if ref and ref in arms and arms[ref][1]["N_over_C"]:
                row["nc_over_allkept"] = s["N_over_C"] / arms[ref][1]["N_over_C"]
                if cell.endswith("humaneval"):
                    ok = ok and row["nc_over_allkept"] <= R["nc_ratio_max"]
            elif cell.endswith("humaneval") and group != "dg":
                row["nc_over_allkept"] = None
                ok = False
            if cell == "dg_gw45k":
                row["runaways"] = s.get("runaways")
                ok = ok and s.get("runaways") is not None and s["runaways"] <= R["dg_runaways_max"]
            row["passed"] = bool(ok)
            cells[cell] = row
    return dict(passed=all(c["passed"] for c in cells.values()), cells=cells, lambda_r32=lr, lambda_dg=ldg)


def hygiene():
    r16 = _r16()
    out = r16.hygiene()
    start = _j(g.S0P / "weights_manifest_start.json") or {}
    now = dict(sdar_8b_chat_b32=g.weights_manifest(g.SDAR_WEIGHTS), llada22=g.weights_manifest(g.LLADA_WEIGHTS))
    out["weights_untouched"] = {k: (start.get("manifests") or {}).get(k) == v for k, v in now.items()}
    try:
        g.assert_frozen()
        out["gate116_sources_untouched"] = True
    except AssertionError as exc:
        out["gate116_sources_untouched"] = False
        out["gate116_error"] = str(exc)[:300]
    import subprocess
    out["gate116_results_git_status"] = subprocess.run(
        ["git", "status", "--porcelain", "--", "results/gate1_16_dual_topp_20261210/final_report"], cwd=REPO,
        capture_output=True, text=True).stdout.strip()
    return out


def criterion4(priv, hyg, rel_doc):
    checks = dict(gpu_hours_lt_6=bool(rel_doc) and rel_doc.get("status") == "verified" and
                  rel_doc.get("gpu_hours", 99) < g.HARD_CAP_HOURS,
                  clean_release=bool(rel_doc) and rel_doc.get("status") == "verified",
                  privacy_zero_findings=bool(priv.get("passed")),
                  private_dirs_0700=not priv.get("private_dirs_not_0700"),
                  zero_timed_captures_compiles=hyg.get("timed_captures_compiles") == 0,
                  frozen_kernels=bool(hyg.get("frozen_kernels_ok")),
                  gate116_sources_untouched=bool(hyg.get("gate116_sources_untouched")),
                  global_supervisor_untouched=bool(hyg.get("global_supervisor_untouched")),
                  weights_untouched=all((hyg.get("weights_untouched") or {"x": False}).values()),
                  sealed_untouched=bool(hyg.get("sealed_untouched")),
                  purge_receipts=bool(hyg.get("purge_all_deleted")))
    return dict(passed=all(checks.values()), checks=checks)


def purge(args):
    """Delete ``private_cache/`` with a per-file SHA-256 receipt written before deletion."""
    import shutil
    targets = [g.PRIVATE_CACHE]
    receipt = dict(gate="1.17", stage="4", rule="private_cache/ (Triton / CUDA / inductor / HF-module / vLLM caches, "
                                                 "PTX scratch) purged before closeout; per-file SHA-256 recorded "
                                                 "before deletion", targets={})
    for t in targets:
        if not t.exists():
            receipt["targets"][rel(t)] = dict(status="absent")
            continue
        files = {}
        for f in sorted(p for p in t.rglob("*") if p.is_file() and not p.is_symlink()):
            files[str(f.relative_to(t))] = dict(sha256=g.sha(f), bytes=f.stat().st_size)
        receipt["targets"][rel(t)] = dict(status="to_delete", files=len(files),
                                          bytes=sum(v["bytes"] for v in files.values()), file_sha256=files)
    g.FINAL.mkdir(parents=True, exist_ok=True)
    out = g.FINAL / "purge_receipt.json"
    g.write_public(out, receipt, exist_ok=True)
    for t in targets:
        if t.exists():
            shutil.rmtree(t)
            receipt["targets"][rel(t)]["status"] = "deleted" if not t.exists() else "FAILED"
    receipt["all_deleted"] = all(not t.exists() for t in targets)
    receipt["utc"] = g.utc()
    g.write_public(out, receipt, exist_ok=True)
    print("purge:", {k: (v["status"], v.get("files")) for k, v in receipt["targets"].items()})


def private_modes(args=None):
    """chmod 0700 every ``private`` / ``private_cache`` directory under the study (incl. the reservation's)."""
    fixed = []
    for p in sorted(g.STUDY.rglob("*")):
        if p.is_dir() and not p.is_symlink() and p.name in ("private", "private_cache"):
            if (p.stat().st_mode & 0o777) != 0o700:
                p.chmod(0o700)
                fixed.append(rel(p))
    print("chmod 0700:", fixed)
    return fixed


def release(args):
    """Release the lease and verify Default / 0 MiB / 0 clients / 0 ECC (read-only Gate 1.7 verifier)."""
    import subprocess
    q = g.QUEUE / "queue.jsonl"
    events = [json.loads(x) for x in q.read_text().splitlines()] if q.exists() else []
    starts = sum(e["event"] == "start" for e in events)
    ends = sum(e["event"] == "end" for e in events)
    if starts != ends:
        raise SystemExit(f"a queue step is still running ({starts} starts / {ends} ends)")
    clients = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout
    print("clients before release:", clients.strip().splitlines())
    from experiments import gate1_7_release as rel7
    g.FINAL.mkdir(parents=True, exist_ok=True)
    rel7.STUDY, rel7.LEASE_ROOT = g.STUDY, g.LEASE
    rel7.OUT = g.FINAL / "gpu_release_verification.json"
    rel7.HARD_CAP_HOURS, rel7.WORKER_CUTOFF_HOURS = g.HARD_CAP_HOURS, g.WORKER_CUTOFF_HOURS
    rel7.main()
    private_modes()


CPU_TEST_PROTOCOL = ("C1 CPU parity = (a) every tests/test_gate1_17_*.py with CUDA hidden (CPU dispatch runs the FP64 "
                     "references) and (b) TRITON_INTERPRET=1 on tests/test_gate1_17_kernels.py (the _cond_tail kernel "
                     "body vs the reference in the Triton interpreter), under the pinned interpreter + overlay")


def cpu_tests():
    import os
    import subprocess
    files = sorted(str(p.relative_to(REPO)) for p in (REPO / "tests").glob("test_gate1_17_*.py"))
    runs = dict(cpu_suite=(files, {}), interpreter_cond_tail=(["tests/test_gate1_17_kernels.py"],
                                                              {"TRITON_INTERPRET": "1"}))
    out = dict(protocol=CPU_TEST_PROTOCOL, runs={})
    for name, (tests, extra) in runs.items():
        env = dict(os.environ, PYTHONPATH=g.PIN_OVERLAY + ":" + str(REPO))
        env.pop("TRITON_INTERPRET", None)
        env.update(CUDA_VISIBLE_DEVICES="", **extra)
        cmd = [g.PIN_PYTHON, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", *tests]
        r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, env=env)
        out["runs"][name] = dict(command=" ".join(["python", *cmd[1:]]), returncode=r.returncode,
                                 summary=(r.stdout.strip().splitlines() or [""])[-1],
                                 failed=[x for x in r.stdout.splitlines() if x.startswith("FAILED")])
        if r.returncode != 0:                       # keep the assertion detail (public: test names / asserts only)
            keep = [x for x in r.stdout.splitlines() if x.startswith(("E ", ">", "FAILED", "tests/"))]
            out["runs"][name]["failure_detail"] = keep[-60:]
    out["passed"] = all(v["returncode"] == 0 for v in out["runs"].values())
    return out


def _f(x, n=2):
    return "" if x is None or x == "" else (f"{x:.{n}f}" if isinstance(x, float) else str(x))


def write_summary(fin, doc, frz, front, e2e, lat):
    crit = doc["criteria"]
    L = [f"# Gate 1.17 conditional post-sink top-p frontier: {doc['decision']}", "",
         f"Cond-Winner (frozen in Wave 2A): `{frz['winner_mode']}` cap `{frz['cap_law']}`; shared lambda_r32 = "
         f"{frz['lambda_r32']} (`{frz['cond_winner']}`); lambda_dg = {frz.get('lambda_dg')}. Fast-fail: "
         f"{'ABORTED' if frz.get('aborted') else 'passed'}.", "",
         "Computed mechanically by `experiments/gate1_17_report.py final` under the pre-registered rules "
         "(`wave2a_plan.json`, `criteria_interpretation.json`). Exposed development cohorts only; Gate 2 reserves "
         "sealed.", "", "## GO / NO-GO", "", "| Criterion | Passed | Failing checks |", "|---|---|---|"]
    for k, c in crit.items():
        checks = c.get("checks") or c.get("cells") or c.get("models") or {}
        bad = []
        for n, v in checks.items():
            if v is False or (isinstance(v, dict) and v.get("passed") is False):
                sub = [m for m, x in (v.get("checks") or {}).items() if x is False] if isinstance(v, dict) else []
                bad.append(n + (f" ({', '.join(sub)})" if sub else ""))
        L.append(f"| {k} | {'yes' if c['passed'] else 'NO'} | {'-' if not bad else '; '.join(bad)} |")
    L += ["", "## Zero per-benchmark tuning (C3)", "", "| Cell | Arm | Accuracy | Bar | Physical skip | N/C | "
          "N/C / allkept | Pass |", "|---|---|---|---|---|---|---|---|"]
    for cell, r in crit["C3"]["cells"].items():
        L.append(f"| {cell} | `{r.get('arm')}` | {_f(r.get('accuracy'))} | {r.get('bar')} | {_f(r.get('skip'), 4)} | "
                 f"{_f(r.get('N_over_C'), 3)} | {_f(r.get('nc_over_allkept'), 3)} | {r.get('passed')} |")
    L += ["", "## Accuracy-latency joint frontier (E2E step / DG attention)", "",
          "| Model | Config | Arm | Accuracy | Diff vs Primal95 [CI] | Latency | x dense | / EM@2B [CI hi] | "
          "/ Primal95 | Pareto |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in front:
        if r["model"] != "dg" and r["config"] not in ("1xreal", "4xreal", "8xreal", "8x65536", "4x131072",
                                                      "4x65536"):
            continue
        L.append(f"| {r['model']} | {r['config']} | `{r['arm']}` | {_f(r['accuracy'])} | {_f(r['diff_vs_primal95'])} "
                 f"[{_f(r['ci_lo_vs_primal95'])}, {_f(r['ci_hi_vs_primal95'])}] | {_f(r['latency'], 3)} | "
                 f"{_f(r['speedup_vs_dense'], 3)} | {_f(r['ratio_vs_em2b'], 3)} [{_f(r['ratio_vs_em2b_ci_hi'], 3)}] | "
                 f"{_f(r['ratio_vs_primal95'], 3)} | {r['pareto']} |")
    L += ["", "## Disclosures", "",
          "- Primal 90 / 95 / 97 % LLaDA 32K and 90 / 95 % SDAR 32K maps and accuracies are in-session runs; "
          "LLaDA 4K / HumanEval Primal and allkept references are cited prior-gate runs (read-only); DiffusionGemma "
          "Primal B = 64 maps / accuracy are the Gate 1.13 GW-45K run (read-only), EM@2B DG rates the Gate 1.7 "
          "canonical leaf.",
          "- Stage 3 real maps share one capacity per batch (ragged requests; dense / EM run the full common length); "
          "64K / 128K use the Gate 1.7 planted-stress geometry with each rule's own maps.",
          "- EM@2B accuracy is not re-measured in Gate 1.17 (latency reference only). The frontier's `dense` row pairs "
          "SplitDenseFused latency with the allkept_fa4 accuracy (LLaDA: archived control; SDAR: in-session).",
          "- See exploration_log.md for the run log, incidents and decisions; hygiene.json / privacy_scan.json for "
          "C4."]
    notes = g.STUDY / "summary_notes_draft.md"
    if notes.exists():
        L += ["", "## Worker notes (narrative; not part of the mechanical decision)", "", notes.read_text().strip()]
    (fin / "summary.md").write_text("\n".join(L) + "\n")


def final(args):
    import shutil
    g.install()
    fin = g.FINAL
    fin.mkdir(parents=True, exist_ok=True)
    frz = frozen_winner()
    rows, data = matrix_rows()
    _write_csv(fin / "stage2_matrix.csv", rows)
    lat, e2e, par = stage3_rows()
    _write_csv(fin / "real_mask_latency_pareto.csv", lat)
    _write_csv(fin / "e2e_frontier.csv", e2e)
    front = frontier_rows(data, lat, e2e) if not frz.get("aborted") else []
    _write_csv(fin / "accuracy_latency_frontier.csv", front)
    g.write_public(fin / "paired_comparisons.json", comparisons(data, frz), exist_ok=True)
    g.write_public(fin / "e2e_parity.json", dict(models=par, passed=bool(par) and all(v.get("pass") for v in
                                                                                       par.values())), exist_ok=True)
    for src, name in ((g.S2A / "cond_freeze.json", "cond_freeze.json"),
                      (g.S1 / "selector_and_deadhead.csv", "selector_and_deadhead.csv")):
        if src.exists():
            shutil.copyfile(src, fin / name)
    if not (fin / "cpu_tests.json").exists() or args.retest:
        g.write_public(fin / "cpu_tests.json", cpu_tests(), exist_ok=True)
    hyg = hygiene()
    g.write_public(fin / "hygiene.json", hyg, exist_ok=True)
    draft = g.STUDY / "exploration_log_draft.md"
    if draft.exists():
        shutil.copyfile(draft, fin / "exploration_log.md")
    rel_doc = _j(fin / "gpu_release_verification.json")
    crit = dict(C1=criterion1(frz, par))
    if frz.get("aborted"):
        crit["C2"] = dict(passed=False, models={}, note="fast-fail abort after Stage 2A: Stage 2B / 3 not run")
        crit["C3"] = dict(passed=False, cells={}, note="fast-fail abort after Stage 2A")
    else:
        crit["C2"] = criterion2(data, frz, lat, e2e)
        crit["C3"] = criterion3(data, frz)
    priv = g.scan_tree(g.STUDY)                      # after every public file except the go/no-go + summary
    crit["C4"] = criterion4(priv, hyg, rel_doc)
    go = all(c["passed"] for c in crit.values())
    doc = dict(gate="1.17", decision="GO" if go else "NO-GO", criteria_reading=C2_RULE, criteria=crit,
               cond_winner=frz["cond_winner"], winner_mode=frz["winner_mode"], cap_law=frz["cap_law"],
               lambda_r32=frz["lambda_r32"], lambda_dg=frz.get("lambda_dg"), aborted=bool(frz.get("aborted")),
               computed_by="experiments/gate1_17_report.py final", source_sha256=g.sha(Path(__file__)), utc=g.utc())
    g.write_public(fin / "go_no_go.json", doc, exist_ok=True)
    write_summary(fin, doc, frz, front, e2e, lat)
    priv = g.scan_tree(g.STUDY)
    g.write_public(fin / "privacy_scan.json", priv, exist_ok=True)
    if not priv["passed"] and crit["C4"]["passed"]:
        raise SystemExit(f"privacy scan regressed after the go/no-go write: {priv['findings'][:3]}")
    files = sorted(p.name for p in fin.iterdir() if p.is_file() and p.name not in ("receipt.json",
                                                                                 "final_complete.json"))
    g.write_public(fin / "receipt.json", dict(
        gate="1.17", decision=doc["decision"], files={f: g.sha(fin / f) for f in files},
        source_sha256=g.source_hashes(tuple(sorted(str(p.relative_to(REPO)) for p in
                                                   (REPO / "experiments").glob("gate1_17_*.py"))) +
                                      tuple(sorted(str(p.relative_to(REPO)) for p in
                                                   (REPO / "tests").glob("test_gate1_17_*.py")))),
        frozen_kernels=hyg.get("frozen_kernels"), gpu_hours=(rel_doc or {}).get("gpu_hours"),
        lease_hours_at_report=None if rel_doc else g.lease_hours(), utc=g.utc()), exist_ok=True)
    required = ("summary.md", "exploration_log.md", "go_no_go.json", "cond_freeze.json", "stage2_matrix.csv",
                "accuracy_latency_frontier.csv", "paired_comparisons.json", "selector_and_deadhead.csv",
                "real_mask_latency_pareto.csv", "e2e_frontier.csv", "e2e_parity.json", "hygiene.json",
                "privacy_scan.json", "gpu_release_verification.json", "receipt.json")
    missing = [f for f in required if not (fin / f).exists()]
    if not missing and rel_doc and rel_doc.get("status") == "verified":
        g.write_public(fin / "final_complete.json", dict(status="complete", gate="1.17", decision=doc["decision"],
                                                         files={f: g.sha(fin / f) for f in required},
                                                         utc=g.utc()), exist_ok=True)
    print("GO/NO-GO:", doc["decision"], {k: v["passed"] for k, v in crit.items()}, "missing:", missing)
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("prereg", "prereg-criteria", "dgrule", "freeze", "refreeze-dg"):
        s = sub.add_parser(name)
        s.add_argument("--force", action="store_true")
    for name in ("purge", "release", "private-modes"):
        sub.add_parser(name)
    s = sub.add_parser("final")
    s.add_argument("--retest", action="store_true")
    args = ap.parse_args(argv)
    {"prereg": prereg, "prereg-criteria": prereg_criteria, "dgrule": dgrule, "freeze": freeze,
     "refreeze-dg": refreeze_dg, "purge": purge, "release": release, "private-modes": private_modes,
     "final": final}[args.cmd](args)


if __name__ == "__main__":
    main()
