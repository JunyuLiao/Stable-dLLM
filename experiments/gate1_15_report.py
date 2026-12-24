"""Gate 1.15 Stage 2 aggregation: per-cell, per-arm accuracy, physical skip, nominal budget, N/C, T, S/N, W and
item-paired bootstrap comparisons against ``geo:2:disc=fast``.

Reads only public per-arm files (``audit.jsonl`` / ``policy.jsonl`` / ``score.json`` for LLaDA, ``records.jsonl`` /
``score.json`` for SDAR, ``<id>_audit.json`` / ``official_scores.json`` for DiffusionGemma) and never opens
``private/``. Writes ``exposed_sota_sanity.csv`` and ``paired_comparisons.json``.

Usage: ``python3 experiments/gate1_15_report.py <stage2_attempt_dir> <out_dir>``
"""
import csv
import json
from pathlib import Path
import random
import sys

GEO = "geo:2:disc=fast"
REPO = Path(__file__).resolve().parents[1]
# Cells whose geo reference is the matched Gate 1.13 run (same harness, cohort and arm; read only). Gate 1.15 reproduced
# the Gate 1.13 LLaDA 4K-97 geo outputs bit-for-bit (130/130 output SHA-256), so the 32K-95 run is cited, not rerun.
EXTERNAL_GEO = {"llada_ruler32k_95": REPO / "results/gate1_13_principled_alloc_fast_lse_20261208/stage2_screen/"
                                            "attempt001/w2_llada_ruler32k_95/geo_2_disc-fast",
                # same session: the DG geo arm completed in attempt002 before its first SOTA request aborted
                "dg_gw45k_b64_attempt003": REPO / "results/gate1_15_protocol_sota_audit_20261209/"
                                                  "stage2_exposed_sanity/attempt001/dg_gw45k_b64_attempt002/"
                                                  "geo_2_disc-fast"}
EXTERNAL_GEO["dg_gw45k_b64_attempt004"] = EXTERNAL_GEO["dg_gw45k_b64_attempt003"]


def cohort_identity(d):
    """Input identity of an arm directory: ``binding.json`` input SHA-256 (LLaDA / SDAR) or the arm protocol's
    manifest SHA-256 + ordered ids (DG)."""
    if (d / "binding.json").exists():
        return ("binding", read(d / "binding.json").get("input_sha256"))
    proto = d.with_suffix(".json")
    if proto.exists():
        x = read(proto)
        return ("protocol", x.get("manifest_sha256"), json.dumps(x.get("ids")))
    return None


def cited_ids(own, ref):
    """Ids of the cited reference to use: ``None`` = all (identical cohort), a set = the cell's ids when the cell ran
    an ordered subset of the same manifest (DG smoke cell), ``False`` = mismatch (the reference is not cited)."""
    if ref is None or not own:
        return False
    if own == {ref}:
        return None
    if ref[0] == "protocol" and len(own) == 1:
        (o,) = own
        if o[0] == "protocol" and o[1] == ref[1] and set(json.loads(o[2])) <= set(json.loads(ref[2])):
            return set(json.loads(o[2]))
    return False
BOOT, BOOT_SEED = 10000, 20261210
CELLS = (   # (model, cell dir, panel label, nominal target skip, n planned)
    ("llada", "llada_ruler4k_97", "RULER 4K-97", 0.9805, 130),
    ("llada", "llada_ruler32k_95", "RULER 32K-95", 0.95, 26),
    ("sdar", "sdar_ruler32k_95", "RULER 32K-95", 0.95, 26),
    ("sdar", "sdar_ruler32k_95_blasst", "RULER 32K-95", 0.95, 26),
    ("dg", "dg_gw45k_b64_attempt003", "GraphWalks 45K dev15 B=64 (first 5)", None, 5),
    ("dg", "dg_gw45k_b64_attempt004", "GraphWalks 45K dev15 B=64 (gw-639 smoke)", None, 1),
)
FAMILY = {GEO: "in-house", "fsem:1": "in-house control (Exact Mass B)", "fsem:2": "in-house control (Exact Mass 2B)",
          "em:1": "in-house control (Exact Mass B)", "em:2": "in-house control (Exact Mass 2B)",
          "allkept_fa4": "all-kept consumer control", "sota:allkept_exact": "all-kept exact SOTA consumer control"}


def read(path):
    return json.loads(Path(path).read_text())


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def arm_name(d):
    b = d / "binding.json"
    if b.exists():
        x = read(b)
        a = x.get("arm")
        if isinstance(a, dict):
            return a.get("name") or a.get("arm")
        if a:
            return a
    p = d.with_suffix(".json")
    if p.exists():
        return read(p).get("arm")
    return d.name


def llada_arm(d):
    rows = jsonl(d / "audit.jsonl")
    pol = {p["id"]: p for p in jsonl(d / "policy.jsonl")} if (d / "policy.jsonl").exists() else {}
    items = {}
    for r in rows:
        c = r["counts"]
        p = pol.get(r["id"], {})
        items[r["id"]] = dict(score=float(r["score"]), T=r["T"], N=c["denoising_forwards"], C=c["canvases"],
                              eligible=c["eligible_tiles"], kept=c["kept_tiles"], S=r.get("generation_seconds"),
                              W=r.get("seconds"), task=r.get("task"),
                              nonfinite=p.get("nonfinite_layer_calls", 0),
                              dense_calls=p.get("dense_layer_calls"), layer_calls=p.get("layer_calls"),
                              pv_eligible=p.get("eligible_tiles"), pv_kept=p.get("pv_tiles"))
    fin = d / "final_complete.json"
    score = read(d / "score.json")["equal_task_score"] if (d / "score.json").exists() else None
    return items, (read(fin) if fin.exists() else None), score


def sdar_arm(d):
    items = {}
    for r in jsonl(d / "records.jsonl"):
        a = r["accounting"]
        items[r["id"]] = dict(score=float(r["score"]), T=r["T"], N=r["N"], C=r["C"], eligible=a["eligible_tiles"],
                              kept=a["kept_tiles"], S=r.get("audit_seconds"),
                              W=(r.get("audit_seconds") or 0) + (r.get("prefill_seconds") or 0), task=r.get("task"),
                              nonfinite=a.get("nonfinite_layer_calls", 0), dense_calls=a.get("dense_layer_calls"),
                              layer_calls=a.get("layer_calls") or a.get("denoise_layer_calls"),
                              pv_eligible=a.get("eligible_tiles") if "pv_tiles" in a else None,
                              pv_kept=a.get("pv_tiles"))
    fin = d / "final_complete.json"
    score = read(d / "score.json")["accuracy"] if (d / "score.json").exists() else None
    return items, (read(fin) if fin.exists() else None), score


def dg_arm(d):
    f1 = {}
    if (d / "official_scores.json").exists():
        f1 = {r["id"]: 100. * float(r["f1"]) for r in read(d / "official_scores.json")["rows"]}
    items = {}
    for f in sorted(d.glob("*_audit.json")):
        a = read(f)
        c, p = a["counts"], a.get("policy") or {}
        items[a["id"]] = dict(score=f1.get(a["id"]), T=a["T"], N=c["N"], C=c["C"], eligible=c["global_eligible"],
                              kept=c["global_kept"], local_eligible=c.get("local_eligible"),
                              local_kept=c.get("local_kept"), S=a.get("S_seconds"),
                              W=a.get("instrumented_W_seconds"), task=a.get("problem_type"),
                              nonfinite=p.get("nonfinite_layer_calls", 0), dense_calls=p.get("dense_layer_calls"),
                              layer_calls=p.get("layer_calls"), pv_eligible=p.get("eligible_tiles"),
                              pv_kept=p.get("pv_tiles"), captures=a.get("captures_inside"),
                              compiles=a.get("compiles_inside"))
    fin = d / "final_complete.json"
    score = mean([v for v in f1.values()]) if f1 else None
    return items, (read(fin) if fin.exists() else None), score


LOADERS = dict(llada=llada_arm, sdar=sdar_arm, dg=dg_arm)


def bootstrap(diffs, seed=BOOT_SEED):
    rng = random.Random(seed)
    n = len(diffs)
    stats = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(BOOT))
    return stats[int(0.025 * BOOT)], stats[int(0.975 * BOOT) - 1]


interrupted = []      # arm directories with no completed request (filled by summarize)


def summarize(stage2):
    rows, paired, gates = [], [], {}
    interrupted.clear()
    for model, cell, panel, target, planned in CELLS:
        cd = stage2 / cell
        if not cd.is_dir():
            continue
        arms = {}
        cell_start = len(rows)
        prev_gate = None
        dirs = sorted((d for d in cd.iterdir() if d.is_dir() and d.name not in ("worker", "private")),
                      key=lambda d: (d / "binding.json").stat().st_mtime if (d / "binding.json").exists()
                      else d.stat().st_mtime)
        for d in dirs:
            try:
                items, fin, score = LOADERS[model](d)
            except FileNotFoundError:
                continue
            name = arm_name(d)
            if not items and fin is None:
                interrupted.append(dict(cell=cell, arm=name, requests_completed=0,
                                        note="arm directory created, no request completed (worker stopped); "
                                             "retained, no row"))
                continue
            gate = (fin or {}).get("gate_cumulative")
            delta = ({k: gate[k] - prev_gate.get(k, 0) for k in gate} if gate and prev_gate else None)
            if gate:
                prev_gate = gate
            arms[name] = items
            n = len(items)
            vals = list(items.values())
            elig = sum(v["eligible"] for v in vals)
            kept = sum(v["kept"] for v in vals)
            N, C = sum(v["N"] for v in vals), sum(v["C"] for v in vals)
            S = [v["S"] for v in vals if v["S"] is not None]
            pv_e = sum(v["pv_eligible"] or 0 for v in vals)
            pv_k = sum(v["pv_kept"] or 0 for v in vals)
            dense = sum(v["dense_calls"] or 0 for v in vals)
            lcalls = sum(v["layer_calls"] or 0 for v in vals)
            scores = [v["score"] for v in vals if v["score"] is not None]
            row = dict(model=model, cell=cell, panel=panel, arm=name, family=FAMILY.get(name, "SOTA (faithful)"),
                       n=n, n_planned=planned, complete=bool(fin) and n == (fin or {}).get("requests", -1),
                       accuracy=score if score is not None else mean(scores),
                       accuracy_item_mean=mean(scores),
                       physical_skip=1 - kept / elig if elig else None,
                       nominal_target_skip=target,
                       softmax_pv_skip=(1 - pv_k / pv_e) if pv_e and name.startswith("sota:") else None,
                       dense_layer_call_fraction=(dense / lcalls) if lcalls and name.startswith("sota:") else None,
                       N=N, C=C, N_over_C=N / C if C else None, T_mean=mean([v["T"] for v in vals]),
                       S_mean_s=mean(S), S_over_N_ms=1000 * sum(S) / N if S and N else None,
                       W_mean_s=mean([v["W"] for v in vals]),
                       timing="instrumented audit pass (screen); not a kernel-speed claim for SOTA emulations",
                       nonfinite_layer_calls=sum(v["nonfinite"] or 0 for v in vals),
                       compile_capture_delta=json.dumps(delta) if delta else "")
            if model == "dg":
                le = sum(v["local_eligible"] or 0 for v in vals)
                lk = sum(v["local_kept"] or 0 for v in vals)
                row.update(local_skip=1 - lk / le if le else None,
                           overall_skip=1 - (kept + lk) / (elig + le) if elig + le else None,
                           captures_inside=sum(v["captures"] or 0 for v in vals),
                           compiles_inside=sum(v["compiles"] or 0 for v in vals))
            rows.append(row)
        ext = EXTERNAL_GEO.get(cell)
        if GEO not in arms and ext is not None and ext.is_dir():
            own = {cohort_identity(d) for d in dirs} - {None}
            keep = cited_ids(own, cohort_identity(ext))
            if keep is not False:
                items, fin, score = LOADERS[model](ext)
                if keep is not None:
                    items = {k: v for k, v in items.items() if k in keep}
                    score = mean([v["score"] for v in items.values()])
                arms[GEO] = items
                vals = list(items.values())
                elig, kept = sum(v["eligible"] for v in vals), sum(v["kept"] for v in vals)
                N, C = sum(v["N"] for v in vals), sum(v["C"] for v in vals)
                S = [v["S"] for v in vals if v["S"] is not None]
                rows.insert(cell_start, dict(
                    model=model, cell=cell, panel=panel, arm=GEO,
                    family="in-house (cited: " + ("same-session attempt002" if "gate1_15" in str(ext)
                                                  else "matched Gate 1.13 run") + ")",
                    n=len(items), n_planned=planned, complete=bool(fin), accuracy=score,
                    accuracy_item_mean=mean([v["score"] for v in vals]), physical_skip=1 - kept / elig,
                    nominal_target_skip=target, N=N, C=C, N_over_C=N / C, T_mean=mean([v["T"] for v in vals]),
                    S_mean_s=mean(S), S_over_N_ms=1000 * sum(S) / N if S else None,
                    W_mean_s=mean([v["W"] for v in vals]), nonfinite_layer_calls=0,
                    timing="audit pass of the cited run", source=str(ext.relative_to(REPO)),
                    input_sha256_match=True, cited_subset_ids=sorted(keep) if keep else None))
        base = arms.get(GEO)
        if not base:
            continue
        for name, items in arms.items():
            if name == GEO:
                continue
            common = sorted(set(items) & set(base))
            diffs = [items[i]["score"] - base[i]["score"] for i in common
                     if items[i]["score"] is not None and base[i]["score"] is not None]
            if not diffs:
                continue
            lo, hi = bootstrap(diffs)
            paired.append(dict(model=model, cell=cell, arm=name, reference=GEO, n_paired=len(diffs),
                               mean_diff_pp=sum(diffs) / len(diffs), ci95_pp=[lo, hi],
                               wins=sum(d > 0 for d in diffs), losses=sum(d < 0 for d in diffs),
                               ties=sum(d == 0 for d in diffs),
                               method=f"item-paired percentile bootstrap, {BOOT} resamples, seed {BOOT_SEED}; each "
                                      "item is its own cluster (one seed per item); exposed dev, not a claim"))
    return rows, paired


def main():
    stage2, out = Path(sys.argv[1]), Path(sys.argv[2])
    rows, paired = summarize(stage2)
    out.mkdir(parents=True, exist_ok=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with (out / "exposed_sota_sanity.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else round(r[k], 6) if isinstance(r.get(k), float) else r[k])
                        for k in keys})
    (out / "paired_comparisons.json").write_text(json.dumps(dict(
        reference=GEO, comparisons=paired, note="Exposed-dev sanity panels (previously examined prompts); "
        "nonsignificance does not establish noninferiority."), indent=2) + "\n")
    print(len(rows), "rows,", len(paired), "paired comparisons")


if __name__ == "__main__":
    main()
