"""Verify finished value96 delivery, then make a concise publication table."""
import argparse
from pathlib import Path
from statistics import mean
from collections import defaultdict

from scripts.ruler import llada4k_value96 as study
from scripts.ruler.global70.review import item_credit, processed
from scripts.longbench_multimodel import read, rows, sha, write

LABELS=dict(zip(study.ARMS,("Dense Flash SDPA","All-kept FA4","Mass ranking","BLASST-CTI","V2-CTI",
                          "Cumulative D128","C-gate V2-CTI","Confidence V2-CTI")))


def verify(root,out):
    protocol=root/"protocol.json"
    report=root/"summary.md"
    binding=read(protocol)
    complete=read(root/"final_complete.json")
    summary=read(root/"summary.json")
    qualify=read(root/"qualification.json")
    assert complete["summary_sha256"]==sha(root/"summary.json")
    assert complete["report_sha256"]==sha(report)
    assert complete["protocol_sha256"]==summary["protocol_sha256"]==sha(protocol)
    assert binding["sources"]==study.paths() and complete["status"]=="complete"
    assert complete["requests"]==complete["clean_replays"]==summary["requests"]==1040
    assert qualify["observer"]["stripped_ast_identical"] and qualify["observer"]["callbacks"]==2
    assert len(qualify["checks"])==18
    assert all(r["support_differences"]==0 and not any(r["compiled"].values()) for r in qualify["checks"])
    assert len(summary["source_markers"])==16
    for path,h in summary["source_markers"].items():
        assert sha(root/path)==h
    frozen=read(root/"threshold_barrier.json")
    assert frozen.keys()==summary["calibration"].keys()==set(study.VALUE)
    for arm,h in frozen.items():
        assert sha(root/"calibration"/arm/"selected.json")==h
    target=binding["target"]
    dense=summary["arms"][study.rt.DENSE]["statistics"]["W"]["mean"]
    all_kept=summary["arms"][study.rt.ALL]["score"]
    assert abs(all_kept-81.62846153846154)<1e-10
    scorer=study.sweep.Scorer(study.ROOT/binding["data"])
    traces={}
    lines=(report.read_text().replace("(summary.json)","(../../summary.json)").rstrip()+"\n\n").splitlines()
    lines += ["## Work and request latency","",
              "| Arm | Retained tile work (M) | Skipped tiles / all phases | QK / PV discovery (G pairs) | CUDA discovery + packing (ms/request) | Sparse or dense denoise consumer (ms/request) | Mean W / Flash |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for arm in study.ARMS:
        v=summary["arms"][arm]
        counts=v["audit_counts"]
        spans=v["audit_attention_seconds"]
        audit={r["id"]:r for p in (root/"panels"/arm).glob("shard*/attempt001/audit.jsonl") for r in rows(p)}
        clean={r["id"]:r for p in (root/"panels"/arm).glob("shard*/attempt001/clean.jsonl") for r in rows(p)}
        assert len(clean)==len(audit)==130 and clean.keys()==audit.keys()
        assert all(not any(r["timed_compile_capture"].values()) for r in clean.values())
        assert all(audit[k]["output_sha256"]==clean[k]["output_sha256"] for k in clean)
        assert sum(r["counts"]["kept_tiles"] for r in audit.values())==v["physical"]["kept_tiles"]
        assert abs(mean(r["seconds"] for r in clean.values())-v["statistics"]["W"]["mean"])<1e-12
        assert sum(r["counts"]["canvases"] for r in audit.values())==counts["canvases"]
        if arm in study.QUERY:
            assert counts["query_observed_calls"]==counts["denoising_forwards"]
        generations={r["id"]:r for p in (root/"panels"/arm).glob("shard*/attempt001/private/generations.jsonl") for r in rows(p)}
        assert generations.keys()==audit.keys()
        traces[arm]={}
        for key,r in audit.items():
            source=scorer.archive[key]
            text=processed(scorer.tokenizer.decode(generations[key]["tokens"],skip_special_tokens=True))
            masks=r["counts"]
            traces[arm][key]=dict(score=item_credit(source["task_base"],text,source["outputs"]),
                                  N=masks["denoising_forwards"], C=masks["canvases"], T=r["T"],
                                  W=clean[key]["seconds"], kept=masks["kept_tiles"],
                                  sparsity=1-masks["kept_tiles"]/masks["eligible_tiles"])
        sel=sum(spans.get(k,0) for k in ("complete_discovery","support_compaction"))*1000/130
        attention=sum(spans.get(k,0) for k in ("consumer_refresh","consumer_held","dense_denoise_attention"))*1000/130
        lines.append(f"| {LABELS[arm]} | {v['physical']['kept_tiles']/1e6:.2f} | {v['overall_sparsity']:.2%} | "
                     f"{counts.get('discovery_qk_pairs',0)/1e9:.2f} / {counts.get('discovery_pv_pairs',0)/1e9:.2f} "
                     f"| {sel:.1f} | {attention:.1f} | {v['statistics']['W']['mean']/dense:.3f}× |")
    lines += ["", "Audit event spans are separate from clean timing. PV discovery uses D32 except for cumulative D128. "
              "Dense prefill and commit are included in request latency and in the overall tile denominator.", "",
              "## Paired outcomes and trajectories", "",
              "| Comparison | Item score | Count | Δ N | Δ C | Δ T | Δ W (ms) | Δ kept tiles / request |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    paired={}
    for arm in study.VALUE:
        refs=(study.sweep.MASS,study.rt.BLASST,study.rt.V2) if arm in study.QUERY else (study.sweep.MASS,study.rt.BLASST)
        for ref in refs:
            name=f"{LABELS[arm]} vs {LABELS[ref]}"
            groups=defaultdict(list)
            gaps=[]
            for key,a in traces[arm].items():
                b=traces[ref][key]
                group="higher" if a["score"]>b["score"] else "lower" if a["score"]<b["score"] else "same"
                groups[group].append({k:a[k]-b[k] for k in ("N","C","T","W","kept")})
                gaps.append(abs(a["sparsity"]-b["sparsity"]))
            result={}
            for group in ("higher","lower","same"):
                values=groups[group]
                if values:
                    m={k:mean(x[k] for x in values) for k in values[0]}
                    result[group]=dict(n=len(values),mean_change=m)
                    lines.append(f"| {name} | {group} | {len(values)} | {m['N']:+.2f} | {m['C']:+.2f} | "
                                 f"{m['T']:+.2f} | {m['W']*1000:+.1f} | {m['kept']:+.0f} |")
            paired[name]=dict(groups=result,mean_absolute_request_sparsity_gap_pp=100*mean(gaps))
    lines += ["", "Each row pairs the same prompts. These are descriptive differences within score groups.", "",
              "## Calibration and task scores", "",
              "| Arm | Threshold | Count-only calibration | Final gap to mass (pp) | Candidates |",
              "|---|---:|---:|---:|---:|"]
    for arm,v in summary["calibration"].items():
        actual=summary["arms"][arm]["physical"]["sparsity"]
        candidates=len(rows(root/"calibration"/arm/"trials.jsonl"))
        lines.append(f"| {LABELS[arm]} | {v['parameter']:.7g} | {v['sparsity']:.3%} | "
                     f"{100*(actual-target):+.3f} | {candidates} |")
    lines += ["","| Task | "+" | ".join(LABELS.values())+" |","|---|"+"---:|"*len(LABELS)]
    for task in sorted(summary["arms"][study.rt.DENSE]["tasks"]):
        lines.append("| "+task+" | "+" | ".join(f"{summary['arms'][k]['tasks'][task]:.2f}" for k in study.ARMS)+" |")
    lines += ["","[Frozen run protocol](../../protocol.json) · [Paired scores and work counts](../../summary.json) · "
              "[Execution completion](../../final_complete.json)"]
    out.mkdir(parents=True,exist_ok=False)
    with (out/"README.md").open("x") as f:
        f.write("\n".join(lines)+"\n")
    write(out/"verification.json",dict(status="verified",requests=1040,clean_replays=1040,
          protocol_sha256=sha(protocol),completion_sha256=sha(root/"final_complete.json"),
          publication_sha256=sha(out/"README.md")))
    write(out/"paired_trajectories.json",paired)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    verify(args.root,args.out)
