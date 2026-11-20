"""Verify completed accuracy cells and render the measured LLaDA RULER curves."""
import argparse
from collections import defaultdict
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.ruler import llada4k_curves as run
from scripts.longbench_multimodel import read,rows,sha,write

LABELS=("Mass ranking","BLASST-CTI","V2-CTI","Cumulative D128","C-gate V2-CTI","Temporal T")
STYLES=(("#697180","o"),("#BD541A","s"),("#006BA6","D"),("#008B75","^"),("#8C4DA8","P"),("#AD7900","X"))


def calibration(out,arm,target,known,prior_cells,ids):
    choice=read(out/"selection.json")
    assert choice["target"]==target and choice["accuracy_used"] is False
    if arm==run.MASS and target==95.5:
        assert choice["parameter"]==96.5 and not choice["new_candidates"]
        assert choice["sparsity"]==prior_cells[(arm,96.5)]["sparsity"]
        return choice
    samples=known[arm]
    if choice["new_candidates"]:
        pool=defaultdict(list)
        for row in rows(out/"calibration/counts.jsonl"):
            assert set(row)=={"id","trial","eligible_tiles","kept_tiles"}
            assert 0<=row["kept_tiles"]<=row["eligible_tiles"]
            pool[row["trial"]].append(row)
        trials=rows(out/"calibration/trials.jsonl")
        assert len(pool)==len(trials)==choice["new_candidates"]<=run.CAL_LIMIT
        for i,trial in enumerate(trials):
            assert len(pool[i])==26 and {r["id"] for r in pool[i]}==ids
            knob=run.propose(arm,samples,target/100,known[run.rt.V2])
            assert knob==trial["parameter"] and knob not in samples
            assert not samples or min(abs(x["sparsity"]-target/100) for x in samples.values())>run.CAL_TOL
            assert all(trial[k]==v for k,v in run.base.pooled(pool[i]).items())
            samples[knob]=trial
    best=min(samples.values(),key=lambda x:abs(x["sparsity"]-target/100))
    assert all(choice[k]==v for k,v in best.items())
    return choice


def audited_points(root,partial):
    p=read(root/"protocol.json")
    identity=sha(root/"protocol.json")
    assert p["source_sha256"]==run.source_paths()
    q=read(root/"qualification.json")
    assert q["protocol_sha256"]==identity and len(q["checks"])==21
    assert q["observer"]["stripped_ast_identical"] and q["observer"]["callbacks"]==2
    data=run.ROOT/p["data"]
    scorer=run.sw.Scorer(data)
    ids={r["id"] for r in run.base.inputs(data,"calibration")}
    assert len(ids)==26 and not ids.intersection(scorer.archive)
    known,anchors=run.history(),run.old_cells()
    result,receipts=[],{}
    for target in run.ORDER:
        for arm in run.ARMS:
            cell=root/run.target_name(target)/arm
            marker=cell/"final_complete.json"
            if partial and not marker.exists():
                return result,receipts
            proof=read(marker)
            assert proof["status"]=="complete" and proof["protocol_sha256"]==identity
            for fname,h in proof["files"].items():
                assert sha(run.ROOT/fname)==h
            config=calibration(cell,arm,target,known,anchors,ids)
            knob=config["parameter"]
            old=anchors.get((arm,knob))
            if old is None:
                records,generations=run.sw.load_panel(cell/arm)
                actual=read(cell/arm/"config.json")
                assert actual==dict(arm=arm,parameter=knob,protocol_sha256=identity)
                layout="fresh"
            else:
                records,generations=run.load_old(old)
                layout=old["layout"]
            run.sv.audit_quotas(records,arm,knob if arm==run.MASS else target)
            score,credits=scorer.score(arm,records,generations)
            point=read(cell/"point.json")
            assert point["source"]==layout and point["parameter"]==knob
            assert point["method"]==arm and point["target"]==target
            assert score["physical"]==point["physical"] and score["score"]==point["score"]
            assert score["tasks"]==point["tasks"] and len(credits)==point["n"]==130
            assert np.array_equal(point["score_ci95"],np.percentile(credits[scorer.reps].mean(1),[2.5,97.5]))
            if arm in (run.CGATE,run.T):
                assert all(a["counts"]["query_observed_calls"]==a["counts"]["denoising_forwards"] for a in records.values())
            result.append(point | {"calibration_sparsity":config["sparsity"],"calibration_candidates":config["new_candidates"]})
            receipts[str(marker.relative_to(root))]=sha(marker)
    generation=read(root/"generation_complete.json")
    assert generation==dict(cells=36,requests=4680,protocol_sha256=identity)
    return result,receipts


def draw(points,dense,out,partial):
    cache_hint=os.environ.get("MPLCONFIGDIR")
    with TemporaryDirectory(prefix="ruler4k-mpl-") as config:
        os.environ["MPLCONFIGDIR"]=cache_hint or config
        draw_figure(points,dense,out,partial)


def draw_figure(points,dense,out,partial):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator, PercentFormatter

    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10.5,"axes.labelsize":11.5,
                         "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,
                         "savefig.facecolor":"white"})
    fig,ax=plt.subplots(figsize=(9.2,5.5))
    fig.subplots_adjust(left=.10,right=.98,bottom=.23,top=.83)
    fig.text(.10,.94,"LLaDA2.2-mini on RULER4K",fontsize=19,weight="bold",color="#172033")
    subtitle=f"130 prompts · seed 42 · all 20 denoising layers eligible"
    if partial:
        subtitle+=f" · {len(points)}/36 points verified"
    fig.text(.10,.885,subtitle,color="#414C60",fontsize=10.5)
    ref=ax.axhline(dense,ls=(0,(3,3)),lw=1.15,color="#7D8795",zorder=1,label=f"All-kept FA4 ({dense:.2f})")
    arcs=[]
    for arm,label,(color,marker) in zip(run.ARMS,LABELS,STYLES):
        group=sorted((p for p in points if p["method"]==arm),key=lambda p:p["target"])
        if not group:
            continue
        xs=[100*p["physical"]["sparsity"] for p in group]
        ys=[p["score"] for p in group]
        art,=ax.plot(xs,ys,color=color,marker=marker,label=label,ms=6.2,lw=1.85,
                     markeredgewidth=.65,markeredgecolor="white",zorder=3)
        arcs.append(art)
    if points:
        dens=[100*p["physical"]["sparsity"] for p in points]
        ax.set_xlim(min(min(dens)-.45,89.55),max(max(dens)+.40,97.45))
        scores=[p["score"] for p in points]+[dense]
        ax.set_ylim(max(0,5*np.floor((min(scores)-3)/5)),min(100,5*np.ceil((max(scores)+3)/5)))
    ax.set_xlabel("Achieved denoising attention tile sparsity")
    ax.set_ylabel("Official RULER score / 100")
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.xaxis.set_minor_locator(MultipleLocator(.5))
    ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.grid(axis="y",color="#E1E6EC",lw=.65)
    ax.set_axisbelow(True)
    fig.legend(handles=[*arcs,ref],loc="lower center",bbox_to_anchor=(.53,.035),
               ncol=4,frameon=False,columnspacing=1.5,handletextpad=.45)
    for extension in ("png","pdf"):
        fig.savefig(out/f"accuracy_vs_sparsity.{extension}",dpi=240 if extension=="png" else None)
    plt.close(fig)


def deliver(root,out,partial):
    pts,markers=audited_points(root,partial)
    assert pts and (partial or len(pts)==36)
    out.mkdir(parents=True,exist_ok=False)
    baseline=read(run.PRIOR/"summary.json")["arms"][run.rt.ALL]["score"]
    draw(pts,baseline,out,partial)
    ordered=sorted(pts,key=lambda p:(run.ARMS.index(p["method"]),p["target"]))
    fields=("method","target_pct","achieved_pct","ruler_score","score_ci95_low","score_ci95_high",
            "calibration_pct","target_gap_pp","threshold","n","source")
    with (out/"curve_points.csv").open("x",newline="") as f:
        csv_out=csv.writer(f)
        csv_out.writerow(fields)
        for p in ordered:
            csv_out.writerow((p["method"],p["target"],100*p["physical"]["sparsity"],p["score"],*p["score_ci95"],
                             100*p["calibration_sparsity"],p["observed_target_gap_pp"],p["parameter"],p["n"],p["source"]))
    fresh=sum(p["source"]=="fresh" for p in ordered)
    write(out/"points.json",dict(points=ordered,all_kept_fa4=baseline,partial=partial))
    para=["# LLaDA2.2-mini accuracy versus measured tile sparsity","",
          f"{len(ordered)} verified method–target cells. {fresh} generated for this sweep and {len(ordered)-fresh} "
          "carried forward from prior verified measurements. 130 prompts and seed 42 per point.","",
          "[Figure (PNG)](accuracy_vs_sparsity.png) · [Vector figure (PDF)](accuracy_vs_sparsity.pdf) · [Plot data (CSV)](curve_points.csv)","",
          "| Target | Method | Achieved | RULER score |","|---:|---|---:|---:|"]
    names=dict(zip(run.ARMS,LABELS))
    for p in sorted(pts,key=lambda x:(x["target"],run.ARMS.index(x["method"]))):
        para.append(f"| {p['target']:g}% | {names[p['method']]} | {p['physical']['sparsity']:.3%} | {p['score']:.2f} |")
    para+=["","Target grid marks are joined in target order. Every point's x coordinate is the observed rate. "
           "Temporal T is the historical argmax-flip EMA on the same Gaussian32 V2-CTI receiver. "
           "The same previously examined prompts are used at every point."]
    with (out/"README.md").open("x") as f:
        f.write("\n".join(para)+"\n")
    files={f.name:sha(f) for f in out.iterdir() if f.is_file()}
    write(out/("checkpoint.json" if partial else "final_complete.json"),
          dict(status="partial" if partial else "complete",cells=len(ordered),fresh_cells=fresh,
               requests=130*len(ordered),protocol_sha256=sha(root/"protocol.json"),data_sha256=files,cell_receipts=markers))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--partial",action="store_true")
    opts=parser.parse_args()
    os.umask(0o077)
    deliver(opts.run.resolve(),opts.out.resolve(),opts.partial)
