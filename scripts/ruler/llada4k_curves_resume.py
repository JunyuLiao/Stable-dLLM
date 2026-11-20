"""Continue an interrupted sweep in a new immutable attempt."""
import argparse
import os
from pathlib import Path
import shutil

from scripts.ruler import llada4k_curves as run
from scripts.ruler import llada4k_curves_plot as plot
from scripts.longbench_multimodel import append,read,sha,write


def inherit_shard(prior,leaf):
    marker=prior/"final_complete.json"
    if not marker.is_file():
        return False
    proof=read(marker)
    assert proof["n"]==65
    assert proof["records_sha256"]==sha(prior/"audit.jsonl")
    assert proof["predictions_sha256"]==sha(prior/"private/generations.jsonl")
    leaf.symlink_to(prior.resolve(),target_is_directory=True)
    return True


def resume_panel(root,out,h,a,data,arm,param,prior):
    target=out/arm
    target.mkdir()
    ident=sha(root/"protocol.json")
    configuration=dict(arm=arm,parameter=param,protocol_sha256=ident)
    write(target/"config.json",configuration)
    if prior.exists():
        assert read(prior/"config.json")==configuration
    a.arm,a.parameter=arm,param
    finished=[]
    for number in range(2):
        leaf=target/f"shard{number+1:03}"
        if not inherit_shard(prior/leaf.name,leaf):
            private=leaf/"private"
            private.mkdir(parents=True)
            for row in run.base.shard(data,number):
                record,raw=run.base.request(h,a,row,"quality")
                append(leaf/"audit.jsonl",record)
                append(private/"generations.jsonl",raw)
            write(leaf/"final_complete.json",dict(n=65,records_sha256=sha(leaf/"audit.jsonl"),
                 predictions_sha256=sha(private/"generations.jsonl")))
        finished.append(sha(leaf/"final_complete.json"))
        print(out.parent.name,arm,"shard",number+1,"complete",flush=True)
    write(target/"final_complete.json",dict(status="complete",n=130,shards=finished,protocol_sha256=ident))
    return target


def resume(prior,root):
    assert not (prior/"generation_complete.json").exists()
    binding=read(prior/"protocol.json")
    assert binding["source_sha256"]==run.source_paths() and binding["environment"]==run.base.identity()
    assert binding["lease_sha256"]==sha(run.LEASE/"lease.json")
    assert binding["prior_sha256"]==sha(run.PRIOR/"final_complete.json")
    assert binding["baseline_sweep_sha256"]==sha(run.v96.SWEEP/"final_complete.json")
    audit,provenance=plot.audited_points(prior,True)
    root.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(prior/"protocol.json",root/"protocol.json")
    write(root/"continuation.json",dict(prior=str(prior.relative_to(run.ROOT)),cells_reused=len(audit),
          prior_completed_cells=provenance,protocol_sha256=sha(root/"protocol.json")))
    data=run.ROOT/binding["data"]
    assert binding["input_receipt_sha256"]==sha(data/"receipt.json")
    known,anchors=run.history(),run.old_cells()
    h,a,receipt=run.worker(root)
    run.qualify(root,h,a,data,receipt)
    scorer=run.sw.Scorer(data)
    cal=run.base.inputs(data,"calibration")
    ids={row["id"] for row in cal}
    for target in run.ORDER:
        dest=root/run.target_name(target)
        dest.mkdir()
        for arm in run.ARMS:
            previous=prior/dest.name/arm
            out=dest/arm
            if (previous/"final_complete.json").exists():
                plot.calibration(previous,arm,target,known,anchors,ids)
                out.symlink_to(previous.resolve(),target_is_directory=True)
                point=read(out/"point.json")
                print("inherited",target,arm,point["physical"]["sparsity"],point["score"],flush=True)
                continue
            out.mkdir()
            if (previous/"selection.json").exists():
                selected=plot.calibration(previous,arm,target,known,anchors,ids)
                if (previous/"calibration").exists():
                    (out/"calibration").symlink_to((previous/"calibration").resolve(),target_is_directory=True)
            else:
                selected=run.choose(out,h,a,cal,arm,target,known,anchors)
            write(out/"selection.json",selected)
            param=selected["parameter"]
            source=anchors.get((arm,param))
            if source is None:
                path=resume_panel(root,out,h,a,data,arm,param,previous/arm)
                source=dict(layout="fresh",path=path)
            run.seal_cell(root,target,arm,selected,source,scorer)
    write(root/"generation_complete.json",dict(cells=36,requests=4680,protocol_sha256=sha(root/"protocol.json")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior",type=Path)
    parser.add_argument("new",type=Path)
    args=parser.parse_args()
    os.umask(0o077)
    resume(args.prior.resolve(),args.new.resolve())
