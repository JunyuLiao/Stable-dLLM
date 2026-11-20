"""Accuracy-only six-method LLaDA2.2-mini RULER4K130 sweep."""
import argparse
from collections import defaultdict
import math
import os
from pathlib import Path
import subprocess

from scripts.ruler import llada4k_value96 as v96
from scripts.ruler import llada4k_sweep as sw
from scripts.ruler import llada4k_sweep_verify as sv
from scripts.ruler import llada4k as base
from scripts.ruler import llada4k_runtime as rt
from scripts.longbench_multimodel import append,read,rows,sha,write
from scripts.gpu_reservation import environment
from cohort import digest

ROOT=base.ROOT
STUDY=ROOT/"results/llada22_ruler4k130_accuracy_curves_20261120"
LEASE=STUDY/"reservation/attempt001"
PRIOR=v96.STUDY/"attempt001"
MASS=sw.MASS
CGATE=v96.QUERY[0]
T="temporal_v2_cti_r4"
ARMS=(MASS,rt.BLASST,rt.V2,rt.BOUND,CGATE,T)
TARGETS=(90.,93.,95.,95.5,96.,97.)
ORDER=(95.5,97.,90.,93.,95.,96.)
CAL_TOL=.002
CAL_LIMIT=6


def source_paths():
    extra=(Path(__file__),STUDY/"README.md",ROOT/"experiments/value_direction_hopper/query_adaptive.py")
    return v96.paths() | {str(p.relative_to(ROOT)):sha(p) for p in extra}


def prior():
    hist=read(PRIOR/"protocol.json")
    verify=read(PRIOR/"publication/attempt001/verification.json")
    end=read(PRIOR/"final_complete.json")
    assert verify["completion_sha256"]==sha(PRIOR/"final_complete.json")
    assert verify["protocol_sha256"]==end["protocol_sha256"]==sha(PRIOR/"protocol.json")
    assert end["summary_sha256"]==sha(PRIOR/"summary.json")
    original=sw.verify_prior()
    frozen,*_=v96.references()
    assert original["environment"]==hist["environment"]==frozen["environment"]
    assert original["input_receipt_sha256"]==hist["input_receipt_sha256"]==frozen["input_receipt_sha256"]
    return hist


def freeze(out):
    hist=prior()
    assert base.identity()==hist["environment"]
    environment(LEASE)
    commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    sources=source_paths()
    for file,value in sources.items():
        if "/private/" not in file:
            assert digest(subprocess.check_output(["git","show",f"{commit}:{file}"]))==value,file
    out.mkdir(parents=True,exist_ok=False)
    write(out/"protocol.json",dict(status="frozen",commit=commit,source_sha256=sources,
          environment=hist["environment"], lease_sha256=sha(LEASE/"lease.json"),
          prior_sha256=sha(PRIOR/"final_complete.json"), baseline_sweep_sha256=sha(v96.SWEEP/"final_complete.json"),
          input_receipt_sha256=hist["input_receipt_sha256"],data=hist["data"],
          sampler=hist["sampler"], model_scope=hist["model_scope"],seed=42,
          methods=ARMS,targets=TARGETS,run_order=ORDER,requests_per_cell=130,
          count_calibration=dict(requests=26,tolerance=CAL_TOL,new_candidates_per_cell=CAL_LIMIT),
          temporal=dict(beta=3,gamma=.5,initial_weight=1,source="prior native argmax flips",reset_on_edit=True)))


def worker(out):
    from experiments.llada22_ruler4k_value96 import query

    class TemporalHistory(query.History):
        def clear(self):
            super().clear()
            self.temporal=None

        def capture(self, top, probability):
            if self.arm==T:
                self.top=top.detach().clone()
            else:
                super().capture(top,probability)

        def observe(self, mask, transferred):
            if self.arm!=T:
                super().observe(mask,transferred)
                return
            if self.prev is None:
                self.temporal=self.top.new_zeros((32,),dtype=query.torch.float32)
            else:
                self.temporal=.5*self.temporal+.5*(self.top!=self.prev).float()
            self.prev=self.top
            self.cached=None
            self.observed+=1

        def weights(self, device):
            if self.arm!=T:
                return super().weights(device)
            if self.cached is None:
                self.cached=(1.+3.*self.temporal).clamp(1.,4.) if self.temporal is not None else query.torch.ones(32,device=device)
            return self.cached

    query.History=TemporalHistory
    query.QUERY=(*query.QUERY,T)
    v96.LEASE=LEASE
    h,a,receipt=v96.worker(out)
    rt.ADAPTIVE=(*rt.ADAPTIVE,T)
    return h,a,receipt


def qualify(out,h,a,data,receipt):
    checks=[]
    for item in base.inputs(data,"development"):
        if item["task"] not in {"niah_single_1","cwe","qa_1"}:
            continue
        for arm, parameter in ((rt.ALL,0.),(MASS,97.),(rt.BLASST,8.6),
                                (rt.V2,.16),(rt.BOUND,.65),(CGATE,.75),(T,.16)):
            a.arm,a.parameter=arm,parameter
            a.check_support=arm in rt.ADAPTIVE
            record,_=base.request(h,a,item,"quality")
            counts=record["counts"]
            assert not counts.get("different_reference_support_tiles",0),(arm,item["task"],counts)
            sv.audit_quotas({item["id"]:record},arm,97.)
            if arm in (CGATE,T):
                assert counts["query_observed_calls"]==counts["denoising_forwards"]
            checks.append(dict(method=arm,task=item["task"],output_sha256=record["output_sha256"],
                               N=counts["denoising_forwards"],C=counts["canvases"],
                               observed=counts.get("query_observed_calls",0),support_parity=True))
    a.check_support=False
    write(out/"qualification.json",dict(checks=checks,observer=receipt,protocol_sha256=sha(out/"protocol.json")))
    print("qualified",len(checks),flush=True)


def checked_calibration(leaf, field="parameter"):
    selected=read(leaf/"selected.json")
    assert selected["accuracy_used"] is False
    count_file=leaf/"counts.jsonl"
    trial_file=leaf/"trials.jsonl"
    assert selected["counts_sha256"]==sha(count_file)
    if "trials_sha256" in selected:
        assert sha(trial_file)==selected["trials_sha256"]
    counts=defaultdict(list)
    trial=rows(trial_file)
    for row in rows(count_file):
        counts[row.get("trial",row.get("parameter"))].append(row)
    for i,event in enumerate(trial):
        cs=counts[i] if "index" in event else counts[event[field]]
        assert len(cs)==26 and len({c["id"] for c in cs})==26
        assert all(event[k]==v for k,v in base.pooled(cs).items())
    return trial


def history():
    h={arm:{} for arm in ARMS}
    for arm in (rt.BLASST,rt.V2,rt.BOUND,CGATE):
        candidates=[]
        if arm in (rt.BLASST,rt.V2,rt.BOUND):
            candidates.append(sw.PRIOR/"calibration"/arm)
        if arm in (rt.V2,rt.BOUND,CGATE):
            candidates.append(PRIOR/"calibration"/arm)
        if arm==rt.BLASST:
            candidates.extend(v96.SWEEP/k/"calibration" for k in ("target_095p000","target_096p500"))
        for leaf in candidates:
            for x in checked_calibration(leaf):
                previous=h[arm].setdefault(x["parameter"],dict(parameter=x["parameter"],sparsity=x["sparsity"],
                    eligible_tiles=x["eligible_tiles"],kept_tiles=x["kept_tiles"], origin=str(leaf.relative_to(ROOT))))
                assert previous["sparsity"]==x["sparsity"]
    return h


def coordinate(arm,parameter):
    return parameter if arm in (MASS,rt.BLASST) else math.log(parameter)


def parameter(arm,x):
    if arm==MASS:
        return round(max(0.,min(99.,x)),3)
    if arm==rt.BLASST:
        return round(x,7)
    return round(math.exp(x),10)


def propose(arm, known, target, warm):
    if not known:
        if arm==MASS:
            return parameter(arm,100*target+1.05)
        if arm==T:
            best=min(warm.values(),key=lambda x:abs(x["sparsity"]-target))
            return parameter(arm,math.log(best["parameter"]) + .09)
        raise ValueError(arm)
    sorted_work=sorted(known.values(),key=lambda x:x["parameter"])
    brackets=[(a,b) for a,b in zip(sorted_work,sorted_work[1:])
              if a["sparsity"]<target<b["sparsity"]]
    if brackets:
        a,b=min(brackets,key=lambda p:coordinate(arm,p[1]["parameter"])-coordinate(arm,p[0]["parameter"]))
        f=max(.15,min(.85,(target-a["sparsity"])/(b["sparsity"]-a["sparsity"])))
        lo,hi=coordinate(arm,a["parameter"]),coordinate(arm,b["parameter"])
        for fraction in (f,.5,.23,.77,.41,.59):
            p=parameter(arm,lo+fraction*(hi-lo))
            if p not in known:
                return p
    closest=min(sorted_work,key=lambda x:abs(x["sparsity"]-target))
    x=coordinate(arm,closest["parameter"])
    step = 100*(target-closest["sparsity"]) if arm==MASS else (.65 if target>closest["sparsity"] else -.65)
    step = math.copysign(max(abs(step),.01),step)
    for k in (1.,.5,1.5,.25,2.,.125,3.):
        p=parameter(arm,x+k*step)
        if p not in known:
            return p
    return None


def choose(out,h,a,cal,arm,target,known,anchors):
    choices=known[arm]
    if arm==MASS and target==95.5:
        point=anchors[(MASS,96.5)]["sparsity"]
        assert abs(point-target/100)<CAL_TOL
        return dict(parameter=96.5,sparsity=point,origin="verified mass 95.5% anchor",new_candidates=0,
                    target=target,accuracy_used=False)
    leaf=out/"calibration"
    leaf.mkdir()
    tried=0
    for trial in range(CAL_LIMIT):
        if choices and min(abs(x["sparsity"]-target/100) for x in choices.values())<=CAL_TOL:
            break
        param=propose(arm,choices,target/100,known[rt.V2])
        if param is None:
            break
        a.arm,a.parameter=arm,param
        batch=[]
        for item in cal:
            rec,_=base.request(h,a,item,"calibration")
            count=rec["counts"]
            x=dict(id=item["id"],trial=trial,eligible_tiles=count["eligible_tiles"],kept_tiles=count["kept_tiles"])
            batch.append(x)
            append(leaf/"counts.jsonl",x)
        tested=dict(parameter=param,origin=str(out.relative_to(ROOT)),**base.pooled(batch))
        choices[param]=tested
        append(leaf/"trials.jsonl",tested)
        tried+=1
        print("calibration",target,arm,param,round(tested["sparsity"]*100,4),flush=True)
    best=min(choices.values(),key=lambda x:abs(x["sparsity"]-target/100))
    return dict(**best,target=target,new_candidates=tried,accuracy_used=False)


def old_cells():
    out={}
    hist=read(PRIOR/"summary.json")
    verified=read(v96.SWEEP/"verification/attempt001/verification.json")
    for k,v in (("95.0","095p000"),("96.5","096p500"),("98.0","098p000")):
        folder=v96.SWEEP/f"target_{v}"
        marker=folder/"final_complete.json"
        assert sha(marker)==verified["target_markers"][k]
        summary=read(folder/"summary.json")
        proof=read(marker)
        assert sha(folder/"summary.json")==proof["summary_sha256"]
        for arm,knob,ref in ((MASS,float(k),"mass"),(rt.BLASST,summary["calibration"]["parameter"],"blasst")):
            p=folder/arm
            assert sha(p/"final_complete.json")==proof[f"{ref}_receipt_sha256"]
            out[arm,knob]=dict(path=p,layout="sweep",sparsity=summary[arm]["physical"]["sparsity"],score=summary[arm]["score"])
    for arm in (rt.V2,rt.BOUND,CGATE):
        parameter=read(PRIOR/"calibration"/arm/"selected.json")["parameter"]
        p=PRIOR/"panels"/arm
        for cfg in p.glob("shard*/attempt001/config.json"):
            assert read(cfg)["parameter"]==parameter
            rel=str(cfg.with_name("final_complete.json").relative_to(PRIOR))
            assert sha(PRIOR/rel)==hist["source_markers"][rel]
        x=hist["arms"][arm]
        out[arm,parameter]=dict(path=p,layout="value96",sparsity=x["physical"]["sparsity"],score=x["score"])
    return out


def target_name(value):
    return f"target_{value:07.3f}".replace(".","p")


def load_old(borrowed):
    path=borrowed["path"]
    if borrowed["layout"]=="sweep":
        return sw.load_panel(path)
    assert borrowed["layout"]=="value96"
    return load_value96(path)


def load_value96(path):
    audit,raw={},{}
    for n in range(2):
        leaf=path/f"shard{n+1:03}"/"attempt001"
        proof=read(leaf/"final_complete.json")
        assert proof["n"]==65
        for p,out in (("audit.jsonl",audit),("private/generations.jsonl",raw)):
            assert sha(leaf/p)==proof[p]
            a=rows(leaf/p)
            assert len(a)==65 and len({x["id"] for x in a})==65
            assert not any(x["id"] in out for x in a)
            out.update((x["id"],x) for x in a)
    return audit,raw


def seal_cell(root,target,arm,selection,source,scorer):
    out=root/target_name(target)/arm
    path=source["path"]
    param=selection["parameter"]
    if source["layout"]=="fresh":
        audit,raw=sw.load_panel(path)
        assert read(path/"config.json")==dict(arm=arm,parameter=param,protocol_sha256=sha(root/"protocol.json"))
    else:
        audit,raw=load_old(source)
    sv.audit_quotas(audit,arm,param if arm==MASS else target)
    scored,credits=scorer.score(arm,audit,raw)
    if arm in (T,CGATE):
        assert all(r["counts"]["query_observed_calls"]==r["counts"]["denoising_forwards"] for r in audit.values())
    if source["layout"]!="fresh":
        assert scored["score"]==source["score"] and scored["physical"]["sparsity"]==source["sparsity"]
    interval=credits[scorer.reps].mean(1)
    import numpy as np
    point=dict(target=target,method=arm,parameter=param,source=source["layout"],n=130,
               score=scored["score"],score_ci95=np.percentile(interval,[2.5,97.5]).tolist(),
               physical=scored["physical"],tasks=scored["tasks"],mean_calls=scored["mean_n"],
               mean_canvases=scored["mean_c"],mean_output_tokens=scored["mean_t"],
               observed_target_gap_pp=100*scored["physical"]["sparsity"]-target)
    write(out/"point.json",point)
    public_files=(out/"selection.json",out/"point.json")
    files={str(f.relative_to(ROOT)):sha(f) for f in public_files}
    for f in path.glob("**/final_complete.json"):
        files[str(f.relative_to(ROOT))]=sha(f)
    for f in (out/"calibration").glob("*.jsonl"):
        files[str(f.relative_to(ROOT))]=sha(f)
    write(out/"final_complete.json",dict(status="complete",files=files,protocol_sha256=sha(root/"protocol.json")))
    print("point",target,arm,round(point["physical"]["sparsity"]*100,4),round(point["score"],4),source["layout"],flush=True)


def execute(root):
    p=read(root/"protocol.json")
    assert p["source_sha256"]==source_paths() and p["environment"]==base.identity()
    assert p["prior_sha256"]==sha(PRIOR/"final_complete.json")
    assert p["baseline_sweep_sha256"]==sha(v96.SWEEP/"final_complete.json")
    assert p["lease_sha256"]==sha(LEASE/"lease.json")
    data=ROOT/p["data"]
    assert sha(data/"receipt.json")==p["input_receipt_sha256"]
    known,anchors=history(),old_cells()
    h,a,receipt=worker(root)
    qualify(root,h,a,data,receipt)
    scorer=sw.Scorer(data)
    cal=base.inputs(data,"calibration")
    for target in ORDER:
        for arm in ARMS:
            out=root/target_name(target)/arm
            out.mkdir(parents=True,exist_ok=False)
            selected=choose(out,h,a,cal,arm,target,known,anchors)
            write(out/"selection.json",selected)
            source=anchors.get((arm,selected["parameter"]))
            if source is None:
                source=dict(layout="fresh",path=sw.panel(root,out,h,a,data,arm,selected["parameter"]))
            seal_cell(root,target,arm,selected,source,scorer)
    write(root/"generation_complete.json",dict(cells=36,requests=4680,protocol_sha256=sha(root/"protocol.json")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","execute"))
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    os.umask(0o077)
    (freeze if args.mode=="freeze" else execute)(args.root.resolve())
