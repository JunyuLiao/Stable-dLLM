"""Run the native value-aware and query-weighted LLaDA RULER4K comparison."""
import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess

import numpy as np

from scripts.ruler import llada4k as base
from scripts.ruler import llada4k_runtime as rt
from scripts.ruler import llada4k_sweep as sweep
from scripts.ruler import llada4k_sweep_verify as sweep_verify
from scripts.ruler.llada4k_review import verify_row
from scripts.ruler.global70.review import stats
from scripts.llada_value_compile_gate import Gate
from scripts.gpu_reservation import environment
from scripts.longbench_multimodel import append, read, rows, sha, write
from cohort import digest

ROOT = base.ROOT
STUDY = ROOT/"results/llada22_ruler4k130_value_s96_20261120"
LEASE = STUDY/"reservation/attempt001"
SWEEP = sweep.STUDY/"attempt002"
REFERENCE = (rt.DENSE, rt.ALL, sweep.MASS, rt.BLASST)
QUERY = ("cgate_v2_cti_r4", "confidence_v2_cti_r4")
VALUE = (rt.V2, rt.BOUND, *QUERY)
ARMS = REFERENCE + VALUE
STARTS = dict(zip(VALUE, (.16,.65,.55,.40)))
TOLERANCE = .0035
LIMIT = 8
NOMINAL = 96.5


def paths():
    extra = [Path(__file__), STUDY/"README.md",
             ROOT/"scripts/ruler/llada4k_sweep_verify.py",
             ROOT/"experiments/llada22_ruler4k_value96/query.py",
             ROOT/"experiments/numerical_qk_reuse/multi_model_followup_runtime.py"]
    return sweep.source_paths() | {str(p.relative_to(ROOT)):sha(p) for p in extra}


def references():
    src = SWEEP/"target_096p500"
    frozen = read(SWEEP/"protocol.json")
    verification = read(SWEEP/"verification/attempt001/verification.json")
    assert verification["protocol_sha256"]==sha(SWEEP/"protocol.json")
    assert verification["completion_sha256"]==sha(SWEEP/"final_complete.json")
    assert verification["target_markers"]["96.5"]==sha(src/"final_complete.json")
    end = read(src/"final_complete.json")
    assert end["reference_sha256"]==sha(src/"reference_work.json")
    assert end["calibration_sha256"]==sha(src/"calibration/selected.json")
    ref = read(src/"reference_work.json")
    assert ref["sparsity"]==1-ref["kept_tiles"]/ref["eligible_tiles"]
    return frozen, src, ref["sparsity"], read(src/"calibration/selected.json")["parameter"]


def freeze(out):
    frozen, src, target, threshold = references()
    p70 = sweep.verify_prior()
    assert p70["environment"]==frozen["environment"]==base.identity()
    assert p70["input_receipt_sha256"]==frozen["input_receipt_sha256"]
    environment(LEASE)
    commit = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    for path,value in paths().items():
        if "/private/" not in path:
            assert digest(subprocess.check_output(["git","show",f"{commit}:{path}"]))==value,path
    out.mkdir(parents=True,exist_ok=False)
    write(out/"protocol.json",dict(source_commit=commit,sources=paths(),environment=frozen["environment"],
          data=p70["data"], input_receipt_sha256=p70["input_receipt_sha256"],
          reference_complete_sha256=sha(src/"final_complete.json"), previous_dense_sha256=sha(sweep.PRIOR/"final_complete.json"),
          lease_sha256=sha(LEASE/"lease.json"), target=target, nominal=NOMINAL, blasst_parameter=threshold,
          arms=ARMS,sampler=frozen["sampler"],model_scope=frozen["model_scope"], seed=42,
          calibration=dict(starts=STARTS,limit=LIMIT,tolerance=TOLERANCE,count_only=True,requests=26),
          timing=dict(clean=True,requests_per_arm=130,compilation_or_graph_capture_allowed=False)))


def worker(out):
    import torch
    from experiments.llada22_ruler4k_value96 import query
    base.LEASE = LEASE
    base.env()
    private = out/"private"
    private.mkdir(mode=0o700)
    (private/"models").symlink_to(rt.MODEL.parent,target_is_directory=True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(4)
    attention, module, cti = rt.modules("llada22")
    follow = rt.local("multi_model_followup_runtime")
    selectors = rt.local("multi_model_followup_selectors")
    h = module.ModelHarness(out,"llada22").load(install=False)
    history = query.History()
    receipt = query.instrument(h.model,follow,history)
    h.install()
    a = rt.Adapter(h,attention,cti,rt.local("llada_value_online"),rt.load_kernels())
    sweep.configure(a)
    query.attach(a,history,selectors)
    rt.ADAPTIVE = (*rt.ADAPTIVE,*QUERY)
    return h,a,receipt


def cold_refs(src):
    ret = {}
    for arm in REFERENCE:
        if arm in (rt.DENSE,rt.ALL):
            path = sweep.PRIOR/"panels"/arm
            ret[arm] = sweep.load_panel(path,prior=True)[0]
        else:
            path = src/arm
            manifest = "mass" if arm==sweep.MASS else "blasst"
            assert sha(path/"final_complete.json")==read(src/"final_complete.json")[f"{manifest}_receipt_sha256"]
            ret[arm] = sweep.load_panel(path)[0]
    return ret


def same_request(new, old):
    base.replay(new,old)
    assert all(new["counts"].get(k,0)==old["counts"].get(k,0) for k in
               ("eligible_tiles","kept_tiles","refresh_layer_calls","held_layer_calls","eligible_pairs","kept_pairs"))


def qualify(root,h,a,data,observer,gate):
    checks = []
    previous = {(r["audit"]["arm"],r["audit"]["id"]):r["audit"] for r in rows(
        base.STUDY/"qualification/attempt003/records.jsonl")}
    for row in base.inputs(data,"development"):
        if row["task"] not in {"niah_single_1","cwe","qa_1"}:
            continue
        for arm in (rt.DENSE,rt.ALL,*VALUE):
            a.arm = arm
            a.parameter = STARTS.get(arm,0.)
            a.check_support = arm in VALUE
            audit,clean,_ = base.audit_pair(h,a,row,gate,warmup=True)
            diff = audit["counts"].get("different_reference_support_tiles",0)
            assert diff==0,(arm,row["task"],diff)
            if arm in (rt.DENSE,rt.ALL):
                same_request(audit,previous[arm,row["id"]])
            checks.append(dict(arm=arm,task=row["task"],support_differences=diff,
                               observed_calls=audit["counts"].get("query_observed_calls",0),
                               eligible=audit["counts"]["eligible_tiles"],kept=audit["counts"]["kept_tiles"],
                               compiled=clean["timed_compile_capture"]))
    a.check_support=False
    write(root/"qualification.json",dict(checks=checks,observer=observer,n=len(checks),
          protocol_sha256=sha(root/"protocol.json")))
    print("qualified",len(checks),flush=True)


def next_x(trials, start, target):
    if not trials:
        return math.log(start)
    by_x = sorted(trials,key=lambda v:v["x"])
    brackets = [(b["x"]-a["x"],a,b) for a,b in zip(by_x,by_x[1:])
                if (a["sparsity"]-target)*(b["sparsity"]-target)<0]
    if brackets:
        _,a,b=min(brackets,key=lambda x:x[0])
        frac = (target-a["sparsity"])/(b["sparsity"]-a["sparsity"])
        return a["x"]+max(.20,min(.80,frac))*(b["x"]-a["x"])
    if max(t["sparsity"] for t in trials)<target:
        return by_x[-1]["x"]+.65
    return by_x[0]["x"]-.65


def calibrate(root,h,a,data,arm,target):
    out = root/"calibration"/arm
    out.mkdir(parents=True,exist_ok=False)
    cal = base.inputs(data,"calibration")
    trials = []
    a.arm=arm
    for index in range(LIMIT):
        x = next_x(trials,STARTS[arm],target)
        a.parameter=math.exp(x)
        counts = []
        for row in cal:
            result,_=base.request(h,a,row,"calibration")
            record=dict(id=row["id"],trial=index,**{k:result["counts"][k] for k in ("eligible_tiles","kept_tiles")})
            append(out/"counts.jsonl",record)
            counts.append(record)
        test=dict(index=index,x=x,parameter=a.parameter,**base.pooled(counts))
        trials.append(test)
        append(out/"trials.jsonl",test)
        print("calibration",arm,index,a.parameter,test["sparsity"],flush=True)
        if abs(test["sparsity"]-target)<=TOLERANCE:
            break
    best=min(trials,key=lambda t:abs(t["sparsity"]-target))
    write(out/"selected.json",dict(**best,target=target,accuracy_used=False,
          counts_sha256=sha(out/"counts.jsonl"),trials_sha256=sha(out/"trials.jsonl")))
    return best["parameter"]


def panel(root,h,a,data,arm,parameter,shard,gate,historical):
    leaf=root/"panels"/arm/f"shard{shard+1:03}"/"attempt001"
    (leaf/"private").mkdir(parents=True,exist_ok=False)
    a.arm,a.parameter=arm,parameter
    write(leaf/"config.json",dict(arm=arm,parameter=parameter,shard=shard,
          protocol_sha256=sha(root/"protocol.json")))
    for i,row in enumerate(base.shard(data,shard)):
        audit,clean,raw=base.audit_pair(h,a,row,gate,warmup=i==0)
        if historical is not None:
            same_request(audit,historical[row["id"]])
        for name,data_row in (("audit.jsonl",audit),("clean.jsonl",clean),("private/generations.jsonl",raw)):
            append(leaf/name,data_row)
    write(leaf/"final_complete.json",dict(n=65,
          **{name:sha(leaf/name) for name in ("audit.jsonl","clean.jsonl","private/generations.jsonl")}))
    print("complete",arm,shard,flush=True)


def verify_calibration(root,arm,p,cal_ids):
    leaf=root/"calibration"/arm
    sel=read(leaf/"selected.json")
    assert sel["target"]==p["target"] and not sel["accuracy_used"]
    assert sha(leaf/"selected.json")==read(root/"threshold_barrier.json")[arm]
    trials=rows(leaf/"trials.jsonl")
    pooled=defaultdict(list)
    for event in rows(leaf/"counts.jsonl"):
        assert set(event)=={"id","trial","eligible_tiles","kept_tiles"}
        pooled[event["trial"]].append(event)
    assert sel["counts_sha256"]==sha(leaf/"counts.jsonl") and sel["trials_sha256"]==sha(leaf/"trials.jsonl")
    assert 0<len(pooled)==len(trials)<=LIMIT
    for i,t in enumerate(trials):
        batch=pooled[i]
        assert i==t["index"] and len(batch)==26 and {r["id"] for r in batch}==cal_ids
        assert all(t[k]==v for k,v in base.pooled(batch).items())
        assert t["x"]==next_x(trials[:i],STARTS[arm],p["target"]) and t["parameter"]==math.exp(t["x"])
        assert i==len(trials)-1 or abs(t["sparsity"]-p["target"])>TOLERANCE
    best=min(trials,key=lambda r:abs(r["sparsity"]-p["target"]))
    assert all(sel[k]==v for k,v in best.items())
    return sel


def audit_and_report(root):
    p=read(root/"protocol.json")
    assert p["sources"]==paths() and sha(root/"qualification.json")==read(root/"run_complete.json")["qualification_sha256"]
    _, src, target, threshold=references()
    assert p["reference_complete_sha256"]==sha(src/"final_complete.json")
    assert p["previous_dense_sha256"]==sha(sweep.PRIOR/"final_complete.json")
    assert p["target"]==target and p["blasst_parameter"]==threshold
    data=ROOT/p["data"]
    assert p["input_receipt_sha256"]==sha(data/"receipt.json")
    scorer=sweep.Scorer(data)
    historical=cold_refs(src)
    refs={rt.DENSE:0.,rt.ALL:0.,sweep.MASS:NOMINAL,rt.BLASST:threshold}
    ids={i["id"] for i in base.inputs(data,"calibration")}
    cal={arm:verify_calibration(root,arm,p,ids) for arm in VALUE}
    params=refs | {k:v["parameter"] for k,v in cal.items()}
    values, samples, hashes = {}, {}, {}
    for arm in ARMS:
        audit,clean,raw={},{},{}
        files=(("audit.jsonl",audit),("clean.jsonl",clean),("private/generations.jsonl",raw))
        for n in range(2):
            leaf=root/"panels"/arm/f"shard{n+1:03}"/"attempt001"
            assert read(leaf/"config.json")==dict(arm=arm,parameter=params[arm],shard=n,
                                                protocol_sha256=sha(root/"protocol.json"))
            proof=read(leaf/"final_complete.json")
            hashes[str((leaf/"final_complete.json").relative_to(root))]=sha(leaf/"final_complete.json")
            assert proof["n"]==65
            expected={r["id"] for r in base.shard(data,n)}
            for name, into in files:
                assert sha(leaf/name)==proof[name]
                batch=rows(leaf/name)
                assert len(batch)==65 and {v["id"] for v in batch}==expected
                assert not into.keys() & expected
                into.update((row["id"],row) for row in batch)
        sweep_verify.audit_quotas(audit,arm,NOMINAL)
        measures, spans, counts = defaultdict(list),Counter(),Counter()
        for row in scorer.selected:
            key=row["id"]
            a,c,g=audit[key],clean[key],raw[key]
            if arm in historical:
                same_request(a,historical[arm][key])
            item,_=verify_row(arm,row,scorer.archive[key],a,c,g,scorer.tokenizer,scorer.metrics)
            for k,v in item.items():
                measures[k].append(v)
            counts.update(a["counts"])
            spans.update(a["attention_spans_seconds"])
        result, credit=scorer.score(arm,audit,raw)
        assert np.array_equal(credit,measures["score"])
        measures={k:np.asarray(v) for k,v in measures.items()}
        values[arm]=dict(**result, statistics={k:stats(v) for k,v in measures.items()},
                         audit_counts=counts, audit_attention_seconds=spans,
                         within_one_point_of_target=abs(result["physical"]["sparsity"]-target)<=.01)
        samples[arm]=(result,credit,measures)
    pairs={}
    for arm in (*VALUE,sweep.MASS,rt.BLASST,rt.ALL):
        for ref in (*REFERENCE,rt.V2):
            if arm==ref:
                continue
            a,b=samples[arm],samples[ref]
            ix=scorer.reps
            w=a[2]["W"][ix].mean(1)/b[2]["W"][ix].mean(1)
            pairs[f"{arm} vs {ref}"]=dict(**scorer.compare(a[:2],b[:2]),
              W_ratio=float(a[2]["W"].mean()/b[2]["W"].mean()),
              W_ci95=np.percentile(w,[2.5,97.5]).tolist(),
              sparsity_gap_pp=100*(a[0]["physical"]["sparsity"]-b[0]["physical"]["sparsity"]))
    write(root/"summary.json",dict(arms=values,pairs=pairs,calibration=cal,physical_target=target,
          source_markers=hashes, requests=130*len(ARMS),clean_replays=130*len(ARMS),
          protocol_sha256=sha(root/"protocol.json")))
    report(root,values,pairs,target)
    write(root/"final_complete.json",dict(status="complete",requests=130*len(ARMS),clean_replays=130*len(ARMS),
          summary_sha256=sha(root/"summary.json"),report_sha256=sha(root/"summary.md"),
          protocol_sha256=sha(root/"protocol.json")))


def report(root,values,pairs,target):
    labels=dict(zip(ARMS,("Dense Flash SDPA","All-kept FA4","Mass ranking","BLASST-CTI","V2-CTI",
                         "Cumulative D128","C-gate V2-CTI","Confidence V2-CTI")))
    text=["# Value-aware LLaDA2.2-mini RULER4K130", "",
          f"One H100, seed 42 and 130 previously examined prompts. Measured mass target {target:.4%}. "
          "Each adaptive threshold used counts on 26 disjoint prompts. Accuracy is the official equal-task "
          "RULER macro. Latency is the clean synchronized warm replay.", "",
          "| Method | Score / 100 | Denoise sparsity | Overall sparsity | N | N/C | T | W mean / p90 (s) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm,v in values.items():
        s=v["statistics"]["W"]
        text.append(f"| {labels[arm]} | {v['score']:.2f} | {v['physical']['sparsity']:.2%} | {v['overall_sparsity']:.2%} "
                    f"| {v['mean_n']:.2f} | {v['pooled_n_per_c']:.2f} | {v['mean_t']:.1f} | {s['mean']:.3f} / {s['p90']:.3f} |")
    text += ["", "| Paired comparison | Δ score, pp [95% CI] | W ratio [95% CI] | Sparsity gap, pp |",
             "|---|---:|---:|---:|"]
    for key,v in pairs.items():
        left,right=key.split(" vs ")
        if left not in VALUE or right==rt.DENSE:
            continue
        lo,hi=v["ci95"]
        wlo,whi=v["W_ci95"]
        text.append(f"| {labels[left]} vs {labels[right]} | {v['points']:+.2f} [{lo:+.2f}, {hi:+.2f}] "
                    f"| {v['W_ratio']:.3f} [{wlo:.3f}, {whi:.3f}] | {v['sparsity_gap_pp']:+.2f} |")
    text += ["", "Intervals are pointwise paired bootstraps within task. Full task scores, work counters, "
             "calibration receipts and attention spans are in [summary.json](summary.json)."]
    with (root/"summary.md").open("x") as f:
        f.write("\n".join(text)+"\n")


def execute(root):
    p=read(root/"protocol.json")
    assert p["sources"]==paths() and p["environment"]==base.identity()
    assert p["lease_sha256"]==sha(LEASE/"lease.json")
    _, src, target, threshold=references()
    assert p["target"]==target and p["blasst_parameter"]==threshold
    assert p["reference_complete_sha256"]==sha(src/"final_complete.json")
    historical=cold_refs(src)
    data=ROOT/p["data"]
    assert p["input_receipt_sha256"]==sha(data/"receipt.json")
    h,a,observer=worker(root)
    with Gate() as gate:
        qualify(root,h,a,data,observer,gate)
        thresholds={arm:calibrate(root,h,a,data,arm,target) for arm in VALUE}
        write(root/"threshold_barrier.json",{arm:sha(root/"calibration"/arm/"selected.json") for arm in VALUE})
        params={rt.DENSE:0.,rt.ALL:0.,sweep.MASS:NOMINAL,rt.BLASST:threshold} | thresholds
        for shard in range(2):
            for i in range(len(ARMS)):
                arm=ARMS[(i+shard)%len(ARMS)]
                panel(root,h,a,data,arm,params[arm],shard,gate,historical.get(arm))
    write(root/"run_complete.json",dict(qualification_sha256=sha(root/"qualification.json"),
          protocol_sha256=sha(root/"protocol.json"),requests=130*len(ARMS)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","execute","review"))
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    os.umask(0o077)
    {"freeze":freeze,"execute":execute,"review":audit_and_report}[args.mode](args.root.resolve())
