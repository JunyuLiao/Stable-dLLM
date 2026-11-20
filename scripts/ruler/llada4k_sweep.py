"""Accuracy-only LLaDA RULER4K sweep with a frozen two-baseline search."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import runpy
import subprocess
from statistics import mean

import numpy as np
from tokenizers import Tokenizer

from scripts.ruler import llada4k as base
from scripts.ruler import llada4k_runtime as rt
from scripts.ruler.global70.review import item_credit, processed
from scripts.gpu_reservation import environment
from scripts.longbench_multimodel import append, read, rows, sha, write
from cohort import METRICS, RULER, cohort, digest

ROOT = base.ROOT
STUDY = ROOT / "results/llada22_ruler4k130_sparsity_sweep_20261120"
PRIOR = base.STUDY / "attempt001"
LEASE = STUDY / "reservation/attempt001"
MASS = "mass_sweep_r4"
BLASST = rt.BLASST
CLEAR_DROP = 5.0
CAL_TOL = .005
MATCH_TOL = .010
CAL_LIMIT = 9
REFINE_WIDTH = 2.5
REFINE_LIMIT = 2


def quota(tiles, target):
    if target == 100:
        return 1
    # Targets have at most three decimals. Integer arithmetic preserves ties
    # on exact multiples and the previous per-head ceiling rule at 70%.
    skip = round(target * 1000)
    return ((100000-skip)*tiles+99999)//100000


def configure(a):
    original = a.select

    def select(q, k, v, layer, scale):
        if a.arm != MASS:
            return original(q, k, v, layer, scale)
        torch = a.torch
        stat = a.kernels.summaries(q, k, None, scale, a.workspace)
        mass = stat.log_mass
        bad = stat.invalid.any((1, 2))
        limit = quota(mass.shape[1], a.parameter)
        if limit == 1:
            keep = torch.zeros_like(mass[..., 0], dtype=torch.bool)
            keep[:, -1] = True
        else:
            score = (mass - torch.logsumexp(mass, 1, keepdim=True)).amax(-1)
            score[:, -1] = torch.inf
            order = score.argsort(dim=1, descending=True, stable=True)
            keep = torch.zeros_like(score, dtype=torch.bool).scatter_(1, order[:, :limit], True)
        torch._assert_async((keep.sum(1) == limit).all(), "mass quota violation")
        return keep | bad[:, None], bad, 0

    a.select = select


def source_paths():
    return base.source_paths() | {str(p.relative_to(ROOT)):sha(p) for p in
                                  (Path(__file__), STUDY/"README.md", STUDY/"FIVE_POINT_CRITERION.md")}


def freeze(out, first_attempt=None):
    prior = read(PRIOR/"protocol.json")
    assert base.identity() == prior["environment"]
    assert base.source_paths() == prior["sources"]
    verify_prior()
    environment(LEASE)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    sources = source_paths()
    for path,value in sources.items():
        if "/private/" not in path:
            assert digest(subprocess.check_output(["git","show",f"{commit}:{path}"])) == value, path
    inherited = None
    if first_attempt is not None:
        before = read(first_attempt/"protocol.json")
        assert before["source_commit"].startswith("d41f94dc")
        assert before["environment"]==prior["environment"] and before["lease_sha256"]==sha(LEASE/"lease.json")
        assert before["data"]==prior["data"] and before["input_receipt_sha256"]==prior["input_receipt_sha256"]
        assert before["sampler"]==prior["sampler"] and before["model_scope"]==prior["model_scope"]
        status = read(first_attempt/"superseded_policy.json")
        assert status["status"]=="superseded" and status["complete_target"]==95
        stage = first_attempt/"target_095p000"
        inherited = dict(stage=str(stage.relative_to(ROOT)),stage_sha256=sha(stage/"final_complete.json"),
                         old_protocol_sha256=sha(first_attempt/"protocol.json"))
    out.mkdir(parents=True, exist_ok=False)
    write(out/"protocol.json",dict(status="frozen",source_commit=commit,sources=sources,
          prior_protocol_sha256=sha(PRIOR/"protocol.json"), prior_report_sha256=sha(PRIOR/"final_review/summary.json"),
          input_receipt_sha256=prior["input_receipt_sha256"], data=prior["data"],
          environment=prior["environment"], lease_sha256=sha(LEASE/"lease.json"),
          sampler=prior["sampler"],model_scope=prior["model_scope"],request_seed=42,
          cohort_requests=130, calibration_requests_per_candidate=26, clean_timing=False,
          calibration_tolerance=CAL_TOL, calibration_new_candidates_per_level=CAL_LIMIT,
          final_match_tolerance=MATCH_TOL, clear_drop_points=CLEAR_DROP,
          clear_drop_uses_confidence_interval=False,inherited_initial_stage=inherited,
          plan=dict(initial=95,lower=85,upper=98,maximum="mandatory only",refinement_limit=REFINE_LIMIT,
                    refinement_width_points=REFINE_WIDTH),score_interval=dict(draws=10000,seed=42,stratified=True)))


def verify_prior():
    p = read(PRIOR/"protocol.json")
    end = read(PRIOR/"final_complete.json")
    r = PRIOR/"final_review"
    assert end["protocol_sha256"] == sha(PRIOR/"protocol.json")
    assert end["review_sha256"] == sha(r/"final_complete.json")
    assert read(r/"final_complete.json")["summary_sha256"] == sha(r/"summary.json")
    assert sha(ROOT/p["data"]/"receipt.json") == p["input_receipt_sha256"]
    return p


def qualify(root, h, a, data):
    q = root/"qualification"
    q.mkdir()
    archived = base.STUDY/"qualification/attempt003"
    dev = {(r["audit"]["arm"],r["audit"]["id"]):r["audit"] for r in rows(archived/"records.jsonl")}
    choices = {"niah_single_1","cwe","qa_1"}
    checks = []
    for row in base.inputs(data,"development"):
        if row["task"] not in choices:
            continue
        for arm, parameter, previous in ((rt.ALL,0.,rt.ALL),(MASS,70.,rt.MASS),(BLASST,7.,BLASST)):
            a.arm, a.parameter = arm, parameter
            now,_ = base.request(h,a,row,"quality")
            other = dev[previous,row["id"]]
            base.replay(now,other)
            for k in ("eligible_tiles","kept_tiles","refresh_layer_calls","held_layer_calls"):
                assert now["counts"][k] == other["counts"][k], (arm,row["id"],k)
            checks.append(dict(arm=arm,parameter=parameter,task=row["task"],replay=True))
        for arm, parameter in ((MASS,98.),(MASS,100.),(BLASST,9.),(BLASST,1000000.)):
            a.arm, a.parameter = arm, parameter
            a.check_support = arm==BLASST
            now,_ = base.request(h,a,row,"quality")
            assert not now["counts"].get("different_reference_support_tiles",0)
            if parameter in (100.,1000000.):
                assert now["counts"]["kept_tiles"]==now["counts"]["denoise_layer_calls"]*16
            checks.append(dict(arm=arm,parameter=parameter,task=row["task"],
                               physical=base.pooled([now["counts"]])))
    a.check_support = False
    write(q/"final_complete.json",dict(status="qualified",checks=checks,protocol_sha256=sha(root/"protocol.json"),
          prior_development_sha256=sha(archived/"records.jsonl")))
    print("qualification complete",len(checks),flush=True)


def panel(root, end, h, a, data, arm, parameter):
    out = end/arm
    out.mkdir()
    protocol_sha = sha(root/"protocol.json")
    write(out/"config.json",dict(arm=arm,parameter=parameter,protocol_sha256=protocol_sha))
    a.arm, a.parameter = arm, parameter
    finished = []
    for number in range(2):
        leaf = out/f"shard{number+1:03}"
        private = leaf/"private"
        private.mkdir(parents=True)
        for row in base.shard(data,number):
            result, raw = base.request(h,a,row,"quality")
            append(leaf/"audit.jsonl",result)
            append(private/"generations.jsonl",raw)
        write(leaf/"final_complete.json",dict(n=65, records_sha256=sha(leaf/"audit.jsonl"),
              predictions_sha256=sha(private/"generations.jsonl")))
        finished.append(sha(leaf/"final_complete.json"))
        print(end.name,arm,"shard",number+1,"complete",flush=True)
    write(out/"final_complete.json",dict(status="complete",n=130,shards=finished,protocol_sha256=protocol_sha))
    return out


def load_panel(path, prior=False):
    audit, raw = {}, {}
    series = read(path/"final_complete.json") if not prior else None
    for n in range(2):
        leaf = path / f"shard{n+1:03}"
        if prior:
            leaf /= "attempt001"
        record_file, private_file = leaf/"audit.jsonl",leaf/"private/generations.jsonl"
        mark = read(leaf/"final_complete.json")
        assert mark["n"] == 65
        if series:
            assert series["status"] == "complete" and series["n"] == 130
            assert series["shards"][n] == sha(leaf/"final_complete.json")
        assert sha(record_file) == mark["audit_sha256" if prior else "records_sha256"]
        assert sha(private_file) == mark["raw_sha256" if prior else "predictions_sha256"]
        for target,file in ((audit,record_file),(raw,private_file)):
            saved = rows(file)
            assert len(saved)==65
            for row in saved:
                assert row["id"] not in target
                target[row["id"]] = row
    assert len(audit)==len(raw)==130 and audit.keys()==raw.keys()
    return audit,raw


class Scorer:
    def __init__(self,data):
        prepared = base.inputs(data,"final")
        self.selected = sorted(prepared,key=lambda r:(r["task"],r["id"]))
        self.archive = {r["id"]:r for r in cohort("final")}
        self.tokenizer = Tokenizer.from_file(str(rt.MODEL/"tokenizer.json"))
        self.metrics = runpy.run_path(str(RULER/METRICS))["TASKS"]
        rng = np.random.default_rng(42)
        self.reps = (rng.integers(0,10,size=(10000,13,10)) + 10*np.arange(13)[None,:,None]).reshape(10000,130)

    def score(self, arm, records, raw):
        tasks = defaultdict(list)
        credits, count, calls, canvases, length = [], [], [], [], []
        eos, cap_hits, loop_caps = 0, 0, 0
        assert {r["id"] for r in self.selected} == records.keys() == raw.keys()
        for row in self.selected:
            key = row["id"]
            source,a,g = self.archive[key],records[key],raw[key]
            assert a["arm"]==arm and a["input_sha256"]==row["input_sha256"] and a["seed"]==42
            assert a["task"]==source["task"] and a["prompt_tokens"]==len(row["ids"])
            assert a["T"]==len(g["tokens"])<=a["budget"]==source["generation_budget"]
            assert a["output_sha256"]==g["output_sha256"]==digest(json.dumps(g["tokens"]).encode())
            text = processed(self.tokenizer.decode(g["tokens"],skip_special_tokens=True))
            kind, answers = source["task_base"], source["outputs"]
            s = item_credit(kind,text,answers)
            assert s == item_credit(kind,processed(g["prediction"]),answers)
            assert abs(self.metrics[kind]["metric_fn"]([text],[answers])-s)<.005001
            c = a["counts"]
            n = c["denoising_forwards"]
            assert n==sum(a["block_calls"]) and c["canvases"]==len(a["block_calls"])
            assert c["denoise_layer_calls"]==20*n and c["eligible_tiles"]>=c["kept_tiles"]>=16*20*n
            assert c.get("fallback_head_units",0)==0
            if arm not in (rt.DENSE,rt.FA4):
                assert c["refresh_layer_calls"]+c["held_layer_calls"]==20*n
                assert c["refresh_kept_tiles"]+c["held_kept_tiles"]==c["kept_tiles"]
                assert c["refresh_eligible_tiles"]+c["held_eligible_tiles"]==c["eligible_tiles"]
            credits.append(s)
            tasks[source["task"]].append((kind,text,answers))
            count.append(c)
            calls.append(n)
            canvases.append(c["canvases"])
            length.append(a["T"])
            eos += a["eos"]
            cap_hits += not a["eos"] and a["T"]==a["budget"]
            loop_caps += sum(b>=1000 for b in a["block_calls"])
        official = {}
        for key, batch in tasks.items():
            kinds,texts,answers = zip(*batch)
            official[key] = self.metrics[kinds[0]]["metric_fn"](texts,answers)
        physical = base.pooled(count)
        e,k = (physical[name] for name in ("eligible_tiles","kept_tiles"))
        overall = e + sum(c.get("prefill_eligible_tiles",0)+c.get("commit_eligible_tiles",0) for c in count)
        return dict(n=130,score=mean(official.values()),tasks=official,physical=physical,
                    overall_sparsity=(e-k)/overall,mean_n=mean(calls),mean_c=mean(canvases),
                    pooled_n_per_c=sum(calls)/sum(canvases),mean_t=mean(length), eoses=eos,
                    output_caps=cap_hits, safety_cap_canvases=loop_caps), np.asarray(credits)

    def compare(self, current, reference):
        delta = current[1] - reference[1]
        a,b = current[0]["tasks"],reference[0]["tasks"]
        # Official task scores have two decimals. Compare in exact units
        # so a difference of exactly five points passes the cutoff.
        points = sum(round(a[k]*100)-round(b[k]*100) for k in a)/(100*len(a))
        interval = np.percentile(delta[self.reps].mean(1),[2.5,97.5]).tolist()
        return dict(points=points, ci95=interval,
                    losses=int((delta<0).sum()),gains=int((delta>0).sum()),
                    clear_drop=bool(points<=-CLEAR_DROP))


def candidate(known, target):
    ordered = sorted(known,key=lambda r:r["parameter"])
    brackets = [(a,b) for a,b in zip(ordered,ordered[1:]) if a["sparsity"]<target<b["sparsity"]
                and b["parameter"]<1000000.]
    if brackets:
        a,b = min(brackets,key=lambda pair:pair[1]["parameter"]-pair[0]["parameter"])
        fraction = (target-a["sparsity"])/(b["sparsity"]-a["sparsity"])
        fraction = max(.20,min(.80,fraction))
        return round(a["parameter"]+fraction*(b["parameter"]-a["parameter"]),6)
    closest = min(known,key=lambda row: abs(row["sparsity"]-target))
    return closest["parameter"] + (1. if closest["sparsity"]<target else -1.)


def calibrate(root,h,a,data,seen,mandatory=False):
    path = root/"calibration"
    path.mkdir()
    reference = read(root/"reference_work.json")
    target = reference["sparsity"]
    trials = []
    for _ in range(CAL_LIMIT):
        if mandatory:
            parameter = 1000000.
        elif any(abs(v["sparsity"]-target)<=CAL_TOL for v in seen.values()):
            break
        else:
            parameter = candidate(list(seen.values()),target)
        if parameter in seen:
            break
        a.arm,a.parameter = BLASST,parameter
        samples = []
        for item in base.inputs(data,"calibration"):
            record,_ = base.request(h,a,item,"calibration")
            p = {"id":item["id"],"parameter":parameter,**{
                k:record["counts"][k] for k in ("eligible_tiles","kept_tiles")}}
            append(path/"counts.jsonl",p)
            samples.append(p)
        trial = dict(parameter=parameter,origin=root.name,**base.pooled(samples))
        seen[parameter] = trial
        trials.append(trial)
        append(path/"trials.jsonl",trial)
        print(root.name,"calibration",parameter,round(100*trial["sparsity"],3),flush=True)
        if mandatory:
            break
    best = seen[1000000.] if mandatory else min(seen.values(),key=lambda v:abs(v["sparsity"]-target))
    write(path/"selected.json",dict(**best,target=target,accuracy_used=False,
          reference_sha256=sha(root/"reference_work.json"),new_candidates=len(trials),
          counts_sha256=sha(path/"counts.jsonl") if trials else None))
    return best


def inherit_stage(out, statement, seen):
    source = ROOT/statement["stage"]
    end = source/"final_complete.json"
    assert sha(end)==statement["stage_sha256"] and read(end)["status"]=="complete"
    assert sha(source.parent/"protocol.json")==statement["old_protocol_sha256"]
    proof = read(end)
    for name,marker in ((MASS,"mass_receipt_sha256"),(BLASST,"blasst_receipt_sha256"),
                        ("calibration","calibration_sha256"),("reference_work.json","reference_sha256")):
        obj = source/name
        check = obj/"selected.json" if name=="calibration" else obj/"final_complete.json" if obj.is_dir() else obj
        assert sha(check)==proof[marker]
        (out/name).symlink_to(obj,target_is_directory=obj.is_dir())
    for name in (MASS,BLASST):
        assert read(out/name/"config.json")["protocol_sha256"]==statement["old_protocol_sha256"]
    trial_file = out/"calibration/trials.jsonl"
    if trial_file.exists():
        for trial in rows(trial_file):
            assert trial["parameter"] not in seen
            seen[trial["parameter"]] = trial
    return read(out/"calibration/selected.json")


def search_target(results):
    if 95 not in results:
        return 95.
    if results[95]["joint_drop"] and 85 not in results:
        return 85.
    if not results[95]["joint_drop"] and 98 not in results:
        return 98.
    if 98 in results and not results[98]["joint_drop"] and 100 not in results:
        return 100.
    passing = [target for target,r in results.items() if r["joint_drop"]]
    if not passing:
        return None
    upper = min(passing)
    lower = max([70.] + [target for target in results if target<upper and not results[target]["joint_drop"]])
    if upper-lower<=REFINE_WIDTH or sum(t not in (85,95,98,100) for t in results)>=REFINE_LIMIT:
        return None
    return round((upper+lower)/2,3)


def write_report(root, references, results):
    fig = ["# LLaDA2.2-mini RULER4K baseline sparsity sweep","",
           "130 prompts at seed 42, with exact mass ranking and BLASST-CTI. "
           "The shared accuracy reference is the previous all-kept run on the same sparse FA4 path. "
           "Scores use the official equal-task RULER macro. Clear loss requires at least 5.0 points down for both methods. "
           "Intervals are pointwise and the search reuses the same prompts. This is exploratory.","",
           "| Historical reference | RULER / 100 | Denoising sparsity |","|---|---:|---:|"]
    for name,v in references.items():
        fig.append(f"| {name} | {v['score']:.2f} | {v['physical']['sparsity']:.2%} |")
    fig += ["","| Nominal target | Method | Actual sparsity | Overall sparsity | Score | Δ vs all-kept [95% CI] | Δ vs own 70% setting | Joint drop at matched rate |",
            "|---:|---|---:|---:|---:|---:|---:|---|"]
    for target,result in sorted(results.items()):
        for arm,label in ((MASS,"Mass ranking"),(BLASST,"BLASST-CTI")):
            x = result[arm]
            c = x["comparisons"]["all-kept FA4"]
            lo,hi = c["ci95"]
            fig.append(f"| {target:g}% | {label} | {x['physical']['sparsity']:.2%} | {x['overall_sparsity']:.2%} "
                       f"| {x['score']:.2f} | {c['points']:+.2f} [{lo:+.2f}, {hi:+.2f}] | "
                       f"{x['comparisons']['own 70% setting']['points']:+.2f} | {'yes' if result['joint_drop'] else 'no'} |")
    fig += ["","Nominal 100% retains the mandatory tile. Joint points require no more than a 1.0-point gap in measured sparsity. "
            "Each arm’s task scores, observed work counts, paired differences and trajectory statistics are in the summary JSON."]
    with (root/"summary.md").open("x") as f:
        f.write("\n".join(fig)+"\n")


def execute(root):
    p = read(root/"protocol.json")
    assert p["sources"]==source_paths() and p["environment"]==base.identity()
    assert p["prior_report_sha256"]==sha(PRIOR/"final_review/summary.json")
    assert p["lease_sha256"]==sha(LEASE/"lease.json")
    base.LEASE = LEASE
    data = ROOT/p["data"]
    h,a = base.worker(root)
    configure(a)
    qualify(root,h,a,data)
    scorer = Scorer(data)
    reference_arms = {"all-kept FA4":rt.ALL,"dense Flash SDPA":rt.DENSE,"mass 70%":rt.MASS,"BLASST 70%":BLASST}
    refs = {label:scorer.score(arm,*load_panel(PRIOR/"panels"/arm,prior=True)) for label,arm in reference_arms.items()}
    old_summary = read(PRIOR/"final_review/summary.json")["arms"]
    assert all(refs[k][0]["score"]==old_summary[arm]["official_score"] for k,arm in reference_arms.items())
    prior = PRIOR/"calibration"/BLASST
    old_receipt = read(prior/"selected.json")
    assert sha(prior/"trials.jsonl")==old_receipt["trials_sha256"]
    seen = {r["parameter"]:dict(**r,origin="prior_70pct_counts") for r in rows(prior/"trials.jsonl")}
    results = {}
    while (target := search_target(results)) is not None:
        out = root/f"target_{target:07.3f}".replace(".","p")
        out.mkdir()
        adopted = p["inherited_initial_stage"] if target==95 else None
        if adopted:
            selected = inherit_stage(out,adopted,seen)
            mass,blasst = out/MASS,out/BLASST
        else:
            mass = panel(root,out,h,a,data,MASS,target)
        mass_records,mass_raw = load_panel(mass)
        pcounts = base.pooled([r["counts"] for r in mass_records.values()])
        reference = dict(**pcounts,n=130,mass_completion_sha256=sha(mass/"final_complete.json"))
        if adopted:
            assert read(out/"reference_work.json")==reference
        else:
            write(out/"reference_work.json",reference)
            selected = calibrate(out,h,a,data,seen,mandatory=target==100.)
            blasst = panel(root,out,h,a,data,BLASST,selected["parameter"])
        current = {MASS:scorer.score(MASS,mass_records,mass_raw),BLASST:scorer.score(BLASST,*load_panel(blasst))}
        contrasts = {}
        for arm, prior_name in ((MASS,"mass 70%"),(BLASST,"BLASST 70%")):
            x = current[arm]
            contrasts[arm] = dict(**x[0],comparisons={label:scorer.compare(x,refs[r]) for label,r in
                (("all-kept FA4","all-kept FA4"),("dense Flash SDPA","dense Flash SDPA"),("own 70% setting",prior_name))})
        gap = abs(contrasts[MASS]["physical"]["sparsity"]-contrasts[BLASST]["physical"]["sparsity"])
        has_drop = all(v["comparisons"]["all-kept FA4"]["clear_drop"] for v in contrasts.values())
        result = dict(**contrasts,target=target,measured_gap=gap, both_drop=has_drop,
                      joint_drop=has_drop and gap<=MATCH_TOL,calibration=selected)
        results[target] = result
        write(out/"summary.json",result)
        write(out/"final_complete.json",dict(status="complete",summary_sha256=sha(out/"summary.json"),
              mass_receipt_sha256=sha(mass/"final_complete.json"),blasst_receipt_sha256=sha(blasst/"final_complete.json"),
              reference_sha256=sha(out/"reference_work.json"),calibration_sha256=sha(out/"calibration/selected.json")))
        print("target complete",target,"scores",*[v["score"] for v in contrasts.values()],
              "sparsities",*[v["physical"]["sparsity"] for v in contrasts.values()],"joint",result["joint_drop"],flush=True)
    references = {k:v[0] for k,v in refs.items()}
    joint = [t for t,v in results.items() if v["joint_drop"]]
    first = min(joint) if joint else None
    lower = max([70.] + [t for t in results if t<first and not results[t]["joint_drop"]]) if first else None
    write(root/"summary.json",dict(references=references,targets=results,lowest_tested_joint_target=first,
          lower_nominal_bracket=lower,primary_requests=260*len(results),n=130,
          protocol_sha256=sha(root/"protocol.json")))
    write_report(root,references,results)
    write(root/"final_complete.json",dict(status="complete",protocol_sha256=sha(root/"protocol.json"),
          summary_sha256=sha(root/"summary.json"),report_sha256=sha(root/"summary.md"),requests=260*len(results)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","execute"))
    parser.add_argument("out",type=Path)
    parser.add_argument("--inherit-first",type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    if args.action=="freeze":
        freeze(args.out.resolve(), args.inherit_first.resolve() if args.inherit_first else None)
    else:
        execute(args.out.resolve())
