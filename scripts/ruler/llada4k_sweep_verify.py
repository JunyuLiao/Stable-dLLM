"""Recompute a finished sweep's quotas, calibration choices and accuracy joins."""
import argparse
from collections import defaultdict
from pathlib import Path

from scripts.ruler import llada4k_sweep as sweep
from scripts.ruler import llada4k as base
from scripts.ruler import llada4k_runtime as rt
from scripts.longbench_multimodel import read, rows, sha, write


def audit_quotas(audit, arm, nominal):
    for row in audit.values():
        c = row["counts"]
        kept = eligible = pairs = 0
        first = row["prompt_tokens"]//32
        for i, n in enumerate(row["block_calls"]):
            length = (1+first+i)*32
            tiles = (length+63)//64
            opportunities = 16*20*n
            eligible += opportunities*tiles
            pairs += opportunities*32*length
            kept += opportunities*sweep.quota(tiles,nominal)
        assert c["eligible_tiles"]==eligible and c["eligible_pairs"]==pairs, row["id"]
        if arm == sweep.MASS or nominal == 100:
            assert c["kept_tiles"]==kept, row["id"]


def audit_calibration(stage, binding, known, cal_ids, target):
    leaf = stage/"calibration"
    path = leaf/"selected.json"
    selected = read(path)
    assert selected["reference_sha256"]==sha(stage/"reference_work.json")
    ref = read(stage/"reference_work.json")
    assert selected["target"]==ref["sparsity"]
    assert not selected["accuracy_used"]
    if not selected["new_candidates"]:
        assert selected["counts_sha256"] is None
    else:
        file = leaf/"counts.jsonl"
        assert selected["counts_sha256"]==sha(file)
        counts = defaultdict(list)
        for r in rows(file):
            assert set(r)=={"id","parameter","eligible_tiles","kept_tiles"}
            counts[r["parameter"]].append(r)
        trials = rows(leaf/"trials.jsonl")
        assert len(counts)==len(trials)==selected["new_candidates"]<=binding["calibration_new_candidates_per_level"]
        for trial in trials:
            rate = trial["parameter"]
            assert rate not in known
            if target==100:
                assert rate==1000000.
            else:
                assert min(abs(t["sparsity"]-ref["sparsity"]) for t in known.values())>binding["calibration_tolerance"]
                assert rate==sweep.candidate(list(known.values()),ref["sparsity"])
            raw = counts[rate]
            assert len(raw)==26 and {r["id"] for r in raw}==cal_ids
            assert all(0<=r["kept_tiles"]<=r["eligible_tiles"] for r in raw)
            assert all(trial[k]==v for k,v in base.pooled(raw).items())
            known[rate] = trial
    best = known[1000000.] if target==100 else min(known.values(),key=lambda r:abs(r["sparsity"]-ref["sparsity"]))
    assert all(selected[k]==v for k,v in best.items())
    return selected


def verify(root,out):
    binding = read(root/"protocol.json")
    end = read(root/"final_complete.json")
    assert end["status"]=="complete" and end["protocol_sha256"]==sha(root/"protocol.json")
    assert end["summary_sha256"]==sha(root/"summary.json") and end["report_sha256"]==sha(root/"summary.md")
    assert binding["sources"]==sweep.source_paths()
    assert binding["clear_drop_points"]==5 and binding["clear_drop_uses_confidence_interval"] is False
    prior = sweep.verify_prior()
    assert binding["prior_protocol_sha256"]==sha(sweep.PRIOR/"protocol.json")
    assert binding["prior_report_sha256"]==sha(sweep.PRIOR/"final_review/summary.json")
    assert binding["input_receipt_sha256"]==prior["input_receipt_sha256"]
    qualification = read(root/"qualification/final_complete.json")
    assert qualification["status"]=="qualified" and len(qualification["checks"])==21
    assert qualification["protocol_sha256"]==end["protocol_sha256"]
    data = sweep.ROOT/binding["data"]
    scorer = sweep.Scorer(data)
    cal_ids = {r["id"] for r in base.inputs(data,"calibration")}
    assert len(cal_ids)==26 and not cal_ids.intersection(scorer.archive)
    refs = {label:scorer.score(arm,*sweep.load_panel(sweep.PRIOR/"panels"/arm,prior=True)) for label,arm in
            (("all-kept FA4",rt.ALL),("dense Flash SDPA",rt.DENSE),("mass 70%",rt.MASS),("BLASST 70%",rt.BLASST))}
    reference_trials = sweep.PRIOR/"calibration"/rt.BLASST/"trials.jsonl"
    assert sha(reference_trials)==read(reference_trials.with_name("selected.json"))["trials_sha256"]
    known = {r["parameter"]:dict(**r,origin="prior_70pct_counts") for r in rows(reference_trials)}
    saved = read(root/"summary.json")
    assert saved["references"]=={k:v[0] for k,v in refs.items()}
    reconstructed, targets = {}, {}
    for target_key,result in saved["targets"].items():
        target = float(target_key)
        assert sweep.search_target(reconstructed)==target
        stage = root/f"target_{target:07.3f}".replace(".","p")
        adopted = binding["inherited_initial_stage"] if target==95 else None
        if adopted:
            original = sweep.ROOT/adopted["stage"]
            assert sha(original/"final_complete.json")==adopted["stage_sha256"]
            assert sha(original.parent/"protocol.json")==adopted["old_protocol_sha256"]
        proof = read(stage/"final_complete.json")
        assert proof["status"]=="complete" and sha(stage/"summary.json")==proof["summary_sha256"]
        assert read(stage/"summary.json")==result
        selected = audit_calibration(stage,binding,known,cal_ids,target)
        assert proof["calibration_sha256"]==sha(stage/"calibration/selected.json")
        assert result["calibration"]=={k:selected[k] for k in result["calibration"]}
        for arm,parameter,ground,marker in ((sweep.MASS,target,"mass 70%","mass"),
                (rt.BLASST,selected["parameter"],"BLASST 70%","blasst")):
            loc=stage/arm
            assert sha(loc/"final_complete.json")==proof[f"{marker}_receipt_sha256"]
            protocol_sha = adopted["old_protocol_sha256"] if adopted else end["protocol_sha256"]
            assert read(loc/"config.json")==dict(arm=arm,parameter=parameter,protocol_sha256=protocol_sha)
            audit,raw=sweep.load_panel(loc)
            audit_quotas(audit,arm,target)
            scored=scorer.score(arm,audit,raw)
            entry=result[arm]
            assert all(entry[k]==v for k,v in scored[0].items())
            for key,ref in (("all-kept FA4","all-kept FA4"),("dense Flash SDPA","dense Flash SDPA"),("own 70% setting",ground)):
                assert entry["comparisons"][key]==scorer.compare(scored,refs[ref])
        ref = read(stage/"reference_work.json")
        assert {k:ref[k] for k in ("eligible_tiles","kept_tiles","sparsity")}==result[sweep.MASS]["physical"]
        assert sha(stage/"reference_work.json")==proof["reference_sha256"]
        assert ref["mass_completion_sha256"]==proof["mass_receipt_sha256"]
        diff = abs(result[sweep.MASS]["physical"]["sparsity"]-result[rt.BLASST]["physical"]["sparsity"])
        both = all(result[arm]["comparisons"]["all-kept FA4"]["clear_drop"] for arm in (sweep.MASS,rt.BLASST))
        assert diff==result["measured_gap"] and both==result["both_drop"]
        assert (both and diff<=binding["final_match_tolerance"])==result["joint_drop"]
        reconstructed[target] = result
        targets[target_key] = sha(stage/"final_complete.json")
    assert sweep.search_target(reconstructed) is None
    passing = [k for k,v in reconstructed.items() if v["joint_drop"]]
    assert (min(passing) if passing else None)==saved["lowest_tested_joint_target"]
    assert saved["primary_requests"]==end["requests"]==260*len(targets)
    write(out,dict(status="verified",requests=end["requests"],target_markers=targets,
          protocol_sha256=end["protocol_sha256"],completion_sha256=sha(root/"final_complete.json")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    verify(args.run,args.out)
