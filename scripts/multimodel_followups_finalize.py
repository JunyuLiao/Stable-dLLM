"""Aggregate immutable follow-up panels with approved fresh TraDo AIME controls."""
from __future__ import annotations
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import multimodel_followups as c,multimodel_followups_report as report
from scripts import multimodel_followups_audit as audit
from scripts import multimodel_followups_trado_aime_controls as fresh


def records(control_root,arm):
    return [r for p in (control_root/'controls/attempt001/runs'/arm).glob('shard*/attempt001/records.jsonl') for r in c.rows(p)]


def prepare(root,independent,control):
    assert not root.exists();root.mkdir(parents=True)
    assert c.read(independent/'independent_cgate_complete.json')['status']=='independent_cells_complete'
    assert c.read(control/'generation_complete.json')['status']=='complete'
    for name in ('protocol.json','model_verification.json','historical_readonly_inventory.json',
                 'cpu_test_receipt.json','scorer_identity.json','pre_generation_identity_audit.json'):
        (root/name).write_bytes((independent/name).read_bytes())
    private=root/'private';private.mkdir()
    for name in ('models','source','compat','data'):
        (private/name).symlink_to((independent/'private'/name).resolve(),target_is_directory=True)
    origins={};protected={}
    for variant,model,suite in c.ORDER:
        source=control if (model,suite)==('trado','aime26') else independent
        candidates=list((source/'panels'/variant/model/suite).glob('attempt*/generation_complete.json'))
        assert len(candidates)==1,(variant,model,suite,'unique complete source')
        leaf=candidates[0].parent.resolve();target=root/'panels'/variant/model/suite/'attempt001'
        target.parent.mkdir(parents=True);target.symlink_to(leaf,target_is_directory=True)
        key='/'.join((variant,model,suite));origins[key]=str(leaf.relative_to(ROOT))
        for p in leaf.rglob('*'):
            if p.is_file() and not any(x in p.parts for x in ('private','cache')) and p.suffix not in ('.log','.pid'):
                protected[str(p.relative_to(ROOT))]=c.sha(p)
    c.write(root/'aggregation_binding.json',{'status':'frozen','source_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'finalizer_sha256':c.sha(Path(__file__)),'reporter_sha256':c.sha(Path(report.__file__)),
        'audit_sha256':c.sha(Path(audit.__file__)),'original_protocol_sha256':c.sha(root/'protocol.json'),
        'independent_root':str(independent.relative_to(ROOT)),'fresh_control_root':str(control.relative_to(ROOT)),
        'fresh_control_amendment_sha256':c.sha(control/'execution_amendment001.json'),'origins':origins,
        'requests':3261,'new_control_requests':180,'historical_trado_aime_separate':True})
    c.write(root/'completed_followup_inventory.json',protected)
    c.verify(root)


def score_controls(root,control):
    fresh.verify(control);marker=c.read(control/'controls/attempt001/generation_complete.json');assert marker['requests']==180
    data=c.read(root/'private/data/trado/aime26.json');byid={r['id']:r for r in data}
    expected={(r['id'],s) for r in data for s in r['seeds']};numeric,numeric_source=report.op.aime_numeric_score()
    scored={};shards=[]
    for arm in ('dense_native','allkept_fa4'):
        rs=[]
        for shard in range(1,9):
            dest=control/'controls/attempt001/runs'/arm/f'shard{shard:03}/attempt001'
            cfg=c.read(dest/'config.json');receipt=c.read(dest/'receipt.json')
            assert c.read(dest/'final_complete.json')['status']=='complete'
            assert receipt['records_sha256']==c.sha(dest/'records.jsonl') and receipt['config_sha256']==c.sha(dest/'config.json')
            assert cfg['manifest_sha256']==c.sha(root/'private/data/trado/aime26.json')
            assert cfg['execution_amendment_sha256']==c.sha(control/'execution_amendment001.json')
            public=c.rows(dest/'records.jsonl');private=c.rows(dest/'private/generation.private.jsonl')
            assert len(public)==len(private)==cfg['requests']==receipt['requests']
            for r,pr in zip(public,private):
                for key in ('id','seed','counts','output_sha256','output_tokens','prompt_sha256','prompt_tokens','generation_cap','finished'):assert r[key]==pr[key]
                assert hashlib.sha256(json.dumps(pr['tokens']).encode()).hexdigest()==r['output_sha256']
                row=byid[r['id']];assert hashlib.sha256(row['prompt'].encode()).hexdigest()==r['prompt_sha256']
                assert r['generation_cap']==2000 and r['counts']['kept_tiles']==r['counts']['eligible_tiles']
                rs.append(dict(r,quality=float(numeric(report.final_text(pr['text']),row['gold'])['correct'])))
            shards.append({'arm':arm,'shard':shard,'receipt_sha256':c.sha(dest/'receipt.json'),'gpu_uuid':cfg['gpu_uuid']})
        assert len(rs)==90 and {(r['id'],r['seed']) for r in rs}==expected
        scored[arm]=rs
    c.write(root/'fresh_controls_summary.json',{arm:report.summarize(rs) for arm,rs in scored.items()})
    with (root/'fresh_controls_scored_records.jsonl').open('x') as f:
        for rs in scored.values():
            for r in rs:f.write(json.dumps(r)+'\n')
    c.write(root/'fresh_controls_audit.json',{'status':'pass','requests':180,'shards':shards,
        'control_receipt':c.read(control/'controls/attempt001/qualification/control_receipt.json'),
        'native_runtime_and_model_match':True,'prompt_seed_cap_scorer_match':True,'aime_scorer':numeric_source,
        'historical_AIME_replay_failed_disclosed':True,'scored_records_sha256':c.sha(root/'fresh_controls_scored_records.jsonl')})
    return scored


def run(root):
    binding=c.read(root/'aggregation_binding.json');assert binding['finalizer_sha256']==c.sha(Path(__file__))
    control=ROOT/binding['fresh_control_root'];scored=score_controls(root,control)
    old_baselines=report.baselines
    def baselines(model,suite):
        if (model,suite)==('trado','aime26'):return scored
        return old_baselines(model,suite)
    report.baselines=baselines
    report.main(root)
    # The strict original audit reconstructs all count-calibrations and layer
    # work for the18variant cells; fresh controls have their own shard audit.
    audit.audit(root)
    complete=c.read(root/'final_complete.json');analysis=root/complete['analysis']
    comparison=c.read(analysis/'comparison.json')
    historical={arm:report.summarize(rs) for arm,rs in old_baselines('trado','aime26').items()}
    c.write(root/'historical_trado_aime_references.json',{'scope':'historical exploratory references; failed exact all-kept AIME replay',
        'not_exact_trajectory_matched':True,'methods':historical})
    lines=['# Follow-up evaluation: complete results','',
        '18variant panels/3261requests plus180fresh TraDo AIME dense controls. Previously examined exploratory cohorts.','',
        '| Model | Benchmark | Method | Official accuracy | Full credit | N | C | T | N/request | C/request | N/C | T/request | Sparsity | EOS / output cap |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    labels={'dense_native':'Native dense','allkept_fa4':'All-kept FA4','mass_topk_reuse_r4':'V31','mass_topk_k512_reuse_r4':'V31 K512',
        'value_v3a_singleton_reuse_r4':'V3a','value_v3a_singleton_k512_reuse_r4':'V3a K512',
        'value_v2_current_tile_init_gaussian32_reuse_r4':'V2-CTI',**{arm:name for name,arm in c.ARMS.items()}}
    for key,arms in comparison.items():
        model,suite=key.split('/')
        for arm,x in arms.items():
            name=labels.get(arm,arm)+(' (fresh)' if (model,suite)==('trado','aime26') and arm in scored else '')
            lines.append(f"| {model} | {suite} | {name} | {100*x['accuracy']:.2f}% | {x['full_credit']}/{x['requests']} | {x['N']} | {x['C']} | {x['T']} | {x['N_per_request']:.2f} | {x['C_per_request']:.2f} | {x['N_per_C']:.3f} | {x['mean_output_tokens']:.1f} | {100*x['consumer_sparsity']:.3f}% | {x['finished']} / {x['caps']} |")
    lines+=['','TraDo AIME uses the fresh controls above because old all-kept AIME could not be replayed. The old dense/all-kept/V31/V3a/V2-CTI/BLASST references remain in historical_trado_aime_references.json, separately labeled; no exact trajectory-matched or paired claim against those old AIME arms. Other baseline joins retain original prompt/seed/cap/model/scorer/runtime identities.','',
        'Complete per-cell calibration, thresholds, lambda ranges, discovery QK/projection work, GPU accounting, HumanEval parsing/syntax/substantive functions, native safety caps, and paired question-cluster intervals are in analysis001/summary.json, comparison.json and paired.json. AIME seeds cluster by problem. Target misses are retained and marked; they are not matched-sparsity claims.','',
        'Setup: AIME30x3seeds42/43/44;HumanEval164seed42;RULER130balanced10/task seed42 at128K LLaDA/32K TraDo;LongBench official395Short+Medium LLaDA/180Short TraDo seed42cap128,existing middle truncation. Original native sampler settings/output caps, all denoising layers,Q128/KV64,full-D128 FA4,dense prefill/commit,four-call reuse,no cross-canvas carry. See original frozen spec and approved TraDo AIME amendment.','',
        'BLASST-CTI seeds mandatory current tiles then scans oldest-to-newest; it is an order-dependent variant of original BLASST. C-gated V2-CTI preserves native first-call weight4 and fixed beta3,tau2.5,gamma.65, with exact native transfer/confidence observation and structural reset. No sampler,EOS or stopping alteration.','',
        'Source/scorer/shard/private-hash/CPU-CUDA/operator/replay/calibration/privacy/fairness and historical-integrity audits pass. GPU seconds are instrumented accounting, not clean latency. No speedup or noninferiority claim. Stopped DiffusionGemma and all failed attempts remain preserved.','']
    (root/'README.md').write_text('\n'.join(lines))
    for path,digest in c.read(root/'completed_followup_inventory.json').items():assert c.sha(ROOT/path)==digest,('followup evidence drift',path)
    for path,digest in c.read(root/'historical_readonly_inventory.json').items():assert c.sha(ROOT/path)==digest,('historical drift',path)
    c.write(root/'final_publication_audit.json',{'status':'pass','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'variant_panels':18,'variant_requests':3261,'fresh_control_requests':180,'new_requests_total':3441,
        'aggregation_binding_sha256':c.sha(root/'aggregation_binding.json'),'canonical_receipt_sha256':c.sha(analysis/'receipt.json'),
        'publication_audit_sha256':c.sha(root/'publication_audit.json'),'fresh_controls_audit_sha256':c.sha(root/'fresh_controls_audit.json'),
        'report_sha256':c.sha(root/'README.md'),'protected_completed_followup_files_unchanged':True,
        'protected_historical_files_unchanged':True,'historical_trado_aime_separate':True})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run']);p.add_argument('root',type=Path)
    p.add_argument('--independent',type=Path);p.add_argument('--control',type=Path);a=p.parse_args();root=a.root.resolve()
    if a.mode=='prepare':prepare(root,a.independent.resolve(),a.control.resolve())
    else:run(root)
