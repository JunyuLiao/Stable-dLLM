"""Official canonical-ID scoring, complete-cohort coverage, and reference work."""
import argparse
import ast
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.dg_longbench_qualify import sha,write
from scripts.dg_longbench_panel import STAGE_A,STAGE_B


def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(l) for l in p.read_text().splitlines()]


def collect(root,arm,phase):
    protocol=read(root/'protocol.json');manifest=read(root/protocol['inputs']/'manifest.json')
    expected={r['id'] for r in manifest};result={};leaves=[]
    for shard in range(protocol['shards']):
        leaf=root/'panels'/arm/phase/f'shard{shard+1:03}'/'attempt001'
        marker=read(leaf/'final_complete.json');assert marker['status']=='complete'
        assert sha(leaf/'records.jsonl')==marker['records_sha256']
        leaves.append(leaf)
        for r in rows(leaf/'records.jsonl'):
            assert r['id'] in expected and r['id'] not in result
            assert r['arm']==arm and r['seed']==42 and r['protocol_sha256']==sha(root/'protocol.json')
            assert r['captures_inside']==0
            if phase=='clean':assert r['compiles_inside']==0
            result[r['id']]=r
    assert set(result)==expected and len(result)==503
    return manifest,result,leaves


def official_extract():
    source=ROOT/'reference/LongBench/pred.py'
    fn=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='extract_answer')
    ns={'re':re};exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),str(source),'exec'),ns)
    return ns['extract_answer']


def score(root,arm,out):
    out.mkdir(parents=True,exist_ok=False);p=read(root/'protocol.json')
    manifest,records,leaves=collect(root,arm,'audit');meta={r['id']:r for r in manifest}
    gold=read(root/p['inputs']/'private/gold.json')
    from tokenizers import Tokenizer
    from scripts.v31_official import load_final_response
    final,final_source=load_final_response();extract=official_extract()
    model=Path(p['model_path']);assert sha(model/'tokenizer.json')==p['tokenizer_sha256']
    tokenizer=Tokenizer.from_file(str(model/'tokenizer.json'));values={};diagnostics=Counter()
    for leaf in leaves:
        for raw in rows(leaf/'private/generations.jsonl'):
            id_=raw['id'];assert id_ not in values and id_ in records
            digest=hashlib.sha256(json.dumps(raw['tokens']).encode()).hexdigest()
            assert digest==records[id_]['output_sha256']==raw['output_sha256']
            canonical=tokenizer.decode(raw['tokens'],skip_special_tokens=False)
            text=final(canonical,True);answer=extract(text)
            values[id_]=answer==gold[id_]
            diagnostics['no_final']+=not bool(text);diagnostics['unparsed']+=answer is None
            diagnostics['output_cap']+=records[id_]['finish_reason']=='length'
    assert set(values)==set(records)
    groups={}
    for label,ids in [('all',list(meta)),*[(c,[id_ for id_,m in meta.items() if m['length']==c]) for c in ['short','medium','long']],
                      ('truncated',[id_ for id_,m in meta.items() if m['truncated']]),('untruncated',[id_ for id_,m in meta.items() if not m['truncated']])]:
        groups[label]=dict(requests=len(ids),correct=sum(values[i] for i in ids),accuracy=sum(values[i] for i in ids)/len(ids) if ids else None)
    write(out/'correctness.json',values)
    write(out/'summary.json',dict(arm=arm,groups=groups,diagnostics=dict(diagnostics),primary_requests=503,
        canonical_ids=True,final_response_source=final_source,scorer_sha256=sha(ROOT/'reference/LongBench/pred.py')))
    write(out/'final_complete.json',dict(status='scored_all503',correctness_sha256=sha(out/'correctness.json'),summary_sha256=sha(out/'summary.json')))


def reference(root,out):
    assert read(root/'stage_A/final_complete.json')['status']=='complete_scored_audited_clean_timing'
    manifest,records,leaves=collect(root,'mass_prefix_k8192_r4','audit')
    per_id={}
    for row in manifest:
        c=records[row['id']]['counts'];e=c['global_eligible'];k=c['global_kept'];m=c['global_mandatory']
        assert 0<=m<=k<=e and e>0
        per_id[row['id']]=dict(length=row['length'],eligible=e,kept=k,mandatory=m)
    e=sum(r['eligible'] for r in per_id.values());k=sum(r['kept'] for r in per_id.values())
    write(out,dict(status='frozen_complete_mass_reference_counts_only',requests=503,eligible=e,kept=k,sparsity=1-k/e,
        formula='1 - total kept / total eligible; includes mandatory and every denoising call, refresh/reuse and fallback',
        per_question=per_id,stage_A_completion_sha256=sha(root/'stage_A/final_complete.json'),
        primary_record_hashes={str(leaf.relative_to(root)):sha(leaf/'records.jsonl') for leaf in leaves},accuracy_included=False))


def tables(root,out):
    out.mkdir(parents=True,exist_ok=False);p=read(root/'protocol.json');table=[];by_arm={};strata=[];work_rows=[];request_work=[]
    for arm in STAGE_A+STAGE_B:
        manifest,audit,_=collect(root,arm,'audit');_,clean,_=collect(root,arm,'clean')
        correctness=read(root/'scoring'/arm/'attempt001/correctness.json')
        for id_,r in audit.items():
            c=clean[id_]
            assert all(r[k]==c[k] for k in ['output_sha256','T','finish_reason'])
            assert all(c['counts'][k]==r['counts'][k] for k in ['N','C','committed_canvases'])
        totals=Counter()
        for r in audit.values():totals.update(r['counts'])
        W=sum(r['clean_seconds'] for r in clean.values())
        entry=dict(arm=arm,requests=503,correct=sum(correctness.values()),accuracy=sum(correctness.values())/503,
            global_sparsity=1-totals['global_kept']/totals['global_eligible'],
            N=totals['N'],C=totals['C'],committed_C=totals['committed_canvases'],T=sum(r['T'] for r in audit.values()),
            native48_cap_canvases=totals['native_denoising_cap_canvases'],
            output_cap_requests=sum(r['finish_reason']=='length' for r in audit.values()),
            stopped_requests=sum(r['finish_reason']=='stop' for r in audit.values()),
            calls_per_canvas=totals['N']/totals['C'],clean_full_cohort_seconds=W,
            eligible=totals['global_eligible'],kept=totals['global_kept'],mandatory=totals['global_mandatory'],
            audit_S_seconds=sum(r['S_seconds'] for r in audit.values()),
            audit_amortized_S_over_N=sum(r['S_seconds'] for r in audit.values())/totals['N'],
            discovery_qk_pairs=totals['discovery_qk_pairs'],discovery_qk_passes=totals['discovery_qk_passes'],
            discovery_full_pv_tokens=totals['full_pv_tokens'],discovery_gather_kv_bytes=totals['discovery_gather_kv_bytes'],
            refresh_layer_calls=totals['refresh_layer_calls'],held_layer_calls=totals['held_layer_calls'],
            derived_projection_updated_tokens=totals['derived_projection_updated_tokens'],
            local_dense_pairs=totals['denoise_local_pairs'],prefill_global_pairs=totals['prefill_global_pairs'],
            prefill_local_pairs=totals['prefill_local_pairs'],commit_global_pairs=totals['commit_global_pairs'],
            commit_local_pairs=totals['commit_local_pairs'])
        overall_pairs=sum(totals[k] for k in ['global_eligible_pairs','denoise_local_pairs',
            'prefill_global_pairs','prefill_local_pairs','commit_global_pairs','commit_local_pairs'])
        entry.update(global_eligible_valid_pairs=totals['global_eligible_pairs'],global_kept_valid_pairs=totals['global_kept_pairs'],
            overall_eligible_valid_pairs=overall_pairs,
            overall_skipped_valid_pairs=totals['global_eligible_pairs']-totals['global_kept_pairs'],
            overall_valid_pair_sparsity=(totals['global_eligible_pairs']-totals['global_kept_pairs'])/overall_pairs)
        component=Counter()
        for r in audit.values():
            component.update({k:v for k,v in r.get('component_work_model',{}).items() if not k.endswith('_dimension')})
        entry.update(dict(component))
        table.append(entry);by_arm[arm]=dict(audit=audit,clean=clean,correctness=correctness)
        for item in manifest:
            id_=item['id'];r=audit[id_];c=r['counts']
            request_work.append(dict(arm=arm,id=id_,seed=42,length=item['length'],truncated=item['truncated'],
                original_prompt_tokens=item['original_prompt_tokens'],retained_prompt_tokens=item['prompt_tokens'],
                N=c['N'],C=c['C'],committed_C=c['committed_canvases'],T=r['T'],finish_reason=r['finish_reason'],
                correct=correctness[id_],clean_seconds=clean[id_]['clean_seconds'],global_eligible=c['global_eligible'],
                global_kept=c['global_kept'],global_mandatory=c['global_mandatory'],global_sparsity=1-c['global_kept']/c['global_eligible'],
                refresh_eligible=sum(r.get('allocation',{}).get(x,{}).get('eligible',0) for x in ['phase/first','phase/history']),
                refresh_kept=sum(r.get('allocation',{}).get(x,{}).get('kept',0) for x in ['phase/first','phase/history']),
                held_eligible=r.get('allocation',{}).get('phase/held',{}).get('eligible',0),
                held_kept=r.get('allocation',{}).get('phase/held',{}).get('kept',0),
                output_sha256=r['output_sha256'],input_sha256=r['input_sha256']))
        for label,subset in [('all',manifest),*[(c,[r for r in manifest if r['length']==c]) for c in ['short','medium','long']],
            ('truncated',[r for r in manifest if r['truncated']]),('untruncated',[r for r in manifest if not r['truncated']]),
            *[(f'prompt_{lo}_{hi}',[r for r in manifest if lo<=r['prompt_tokens']<hi])
              for lo,hi in [(0,32768),(32768,65536),(65536,98304),(98304,131073)]]]:
            ids=[r['id'] for r in subset]
            if not ids:continue
            eligible=sum(audit[i]['counts']['global_eligible'] for i in ids);kept=sum(audit[i]['counts']['global_kept'] for i in ids)
            sparsities=[1-audit[i]['counts']['global_kept']/audit[i]['counts']['global_eligible'] for i in ids]
            latency=sorted(clean[i]['clean_seconds'] for i in ids)
            strata.append(dict(arm=arm,stratum=label,requests=len(ids),correct=sum(correctness[i] for i in ids),
                accuracy=sum(correctness[i] for i in ids)/len(ids),eligible=eligible,kept=kept,pooled_sparsity=1-kept/eligible,
                mean_request_sparsity=sum(sparsities)/len(ids),N=sum(audit[i]['counts']['N'] for i in ids),
                C=sum(audit[i]['counts']['C'] for i in ids),T=sum(audit[i]['T'] for i in ids),
                clean_total_seconds=sum(latency),median_seconds=latency[len(latency)//2],
                p95_seconds=latency[min(len(latency)-1,math.ceil(.95*len(latency))-1)]))
        for dimension in ['phase/first','phase/history','phase/held','canvas/first','canvas/later','support/mandatory','support/optional']:
            eligible=sum(r.get('allocation',{}).get(dimension,{}).get('eligible',0) for r in audit.values())
            kept=sum(r.get('allocation',{}).get(dimension,{}).get('kept',0) for r in audit.values())
            work_rows.append(dict(arm=arm,scope=dimension,eligible=eligible,kept=kept,skipped=eligible-kept,
                sparsity=1-kept/eligible if eligible else None))
    dense=table[0]['clean_full_cohort_seconds']
    for row in table:row['cohort_speedup_vs_native_FULL']=dense/row['clean_full_cohort_seconds']
    columns=list(dict.fromkeys(key for row in table for key in row))
    for row in table:
        for key in columns:row.setdefault(key,None)
    with (out/'cohort.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(table)
    write(out/'totals.json',table)
    write(out/'strata.json',strata);write(out/'work_by_phase_canvas_support.json',work_rows)
    allocation_differences=[]
    mass_records=by_arm['mass_prefix_k8192_r4']['audit'];meta={r['id']:r for r in manifest}
    for arm in STAGE_B:
        records=by_arm[arm]['audit']
        for category in ['all','short','medium','long']:
            ids=[id_ for id_ in records if category=='all' or meta[id_]['length']==category]
            differences=[]
            for id_ in ids:
                a=records[id_]['counts'];b=mass_records[id_]['counts']
                differences.append((1-a['global_kept']/a['global_eligible'])-(1-b['global_kept']/b['global_eligible']))
            allocation_differences.append(dict(arm=arm,reference='mass_prefix_k8192_r4',stratum=category,requests=len(ids),
                mean_signed_sparsity_difference_pp=100*sum(differences)/len(ids),
                mean_absolute_sparsity_difference_pp=100*sum(abs(x) for x in differences)/len(ids),
                requests_within_two_percentage_points=sum(abs(x)<=.02 for x in differences),
                note='per-request native work differs; equal pooled sparsity is not identical allocation'))
    write(out/'allocation_differences.json',allocation_differences)
    for name,values in [('strata.csv',strata),('work_by_phase_canvas_support.csv',work_rows),
                        ('request_work.csv',request_work),('allocation_differences.csv',allocation_differences)]:
        with (out/name).open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)
    import numpy as np
    gen=np.random.default_rng(20261117);ids=sorted(by_arm[STAGE_A[0]]['audit']);samples=gen.integers(0,503,size=(10000,503))
    paired={}
    base=by_arm[STAGE_A[0]]
    for arm in STAGE_A+STAGE_B:
        a=by_arm[arm]
        delta=np.array([int(a['correctness'][i])-int(base['correctness'][i]) for i in ids])
        ratio=np.array([base['clean'][i]['clean_seconds']/a['clean'][i]['clean_seconds'] for i in ids])
        paired[arm]=dict(accuracy_difference_pp=100*float(delta.mean()),
            accuracy_difference_95_pp=(100*np.quantile(delta[samples].mean(1),[.025,.975])).tolist(),
            mean_log_latency_ratio=float(np.log(ratio).mean()),
            geometric_latency_ratio_95=np.exp(np.quantile(np.log(ratio)[samples].mean(1),[.025,.975])).tolist(),
            wins=int((delta>0).sum()),losses=int((delta<0).sum()),clusters=503,
            seed_robustness_tested=False,noninferiority_established=False)
    write(out/'paired_intervals.json',paired)
    write(out/'final_complete.json',dict(status='complete_tables',requests_per_arm=503,arms=9,
        cohort_sha256=sha(out/'cohort.csv'),paired_sha256=sha(out/'paired_intervals.json')))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['score','reference','tables']);p.add_argument('root',type=Path);p.add_argument('out',type=Path);p.add_argument('--arm')
    a=p.parse_args()
    if a.mode=='score':score(a.root.resolve(),a.arm,a.out.resolve())
    elif a.mode=='reference':reference(a.root.resolve(),a.out.resolve())
    else:tables(a.root.resolve(),a.out.resolve())
