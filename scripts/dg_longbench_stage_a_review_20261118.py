"""CPU-only independent review of completed Stage A generation during clean replay.

This cannot authorize calibration or create reference_work.json. Clean full503
latency, the frozen pipeline's scoring and its Stage A audit remain mandatory.
"""
import argparse
import ast
from collections import Counter,defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
ARMS=('dense_full_native_fix51994','dense_piecewise_native',
      'allkept_global_sparse_consumer','mass_prefix_k8192_r4')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()


def read(path):return json.loads(path.read_text())
def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:json.dump(value,f,indent=2);f.write('\n')


def main(root,out):
    out.mkdir(parents=True,exist_ok=False)
    p=read(root/'protocol.json');snapshot=root/'private/execution';inputs=root/p['inputs']
    assert sha(inputs/'manifest.json')==p['input_manifest_sha256']
    sources={name:sha(snapshot/name) for name in p['sources']}
    assert sources==p['sources']
    manifest=read(inputs/'manifest.json');by_id={r['id']:r for r in manifest}
    assert len(manifest)==len(by_id)==503
    assert Counter(r['length'] for r in manifest)==dict(short=180,medium=215,long=108)
    assert sum(r['truncated'] for r in manifest)==230
    write(out/'binding.json',dict(status='CPU_only_completed_generation_review_not_Stage_A_completion',
        reviewer_source_sha256=sha(Path(__file__)),protocol_sha256=sha(root/'protocol.json'),
        input_manifest_sha256=sha(inputs/'manifest.json'),sources=sources,
        accuracy_cannot_select_thresholds=True,calibration_authorized_by_review=False,
        primary_records_expected=2012,clean_latency_complete=False))
    records={};shards={};allocation={}
    for arm in ARMS:
        indexed={};totals=Counter();groups=defaultdict(lambda:Counter());bindings=[]
        for shard in range(8):
            leaf=root/'panels'/arm/'audit'/f'shard{shard+1:03}'/'attempt001'
            marker=read(leaf/'final_complete.json');config=read(leaf/'config.json')
            assert marker['status']=='complete' and sha(leaf/'records.jsonl')==marker['records_sha256']
            assert sha(leaf/'config.json')==marker['config_sha256']
            expected=[r['id'] for i,r in enumerate(manifest) if i%8==shard]
            assert config['expected_ids']==expected and config['parameter']==0.
            rows=[json.loads(l) for l in (leaf/'records.jsonl').read_text().splitlines()]
            assert [r['id'] for r in rows]==expected and marker['requests']==len(rows)
            for r in rows:
                id_=r['id'];assert id_ not in indexed
                assert r['arm']==arm and r['seed']==42 and r['protocol_sha256']==sha(root/'protocol.json')
                seed=int.from_bytes(hashlib.sha256(f'dg_fresh|longbench_v2|{id_}|42'.encode()).digest()[:4],'big')%(2**31)
                assert r['rng_seed']==seed and r['input_sha256']==by_id[id_]['input_sha256']
                assert 0<=r['T']<=8192 and r['allocation_retries']==r['captures_inside']==0
                c=r['counts'];hist={int(k):v for k,v in r['canvas_call_histogram'].items()}
                assert c['N']==sum(k*v for k,v in hist.items()) and c['C']==sum(hist.values())
                assert all(1<=k<=48 for k in hist)
                assert c['local_kept']==c['local_eligible']
                assert 0<=c['global_mandatory']<=c['global_kept']<=c['global_eligible']
                assert c['global_kept']+c['global_skipped']==c['global_eligible']
                assert r['audit_step_span_calls']['denoise']==c['N']
                if arm.startswith('dense_'):
                    assert c['global_kept']==c['global_eligible']
                else:
                    assert c['refresh_layer_calls']==5*sum(math.ceil(k/4)*v for k,v in hist.items())
                    assert c['refresh_layer_calls']+c['held_layer_calls']==5*c['N']
                    assert c['consumer_full_kv_gathers']==0 and c['consumer_fa4_launches']==10*c['N']
                    a=r['allocation'];assert a['support/mandatory']['kept']==a['support/mandatory']['eligible']
                    for prefix in ['layer/','head/','qblock/','phase/','length/','position/','support/','canvas/']:
                        group=[v for k,v in a.items() if k.startswith(prefix)]
                        assert sum(x['kept'] for x in group)==c['global_kept']
                        assert sum(x['eligible'] for x in group)==c['global_eligible']
                    if arm=='mass_prefix_k8192_r4':
                        assert c['mass_quota_violations']==c['mass_fallback_quota_exception_units']==0
                indexed[id_]=r;totals.update(c)
                groups[by_id[id_]['length']].update(c)
            bindings.append(dict(shard=shard+1,requests=len(rows),records_sha256=sha(leaf/'records.jsonl'),
                config_sha256=sha(leaf/'config.json'),raw_output_SHA256=sha(leaf/'private/generations.jsonl'),
                completion_sha256=sha(leaf/'final_complete.json')))
        assert set(indexed)==set(by_id)
        records[arm]=indexed;shards[arm]=bindings
        allocation[arm]=dict(counts=dict(totals),length_counts={k:dict(v) for k,v in groups.items()})
    write(out/'generation_integrity.json',dict(status='pass_completed_Stage_A_generation_only',
        requests=2012,arms=4,shards=32,shard_bindings=shards,counts=allocation,
        clean_full_cohort_pending=True,no_calibration_permission=True))
    # Reproduce the frozen scorer into a separate supplemental leaf. The live
    # pipeline retains its own immutable scoring destinations and schedule.
    for arm in ARMS:
        destination=out/'frozen_scorer'/arm
        result=subprocess.run([sys.executable,str(snapshot/'scripts/dg_longbench_report.py'),
            'score',str(root),str(destination),'--arm',arm],cwd=ROOT,
            env=dict(os.environ,OMP_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false'),capture_output=True,text=True)
        write(out/'scoring_receipts'/f'{arm}.json',dict(exit_code=result.returncode,
            stdout=result.stdout,stderr=result.stderr,source_sha256=sha(snapshot/'scripts/dg_longbench_report.py')))
        assert result.returncode==0,(arm,result.stderr)
    from tokenizers import Tokenizer
    tokenizer_path=Path(p['model_path'])/'tokenizer.json';assert sha(tokenizer_path)==p['tokenizer_sha256']
    tokenizer=Tokenizer.from_file(str(tokenizer_path));gold=read(inputs/'private/gold.json')
    official=ROOT/'reference/LongBench/pred.py'
    assert sha(official)==p['official_sources']['pred.py']
    fn=next(n for n in ast.parse(official.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='extract_answer')
    ns={'re':re};exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),str(official),'exec'),ns)
    verdicts={};diagnostics={}
    for arm in ARMS:
        verdict={};diag=Counter()
        for shard in range(8):
            leaf=root/'panels'/arm/'audit'/f'shard{shard+1:03}'/'attempt001'
            for line in (leaf/'private/generations.jsonl').read_text().splitlines():
                raw=json.loads(line);id_=raw['id'];assert id_ in records[arm] and id_ not in verdict
                r=records[arm][id_];tokens=raw['tokens']
                assert len(tokens)==r['T'] and hashlib.sha256(json.dumps(tokens).encode()).hexdigest()==raw['output_sha256']==r['output_sha256']
                canonical=tokenizer.decode(tokens,skip_special_tokens=False)
                final=canonical.rsplit('<channel|>',1)[1] if '<channel|>' in canonical else ''
                for delimiter in ['<turn|>','<|endoftext|>','<eos>']:final=final.split(delimiter,1)[0]
                final=final.strip();answer=ns['extract_answer'](final)
                verdict[id_]=answer==gold[id_]
                diag['no_final']+=not bool(final);diag['unparsed']+=answer is None
                diag['output_cap']+=r['finish_reason']=='length'
        assert set(verdict)==set(by_id)
        expected=read(out/'frozen_scorer'/arm/'correctness.json');assert verdict==expected
        verdicts[arm]=verdict;diagnostics[arm]=dict(diag)
    write(out/'independent_scores.json',dict(status='all2012_canonical_official_scores_agree',
        correctness=verdicts,diagnostics=diagnostics,tokenizer_sha256=sha(tokenizer_path),official_source_sha256=sha(official)))
    summaries=[]
    for arm in ARMS:
        rs=records[arm];counts=allocation[arm]['counts'];e=counts['global_eligible'];k=counts['global_kept']
        summaries.append(dict(arm=arm,requests=503,correct=sum(verdicts[arm].values()),
            accuracy=sum(verdicts[arm].values())/503,eligible=e,kept=k,global_sparsity=1-k/e,
            N=counts['N'],C=counts['C'],T=sum(r['T'] for r in rs.values()),
            mean_N=counts['N']/503,pooled_N_over_C=counts['N']/counts['C'],
            mean_T=sum(r['T'] for r in rs.values())/503,**diagnostics[arm]))
    write(out/'summary.json',dict(status='complete_generation_scoring_review_clean_timing_pending',
        rows=summaries,reference_work_frozen=False,adaptive_calibration_allowed=False))
    with (out/'summary.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)
    baseline=records[ARMS[0]]
    parity={arm:dict(output_hash_matches=sum(r['output_sha256']==baseline[id_]['output_sha256'] for id_,r in records[arm].items()),
        N_matches=sum(r['counts']['N']==baseline[id_]['counts']['N'] for id_,r in records[arm].items())) for arm in ARMS}
    write(out/'native_control_parity.json',parity)
    text=['# Stage A completed-generation review; clean full-cohort timing pending','',
        'CPU-only review of all503 requests in each of four reference arms. Independent canonical-ID official rescoring agrees on all2012 records. '
        'All32 shard manifests, expected IDs, source/input/seed/output hashes, native trajectory histograms, mandatory support, quotas and GLOBAL/LOCAL accounting pass.','',
        '| Arm | Correct/503 | Accuracy | Actual GLOBAL sparsity | N/request | N/C | T/request |','|---|---:|---:|---:|---:|---:|---:|']
    for r in summaries:text.append(f"|{r['arm']}|{r['correct']}/503|{100*r['accuracy']:.2f}%|{100*r['global_sparsity']:.5f}%|{r['mean_N']:.2f}|{r['pooled_N_over_C']:.3f}|{r['mean_T']:.1f}|")
    text+=['','The mass sparsity is computed from the complete primary counts, including mandatory support and all native denoising calls. '
        'It remains an independently checked provisional count result until the frozen pipeline completes Stage A scoring, full503 clean timing and audits, '
        'then binds reference_work.json. This review cannot start adaptive calibration.','',
        'ThinkingON,8192-token output cap,common128K limit;230/503 prompts are middle-truncated. '
        'Clean full-cohort latency is pending; instrumented generation spans are not clean W. No speedup or noninferiority claim follows from this review.']
    (out/'README.md').write_text('\n'.join(text)+'\n')
    write(out/'final_complete.json',dict(status='complete_CPU_stage_A_generation_and_scoring_review',requests=2012,
        summary_sha256=sha(out/'summary.json'),integrity_sha256=sha(out/'generation_integrity.json'),
        independent_scoring_sha256=sha(out/'independent_scores.json'),clean_timing_pending=True,reference_work_frozen=False))
    print(json.dumps(summaries),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('root',type=Path);a.add_argument('out',type=Path);x=a.parse_args();main(x.root.resolve(),x.out.resolve())
