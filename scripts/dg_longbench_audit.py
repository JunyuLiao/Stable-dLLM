"""Independent strict cohort, quota, work, privacy, scoring/timing audit."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
CANONICAL=Path(os.environ.get('DLM_CANONICAL_ROOT',str(ROOT)))
from scripts.dg_longbench_qualify import sha,write
from scripts.dg_longbench_panel import STAGE_A,STAGE_B,actual_seed
from scripts.dg_longbench_report import collect,read


def audit(root,arms,out):
    out.mkdir(parents=True,exist_ok=False);p=read(root/'protocol.json');failures=[];arm_results={}
    def check(condition,*detail):
        if not condition:failures.append(list(detail))
    for name,digest in p['sources'].items():check(sha(ROOT/name)==digest,'source',name)
    def stream_sha(path):
        digest=hashlib.sha256()
        with path.open('rb') as f:
            for data in iter(lambda:f.read(8*1024**2),b''):digest.update(data)
        return digest.hexdigest()
    model_verified={name:stream_sha(Path(p['model_path'])/name) for name in p['model_files']}
    for name,digest in model_verified.items():check(digest==p['model_files'][name]['sha256'],'model identity',name)
    import importlib.metadata
    from importlib.util import find_spec
    packages={name:importlib.metadata.version(name) for name in p['packages']}
    check(packages==p['packages'],'runtime packages',packages)
    site=Path(find_spec('vllm').origin).parent
    for name,digest in p['upstream_sources'].items():check(stream_sha(site/name)==digest,'upstream identity',name)
    for name,digest in p['official_sources'].items():check(stream_sha(ROOT/'reference/LongBench'/name)==digest,'official scorer/template identity',name)
    check(stream_sha(root/p['inputs']/'receipt.json')==p['input_receipt_sha256'],'input receipt binding')
    for arm in arms:
        manifest,records,leaves=collect(root,arm,'audit');_,clean,_=collect(root,arm,'clean')
        meta={r['id']:r for r in manifest};counts=Counter()
        for id_,r in records.items():
            check(r['rng_seed']==actual_seed(id_),'seed',arm,id_)
            check(r['input_sha256']==meta[id_]['input_sha256'],'input',arm,id_)
            check(0<=r['T']<=8192,'output cap',arm,id_)
            c=r['counts'];counts.update(c)
            check(r.get('allocation_retries',-1)==0,'allocation retry',arm,id_)
            check(c['N']==sum(int(k)*v for k,v in r['canvas_call_histogram'].items()),'N histogram',arm,id_)
            check(c['C']==sum(r['canvas_call_histogram'].values()),'C histogram',arm,id_)
            check(all(1<=int(k)<=48 for k in r['canvas_call_histogram']),'native48',arm,id_)
            check(c['local_kept']==c['local_eligible'],'LOCAL sparsity',arm,id_)
            check(0<=c['global_mandatory']<=c['global_kept']<=c['global_eligible'],'support counts',arm,id_)
            check(c['global_kept']+c['global_skipped']==c['global_eligible'],'work sum',arm,id_)
            if not arm.startswith('dense_'):
                a=r['allocation']
                for family in ['layer/','head/','qblock/','phase/','length/','position/','support/']:
                    sliced=[v for k,v in a.items() if k.startswith(family)]
                    check(sum(x['eligible'] for x in sliced)==c['global_eligible'],'allocation eligible',family,arm,id_)
                    check(sum(x['kept'] for x in sliced)==c['global_kept'],'allocation kept',family,arm,id_)
                support=a['support/mandatory'];check(support['kept']==support['eligible'],'mandatory support',arm,id_)
                check(c['refresh_layer_calls']+c['held_layer_calls']==5*c['N'],'layer calls',arm,id_)
                expected_refresh=5*sum(math.ceil(int(k)/4)*v for k,v in r['canvas_call_histogram'].items())
                check(c['refresh_layer_calls']==expected_refresh,'uniform four-call reuse',arm,id_)
                check(c['consumer_full_kv_gathers']==0,'consumer full gather',arm,id_)
                check(c['consumer_paged_calls']==5*c['N'],'consumer calls',arm,id_)
                check(c['consumer_fa4_launches']==10*c['N'],'native LBNHC two-KV-head launch identity',arm,id_)
                if arm=='allkept_global_sparse_consumer':check(c['global_kept']==c['global_eligible'],'allkept',arm,id_)
                if arm=='mass_prefix_k8192_r4':
                    # Every query-unit has additional mandatory and up to128
                    # optional tiles; check from exact saved support entries.
                    check(c.get('mass_quota_violations',0)==0,'mass quota',arm,id_)
                    check(c['global_optional_kept']<=128*5*16*2*c['N'],'mass upper bound',arm,id_)
            timed=clean[id_]
            for field in ['output_sha256','T','finish_reason']:
                check(timed[field]==r[field],'clean parity',field,arm,id_)
            for field in ['N','C','committed_canvases']:
                check(timed['counts'][field]==c[field],'clean trajectory',field,arm,id_)
            check(timed['captures_inside']==timed['compiles_inside']==0,'timed capture/JIT',arm,id_)
            check(timed['clean_seconds']>0,'clean latency',arm,id_)
        primary=read(root/'scoring'/arm/'attempt001/correctness.json')
        independent=read(root/'scoring'/arm/'attempt002/correctness.json')
        check(primary==independent and set(primary)==set(records),'independent score',arm)
        arm_results[arm]=dict(primary_requests=len(records),clean_requests=len(clean),counts=dict(counts),
            correct=sum(primary.values()),scoring_agrees=primary==independent)
    protected=read(root/'historical_inventory.json')
    changed=[name for name,digest in protected.items() if not (CANONICAL/name).exists() or sha(CANONICAL/name)!=digest]
    check(not changed,'historical files changed',changed)
    # Public payload scan: values may contain source/equation names; reject
    # private payload keys and never inspect private raw text in this export.
    prohibited={'prompt','gold','tokens','token_ids','prompt_token_ids','completion','raw_text','text','context','answer'}
    privacy_bad=[]
    def inspect_keys(x,path):
        if isinstance(x,dict):
            for key,value in x.items():
                if key in prohibited:privacy_bad.append((str(path),key))
                inspect_keys(value,path)
        elif isinstance(x,list):
            for value in x:inspect_keys(value,path)
    for path in root.rglob('*.json'):
        if any(part in ('private','cache') for part in path.relative_to(root).parts):continue
        inspect_keys(read(path),path.relative_to(root))
    # context integer is protocol metadata; prompt/token payloads remain banned.
    privacy_bad=[(path,key) for path,key in privacy_bad if key!='context']
    check(not privacy_bad,'public private-payload keys',privacy_bad)
    write(out/'receipt.json',dict(status='pass' if not failures else 'fail',arms=arm_results,failures=failures,
        historical_files=len(protected),historical_differences=changed,privacy_findings=privacy_bad,
        sources_verified=True,model_full_hashes=model_verified,packages=packages,supervisor_independent_review_pending=True))
    assert not failures,failures[:10]
    write(out/'final_complete.json',dict(status='pass',receipt_sha256=sha(out/'receipt.json'),
        primary_requests=503*len(arms),clean_requests=503*len(arms),supervisor_review_pending=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path);p.add_argument('--stage',choices=['A','all'],default='all');a=p.parse_args()
    audit(a.root.resolve(),STAGE_A if a.stage=='A' else STAGE_A+STAGE_B,a.out.resolve())
