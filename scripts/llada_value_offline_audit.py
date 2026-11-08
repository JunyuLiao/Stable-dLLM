"""Verify published evidence after releasing the GPU; never opens CUDA."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.llada_value_native import read,rows,sha,write
def audit(study,output):
    from scripts import llada_value_reserved as reserved,llada_value_fast_native as fast,llada_value_warp_native as warp
    findings=[]
    for rel,module in [('native/attempt002',reserved),('fast/attempt001',fast),('warp_native/attempt001',warp)]:
        root=study/rel;p=read(root/'protocol.json')
        assert p['source_sha256']=={k:sha(v) for k,v in module.sources().items()},('source',rel)
        for suite,d in p['inputs'].items():assert sha(root/'private/data'/f'{suite}.json')==d
        assert read(root/'generation_complete.json')['protocol_sha256']==sha(root/'protocol.json')
        total=0
        for arm in p['arms']:
            leaf=root/'benchmark'/arm/'attempt001';done=read(leaf/'final_complete.json');assert done['source_protocol_sha256']==sha(root/'protocol.json')
            public=rows(leaf/'records.jsonl');private=rows(leaf/'private/generation.private.jsonl');assert len(public)==len(private)==done['requests']
            for a,b in zip(public,private):assert all(b[k]==v for k,v in a.items())
            total+=len(public)
        findings.append({'family':rel,'source_input_completion_joins':'pass','timed_requests':total})
    for rel in ('report/attempt001','report/attempt002'):
        root=study/rel;m=read(root/'final_complete.json')
        assert sha(root/'README.md')==m['summary_sha256'] and sha(root/'audit.json')==m['audit_sha256'] and sha(root/'scored_records.jsonl')==m['scored_sha256']
    publication=study/'publication/attempt001';p=read(publication/'receipt.json')
    assert sha(publication/'README.md')==p['summary_sha256'] and sha(publication/'results.csv')==p['csv_sha256']
    old=read(ROOT/'results/llada22_value_blasst_analysis_20261107/attempt001/analysis_receipt.json')['input_sha256']
    assert all(sha(ROOT/n)==d for n,d in old.items())
    forbidden={'text','tokens','prompt','gold','input_ids','completion','generated_text'}
    def check(v):
        if isinstance(v,dict):
            assert not(forbidden&set(v))
            for x in v.values():check(x)
        elif isinstance(v,list):
            for x in v:check(x)
    for n,digest in read(publication/'privacy_integrity_audit.json')['files'].items():
        p=ROOT/n;assert sha(p)==digest,('publication drift',n)
        if p.suffix=='.json':check(read(p))
        elif p.suffix=='.jsonl':
            for r in rows(p):check(r)
    release=study/'reservation/attempt002/released.json'
    if release.exists():assert read(release)['restored_compute_mode']=='DEFAULT'
    result={'status':'pass','GPU_or_CUDA_used':False,'families':findings,'total_fresh_timing_requests':sum(r['timed_requests'] for r in findings),'canonical_historical_hashes_unchanged':len(old),'published_privacy_and_file_integrity':'pass','reservation_released':release.exists(),'script_sha256':sha(Path(__file__))}
    if output:write(output,result)
    print(json.dumps(result,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('study',type=Path);p.add_argument('--output',type=Path);a=p.parse_args();audit(a.study.resolve(),a.output.resolve() if a.output else None)
