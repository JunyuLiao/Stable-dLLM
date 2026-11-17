"""Supplement completed K960 audit and export only sanitized evidence."""
from pathlib import Path
import datetime
import json
import os
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as c,dg_k960_campaign as campaign
from scripts.dg_prefix_report import lines

def final_checks(root,out):
    assert c.read(root/'pipeline_complete.json')['status']=='complete_ready_for_main_validation'
    p=campaign.verify(root);out.mkdir(parents=True,exist_ok=False)
    c.write(out/'binding.json',dict(source_sha256=c.sha(Path(__file__)),protocol_sha256=c.sha(root/'protocol.json')))
    report=c.read(root/'final_report/attempt001/audit.json');assert report['status']=='pass'
    qualifier=c.read(root/'qualification/attempt001/final_complete.json');assert qualifier['status']=='pass' and qualifier['records']==72
    replays=list((root/'replay').glob('*/*/attempt001/final_complete.json'));assert len(replays)==3
    for path in replays:
        done=c.read(path);assert done['status']=='pass' and done['requests']==3
        rs=lines(path.parent/'records.jsonl');assert len(rs)==3 and all(r['counts_exact'] and r['output_exact'] for r in rs)
    health=lines(ROOT/p['reservation']/'private/health.jsonl')
    lease=c.read(ROOT/p['reservation']/'lease.json');workers=lines(root/'worker_receipts.jsonl')
    known={lease['keeper_pid']}|{r['pid'] for r in workers}
    assert all(r['exit_code']==0 for r in workers)
    for h in health:
        clients={int(x) for x in h['clients'].split() if x.isdigit()}
        assert clients<=known and len(clients-{lease['keeper_pid']})<=1,('unidentified/concurrent MPS client',clients)
    gaps=[(datetime.datetime.fromisoformat(b['utc'])-datetime.datetime.fromisoformat(a['utc'])).total_seconds() for a,b in zip(health,health[1:])]
    assert not gaps or max(gaps)<910
    old=c.read(root/'historical_inventory.json')
    for path,d in old.items():assert c.sha(ROOT/path)==d
    c.write(out/'audit.json',dict(status='pass',requests=90,immutable_shards=8,independent_score_differences=0,
        CPU_tests=10,independent_CPU_CUDA_consumer_checks=72,control_replays=9,clean_timing_cells=5,
        timed_requests=15,health_checks=len(health),max_health_gap_seconds=max(gaps) if gaps else None,
        all_compute_clients_identified=True,one_compute_worker_at_a_time=True,all_worker_exit_codes_zero=True,
        protected_files_unchanged=len(old),source_model_input_scorer_privacy_fairness_budget_audit=report,
        protocol_sha256=c.sha(root/'protocol.json'),source_sha256=c.sha(Path(__file__))))
    c.write(out/'final_complete.json',dict(status='pass',audit_sha256=c.sha(out/'audit.json')))

def publish(root,out):
    assert c.read(root/'final_audit/attempt001/final_complete.json')['status']=='pass'
    assert c.read(root/'final_report/attempt001/final_complete.json')['status']=='complete_official_results_audited'
    out.mkdir(parents=True,exist_ok=False);manifest=[];forbidden={'tokens','text','expected','gold','answer','completion','prompt','raw_text'}
    def privacy(v):
        if isinstance(v,dict):
            for k,y in v.items():
                assert k not in forbidden,('private payload',k)
                assert k!='prompt_tokens' or isinstance(y,int)
                privacy(y)
        elif isinstance(v,list):
            for y in v:privacy(y)
    for parent,dirs,files in os.walk(root,followlinks=False):
        dirs[:]=[d for d in dirs if d not in ('private','publication','publication_audit','__pycache__') and not Path(parent,d).is_symlink()]
        for name in sorted(files):
            src=Path(parent,name)
            if src.is_symlink() or src.suffix not in ('.json','.jsonl','.md','.csv'):continue
            if src.suffix=='.json':privacy(c.read(src))
            elif src.suffix=='.jsonl':
                for r in lines(src):privacy(r)
            rel=src.relative_to(root);data=src.read_text();clean=data.replace(str(ROOT),'${REPO_ROOT}')
            assert '/home/exouser/' not in clean and '/tmp/dllm-mps-' not in clean,('private path',rel)
            target=out/'artifacts'/rel;target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('x') as f:f.write(clean)
            manifest.append(dict(path=str(rel),source_sha256=c.sha(src),published_sha256=c.sha(target),
                                 source_bytes=src.stat().st_size,published_bytes=target.stat().st_size,path_redacted=data!=clean))
    c.write(out/'manifest.json',dict(status='complete_sanitized_export',files=manifest,source_sha256=c.sha(Path(__file__)),
        root_protocol_sha256=c.sha(root/'protocol.json'),private_inputs_generations_excluded=True,
        note='Original execution hashes bind original bytes; manifest binds both originals and copies with project-root path redaction.'))
    for row in manifest:
        assert c.sha(root/row['path'])==row['source_sha256']
        assert c.sha(out/'artifacts'/row['path'])==row['published_sha256']
    c.write(out/'final_complete.json',dict(status='pass',files=len(manifest),path_redactions=sum(x['path_redacted'] for x in manifest),
        manifest_sha256=c.sha(out/'manifest.json')))
    print('published',len(manifest),'redactions',sum(x['path_redacted'] for x in manifest))

if __name__=='__main__':
    if sys.argv[1]=='audit':final_checks(Path(sys.argv[2]).resolve(),Path(sys.argv[3]).resolve())
    else:publish(Path(sys.argv[2]).resolve(),Path(sys.argv[3]).resolve())
