"""Independent CPU-only clean-shard receipt/parity monitoring.

Reads completed immutable shards only. It never launches model work, selects
parameters, alters execution sources or creates a Stage A completion marker.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import time


def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):
    with path.open('x') as f:json.dump(value,f,indent=2);f.write('\n')


def verify(leaf,root):
    marker=read(leaf/'final_complete.json');config=read(leaf/'config.json')
    assert marker['status']=='complete'
    assert sha(leaf/'records.jsonl')==marker['records_sha256']
    assert sha(leaf/'config.json')==marker['config_sha256']
    arm=leaf.parents[2].name;shard=leaf.parent.name
    audited=root/'panels'/arm/'audit'/shard/'attempt001'
    am=read(audited/'final_complete.json')
    assert sha(audited/'records.jsonl')==am['records_sha256']
    expected={r['id']:r for r in (json.loads(l) for l in (audited/'records.jsonl').read_text().splitlines())}
    rows=[json.loads(l) for l in (leaf/'records.jsonl').read_text().splitlines()]
    assert marker['requests']==len(rows)==len(config['expected_ids'])
    assert [r['id'] for r in rows]==config['expected_ids']
    assert len({r['id'] for r in rows})==len(rows)
    assert set(expected)==set(config['expected_ids'])
    for row in rows:
        baseline=expected[row['id']]
        assert row['arm']==arm and row['seed']==42 and row['phase']=='clean'
        assert row['protocol_sha256']==sha(root/'protocol.json')
        for key in ['input_sha256','output_sha256','T','finish_reason']:
            assert row[key]==baseline[key],('output/input parity',key,row['id'])
        assert all(v==baseline['counts'][k] for k,v in row['counts'].items())
        assert row['captures_inside']==row['compiles_inside']==row['allocation_retries']==0
        assert row['clean_seconds']>0
    protocol=read(root/'protocol.json');inputs=root/protocol['inputs']
    latency=set(read(inputs/'development_ids.json')['latency'])
    target=latency&set(config['expected_ids']);repeats=[]
    if target:
        repeats=[json.loads(l) for l in (leaf/'subset_repeats.jsonl').read_text().splitlines()]
        assert set(r['id'] for r in repeats)==target
        for id_ in target:
            subset=[r for r in repeats if r['id']==id_]
            assert len(subset)==3 and {r['repeat'] for r in subset}=={0,1,2}
            for row in subset:
                assert all(row[k]==expected[id_][k] for k in ['output_sha256','T','finish_reason'])
                assert row['captures_inside']==row['compiles_inside']==row['allocation_retries']==0
    return dict(status='pass_independent_completed_clean_shard',arm=arm,shard=shard,requests=len(rows),
        full_output_N_C_T_finish_input_parity=True,zero_capture_JIT_allocation_retry=True,
        clean_sum_seconds=sum(r['clean_seconds'] for r in rows),subset_timed_repeats=len(repeats),
        raw_records_sha256=sha(leaf/'records.jsonl'),completion_sha256=sha(leaf/'final_complete.json'),
        audit_records_sha256=sha(audited/'records.jsonl'))


def main(root,out,interval):
    out.mkdir(parents=True,exist_ok=False)
    write(out/'binding.json',dict(status='independent_CPU_only_monitor',source_sha256=sha(Path(__file__)),
        root_protocol_sha256=sha(root/'protocol.json'),interval_seconds=interval,model_work=False))
    checked={}
    while True:
        for marker in sorted(root.glob('panels/*/clean/shard*/attempt001/final_complete.json')):
            leaf=marker.parent;key=str(leaf.relative_to(root))
            if key in checked:continue
            try:
                result=verify(leaf,root);checked[key]=result
                write(out/(result['arm']+'_'+result['shard']+'.json'),result)
            except BaseException as exc:
                write(out/'failure.json',dict(status='independent_review_failed',path=key,
                    type=type(exc).__name__,error=str(exc),prior_passed_shards=len(checked)))
                raise
        summary=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            completed_clean_shards=len(checked),requests=sum(v['requests'] for v in checked.values()),
            by_arm={arm:sum(v['requests'] for v in checked.values() if v['arm']==arm)
                    for arm in sorted({v['arm'] for v in checked.values()})},
            full_experiment_complete=(root/'final_complete.json').exists())
        temp=out/'progress.tmp';temp.write_text(json.dumps(summary,indent=2)+'\n');temp.replace(out/'progress.json')
        if summary['full_experiment_complete']:
            assert len(checked)==72 and summary['requests']==4527
            write(out/'final_complete.json',dict(status='all72clean_shards_independently_verified',
                requests=4527,receipts=checked,primary_completion_sha256=sha(root/'final_complete.json')))
            return
        if (root/'pipeline_failure.json').exists():
            write(out/'pipeline_stopped.json',dict(pipeline_failure_sha256=sha(root/'pipeline_failure.json'),
                independently_verified_clean_shards=len(checked)))
            return
        time.sleep(interval)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--interval',type=int,default=900);a=p.parse_args();main(a.root.resolve(),a.out.resolve(),a.interval)
