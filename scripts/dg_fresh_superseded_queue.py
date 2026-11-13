"""Deferred, independent disclosure scoring of the preserved old V2 panel."""
import argparse,os,sys,time,subprocess,datetime,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as c


def run(root,post,out):
    out.mkdir(parents=True,exist_ok=False)
    paths=[Path(__file__),ROOT/'scripts/dg_fresh_superseded_score_canonical.py',ROOT/'scripts/dg_fresh_superseded_score.py',ROOT/'scripts/dg_fresh_canonical.py',ROOT/'scripts/v27_humaneval.py']
    c.write(out/'protocol.json',dict(status='frozen_before_superseded_scoring',sources={str(p.relative_to(ROOT)):c.sha(p) for p in paths},
        waits_for_primary_generation_and_scoring=True,output_selection_by_accuracy=False,root_protocol_sha256=c.sha(root/'protocol.json')))
    while not (post/'official_scoring/attempt001/final_complete.json').exists():
        assert not (root/'failed.json').exists() and not (post/'failed.json').exists()
        time.sleep(10)
    assert c.read(root/'generation_complete.json')['requests']==2286
    old=ROOT/c.read(root/'protocol.json')['calibration_amendment']['old_root']
    env=dict(os.environ,PYTHONPATH='src:.',PYTHONDONTWRITEBYTECODE='1')
    for attempt in ('attempt001','attempt002'):
        for name,digest in c.read(out/'protocol.json')['sources'].items():assert c.sha(ROOT/name)==digest
        log=out/'private'/('score_'+attempt+'.log');log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('x') as stream:
            started=time.time();worker=subprocess.Popen([sys.executable,'scripts/dg_fresh_superseded_score_canonical.py',str(old),str(out/attempt)],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
            c.state(out/'private/active_worker.json',dict(pid=worker.pid,attempt=attempt,started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
            code=worker.wait()
        c.append(out/'worker_receipts.jsonl',dict(attempt=attempt,exit_code=code,worker_seconds=time.time()-started,CPU_only=True))
        if code:
            c.write(out/'failed.json',dict(attempt=attempt,exit_code=code,preserved=True));raise RuntimeError('superseded scoring failed; preserve')
    def records(path):return [json.loads(l) for l in path.read_text().splitlines()]
    a=records(out/'attempt001/scored_records.jsonl');b=records(out/'attempt002/scored_records.jsonl')
    key=lambda r:(r['id'],r['seed']);aa={key(r):r for r in a};bb={key(r):r for r in b}
    assert set(aa)==set(bb) and len(aa)==len(a)==164
    assert all(aa[k]['correct']==bb[k]['correct'] and aa[k]['output_sha256']==bb[k]['output_sha256'] for k in aa)
    assert c.read(out/'attempt001/summary.json')==c.read(out/'attempt002/summary.json')
    c.write(out/'final_complete.json',dict(status='complete_superseded_independent_scoring',requests=164,official_score_differences=0,
        first_summary_sha256=c.sha(out/'attempt001/summary.json'),independent_summary_sha256=c.sha(out/'attempt002/summary.json'),
        no_accuracy_used_for_calibration=True,reservation_release=False))


if __name__=='__main__':
    a=argparse.ArgumentParser()
    for name in ('root','post','out'):a.add_argument(name,type=Path)
    x=a.parse_args();run(x.root.resolve(),x.post.resolve(),x.out.resolve())
