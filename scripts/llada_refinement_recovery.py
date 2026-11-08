"""New attempt after CPU diagnostic API failure; qualified GPU evidence retained."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import llada_refinement_campaign as c


def prepare(root,previous):
    old=c.read(previous/'protocol.json')
    assert c.read(previous/'failed.json')['phase']=='diagnostic'
    assert c.read(previous/'qualification/attempt001/final_complete.json')['status']=='pass'
    assert c.read(previous/'diagnostic/capture/attempt001/final_complete.json')['status']=='complete'
    for k,path in c.sources().items():
        if k!='diagnostic':assert c.sha(path)==old['sources'][k],('qualified source changed',k)
    root.mkdir(parents=True,exist_ok=False);(root/'private').mkdir()
    for name in ('models','source','compat','data'):(root/'private'/name).symlink_to((previous/'private'/name).resolve(),target_is_directory=True)
    (root/'qualification').symlink_to((previous/'qualification').resolve(),target_is_directory=True)
    (root/'diagnostic').mkdir();(root/'diagnostic/capture').symlink_to((previous/'diagnostic/capture').resolve(),target_is_directory=True)
    for name in ('historical_inventory.json','public_manifest.json','cpu_test_receipt.json','diagnostic_reference_identity.json'):
        (root/name).write_bytes((previous/name).read_bytes())
    protocol=dict(old,sources={k:c.sha(v) for k,v in c.sources().items()},source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        recovery={'source_sha256':c.sha(Path(__file__)),'previous':str(previous.relative_to(ROOT)),
            'correction':'CPU argsort dim changed from positional to keyword; selector/runtime/scorer unchanged',
            'original_protocol_sha256':c.sha(previous/'protocol.json'),
            'qualified_receipt_sha256':c.sha(previous/'qualification/attempt001/final_complete.json'),
            'capture_receipt_sha256':c.sha(previous/'diagnostic/capture/attempt001/final_complete.json'),
            'zero_full_benchmark_requests_in_failed_attempt':True})
    c.write(root/'protocol.json',protocol);verify(root)


def verify(root):
    p=c.verify(root);a=p['recovery'];previous=ROOT/a['previous']
    assert a['source_sha256']==c.sha(Path(__file__))
    assert a['qualified_receipt_sha256']==c.sha(previous/'qualification/attempt001/final_complete.json')
    assert a['capture_receipt_sha256']==c.sha(previous/'diagnostic/capture/attempt001/final_complete.json')
    return p


def queue(root):
    p=verify(root);lease=ROOT/p['reservation'];identity=c.read(lease/'lease.json')
    env=dict(os.environ,**c.environment(lease),PYTHONPATH='src:.',PYTHONDONTWRITEBYTECODE='1');env.pop('CUDA_VISIBLE_DEVICES',None)
    phases=[('diagnostic',None,None)]+[('panel',arm,suite) for suite in c.CAPS for arm in c.ARMS]+[('report',None,None)]
    for phase,arm,suite in phases:
        verify(root)
        clients=[int(x) for x in c.control('get_client_list '+str(identity['mps_server_pid']),env).split() if x.isdigit()]
        assert not(set(clients)-{identity['keeper_pid']}),('concurrent MPS worker',clients)
        assert not(set(c.apps(identity['gpu_uuid']))-{identity['mps_server_pid'],identity['keeper_pid']})
        log=root/'private/logs'/f'{phase}_{suite or "none"}_{arm or "none"}.log';log.parent.mkdir(parents=True,exist_ok=True)
        args=[sys.executable,str(ROOT/'scripts/llada_refinement_campaign.py'),phase,str(root)]
        if arm:args+=['--arm',arm,'--suite',suite]
        with log.open('x') as f:
            start=time.time();child=subprocess.Popen(args,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
            c.state(root/'private/active_worker.json',dict(phase=phase,arm=arm,suite=suite,pid=child.pid,started=start))
            while child.poll() is None:time.sleep(30)
            code=child.returncode
        c.append(root/'worker_receipts.jsonl',dict(phase=phase,arm=arm,suite=suite,exit_code=code,seconds=time.time()-start))
        if code:
            c.write(root/'failed.json',dict(phase=phase,arm=arm,suite=suite,exit_code=code));raise RuntimeError('preserve failed attempt')
    c.write(root/'campaign_complete.json',dict(status='complete',requests=p['requests'],protocol_sha256=c.sha(root/'protocol.json')))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['prepare','queue']);a.add_argument('root',type=Path);a.add_argument('--previous',type=Path);x=a.parse_args()
    if x.mode=='prepare':prepare(x.root.resolve(),x.previous.resolve())
    else:queue(x.root.resolve())
