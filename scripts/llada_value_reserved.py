"""Run every matched native arm under the same persistent GPU reservation."""
import argparse,datetime,json,os,subprocess,sys,threading,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import llada_value_native_v2 as runner
from scripts import llada_value_native as base
from scripts.gpu_reservation import environment,control,apps
from scripts.llada_value_native import read,write,append,sha,ARMS
def sources():
    return {**runner.sources(),'reserved_runner':Path(__file__),'reservation_tool':ROOT/'scripts/gpu_reservation.py'}
def verify(root):
    p=read(root/'protocol.json');assert p['source_sha256']=={k:sha(v) for k,v in sources().items()},'source drift'
    for suite,digest in p['inputs'].items():assert sha(root/'private/data'/f'{suite}.json')==digest
    for name,r in p['model_files'].items():
        t=(root/'private/models/llada22'/name).stat();assert [t.st_size,t.st_mtime_ns]==r['stat']
    lease=ROOT/p['reservation']['root'];assert sha(lease/'enforcement_receipt.json')==p['reservation']['enforcement_sha256']
    return p
def prepare(root,previous,lease):
    old=read(previous/'protocol.json');root.mkdir(parents=True,exist_ok=False);(root/'private').mkdir()
    for name in ('models','compat','source','data'):(root/'private'/name).symlink_to((previous/'private'/name).resolve(),target_is_directory=True)
    for name in ('capture','native_states'):
        (root/name).mkdir();(root/name/'attempt001').symlink_to((previous/name/'attempt001').resolve(),target_is_directory=True)
    assert read(lease/'enforcement_receipt.json')['status']=='pass';environment(lease)
    p=dict(old,source_sha256={k:sha(v) for k,v in sources().items()},source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        reservation={'root':str(lease.relative_to(ROOT)),'enforcement_sha256':sha(lease/'enforcement_receipt.json'),'compute_mode':'EXCLUSIVE_PROCESS','runtime':'private MPS legacy v2; no SM partition, full device; persistent idle keeper','all_arms_same_runtime':True},
        preserved_prior_attempt=str(previous.relative_to(ROOT)),reinterpretation='fresh matched MPS controls; previous non-MPS timings remain separate')
    write(root/'protocol.json',p);verify(root)
def execute(root,phase,arm):
    runner.verify=verify;runner.base.verify=verify
    if phase=='benchmark':runner.benchmark(root,arm)
    else:
        from scripts import llada_value_native_operators as operators
        operators.verify=verify;operators.main(root)
def queue(root):
    p=verify(root);lease=ROOT/p['reservation']['root'];env=dict(os.environ,**environment(lease));env.pop('CUDA_VISIBLE_DEVICES',None)
    identity=read(lease/'lease.json');active={'phase':'prelaunch','coordinator_pid':os.getpid()};stop=threading.Event()
    def health():
        while True:
            n=subprocess.run(['nvidia-smi'],capture_output=True,text=True,timeout=30)
            append(root/'private/health.jsonl',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**active,returncode=n.returncode,stdout=n.stdout,stderr=n.stderr))
            if stop.wait(900):return
    thread=threading.Thread(target=health,daemon=True);thread.start()
    try:
        for phase,arm in [*[('benchmark',a) for a in ARMS],('operators',None)]:
            environment(lease)
            clients=[int(v) for v in control('get_client_list '+str(identity['mps_server_pid']),env).split() if v.isdigit()]
            assert not(set(clients)-{identity['keeper_pid']}),('other MPS client',clients)
            allowed={identity['mps_server_pid'],identity['keeper_pid']};assert not(set(apps(identity['gpu_uuid']))-allowed),'unrouted GPU process'
            log=root/'private/logs'/f'{phase}_{arm or "gate"}.log';log.parent.mkdir(parents=True,exist_ok=True)
            with log.open('x') as f:
                started=time.time();w=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),phase,str(root)]+(['--arm',arm] if arm else []),cwd=ROOT,env=dict(env,PYTHONPATH='src:.',PYTHONDONTWRITEBYTECODE='1'),stdout=f,stderr=subprocess.STDOUT)
                active.update(phase=phase,arm=arm,worker_pid=w.pid);(root/'private/active_worker.json').write_text(json.dumps(active)+'\n');code=w.wait()
            append(root/'worker_receipts.jsonl',dict(phase=phase,arm=arm,exit_code=code,worker_seconds=time.time()-started));assert code==0,(phase,arm,'failed')
        write(root/'generation_complete.json',dict(status='complete',arms=ARMS,timed_requests=72,protocol_sha256=sha(root/'protocol.json')))
    except BaseException as exc:write(root/'failed.json',dict(error=str(exc),**active));raise
    finally:stop.set();thread.join(timeout=35)
    # Reservation intentionally survives this family for iterative refinement.
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['prepare','queue','benchmark','operators']);a.add_argument('root',type=Path);a.add_argument('--previous',type=Path);a.add_argument('--lease',type=Path);a.add_argument('--arm',choices=ARMS);x=a.parse_args();root=x.root.resolve()
    if x.mode=='prepare':prepare(root,x.previous.resolve(),x.lease.resolve())
    elif x.mode=='queue':queue(root)
    else:execute(root,x.mode,x.arm)
