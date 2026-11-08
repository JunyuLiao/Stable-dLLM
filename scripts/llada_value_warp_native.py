"""Fresh native attempt for qualified warp admission, preserving prior families."""
import argparse,datetime,json,os,subprocess,sys,threading,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import llada_value_fast_native as fast,llada_value_native_v2 as runner,llada_value_native as base
from scripts.llada_value_native import read,write,append,sha,local
from scripts.gpu_reservation import environment,control,apps
ARMS=['online_allkept','online_v2_cti','online_cgate']
def sources():
    p=fast.sources();p['warp_native']=Path(__file__)
    for n in ('llada_value_runtime_warp','llada_value_admit_warp','llada_value_eta'):p[n]=ROOT/'experiments/numerical_qk_reuse'/f'{n}.py'
    p['warp_finite']=ROOT/'scripts/llada_value_warp_finite.py';return p
def verify(root):
    p=read(root/'protocol.json');assert p['source_sha256']=={k:sha(v) for k,v in sources().items()},'source drift'
    for suite,d in p['inputs'].items():assert sha(root/'private/data'/f'{suite}.json')==d
    for name,r in p['model_files'].items():
        s=(root/'private/models/llada22'/name).stat();assert [s.st_size,s.st_mtime_ns]==r['stat']
    for path,d in p['qualification'].items():assert sha(ROOT/path)==d
    environment(ROOT/p['reservation']['root']);return p
def prepare(root,previous):
    old=fast.verify(previous);assert read(previous/'generation_complete.json')['status']=='complete'
    qualifications=['results/llada_value_kernel_20261108/warp_admit/attempt002/receipt.json','results/llada_value_kernel_20261108/warp_finite/attempt001/receipt.json','results/llada_value_kernel_20261108/warp_finite/attempt001/extended_receipt.json']
    assert all(read(ROOT/p)['status']=='pass' for p in qualifications)
    root.mkdir(parents=True,exist_ok=False);(root/'private').mkdir()
    for n in ('models','compat','source','data'):(root/'private'/n).symlink_to((previous/'private'/n).resolve(),target_is_directory=True)
    for n in ('capture','native_states'):
        (root/n).mkdir();(root/n/'attempt001').symlink_to((previous/n/'attempt001').resolve(),target_is_directory=True)
    controls={a:{'root':str(previous.relative_to(ROOT)),'marker_sha256':sha(previous/'benchmark'/a/'attempt001/final_complete.json'),'records_sha256':sha(previous/'benchmark'/a/'attempt001/records.jsonl')} for a in ('allkept_fa4','dense_flash')}
    p=dict(old,arms=ARMS,source_sha256={k:sha(v) for k,v in sources().items()},source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),qualification={p:sha(ROOT/p) for p in qualifications},control_reuse=controls,
        runtime='same KV staging/short refresh/FA4 held/native C-gate; long refresh uses packed-GQA discovery, exact producer mass and one-lane-per-query admission',previous_family=str(previous.relative_to(ROOT)))
    write(root/'protocol.json',p);verify(root)
def benchmark(root,arm):
    verify(root);original=fast.local
    fast.local=lambda n:local('llada_value_runtime_warp') if n=='llada_value_runtime_fast' else original(n)
    fast.verify=verify;runner.verify=verify;base.verify=verify;base.harness=fast.harness
    runner.benchmark(root,arm)
def queue(root):
    p=verify(root);lease=ROOT/p['reservation']['root'];identity=read(lease/'lease.json');env=dict(os.environ,**environment(lease));env.pop('CUDA_VISIBLE_DEVICES',None)
    stop=threading.Event();active={'coordinator_pid':os.getpid()}
    def health():
        while True:
            n=subprocess.run(['nvidia-smi'],capture_output=True,text=True,timeout=30)
            append(root/'private/health.jsonl',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**active,returncode=n.returncode,stdout=n.stdout,stderr=n.stderr))
            if stop.wait(900):return
    t=threading.Thread(target=health,daemon=True);t.start()
    try:
        for arm in ARMS:
            verify(root);clients=[int(v) for v in control('get_client_list '+str(identity['mps_server_pid']),env).split() if v.isdigit()]
            assert not(set(clients)-{identity['keeper_pid']}),'other MPS client'
            assert not(set(apps(identity['gpu_uuid']))-{identity['mps_server_pid'],identity['keeper_pid']}),'other CUDA process'
            log=root/'private/logs'/f'{arm}.log';log.parent.mkdir(parents=True,exist_ok=True)
            with log.open('x') as stream:
                started=time.time();w=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'benchmark',str(root),'--arm',arm],cwd=ROOT,env=dict(env,PYTHONPATH='src:.',PYTHONDONTWRITEBYTECODE='1'),stdout=stream,stderr=subprocess.STDOUT)
                active.update(phase='benchmark',arm=arm,worker_pid=w.pid);(root/'private/active_worker.json').write_text(json.dumps(active)+'\n');code=w.wait()
            append(root/'worker_receipts.jsonl',dict(arm=arm,exit_code=code,worker_seconds=time.time()-started));assert code==0,(arm,'failed')
        write(root/'generation_complete.json',dict(status='complete',arms=ARMS,timed_requests=36,protocol_sha256=sha(root/'protocol.json')))
    except BaseException as e:write(root/'failed.json',dict(error=str(e),**active));raise
    finally:stop.set();t.join(timeout=35)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','benchmark','queue']);p.add_argument('root',type=Path);p.add_argument('--previous',type=Path);p.add_argument('--arm',choices=ARMS);a=p.parse_args();root=a.root.resolve()
    if a.mode=='prepare':prepare(root,a.previous.resolve())
    elif a.mode=='queue':queue(root)
    else:benchmark(root,a.arm)
