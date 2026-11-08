"""Reserve one worker at a time, check staging then matched native controls."""
import argparse,datetime,json,os,subprocess,sys,threading,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.llada_value_fast_native import verify,read,write,append,sha,ARMS
from scripts.gpu_reservation import environment,control,apps
def main(root):
    p=verify(root);parent=ROOT/p['parent_family']
    while not any((parent/n).exists() for n in ('generation_complete.json','failed.json')):time.sleep(30)
    lease=ROOT/p['reservation']['root'];identity=read(lease/'lease.json');env=dict(os.environ,**environment(lease));env.pop('CUDA_VISIBLE_DEVICES',None)
    stop=threading.Event();active={'phase':'prelaunch','coordinator_pid':os.getpid()}
    def health():
        while True:
            n=subprocess.run(['nvidia-smi'],capture_output=True,text=True,timeout=30)
            append(root/'private/health.jsonl',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**active,returncode=n.returncode,stdout=n.stdout,stderr=n.stderr))
            if stop.wait(900):return
    thread=threading.Thread(target=health,daemon=True);thread.start()
    try:
        for phase,arm in [('byte_gate',None),*[('benchmark',a) for a in ARMS]]:
            verify(root);clients=[int(v) for v in control('get_client_list '+str(identity['mps_server_pid']),env).split() if v.isdigit()]
            assert not(set(clients)-{identity['keeper_pid']}),('unexpected MPS client',clients)
            assert not(set(apps(identity['gpu_uuid']))-{identity['mps_server_pid'],identity['keeper_pid']}),'unrouted GPU process'
            script='llada_value_fast_gate.py' if phase=='byte_gate' else 'llada_value_fast_native.py'
            args=[str(root/'cuda_staging/attempt001'),str(root/'capture/attempt001')] if phase=='byte_gate' else ['benchmark',str(root),'--arm',arm]
            log=root/'private/logs'/f'{phase}_{arm or "gate"}.log';log.parent.mkdir(parents=True,exist_ok=True)
            with log.open('x') as f:
                started=time.time();w=subprocess.Popen([sys.executable,str(ROOT/'scripts'/script),*args],cwd=ROOT,env=dict(env,PYTHONPATH='src:.',PYTHONDONTWRITEBYTECODE='1'),stdout=f,stderr=subprocess.STDOUT)
                active.update(phase=phase,arm=arm,worker_pid=w.pid);(root/'private/active_worker.json').write_text(json.dumps(active)+'\n');code=w.wait()
            append(root/'worker_receipts.jsonl',dict(phase=phase,arm=arm,exit_code=code,worker_seconds=time.time()-started));assert code==0,(phase,arm,'failed')
        write(root/'generation_complete.json',dict(status='complete',arms=ARMS,timed_requests=len(ARMS)*len(p['cohort'])*p['timed_repeats'],protocol_sha256=sha(root/'protocol.json')))
    except BaseException as exc:write(root/'failed.json',dict(error=str(exc),**active));raise
    finally:stop.set();thread.join(timeout=35)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('root',type=Path);x=a.parse_args();main(x.root.resolve())
