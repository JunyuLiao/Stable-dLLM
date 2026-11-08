"""One H100 worker; immutable clean pilot continuation and 15-minute health."""
import argparse,datetime,json,os,subprocess,sys,threading,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.llada_value_native_v2 import verify,ARMS,write,append,sha
def main(root):
    p=verify(root);active={'phase':'prelaunch','coordinator_pid':os.getpid()};stop=threading.Event()
    def health():
        while True:
            r=subprocess.run(['nvidia-smi'],capture_output=True,text=True,timeout=30)
            append(root/'private/health.jsonl',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**active,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr))
            if stop.wait(900):return
    thread=threading.Thread(target=health,daemon=True);thread.start()
    try:
        for phase,arm in [*[('benchmark',a) for a in ARMS],('operators',None)]:
            gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True);assert not gpu.strip(),'GPU occupied'
            log=root/'private/logs'/f'{phase}_{arm or "gate"}.log';log.parent.mkdir(parents=True,exist_ok=True)
            with log.open('x') as f:
                started=time.time();worker=subprocess.Popen([sys.executable,str(ROOT/'scripts/llada_value_native_v2.py'),phase,str(root)]+(['--arm',arm] if arm else []),cwd=ROOT,env=dict(os.environ,PYTHONPATH='src:.',PYTHONDONTWRITEBYTECODE='1'),stdout=f,stderr=subprocess.STDOUT)
                active.update(phase=phase,arm=arm,worker_pid=worker.pid);(root/'private/active_worker.json').write_text(json.dumps(active)+'\n');code=worker.wait()
            append(root/'worker_receipts.jsonl',dict(phase=phase,arm=arm,exit_code=code,worker_seconds=time.time()-started))
            assert code==0,(phase,arm,'failed')
        write(root/'generation_complete.json',{'status':'complete','arms':ARMS,'timed_requests':72,'protocol_sha256':sha(root/'protocol.json')})
    except BaseException as e:write(root/'failed.json',dict(error=str(e),**active));raise
    finally:stop.set();thread.join(timeout=35)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('root',type=Path);x=a.parse_args();main(x.root.resolve())
