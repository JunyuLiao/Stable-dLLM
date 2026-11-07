"""Serial monitored native gates/timing for the frozen LLaDA kernel pilot."""
import argparse,datetime,json,os,subprocess,sys,threading,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.llada_value_native import verify,ARMS,write,read,rows,sha,append,state

def run(root):
    p=verify(root)
    active={'phase':'prelaunch','coordinator_pid':os.getpid()};stop=threading.Event()
    def monitor():
        while True:
            r=subprocess.run(['nvidia-smi'],capture_output=True,text=True,timeout=30)
            append(root/'private/health.jsonl',{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),**active,'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr})
            if stop.wait(900):return
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    try:
        qualification=ROOT/p.get('qualification_receipt','results/llada_value_kernel_20261107/qualification/attempt003/receipt.json')
        phases=[] if qualification.exists() else [('qualify',None)]
        if not p.get('capture_reuse'):phases.append(('capture',None))
        for phase,arm in [*phases,('states',None),*[('benchmark',a) for a in ARMS],('operators',None)]:
            while True:
                gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True)
                if not gpu.stdout.strip():break
                state(root/'private/waiting_for_gpu.json',{'phase':phase,'arm':arm,'pids':gpu.stdout.splitlines(),'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'policy':'protect other projects; no overlapping worker'})
                time.sleep(900)
            subprocess.run(['nvidia-smi'],check=True,stdout=subprocess.DEVNULL)
            if phase=='qualify':command=[sys.executable,str(ROOT/'scripts/llada_value_qualify.py'),str(qualification.parent)]
            elif phase=='operators':command=[sys.executable,str(ROOT/'scripts/llada_value_native_operators.py'),str(root)]
            else:
                assert read(qualification)['status']=='pass'
                command=[sys.executable,str(ROOT/'scripts/llada_value_native.py'),phase,str(root)]+(['--arm',arm] if arm else [])
            log=root/'private/logs'/f'{phase}_{arm or "gate"}.log';log.parent.mkdir(parents=True,exist_ok=True)
            with log.open('x') as stream:
                child=subprocess.Popen(command,cwd=ROOT,env=dict(os.environ,PYTHONPATH='src:.',PYTHONDONTWRITEBYTECODE='1'),stdout=stream,stderr=subprocess.STDOUT)
                active.update(phase=phase,arm=arm,worker_pid=child.pid);state(root/'private/active_worker.json',active);code=child.wait()
            assert code==0,('native worker failed',phase,arm,str(log.relative_to(root)))
        write(root/'generation_complete.json',{'status':'complete','arms':ARMS,'timed_requests':len(ARMS)*len(p['cohort'])*p['timed_repeats'],
            'protocol_sha256':sha(root/'protocol.json'),'source_frozen':True})
    except BaseException as exc:
        write(root/'failed.json',{'status':'failed','phase':active['phase'],'arm':active.get('arm'),'error':str(exc)});raise
    finally:stop.set();thread.join(timeout=35)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);args=parser.parse_args();run(args.root.resolve())
