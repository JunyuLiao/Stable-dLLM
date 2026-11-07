"""Serial frozen operator probes after the initial native worker family exits."""
import argparse,datetime,hashlib,json,os,subprocess,sys,threading,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.llada_value_native import read,write,append,sha,sources
NAMES=['experiments/numerical_qk_reuse/'+n+'.py' for n in ('llada_value_eta','llada_value_cgate','llada_value_fa4_split')]+[
 'scripts/llada_value_eta_finite.py','scripts/llada_value_eta_qualify.py','scripts/llada_value_cgate_qualify.py','scripts/llada_value_fa4_split_qualify.py','scripts/llada_value_kernel_followups.py','scripts/llada_value_kernel_report.py']
def pins():return {**{str(p.relative_to(ROOT)):sha(p) for p in sources().values()},**{n:sha(ROOT/n) for n in NAMES}}
def prepare(root,base):
 root.mkdir(parents=True,exist_ok=False)
 write(root/'protocol.json',{'status':'frozen','base':str(base.relative_to(ROOT)),'base_protocol_sha256':sha(base/'protocol.json'),'capture_manifest_sha256':sha(base/'capture/attempt001/frames.jsonl'),'source_sha256':pins(),'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'scope':'independent operator probes only, no new model generation; preserve native base family','order':['eta_finite','eta_native_if_finite_pass','cgate_bitwise','fa4_held'],'gpu_workers':1,'monitor_seconds':900,'selection':'fixed historical thresholds; no accuracy tuning'})
def run(root):
 p=read(root/'protocol.json');assert p['source_sha256']==pins();base=ROOT/p['base']
 assert sha(base/'protocol.json')==p['base_protocol_sha256'] and sha(base/'capture/attempt001/frames.jsonl')==p['capture_manifest_sha256']
 # Wait without querying the GPU while the initial serial coordinator owns it.
 while not any((base/n).exists() for n in ('generation_complete.json','failed.json')):time.sleep(60)
 private=root/'private';private.mkdir();stop=threading.Event();active={'phase':'waiting_for_idle'}
 def monitor():
  while True:
   q=subprocess.run(['nvidia-smi'],capture_output=True,text=True,timeout=30)
   append(private/'health.jsonl',{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),**active,'returncode':q.returncode,'stdout':q.stdout,'stderr':q.stderr})
   if stop.wait(900):return
 thread=threading.Thread(target=monitor,daemon=True);thread.start();outcomes={}
 cases=[('eta_finite','scripts/llada_value_eta_finite.py',['eta_finite/attempt001']),
        ('eta_native','scripts/llada_value_eta_qualify.py',[str(base/'capture/attempt001'),'eta_native/attempt001','--all']),
        ('cgate_bitwise','scripts/llada_value_cgate_qualify.py',['cgate_bitwise/attempt001']),
        ('fa4_held','scripts/llada_value_fa4_split_qualify.py',['fa4_held/attempt001'])]
 try:
  for name,script,args in cases:
   assert p['source_sha256']==pins(),'source drift while queued'
   if name=='eta_native' and outcomes.get('eta_finite')!=0:outcomes[name]='skipped_after_finite_failure';continue
   while True:
    q=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True)
    if not q.stdout.strip():break
    write_status=private/'waiting_for_gpu.json';write_status.write_text(json.dumps({'phase':name,'pids':q.stdout.splitlines(),'time':time.time()})+'\n');time.sleep(900)
   args=[str(root/a) if not a.startswith('--') and not a.startswith('/') else a for a in args]
   log=private/f'{name}.log'
   with log.open('x') as stream:
    started=time.time();child=subprocess.Popen([sys.executable,str(ROOT/script),*args],cwd=ROOT,env=dict(os.environ,PYTHONPATH='src:.',PYTHONDONTWRITEBYTECODE='1'),stdout=stream,stderr=subprocess.STDOUT)
    active.update(phase=name,pid=child.pid);code=child.wait();outcomes[name]=code
   append(root/'worker_receipts.jsonl',{'phase':name,'exit_code':code,'worker_elapsed_seconds':time.time()-started,'source_pins_match':p['source_sha256']==pins()})
  if (base/'generation_complete.json').exists():
   output=base/'analysis001'
   assert not output.exists(),'report already exists'
   with (private/'base_report.log').open('x') as stream:
    outcomes['base_report']=subprocess.call([sys.executable,str(ROOT/'scripts/llada_value_kernel_report.py'),str(base),str(output)],cwd=ROOT,env=dict(os.environ,PYTHONPATH='src:.',PYTHONDONTWRITEBYTECODE='1'),stdout=stream,stderr=subprocess.STDOUT)
  assert p['source_sha256']==pins(),'source drift'
  write(root/'probes_finished.json',{'status':'complete' if all(v==0 for v in outcomes.values()) else 'complete_with_failures','outcomes':outcomes,'protocol_sha256':sha(root/'protocol.json'),'not_native_promotion':True})
 except BaseException as exc:
  write(root/'failed.json',{'error':str(exc),'outcomes':outcomes,'phase':active});raise
 finally:stop.set();thread.join(timeout=35)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('mode',choices=['prepare','run']);a.add_argument('root',type=Path);a.add_argument('--base',type=Path);x=a.parse_args()
 if x.mode=='prepare':prepare(x.root.resolve(),x.base.resolve())
 else:run(x.root.resolve())
