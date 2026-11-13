"""Serial H100 campaign launcher with immutable failures and health monitoring."""
import argparse,os,json,subprocess,sys,time,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as c
from scripts.gpu_reservation import environment,control,apps,start_ticks


def run(root):
 p=c.verify(root);lease=ROOT/p['reservation'];ident=c.read(lease/'lease.json');env=dict(os.environ,**environment(lease),PYTHONPATH='src:.',PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',CUBLAS_WORKSPACE_CONFIG=':4096:8');env.pop('CUDA_VISIBLE_DEVICES',None)
 order=[(suite,arm) for suite in ['humaneval','aime26'] for arm in c.ARMS]
 c.write(root/'queue_binding.json',dict(status='frozen',source_sha256=c.sha(Path(__file__)),root_protocol_sha256=c.sha(root/'protocol.json'),order=order,one_computational_worker=True,health_seconds=900))
 for suite,arm in order:
  c.verify(root);clients={int(x) for x in control('get_client_list '+str(ident['mps_server_pid']),env).split() if x.isdigit()};assert not clients-{ident['keeper_pid']},clients
  assert not set(apps(ident['gpu_uuid']))-{ident['keeper_pid'],ident['mps_server_pid']}
  leaf=root/'panels'/suite/arm/'attempt001';assert not leaf.exists(),'existing attempt cannot be overwritten'
  log=root/'private/logs'/f'{suite}_{arm}.log';log.parent.mkdir(parents=True,exist_ok=True)
  with log.open('x') as f:
   started=time.time();worker=subprocess.Popen([sys.executable,'scripts/dg_fresh_campaign.py','panel',str(root),'--suite',suite,'--arm',arm],env=env,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
   c.state(root/'private/active_worker.json',dict(suite=suite,arm=arm,pid=worker.pid,start_ticks=start_ticks(worker.pid),started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
   last=0.
   while worker.poll() is None:
    if time.time()-last>=900:
     output=subprocess.run(['nvidia-smi'],capture_output=True,text=True,check=True)
     c.append(root/'private/health.jsonl',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),suite=suite,arm=arm,pid=worker.pid,start_ticks=start_ticks(worker.pid),nvidia_smi=output.stdout,progress=c.read(root/'private/progress.json') if (root/'private/progress.json').exists() else None))
     last=time.time()
    time.sleep(10)
   code=worker.returncode
  c.append(root/'worker_receipts.jsonl',dict(suite=suite,arm=arm,exit_code=code,worker_seconds=time.time()-started))
  if code:
   c.write(root/'failed.json',dict(suite=suite,arm=arm,exit_code=code,reason='preserve failed panel and all completed shards; recovery requires new immutable binding'))
   raise RuntimeError('panel failed; no next arm launch')
  assert c.read(leaf/'final_complete.json')['status']=='complete'
 c.write(root/'generation_complete.json',dict(status='complete',requests=2286,panels=18,root_protocol_sha256=c.sha(root/'protocol.json'),official_scoring_audits_clean_timing_report_pending=True,reservation_held=True))

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('root',type=Path);x=a.parse_args();run(x.root.resolve())
