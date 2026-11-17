"""Requalify every final numerical path after the owned MPS service changed."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.gpu_reservation import environment,control,start_ticks
from scripts.dg_longbench_qualify import sha,write


def main(development,reservation,snapshot,binding):
    out=development/'qualification_recovery/attempt001';out.mkdir(parents=True,exist_ok=False)
    write(out/'identity.json',dict(pid=os.getpid(),start_ticks=start_ticks(os.getpid()),
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),reservation=str(reservation),binding_sha256=sha(binding),
        reason='new MPS service after preserved original fullD512 standalone illegal-address failure',primary_requests=0))
    try:
        baseline=development/'original_cumulative_profile/attempt003/final_complete.json'
        assert json.loads(baseline.read_text())['status']=='pass_standalone_D512_profile'
        jobs=[('full_first','FULL',development/'final_paths_full/attempt003',None),
              ('full_cross','FULL',development/'final_paths_full/attempt004',development/'final_paths_full/attempt003'),
              ('piecewise_first','PIECEWISE',development/'final_paths_piecewise/attempt003',None),
              ('piecewise_cross','PIECEWISE',development/'final_paths_piecewise/attempt004',development/'final_paths_piecewise/attempt003')]
        for name,mode,leaf,compare in jobs:
            lease=json.loads((reservation/'lease.json').read_text());env=dict(os.environ,**environment(reservation));env.pop('CUDA_VISIBLE_DEVICES',None)
            clients=[int(x) for x in control('get_client_list '+str(lease['mps_server_pid']),env).split() if x.isdigit()]
            assert not [x for x in clients if x!=lease['keeper_pid']]
            command=[sys.executable,str(snapshot/'scripts/dg_longbench_final_paths.py'),str(leaf),str(reservation),'--mode',mode,'--source-binding',str(binding)]
            if compare is not None:command+=['--compare',str(compare)]
            log=out/'private'/(name+'.log');log.parent.mkdir(exist_ok=True)
            with log.open('x') as f:
                child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
                with (out/'events.jsonl').open('a') as events:events.write(json.dumps(dict(event='start',name=name,pid=child.pid,start_ticks=start_ticks(child.pid),utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))+'\n')
                code=child.wait()
            with (out/'events.jsonl').open('a') as events:events.write(json.dumps(dict(event='exit',name=name,code=code,log_sha256=sha(log),utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))+'\n')
            assert code==0,(name,code,str(log))
            deadline=time.monotonic()+30
            while time.monotonic()<deadline:
                clients=[int(x) for x in control('get_client_list '+str(lease['mps_server_pid']),env).split() if x.isdigit()]
                if not [x for x in clients if x!=lease['keeper_pid']]:break
                time.sleep(.25)
            else:raise RuntimeError(('worker remained',clients))
        write(out/'final_complete.json',dict(status='pass_recovered_runtime_paths',reservation_sha256=sha(reservation/'lease.json'),
            source_binding_sha256=sha(binding),snapshot_receipt_sha256=sha(snapshot/'snapshot_receipt.json'),primary_requests=0,
            prior_service_results_kept_separate=True))
    except BaseException as e:
        write(out/'failure.json',dict(type=type(e).__name__,error=str(e),reservation_held=True,primary_requests=0));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('development',type=Path);p.add_argument('reservation',type=Path);p.add_argument('snapshot',type=Path);p.add_argument('binding',type=Path)
    a=p.parse_args();main(a.development.resolve(),a.reservation.resolve(),a.snapshot.resolve(),a.binding.resolve())
