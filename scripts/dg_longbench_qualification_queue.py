"""Finish owned sequential qualification after an already-running gate exits."""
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
    out=development/'qualification_queue/attempt001';out.mkdir(parents=True,exist_ok=False)
    write(out/'identity.json',dict(pid=os.getpid(),start_ticks=start_ticks(os.getpid()),started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        snapshot=str(snapshot),binding_sha256=sha(binding),one_computational_worker=True))
    def read(p):return json.loads(p.read_text())
    def event(data):
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**data))+'\n');f.flush()
    def idle():
        lease=read(reservation/'lease.json');env=dict(os.environ,**environment(reservation))
        clients=[int(x) for x in control('get_client_list '+str(lease['mps_server_pid']),env).split() if x.isdigit()]
        return not [x for x in clients if x!=lease['keeper_pid']]
    def wait_marker(leaf):
        while not (leaf/'final_complete.json').exists():
            if (leaf/'failure.json').exists():raise RuntimeError(('preserved qualification failure',str(leaf),read(leaf/'failure.json')))
            time.sleep(10)
        deadline=time.monotonic()+30
        while not idle():
            if time.monotonic()>deadline:raise RuntimeError('computational client did not exit after gate completion')
            time.sleep(.25)
    def job(name,script,args):
        assert idle(),'existing computational MPS client'
        log=out/'private'/(name+'.log');log.parent.mkdir(exist_ok=True)
        command=[sys.executable,str(snapshot/'scripts'/script),*map(str,args)]
        start=time.time()
        with log.open('x') as f:
            worker=subprocess.Popen(command,cwd=ROOT,env=dict(os.environ,**environment(reservation)),stdout=f,stderr=subprocess.STDOUT)
            event(dict(event='start',name=name,pid=worker.pid,start_ticks=start_ticks(worker.pid),command=command))
            code=worker.wait()
        event(dict(event='exit',name=name,code=code,seconds=time.time()-start,log_sha256=sha(log)))
        assert code==0,(name,code,str(log))
        deadline=time.monotonic()+30
        while not idle():
            if time.monotonic()>deadline:raise RuntimeError('computational client did not exit')
            time.sleep(.25)
    try:
        existing=development/'final_paths_piecewise/attempt001';wait_marker(existing)
        jobs=[('native_full_first','FULL',development/'final_paths_full/attempt001',None),
              ('native_full_cross_process','FULL',development/'final_paths_full/attempt002',development/'final_paths_full/attempt001'),
              ('piecewise_all_paths_cross_process','PIECEWISE',development/'final_paths_piecewise/attempt002',existing)]
        for name,mode,leaf,compare in jobs:
            args=[leaf,reservation,'--mode',mode,'--source-binding',binding]
            if compare is not None:args.extend(['--compare',compare])
            job(name,'dg_longbench_final_paths.py',args)
            assert read(leaf/'final_complete.json')['status']=='pass_final_paths'
        job('real_native_profile_revised_reference','dg_longbench_real_profile.py',[
            development/'real_profile/attempt002',reservation,development/'methods_native/attempt003/private/real_state.pt'])
        write(out/'final_complete.json',dict(status='pass_sequential_path_and_profile_jobs',
            snapshot_receipt_sha256=sha(snapshot/'snapshot_receipt.json'),source_binding_sha256=sha(binding),
            final_protocol_not_created=True,primary_generation=0,reservation_held=True))
    except BaseException as e:
        write(out/'failure.json',dict(type=type(e).__name__,error=str(e),primary_generation=0,reservation_held=True,auto_retry=False));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('development',type=Path);p.add_argument('reservation',type=Path);p.add_argument('snapshot',type=Path);p.add_argument('binding',type=Path)
    a=p.parse_args();main(a.development.resolve(),a.reservation.resolve(),a.snapshot.resolve(),a.binding.resolve())
