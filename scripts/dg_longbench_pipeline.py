"""Sequential immutable StageA -> reference-work -> independent StageB pipeline."""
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
from scripts.dg_longbench_panel import STAGE_A,STAGE_B


def main(root):
    p=json.loads((root/'protocol.json').read_text());assert p['status']=='frozen_for_primary_generation'
    reservation=ROOT/p['reservation'];lease=json.loads((reservation/'lease.json').read_text())
    logroot=root/'private/coordinator';logroot.mkdir(parents=True,exist_ok=False)
    write(logroot/'identity.json',dict(pid=os.getpid(),start_ticks=start_ticks(os.getpid()),started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        protocol_sha256=sha(root/'protocol.json'),deployment=str(ROOT),reservation=str(reservation)))
    def append(name,data):
        with (root/name).open('a') as f:f.write(json.dumps(data)+'\n');f.flush();os.fsync(f.fileno())
    def job(name,script,args,gpu=False):
        env=dict(os.environ,**environment(reservation));env.pop('CUDA_VISIBLE_DEVICES',None)
        env.setdefault('DLM_CANONICAL_ROOT',str(ROOT))
        if gpu:
            clients=[int(x) for x in control('get_client_list '+str(lease['mps_server_pid']),env).split() if x.isdigit()]
            assert not [x for x in clients if x!=lease['keeper_pid']],('another computational MPS client',clients)
        command=[sys.executable,str(ROOT/'scripts'/script),*map(str,args)]
        path=logroot/(name.replace('/','_')+'.log');started=time.time()
        with path.open('x') as f:
            proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
            receipt=dict(name=name,pid=proc.pid,start_ticks=start_ticks(proc.pid),command=command,
                gpu_worker=gpu,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),log_sha256_pending=True)
            append('worker_receipts.jsonl',dict(event='start',**receipt))
            code=proc.wait()
        append('worker_receipts.jsonl',dict(event='exit',name=name,pid=proc.pid,exit_code=code,elapsed_seconds=time.time()-started,
            gpu_worker=gpu,log_sha256=sha(path),utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
        if code:
            write(root/'pipeline_failure.json',dict(name=name,exit_code=code,preserved_log=str(path.relative_to(root)),
                reservation_held=True,auto_retry=False))
            raise RuntimeError((name,code))
        # A terminated worker may leave its MPS client briefly visible.
        # Bound the cleanup wait and recheck identity; never signal another task.
        if gpu:
            deadline=time.monotonic()+30
            while time.monotonic()<deadline:
                clients=[int(x) for x in control('get_client_list '+str(lease['mps_server_pid']),env).split() if x.isdigit()]
                if not [x for x in clients if x!=lease['keeper_pid']]:break
                time.sleep(.25)
            else:raise RuntimeError(('MPS client did not exit',clients))
    def panel(arm,shard,phase):
        job(f'{phase}/{arm}/shard{shard+1:03}','dg_longbench_panel.py',[root,arm,shard,'--phase',phase],gpu=True)
    def scores(arm):
        job('score/'+arm,'dg_longbench_report.py',['score',root,root/'scoring'/arm/'attempt001','--arm',arm])
        job('independent_score/'+arm,'dg_longbench_independent_score.py',[root,arm,root/'scoring'/arm/'attempt002'])
    try:
        for phase in ['audit','clean']:
            for shard in range(p['shards']):
                for offset in range(len(STAGE_A)):panel(STAGE_A[(shard+offset)%len(STAGE_A)],shard,phase)
        for arm in STAGE_A:scores(arm)
        job('stage_A_audit','dg_longbench_audit.py',[root,root/'stage_A/audit/attempt001','--stage','A'])
        write(root/'stage_A/final_complete.json',dict(status='complete_scored_audited_clean_timing',primary_requests=2012,clean_requests=2012,
            protocol_sha256=sha(root/'protocol.json'),audit_sha256=sha(root/'stage_A/audit/attempt001/final_complete.json')))
        job('freeze_reference_work','dg_longbench_report.py',['reference',root,root/'reference_work.json'])
        for arm in STAGE_B:
            job('count_only_calibration/'+arm,'dg_longbench_calibrate.py',[root,arm],gpu=True)
            for phase in ['audit','clean']:
                for shard in range(p['shards']):panel(arm,shard,phase)
            scores(arm)
        job('all_cohort_audit','dg_longbench_audit.py',[root,root/'cohort_audit/attempt001','--stage','all'])
        job('tables','dg_longbench_report.py',['tables',root,root/'tables/attempt001'])
        write(root/'pipeline_complete.json',dict(status='all_primary_clean_scoring_audits_tables_complete',primary_requests=4527,clean_requests=4527,
            reference_work_sha256=sha(root/'reference_work.json'),audit_sha256=sha(root/'cohort_audit/attempt001/final_complete.json'),
            tables_sha256=sha(root/'tables/attempt001/final_complete.json'),reservation_held_for_final_reporting=True,supervisor_review_pending=True))
    except BaseException as exc:
        if not (root/'pipeline_failure.json').exists():write(root/'pipeline_failure.json',dict(type=type(exc).__name__,error=str(exc),reservation_held=True,auto_retry=False))
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();main(a.root.resolve())
