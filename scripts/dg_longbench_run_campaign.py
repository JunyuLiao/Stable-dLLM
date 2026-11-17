"""Authorized continuation from qualification to complete cohort/report/release.

Fails closed, retains every failed attempt and never resumes automatically.
"""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.dg_longbench_qualify import sha,write
from scripts.gpu_reservation import environment,start_ticks,control


def main(development,root,reservation,coordinator_attempt):
    coordinator=development/'campaign_coordinator'/coordinator_attempt;coordinator.mkdir(parents=True,exist_ok=False)
    write(coordinator/'identity.json',dict(pid=os.getpid(),start_ticks=start_ticks(os.getpid()),
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),development=str(development),
        final_root=str(root),primary_generation_authorized=True,execution_order='StageA -> mass work freeze -> independent StageB -> report/audit/release'))
    env=dict(os.environ,**environment(reservation),DLM_CANONICAL_ROOT=str(ROOT));env.pop('CUDA_VISIBLE_DEVICES',None)
    def run(name,command):
        log=coordinator/'private'/(name+'.log');log.parent.mkdir(exist_ok=True)
        with log.open('x') as f:
            child=subprocess.Popen([sys.executable,*map(str,command)],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
            with (coordinator/'events.jsonl').open('a') as events:events.write(json.dumps(dict(event='start',name=name,pid=child.pid,start_ticks=start_ticks(child.pid),utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))+'\n')
            code=child.wait()
        with (coordinator/'events.jsonl').open('a') as events:events.write(json.dumps(dict(event='exit',name=name,code=code,log_sha256=sha(log),utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))+'\n')
        if code:raise RuntimeError((name,code,str(log.relative_to(development))))
    try:
        queue=development/'qualification_recovery/attempt001'
        while not (queue/'final_complete.json').exists():
            if (queue/'failure.json').exists():raise RuntimeError(('qualification failed',json.loads((queue/'failure.json').read_text())))
            time.sleep(15)
        lease=json.loads((reservation/'lease.json').read_text())
        clients=[int(x) for x in control('get_client_list '+str(lease['mps_server_pid']),env).split() if x.isdigit()]
        assert not [x for x in clients if x!=lease['keeper_pid']],'computational worker remains'
        qualification=development/'final_qualification/attempt002'
        run('seal_qualification',[ROOT/'scripts/dg_longbench_seal_qualification.py',development,qualification])
        run('freeze_final_protocol',[ROOT/'scripts/dg_longbench_freeze.py',development,root,reservation,qualification])
        # Prospectively commit the final protocol identity without private host
        # paths. The complete local protocol remains immutable and hash-bound.
        p=json.loads((root/'protocol.json').read_text());public=dict(status='frozen_before_primary_generation',
            protocol_sha256=sha(root/'protocol.json'),qualification_sha256=sha(qualification/'final_complete.json'),
            source_commit=p['source_commit'],sources=p['sources'],model_revision=p['model_revision'],
            input_manifest_sha256=p['input_manifest_sha256'],arms=p['arms'],primary_requests=4527,
            thinking=True,cap=8192,context=131072,mass_optional_prefix_tiles=128,mandatory_additional=True,
            adaptive_calibration_after_complete_mass_reference=True,refresh='selected support',reuse_calls=4,
            no_accuracy_parameter_selection=True)
        write(root/'generation_source_freeze.json',public)
        path=str((root/'generation_source_freeze.json').relative_to(ROOT))
        subprocess.run(['git','add','--',path],cwd=ROOT,check=True)
        staged=subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).splitlines()
        assert staged==[path],('unrelated staged paths; do not commit',staged)
        subprocess.run(['git','commit','-m','Freeze LongBench full503 primary protocol after final native qualification'],cwd=ROOT,check=True)
        execution=root/'private/execution'
        run('snapshot_execution',[ROOT/'scripts/dg_longbench_snapshot.py',execution,root/'protocol.json'])
        run('primary_pipeline',[execution/'scripts/dg_longbench_pipeline.py',root])
        run('final_report_and_owned_release',[execution/'scripts/dg_longbench_finish.py',root])
        assert json.loads((root/'final_complete.json').read_text())['status']=='complete_experiment_scored_audited_resource_released'
        write(coordinator/'final_complete.json',dict(status='complete_campaign_resource_released',
            final_root=str(root.relative_to(ROOT)),final_complete_sha256=sha(root/'final_complete.json'),supervisor_review_pending=True))
    except BaseException as exc:
        write(coordinator/'failure.json',dict(type=type(exc).__name__,error=str(exc),reservation_held=not (reservation/'released.json').exists(),
            primary_root_created=root.exists(),auto_retry=False));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('development',type=Path);p.add_argument('root',type=Path);p.add_argument('reservation',type=Path);p.add_argument('--coordinator-attempt',default='attempt001')
    a=p.parse_args();main(a.development.resolve(),a.root.resolve(),a.reservation.resolve(),a.coordinator_attempt)
