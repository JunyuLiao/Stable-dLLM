"""CPU-only 900-second GPU/process/progress health receipts for the owned lease."""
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


def main(reservation,study):
    out=reservation/'private/task_health.jsonl'
    while not (reservation/'released.json').exists():
        try:
            lease=json.loads((reservation/'lease.json').read_text());env=dict(os.environ,**environment(reservation))
            clients=[int(x) for x in control('get_client_list '+str(lease['mps_server_pid']),env).split() if x.isdigit()]
            identities=[]
            for pid in clients:
                process=Path('/proc')/str(pid)
                try:identities.append(dict(pid=pid,start_ticks=start_ticks(pid),executable=os.readlink(process/'exe'),
                    args=[x.decode(errors='replace') for x in (process/'cmdline').read_bytes().split(b'\0') if x]))
                except (FileNotFoundError,ProcessLookupError):pass
            progress=[]
            for path in study.glob('attempt*/private/progress.json'):
                progress.append(dict(path=str(path.relative_to(study)),value=json.loads(path.read_text())))
            command=['nvidia-smi','--query-gpu=timestamp,uuid,compute_mode,utilization.gpu,memory.used,temperature.gpu,ecc.errors.uncorrected.volatile.total','--format=csv']
            query=subprocess.run(command,capture_output=True,text=True,timeout=30)
            r=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),status='health',lease_pid=lease['pid'],
                lease_start_ticks=lease['pid_start_ticks'],clients=identities,progress=progress,
                nvidia_smi=query.stdout,nvidia_error=query.stderr,query_exit=query.returncode)
        except BaseException as exc:
            r=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),status='health_error',type=type(exc).__name__,error=str(exc))
        with out.open('a') as f:f.write(json.dumps(r)+'\n');f.flush()
        deadline=time.monotonic()+900
        while time.monotonic()<deadline and not (reservation/'released.json').exists():time.sleep(min(30,max(.01,deadline-time.monotonic())))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('reservation',type=Path);p.add_argument('study',type=Path);a=p.parse_args()
    main(a.reservation.resolve(),a.study.resolve())
