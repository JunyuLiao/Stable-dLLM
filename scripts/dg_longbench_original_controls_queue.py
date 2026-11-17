"""Complete original-path controls sequentially after the final path queue."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.gpu_reservation import environment,control
from scripts.dg_longbench_qualify import sha,write


def main(development,reservation):
    out=development/'original_controls_queue/attempt001';out.mkdir(parents=True,exist_ok=False)
    write(out/'binding.json',dict(status='frozen_before_replays',source_sha256=sha(Path(__file__)),
        replay_source_sha256=sha(ROOT/'scripts/dg_longbench_historical_replay.py'),
        original_path_limit=12288,final_path_limit=131072,quality_used=False))
    try:
        waiting=development/'qualification_queue/attempt001'
        while not (waiting/'final_complete.json').exists():
            if (waiting/'failure.json').exists():raise RuntimeError(('qualification queue failed',json.loads((waiting/'failure.json').read_text())))
            time.sleep(10)
        for arm in ['dense_full_native_fix51994','dense_piecewise_native','allkept_global_sparse_consumer']:
            lease=json.loads((reservation/'lease.json').read_text());env=dict(os.environ,**environment(reservation));env.pop('CUDA_VISIBLE_DEVICES',None)
            clients=[int(x) for x in control('get_client_list '+str(lease['mps_server_pid']),env).split() if x.isdigit()]
            assert not [x for x in clients if x!=lease['keeper_pid']]
            leaf=development/'original_controls'/arm/'attempt001';log=out/'private'/(arm+'.log');log.parent.mkdir(exist_ok=True)
            with log.open('x') as f:
                result=subprocess.run([sys.executable,str(ROOT/'scripts/dg_longbench_historical_replay.py'),str(leaf),str(reservation),arm],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
            assert result.returncode==0,(arm,result.returncode,str(log))
            assert json.loads((leaf/'final_complete.json').read_text())['status']=='pass_original_frozen_control_output_and_all_counts'
            deadline=time.monotonic()+30
            while time.monotonic()<deadline:
                clients=[int(x) for x in control('get_client_list '+str(lease['mps_server_pid']),env).split() if x.isdigit()]
                if not [x for x in clients if x!=lease['keeper_pid']]:break
                time.sleep(.25)
            else:raise RuntimeError(('worker remained',clients))
        write(out/'final_complete.json',dict(status='pass_three_original_frozen_controls',requests=6,primary_requests=0,
            procedural_disclosure='These original12288-limit controls are rechecked before final primary freeze. Development128K/operator checks preceded this explicit three-control original-path replay, so the assignment first-order requirement was not followed literally; no primary accuracy or adaptive calibration occurred.'))
    except BaseException as e:
        write(out/'failure.json',dict(type=type(e).__name__,error=str(e),reservation_held=True));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('development',type=Path);p.add_argument('reservation',type=Path);a=p.parse_args();main(a.development.resolve(),a.reservation.resolve())
