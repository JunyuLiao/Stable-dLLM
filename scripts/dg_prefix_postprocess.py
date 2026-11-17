"""Wait for immutable generation, then score, clean-time, rescore and audit."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as c, dg_prefix_campaign as campaign
from scripts.gpu_reservation import environment,control,start_ticks

def main(root):
    private=root/'private';leaf=root/'postprocessing';leaf.mkdir(exist_ok=False)
    c.write(leaf/'binding.json',dict(source_sha256=c.sha(Path(__file__)),
        report_source_sha256=c.sha(ROOT/'scripts/dg_prefix_report.py'),
        timing_source_sha256=c.sha(ROOT/'scripts/dg_prefix_timing.py'),
        protocol_sha256=c.sha(root/'protocol.json'),frozen_before_scoring=True,
        timing_scope='AIME29 and HE127 seed42, FULL/allkept/half-mass/new arm; warm2 timed3'))
    c.write(private/'postprocessor_identity.json',dict(pid=os.getpid(),start_ticks=start_ticks(os.getpid())))
    try:
        while not (root/'generation_complete.json').exists():
            assert not (root/'failed.json').exists(),'generation coordinator failed'
            identity=c.read(root/'queue_binding.json')
            assert start_ticks(identity['pid'])==identity['start_ticks'],'generation coordinator disappeared'
            time.sleep(15)
        p=campaign.verify(root);env=dict(os.environ,**environment(ROOT/p['reservation']));env.pop('CUDA_VISIBLE_DEVICES',None)
        jobs=[('official_scoring',[sys.executable,'scripts/dg_prefix_report.py','score',str(root),str(leaf/'official_scoring/attempt001')])]
        for suite,newarm in campaign.ARM.items():
            for arm in ('dense_full_native_fix51994','allkept_global_sparse_consumer','mass_top_half_r4',newarm):
                jobs.append((f'timing/{suite}/{arm}',[sys.executable,'scripts/dg_prefix_timing.py',str(root),arm,suite,str(root/'timing'/suite/arm/'attempt001')]))
        jobs += [('independent_rescore',[sys.executable,'scripts/dg_prefix_report.py','score',str(root),str(leaf/'independent_scoring/attempt001')]),
                 ('audit',[sys.executable,'scripts/dg_prefix_report.py','audit',str(root),str(leaf/'audit/attempt001'),
                           '--score-a',str(leaf/'official_scoring/attempt001'),'--score-b',str(leaf/'independent_scoring/attempt001')]),
                 ('report',[sys.executable,'scripts/dg_prefix_report.py','report',str(root),str(root/'final_report/attempt001'),
                            '--score-a',str(leaf/'official_scoring/attempt001')])]
        for name,cmd in jobs:
            assert c.sha(ROOT/'scripts/dg_prefix_report.py')==c.read(leaf/'binding.json')['report_source_sha256']
            assert c.sha(ROOT/'scripts/dg_prefix_timing.py')==c.read(leaf/'binding.json')['timing_source_sha256']
            lease=c.read(ROOT/p['reservation']/'lease.json')
            clients=[int(x) for x in control('get_client_list '+str(lease['mps_server_pid']),env).split() if x.isdigit()]
            assert clients==[lease['keeper_pid']],('unexpected computational clients',clients)
            with (private/('post_'+name.replace('/','_')+'.log')).open('x') as log:
                worker=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
                c.state(private/'active_postprocessing.json',dict(stage=name,pid=worker.pid,start_ticks=start_ticks(worker.pid),coordinator_pid=os.getpid()))
                status=worker.wait()
            c.append(leaf/'worker_receipts.jsonl',dict(stage=name,exit_code=status,pid=worker.pid,time=time.time()))
            assert status==0,('postprocessing failure',name,status)
        c.write(leaf/'final_complete.json',dict(status='scored_timed_audited_report_ready',reservation_held_for_main_review=True,
            report_sha256=c.sha(root/'final_report/attempt001/README.md')))
    except BaseException as exc:
        c.write(leaf/'failed.json',dict(error=repr(exc),time=time.time()));raise

if __name__=='__main__':main(Path(sys.argv[1]).resolve())
