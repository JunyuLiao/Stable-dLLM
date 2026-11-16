"""One-GPU postprocessing for the immutable pause continuation."""
import argparse,datetime,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as c
from scripts.dg_fresh_continue import verify
from scripts.gpu_reservation import environment,control,apps,start_ticks


def run(root,out):
    p=verify(root);out.mkdir(parents=True,exist_ok=False);lease=ROOT/p['reservation'];owner=c.read(lease/'lease.json')
    env=dict(os.environ,**environment(lease),PYTHONPATH='src:.',PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',CUBLAS_WORKSPACE_CONFIG=':4096:8');env.pop('CUDA_VISIBLE_DEVICES',None)
    names=['dg_fresh_continue_post.py','dg_fresh_continue.py','dg_fresh_continue_audit.py','dg_fresh_score_canonical.py','dg_fresh_score.py',
        'dg_fresh_canonical.py','dg_fresh_result_tables_canonical.py','dg_fresh_result_tables.py','dg_fresh_clean_timing_strict.py',
        'dg_fresh_operator_diagnostic.py','dg_fresh_adapter_timing.py','dg_fresh_independent_audit_canonical.py','dg_fresh_independent_audit.py','dg_fresh_fairness_audit.py']
    hashes={str(Path('scripts')/n):c.sha(ROOT/'scripts'/n) for n in names}
    c.write(out/'protocol.json',dict(sources=hashes,root_protocol_sha256=c.sha(root/'protocol.json'),one_GPU_worker=True,health_seconds=900,canonical_decoding=True,original_record_protocols_retained=True,reservation_release=False))
    def idle():
        clients={int(x) for x in control('get_client_list '+str(owner['mps_server_pid']),env).split() if x.isdigit()}
        assert not clients-{owner['keeper_pid']};assert not set(apps(owner['gpu_uuid']))-{owner['keeper_pid'],owner['mps_server_pid']}
    def healthy(stage):c.append(out/'private/health.jsonl',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),stage=stage,nvidia_smi=subprocess.check_output(['nvidia-smi'],text=True)))
    last=0
    while not(root/'generation_complete.json').exists():
        assert not(root/'failed.json').exists(),'generation failure; preserve and stop'
        if time.time()-last>=900:healthy('waiting_for_generation');last=time.time()
        time.sleep(10)
    idle();verify(root)
    jobs=[('official_scoring',['scripts/dg_fresh_score_canonical.py',str(root),str(out/'official_scoring/attempt001')]),
        ('fairness_audit',['scripts/dg_fresh_continue_audit.py',str(root),str(out/'official_scoring/attempt001'),str(out/'fairness_audit/attempt001')]),
        ('tables',['scripts/dg_fresh_result_tables_canonical.py',str(root),str(out),str(out/'tables/attempt001')]),
        ('common_state',['scripts/dg_fresh_operator_diagnostic.py',str(root),str(out/'common_state/attempt001')]),
        ('adapter_timing',['scripts/dg_fresh_adapter_timing.py',str(root),str(out/'adapter_timing/attempt001')])]
    for suite in ('humaneval','aime26'):
        for arm in c.ARMS:jobs.append((suite+'_'+arm,['scripts/dg_fresh_clean_timing_strict.py',str(root),arm,suite,str(out/'clean_timing'/suite/arm/'attempt001')]))
    jobs.append(('independent_audit',['scripts/dg_fresh_independent_audit_canonical.py',str(root),str(out/'official_scoring/attempt001'),str(out/'independent_audit/attempt001')]))
    for stage,args in jobs:
        verify(root);idle()
        for relative,digest in hashes.items():assert c.sha(ROOT/relative)==digest,relative
        log=out/'private/logs'/(stage+'.log');log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('x') as stream:
            start=time.time();worker=subprocess.Popen([sys.executable,*args],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
            c.state(out/'private/active_worker.json',dict(stage=stage,pid=worker.pid,start_ticks=start_ticks(worker.pid),utc=datetime.datetime.now(datetime.timezone.utc).isoformat()));last=0
            while worker.poll() is None:
                if time.time()-last>=900:healthy(stage);last=time.time()
                time.sleep(10)
        c.append(out/'worker_receipts.jsonl',dict(stage=stage,exit_code=worker.returncode,worker_seconds=time.time()-start))
        if worker.returncode:
            c.write(out/'failed.json',dict(stage=stage,exit_code=worker.returncode,failed_leaf_preserved=True,reservation_held=True));raise RuntimeError('post stage failed, preserve all evidence')
    idle();c.write(out/'final_complete.json',dict(status='complete_postprocessing',reservation_held=True,report_publication_and_release_pending=True))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('root',type=Path);a.add_argument('out',type=Path);x=a.parse_args();run(x.root.resolve(),x.out.resolve())
