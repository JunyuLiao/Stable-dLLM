"""Serial diagnostic coordinator; never invokes the old nine-arm campaign."""
import argparse,os,subprocess,sys,time,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import llada_online_study as c
from scripts.gpu_reservation import environment,control,apps,start_ticks


def run(root,qualification_pid):
    p=c.verify(root);lease=ROOT/p['reservation'];ident=c.read(lease/'lease.json')
    c.write(root/'queue_binding.json',dict(status='frozen',source_sha256=c.sha(Path(__file__)),
       root_protocol_sha256=c.sha(root/'protocol.json'),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
       qualification_pid=qualification_pid,qualification_start_ticks=start_ticks(qualification_pid),
       order=[(s,a) for s in c.CAPS for a in c.CONTROLS],no_candidate_accuracy_selection=True,
       stop_after='all focused traces; candidate decisions require new source-bound amendment'))
    marker=root/'qualification/attempt001/final_complete.json'
    while not marker.exists():
        stat=Path(f'/proc/{qualification_pid}/stat')
        assert stat.exists(),'qualification exited without completion'
        raw=stat.read_text();assert raw[raw.rindex(')')+2:].split()[0]!='Z','qualification failed'
        time.sleep(30)
    assert c.read(marker)['all_replays_exact']
    env=dict(os.environ,**environment(lease),PYTHONPATH='src:.',PYTHONDONTWRITEBYTECODE='1');env.pop('CUDA_VISIBLE_DEVICES',None)
    for suite in c.CAPS:
        for arm in c.CONTROLS:
            c.verify(root)
            clients=[int(x) for x in control('get_client_list '+str(ident['mps_server_pid']),env).split() if x.isdigit()]
            while set(clients)-{ident['keeper_pid']}:
                time.sleep(2);clients=[int(x) for x in control('get_client_list '+str(ident['mps_server_pid']),env).split() if x.isdigit()]
            assert not(set(apps(ident['gpu_uuid']))-{ident['keeper_pid'],ident['mps_server_pid']})
            log=root/'private/logs'/f'trace_{suite}_{arm}.log';log.parent.mkdir(parents=True,exist_ok=True)
            with log.open('x') as f:
                start=time.time();w=subprocess.Popen([sys.executable,str(ROOT/'scripts/llada_online_study.py'),'trace',str(root),'--arm',arm,'--suite',suite],env=env,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
                c.state(root/'private/active_worker.json',dict(stage='trace',suite=suite,arm=arm,pid=w.pid,start_ticks=start_ticks(w.pid),started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
                code=w.wait()
            c.append(root/'worker_receipts.jsonl',dict(stage='trace',suite=suite,arm=arm,exit_code=code,worker_seconds=time.time()-start))
            if code:
                c.write(root/'failed.json',dict(suite=suite,arm=arm,exit_code=code));raise RuntimeError('preserve failed trace')
    c.write(root/'traces_complete.json',dict(status='complete',focused_seed42_requests=102,root_protocol_sha256=c.sha(root/'protocol.json'),
        further_causal_and_candidate_evaluation_pending=True,reservation_held=True))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('root',type=Path);a.add_argument('--qualification-pid',type=int,required=True);x=a.parse_args()
    run(x.root.resolve(),x.qualification_pid)
