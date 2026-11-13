"""Immutable calibration-only amendment; qualified selector/runtime unchanged."""
import argparse, copy, datetime, hashlib, inspect, os, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts import dg_fresh_campaign as c
from scripts.dg_fresh_count_search import next_log_parameter
from scripts.gpu_reservation import environment, control, apps, start_ticks


def verify(root):
    p = c.verify(root)
    for relative, digest in p['calibration_amendment']['sources'].items(): assert c.sha(ROOT / relative) == digest
    for item in p['inherited_panels']:
        source = ROOT / item['source']
        for relative, digest in item['public_inventory'].items(): assert c.sha(source / relative) == digest
    return p


def prepare(old, root):
    p = copy.deepcopy(c.verify(old)); root.mkdir(parents=True, exist_ok=False)
    (root / 'private').mkdir(); (root / 'private/pools').symlink_to((old / 'private/pools').resolve(), target_is_directory=True)
    p['calibration_amendment'] = dict(reason='Old one-sided bisection missed nonmonotonic native sparsity response; no accuracy generated or used',
        old_root=str(old.relative_to(ROOT)), old_protocol_sha256=c.sha(old / 'protocol.json'),
        search='seven fixed log offsets 0,+2,+4,+6,-2,-4,-6; then three count-only interval refinements; stop if48-52; choose closest measured count point',
        sources={str(f.relative_to(ROOT)):c.sha(f) for f in (Path(__file__),ROOT / 'scripts/dg_fresh_count_search.py')},
        selector_runtime_native_sampler_unchanged=True, old_v2_panel_preserved_not_overwritten=True)
    p['calibration']['search'] = p['calibration_amendment']['search']
    p['inherited_panels'] = []
    for arm in c.ARMS[:4]:
        source = old / 'panels/humaneval' / arm / 'attempt001'
        assert c.read(source / 'final_complete.json')['status'] == 'complete'
        inventory = {str(f.relative_to(source)):c.sha(f) for f in source.rglob('*') if f.is_file() and 'private' not in f.relative_to(source).parts}
        target = root / 'panels/humaneval' / arm / 'attempt001'; target.parent.mkdir(parents=True,exist_ok=True)
        target.symlink_to(source.resolve(),target_is_directory=True)
        p['inherited_panels'].append(dict(suite='humaneval',arm=arm,source=str(source.relative_to(ROOT)),
            root_protocol_sha256=c.sha(old / 'protocol.json'), public_inventory=inventory,
            verified_identity='same model/prompt/seed/cap/scorer/runtime/source; calibration search unused by these fixed controls'))
    p['source_commit'] = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    c.write(root / 'protocol.json',p)
    binding = copy.deepcopy(c.read(old / 'prelaunch_input_binding.json')); binding['protocol_sha256'] = c.sha(root / 'protocol.json')
    binding['inherited_input_binding_sha256'] = c.sha(old / 'prelaunch_input_binding.json')
    c.write(root / 'prelaunch_input_binding.json',binding)
    c.write(root / 'scorer_preflight.json',c.read(old / 'scorer_preflight.json'))
    print('new_protocol',c.sha(root / 'protocol.json'),flush=True)


def panel(root, arm, suite):
    verify(root)
    source = inspect.getsource(c.panel)
    old_initial = "initial=p['calibration']['initial'][arm];logparam=initial if arm=='blasst_cti_r4' else math.log(initial);low,high=logparam-12,logparam+12"
    new_initial = "initial=p['calibration']['initial'][arm];initial_log=initial if arm=='blasst_cti_r4' else math.log(initial);logparam=initial_log"
    old_update = "if sp<.5:low=logparam\n   else:high=logparam\n   logparam=(low+high)/2"
    new_update = "if trial<9:logparam=next_log_parameter(initial_log,trials)"
    assert source.count(old_initial) == source.count(old_update) == 1
    revised = source.replace(old_initial,new_initial).replace(old_update,new_update)
    assert revised.replace(new_initial,old_initial).replace(new_update,old_update) == source
    namespace = dict(c.panel.__globals__, verify=verify, next_log_parameter=next_log_parameter)
    exec(compile(revised,'<fresh_count_only_calibration_amendment>','exec'),namespace)
    c.write(root / 'private' / f'{suite}_{arm}_calibration_source_receipt.json',dict(
        original_panel_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        amended_panel_source_sha256=hashlib.sha256(revised.encode()).hexdigest(),
        exact_reversible_edits=['initial log search state','next log proposal after measured counts'],
        generation_native_sampler_selector_unchanged=True, accuracy_used=False))
    namespace['panel'](root,arm,suite)


def queue(root):
    p=verify(root);lease=ROOT / p['reservation'];identity=c.read(lease / 'lease.json')
    env=dict(os.environ,**environment(lease),PYTHONPATH='src:.',PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',CUBLAS_WORKSPACE_CONFIG=':4096:8');env.pop('CUDA_VISIBLE_DEVICES',None)
    inherited={(x['suite'],x['arm']) for x in p['inherited_panels']}
    order=[(suite,arm) for suite in ('humaneval','aime26') for arm in c.ARMS if (suite,arm) not in inherited]
    c.write(root / 'queue_binding.json',dict(source_sha256=c.sha(Path(__file__)),protocol_sha256=c.sha(root / 'protocol.json'),
        order=order,inherited_verified_panels=len(inherited),health_seconds=900,one_computational_worker=True))
    for suite,arm in order:
        verify(root)
        clients={int(x) for x in control('get_client_list '+str(identity['mps_server_pid']),env).split() if x.isdigit()}
        assert not clients-{identity['keeper_pid']}
        assert not set(apps(identity['gpu_uuid']))-{identity['keeper_pid'],identity['mps_server_pid']}
        assert not (root / 'panels' / suite / arm / 'attempt001').exists()
        log=root / 'private/logs' / (suite+'_'+arm+'.log');log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('x') as stream:
            started=time.time();worker=subprocess.Popen([sys.executable,str(Path(__file__)),'panel',str(root),'--suite',suite,'--arm',arm],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
            c.state(root / 'private/active_worker.json',dict(suite=suite,arm=arm,pid=worker.pid,start_ticks=start_ticks(worker.pid),started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
            last=0.
            while worker.poll() is None:
                if time.time()-last>=900:
                    gpu=subprocess.run(['nvidia-smi'],capture_output=True,text=True,check=True)
                    c.append(root / 'private/health.jsonl',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),suite=suite,arm=arm,pid=worker.pid,nvidia_smi=gpu.stdout));last=time.time()
                time.sleep(10)
        c.append(root / 'worker_receipts.jsonl',dict(suite=suite,arm=arm,exit_code=worker.returncode,worker_seconds=time.time()-started))
        if worker.returncode:
            c.write(root / 'failed.json',dict(suite=suite,arm=arm,exit_code=worker.returncode,preserved=True))
            raise RuntimeError('failed panel retained; no next launch')
        assert c.read(root / 'panels' / suite / arm / 'attempt001/final_complete.json')['status']=='complete'
    c.write(root / 'generation_complete.json',dict(status='complete',requests=2286,panels=18,inherited_verified_panels=4,
        protocol_sha256=c.sha(root / 'protocol.json'),reservation_held=True,scoring_audits_report_pending=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','panel','queue']);parser.add_argument('root',type=Path)
    parser.add_argument('--old',type=Path);parser.add_argument('--arm',choices=c.ARMS);parser.add_argument('--suite',choices=['aime26','humaneval'])
    a=parser.parse_args()
    if a.mode=='prepare':prepare(a.old.resolve(),a.root.resolve())
    elif a.mode=='panel':panel(a.root.resolve(),a.arm,a.suite)
    else:queue(a.root.resolve())
