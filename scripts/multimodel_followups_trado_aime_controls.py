"""Fresh TraDo AIME controls and two follow-ups after historical replay drift.

User approved fresh native dense/all-kept controls on 2026-11-06. Old AIME
results remain separate; no historical gate is silently reclassified as passed.
"""
from __future__ import annotations
import argparse
import datetime
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import multimodel_followups as c,multimodel_followups_recovery as recovery


def sources():
    return {"runner":c.sha(Path(__file__)),"recovery":c.sha(Path(recovery.__file__)),
            "tests":c.sha(ROOT/'tests/test_multimodel_followup_recovery.py'),
            "spec":c.sha(ROOT/'docs/TRADO_AIME_FRESH_CONTROLS_20261106.md')}


def prepare(root,previous):
    assert not root.exists();root.mkdir(parents=True)
    for name in ('protocol.json','model_verification.json','historical_readonly_inventory.json',
                 'cpu_test_receipt.json','scorer_identity.json','pre_generation_identity_audit.json'):
        (root/name).write_bytes((previous/name).read_bytes())
    private=root/'private';private.mkdir()
    for name in ('models','source','compat','data'):
        (private/name).symlink_to((previous/'private'/name).resolve(),target_is_directory=True)
    c.write(root/'execution_amendment001.json',{
        'status':'frozen','source_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'source_sha256':sources(),'original_protocol_sha256':c.sha(root/'protocol.json'),
        'depends_on':str((previous/'independent_cgate_complete.json').relative_to(ROOT)),
        'user_authorization':'2026-11-06: Run fresh matched dense/all-kept AIME controls; preserve old results separately.',
        'model':'trado','suite':'aime26','cap':2000,'problems':30,'seeds':[42,43,44],
        'control_arms':['dense_native','allkept_fa4'],
        'variants':['blasst_cti','cgate_v2_cti'],'new_benchmark_requests':360,
        'historical_AIME_replay':'failed; old results immutable and separately labeled',
        'replacement_gate':'exact historical HumanEval all-kept replay plus two equal native AIME all-kept replays; new variants replay fresh AIME all-kept record exactly',
        'old_v31_v3a_aime_comparison':'historical exploratory reference only; no exact AIME trajectory replay claim',
        'calibration':'independent per variant, original count-only six-prompt development sample and target48-52%; no full-panel target retry',
        'sampler_runtime_model_input_scorer_caps_unchanged':True,'one_gpu_worker':True,'monitor_seconds':900})
    verify(root)


def verify(root):
    c.verify(root);a=c.read(root/'execution_amendment001.json')
    assert a['source_sha256']==sources(),'recovery source drift'
    assert a['original_protocol_sha256']==c.sha(root/'protocol.json')
    return a


def controls(root):
    verify(root);leaf=root/'controls/attempt001';assert not leaf.exists();leaf.mkdir(parents=True)
    os.environ.update(HF_MODULES_CACHE=str(root/'private/hf_modules'),TRITON_CACHE_DIR=str(root/'private/triton_cache'))
    attention,worker,_=c.modules('trado')
    selectors=c.load_local('control_followup_selectors',ROOT/'experiments/numerical_qk_reuse/multi_model_followup_selectors.py')
    blasst=c.load_local('control_followup_blasst',ROOT/'experiments/numerical_qk_reuse/multi_model_blasst.py')
    c.qualify(blasst,selectors,attention,leaf)
    h=worker.ModelHarness(root,'trado').load();h.runtime.arm='allkept_fa4'
    row=c.read(root/'private/data/trado/humaneval.json')[0]
    saved=next(r for r in c.historical_records('trado','humaneval') if r['id']==row['id'] and r['seed']==42)
    replay,_=worker.run_cell(h,row,2000,42)
    keys=('counts','output_sha256','output_tokens','prompt_sha256','prompt_tokens','finished','generation_cap')
    assert all(replay[k]==saved[k] for k in keys),'historical HumanEval control drift'
    data=c.read(root/'private/data/trado/aime26.json');row=min(data,key=lambda r:r['id']);repeats=[]
    for i in range(2):
        pub,priv=worker.run_cell(h,row,2000,42);repeats.append(pub)
        c.append(leaf/'qualification/aime_repeat_records.jsonl',pub)
        c.append(leaf/'qualification/private/aime_repeats.private.jsonl',priv)
    assert all(repeats[0][k]==repeats[1][k] for k in keys),'fresh AIME all-kept repeat drift'
    c.write(leaf/'qualification/control_receipt.json',{'status':'pass','historical_humaneval_exact':True,
        'aime_same_process_exact_repeats':True,'historical_aime_replay_pass':False,
        'aime_id':row['id'],'seed':42,'output_sha256':repeats[0]['output_sha256'],
        'output_tokens':repeats[0]['output_tokens']})
    calls=[];old_reset=h.runtime.reset;old_block=h.runtime.block
    def reset():old_reset();calls.clear()
    def block(start,end):
        if h.runtime.call_in_block:calls.append(h.runtime.call_in_block)
        old_block(start,end)
    h.runtime.reset,h.runtime.block=reset,block
    cells=[(r,s) for r in data for s in r['seeds']];assert len(cells)==90
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    ownership=time.time();allarms={}
    for arm in ('dense_native','allkept_fa4'):
        h.runtime.arm=arm;records=[]
        for shard in range(1,9):
            dest=leaf/'runs'/arm/f'shard{shard:03}/attempt001';part=[x for i,x in enumerate(cells) if i%8==shard-1]
            config={'model':'trado','suite':'aime26','arm':arm,'cap':2000,'shard':shard,'requests':len(part),
                'root_protocol_sha256':c.sha(root/'protocol.json'),'execution_amendment_sha256':c.sha(root/'execution_amendment001.json'),
                'manifest_sha256':c.sha(root/'private/data/trado/aime26.json'),'gpu_uuid':gpu,
                'model_revision':c.read(root/'protocol.json')['model_revisions']['trado'],'native_snapshot':c.PINS['trado']}
            c.write(dest/'config.json',config);started=time.time()
            for row,seed in part:
                pub,priv=worker.run_cell(h,row,2000,seed)
                assert sum([*calls,h.runtime.call_in_block])==pub['counts']['denoising_forwards']
                assert len(calls)+1==pub['counts']['canvases']
                assert pub['counts']['kept_tiles']==pub['counts']['eligible_tiles']
                pub.update(model='trado',suite='aime26',arm=arm,reference_scope='fresh_matched_controls_20261106',
                    native_safety_cap_canvases=0,root_protocol_sha256=config['root_protocol_sha256'],
                    execution_amendment_sha256=config['execution_amendment_sha256'],model_revision=config['model_revision'])
                c.append(dest/'records.jsonl',pub);c.append(dest/'private/generation.private.jsonl',dict(priv,model='trado',suite='aime26',arm=arm))
                records.append(pub);progress={'phase':'fresh_controls','arm':arm,'completed':len(records),'expected':90,'time':time.time()}
                c.state(root/'private/progress.json',progress);print(__import__('json').dumps(progress),flush=True)
            c.write(dest/'receipt.json',{'status':'pass','requests':len(part),'records_sha256':c.sha(dest/'records.jsonl'),
                'config_sha256':c.sha(dest/'config.json'),'gpu_worker_seconds':time.time()-started})
            c.write(dest/'final_complete.json',{'status':'complete','requests':len(part)})
        allarms[arm]=c.pool(records)
        c.write(leaf/f'{arm}_complete.json',{'status':'complete','requests':90,**allarms[arm]})
    c.write(leaf/'generation_complete.json',{'status':'complete','requests':180,'arms':allarms,'gpu_ownership_seconds':time.time()-ownership})


def fresh_records(root,model,suite,arm='allkept_fa4'):
    assert (model,suite,arm)==('trado','aime26','allkept_fa4')
    marker=root/'controls/attempt001/generation_complete.json';assert c.read(marker)['status']=='complete'
    return [r for path in (root/'controls/attempt001/runs/allkept_fa4').glob('shard*/attempt001/records.jsonl') for r in c.rows(path)]


def run(root):
    amendment=verify(root);active={'pid':os.getpid(),'phase':'waiting_for_independent_cgate'};stop=threading.Event()
    def health():
        while True:
            r=subprocess.run(['nvidia-smi'],capture_output=True,text=True,timeout=30)
            c.append(root/'private/health/gpu_health.jsonl',{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
                **active,'returncode':r.returncode,'nvidia_smi':r.stdout,'stderr':r.stderr})
            if stop.wait(900):return
    monitor=threading.Thread(target=health,daemon=True);monitor.start()
    try:
        while not (ROOT/amendment['depends_on']).exists():
            if stop.wait(30):return
        for mode,variant in (('controls',None),('panel','blasst_cti'),('panel','cgate_v2_cti')):
            target=root/'controls/attempt001/generation_complete.json' if mode=='controls' else root/'panels'/variant/'trado/aime26/attempt001/generation_complete.json'
            if target.exists():continue
            while True:
                r=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,timeout=30)
                if r.returncode==0 and not r.stdout.strip():break
                if stop.wait(900):return
            subprocess.run(['nvidia-smi'],check=True,stdout=subprocess.DEVNULL)
            command=[sys.executable,str(Path(__file__)),mode,str(root)]+(['--variant',variant] if variant else [])
            log=root/'private/logs'/f'{variant or mode}.log';log.parent.mkdir(parents=True,exist_ok=True)
            with log.open('x') as output:
                child=subprocess.Popen(command,cwd=ROOT,env=dict(os.environ,PYTHONPATH='src:.'),stdout=output,stderr=subprocess.STDOUT)
                active.update(phase=variant or mode,worker_pid=child.pid);c.state(root/'private/active_worker.json',active);code=child.wait()
            assert code==0,f'worker failed: {log.relative_to(root)}'
        c.write(root/'generation_complete.json',{'status':'complete','requests':360,'new_controls':180,'new_variant_requests':180,
            'old_results_preserved':True,'historical_replay_mismatch_disclosed':True})
    finally:stop.set();monitor.join(timeout=35)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run','controls','panel']);p.add_argument('root',type=Path)
    p.add_argument('--previous',type=Path);p.add_argument('--variant',choices=['blasst_cti','cgate_v2_cti']);a=p.parse_args();root=a.root.resolve()
    if a.mode=='prepare':prepare(root,a.previous.resolve())
    elif a.mode=='run':run(root)
    elif a.mode=='controls':controls(root)
    else:
        verify(root);recovery.patch_loader()
        c.historical_records=lambda model,suite,arm='allkept_fa4':fresh_records(root,model,suite,arm)
        c.panel(root,a.variant,'trado','aime26',1)
