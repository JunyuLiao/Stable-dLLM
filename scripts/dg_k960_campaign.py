"""Source-bound AIME-only K960 follow-up; prior campaigns stay immutable."""
import argparse
import inspect
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as base,dg_prefix_campaign as parent
from scripts.dg_fresh_canonical import clone
from scripts.gpu_reservation import environment,start_ticks,control

OLD=parent.OLD
PREFIX=ROOT/'results/diffusiongemma_prefix_dense_refresh_20261117/attempt001'
STUDY=ROOT/'results/diffusiongemma_mass_k960_20261117'
ARM={'aime26':'mass_prefix_k960_dense_refresh_r4'}

def sources():
    paths=[*parent.sources(),*(str(p.relative_to(ROOT)) for p in (ROOT/'experiments/diffusiongemma_prefix_k960_20261117').glob('*.py')),
           'tests/test_dg_prefix_k960_20261117.py','docs/DIFFUSIONGEMMA_AIME_K960_20261117.md',
           'scripts/dg_k960_campaign.py','scripts/dg_k960_qualify.py','scripts/dg_k960_finish.py',
           'scripts/dg_prefix_report.py','scripts/dg_prefix_timing.py','scripts/dg_prefix_supplement.py','scripts/dg_prefix_publish.py',
           'scripts/dg_fresh_clean_timing_strict.py']
    return {p:base.sha(ROOT/p) for p in sorted(set(paths))}

def verify(root):
    p=base.read(root/'protocol.json');assert p['sources']==sources(),'source drift'
    for suite,d in p['inputs'].items():assert base.sha(root/'private/pools'/suite/(suite+'_generation_manifest.json'))==d
    for f,d in p['model_files'].items():
        st=(base.MODEL/f).stat();assert [st.st_size,st.st_mtime_ns]==d['stat']
    environment(ROOT/p['reservation']);return p

def prepare(root):
    root.mkdir(parents=True,exist_ok=False);(root/'private').mkdir();(root/'private/pools').symlink_to(base.POOLS,target_is_directory=True)
    prior=base.read(PREFIX/'protocol.json');original=base.read(OLD/'protocol.json')
    for f,d in prior['sources'].items():assert base.sha(ROOT/f)==d,('parent source drift',f)
    for f,d in prior['model_files'].items():assert base.sha(base.MODEL/f)==d['sha256'],('model drift',f)
    assert {n:importlib.metadata.version(n) for n in prior['packages']}==prior['packages']
    site=Path(importlib.util.find_spec('vllm').origin).parent
    for f,d in prior['upstream_sources'].items():assert base.sha(site/f)==d
    source=(ROOT/'experiments/diffusiongemma_prefix_20261117/runtime.py').read_text()
    revised=(ROOT/'experiments/diffusiongemma_prefix_k960_20261117/runtime.py').read_text()
    expected=source.replace("ARMS = {'mass_prefix_k1920_dense_refresh_r4': 1920,",
       "ARMS = {'mass_prefix_k960_dense_refresh_r4': 960,\n        'mass_prefix_k1920_dense_refresh_r4': 1920,").replace('prefix_tokens in (128, 1920)','prefix_tokens in (128, 960, 1920)')
    assert revised==expected,'unexpected runtime change'
    inventory={}
    for top in (OLD.parent,PREFIX.parent,ROOT/'results/diffusiongemma_supervisor_review_20261117',ROOT/'results/diffusiongemma_aime_fixed_budget_estimate_20261117'):
        for parentpath,dirs,files in os.walk(top,followlinks=False):
            dirs[:]=[d for d in dirs if d!='__pycache__' and not Path(parentpath,d).is_symlink()]
            for name in files:
                f=Path(parentpath,name)
                if not f.is_symlink():inventory[str(f.relative_to(ROOT))]=base.sha(f)
    for suite in ('aime26','humaneval'):
        for f in (base.POOLS/suite).rglob('*'):
            if f.is_file():inventory[str(f.relative_to(ROOT))]=base.sha(f)
    base.write(root/'historical_inventory.json',inventory)
    p=dict(prior)
    p.update(status='frozen_before_qualification',source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),sources=sources(),
        reservation=str((STUDY/'reservation/attempt001').relative_to(ROOT)),arms=list(ARM.values()),expected_full_requests=90,
        source_parent_protocol_sha256=base.sha(PREFIX/'protocol.json'),source_parent_completion_sha256=base.sha(PREFIX/'final_complete.json'),
        parent_generation_source_sha256=base.sha(ROOT/'experiments/diffusiongemma_prefix_20261117/runtime.py'),
        base_protocol_sha256=base.sha(OLD/'protocol.json'),base_completion_commit='d752f667',
        historical_inventory_sha256=base.sha(root/'historical_inventory.json'),
        followup=dict(prefix_tokens={'aime26':960},optional_tiles={'aime26':15},
            unchanged_parent_runtime_exact_except_arm_and_allowed_budget=True,
            refresh='full-support unchanged D512 consumer; calls1/5/9 and geometry invalidation; next3held sparse',
            mandatory='all eligible overlapping canvas tiles additional; wholly-prefix optional quota',
            target='about50% actual pooled GLOBAL denoising consumer tiles',
            budget_selection='count-only prior trajectory estimate, never accuracy; fixedK960, no subsequent adjustment',
            estimate_protocol_sha256=base.sha(ROOT/'results/diffusiongemma_aime_fixed_budget_estimate_20261117/attempt002/binding.json'),
            calibration=False,accuracy_used=False),
        replay=dict(cells=[dict(suite='aime26',id='aime26/01',seed=42,arm=a) for a in ('dense_full_native_fix51994','dense_piecewise_native','allkept_global_sparse_consumer')],repeats=3),
        numerical_runtime=original['numerical_runtime'])
    base.write(root/'protocol.json',p)
    base.write(root/'preparation_receipt.json',dict(status='pass',protocol_sha256=base.sha(root/'protocol.json'),
        full_checkpoint_hashes=len(p['model_files']),historical_files=len(inventory),runtime_diff_limited_to_K_and_arm=True,
        source_parent_protocol_sha256=p['source_parent_protocol_sha256']))
    print('FROZEN',base.sha(root/'protocol.json'),flush=True)

def panel(root):
    source=inspect.getsource(base.panel)
    source=source.replace('from experiments.diffusiongemma_fresh_20261113 import native,runtime',
        'from experiments.diffusiongemma_fresh_20261113 import native\n from experiments.diffusiongemma_prefix_k960_20261117 import runtime')
    source=source.replace("not n.startswith('experiments.diffusiongemma_fresh_20261113')",
        "not n.startswith(('experiments.diffusiongemma_fresh_20261113','experiments.diffusiongemma_prefix_k960_20261117'))")
    source=source.replace("selection='closest pooled GLOBAL actual sparsity, mandatory included'","selection='fixedK960 optional prefix, no threshold calibration'")
    assert base.read(root/'qualification/attempt001/final_complete.json')['status']=='pass'
    assert base.read(root/'replay/final_complete.json')['status']=='pass'
    base.write(root/'panel_binding.json',dict(original_source_sha256=base.sha(Path(base.__file__)),
        transformed_source_sha256=base.hashlib.sha256(source.encode()).hexdigest(),changes=['new runtime namespace','explicit namespace allowlist','fixed-budget label']))
    namespace=dict(vars(base),verify=verify);exec(compile(source,__file__+':panel','exec'),namespace)
    namespace['panel'](root,ARM['aime26'],'aime26')

def replay(root,arm):
    namespace=dict(vars(parent),verify=verify,OLD=OLD)
    exec(compile(inspect.getsource(parent.replay),__file__+':replay','exec'),namespace)
    namespace['replay'](root,'aime26',arm)

def run_job(root,name,command):
    p=verify(root);env=dict(os.environ,**environment(ROOT/p['reservation']));env.pop('CUDA_VISIBLE_DEVICES',None)
    lease=base.read(ROOT/p['reservation']/'lease.json')
    clients=[int(x) for x in control('get_client_list '+str(lease['mps_server_pid']),env).split() if x.isdigit()]
    assert clients==[lease['keeper_pid']],('unexpected compute clients',clients)
    with (root/'private'/(name.replace('/','_')+'.log')).open('x') as log:
        worker=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
        base.state(root/'private/active_worker.json',dict(stage=name,pid=worker.pid,start_ticks=start_ticks(worker.pid),coordinator_pid=os.getpid()))
        code=worker.wait()
    base.append(root/'worker_receipts.jsonl',dict(stage=name,pid=worker.pid,exit_code=code,time=time.time()))
    assert code==0,('worker failed',name,code)

def queue(root):
    base.write(root/'queue_binding.json',dict(pid=os.getpid(),start_ticks=start_ticks(os.getpid()),protocol_sha256=base.sha(root/'protocol.json')))
    try:
        run_job(root,'qualification',[sys.executable,'scripts/dg_k960_qualify.py',str(root)])
        for a in ('dense_full_native_fix51994','dense_piecewise_native','allkept_global_sparse_consumer'):
            run_job(root,'replay/'+a,[sys.executable,__file__,'replay',str(root),'--arm',a])
        receipts=list((root/'replay').glob('*/*/attempt001/final_complete.json'));assert len(receipts)==3
        base.write(root/'replay/final_complete.json',dict(status='pass',cells=3,requests=9,
            receipt_hashes={str(x.relative_to(root)):base.sha(x) for x in receipts}))
        run_job(root,'panel/aime26',[sys.executable,__file__,'panel',str(root)])
        base.write(root/'generation_complete.json',dict(status='complete',requests=90,panels=1,protocol_sha256=base.sha(root/'protocol.json')))
        run_job(root,'official_scoring',[sys.executable,'scripts/dg_k960_finish.py','score',str(root),str(root/'postprocessing/official_scoring/attempt001')])
        for a in ('dense_full_native_fix51994','allkept_global_sparse_consumer','mass_top_half_r4','mass_prefix_k1920_dense_refresh_r4',ARM['aime26']):
            run_job(root,'timing/'+a,[sys.executable,'scripts/dg_k960_finish.py','timing',str(root),str(root/'timing/aime26'/a/'attempt001'),'--arm',a])
        run_job(root,'independent_scoring',[sys.executable,'scripts/dg_k960_finish.py','score',str(root),str(root/'postprocessing/independent_scoring/attempt001')])
        run_job(root,'audit_report',[sys.executable,'scripts/dg_k960_finish.py','audit_report',str(root),str(root/'final_report/attempt001')])
        base.write(root/'pipeline_complete.json',dict(status='complete_ready_for_main_validation',reservation_held=True,requests=90))
    except BaseException as exc:
        base.write(root/'failed.json',dict(error=repr(exc),time=time.time()));raise

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','queue','panel','replay']);parser.add_argument('root',type=Path);parser.add_argument('--arm');a=parser.parse_args();r=a.root.resolve()
    if a.mode=='prepare':prepare(r)
    elif a.mode=='queue':queue(r)
    elif a.mode=='panel':panel(r)
    else:replay(r,a.arm)
