"""Immutable fixed-prefix/dense-refresh follow-up to completed fresh Gemma."""
import argparse
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as base
from scripts.gpu_reservation import environment, start_ticks, control

OLD=ROOT/'results/diffusiongemma_fresh_methods_20261113/attempt004'
STUDY=ROOT/'results/diffusiongemma_prefix_dense_refresh_20261117'
ARM={'aime26':'mass_prefix_k1920_dense_refresh_r4','humaneval':'mass_prefix_k128_dense_refresh_r4'}

def sources():
    paths=[*base.sources(), 'scripts/dg_prefix_campaign.py','scripts/dg_prefix_qualify.py',
           'tests/test_dg_prefix_20261117.py','docs/DIFFUSIONGEMMA_PREFIX_DENSE_REFRESH_20261117.md',
           'scripts/dg_fresh_canonical.py','scripts/dg_fresh_score_canonical.py',
           *[str(p.relative_to(ROOT)) for p in (ROOT/'experiments/diffusiongemma_prefix_20261117').glob('*.py')]]
    return {p:base.sha(ROOT/p) for p in sorted(set(paths))}

def verify(root):
    p=base.read(root/'protocol.json')
    assert p['sources']==sources(),'source drift'
    old=base.read(OLD/'protocol.json')
    assert p['model_files']==old['model_files'] and p['inputs']==old['inputs']
    for suite,d in p['inputs'].items():
        assert base.sha(root/'private/pools'/suite/(suite+'_generation_manifest.json'))==d
    for f,d in p['model_files'].items():
        st=(base.MODEL/f).stat();assert [st.st_size,st.st_mtime_ns]==d['stat']
    environment(ROOT/p['reservation'])
    return p

def prepare(root):
    root.mkdir(parents=True,exist_ok=False);(root/'private').mkdir()
    (root/'private/pools').symlink_to(base.POOLS,target_is_directory=True)
    old=base.read(OLD/'protocol.json')
    for name,d in old['sources'].items():assert base.sha(ROOT/name)==d,('old source drift',name)
    for f,d in old['model_files'].items():assert base.sha(base.MODEL/f)==d['sha256'],('model drift',f)
    import importlib.metadata,importlib.util
    packages={n:importlib.metadata.version(n) for n in old['packages']}
    assert packages==old['packages'],packages
    site=Path(importlib.util.find_spec('vllm').origin).parent
    for name,d in old['upstream_sources'].items():assert base.sha(site/name)==d
    inventory={}
    for top in (OLD.parent,ROOT/'results/diffusiongemma_supervisor_review_20261117'):
        for parent,dirs,files in os.walk(top,followlinks=False):
            dirs[:]=[d for d in dirs if d!='__pycache__' and not Path(parent,d).is_symlink()]
            for f in files:
                path=Path(parent,f)
                if path.is_symlink():continue
                inventory[str(path.relative_to(ROOT))]=base.sha(path)
    # Include actual source-pool and inherited private generation bytes through
    # links; only paths and SHA256 values are public, never their contents.
    for suite in ARM:
        for path in (base.POOLS/suite).rglob('*'):
            if path.is_file():inventory[str(path.relative_to(ROOT))]=base.sha(path)
    base.write(root/'historical_inventory.json',inventory)
    p=dict(old)
    for name in ('inherited_panels','continuation','calibration_amendment'):p.pop(name,None)
    p.update(status='frozen_before_qualification',source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        sources=sources(),reservation=str((STUDY/'reservation/attempt001').relative_to(ROOT)),
        arms=list(ARM.values()),expected_full_requests=254,
        base_protocol_sha256=base.sha(OLD/'protocol.json'),base_completion_commit='d752f667',
        base_completion_sha256=base.sha(OLD/'final_complete.json'),
        supervisor_review_sha256=base.sha(ROOT/'results/diffusiongemma_supervisor_review_20261117/attempt001/README.md'),
        historical_inventory_sha256=base.sha(root/'historical_inventory.json'),
        calibration=dict(initial={},accuracy_used=False,full_retry=False,selection='fixed prefix quotas; no calibration'),
        followup=dict(prefix_tokens={'aime26':1920,'humaneval':128},optional_tiles={'aime26':30,'humaneval':2},
          mandatory='all eligible overlapping current canvas; boundary excluded from optional quota',
          score='unchanged fresh full-softmax tile mass, valid-row Q128 maximum, stable tile-index ties',
          refresh='calls1/5/9 or geometry invalidation: select sparse mask, consume all eligible tiles through unchanged fresh D512 consumer',
          held='next three calls: current QKV through saved sparse list; reset canvas/request',
          intervention='joint budget allocation and refresh output support; does not isolate either',
          accuracy_used=False,threshold_calibration=False),
        replay=dict(cells=[{'suite':s,'id':('aime26/01' if s=='aime26' else 'humaneval/0'),'seed':42,'arm':a}
                           for s in ARM for a in ('dense_full_native_fix51994','dense_piecewise_native','allkept_global_sparse_consumer')],
                    warmup='same first input twice; exact within-path repeat, then historical output and counts',
                    compares_native_to_allkept=False),
        independence='Limited follow-up imports validated completed fresh implementation; no October selector imports',
        reuse_provenance={s:{a:str((OLD/'panels'/s/a/'attempt001').relative_to(ROOT)) for a in old['arms']} for s in ARM})
    base.write(root/'protocol.json',p)
    base.write(root/'preparation_receipt.json',dict(status='pass',model_full_hashes_verified=len(p['model_files']),
        historical_files=len(inventory),packages=packages,protocol_sha256=base.sha(root/'protocol.json')))
    print('FROZEN',base.sha(root/'protocol.json'),flush=True)

def panel(root,suite):
    verify(root)
    assert base.read(root/'qualification/attempt001/final_complete.json')['status']=='pass'
    assert base.read(root/'replay/final_complete.json')['status']=='pass'
    src=inspect.getsource(base.panel)
    src=src.replace('from experiments.diffusiongemma_fresh_20261113 import native,runtime',
                    'from experiments.diffusiongemma_fresh_20261113 import native\n from experiments.diffusiongemma_prefix_20261117 import runtime')
    src=src.replace("not n.startswith('experiments.diffusiongemma_fresh_20261113')",
                    "not n.startswith(('experiments.diffusiongemma_fresh_20261113','experiments.diffusiongemma_prefix_20261117'))")
    src=src.replace("selection='closest pooled GLOBAL actual sparsity, mandatory included'",
                    "selection='fixed optional prefix quota; no threshold calibration'")
    ns=dict(vars(base),verify=verify)
    exec(compile(src,__file__+':fresh_panel_limited_adapter','exec'),ns)
    base.write(root/f'panel_source_binding_{suite}.json',dict(source='scripts/dg_fresh_campaign.py:panel',
        original_source_sha256=base.sha(Path(base.__file__)),
        transformed_source_sha256=base.hashlib.sha256(src.encode()).hexdigest(),
        modifications=['new runtime namespace','explicit two-namespace allowlist','fixed-budget calibration receipt label']))
    ns['panel'](root,ARM[suite],suite)

def replay(root,suite,arm):
    p=verify(root)
    os.environ.update(environment(ROOT/p['reservation']));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
    import torch
    from experiments.diffusiongemma_fresh_20261113 import native,runtime
    from vllm import SamplingParams
    leaf=root/'replay'/suite/arm/'attempt001';leaf.mkdir(parents=True,exist_ok=False)
    rt=runtime.Runtime(arm);integration=runtime.install(rt)
    llm=native.build('FULL' if arm=='dense_full_native_fix51994' else 'PIECEWISE')
    row=base.read(root/'private/pools'/suite/(suite+'_generation_manifest.json'))[0]
    history=[]
    for path in (OLD/'panels'/suite/arm/'attempt001/runs').glob('shard*/attempt001/records.jsonl'):
        history += [json.loads(line) for line in path.open() if line.strip()]
    expected=next(r for r in history if r['id']==row['id'] and r['seed']==42)
    receipts=[]
    for repeat in range(3):
        rng=base.actual_seed(suite,row['id'],42)
        base.random.seed(rng);base.np.random.seed(rng);torch.manual_seed(rng);torch.cuda.manual_seed_all(rng)
        rt.reset(len(row['prompt_tokens']));native.STATE.update(active=True,calls=[])
        t=time.time();resp=llm.generate([{'prompt_token_ids':row['prompt_tokens']}],SamplingParams(max_tokens=8192,temperature=1.),use_tqdm=False)[0].outputs[0]
        torch.cuda.synchronize();native.STATE['active']=False
        metrics=rt.finish();digest=base.hashlib.sha256(json.dumps(list(resp.token_ids)).encode()).hexdigest()
        receipt=dict(repeat=repeat,output_sha256=digest,T=len(resp.token_ids),counts=metrics['counts'],seconds=time.time()-t,
                     output_exact=digest==expected['output_sha256'],counts_exact=metrics['counts']==expected['counts'])
        base.append(leaf/'records.jsonl',receipt);receipts.append(receipt)
        assert receipt['output_exact'] and receipt['counts_exact'],('historical replay mismatch',suite,arm,repeat)
    base.write(leaf/'final_complete.json',dict(status='pass',requests=3,protocol_sha256=base.sha(root/'protocol.json'),
                historical_record_sha256=base.hashlib.sha256(json.dumps(expected,sort_keys=True).encode()).hexdigest(),integration=integration))

def queue(root):
    p=verify(root);leaf=root/'private';base.write(root/'queue_binding.json',dict(protocol_sha256=base.sha(root/'protocol.json'),pid=os.getpid(),start_ticks=start_ticks(os.getpid())))
    py=sys.executable
    jobs=[('qualification',[py,'scripts/dg_prefix_qualify.py',str(root)])]
    jobs += [(f'replay/{s}/{a}',[py,__file__,'replay',str(root),'--suite',s,'--arm',a]) for s in ARM for a in ('dense_full_native_fix51994','dense_piecewise_native','allkept_global_sparse_consumer')]
    jobs += [(f'panel/{s}',[py,__file__,'panel',str(root),'--suite',s]) for s in ARM]
    try:
        for name,cmd in jobs:
            if name.startswith('panel') and not (root/'replay/final_complete.json').exists():
                paths=list((root/'replay').glob('*/*/attempt001/final_complete.json'))
                assert len(paths)==6 and all(base.read(x)['status']=='pass' for x in paths)
                base.write(root/'replay/final_complete.json',dict(status='pass',cells=6,repeats=18,receipt_hashes={str(x.relative_to(root)):base.sha(x) for x in paths}))
            verify(root)
            lease=base.read(ROOT/p['reservation']/'lease.json');env=dict(os.environ,**environment(ROOT/p['reservation']));env.pop('CUDA_VISIBLE_DEVICES',None)
            clients=[int(x) for x in control('get_client_list '+str(lease['mps_server_pid']),env).split() if x.isdigit()]
            assert clients==[lease['keeper_pid']],('other MPS clients',clients)
            log=leaf/(name.replace('/','_')+'.log')
            with log.open('x') as f:
                worker=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT)
                base.state(leaf/'active_worker.json',dict(stage=name,pid=worker.pid,start_ticks=start_ticks(worker.pid),coordinator_pid=os.getpid(),log=str(log.relative_to(ROOT))))
                code=worker.wait()
            base.append(root/'worker_receipts.jsonl',dict(stage=name,pid=worker.pid,exit_code=code,time=time.time()))
            assert code==0,('worker failed',name,code)
        base.write(root/'generation_complete.json',dict(status='complete',requests=254,panels=2,protocol_sha256=base.sha(root/'protocol.json')))
    except BaseException as exc:
        base.write(root/'failed.json',dict(error=repr(exc),time=time.time()))
        raise

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','queue','panel','replay']);parser.add_argument('root',type=Path)
    parser.add_argument('--suite',choices=list(ARM));parser.add_argument('--arm');args=parser.parse_args();root=args.root.resolve()
    if args.mode=='prepare':prepare(root)
    elif args.mode=='queue':queue(root)
    elif args.mode=='panel':panel(root,args.suite)
    else:replay(root,args.suite,args.arm)
