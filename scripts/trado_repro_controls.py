"""Source-bound numerical correction and fresh TraDo AIME controls.

Historical campaigns are read-only. The numerical adapter is a separate module
loaded by path so it cannot change the pinned historical package namespace.
"""
from __future__ import annotations
import argparse
from collections import Counter
import datetime
import hashlib
import importlib.util
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.longbench_multimodel import BASE,PINS,modules,read,rows,sha,write,append,state

NUMERICS=ROOT/'experiments/numerical_qk_reuse/trado_numerical_runtime.py'
SPEC=ROOT/'docs/TRADO_AIME_REPRODUCIBILITY_20261107.md'
DATA=ROOT/'results/current_tile_multimodel_20261103/attempt001/private/data/trado'
OLD=ROOT/'results/multimodel_followups_20261105/attempt005'
NORM=Path('/home/exouser/miniconda3/envs/ljy_dlm/lib/python3.12/site-packages/flash_attn/ops/triton/layer_norm.py')
MATCH=('output_sha256','output_tokens','counts','prompt_sha256','prompt_tokens','generation_cap','finished')
ARMS=('dense_native','allkept_fa4')


def local(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def sources():
    result={'runner':Path(__file__),'numerical_pin':NUMERICS,'spec':SPEC,
            'amendment001':ROOT/'docs/TRADO_AIME_REPRODUCIBILITY_AMENDMENT001_20261107.md',
            'tests':ROOT/'tests/test_trado_numerical_runtime.py',
            'loader':ROOT/'scripts/longbench_multimodel.py','norm_kernel':NORM,
            'native_sampler':BASE/'private/source/SDAR_generate.py',
            'scorer':ROOT/'scripts/v31_official.py','text_extraction':ROOT/'scripts/multi_model_score.py',
            'summary':ROOT/'scripts/current_tile_campaign_report.py',
            'warmup_qualification':ROOT/'scripts/multimodel_followups.py',
            'warmup_blasst':ROOT/'experiments/numerical_qk_reuse/multi_model_blasst.py',
            'warmup_selectors':ROOT/'experiments/numerical_qk_reuse/multi_model_followup_selectors.py',
            'diagnostic_source':ROOT/'scripts/trado_repro_diagnostic.py',
            'sdpa_diagnostic':ROOT/'scripts/trado_sdpa_diagnostic.py',
            'sdpa_import_side_effect':Path('/home/exouser/dyh/v31_env_20261005/lib/python3.12/site-packages/vllm/platforms/cuda.py')}
    snapshot=BASE/'private/execution'/PINS['trado']
    for name in ('multi_model_attention','multi_model_runtime','v27_fa4'):
        result[name]=snapshot/'experiments/numerical_qk_reuse'/f'{name}.py'
    result['worker']=snapshot/'scripts/multi_model_worker.py'
    import triton.runtime.autotuner
    result['triton_autotuner']=Path(triton.runtime.autotuner.__file__)
    return result


def versions():
    return {name:importlib.metadata.version(name) for name in ('torch','triton','nvidia-cutlass-dsl','safetensors')}


def validate_protocol(root):
    p=read(root/'protocol.json')
    assert p['source_sha256']=={k:sha(v) for k,v in sources().items()},'source drift'
    assert p['package_versions']==versions(),'numerical package version drift'
    assert p['input_sha256']=={s:sha(root/'private/data'/f'{s}.json') for s in ('aime26','humaneval')},'input drift'
    for name,meta in p['model_files'].items():
        stat=(root/'private/models/trado'/name).stat()
        assert [stat.st_size,stat.st_mtime_ns]==meta['stat'],'model changed'
    return p


def prepare(root):
    root.mkdir(parents=True,exist_ok=False);private=root/'private';private.mkdir()
    for name in ('models','source','compat'):
        (private/name).symlink_to((BASE/'private'/name).resolve(),target_is_directory=True)
    (private/'data').mkdir()
    for suite in ('aime26','humaneval'):
        (private/'data'/f'{suite}.json').symlink_to((DATA/f'{suite}.json').resolve())
    identity=read(BASE/'trado_model_identity.json');model_files={}
    for name,meta in identity['files'].items():
        path=private/'models/trado'/name
        assert sha(path)==meta['sha256'] and path.stat().st_size==meta['bytes'],('model mismatch',name)
        model_files[name]={'sha256':meta['sha256'],'stat':[path.stat().st_size,path.stat().st_mtime_ns]}
    inventory=read(OLD/'historical_readonly_inventory.json')
    for parent in (OLD,ROOT/'results/multimodel_followups_20261105/final_20261107/attempt001',
                   ROOT/'results/trado_aime_repro_20261107/attempt004'):
        for path in parent.rglob('*'):
            if path.is_file() and 'private' not in path.parts and path.suffix in ('.json','.jsonl','.csv','.md'):
                inventory[str(path.relative_to(ROOT))]=sha(path)
    assert all(sha(ROOT/name)==value for name,value in inventory.items()),'historical inventory mismatch'
    write(root/'historical_inventory.json',inventory)
    from scripts import v31_official as op
    _,scorer=op.aime_numeric_score()
    write(root/'protocol.json',{'status':'frozen','source_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'source_sha256':{k:sha(v) for k,v in sources().items()},'package_versions':versions(),
        'model_revision':identity['revision'],'snapshot':PINS['trado'],
        'model_files':model_files,'input_sha256':{s:sha(private/'data'/f'{s}.json') for s in ('aime26','humaneval')},
        'scorer':scorer,'variant':'trado_rmsnorm_w4_sdpa_flash_fixed_v2','arms':list(ARMS),'requests_per_arm':90,
        'cap':2000,'seed':[42,43,44],'cohort':'previously examined exploratory AIME26',
        'validation_cells':[['aime26/01',42],['aime26/01',43],['aime26/01',44],['aime26/15',42],['aime26/30',44]],
        'monitor_seconds':900,'sparse_arms_rerun':False,'historical_results_read_only':True,
        'historical_inventory_sha256':sha(root/'historical_inventory.json')})
    validate_protocol(root)


def harness(root,warm=False):
    p=validate_protocol(root)
    os.environ.update(HF_MODULES_CACHE=str(root/'private/hf_modules'),TRITON_CACHE_DIR=str(root/'private/triton_cache'))
    attention,worker,_=modules('trado')
    if warm:
        from scripts.multimodel_followups import qualify
        qualify(local('warm_blasst',sources()['warmup_blasst']),local('warm_selectors',sources()['warmup_selectors']),attention,root/'validation/warmup')
    h=worker.ModelHarness(root,'trado').load()
    pin=local('fixed_trado_numerics',NUMERICS)
    receipt=pin.pin_rmsnorm(expected_source_sha256=p['source_sha256']['norm_kernel'])
    h._fixed_sdpa_context=pin.sdpa_flash_context();h._fixed_sdpa_context.__enter__()
    receipt.update(runtime_variant=pin.RUNTIME_VARIANT,**pin.verify_sdpa_flash())
    return h,worker,pin,receipt


def operator(root):
    # Intervene only in this disposable process; benchmark processes install
    # the immutable singleton before their first model call.
    p=validate_protocol(root);os.environ['HF_MODULES_CACHE']=str(root/'private/hf_modules')
    attention,worker,_=modules('trado');h=worker.ModelHarness(root,'trado').load()
    import torch,triton
    from flash_attn.ops.triton import layer_norm as norm
    probe=ROOT/'results/trado_aime_repro_20261107/attempt002'
    cold=torch.load(probe/'cold_probe/private/trace.pt',weights_only=False)
    warm=torch.load(probe/'he_warm_probe/private/trace.pt',weights_only=False)
    checks=[];configs=(1,2,4,8,16,32)
    for suffix in ('input_layernorm','self_attn.q_norm'):
        name='model.layers.0.'+suffix
        x=cold['probes']['1:'+name]['input'][0].cuda();weight=h.model.get_submodule(name).weight
        assert torch.equal(x.cpu(),warm['probes']['1:'+name]['input'][0])
        ref=(x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+1e-6)*weight.float()).to(x.dtype)
        outputs={}
        for warps in configs:
            norm._layer_norm_fwd_1pass_kernel.configs=[triton.Config({},num_warps=warps)]
            y=norm.rms_norm_fn(x,weight,None,eps=1e-6);torch.cuda.synchronize()
            error=float((y.float()-ref.float()).norm()/ref.float().norm());assert error<.004
            outputs[warps]=y.detach().cpu()
            checks.append({'width':x.shape[-1],'rows':x.numel()//x.shape[-1],'warps':warps,
                'output_sha256':hashlib.sha256(y.cpu().view(torch.uint8).numpy().tobytes()).hexdigest(),
                'relative_fp32_error':error,'matches_cold':torch.equal(outputs[warps],cold['probes']['1:'+name]['output']),
                'matches_warm':torch.equal(outputs[warps],warm['probes']['1:'+name]['output'])})
        changed=int((outputs[1]!=outputs[4]).sum())
        if suffix.endswith('q_norm'):assert changed==3,'first divergence not reproduced by warp intervention'
        checks.append({'width':x.shape[-1],'one_vs_four_changed_values':changed})
    # Direct causal intervention: importing vLLM through FA4 changes the global
    # SDPA backend on exactly the same saved tensors, with no sampling involved.
    tensors=torch.load(ROOT/'results/trado_aime_repro_20261107/attempt005/sdpa_cold/private/sdpa.pt',weights_only=False)
    q,k,v=[tensors[n].cuda() for n in ('q','k','v')];kwargs={'is_causal':False,'scale':128**-.5,'enable_gqa':True}
    before=int(torch.ops.aten._fused_sdp_choice(q,k,v,**kwargs))
    y0=torch.nn.functional.scaled_dot_product_attention(q,k,v,**kwargs)
    attention.v27_fa4.load()
    after=int(torch.ops.aten._fused_sdp_choice(q,k,v,**kwargs))
    y1=torch.nn.functional.scaled_dot_product_attention(q,k,v,**kwargs)
    assert (before,after)==(3,1) and not torch.equal(y0,y1),'SDPA import intervention not reproduced'
    pin=local('operator_numerics',NUMERICS)
    with pin.sdpa_flash_context():
        pin.verify_sdpa_flash()
        y2=torch.nn.functional.scaled_dot_product_attention(q,k,v,**kwargs)
        assert torch.equal(y1,y2)
        ref=(q.float()@k.repeat_interleave(4,dim=1).float().transpose(-1,-2)*128**-.5).softmax(-1)@v.repeat_interleave(4,dim=1).float()
        error=float((y2.float()-ref).norm()/ref.norm());assert error<.004
    checks.append({'intervention':'FA4 import only','sdpa_before':before,'sdpa_after':after,
        'changed_values':int((y0!=y1).sum()),'max_abs_error':float((y0-y1).abs().max()),
        'explicit_flash_exact_to_post_import':True,'flash_relative_fp32_error':error})
    write(root/'operator_receipt.json',{'status':'pass','checks':checks,'source_sha256':p['source_sha256']['norm_kernel'],
        'intervention':'same input and same weights; launch warp count only','checkpoint_changed':False})


def worker(root,mode):
    p=validate_protocol(root);warm=mode=='check_warm'
    h,w,pin,receipt=harness(root,warm);data=read(root/'private/data/aime26.json');byid={r['id']:r for r in data}
    leaf=root/'validation'/mode if mode.startswith('check_') else root/'controls'
    leaf.mkdir(parents=True,exist_ok=False);write(leaf/'numerical_receipt.json',receipt)
    started=time.time()
    if warm:
        h.runtime.arm='allkept_fa4';pin.verify_rmsnorm();pin.verify_sdpa_flash()
        r,_=w.run_cell(h,read(root/'private/data/humaneval.json')[0],p['cap'],42)
        write(leaf/'he_warm_receipt.json',{k:r[k] for k in MATCH})
    cells=[(a,byid[q],s) for a in ARMS for q,s in p['validation_cells']]
    if mode=='check_warm':cells=list(reversed(cells))
    if mode=='benchmark':
        assert read(root/'validation/cross_process_receipt.json')['status']=='pass'
        cells=[(a,r,s) for a in ARMS for r in data for s in r['seeds']]
    records=[];refs={}
    if mode=='benchmark':refs={(r['arm'],r['id'],r['seed']):r for r in rows(root/'validation/check_cold/records.jsonl')}
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    for arm,row,seed in cells:
        h.runtime.arm=arm;pin.verify_rmsnorm();pin.verify_sdpa_flash()
        pub,priv=w.run_cell(h,row,p['cap'],seed)
        pin.verify_rmsnorm();pin.verify_sdpa_flash()
        assert pub['counts']['eligible_tiles']==pub['counts']['kept_tiles']
        key=(arm,row['id'],seed)
        if key in refs:assert all(pub[k]==refs[key][k] for k in MATCH),('full-panel exact replay',key)
        pub.update(model='trado',suite='aime26',arm=arm,numerical_variant=p['variant'],protocol_sha256=sha(root/'protocol.json'),
            model_revision=p['model_revision'],native_safety_cap_canvases=0)
        dest=leaf/arm/f'shard{data.index(row)//5+1:03}/attempt001' if mode=='benchmark' else leaf
        append(dest/'records.jsonl',pub);append(dest/'private/generation.private.jsonl',dict(priv,arm=arm))
        records.append(pub);progress={'phase':mode,'completed':len(records),'expected':len(cells),'arm':arm,'time':time.time()}
        state(root/'private/progress.json',progress);print(json.dumps(progress),flush=True)
    if mode=='benchmark':
        for dest in leaf.glob('*/shard*/attempt001'):
            write(dest/'receipt.json',{'status':'pass','records_sha256':sha(dest/'records.jsonl'),
                'protocol_sha256':sha(root/'protocol.json'),'gpu_uuid':gpu,'requests':len(rows(dest/'records.jsonl'))})
            write(dest/'final_complete.json',{'status':'complete'})
    write(leaf/'generation_complete.json',{'status':'complete','requests':len(records),'gpu_ownership_seconds':time.time()-started,
        'instrumented_gpu_seconds':sum(r['instrumented_seconds'] for r in records),'gpu_uuid':gpu})


def check(root):
    a={(r['arm'],r['id'],r['seed']):r for r in rows(root/'validation/check_cold/records.jsonl')}
    b={(r['arm'],r['id'],r['seed']):r for r in rows(root/'validation/check_warm/records.jsonl')}
    assert a.keys()==b.keys() and len(a)==10
    checks=[{'arm':k[0],'id':k[1],'seed':k[2],'matches':{f:a[k][f]==b[k][f] for f in MATCH}} for k in a]
    passed=all(all(x['matches'].values()) for x in checks)
    write(root/'validation/cross_process_receipt.json',{'status':'pass' if passed else 'fail','requests_per_process':len(a),
        'checks':checks,'different_process_order_and_warmup':True})
    assert passed,'cross-process reproducibility gate'


def report(root):
    p=validate_protocol(root);out=root/'analysis001';out.mkdir(exist_ok=False)
    from scripts import v31_official as op
    from scripts.multi_model_score import final_text
    from scripts.current_tile_campaign_report import aggregate,contrasts
    numeric,identity=op.aime_numeric_score();assert identity==p['scorer']
    dataset={r['id']:r for r in read(root/'private/data/aime26.json')};scored=[]
    for arm in ARMS:
        expected={(q,s) for q,r in dataset.items() for s in r['seeds']};seen=set()
        for shard in sorted((root/'controls'/arm).glob('shard*/attempt001')):
            pub=rows(shard/'records.jsonl');private=rows(shard/'private/generation.private.jsonl')
            assert read(shard/'receipt.json')['records_sha256']==sha(shard/'records.jsonl')
            assert read(shard/'final_complete.json')['status']=='complete' and len(pub)==len(private)
            for r,v in zip(pub,private):
                key=r['id'],r['seed'];assert key not in seen;seen.add(key)
                assert all(r[k]==v[k] for k in MATCH)
                assert hashlib.sha256(json.dumps(v['tokens']).encode()).hexdigest()==r['output_sha256']
                assert r['prompt_sha256']==hashlib.sha256(dataset[r['id']]['prompt'].encode()).hexdigest()
                score=numeric(final_text(v['text']),dataset[r['id']]['gold'])
                record=dict(r,quality=float(score['correct']));append(out/'scored_records.jsonl',record);scored.append(record)
        assert seen==expected and len(seen)==90
    summary={a:aggregate([r for r in scored if r['arm']==a]) for a in ARMS}
    for arm,x in summary.items():
        x['gpu_seconds']=sum(r['instrumented_seconds'] for r in scored if r['arm']==arm)
        x['per_seed']={str(s):sum(r['quality'] for r in scored if r['arm']==arm and r['seed']==s) for s in p['seed']}
    write(out/'summary.json',summary)
    write(out/'paired.json',contrasts([r for r in scored if r['arm']==ARMS[1]],[r for r in scored if r['arm']==ARMS[0]]))
    protected=read(root/'historical_inventory.json');assert sha(root/'historical_inventory.json')==p['historical_inventory_sha256']
    assert all(sha(ROOT/k)==v for k,v in protected.items()),'historical evidence changed'
    for name,meta in p['model_files'].items():assert sha(root/'private/models/trado'/name)==meta['sha256']
    # Public records have only the declared metadata/counts, never generated text.
    for path in [*out.glob('*.json*'),*root.glob('**/records.jsonl')]:
        if 'private' in path.parts:continue
        def privacy(x):
            if isinstance(x,dict):
                assert not set(x)&{'text','prompt','gold','tokens','token_ids','completion','answer'}
                for v in x.values():privacy(v)
            elif isinstance(x,list):
                for v in x:privacy(v)
        for record in rows(path) if path.suffix=='.jsonl' else [read(path)]:privacy(record)
    write(root/'final_audit.json',{'status':'pass','source_input_model_scorer_identity':True,'exact_shards_and_private_token_joins':180,
        'historical_files_unchanged':len(protected),'privacy':True,'cross_process_exact':10,'benchmark_replays_exact':10,
        'sparse_historical_comparisons':'not matched to this new numerical runtime'})
    write(root/'final_complete.json',{'status':'complete','requests':180,'summary_sha256':sha(out/'summary.json'),
        'audit_sha256':sha(root/'final_audit.json'),'protocol_sha256':sha(root/'protocol.json')})


def run(root):
    validate_protocol(root);stop=threading.Event();active={'phase':'prelaunch'}
    def health():
        while True:
            r=subprocess.run(['nvidia-smi'],capture_output=True,text=True,timeout=30)
            append(root/'private/health.jsonl',{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
                **active,'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr})
            if stop.wait(900):return
    monitor=threading.Thread(target=health,daemon=True);monitor.start()
    try:
        for mode in ('operator','check_cold','check_warm','benchmark'):
            if mode=='benchmark':check(root)
            r=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True)
            assert not r.stdout.strip(),'GPU occupied; do not overlap workers'
            subprocess.run(['nvidia-smi'],check=True,stdout=subprocess.DEVNULL)
            log=root/'private/logs'/f'{mode}.log';log.parent.mkdir(parents=True,exist_ok=True)
            with log.open('x') as stream:
                child=subprocess.Popen([sys.executable,str(Path(__file__)),mode,str(root)],cwd=ROOT,
                    env=dict(os.environ,PYTHONPATH='src:.',PYTHONDONTWRITEBYTECODE='1'),stdout=stream,stderr=subprocess.STDOUT)
                active.update(phase=mode,pid=child.pid);code=child.wait()
            assert code==0,f'{mode} failed; preserve this attempt and inspect its log'
        report(root)
    except BaseException as exc:
        write(root/'failed.json',{'status':'failed','error':str(exc),'phase':active['phase']});raise
    finally:stop.set();monitor.join(timeout=35)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','run','operator','check_cold','check_warm','benchmark','report'])
    parser.add_argument('root',type=Path);args=parser.parse_args();root=args.root.resolve()
    if args.mode=='prepare':prepare(root)
    elif args.mode=='operator':operator(root)
    elif args.mode=='run':run(root)
    elif args.mode=='report':report(root)
    else:worker(root,args.mode)
