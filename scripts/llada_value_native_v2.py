"""Source-frozen continuation of LLaDA kernel validation; historical runs intact."""
import argparse,hashlib,inspect,json,os,subprocess,sys,time,types
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import llada_value_native as base
from scripts.llada_value_native import read,rows,write,append,sha,local,ARMS

def sources():
    p=base.sources();p['continuation']=Path(__file__)
    p['compile_gate']=ROOT/'scripts/llada_value_compile_gate.py'
    p['queue']=ROOT/'scripts/llada_value_native_v2_queue.py'
    return p

def verify(root):
    p=read(root/'protocol.json');assert p['source_sha256']=={k:sha(v) for k,v in sources().items()},'source drift'
    for suite,digest in p['inputs'].items():assert sha(root/'private/data'/f'{suite}.json')==digest
    for name,r in p['model_files'].items():
        t=(root/'private/models/llada22'/name).stat();assert [t.st_size,t.st_mtime_ns]==r['stat']
    old=ROOT/p['qualification_reuse']['root']
    for key,path in p['qualification_reuse']['receipts'].items():assert sha(old/key)==path
    return p

def prepare(root,previous):
    old=read(previous/'protocol.json');root.mkdir(parents=True,exist_ok=False);(root/'private').mkdir()
    for name in ('models','compat','source','data'):(root/'private'/name).symlink_to((previous/'private'/name).resolve(),target_is_directory=True)
    (root/'capture').mkdir();(root/'capture/attempt001').symlink_to((previous/'capture/attempt001').resolve(),target_is_directory=True)
    (root/'native_states').mkdir();(root/'native_states/attempt001').symlink_to((previous/'native_states/attempt001').resolve(),target_is_directory=True)
    required=['llada_value_online','llada_value_window','llada_value_reuse','llada_value_runtime','reference_cti','reference_cgate','native_observers',*[k for k in old['source_sha256'] if k.startswith('pinned_')]]
    assert all(old['source_sha256'][n]==sha(sources()[n]) for n in required),'qualified kernels changed'
    assert read(previous/'native_states/attempt001/final_complete.json')['mask_mismatches']==0
    p=dict(old,source_sha256={k:sha(v) for k,v in sources().items()},source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        qualification_reuse={'root':str(previous.relative_to(ROOT)),'receipts':{k:sha(previous/k) for k in ['native_states/attempt001/final_complete.json','native_states/attempt001/records.jsonl','protocol.json']},'unchanged_sources':required},
        compile_gate='JITFunction._do_compile plus CuTe compile entry and CUDAGraph.capture_begin',gpu_monitor_seconds=900,
        resumed_after='attempt003 counter API failure; no original clean timing requests')
    write(root/'protocol.json',p);verify(root)

def install_base(root):
    p=verify(root);base.verify=verify
    return p

def benchmark(root,arm):
    p=install_base(root);leaf=root/'benchmark'/arm/'attempt001';leaf.mkdir(parents=True,exist_ok=False)
    h,worker,attention,opt=base.harness(root,arm)
    if arm.startswith('reference'):opt=base.DeferredReference(h);write(leaf/'deferred_reference_receipt.json',opt.receipt)
    import torch
    from scripts.llada_value_compile_gate import Gate
    from torch.nn.attention import sdpa_kernel,SDPBackend
    with Gate() as gate,sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for cell in p['cohort']:
            row=next(r for r in read(root/'private/data'/f"{cell['suite']}.json") if r['id']==cell['id'])
            if 'v2' in arm or 'cgate' in arm:h.runtime.threshold=p['thresholds']['cgate' if 'cgate' in arm else 'v2'][cell['suite']]
            warm=h.generate(row['prompt'],cell['cap'],cell['seed'],answer_prefix=row.get('answer_prefix',''))
            torch.cuda.synchronize()
            if opt:opt.finish_audit()
            warm_hash=hashlib.sha256(json.dumps(warm['tokens']).encode()).hexdigest()
            if arm=='allkept_fa4':
                controls=[r for r in rows(root/'capture/attempt001/records.jsonl') if (r['suite'],r['id'],r['seed'])==(cell['suite'],cell['id'],cell['seed'])]
                if controls:
                    c=controls[0];assert warm_hash==c['output_sha256'] and warm['finished']==c['finished'],'all-kept capture replay drift'
                    for key in ('denoising_forwards','canvases','eligible_tiles','kept_tiles'):assert warm['counts'][key]==c['counts'][key],('replay count',key)
            append(leaf/'warmup.jsonl',dict(cell,output_sha256=warm_hash,N=warm['counts']['denoising_forwards'],compile_gate=gate.snapshot()))
            for rep in range(p['timed_repeats']):
                before=gate.snapshot();b,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize();started=time.perf_counter();b.record()
                result=h.generate(row['prompt'],cell['cap'],cell['seed'],answer_prefix=row.get('answer_prefix',''))
                e.record();e.synchronize();wall=time.perf_counter()-started;gpu=b.elapsed_time(e)/1000
                assert gate.snapshot()==before,('compile/capture during clean timing',arm,cell,before,gate.snapshot())
                digest=hashlib.sha256(json.dumps(result['tokens']).encode()).hexdigest();assert digest==warm_hash,('same-runtime drift',arm,cell)
                audit=opt.finish_audit() if opt else {}
                r=dict(cell,arm=arm,repeat=rep,N=result['counts']['denoising_forwards'],C=result['counts']['canvases'],T=len(result['tokens']),counts=dict(h.runtime.counts),output_sha256=digest,finished=result['finished'],request_wall_seconds=wall,request_cuda_seconds=gpu,timed_triton_compiles=0,timed_cute_compiles=0,timed_cuda_graph_captures=0,audit=audit)
                append(leaf/'records.jsonl',r);append(leaf/'private/generation.private.jsonl',dict(r,text=result['text'],tokens=result['tokens']))
                base.state(root/'private/progress.json',dict(phase='benchmark',arm=arm,suite=cell['suite'],id=cell['id'],repeat=rep,wall_seconds=wall,time=time.time()))
                print(json.dumps({k:r[k] for k in ('arm','suite','id','repeat','N','C','T','request_wall_seconds')}),flush=True)
    write(leaf/'final_complete.json',{'status':'complete','requests':len(p['cohort'])*p['timed_repeats'],'source_protocol_sha256':sha(root/'protocol.json')})

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['prepare','benchmark','operators']);a.add_argument('root',type=Path);a.add_argument('--previous',type=Path);a.add_argument('--arm',choices=ARMS);x=a.parse_args();root=x.root.resolve()
    if x.mode=='prepare':prepare(root,x.previous.resolve())
    elif x.mode=='benchmark':benchmark(root,x.arm)
    else:
        install_base(root)
        from scripts import llada_value_native_operators as op
        op.verify=verify;op.main(root)
