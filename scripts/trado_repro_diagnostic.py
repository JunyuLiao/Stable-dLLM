"""Bounded private native-sampler trace for historical/fresh TraDo replay."""
from __future__ import annotations
import argparse,hashlib,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


class TraceLimit(Exception):pass


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().view(__import__('torch').uint8).numpy().tobytes()).hexdigest()


def run(root,mode,arm,limit,seed,probe=False,norm_warps=None):
    from scripts.multimodel_followups import modules,BASE,read,write,append,load_local
    root.mkdir(parents=True,exist_ok=False)
    for name in ('models','source','compat'):
        p=root/'private'/name;p.parent.mkdir(exist_ok=True);p.symlink_to((BASE/'private'/name).resolve(),target_is_directory=True)
    os.environ.update(HF_MODULES_CACHE=str(root/'private/hf_modules'),TRITON_CACHE_DIR=str(ROOT/'results/multimodel_followups_20261105/attempt005/private/triton_cache'))
    attention,worker,_=modules('trado')
    import torch
    if mode=='qualified':
        from scripts.multimodel_followups import qualify
        selectors=load_local('diagnostic_selectors',ROOT/'experiments/numerical_qk_reuse/multi_model_followup_selectors.py')
        blasst=load_local('diagnostic_blasst',ROOT/'experiments/numerical_qk_reuse/multi_model_blasst.py')
        qualify(blasst,selectors,attention,root)
    h=worker.ModelHarness(root,'trado').load();h.runtime.arm=arm
    from flash_attn.ops.triton import layer_norm as norm_source
    norm_kernel=norm_source._layer_norm_fwd_1pass_kernel
    if norm_warps is not None:
        import triton
        norm_kernel.configs=[triton.Config({},num_warps=norm_warps)]
        norm_kernel.cache.clear()
    data=read(ROOT/'results/current_tile_multimodel_20261103/attempt001/private/data/trado/aime26.json')
    row=data[0];history=[]
    if mode in ('he_warm','qualified'):
        he=read(ROOT/'results/current_tile_multimodel_20261103/attempt001/private/data/trado/humaneval.json')[0]
        pub,_=worker.run_cell(h,he,2000,42);history.append({'warmup':'he0','hash':pub['output_sha256']})
    original_forward=h.model.forward;original_sample=h.sampler.sample_with_temperature_topk_topp
    probes={};phase=[0]
    def tensors(value):
        if isinstance(value,torch.Tensor):return value.detach().cpu().clone()
        if isinstance(value,(tuple,list)):return [tensors(x) for x in value]
        return None
    if probe:
        def hook(name):
            def capture(m,args,out):
                if phase[0]<=2:
                    probes[str(phase[0])+':'+name]={'input':tensors(args),'output':tensors(out)}
            return capture
        for name,m in h.model.named_modules():
            if 'layers.0' in name or name in ('model.embed_tokens','model.rotary_emb'):
                m.register_forward_hook(hook(name))
    logits_history=[];sample_history=[];public=[];call=[0];prev_rng=[None]
    def forward(input_ids,**kwargs):
        if not kwargs.get('store_kv',False) and call[0]>=limit:raise TraceLimit()
        phase[0]+=1
        out=original_forward(input_ids,**kwargs)
        if not kwargs.get('store_kv',False):
            logits_history.append(out.logits.detach().cpu())
            sample_history.append({'ids':input_ids.detach().cpu().clone(),'position_ids':kwargs['position_ids'].detach().cpu().clone()})
        return out
    def sample(logits,*args,**kwargs):
        before=torch.cuda.get_rng_state();token,p=original_sample(logits,*args,**kwargs);after=torch.cuda.get_rng_state()
        record={'call':call[0],'input_hash':digest(sample_history[-1]['ids']),'logits_hash':digest(logits),
                'sample_hash':digest(token),'probability_hash':digest(p),'rng_before':digest(before),'rng_after':digest(after),
                'position':int(sample_history[-1]['position_ids'][0,0])}
        sample_history[-1].update(token=token.detach().cpu().clone(),prob=p.detach().cpu().clone(),rng_before=before.cpu(),rng_after=after.cpu())
        public.append(record);call[0]+=1;return token,p
    h.model.forward=forward;h.sampler.sample_with_temperature_topk_topp=sample
    try:pub,priv=worker.run_cell(h,row,2000,seed)
    except TraceLimit:pub={'bounded_calls':call[0]}
    torch.save({'logits':logits_history,'samples':sample_history,'probes':probes},root/'private/trace.pt')
    for r in public:append(root/'trace.jsonl',r)
    write(root/'receipt.json',{'status':'bounded_diagnostic','mode':mode,'arm':arm,'seed':seed,'calls':call[0],'summary':pub,'history':history,
        'torch':torch.__version__,'python':sys.version,'cpu_threads':torch.get_num_threads(),
        'matmul_tf32':torch.backends.cuda.matmul.allow_tf32,'bf16_reduced_precision':torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        'norm_source_sha256':hashlib.sha256(Path(norm_source.__file__).read_bytes()).hexdigest(),
        'norm_warps_pinned':norm_warps,'norm_configs':[{'key':str(k),'config':str(v)} for k,v in norm_kernel.cache.items()],
        'transformers_source':str(Path(sys.modules['transformers'].__file__).resolve().relative_to(ROOT)) if Path(sys.modules['transformers'].__file__).resolve().is_relative_to(ROOT) else 'external',
        'sampling_source_sha256':hashlib.sha256((BASE/'private/source/SDAR_generate.py').read_bytes()).hexdigest()})
    print(json.dumps({'mode':mode,'calls':call[0],'output_tokens':pub.get('output_tokens'),'output_sha256':pub.get('output_sha256')}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--mode',choices=['cold','he_warm','qualified'],default='cold')
    p.add_argument('--arm',default='allkept_fa4');p.add_argument('--calls',type=int,default=100);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--probe',action='store_true');p.add_argument('--norm-warps',type=int,choices=[1,2,4,8,16,32])
    a=p.parse_args();run(a.root.resolve(),a.mode,a.arm,a.calls,a.seed,a.probe,a.norm_warps)
