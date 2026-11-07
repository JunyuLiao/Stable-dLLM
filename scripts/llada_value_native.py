"""Frozen bounded LLaDA kernel validation and clean request comparisons."""
import argparse,datetime,hashlib,importlib.util,inspect,json,os,subprocess,sys,textwrap,threading,time,types
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.longbench_multimodel import BASE,PINS,read,rows,write,append,sha,state,modules
COHORT=ROOT/'results/current_tile_multimodel_20261103/attempt001'
LB=ROOT/'results/multimodel_longbench_v2_20261104/attempt002'
ARMS=['dense_flash','allkept_fa4','reference_v2_cti','online_v2_cti','reference_cgate','online_cgate']
THRESHOLDS={'v2':{'aime26':.0030248896724032,'humaneval':.21327096650454075,'ruler128k':2.2116536235334544e-5,'longbench_v2':.01},
            'cgate':{'aime26':.009062954369008145,'humaneval':.8732765268338718,'ruler128k':7.176847544020929e-5,'longbench_v2':.032891773762145485}}
CAPS={'aime26':32768,'humaneval':1024,'ruler128k':128,'longbench_v2':128}

def local(name):
    path=ROOT/'experiments/numerical_qk_reuse'/f'{name}.py';spec=importlib.util.spec_from_file_location('native_'+name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def sources():
    result={'runner':Path(__file__),'spec':ROOT/'docs/LLADA_VALUE_KERNEL_OPTIMIZATION_20261107.md',
            'cpu_tests':ROOT/'tests/test_llada_value_kernel.py','gpu_tests':ROOT/'scripts/llada_value_qualify.py',
            'native_operators':ROOT/'scripts/llada_value_native_operators.py',
            'native_observers':ROOT/'experiments/numerical_qk_reuse/multi_model_followup_runtime.py',
            'reference_cti':ROOT/'experiments/numerical_qk_reuse/v2_current_tile_init.py',
            'reference_cgate':ROOT/'experiments/numerical_qk_reuse/multi_model_followup_selectors.py'}
    for name,path in {'aime_scorer':'scripts/v31_official.py','he_scorer':'scripts/v27_humaneval.py',
                      'ruler_scorer':'src/dllm/evaluation/ruler/official.py',
                      'lb_scorer':'scripts/longbench_multimodel_report.py',
                      'text_extraction':'scripts/multi_model_score.py'}.items():result[name]=ROOT/path
    for name in ('llada_value_online','llada_value_window','llada_value_reuse','llada_value_runtime'):
        result[name]=ROOT/'experiments/numerical_qk_reuse'/f'{name}.py'
    snapshot=BASE/'private/execution'/PINS['llada22']
    for name in ('multi_model_runtime','multi_model_attention','v31_value_kernels','v27_fa4'):
        result['pinned_'+name]=snapshot/'experiments/numerical_qk_reuse'/f'{name}.py'
    return result

def verify(root):
    p=read(root/'protocol.json');assert p['source_sha256']=={k:sha(v) for k,v in sources().items()},'source drift'
    for s,d in p['inputs'].items():assert sha(root/'private/data'/f'{s}.json')==d,'input drift'
    for name,record in p['model_files'].items():
        t=(root/'private/models/llada22'/name).stat();assert [t.st_size,t.st_mtime_ns]==record['stat'],'model drift'
    if p.get('capture_reuse'):
        c=p['capture_reuse']
        for name in ('frames.jsonl','final_complete.json'):
            assert sha(root/'capture/attempt001'/name)==c[name],'capture identity drift'
    return p

def prepare(root,capture_from=None):
    root.mkdir(parents=True,exist_ok=False);private=root/'private';private.mkdir()
    for n in ('models','compat','source'):(private/n).symlink_to((BASE/'private'/n).resolve(),target_is_directory=True)
    (private/'data').mkdir();inputs={};cells=[]
    for suite in CAPS:
        original=LB/'private/data/llada22.json' if suite=='longbench_v2' else COHORT/f'private/data/llada22/{suite}.json'
        (private/'data'/f'{suite}.json').symlink_to(original.resolve());inputs[suite]=sha(original);data=read(original)
        if suite=='humaneval':chosen=[data[0],max(data,key=lambda r:len(r['prompt']))]
        elif suite=='aime26':chosen=[data[0]]
        elif suite=='ruler128k':chosen=[data[0]]
        else:
            chosen=[]
            for length in ('short','medium'):
                part=sorted([r for r in data if r['length']==length],key=lambda r:(r['prompt_tokens'],r['id']))
                chosen.append(part[len(part)//2])
        for r in chosen:cells.append({'suite':suite,'id':r['id'],'seed':42,'cap':CAPS[suite],'prompt_sha256':hashlib.sha256(r['prompt'].encode()).hexdigest()})
    identity=read(BASE/'llada22_model_identity.json');files={}
    for name,expected in identity['files'].items():
        path=private/'models/llada22'/name;assert sha(path)==expected['sha256'];t=path.stat()
        files[name]={'sha256':expected['sha256'],'stat':[t.st_size,t.st_mtime_ns]}
    capture_reuse=None
    if capture_from:
        capture_from=capture_from.resolve();old=read(capture_from/'protocol.json')
        assert old['inputs']==inputs and old['model_files']==files,'capture input/model mismatch'
        # Capture uses the original all-kept/runtime/observer path. Revised
        # online kernels are not executed while collecting these activations.
        names=['native_observers','reference_cti','reference_cgate',*[n for n in sources() if n.startswith('pinned_')]]
        assert all(old['source_sha256'][n]==sha(sources()[n]) for n in names),'capture runtime drift'
        assert read(capture_from/'capture/attempt001/final_complete.json')['status']=='complete'
        (root/'capture').mkdir();(root/'capture/attempt001').symlink_to((capture_from/'capture/attempt001').resolve(),target_is_directory=True)
        capture_reuse={name:sha(root/'capture/attempt001'/name) for name in ('frames.jsonl','final_complete.json')}
        capture_reuse.update(source_attempt=str(capture_from.relative_to(ROOT)),source_protocol_sha256=sha(capture_from/'protocol.json'),unchanged_capture_runtime=names)
    write(root/'protocol.json',{'status':'frozen','source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'source_sha256':{k:sha(v) for k,v in sources().items()},'model_revision':identity['revision'],'model_files':files,'inputs':inputs,
        'cohort':cells,'arms':ARMS,'thresholds':THRESHOLDS,'native_sampler_unchanged':True,'timed_repeats':2,'untimed_full_request_warmups':1,
        'dense_sdpa_backend':'explicit FLASH_ATTENTION','native_output_caps':CAPS,'seeds':[42],
        'capture':{'calls':[1,2],'layers':[0,10,19],'canvas':1,'private_raw_tensors':True},
        'capture_reuse':capture_reuse,'qualification_receipt':'results/llada_value_kernel_20261107/qualification/attempt006/receipt.json',
        'interpretation':'previously examined bounded performance/quality pilot, not full benchmark accuracy',
        'gpu_monitor_seconds':900,'deferred_audit':'mask reductions run after request wall/CUDA timers stop',
        'runtime':'prefix projection cache, streaming current-first, conditional full PV, unchanged native reuse4',
        'gates':'CPU semantic tests and finite/exceptional CUDA qualification before capture; native-state masks and FP32/FA4 output checks before timings'})
    verify(root)

def harness(root,arm):
    p=verify(root);os.environ.update(HF_MODULES_CACHE=str(root/'private/hf_modules'),TRITON_CACHE_DIR=str(root/'private/triton_cache'))
    attention,worker,cti=modules('llada22');import torch
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    gated='cgate' in arm or arm=='capture'
    h=worker.ModelHarness(root,'llada22').load(install=not gated)
    selectors=local('multi_model_followup_selectors')
    if gated:local('multi_model_followup_runtime').install_cgate(h,attention,selectors)
    else:attention.online_cuda=cti.current_tile_cuda
    h.runtime.arm='dense_native' if arm=='dense_flash' else 'allkept_fa4' if arm in ('allkept_fa4','capture') else 'value_v2_gaussian32_reuse_r4'
    optimization=local('llada_value_runtime').OnlineRuntime(h) if arm.startswith('online') else None
    return h,worker,attention,optimization

def capture(root):
    p=verify(root);leaf=root/'capture/attempt001';leaf.mkdir(parents=True,exist_ok=False)
    h,worker,attention,_=harness(root,'capture');old=h.runtime.attention;active={};saved=[]
    def observed(runtime,q,k,v,layer,scale,**kwargs):
        out=old(q,k,v,layer,scale,**kwargs)
        if runtime.phase=='denoise' and runtime.counts['canvases']==1 and runtime.call_in_block in (1,2) and layer in (0,10,19):
            import torch
            path=leaf/'private'/f'frame{len(saved)+1:04}.pt';path.parent.mkdir(exist_ok=True)
            torch.save({'q':q.detach().cpu(),'k':k.detach().cpu(),'v':v.detach().cpu(),'weight':h.cgate.weights.detach().cpu()},path)
            record={**active,'layer':layer,'call':runtime.call_in_block,'queries':q.shape[2],'keys':k.shape[2],'frame':path.name,'tensor_sha256':sha(path)}
            append(leaf/'frames.jsonl',record);saved.append(record)
        return out
    h.runtime.attention=types.MethodType(observed,h.runtime)
    from torch.nn.attention import sdpa_kernel,SDPBackend
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for cell in p['cohort']:
            # One representative HumanEval item; all other suite contexts.
            if cell['suite']=='humaneval' and any(r['suite']=='humaneval' for r in saved):continue
            row=next(r for r in read(root/'private/data'/f"{cell['suite']}.json") if r['id']==cell['id'])
            active.update(suite=cell['suite'],id=cell['id'],seed=cell['seed'])
            pub,priv=worker.run_cell(h,row,cell['cap'],cell['seed'])
            append(leaf/'records.jsonl',dict(pub,suite=cell['suite']));append(leaf/'private/generation.private.jsonl',dict(priv,suite=cell['suite']))
            print(json.dumps({'capture_complete':cell['suite'],'frames':len(saved)}),flush=True)
    write(leaf/'final_complete.json',{'status':'complete','frames':len(saved),'source_protocol_sha256':sha(root/'protocol.json')})

def states(root):
    p=verify(root);leaf=root/'native_states/attempt001';leaf.mkdir(parents=True,exist_ok=False)
    attention,_,cti=modules('llada22');online=local('llada_value_online');win=local('llada_value_window');reuse=local('llada_value_reuse');selectors=local('multi_model_followup_selectors')
    import torch
    from experiments.numerical_qk_reuse.v31_value_kernels import statistics_cuda
    torch.set_num_threads(4);results=[];projectors={}
    for frame in rows(root/'capture/attempt001/frames.jsonl'):
        raw=root/'capture/attempt001/private'/frame['frame'];assert sha(raw)==frame['tensor_sha256']
        d=torch.load(raw,weights_only=False);q,k,v,weight=[d[n].cuda() for n in ('q','k','v','weight')]
        _,h,n,_=q.shape;hk,nk=k.shape[1:3];jt=(nk+63)//64;scale=128**-.5
        g=torch.Generator(device='cpu').manual_seed(1729+frame['layer']);matrix=(torch.randn((hk,128,32),generator=g)/32**.5).cuda()
        z=(v[0].float()@matrix)[None];nu=v[0].float().square().sum(-1).mean(-1).sqrt()
        pk=frame['suite'],frame['id'],frame['layer']
        if pk not in projectors:projectors[pk]=online.PrefixProjection(v,131072)
        zz,nn,projected=projectors[pk](v,matrix,nk-n)
        torch.testing.assert_close(zz,z,rtol=5e-4,atol=2e-5)
        torch.testing.assert_close(nn,nu,rtol=2e-6,atol=2e-6)
        stats=statistics_cuda(q,k,z,nu,scale,jt);mandatory=torch.zeros((h,jt),device=q.device,dtype=torch.bool);mandatory[:,-1]=True;held=torch.zeros_like(mandatory)
        for gated in (False,True):
            tau=p['thresholds']['cgate' if gated else 'v2'][frame['suite']]
            if gated:
                ww=torch.ones((h,128),device=q.device);ww[:,:n]=weight
                ref=selectors.current_tile_cgate_cuda(stats,tau,mandatory,held,ww)
            else:ref=cti.current_tile_cuda(stats,tau,True,mandatory,held,0.)
            if nk<=1024:out,mask,*_=online.stream(q,k,v,zz,nn,scale,tau,weight=weight if gated else None)
            else:out,mask,*_=win.Window(q,k,window=256,fast_scan=False,overlap=True)(q,k,v,zz,nn,scale,tau,weight if gated else None)
            reference=attention.v27_fa4.sparse_lists(q,k,v,attention.v27_fa4.block_sparse_tensors(ref[0].reshape(1,h,1,jt)),scale)
            diff=int((ref[0]!=mask).sum());error=float((out.float()-reference.float()).norm()/reference.float().norm())
            rec={k:v for k,v in frame.items() if k!='tensor_sha256'};rec.update(gated=gated,mask_mismatches=diff,relative_output_error=error,eligible=h*jt,reference_kept=int(ref[0].sum()),optimized_kept=int(mask.sum()),projected_tokens=projected,projection_l2=float((zz-z).norm()/z.norm()),nu_max_abs=float((nn-nu).abs().max()))
            append(leaf/'records.jsonl',rec);results.append(rec)
            assert diff==0 and error<.004,rec
    write(leaf/'final_complete.json',{'status':'complete','cases':len(results),'max_output_l2':max(r['relative_output_error'] for r in results),'mask_mismatches':0})

class DeferredReference:
    def __init__(self,h):
        self.h=h;self.entries=[];self.maps={};r=h.runtime;original=r.attention
        source=textwrap.dedent(inspect.getsource(original.__func__))
        needle='self.counts["kept_tiles"] += int(keep.sum().item())'
        assert source.count(needle)==1
        edited=source.replace(needle,'pass  # work counts are reduced outside clean request timing')
        namespace=dict(original.__func__.__globals__);exec(compile(edited,'<deferred_reference_attention>','exec'),namespace)
        lean=types.MethodType(namespace['attention'],r)
        def attention(runtime,q,k,v,layer,scale,**kwargs):
            out=lean(q,k,v,layer,scale,**kwargs)
            if runtime.phase=='denoise' and runtime.arm not in ('dense_native','allkept_fa4'):
                key=layer,q.shape[2],k.shape[2];keep=runtime.maps[key][0]
                if key not in self.maps or self.maps[key]['keep'] is not keep:
                    entry={'keep':keep,'calls':0};self.maps[key]=entry;self.entries.append(entry)
                self.maps[key]['calls']+=1
            return out
        r.attention=types.MethodType(attention,r);old_reset=r.reset
        def reset():old_reset();self.entries.clear();self.maps.clear()
        r.reset=reset
        self.receipt={'original_sha256':hashlib.sha256(source.encode()).hexdigest(),'lean_sha256':hashlib.sha256(edited.encode()).hexdigest(),'only_removed':'host kept-tile accounting synchronization'}
    def finish_audit(self):
        import torch
        if self.entries:self.h.runtime.counts['kept_tiles']=int(torch.stack([r['keep'].sum()*r['calls'] for r in self.entries]).sum().item())
        return self.receipt

def benchmark(root,arm):
    p=verify(root);assert read(root/'native_states/attempt001/final_complete.json')['status']=='complete'
    leaf=root/'benchmark'/arm/'attempt001';leaf.mkdir(parents=True,exist_ok=False)
    h,worker,attention,opt=harness(root,arm)
    if arm.startswith('reference'):opt=DeferredReference(h);write(leaf/'deferred_reference_receipt.json',opt.receipt)
    import torch,triton.runtime.jit as jit
    compile_count=[0];captures=[0];old_compile=jit.compile;old_capture=torch.cuda.CUDAGraph.capture_begin
    def counted_compile(*a,**kw):compile_count[0]+=1;return old_compile(*a,**kw)
    def counted_capture(*a,**kw):captures[0]+=1;return old_capture(*a,**kw)
    jit.compile=counted_compile;torch.cuda.CUDAGraph.capture_begin=counted_capture
    from torch.nn.attention import sdpa_kernel,SDPBackend
    try:
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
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
                        control=controls[0]
                        assert warm_hash==control['output_sha256'] and warm['finished']==control['finished'],'all-kept capture replay drift'
                        for key in ('denoising_forwards','canvases','eligible_tiles','kept_tiles'):
                            assert warm['counts'][key]==control['counts'][key],('all-kept replay count',key)
                append(leaf/'warmup.jsonl',{'suite':cell['suite'],'id':cell['id'],'output_sha256':warm_hash,'N':warm['counts']['denoising_forwards'],'compiles':compile_count[0]})
                for rep in range(p['timed_repeats']):
                    nc,ng=compile_count[0],captures[0];begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    torch.cuda.synchronize();started=time.perf_counter();begin.record()
                    result=h.generate(row['prompt'],cell['cap'],cell['seed'],answer_prefix=row.get('answer_prefix',''))
                    end.record();end.synchronize();wall=time.perf_counter()-started;gpu=begin.elapsed_time(end)/1000
                    out_hash=hashlib.sha256(json.dumps(result['tokens']).encode()).hexdigest()
                    assert compile_count[0]==nc and captures[0]==ng,('JIT/capture during clean request',arm,cell)
                    assert out_hash==warm_hash,('same-runtime repeat drift',arm,cell)
                    audit=opt.finish_audit() if opt else {}
                    record={**cell,'arm':arm,'repeat':rep,'N':result['counts']['denoising_forwards'],'C':result['counts']['canvases'],'T':len(result['tokens']),
                        'counts':dict(h.runtime.counts),'output_sha256':out_hash,'finished':result['finished'],'request_wall_seconds':wall,'request_cuda_seconds':gpu,
                        'timed_triton_compiles':0,'timed_cuda_graph_captures':0,'audit':audit}
                    append(leaf/'records.jsonl',record)
                    append(leaf/'private/generation.private.jsonl',{**record,'text':result['text'],'tokens':result['tokens']})
                    state(root/'private/progress.json',{'phase':'benchmark','arm':arm,'suite':cell['suite'],'id':cell['id'],'repeat':rep,'wall_seconds':wall,'time':time.time()})
                    print(json.dumps({'arm':arm,'suite':cell['suite'],'id':cell['id'],'repeat':rep,'wall':wall,'N':record['N'],'T':record['T']}),flush=True)
        write(leaf/'final_complete.json',{'status':'complete','requests':len(p['cohort'])*p['timed_repeats'],'source_protocol_sha256':sha(root/'protocol.json')})
    finally:jit.compile=old_compile;torch.cuda.CUDAGraph.capture_begin=old_capture

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','capture','states','benchmark']);parser.add_argument('root',type=Path);parser.add_argument('--arm',choices=ARMS);parser.add_argument('--capture-from',type=Path)
    args=parser.parse_args();root=args.root.resolve()
    if args.mode=='prepare':prepare(root,args.capture_from)
    elif args.mode=='capture':capture(root)
    elif args.mode=='states':states(root)
    else:benchmark(root,args.arm)
