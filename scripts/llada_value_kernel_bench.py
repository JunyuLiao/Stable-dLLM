"""Immutable H100 operator qualification and timing for LLaDA online kernels."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def main(root,lengths,warps,stages,engine,window,splits,fast_scan,cuda_scan,cluster_scan,shared_scan,certified,overlap):
    from scripts.longbench_multimodel import modules
    root.mkdir(parents=True,exist_ok=False);(root/'private').mkdir()
    os.environ['TRITON_CACHE_DIR']=str(root/'private/triton_cache')
    a,w,cti=modules('llada22')
    new=load('llada_value_online',ROOT/'experiments/numerical_qk_reuse/llada_value_online.py')
    window_module=load('llada_value_window',ROOT/'experiments/numerical_qk_reuse/llada_value_window.py')
    selector=load('llada_cgate_selectors',ROOT/'experiments/numerical_qk_reuse/multi_model_followup_selectors.py')
    import torch
    scanner=load('llada_value_scan',ROOT/'experiments/numerical_qk_reuse/llada_value_scan.py').Scan(root/'private/build',cluster=cluster_scan,shared=shared_scan) if cuda_scan or cluster_scan or shared_scan else None
    torch.set_num_threads(4)
    from experiments.numerical_qk_reuse.v31_value_kernels import statistics_cuda
    sources={'kernel':ROOT/'experiments/numerical_qk_reuse/llada_value_online.py','window_kernel':ROOT/'experiments/numerical_qk_reuse/llada_value_window.py','runner':Path(__file__),
             'scan_cuda':ROOT/'experiments/numerical_qk_reuse/csrc/llada_value_scan_sm90.cu','scan_wrapper':ROOT/'experiments/numerical_qk_reuse/llada_value_scan.py',
             'scan_cluster':ROOT/'experiments/numerical_qk_reuse/csrc/llada_value_scan_cluster_sm90.cu',
             'scan_shared':ROOT/'experiments/numerical_qk_reuse/csrc/llada_value_scan_shared_sm90.cu',
             'reference_stats':Path(sys.modules[statistics_cuda.__module__].__file__),
             'reference_cti':Path(cti.__file__),'reference_cgate':Path(selector.__file__),
             'reference_attention':Path(a.__file__)}
    spec={'status':'frozen','sources':{k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in sources.items()},
          'lengths':lengths,'warps':warps,'stages':stages,'engine':engine,'window':window,'splits':splits,'fast_scan':fast_scan,'cuda_scan':cuda_scan,'cluster_scan':cluster_scan,'shared_scan':shared_scan,'certified':certified,'overlap':overlap,'seed':20261107,'queries':32,'heads':16,'kv_heads':4,'dim':128,
          'scope':'synthetic operator qualification and clean CUDA event timing; no model generation',
          'max_consumer_relative_l2':.004,'capture_count':0}
    (root/'protocol.json').write_text(json.dumps(spec,indent=2)+'\n')
    stop=threading.Event()
    def health():
        while True:
            r=subprocess.run(['nvidia-smi'],capture_output=True,text=True,timeout=30)
            with (root/'private/health.jsonl').open('a') as f:f.write(json.dumps({'time':time.time(),'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr})+'\n')
            if stop.wait(900):return
    monitor=threading.Thread(target=health,daemon=True);monitor.start();started=time.time();results=[]
    g=torch.Generator(device='cuda').manual_seed(20261107)
    def timing(fn,reps=15):
        for _ in range(3):fn()
        torch.cuda.synchronize();times=[]
        for _ in range(5):
            begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            begin.record()
            for _ in range(reps):fn()
            end.record();end.synchronize();times.append(begin.elapsed_time(end)*1000/reps)
        return statistics.median(times)
    def graph_timing(fn,reps=100):
        for _ in range(3):fn()
        torch.cuda.synchronize();graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):fn()
        graph.replay();torch.cuda.synchronize()
        return timing(graph.replay,reps)
    import statistics
    try:
        for nk in lengths:
            q=torch.randn((1,16,32,128),device='cuda',dtype=torch.bfloat16,generator=g)
            k=torch.randn((1,4,nk,128),device='cuda',dtype=torch.bfloat16,generator=g);v=torch.randn(k.shape,device='cuda',dtype=k.dtype,generator=g)
            matrix=torch.randn((4,128,32),device='cuda',generator=g)/32**.5
            def project():return (v[0].float()@matrix).unsqueeze(0),v[0].float().square().sum(-1).mean(-1).sqrt()
            z,nu=project();scale=128**-.5;jt=(nk+63)//64
            projector=new.Projection(v);zz,nn=projector(v,matrix)
            torch.testing.assert_close(zz,z,rtol=5e-4,atol=2e-5)
            torch.testing.assert_close(nn,nu,rtol=2e-6,atol=2e-6)
            z,nu=zz,nn
            window_engine=window_module.Window(q,k,window=window,splits=splits,fast_scan=fast_scan,scan=scanner,certified=certified,overlap=overlap)
            def optimized(tau,weighted,trace=False):
                if engine=='window':return window_engine(q,k,v,z,nu,scale,tau,weight=weight if weighted else None)
                return new.stream(q,k,v,z,nu,scale,tau,weight=weight if weighted else None,warps=warps,stages=stages,trace=trace)
            mandatory=torch.zeros((16,jt),device='cuda',dtype=torch.bool);mandatory[:,-1]=True;held=torch.zeros_like(mandatory)
            weight=torch.linspace(1,4,32,device='cuda')
            def reference(z,nu,tau,weighted):
                stats=statistics_cuda(q,k,z,nu,scale,jt)
                if weighted:
                    weights=torch.ones((16,128),device='cuda');weights[:,:32]=weight
                    selected=selector.current_tile_cgate_cuda(stats,tau,mandatory,held,weights)
                else:selected=cti.current_tile_cuda(stats,tau,True,mandatory,held,0.)
                keep=selected[0]
                out=a.v27_fa4.sparse_lists(q,k,v,a.v27_fa4.block_sparse_tensors(keep.reshape(1,16,1,jt)),scale)
                return out,selected
            dense_us=timing(lambda:a.v27_fa4.dense(q,k,v,scale))
            dense_graph_us=graph_timing(lambda:a.v27_fa4.dense(q,k,v,scale))
            from torch.nn.attention import sdpa_kernel,SDPBackend
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                native_dense_graph_us=graph_timing(lambda:torch.nn.functional.scaled_dot_product_attention(q,k,v,scale=scale,enable_gqa=True))
            plain_dense_graph_us=graph_timing(lambda:a.v27_fa4.dense_plain(q,k,v,scale))
            for weighted in (False,True):
                for tau in (0.,.8/jt*(2.5 if weighted else 1.),.2):
                    old,(keep,state,lm,risk)=reference(z,nu,tau,weighted)
                    result=optimized(tau,weighted,True)
                    out,mask,cs,cl,*_=result
                    mismatch=int((keep!=mask).sum());err=float((out.float()-old.float()).norm()/old.float().norm())
                    stateerr=float((state[:,:32]-cs).abs().max());masserr=float((lm[:,:32]-cl).abs().max())
                    record={'keys':nk,'weighted':weighted,'threshold':tau,'mask_mismatches':mismatch,'relative_vs_fa4':err,
                            'max_state_error':stateerr,'max_logmass_error':masserr,'sparsity':1-float(mask.float().mean()),'dense_fa4_us':dense_us,'dense_graph_us':dense_graph_us,
                            'native_dense_graph_us':native_dense_graph_us,'plain_dense_graph_us':plain_dense_graph_us}
                    print(json.dumps({'qualification':record}),flush=True)
                    assert mismatch==0 and err<.004 and stateerr<.0005 and masserr<.0005,record
                    if nk<=512:
                        legal=mask.repeat_interleave(64,-1)[:,:nk]
                        p=((q[0].float()@k[0].repeat_interleave(4,0).float().transpose(-1,-2))*scale).masked_fill(~legal[:,None],-math.inf).softmax(-1)
                        exact=(p@v[0].repeat_interleave(4,0).float()).transpose(0,1)[None]
                        record['relative_vs_fp32']=float((out.float()-exact).norm()/exact.norm());assert record['relative_vs_fp32']<.004
                    def fast():
                        projector(v,matrix);return optimized(tau,weighted)
                    def ref():
                        zz,nn=project();return reference(zz,nn,tau,weighted)
                    record.update(online_core_us=timing(lambda:optimized(tau,weighted)),complete_refresh_us=timing(fast),
                                  complete_graph_us=graph_timing(fast,10),reference_refresh_us=timing(ref,3))
                    results.append(record)
                    with (root/'records.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        assert spec['sources']=={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in sources.items()}
        (root/'receipt.json').write_text(json.dumps({'status':'pass','cases':len(results),'gpu_seconds':time.time()-started,'records':results},indent=2)+'\n')
    except BaseException as e:
        (root/'failed.json').write_text(json.dumps({'error':str(e),'completed':len(results)})+'\n');raise
    finally:stop.set();monitor.join(timeout=35)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--lengths',type=int,nargs='+',default=[128,512,4096]);p.add_argument('--warps',type=int,default=4);p.add_argument('--stages',type=int,default=1)
    p.add_argument('--engine',choices=['serial','window'],default='serial');p.add_argument('--window',type=int,default=64);p.add_argument('--splits',type=int,default=4)
    p.add_argument('--fast-scan',action='store_true')
    p.add_argument('--cuda-scan',action='store_true')
    p.add_argument('--cluster-scan',action='store_true')
    p.add_argument('--shared-scan',action='store_true')
    p.add_argument('--certified',action='store_true')
    p.add_argument('--overlap',action='store_true')
    x=p.parse_args();main(x.root.resolve(),x.lengths,x.warps,x.stages,x.engine,x.window,x.splits,x.fast_scan,x.cuda_scan,x.cluster_scan,x.shared_scan,x.certified,x.overlap)
