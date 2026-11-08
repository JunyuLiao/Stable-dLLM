"""Native-state full-FP32 consumer oracle and absolute/tail error audit."""
import argparse,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.llada_value_native import local,modules,read,rows,write,append,sha,THRESHOLDS
def main(root,capture):
    root.mkdir(parents=True,exist_ok=False);(root/'private').mkdir();os.environ['TRITON_CACHE_DIR']=str(root/'private/cache')
    import torch
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    attention,_,cti=modules('llada22');online=local('llada_value_online');warp=local('llada_value_admit_warp');sel=local('multi_model_followup_selectors')
    from experiments.numerical_qk_reuse.v31_value_kernels import statistics_cuda
    paths=[Path(__file__),Path(online.__file__),Path(warp.__file__),Path(sel.__file__),ROOT/'experiments/numerical_qk_reuse/llada_value_eta.py',ROOT/'experiments/numerical_qk_reuse/llada_value_window.py']
    pins={str(p.relative_to(ROOT)):sha(p) for p in paths}
    write(root/'protocol.json',{'source_sha256':pins,'capture_manifest_sha256':sha(capture/'frames.jsonl'),'scope':'same native QKV, full FP32 masked QK-softmax-PV oracle; no generation or accuracy tuning','max_relative_l2':.004,'absolute_tail_errors':'measured and reported without a post-hoc pass threshold'})
    records=[];started=time.time()
    try:
        for f in rows(capture/'frames.jsonl'):
            raw=capture/'private'/f['frame'];assert sha(raw)==f['tensor_sha256'];d=torch.load(raw,weights_only=False)
            q,k,v,w=[d[n].cuda() for n in ('q','k','v','weight')];_,h,n,_=q.shape;hk,nk=k.shape[1:3];jt=(nk+63)//64
            matrix=(torch.randn(hk,128,32,generator=torch.Generator().manual_seed(1729+f['layer']))/32**.5).cuda()
            cache=online.PrefixProjection(v);z,nu,_=cache(v,matrix,nk-n)
            stats=statistics_cuda(q,k,z.contiguous(),nu,128**-.5,jt)
            mandatory=torch.zeros(h,jt,device=q.device,dtype=torch.bool);mandatory[:,-1]=True
            engine=warp.window(q,k)
            for gated in (False,True):
                tau=THRESHOLDS['cgate' if gated else 'v2'][f['suite']]
                if gated:
                    weight=torch.ones(h,128,device=q.device);weight[:,:n]=w
                    reference=sel.current_tile_cgate_cuda(stats,tau,mandatory,torch.zeros_like(mandatory),weight)[0]
                else:reference=cti.current_tile_cuda(stats,tau,True,mandatory,torch.zeros_like(mandatory),0.)[0]
                result=online.stream(q,k,v,z,nu,128**-.5,tau,weight=w if gated else None) if nk<=1024 else engine(q,k,v,z,nu,128**-.5,tau,w if gated else None)
                output,keep=result[:2];assert torch.equal(keep,reference),'mask drift'
                oracle=torch.empty((1,n,h,128),device=q.device)
                for head in range(h):
                    kv=head//(h//hk);legal=keep[head].repeat_interleave(64)[:nk]
                    prob=((q[0,head].float()@k[0,kv].float().T)*128**-.5).masked_fill(~legal[None],-torch.inf).softmax(-1)
                    oracle[0,:,head]=prob@v[0,kv].float()
                delta=(output.float()-oracle).abs();rms=oracle.square().mean().sqrt();l2=float(delta.norm()/oracle.norm());assert l2<.004
                r={k:v for k,v in f.items() if k!='tensor_sha256'};r.update(gated=gated,mask_mismatches=0,relative_l2=l2,max_absolute_error=float(delta.max()),mean_absolute_error=float(delta.mean()),p99_absolute_error=float(torch.quantile(delta.flatten(),.99)),reference_rms=float(rms),max_error_over_reference_rms=float(delta.max()/rms))
                fa4=attention.v27_fa4.sparse_lists(q,k,v,attention.v27_fa4.block_sparse_tensors(keep[None,:,None]),128**-.5)
                error=(fa4.float()-oracle).abs()
                r.update(fa4_relative_l2=float(error.norm()/oracle.norm()),fa4_max_absolute_error=float(error.max()),fa4_p99_absolute_error=float(torch.quantile(error.flatten(),.99)),fa4_max_error_over_reference_rms=float(error.max()/rms))
                append(root/'records.jsonl',r);records.append(r)
            print(json.dumps({'frame':f['frame'],'completed_cases':len(records)}),flush=True)
        assert pins=={p:sha(ROOT/p) for p in pins}
        write(root/'receipt.json',{'status':'pass','cases':len(records),'max_relative_l2':max(r['relative_l2'] for r in records),'max_absolute_error':max(r['max_absolute_error'] for r in records),'max_p99_absolute_error':max(r['p99_absolute_error'] for r in records),'max_error_over_reference_rms':max(r['max_error_over_reference_rms'] for r in records),'fa4_max_relative_l2':max(r['fa4_relative_l2'] for r in records),'fa4_max_absolute_error':max(r['fa4_max_absolute_error'] for r in records),'fa4_max_p99_absolute_error':max(r['fa4_p99_absolute_error'] for r in records),'fa4_max_error_over_reference_rms':max(r['fa4_max_error_over_reference_rms'] for r in records),'elapsed_seconds':time.time()-started,'mask_mismatches':0})
    except BaseException as e:write(root/'failed.json',{'error':str(e),'completed':len(records)});raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('capture',type=Path);a=p.parse_args();main(a.root.resolve(),a.capture.resolve())
