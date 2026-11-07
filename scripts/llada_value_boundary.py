"""Isolate native selector boundary differences without model generation."""
import argparse, json, math, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.llada_value_native import local, modules, read, sha, write

def run(capture,output):
    output.mkdir(parents=True,exist_ok=False)
    import torch
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    attention,_,_=modules('llada22')
    from experiments.numerical_qk_reuse.v31_value_kernels import statistics_cuda
    online=local('llada_value_online');window=local('llada_value_window');sel=local('multi_model_followup_selectors')
    frame=capture/'private/frame0013.pt';d=torch.load(frame,weights_only=False)
    q,k,v,weight=[d[n].cuda() for n in ('q','k','v','weight')]
    _,h,n,_=q.shape;hk,nk=k.shape[1:3];jt=(nk+63)//64
    matrix=(torch.randn((hk,128,32),generator=torch.Generator().manual_seed(1729))/32**.5).cuda()
    z=(v[0].float()@matrix)[None];nu=v[0].float().square().sum(-1).mean(-1).sqrt()
    zz,nn,_=online.PrefixProjection(v,131072)(v,matrix,nk-n)
    tau=7.176847544020929e-5;scale=128**-.5
    ww=torch.ones((h,128),device=q.device);ww[:,:n]=weight
    mandatory=torch.zeros((h,jt),device=q.device,dtype=torch.bool);mandatory[:,-1]=True
    # The frozen statistics kernel requires contiguous sketch heads. The new
    # cache has capacity-strided heads, handled explicitly by the new kernel.
    def reference(z0,nu0):return sel.current_tile_cgate_cuda(statistics_cuda(q,k,z0.contiguous(),nu0,scale,jt),tau,mandatory,torch.zeros_like(mandatory),ww)
    base=reference(z,nu);records=[]
    for name in ('projection_only','norm_only','both_projection_norm','window_exact_reference_projection','window_scaled_reference_projection','window_exact_optimized_projection','window_scaled_optimized_projection'):
        if name=='projection_only':result=reference(zz,nu);mask,state,mass=result[:3]
        elif name=='norm_only':result=reference(z,nn);mask,state,mass=result[:3]
        elif name=='both_projection_norm':result=reference(zz,nn);mask,state,mass=result[:3]
        else:
            use_opt='optimized' in name;scaled='scaled' in name
            result=window.Window(q,k,fast_scan=scaled,overlap=True)(q,k,v,zz if use_opt else z,nn if use_opt else nu,scale,tau,weight)
            _,mask,state,mass=result
        different=(mask!=base[0]).nonzero().tolist()
        r={'variant':name,'mask_mismatches':len(different),'different_head_tile':different[:10],
           'mass_max_abs':float((mass[:,:n]-base[2][:,:n]).abs().max()),
           'state_l2':float((state[:,:n]-base[1][:,:n]).norm()/base[1][:,:n].norm()),
           'reference_margin_at_differences':[float(base[3][a,b])-math.log(tau) for a,b in different[:10]]}
        records.append(r);print(json.dumps(r),flush=True)
    write(output/'receipt.json',{'capture_sha256':sha(frame),'projected_l2':float((zz-z).norm()/z.norm()),'norm_max_abs':float((nn-nu).abs().max()),'records':records})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('capture',type=Path);p.add_argument('output',type=Path);a=p.parse_args();run(a.capture,a.output)
