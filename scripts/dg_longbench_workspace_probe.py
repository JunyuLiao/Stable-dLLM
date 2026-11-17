"""Qualify fixed workspaces, full-dimensional RMS, and Gaussian32 projection."""
import json
import math
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.gpu_reservation import environment
from scripts.dg_longbench_qualify import sha,write

def main(root,reservation):
    root.mkdir(parents=True,exist_ok=False);os.environ.update(environment(reservation));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
    import torch
    from experiments.diffusiongemma_longbench_20261117 import kernels as k
    from experiments.diffusiongemma_longbench_20261117.runtime import Runtime
    from experiments.diffusiongemma_fresh_20261113 import kernels as old
    records=[];rt=Runtime('v2_cti_r4')
    try:
        for length in [193,32768,65536,131072]:
            g=torch.Generator(device='cuda').manual_seed(1291)
            q=torch.randn((17,16,512),device='cuda',dtype=torch.bfloat16,generator=g)*.1
            keys=torch.randn((length,2,512),device='cuda',dtype=torch.bfloat16,generator=g)*.1
            v=torch.randn((length,2,512),device='cuda',dtype=torch.bfloat16,generator=g)
            cpu=torch.Generator().manual_seed(1734)
            bank=(torch.randn((2,512,32),generator=cpu)/math.sqrt(32)).cuda()
            workspace=rt.workspace(q,32,True)
            projected=k.project(v,bank,workspace['projected'])
            reference=torch.einsum('khd,hdr->khr',v.float(),bank)
            error=float((projected-reference).norm()/reference.norm())
            assert error<2.e-6,(length,error)
            nu=k.value_norm(v);original_nu=v.float().square().sum(-1).mean(0).sqrt()
            nu_error=float(((nu-original_nu).abs()/original_nu).max())
            assert nu_error<1.e-6,(length,nu_error)
            assert torch.allclose(projected,reference,atol=3.e-5,rtol=3.e-6)
            stats=k.statistics(q,keys,projected,1.,buffers=workspace['stats'])
            previous=old.statistics(q,keys,reference,1.)
            assert torch.equal(stats.lm,previous.lm)
            mandatory=torch.zeros(math.ceil(length/64),device='cuda',dtype=torch.bool);mandatory[-5:]=True
            norm=nu[torch.arange(16,device='cuda')//8];norm_ref=original_nu[torch.arange(16,device='cuda')//8]
            for tau in [1.e-5,5.e-5,1.e-4,.003]:
                actual=k.online(stats,norm,mandatory,tau)
                expected=old.online(previous,norm_ref,mandatory,tau)
                assert torch.equal(actual,expected),(length,tau,'mask mismatch')
            r=dict(length=length,projection_relative_l2=error,rms_relative_max=nu_error,
                masks_exact=True,parameters=4,mean_workspace_bytes=workspace['stats']['mean'].numel()*4,
                key_value_workspace_bytes=sum(t.numel()*t.element_size() for t in workspace['kv']))
            print(json.dumps(r),flush=True);records.append(r)
            with (root/'records.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
            del q,keys,v,previous,reference,stats
        write(root/'final_complete.json',dict(status='pass_operator_only',cases=len(records),
            kernel_sha256=sha(ROOT/'experiments/diffusiongemma_longbench_20261117/kernels.py'),
            math='same FP32 Gaussian bank and full-D512 RMS; fused reductions alter FP summation order, independently checked; final numerical identity will be newly frozen'))
    except BaseException as e:
        write(root/'failure.json',dict(type=type(e).__name__,error=str(e)));raise

if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
