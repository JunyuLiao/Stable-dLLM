"""Qualify/profile larger query tiles in the dominant refresh discovery pass."""
import json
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
    from experiments.diffusiongemma_longbench_20261117.selector_optimizations import mass_exact_top128
    records=[];disabled=set()
    for length in [32768,65536,131072]:
        g=torch.Generator(device='cuda').manual_seed(783)
        q=torch.randn((256,16,512),device='cuda',generator=g,dtype=torch.bfloat16)*.1
        keys=torch.randn((length,2,512),device='cuda',generator=g,dtype=torch.bfloat16)*.1
        pv=torch.randn((length,2,32),device='cuda',generator=g)
        for rank in [0,32]:
            values=pv if rank else None
            base=k.statistics(q,keys,values,1.,rows=16)
            mandatory=torch.zeros(base.lm.shape[1],device='cuda',dtype=torch.bool);mandatory[-5:]=True
            norm=torch.full((32,),22.6,device='cuda')
            reference=k.online(base,norm,mandatory,5.e-5) if rank else mass_exact_top128(base,mandatory)
            for rows in [16,32,64,128]:
                if (rank,rows) in disabled:continue
                try:
                    actual=k.statistics(q,keys,values,1.,rows=rows)
                    lm_error=float((actual.lm-base.lm).abs().max())
                    assert lm_error<5.e-6,(rank,rows,lm_error)
                    mask=k.online(actual,norm,mandatory,5.e-5) if rank else mass_exact_top128(actual,mandatory)
                    assert torch.equal(mask,reference),('mask mismatch',rank,rows)
                    if rank:
                        mean_error=float((actual.mean-base.mean).norm()/base.mean.norm());assert mean_error<2.e-6
                    else:mean_error=None
                    for _ in range(2):k.statistics(q,keys,values,1.,rows=rows)
                    a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record()
                    for _ in range(5):k.statistics(q,keys,values,1.,rows=rows)
                    b.record();b.synchronize()
                    r=dict(length=length,rank=rank,rows=rows,milliseconds=a.elapsed_time(b)/5,
                        lm_max_abs=lm_error,mean_relative_l2=mean_error,mask_exact=True)
                except Exception as exc:
                    disabled.add((rank,rows));r=dict(length=length,rank=rank,rows=rows,error=str(exc))
                records.append(r);print(json.dumps(r),flush=True)
                with (root/'records.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
            del base,actual
        del q,keys,pv
    write(root/'receipt.json',dict(status='development_profile',records=records,
        kernel_sha256=sha(ROOT/'experiments/diffusiongemma_longbench_20261117/kernels.py')))

if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
