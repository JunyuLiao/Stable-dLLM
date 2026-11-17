"""Profile bounded full-D512 discovery without changing its information."""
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
    records=[];disabled=set()
    for length in [32768,65536,131072]:
        g=torch.Generator(device='cuda').manual_seed(163)
        q=torch.randn((256,16,512),device='cuda',generator=g,dtype=torch.bfloat16)*.1
        keys=torch.randn((length,2,512),device='cuda',generator=g,dtype=torch.bfloat16)*.1
        values=torch.randn((length,2,512),device='cuda',generator=g,dtype=torch.bfloat16)
        stats=k.statistics(q,keys,None,1.,rows=32)
        nu=k.value_norm(values)[torch.arange(16,device='cuda')//8].repeat_interleave(2)
        mandatory=torch.zeros(math.ceil(length/64),device='cuda',dtype=torch.bool);mandatory[-5:]=True
        baseline=k.cumulative_fused(q,keys,values,stats,nu,mandatory,.05)
        for full,cost in [(16,16),(16,32),(32,32),(16,64)]:
            if (full,cost) in disabled:continue
            try:
                fn=lambda:k.cumulative_fused(q,keys,values,stats,nu,mandatory,.05,rows_full=full,rows_cost=cost)
                actual=fn();assert torch.equal(actual,baseline),('mask mismatch',length,full,cost)
                fn();a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record()
                for _ in range(3):fn()
                b.record();b.synchronize()
                r=dict(length=length,rows_full=full,rows_cost=cost,milliseconds=a.elapsed_time(b)/3,mask_exact=True)
            except Exception as e:
                disabled.add((full,cost));r=dict(length=length,rows_full=full,rows_cost=cost,error=str(e))
            print(json.dumps(r),flush=True);records.append(r)
            with (root/'records.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
    write(root/'receipt.json',dict(status='development_profile',records=records,kernel_sha256=sha(ROOT/'experiments/diffusiongemma_longbench_20261117/kernels.py')))

if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
