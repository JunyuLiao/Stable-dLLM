"""Independent per-head/page-recycling gate for native strided FA4 views."""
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
    records=[]
    for ps in [16,32,64,128]:
        for token_first in [False,True]:
            length=1097;n=129;h=16;pages=math.ceil(length/ps)
            g=torch.Generator(device='cuda').manual_seed(371)
            table=torch.randperm(pages,device='cuda',generator=g).int()
            shape=(pages,ps,2,1024) if token_first else (pages,2,ps,1024)
            physical=torch.randn(shape,device='cuda',generator=g,dtype=torch.bfloat16)
            cache=physical.permute(0,2,1,3) if token_first else physical
            # A second layout with recycled page IDs and fresh cache values.
            for recycled in [False,True]:
                if recycled:
                    table=table.flip(0).contiguous();cache.mul_(.9)
                keys,values=k.gather(cache,table,length,512);keys=keys*.1
                q=torch.randn((n,h,512),device='cuda',generator=g,dtype=torch.bfloat16)*.01
                jt=math.ceil(length/64);qb=math.ceil(n/128)
                keep=torch.rand((h*qb,jt),device='cuda',generator=g)>.4
                keep[:,-3:]=True # boundary/current must all survive.
                lists=k.make_lists(keep);layout=k.fa4_layout(cache,table,length,lists,n,h)
                actual=k.consume_paged_fa4(q,cache,layout,length)
                key_original,_=k.gather(cache,table,length,512)
                worst=0.
                for head in range(h):
                    for block in range(qb):
                        rows=slice(block*128,min(n,(block+1)*128));pos=keep[head*qb+block].repeat_interleave(64)[:length].nonzero().flatten()
                        expected=(q[rows,head].float()@key_original[pos,head//8].float().T).softmax(-1)@values[pos,head//8].float()
                        error=float((actual[rows,head].float()-expected).norm()/expected.norm().clamp_min(1e-12))
                        assert error<.004,(ps,token_first,recycled,head,block,error)
                        worst=max(error,worst)
                r=dict(page_size=ps,token_first=token_first,recycled=recycled,relative_l2_max=worst,
                    strides=list(cache.stride()),combined_heads=layout[3],independent_masks=True)
                records.append(r);print(json.dumps(r),flush=True)
                with (root/'records.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
    write(root/'final_complete.json',dict(status='pass_operator_only',cases=len(records),
        kernel_sha256=sha(ROOT/'experiments/diffusiongemma_longbench_20261117/kernels.py')))

if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
