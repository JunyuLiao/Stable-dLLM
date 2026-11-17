"""Profile and qualify a separate split-list consumer numerical identity."""
import json
import math
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.gpu_reservation import environment
from scripts.dg_longbench_qualify import sha,write


def main(root,reservation):
    root.mkdir(parents=True,exist_ok=False)
    os.environ.update(environment(reservation));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
    import torch
    from experiments.diffusiongemma_longbench_20261117 import kernels as k
    records=[]
    for length,n,h in [(193,17,4),(32768,256,16),(65536,256,16),(131055,255,16)]:
        g=torch.Generator(device='cuda').manual_seed(8173)
        q=torch.randn((n,h,512),generator=g,device='cuda',dtype=torch.bfloat16)*.1
        ps=64;pages=math.ceil(length/ps);table=torch.randperm(pages,device='cuda',generator=g).int()
        cache=torch.randn((pages,2,ps,1024),device='cuda',generator=g,dtype=torch.bfloat16)
        cache[:,:,:,:512]*=.1
        keys,values=k.gather(cache,table,length,512)
        jt=math.ceil(length/64);qb=math.ceil(n/128)
        for allkept in [False,True]:
            keep=torch.ones((h*qb,jt),device='cuda',dtype=torch.bool) if allkept else torch.zeros((h*qb,jt),device='cuda',dtype=torch.bool)
            if not allkept:keep[:,:min(128,jt)]=True;keep[:,-5:]=True
            lists=k.make_lists(keep);base=k.consume_paged(q,cache,table,length,lists)
            times={}
            for splits in [1,4,8,16]:
                fn=(lambda:k.consume_paged(q,cache,table,length,lists)) if splits==1 else (lambda:k.consume_paged_split(q,cache,table,length,lists,splits=splits))
                actual=fn();worst=0.
                for head in range(h):
                    for block in range(qb):
                        rows=slice(block*128,min(n,(block+1)*128));unit=head*qb+block
                        pos=keep[unit].repeat_interleave(64)[:length].nonzero().flatten()
                        expected=(q[rows,head].float()@keys[pos,head//(h//2)].float().T).softmax(-1)@values[pos,head//(h//2)].float()
                        error=float((actual[rows,head].float()-expected).norm()/expected.norm().clamp_min(1e-12))
                        assert error<.004,(length,allkept,splits,error)
                        worst=max(error,worst)
                for _ in range(2):fn()
                torch.cuda.synchronize();a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record()
                for _ in range(5):fn()
                b.record();b.synchronize();times[splits]=a.elapsed_time(b)/5
                r=dict(length=length,query_rows=n,heads=h,allkept=allkept,splits=splits,relative_l2=worst,
                    milliseconds=times[splits],bitwise_old=torch.equal(base,actual),peak_memory=torch.cuda.max_memory_allocated())
                records.append(r);print(json.dumps(r),flush=True)
                with (root/'records.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
    write(root/'final_complete.json',dict(status='pass_operator_only',records=len(records),
        sources={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'experiments/diffusiongemma_longbench_20261117/kernels.py']}))


if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
