"""Consumer query-row tiling microbenchmark; does not change selection."""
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
    for length in [32768,131072]:
        g=torch.Generator(device='cuda').manual_seed(8173)
        q=torch.randn((256,16,512),generator=g,device='cuda',dtype=torch.bfloat16)*.1
        table=torch.arange(math.ceil(length/64),device='cuda',dtype=torch.int32)
        cache=torch.randn((table.numel(),2,64,1024),device='cuda',generator=g,dtype=torch.bfloat16)
        cache[:,:,:,:512]*=.1
        for allkept in [False,True]:
            keep=torch.ones((32,table.numel()),device='cuda',dtype=torch.bool) if allkept else torch.zeros((32,table.numel()),device='cuda',dtype=torch.bool)
            if not allkept:keep[:,:128]=True;keep[:,-5:]=True
            lists=k.make_lists(keep);base=k.consume_paged(q,cache,table,length,lists)
            for rows in [32,64,128]:
                try:
                    fn=lambda:k.consume_paged(q,cache,table,length,lists,rows=rows)
                    actual=fn();error=float((actual.float()-base.float()).norm()/base.float().norm())
                    assert error<.004
                    for _ in range(2):fn()
                    a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record()
                    for _ in range(5):fn()
                    b.record();b.synchronize()
                    r=dict(length=length,allkept=allkept,rows=rows,milliseconds=a.elapsed_time(b)/5,relative_old=error,bitwise_old=torch.equal(actual,base))
                except Exception as e:r=dict(length=length,allkept=allkept,rows=rows,error=str(e))
                print(json.dumps(r),flush=True);records.append(r)
                with (root/'records.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
    write(root/'receipt.json',dict(records=len(records),kernel_sha256=sha(ROOT/'experiments/diffusiongemma_longbench_20261117/kernels.py')))

if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
