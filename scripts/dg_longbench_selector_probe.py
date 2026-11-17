"""Common-summary exact-membership/ordered-scan optimization profiles."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.gpu_reservation import environment
from scripts.dg_longbench_qualify import sha,write

def main(root,reservation):
    root.mkdir(parents=True,exist_ok=False);os.environ.update(environment(reservation));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
    import torch
    from experiments.diffusiongemma_longbench_20261117 import kernels as k
    from experiments.diffusiongemma_longbench_20261117.selector_optimizations import mass_exact_top128
    records=[]
    def timed(fn):
        for _ in range(2):fn()
        a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record()
        for _ in range(10):fn()
        b.record();b.synchronize();return a.elapsed_time(b)/10
    for jt in [512,1024,2048]:
        g=torch.Generator(device='cuda').manual_seed(183)
        lm=torch.randn((32,jt,128),device='cuda',generator=g)
        mandatory=torch.zeros(jt,device='cuda',dtype=torch.bool);mandatory[-5:]=True
        stats=SimpleNamespace(lm=lm)
        a=k.mass_rank(stats,mandatory);b=mass_exact_top128(stats,mandatory);assert torch.equal(a,b)
        r=dict(kind='mass',tiles=jt,exact=True,stable_sort_ms=timed(lambda:k.mass_rank(stats,mandatory)),
            integer_top128_ms=timed(lambda:mass_exact_top128(stats,mandatory)))
        print(json.dumps(r),flush=True);records.append(r)
        means=torch.randn((32,jt,128,32),device='cuda',generator=g)*.1
        stats=SimpleNamespace(lm=lm,mean=means,maximum=lm,rank=32)
        nu=torch.full((32,),20.,device='cuda')
        for value in [False,True]:
            threshold=-.05 if not value else 5.e-5
            reference=k.online(stats,nu,mandatory,threshold,value=value)
            optimized=k.online(stats,nu,mandatory,threshold,value=value,mandatory_interval=(jt-5,jt))
            clean=k.online(stats,nu,mandatory,threshold,value=value,mandatory_interval=(jt-5,jt),audit=False)
            assert torch.equal(reference,optimized) and torch.equal(reference,clean)
            r=dict(kind='online',tiles=jt,value=value,exact=True,
                full_mandatory_scan_ms=timed(lambda:k.online(stats,nu,mandatory,threshold,value=value)),
                current_interval_ms=timed(lambda:k.online(stats,nu,mandatory,threshold,value=value,mandatory_interval=(jt-5,jt))),
                clean_interval_ms=timed(lambda:k.online(stats,nu,mandatory,threshold,value=value,mandatory_interval=(jt-5,jt),audit=False)))
            print(json.dumps(r),flush=True);records.append(r)
        del means,stats,lm
    write(root/'receipt.json',dict(status='pass_profile',records=records,kernel_sha256=sha(ROOT/'experiments/diffusiongemma_longbench_20261117/kernels.py')))

if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
