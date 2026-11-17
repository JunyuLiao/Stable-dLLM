"""Independent fixed-prefix CPU/CUDA masks and unchanged D512 consumer gates."""
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.dg_prefix_campaign import verify
from scripts import dg_fresh_campaign as base
from scripts.gpu_reservation import environment

def main(root):
    p=verify(root);out=root/'qualification/attempt001';out.mkdir(parents=True,exist_ok=False)
    base.write(out/'binding.json',dict(protocol_sha256=base.sha(root/'protocol.json'),sources=p['sources']))
    result=subprocess.run([sys.executable,'-m','pytest','-q','tests/test_dg_prefix_20261117.py','tests/test_dg_fresh_math.py'],env=dict(os.environ,PYTHONPATH='src:.'),capture_output=True,text=True)
    base.write(out/'cpu_tests.json',dict(exit_code=result.returncode,stdout=result.stdout,stderr=result.stderr))
    assert result.returncode==0,result.stdout+result.stderr
    os.environ.update(environment(ROOT/p['reservation']));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
    import torch
    from types import SimpleNamespace
    from experiments.diffusiongemma_prefix_20261117.runtime import prefix_rank
    from experiments.diffusiongemma_fresh_20261113 import kernels
    spec=importlib.util.spec_from_file_location('prefix_cpu_oracle',ROOT/'tests/test_dg_prefix_20261117.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    torch.set_num_threads(2);started=time.time();records=[]
    def record(r):records.append(r);base.append(out/'records.jsonl',r)
    for budget in (128,1920):
        for start,n in ((0,256),(64,256),(128,256),(187,256),(2304,256),(2341,255),(65,4)):
            jt=math.ceil((start+n)/64)
            for kind in ('ties_padding_invalid_rows','bad_statistics_fallback'):
                lm=torch.zeros(3,jt,128);lm[1,:,17:]=-math.inf;lm[2,:,:]=-math.inf
                if kind=='bad_statistics_fallback':lm[0,0,0]=math.nan
                s=SimpleNamespace(lm=lm.cuda());actual=prefix_rank(s,start,start+n,budget).cpu()
                expected=module.oracle(lm,start,start+n,budget)
                assert torch.equal(actual,expected),(budget,start,n,kind)
                record(dict(type='independent_mask',budget=budget,start=start,n=n,kind=kind,exact=True,kept=int(actual.sum()),fallback_units=int(s.fallback_units.sum())))
    # Native-dimensional D512 current QKV, independent FP32 direct attention.
    for case,(start,n) in enumerate(((187,256),(256,256),(2304,256),(2341,255),(65,4))):
        length=start+n;gen=torch.Generator().manual_seed(1717+case)
        q=torch.randn(n,4,512,generator=gen).bfloat16().cuda()
        k=torch.randn(length,2,512,generator=gen).bfloat16().cuda()
        v=torch.randn(length,2,512,generator=gen).bfloat16().cuda()
        scale=.04;stats=kernels.statistics(q,k,None,scale)
        # CPU FP64 QK is independent of the Triton statistics kernel.
        qc,kc=q.cpu().double(),k.cpu().double()
        scores=torch.einsum('qhd,khd->hqk',qc,kc.repeat_interleave(2,dim=1))*scale
        qb=math.ceil(n/128);jt=math.ceil(length/64)
        lm=torch.full((4*qb,jt,128),-math.inf,dtype=torch.float64)
        for h in range(4):
            for b in range(qb):
                rows=min(128,n-b*128)
                for j in range(jt):
                    lm[h*qb+b,j,:rows]=torch.logsumexp(scores[h,b*128:b*128+rows,j*64:min(length,(j+1)*64)],-1)
        valid=torch.isfinite(lm)
        error=float((stats.lm.cpu()[valid]-lm[valid]).abs().max());assert error<1e-4,error
        for budget in (128,1920):
            keep=prefix_rank(stats,start,length,budget)
            expected=module.oracle(lm,start,length,budget)
            assert torch.equal(keep.cpu(),expected),('raw QK oracle mask',case,budget)
            for refresh in (True,False):
                consumed=torch.ones_like(keep) if refresh else keep
                actual=kernels.consume_lists(q,k,v,kernels.make_lists(consumed),scale)
                if refresh:
                    control=kernels.consume_lists(q,k,v,kernels.make_lists(torch.ones_like(keep)),scale)
                    assert torch.equal(actual,control),'dense refresh differs from unchanged all-kept consumer'
                score=torch.einsum('qhd,khd->hqk',q.float(),k.float().repeat_interleave(2,1))*scale
                mask=consumed.reshape(4,qb,jt).repeat_interleave(128,1)[:,:n].repeat_interleave(64,2)[:,:,:length]
                prob=score.masked_fill(~mask,-math.inf).softmax(-1)
                reference=torch.einsum('hqk,khd->qhd',prob,v.float().repeat_interleave(2,1))
                rel=float((actual.float()-reference).norm()/reference.norm());assert rel<.004,(case,budget,refresh,rel)
                record(dict(type='native_D512_consumer',case=case,start=start,n=n,budget=budget,refresh=refresh,
                    independent_raw_qk_mask_exact=True,statistics_max_error=error,relative_l2=rel,
                    unchanged_allkept_bitwise_parity=refresh,kept=int(consumed.sum()),eligible=consumed.numel()))
    torch.cuda.synchronize()
    base.write(out/'final_complete.json',dict(status='pass',records=len(records),worker_seconds=time.time()-started,
        protocol_sha256=base.sha(root/'protocol.json'),cpu_tests=10,consumer_relative_l2_gate=.004,
        unchanged_consumer_sha256=base.sha(Path(kernels.__file__)),independent_reference='scalar CPU mask; FP64 raw QK and FP32 masked attention'))

if __name__=='__main__':main(Path(sys.argv[1]).resolve())
