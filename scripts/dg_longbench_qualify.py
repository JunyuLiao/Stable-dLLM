"""Development gates and common-state profiles; never a benchmark panel."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.gpu_reservation import environment


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:json.dump(data,f,indent=2);f.write('\n')


def main(root,reservation):
    root.mkdir(parents=True,exist_ok=False)
    os.environ.update(environment(reservation));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
    import torch
    from experiments.diffusiongemma_longbench_20261117 import kernels as k
    from experiments.diffusiongemma_fresh_20261113 import kernels as old,reference as ref
    sources={str(p.relative_to(ROOT)):sha(p) for p in [*list((ROOT/'experiments/diffusiongemma_longbench_20261117').glob('*.py')),Path(__file__)]}
    write(root/'binding.json',dict(sources=sources,development_protocol_sha256=sha(root.parent.parent/'development_protocol.json'),
        benchmark_generation=False,calibration=False,seed=8173,consumer='direct paged D512; original arithmetic, independent per-head Q128/KV64 lists'))
    records=[]
    def record(**r):
        records.append(r)
        with (root/'records.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
        print(json.dumps(r),flush=True)
    def timed(fn):
        for _ in range(2):fn()
        torch.cuda.synchronize();a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(5):fn()
        b.record();b.synchronize();return a.elapsed_time(b)/5
    try:
        torch.set_num_threads(2)
        for length,n,h in [(193,17,4),(32768,17,4),(65536,17,4),(131072,17,4),(131055,255,16)]:
            g=torch.Generator(device='cuda').manual_seed(8173)
            q=torch.randn((n,h,512),generator=g,device='cuda',dtype=torch.bfloat16)*.1
            keys=torch.randn((length,2,512),generator=g,device='cuda',dtype=torch.bfloat16)*.1
            values=torch.randn((length,2,512),generator=g,device='cuda',dtype=torch.bfloat16)
            ps=64;pages=math.ceil(length/ps);table=torch.randperm(pages,device='cuda',generator=g).int()
            cache=torch.empty((pages,2,ps,1024),device='cuda',dtype=torch.bfloat16)
            padded=torch.zeros((pages*ps,2,1024),device='cuda',dtype=torch.bfloat16)
            padded[:length,:,:512]=keys;padded[:length,:,512:]=values
            cache[table.long()]=padded.reshape(pages,ps,2,1024).permute(0,2,1,3)
            kg,vg=k.gather(cache,table,length,512)
            assert torch.equal(kg,keys) and torch.equal(vg,values),'paged layout mismatch'
            jt=math.ceil(length/64);qb=math.ceil(n/128)
            keep=torch.zeros((h*qb,jt),device='cuda',dtype=torch.bool)
            keep[:,::max(1,jt//123)]=True;keep[:,-5:]=True
            lists=k.make_lists(keep)
            actual=k.consume_paged(q,cache,table,length,lists)
            original=old.consume_lists(q,keys,values,lists)
            assert torch.equal(actual,original),'paged consumer changed original arithmetic'
            worst=0.
            for head in range(h):
                for block in range(qb):
                    row=slice(block*128,min(n,(block+1)*128));unit=head*qb+block
                    positions=(keep[unit].repeat_interleave(64)[:length]).nonzero().flatten()
                    a=q[row,head].float();b=keys[positions,head//(h//2)].float();v=values[positions,head//(h//2)].float()
                    expected=(a@b.T).softmax(-1)@v
                    error=float((actual[row,head].float()-expected).norm()/expected.norm().clamp_min(1.e-12))
                    assert error<.004,(length,n,head,error)
                    worst=max(worst,error)
            old_ms=timed(lambda:old.consume_lists(q,*old.gather(cache,table,length,512),lists))
            new_ms=timed(lambda:k.consume_paged(q,cache,table,length,lists))
            record(gate='paged_consumer',length=length,n=n,heads=h,exact_original=True,relative_l2_max=worst,
                gather_plus_consumer_ms=old_ms,paged_consumer_ms=new_ms,logical_selected_tiles=int(keep.sum()),
                consumer_cta_qrows=32,executed_tile_iterations=int(keep.reshape(h,qb,jt).sum())*4,
                consumer_gather_bytes=0,old_full_gather_bytes=length*2*512*2*2)
            del actual,original,cache,padded,kg,vg,keys,values,q
        # Full-dimensional bound, independent CPU FP64 oracle on short and
        # long contexts with few query rows to bound oracle memory.
        for length in [193,32768,65536,131072]:
            g=torch.Generator().manual_seed(991)
            q=(torch.randn(2,2,512,generator=g)*.1).bfloat16()
            keys=(torch.randn(length,2,512,generator=g)*.1).bfloat16()
            values=torch.randn(length,2,512,generator=g).bfloat16()
            lm,mu,mx,nu=ref.statistics(q,keys,values,1.)
            mandatory=ref.mandatory_tiles(length,max(0,length-129),length)
            expected=ref.select(lm,mu,mx,nu,mandatory,'bound',.05)
            q,keys,values=q.cuda(),keys.cuda(),values.cuda()
            stats=k.statistics(q,keys,None,1.)
            nv=values.float().square().sum(-1).mean(0).sqrt()
            torch.cuda.reset_peak_memory_stats();before=torch.cuda.memory_allocated()
            actual=k.cumulative_streamed(q,keys,values,stats,nv,mandatory.cuda(),.05)
            torch.cuda.synchronize();extra=torch.cuda.max_memory_allocated()-before
            # Compare only valid-row/eligible units. The independent oracle
            # orders identical scalar costs and preserves mandatory support.
            assert torch.equal(actual.cpu(),expected),(length,'cumulative mask mismatch')
            record(gate='cumulative_d512',length=length,exact_CPU_FP64_mask=True,peak_extra_bytes=extra,
                chunk_tiles=16,discovery_qk_passes=3,discovery_full_pv_passes=2)
            del q,keys,values,stats,actual,lm,mu,mx
        write(root/'final_complete.json',dict(status='pass_development_operator_gates_only',records=len(records),
            sources=sources,full_model_memory_qualified=False,benchmark_generation=0))
    except BaseException as exc:
        write(root/'failure.json',dict(type=type(exc).__name__,error=str(exc),completed_checks=len(records),sources=sources))
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('reservation',type=Path)
    a=p.parse_args();main(a.root.resolve(),a.reservation.resolve())
