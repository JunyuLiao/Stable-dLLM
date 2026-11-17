"""Prove prefix-derived cache invalidation and compare its actual costs."""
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
    from experiments.diffusiongemma_longbench_20261117.derived_cache import LayerCache
    g=torch.Generator(device='cuda').manual_seed(8193);records=[]
    for token_first in [False,True]:
        ps=32;limit=131072;pages=limit//ps
        physical=torch.randn((pages,ps,2,1024) if token_first else (pages,2,ps,1024),device='cuda',generator=g,dtype=torch.bfloat16)
        cache=physical.permute(0,2,1,3) if token_first else physical
        table=torch.randperm(pages,device='cuda',generator=g).int()
        layer=LayerCache('cuda',torch.bfloat16,True,True)
        bank=(torch.randn((2,512,32),generator=torch.Generator().manual_seed(1734))/math.sqrt(32)).cuda()
        for index,(canvas,start,n,new_request) in enumerate([(1,122113,256,True),(1,122113,256,False),(2,122369,256,False),(1,65,4,True),(2,69,128,False),(1,130817,255,True)]):
            if new_request:
                layer.invalidate();table=table.flip(0).contiguous()
            # Rewrite the native cache, including earlier-current committed
            # keys at canvas transitions. Immutable prefix positions stay fixed.
            from_start=0 if new_request else min(layer.previous_start,start)
            end=start+n
            pos=torch.arange(from_start,end,device='cuda');page=table[pos//ps].long();offset=pos%ps
            cache[page,:,offset,:]=torch.randn((len(pos),2,1024),device='cuda',generator=g,dtype=torch.bfloat16)
            initial_a=torch.cuda.Event(enable_timing=True);initial_b=torch.cuda.Event(enable_timing=True);initial_a.record()
            kg,vg,norm,copied_start=layer.update(cache,table,end,start,canvas,bank)
            initial_b.record();initial_b.synchronize();initial_ms=initial_a.elapsed_time(initial_b)
            expected_k,expected_v=k.gather(cache,table,end,512)
            assert torch.equal(kg,expected_k) and torch.equal(vg,expected_v),('stale native cache',index)
            norm_expected=expected_v.float().square().sum(-1).mean(0).sqrt()
            assert torch.allclose(norm,norm_expected,atol=1.e-5,rtol=1.e-6)
            projection=torch.einsum('khd,hdr->khr',expected_v.float(),bank)
            err=float((layer.projected[:end]-projection).norm()/projection.norm())
            assert err<2.e-6
            def timed(fn):
                fn();a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record()
                for _ in range(5):fn()
                b.record();b.synchronize();return a.elapsed_time(b)/5
            cached_ms=timed(lambda:layer.update(cache,table,end,start,canvas,bank))
            # The full comparison includes gather, projection and normalization.
            tmp=torch.empty((131072,2,32),device='cuda')
            def full():
                a,b=k.gather(cache,table,end,512);k.project(b,bank,tmp);k.value_norm(b)
            full_ms=timed(full)
            r=dict(token_first=token_first,canvas=canvas,start=start,rows=n,new_request=new_request,
                changed_start=copied_start,updated_keys=end-copied_start,full_keys=end,
                key_value_exact=True,projection_relative_l2=err,initial_or_transition_update_ms=initial_ms,cached_steady_update_ms=cached_ms,full_derive_ms=full_ms,
                timing_note='initial/transition timer may contain first JIT; steady timer repeats same canvas; no model resident')
            print(json.dumps(r),flush=True);records.append(r)
            with (root/'records.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
        del layer,cache,physical
    write(root/'final_complete.json',dict(status='pass_derived_cache_operator_only',records=len(records),
        sources={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'experiments/diffusiongemma_longbench_20261117/derived_cache.py']},
        sparse_mask_carry=False))


if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
