"""Original versus bounded D512 discovery on one native state, model absent."""
import json
import math
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.gpu_reservation import environment
from scripts.dg_longbench_qualify import sha,write


def main(root,reservation,state):
    root.mkdir(parents=True,exist_ok=False);os.environ.update(environment(reservation));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
    import torch
    from experiments.diffusiongemma_fresh_20261113 import kernels as old
    from experiments.diffusiongemma_longbench_20261117 import kernels as new
    s=torch.load(state,map_location='cpu',weights_only=False)
    q=s['q'].cuda();n,h,_=q.shape
    # The original kernel uses signed-int32 element offsets for its D512
    # mean tensor. At this native128K state those offsets exceed INT32_MAX.
    # Preserve that failed attempt; profile a clearly named32K substate and
    # report the full-size requirement analytically, without modifying old code.
    original_length=len(s['k']);length=min(original_length,32768)
    keys=s['k'][:length].cuda();values=s['v'][:length].cuda()
    tiles=(length+63)//64
    mandatory=torch.zeros(tiles,device='cuda',dtype=torch.bool);mandatory[-5:]=True
    write(root/'config.json',dict(profile_state='first32768 native prefix keys plus original current queries; synthetic last5mandatory support',
        full_native_state_length=original_length,profile_keys=length,source_state_sha256=sha(state),
        old_D512_max_element_index=h*((n+127)//128)*math.ceil(original_length/64)*128*512-1,
        old_signed_int32_index_limit=2**31-1,full_old_execution_preserved_failed=True))
    nu=new.value_norm(values)[torch.arange(h,device='cuda')//8].repeat_interleave((n+127)//128)
    results={};masks={}
    try:
        for name in ['original_full_means','bounded_fused']:
            def run():
                if name=='original_full_means':
                    stats=old.statistics(q,keys,values.float(),1.)
                    return old.cumulative(stats,nu,mandatory,.05)
                stats=new.statistics(q,keys,None,1.,rows=32)
                return new.cumulative_fused(q,keys,values,stats,nu,mandatory,.05,rows_full=32,rows_cost=32)
            torch.cuda.empty_cache();baseline=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
            run();torch.cuda.synchronize();peak=torch.cuda.max_memory_allocated()-baseline
            a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record()
            mask=run();b.record();b.synchronize();masks[name]=mask.cpu()
            results[name]=dict(discovery_ms=a.elapsed_time(b),peak_extra_allocated_bytes=peak,
                selected_tiles=int(mask.sum()),eligible_tiles=mask.numel(),QK_passes=1 if name=='original_full_means' else 3,
                fullD512_PV_passes=1 if name=='original_full_means' else 2)
            write(root/(name+'.json'),results[name]);print(json.dumps(dict(implementation=name,**results[name])),flush=True)
        write(root/'receipt.json',dict(status='pass_standalone_profile',results=results,
            mask_differences=int((masks['original_full_means']!=masks['bounded_fused']).sum()),
            original_means_bytes=h*((n+127)//128)*tiles*128*512*4,
            full_native_original_means_bytes=h*((n+127)//128)*math.ceil(original_length/64)*128*512*4,
            full_native_original_execution='failed_preserved_illegal_address; signedint32_offset_overflow_consistent_with_source; no CUDA-sanitizer proof',
            profile_state_length=length,full_native_state_length=original_length,
            model_resident=False,native_state_sha256=sha(state),parameter=.05,accuracy_used=False,
            scope='standalone discovery only; original intermediate tensors may not fit alongside model; not native request latency',
            original_source_sha256=sha(ROOT/'experiments/diffusiongemma_fresh_20261113/kernels.py'),
            optimized_source_sha256=sha(ROOT/'experiments/diffusiongemma_longbench_20261117/kernels.py')))
        write(root/'final_complete.json',dict(status='pass_standalone_D512_profile',receipt_sha256=sha(root/'receipt.json')))
    except BaseException as e:
        write(root/'failure.json',dict(type=type(e).__name__,error=str(e),model_resident=False));raise


if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),Path(sys.argv[3]).resolve())
