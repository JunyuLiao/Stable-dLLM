"""Original versus bounded D512 discovery on one native state, model absent."""
import json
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
    q=s['q'].cuda();keys=s['k'].cuda();values=s['v'].cuda();n,h,_=q.shape;length=len(keys)
    tiles=(length+63)//64;mandatory=(torch.arange(tiles,device='cuda')*64<s['current_end'])&((torch.arange(tiles,device='cuda')+1)*64>s['current_start'])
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
            model_resident=False,native_state_sha256=sha(state),parameter=.05,accuracy_used=False,
            scope='standalone discovery only; original intermediate tensors may not fit alongside model; not native request latency',
            original_source_sha256=sha(ROOT/'experiments/diffusiongemma_fresh_20261113/kernels.py'),
            optimized_source_sha256=sha(ROOT/'experiments/diffusiongemma_longbench_20261117/kernels.py')))
        write(root/'final_complete.json',dict(status='pass_standalone_D512_profile',receipt_sha256=sha(root/'receipt.json')))
    except BaseException as e:
        write(root/'failure.json',dict(type=type(e).__name__,error=str(e),model_resident=False));raise


if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),Path(sys.argv[3]).resolve())
