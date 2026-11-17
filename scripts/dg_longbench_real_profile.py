"""Common-state attention-module profiles, including discovery and native FA4."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.gpu_reservation import environment
from scripts.dg_longbench_qualify import sha,write


def main(root,reservation,state):
    root.mkdir(parents=True,exist_ok=False);os.environ.update(environment(reservation));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
    import torch
    from vllm.vllm_flash_attn.cute.interface import flash_attn_func
    from experiments.diffusiongemma_fresh_20261113 import kernels as old
    from experiments.diffusiongemma_longbench_20261117 import kernels as k
    from experiments.diffusiongemma_longbench_20261117.derived_cache import LayerCache
    from experiments.diffusiongemma_longbench_20261117.selector_optimizations import mass_exact_top128
    s=torch.load(state,map_location='cpu',weights_only=False)
    q=s['q'].cuda();keys=s['k'].cuda();values=s['v'].cuda();length=len(keys);n,h,_=q.shape
    ps=32;pages=math.ceil(length/ps);table=torch.randperm(pages,device='cuda').int()
    storage=torch.zeros((pages*ps,2,1024),device='cuda',dtype=q.dtype)
    storage[:length,:,:512]=keys;storage[:length,:,512:]=values
    physical=torch.empty((pages,ps,2,1024),device='cuda',dtype=q.dtype)
    physical[table.long()]=storage.view(pages,ps,2,1024);cache=physical.permute(0,2,1,3)
    mandatory=(torch.arange(math.ceil(length/64),device='cuda')*64<s['current_end'])&((torch.arange(math.ceil(length/64),device='cuda')+1)*64>s['current_start'])
    bank=(torch.randn((2,512,32),generator=torch.Generator().manual_seed(1729+s['layer']))/math.sqrt(32)).cuda()
    norm=k.value_norm(values)[torch.arange(16,device='cuda')//8].repeat_interleave(math.ceil(n/128))
    records=[]
    def timed(fn,repeats=5):
        for _ in range(2):fn()
        torch.cuda.synchronize();a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(repeats):fn()
        b.record();b.synchronize();return a.elapsed_time(b)/repeats
    dense_ms=timed(lambda:flash_attn_func(q[None],keys[None],values[None],softmax_scale=1.,causal=False))
    parameters={'mass_prefix_k8192_r4':0.,'v2_cti_r4':.003,'blasst_cti_r4':6.,'v2_cti_length_r4':.03,'v2_cti_cgate_r4':.01,'cumulative_d512_r4':.05}
    for arm,parameter in parameters.items():
        rank=0 if arm in ('mass_prefix_k8192_r4','blasst_cti_r4','cumulative_d512_r4') else 32
        layer=LayerCache('cuda',q.dtype,arm not in ('mass_prefix_k8192_r4','blasst_cti_r4'),rank==32)
        layer.update(cache,table,length,s['current_start'],1,bank)
        def route(stats,nu,new):
            if arm=='mass_prefix_k8192_r4':return mass_exact_top128(stats,mandatory) if new else k.mass_rank(stats,mandatory)
            if arm=='cumulative_d512_r4':return k.cumulative_fused(q,keys,values,stats,nu,mandatory,parameter,rows_full=32,rows_cost=32)
            if arm=='blasst_cti_r4':
                if not new:return old.online(stats,nu,mandatory,parameter-math.log(length),value=False)
                return k.online(stats,nu,mandatory,parameter-math.log(length),value=False,mandatory_interval=(s['current_start']//64,math.ceil(s['current_end']/64)),audit=False)
            tau=parameter*256/length if arm=='v2_cti_length_r4' else parameter
            weights=torch.full((h*math.ceil(n/128),128),4.,device='cuda') if arm=='v2_cti_cgate_r4' else None
            if not new:return old.online(stats,nu,mandatory,tau,weights)
            return k.online(stats,nu,mandatory,tau,weights,mandatory_interval=(s['current_start']//64,math.ceil(s['current_end']/64)),audit=False)
        def refresh_old():
            a,b=old.gather(cache,table,length,512)
            source=None if rank==0 else torch.einsum('khd,hdr->khr',b.float(),bank)
            stats=old.statistics(q,a,source,1.)
            nu=b.float().square().sum(-1).mean(0).sqrt()[torch.arange(16,device='cuda')//8].repeat_interleave(math.ceil(n/128))
            keep=route(stats,nu,False)
            return old.consume(q,a,b,keep)
        def refresh_new():
            a,b,nu,_=layer.update(cache,table,length,s['current_start'],1,bank)
            source=layer.projected[:length] if rank==32 else None
            stats=k.statistics(q,a,source,1.,rows=128 if rank==32 else 32)
            nu=torch.ones(h*math.ceil(n/128),device='cuda') if nu is None else nu[torch.arange(16,device='cuda')//8].repeat_interleave(math.ceil(n/128))
            keep=route(stats,nu,True);lists=k.make_lists(keep)
            return k.consume_paged_fa4(q,cache,k.fa4_layout(cache,table,length,lists,n,h),length)
        stats=k.statistics(q,keys,layer.projected[:length] if rank==32 else None,1.,rows=128 if rank==32 else 32)
        keep=route(stats,norm,True);lists=k.make_lists(keep);layout=k.fa4_layout(cache,table,length,lists,n,h)
        old_values=None if rank==0 else torch.einsum('khd,hdr->khr',values.float(),bank)
        old_stats=old.statistics(q,keys,old_values,1.)
        old_nu=values.float().square().sum(-1).mean(0).sqrt()[torch.arange(16,device='cuda')//8].repeat_interleave(math.ceil(n/128))
        old_keep=route(old_stats,old_nu,False);old_lists=old.make_lists(old_keep)
        mask_differences=int((old_keep!=keep).sum())
        held_old=lambda:old.consume_lists(q,*old.gather(cache,table,length,512),old_lists)
        held_new=lambda:k.consume_paged_fa4(q,cache,layout,length)
        F0=timed(refresh_old);H0=timed(held_old);F=timed(refresh_new);H=timed(held_new)
        r=dict(arm=arm,length=length,query_rows=n,unscored_development_parameter=parameter,
            old_refresh_ms=F0,old_held_ms=H0,new_refresh_ms=F,new_held_ms=H,
            old_uniform4_ms=(F0+3*H0)/4,new_uniform4_ms=(F+3*H)/4,native_FA4_contiguous_ms=dense_ms,
            old_reference='fixed optional128 quota plus mandatory; old full gather/statistics/online recurrence/consumer. Cumulative uses the new bounded selector with old summaries because the full historical mean tensor is not a feasible model-resident baseline',
            same_state_mask_differences=mask_differences,old_selected_tiles=int(old_keep.sum()),
            held_comparison='each implementation consumes its own same-state selected map; mask differences are explicit',
            prefix_cache='steady within-canvas refresh; first fill measured separately by cache qualification',
            native_paged_full_model_comparison_pending=True,consumer_kv_full_gather=False,
            selected_tiles=int(keep.sum()),eligible_tiles=keep.numel(),tile_traffic_padded_pairs=int(keep.sum())*128*64)
        records.append(r);print(json.dumps(r),flush=True)
        with (root/'records.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True) as profile:
            with torch.profiler.record_function('selected_paged_held'):held_new()
            torch.cuda.synchronize()
        (root/'private').mkdir(exist_ok=True);trace=root/'private'/f'{arm}_trace.json';profile.export_chrome_trace(str(trace))
        write(root/f'{arm}_profile_receipt.json',dict(trace_sha256=sha(trace),
            CUDA_events=[dict(name=x.key,device_time_total=x.device_time_total,count=x.count) for x in profile.key_averages() if x.device_time_total>0],
            no_full_KV_gather_in_held=True,selected_page_count=int(keep.sum()),key_value_read_model='per-head selected pages only; FA4 tileM64 tileN64 yields two CTA iterations per logicalQ128/KV64 tile, plus tail padding'))
        del layer,stats,keep,lists,layout,old_stats,old_keep,old_lists,old_values
    write(root/'final_complete.json',dict(status='pass_common_state_profiles_only',arms=len(records),state_sha256=sha(state),
        end_to_end_speedup_claim=False,kernel_sha256=sha(ROOT/'experiments/diffusiongemma_longbench_20261117/kernels.py')))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('reservation',type=Path);p.add_argument('state',type=Path)
    a=p.parse_args();main(a.root.resolve(),a.reservation.resolve(),a.state.resolve())
