"""Diagnose preserved native-state Cgate FP64/FP32 one-tile disagreement."""
import json
import math
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.gpu_reservation import environment
from scripts.dg_longbench_qualify import sha,write


def trace(lm,mu,nu,mandatory,tau,weight,dtype):
    import torch
    lm,mu=lm.to(dtype),mu.to(dtype);n=lm.shape[1]
    mass=torch.full((n,),-math.inf,dtype=dtype);state=torch.zeros((n,32),dtype=dtype)
    risks={};keep=mandatory.clone()
    for j in mandatory.nonzero().flatten().tolist():
        combined=torch.logaddexp(mass,lm[j]);eta=(lm[j]-combined).exp()
        state=(1-eta[:,None])*state+eta[:,None]*mu[j];mass=combined
    for j in range(len(mandatory)):
        if mandatory[j]:continue
        combined=torch.logaddexp(mass,lm[j]);eta=(lm[j]-combined).exp()
        risk=eta*(mu[j]-state).norm(dim=-1)/nu*weight
        maximum=float(risk.max());take=maximum>=tau
        risks[j]=dict(maximum=maximum,row=int(risk.argmax()),take=take,margin=maximum-tau)
        if take:keep[j]=True;state=(1-eta[:,None])*state+eta[:,None]*mu[j]
        mass=combined
    return keep,risks


def main(root,reservation,state):
    root.mkdir(parents=True,exist_ok=False);os.environ.update(environment(reservation));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
    import torch
    from scripts.dg_longbench_long_masks import oracle
    from experiments.diffusiongemma_fresh_20261113 import kernels as old,reference as ref
    from experiments.diffusiongemma_longbench_20261117 import kernels as k
    s=torch.load(state,map_location='cpu',weights_only=False);head=5;block=1;length=len(s['k'])
    bank=torch.randn((2,512,32),generator=torch.Generator().manual_seed(1734))/math.sqrt(32)
    lm,mu,mx,norm,p,cost=oracle(s['q'][128:,head],s['k'][:,0],s['v'][:,0],bank[0])
    mandatory=ref.mandatory_tiles(length,s['current_start'],s['current_end'])
    q=s['q'][128:,head:head+1].cuda();keys=s['k'][:,:1].cuda();values=s['v'][:,:1].cuda()
    projected=torch.empty((length,2,32),device='cuda')
    # Projection primitive is fixed to the native two-KV-head geometry.
    all_values=s['v'].cuda();k.project(all_values,bank.cuda(),projected)
    projected=projected[:,:1].contiguous();nu=values.float().square().sum(-1).mean().sqrt().reshape(1)
    optimized=k.statistics(q,keys,projected,1.,rows=128)
    old_projected=torch.einsum('khd,hdr->khr',all_values.float(),bank.cuda())[:,:1].contiguous()
    original=old.statistics(q,keys,old_projected,1.)
    w=torch.full((1,128),4.,device='cuda');mg=mandatory.cuda()
    got=k.online(optimized,nu,mg,.01,w).cpu()[0]
    before=old.online(original,nu,mg,.01,w).cpu()[0]
    exact,risks=trace(lm,mu,norm,mandatory,.01,4.,torch.float64)
    optimized64,risks_opt=trace(optimized.lm[0].cpu(),optimized.mean[0].cpu(),nu.cpu()[0],mandatory,.01,4.,torch.float64)
    original64,risks_old=trace(original.lm[0].cpu(),original.mean[0].cpu(),nu.cpu()[0],mandatory,.01,4.,torch.float64)
    independent_fp32,risks32=trace(optimized.lm[0].cpu(),optimized.mean[0].cpu(),nu.cpu()[0],mandatory,.01,4.,torch.float32)
    different=(got!=exact).nonzero().flatten().tolist()
    diagnostics=[]
    for tile in sorted(set(different+(before!=exact).nonzero().flatten().tolist())):
        diagnostics.append(dict(tile=tile,fp64=risks[tile],optimized_summaries_fp64=risks_opt[tile],
            original_summaries_fp64=risks_old[tile],optimized_summaries_cpu_fp32=risks32[tile],
            CUDA_optimized=bool(got[tile]),CUDA_original=bool(before[tile])))
    receipt=dict(status='diagnostic_not_gate_pass',state_sha256=sha(state),head=head,qblock=block,parameter=.01,weight=4.,
        optimized_vs_fp64_tiles=different,original_vs_fp64_tiles=(before!=exact).nonzero().flatten().tolist(),
        optimized_vs_original_tiles=(got!=before).nonzero().flatten().tolist(),
        CUDA_vs_independent_cpu_FP32_tiles=(got!=independent_fp32).nonzero().flatten().tolist(),diagnostics=diagnostics,
        logmass_max_abs_error=float((optimized.lm[0].cpu().double()-lm).abs().max()),
        projected_mean_max_abs_error=float((optimized.mean[0].cpu().double()-mu).abs().max()),
        normalized_rms_relative_error=float(abs(float(nu)-float(norm))/float(norm)),source_sha256=sha(Path(__file__)))
    write(root/'receipt.json',receipt);print(json.dumps(receipt),flush=True)


if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),Path(sys.argv[3]).resolve())
