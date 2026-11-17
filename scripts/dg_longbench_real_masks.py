"""Bounded FP64 oracles on captured native states, all actual query heads."""
import argparse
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
    from scripts.dg_longbench_long_masks import oracle
    from experiments.diffusiongemma_longbench_20261117 import kernels as k
    from experiments.diffusiongemma_longbench_20261117.selector_optimizations import mass_exact_top128
    from experiments.diffusiongemma_fresh_20261113 import reference as ref
    torch.set_num_threads(2);data=torch.load(state,map_location='cpu',weights_only=False)
    qcpu,kcpu,vcpu=data['q'],data['k'],data['v'];n,h,_=qcpu.shape;length=len(kcpu);qb=math.ceil(n/128)
    assert n==256 and h==16
    bank=torch.randn((2,512,32),generator=torch.Generator().manual_seed(1729+data['layer']))/math.sqrt(32)
    q,keys,values,bg=qcpu.cuda(),kcpu.cuda(),vcpu.cuda(),bank.cuda();pv=torch.empty((length,2,32),device='cuda')
    k.project(values,bg,pv);nu=values.float().square().sum(-1).mean(0).sqrt()[torch.arange(h,device='cuda')//8].repeat_interleave(qb)
    m=ref.mandatory_tiles(length,data['current_start'],data['current_end']);mg=m.cuda()
    stats=k.statistics(q,keys,pv,1.,rows=128);plain=k.statistics(q,keys,None,1.,rows=32)
    actual={}
    parameters={'v2':.003,'length':.03*256/length,'gate':.01}
    for label,tau in parameters.items():
        weights=torch.full((h*qb,128),4.,device='cuda') if label=='gate' else None
        actual[label]=k.online(stats,nu,mg,tau,weights,mandatory_interval=(data['current_start']//64,math.ceil(data['current_end']/64))).cpu()
    actual['mass']=mass_exact_top128(plain,mg).cpu()
    actual['blasst']=k.online(plain,nu,mg,6.-math.log(length),value=False,mandatory_interval=(data['current_start']//64,math.ceil(data['current_end']/64))).cpu()
    actual['cumulative']=k.cumulative_fused(q,keys,values,plain,nu,mg,.05,rows_full=32,rows_cost=32).cpu()
    records=[];differences=[]
    try:
        for head in range(h):
            kv=head//8
            for block in range(qb):
                lm,mu,mx,norm,p,cost=oracle(qcpu[block*128:(block+1)*128,head],kcpu[:,kv],vcpu[:,kv],bank[kv])
                expected={}
                for label,tau in parameters.items():
                    weights=torch.full((1,128),4.) if label=='gate' else None
                    expected[label]=ref.select(lm[None],mu[None],mx[None],norm[None],m,'v2',tau,weights)[0]
                expected['blasst']=ref.select(lm[None],mu[None],mx[None],norm[None],m,'blasst',6.-math.log(length))[0]
                mass=m.clone();scores=p.amax(-1).tolist();optional=sorted([j for j in range(len(m)) if not m[j]],key=lambda j:(-scores[j],j))
                mass[optional[:128]]=True;expected['mass']=mass
                bound=torch.ones(len(m),dtype=torch.bool);omitted=torch.zeros(128,dtype=torch.float64);error=omitted.clone()
                for j in sorted(range(len(m)),key=lambda j:(float(cost[j].max()),j)):
                    if m[j]:continue
                    nm=omitted+p[j];ne=error+cost[j]
                    if bool(((nm<1.-1.e-6)&(ne/(1.-nm).clamp_min(1.e-30)<.05)).all()):
                        bound[j]=False;omitted=nm;error=ne
                expected['cumulative']=bound
                mismatch={name:int((value!=actual[name][head*qb+block]).sum()) for name,value in expected.items()}
                r=dict(layer=data['layer'],length=length,head=head,qblock=block,mismatch_tiles=mismatch,exact=not any(mismatch.values()))
                records.append(r);print(json.dumps(r),flush=True)
                with (root/'records.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
                if not r['exact']:differences.append(r)
        write(root/'receipt.json',dict(status='pass' if not differences else 'fail',state_sha256=sha(state),records=len(records),differences=differences,
            oracle='independent CPU FP64 QK, D512 full output/costs and ordered selectors; 4096-key chunks',source_sha256=sha(Path(__file__))))
        assert not differences,('native-state mask gate',len(differences))
        write(root/'final_complete.json',dict(status='pass_native_state_independent_masks',receipt_sha256=sha(root/'receipt.json')))
    except BaseException as e:
        write(root/'failure.json',dict(type=type(e).__name__,error=str(e)));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('reservation',type=Path);p.add_argument('state',type=Path);a=p.parse_args()
    main(a.root.resolve(),a.reservation.resolve(),a.state.resolve())
