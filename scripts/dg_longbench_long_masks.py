"""Bounded CPU FP64 oracle against full256-query/16-head CUDA routing."""
import json
import math
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.gpu_reservation import environment
from scripts.dg_longbench_qualify import sha,write


def oracle(q,k,v,bank,chunk=4096):
    import torch
    q,k,v,bank=q.double(),k.double(),v.double(),bank.double()
    projected=v@bank;nu=v.square().sum(-1).mean().sqrt();lm=[];maximum=[];means=[]
    full=torch.zeros((len(q),512),dtype=torch.float64);normalizer=torch.full((len(q),),-math.inf,dtype=torch.float64)
    for start in range(0,len(k),chunk):
        end=min(start+chunk,len(k));score=q@k[start:end].T
        z=torch.logsumexp(score,-1);out=score.softmax(-1)@v[start:end]
        combined=torch.logaddexp(normalizer,z);eta=(z-combined).exp()
        full=(1-eta[:,None])*full+eta[:,None]*out;normalizer=combined
        for j in range(0,end-start,64):
            s=score[:,j:j+64];a=torch.logsumexp(s,-1);w=(s-a[:,None]).exp()
            lm.append(a);maximum.append(s.amax(-1));means.append(w@projected[start+j:min(end,start+j+64)])
    lm=torch.stack(lm);maximum=torch.stack(maximum);means=torch.stack(means)
    p=(lm-normalizer[None,:]).exp();cost=torch.empty_like(p)
    for start in range(0,len(k),chunk):
        end=min(start+chunk,len(k));score=q@k[start:end].T
        for offset in range(0,end-start,64):
            j=(start+offset)//64;s=score[:,offset:offset+64]
            mean=(s-lm[j,:,None]).exp()@v[start+offset:min(end,start+offset+64)]
            cost[j]=p[j]*(mean-full).norm(dim=-1)/nu
    return lm,means,maximum,nu,p,cost


def main(root,reservation):
    root.mkdir(parents=True,exist_ok=False);os.environ.update(environment(reservation));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
    import torch
    from experiments.diffusiongemma_longbench_20261117 import kernels as k
    from experiments.diffusiongemma_longbench_20261117.runtime import Runtime
    from experiments.diffusiongemma_longbench_20261117.selector_optimizations import mass_exact_top128
    from experiments.diffusiongemma_fresh_20261113 import reference as ref
    torch.set_num_threads(2);rt=Runtime('v2_cti_r4');records=[]
    try:
        for length in [32768,65536,131072]:
            gen=torch.Generator().manual_seed(319)
            qbase=(torch.randn((256,2,512),generator=gen)*.1).bfloat16()
            keys=(torch.randn((length,2,512),generator=gen)*.1).bfloat16()
            values=torch.randn((length,2,512),generator=gen).bfloat16()
            bank=torch.randn((2,512,32),generator=torch.Generator().manual_seed(1734))/math.sqrt(32)
            q=qbase.repeat_interleave(8,1).cuda();kg=keys.cuda();vg=values.cuda();bg=bank.cuda()
            w=rt.workspace(q,32,True);projected=k.project(vg,bg,w['projected'])
            stats=k.statistics(q,kg,projected,1.,rows=128,buffers=w['stats']);norm=k.value_norm(vg)[torch.arange(16,device='cuda')//8].repeat_interleave(2)
            mandatory=ref.mandatory_tiles(length,length-256,length);mg=mandatory.cuda()
            parameters=[1.e-5,5.e-5,1.e-4]
            actuals={f'v2_{tau}':k.online(stats,norm,mg,tau).cpu() for tau in parameters}
            weights=torch.linspace(1,4,128).repeat(32,1).cuda()
            actuals['gate']=k.online(stats,norm,mg,5.e-5,weights,mandatory_interval=(len(mandatory)-4,len(mandatory))).cpu()
            clean_gate=k.online(stats,norm,mg,5.e-5,weights,mandatory_interval=(len(mandatory)-4,len(mandatory)),audit=False).cpu()
            assert torch.equal(clean_gate,actuals['gate'])
            actuals['blasst']=k.online(stats,norm,mg,-.05,value=False).cpu()
            mass_stats=k.statistics(q,kg,None,1.,rows=32)
            actuals['mass']=mass_exact_top128(mass_stats,mg).cpu()
            actuals['cumulative']=k.cumulative_fused(q,kg,vg,mass_stats,norm,mg,.05,rows_full=32,rows_cost=32).cpu()
            for head in range(2):
                for block in range(2):
                    lm,mu,mx,nu,p,cost=oracle(qbase[block*128:(block+1)*128,head],keys[:,head],values[:,head],bank[head])
                    expected={f'v2_{tau}':ref.select(lm[None],mu[None],mx[None],nu[None],mandatory,'v2',tau)[0] for tau in parameters}
                    expected['gate']=ref.select(lm[None],mu[None],mx[None],nu[None],mandatory,'v2',5.e-5,torch.linspace(1,4,128)[None])[0]
                    expected['blasst']=ref.select(lm[None],mu[None],mx[None],nu[None],mandatory,'blasst',-.05)[0]
                    mass=mandatory.clone();scores=p.amax(-1).tolist()
                    optional=sorted([j for j in range(len(mass)) if not mandatory[j]],key=lambda j:(-scores[j],j))
                    mass[optional[:128]]=True;expected['mass']=mass
                    bound=torch.ones(len(mass),dtype=torch.bool);omitted=torch.zeros(128,dtype=torch.float64);error=omitted.clone()
                    for j in sorted(range(len(mass)),key=lambda j:(float(cost[j].max()),j)):
                        if mandatory[j]:continue
                        nm=omitted+p[j];ne=error+cost[j]
                        if bool(((nm<1.-1.e-6)&(ne/(1.-nm).clamp_min(1.e-30)<.05)).all()):
                            bound[j]=False;omitted=nm;error=ne
                    expected['cumulative']=bound
                    for label,e in expected.items():
                        for repeated_head in range(head*8,(head+1)*8):
                            assert torch.equal(actuals[label][repeated_head*2+block],e),(length,head,block,label,'CPU/CUDA mask mismatch')
                    r=dict(length=length,kv_head=head,qblock=block,queries=128,replicated_query_heads=8,methods=len(expected),exact=True,
                        oracle_chunk_keys=4096,oracle_no_persistent_D512_tile_means=True)
                    print(json.dumps(r),flush=True);records.append(r)
                    with (root/'records.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
            del q,kg,vg,bg,stats,projected,actuals
        write(root/'final_complete.json',dict(status='pass_full_geometry_independent_masks',records=len(records),
            sources={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'experiments/diffusiongemma_longbench_20261117/kernels.py']}))
    except BaseException as e:
        write(root/'failure.json',dict(type=type(e).__name__,error=str(e)));raise

if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
