"""Independent mathematical CPU/CUDA and D512 consumer qualification."""
import argparse,os,json,math,hashlib,time,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.gpu_reservation import environment

def main(root,out):
    os.environ.update(environment(root.parent/'reservation/attempt001'));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
    import torch
    from experiments.diffusiongemma_fresh_20261113 import kernels as k,reference as ref
    out.mkdir(parents=True,exist_ok=False);started=time.time();records=[]
    (out/'binding.json').write_text(json.dumps(dict(kernel_sha256=hashlib.sha256(Path(k.__file__).read_bytes()).hexdigest(),
        qualifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),status='frozen_before_execution'),indent=2)+'\n')
    def append(x):
        records.append(x)
        with (out/'records.jsonl').open('a') as f:f.write(json.dumps(x)+'\n')
    # Small random BF16 native-dimensional states; all mandatory overlap cases.
    for case,(n,l,start) in enumerate([(17,273,17),(128,384,128),(256,443,187),(256,512,256),(131,1027,896)]):
        gen=torch.Generator().manual_seed(31+case)
        q=torch.randn(n,4,512,generator=gen).bfloat16();key=torch.randn(l,2,512,generator=gen).bfloat16();v=torch.randn(l,2,512,generator=gen).bfloat16()
        d=(q.cuda(),key.cuda(),v.cuda());s=k.statistics(*d,.04)
        lm,mu,mx,nu=ref.statistics(q,key,v,.04);qb=math.ceil(n/128);jt=math.ceil(l/64);u=4*qb
        oracle_lm=torch.full((u,jt,128),-math.inf,dtype=torch.float64);oracle_mu=torch.zeros(u,jt,128,512,dtype=torch.float64);oracle_max=oracle_lm.clone()
        for head in range(4):
            for b in range(qb):
                take=min(128,n-b*128);ix=head*qb+b
                oracle_lm[ix,:,:take]=lm[head,:,b*128:b*128+take];oracle_mu[ix,:,:take]=mu[head,:,b*128:b*128+take];oracle_max[ix,:,:take]=mx[head,:,b*128:b*128+take]
        live=torch.isfinite(oracle_lm)
        assert (s.lm.cpu()[live]-oracle_lm[live]).abs().max()<1e-4
        assert (s.mean.cpu()-oracle_mu).abs().max()<1e-4
        m=ref.mandatory_tiles(l,start,l);gpu_m=m.cuda();unitnu=nu.repeat_interleave(qb)
        for method,threshold in [('mass',0.),('v2',0.),('v2',.02),('v2',10.),('blasst',-2.),('blasst',0.),('blasst',1.),('bound',.2)]:
            if method=='mass':actual=k.mass_rank(s,gpu_m)
            elif method=='bound':actual=k.cumulative(s,unitnu.float().cuda(),gpu_m,threshold)
            else:actual=k.online(s,unitnu.float().cuda(),gpu_m,threshold,value=method=='v2')
            expected=ref.select(oracle_lm,oracle_mu,oracle_max,unitnu,m,method,threshold)
            assert torch.equal(actual.cpu(),expected),(case,method,threshold,'mask mismatch')
            append(dict(case=case,method=method,threshold=threshold,mask_exact=True,kept=int(actual.sum()),mandatory=int(gpu_m.sum())*u))
        # Independently build FP64 masked attention from actual mask and compare FA4.
        for allkept in [True,False]:
            keep=torch.ones((u,jt),dtype=torch.bool,device='cuda') if allkept else k.mass_rank(s,gpu_m)
            result=k.consume(*d,keep,.04).cpu().double()
            p=(oracle_lm-torch.logsumexp(oracle_lm,1,keepdim=True)).exp().nan_to_num(0.)*keep.cpu()[...,None]
            exact=(p[...,None]*oracle_mu).sum(1)/p.sum(1).clamp_min(1e-30)[...,None]
            exact=exact.view(4,qb*128,512)[:,:n].transpose(0,1)
            diff=result-exact;rel=float(diff.norm()/exact.norm());tails=diff.norm(dim=-1)/exact.norm(dim=-1).clamp_min(1e-8)
            assert rel<.004,('consumer gate',case,rel)
            append(dict(case=case,consumer='fresh_triton_D512_common_softmax',allkept=allkept,relative_l2=rel,row_p95=float(tails.quantile(.95)),row_max=float(tails.max())))
    # Scalar constructed cases directly exercise discrete equality/no-support.
    from types import SimpleNamespace
    for loglambda in [-1.,0.,1.]:
        lm=torch.zeros(1,6,128);lm[:,:,3:]=-math.inf
        mx=lm.clone();mx[:,1,:3]=1.;mx[:,2,:3]=2.
        mu=torch.zeros(1,6,128,32);m=torch.tensor([False,False,False,True,True,True]);nu=torch.ones(1)
        s=SimpleNamespace(lm=lm.cuda(),mean=mu.cuda(),maximum=mx.cuda(),rank=32)
        a=k.online(s,nu.cuda(),m.cuda(),loglambda,value=False).cpu();e=ref.select(lm,mu,mx,nu,m,'blasst',loglambda)
        assert torch.equal(a,e);append(dict(synthetic='ties_padding_multiple_current',loglambda=loglambda,exact=True))
    (out/'final_complete.json').write_text(json.dumps(dict(status='pass',cases=len(records),worker_seconds=time.time()-started,
        source_sha256=hashlib.sha256(Path(k.__file__).read_bytes()).hexdigest(),consumer_relative_l2_gate=.004,FP64_reference=True),indent=2)+'\n')

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('root',type=Path);a.add_argument('out',type=Path);x=a.parse_args();main(x.root.resolve(),x.out.resolve())
