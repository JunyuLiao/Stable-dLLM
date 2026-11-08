"""BLASST maximum-gap admission with a bounded monotone projected-value factor."""
import math
import torch
import triton as tr
import triton.language as tl
from triton.language.extra.cuda import libdevice as lib


@tr.jit
def _chunk(LM, MU, MX, NU, KEEP, MASS, OUT, SEEN, SUPPORT, RISK,
           JT:tl.constexpr, START, COUNT:tl.constexpr, LOG_LAMBDA, BETA:tl.constexpr, CAP:tl.constexpr):
    unit=tl.program_id(0);row=tl.arange(0,128);d=tl.arange(0,32)
    mass=tl.load(MASS+unit*128+row)
    output=tl.load(OUT+unit*4096+row[:,None]*32+d[None])
    seen=tl.load(SEEN+unit*128+row);support=tl.load(SUPPORT+unit*128+row)
    nu=tl.maximum(tl.load(NU+unit*128+row),1.e-12)
    for it in range(COUNT):
        j=START+it;dest=(unit*JT+j)*128+row
        lm=tl.load(LM+dest);mu=tl.load(MU+dest[:,None]*32+d[None]);mx=tl.load(MX+dest)
        live=lm > -float('inf')
        top=tl.maximum(mass,lm);safe=tl.where(top > -float('inf'),top,0.)
        combined=safe+lib.log(lib.exp(mass-safe)+lib.exp(lm-safe))
        eta=tl.where(live,lib.exp(lm-tl.where(combined > -float('inf'),combined,0.)),0.)
        delta=mu-output;distance=tl.sqrt(tl.sum(delta*delta,1))/nu
        gap=tl.where(live & (seen > -float('inf')),mx-seen,tl.where(live,float('inf'),-float('inf')))
        rho=gap+lib.log(1.+BETA*tl.minimum(distance,CAP))
        risk=tl.max(tl.where(live,rho,-float('inf')),0)
        first=tl.sum((live & ~support).to(tl.int32),0)>0
        take=(tl.sum(live.to(tl.int32),0)>0)&(first|(risk>=LOG_LAMBDA))
        tl.store(KEEP+unit*JT+j,take);tl.store(RISK+unit*JT+j,risk)
        output=tl.where(take,(1-eta[:,None])*output+eta[:,None]*mu,output)
        mass=tl.where(take,combined,mass);support|=live&take
        seen=tl.maximum(seen,mx)
    tl.store(MASS+unit*128+row,mass);tl.store(OUT+unit*4096+row[:,None]*32+d[None],output)
    tl.store(SEEN+unit*128+row,seen);tl.store(SUPPORT+unit*128+row,support)


def run(stats,maxima,log_lambda,mandatory,beta=1.0,cap=2.0):
    if not math.isfinite(log_lambda) or beta<0 or cap<0:
        raise ValueError('invalid hybrid parameters')
    torch._assert_async(mandatory[:,-1].all() & ~mandatory[:,:-1].any(),'one mandatory current tile')
    u,jt,q=stats.log_mass.shape
    assert q==128 and maxima.shape==stats.log_mass.shape
    keep=torch.zeros_like(mandatory);keep[:,-1]=True
    mass=stats.log_mass[:,-1].contiguous().clone();output=stats.mean[:,-1].contiguous().clone()
    seen=maxima[:,-1].contiguous().clone();support=torch.isfinite(mass)
    output.masked_fill_(~support[...,None],0.)
    risk=torch.full((u,jt),-math.inf,device=mass.device);risk[:,-1]=math.inf
    for start in range(0,jt-1,128):
        _chunk[(u,)](stats.log_mass,stats.mean,maxima,stats.nu,keep,mass,output,seen,support,risk,
                     jt,start,min(128,jt-1-start),log_lambda,beta,cap,num_warps=8)
    bad=stats.invalid.any((1,2)) | (torch.isnan(maxima)|torch.isposinf(maxima)).any((1,2))
    keep|=bad[:,None]
    return keep,output,mass,risk
