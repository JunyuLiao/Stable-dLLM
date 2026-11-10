"""Online128 and independent cumulative full128 reference/selectors."""
import math
from types import SimpleNamespace
import torch
import triton as tr
import triton.language as tl
from triton.language.extra.cuda import libdevice as lib


@tr.jit
def _statistics(Q,K,V,LM,MU,N,NK,H:tl.constexpr,HK:tl.constexpr,R:tl.constexpr,JT:tl.constexpr,SCALE,
                QH:tl.constexpr,QQ:tl.constexpr,KH:tl.constexpr,KK:tl.constexpr,VH:tl.constexpr,VK:tl.constexpr):
    h=tl.program_id(0);j=tl.program_id(1);chunk=tl.program_id(2)
    row=chunk*16+tl.arange(0,16);key=j*64+tl.arange(0,64);d=tl.arange(0,128);r=tl.arange(0,R)
    q=tl.load(Q+h*QH+row[:,None]*QQ+d[None],row[:,None]<N,0.)
    k=tl.load(K+(h//(H//HK))*KH+key[None]*KK+d[:,None],key[None]<NK,0.)
    s=tl.dot(q,k)*SCALE;s=tl.where((row[:,None]<N)&(key[None]<NK),s,-float('inf'))
    m=tl.max(s,1);safe=tl.where(m>-float('inf'),m,0.);p=lib.exp(s-safe[:,None]);z=tl.sum(p,1)
    w=p/tl.maximum(z,1.e-30)[:,None]
    v=tl.load(V+(h//(H//HK))*VH+key[:,None]*VK+r[None],key[:,None]<NK,0.).to(tl.float32)
    mean=tl.dot(w,v,input_precision='tf32x3')
    dest=(h*JT+j)*128+row
    tl.store(LM+dest,tl.where(m>-float('inf'),safe+lib.log(tl.maximum(z,1.e-30)),-float('inf')))
    tl.store(MU+dest[:,None]*R+r[None],mean)


def statistics(q,k,v,scale):
    _,h,n,_=q.shape;hk,nk=k.shape[1:3];rank=v.shape[-1];jt=(nk+63)//64
    lm=torch.full((h,jt,128),-math.inf,device=q.device);mu=torch.zeros((h,jt,128,rank),device=q.device)
    _statistics[(h,jt,(n+15)//16)](q,k,v,lm,mu,n,nk,h,hk,rank,jt,scale,q.stride(1),q.stride(2),k.stride(1),k.stride(2),v.stride(1),v.stride(2),num_warps=4)
    nu=v[0].float().square().sum(-1).mean(-1).sqrt()
    nu=nu[torch.arange(h,device=q.device)//(h//hk)][:,None].expand(h,128).contiguous()
    bad=(torch.isnan(lm)|torch.isposinf(lm))|(~torch.isfinite(mu)).any(-1)
    return SimpleNamespace(log_mass=lm,mean=mu,nu=nu,invalid=bad,valid=torch.isfinite(lm))


def online_reference(s,tau,preserve=True,weight=None):
    lm,mu=s.log_mass,s.mean;h,jt,n=lm.shape
    mass=torch.full_like(lm[:,0],-math.inf);state=torch.zeros_like(mu[:,0]);support=torch.zeros_like(mass,dtype=torch.bool)
    keep=torch.zeros((h,jt),device=lm.device,dtype=torch.bool)
    risk=torch.full((h,jt),-math.inf,device=lm.device)
    bad=s.invalid.any((1,2));weight=torch.ones_like(mass) if weight is None else weight
    for j in [jt-1,*range(jt-1)]:
        live=torch.isfinite(lm[:,j]);combined=torch.logaddexp(mass,lm[:,j])
        eta=torch.where(live,torch.exp(lm[:,j]-torch.where(torch.isfinite(combined),combined,0.)),0.)
        rho=eta*(mu[:,j]-state).norm(dim=-1)/s.nu.clamp_min(1e-12)*weight
        take=live.any(-1)&((j==jt-1)|(live&~support).any(-1)|bad|(rho.masked_fill(~live,0).amax(-1)>=tau))
        keep[:,j]=take;risk[:,j]=rho.masked_fill(~live,0).amax(-1)
        state=torch.where(take[:,None,None],(1-eta[...,None])*state+eta[...,None]*mu[:,j],state)
        mass=combined if preserve else torch.where(take[:,None],combined,mass);support|=live&take[:,None]
    keep[bad]=True
    return keep,state,mass,risk


@tr.jit
def _online(LM,MU,NU,BAD,WEIGHT,KEEP,STATE,MASS,RISK,JT:tl.constexpr,R:tl.constexpr,TAU,PRESERVE:tl.constexpr):
    h=tl.program_id(0);row=tl.arange(0,128);d=tl.arange(0,R)
    mass=tl.load(LM+(h*JT+JT-1)*128+row);state=tl.load(MU+((h*JT+JT-1)*128+row[:,None])*R+d[None])
    support=mass>-float('inf');state=tl.where(support[:,None],state,0.)
    nu=tl.maximum(tl.load(NU+h*128+row),1.e-12);weight=tl.load(WEIGHT+h*128+row)
    tl.store(KEEP+h*JT+JT-1,True)
    for j in range(JT-1):
        dest=(h*JT+j)*128+row;lm=tl.load(LM+dest);mu=tl.load(MU+dest[:,None]*R+d[None]);live=lm>-float('inf')
        top=tl.maximum(mass,lm);safe=tl.where(top>-float('inf'),top,0.)
        combined=safe+lib.log(lib.exp(mass-safe)+lib.exp(lm-safe))
        eta=tl.where(live,lib.exp(lm-tl.where(combined>-float('inf'),combined,0.)),0.)
        delta=mu-state;rho=eta*tl.sqrt(tl.sum(delta*delta,1))/nu*weight
        maximum=tl.max(tl.where(live,rho,0.),0)
        take=(tl.sum(live.to(tl.int32),0)>0)&((tl.sum((live&~support).to(tl.int32),0)>0)|(maximum>=TAU))
        tl.store(KEEP+h*JT+j,take);tl.store(RISK+h*JT+j,maximum)
        state=tl.where(take,(1-eta[:,None])*state+eta[:,None]*mu,state)
        mass=tl.where(take|PRESERVE,combined,mass);support|=live&take
    tl.store(STATE+h*128*R+row[:,None]*R+d[None],state);tl.store(MASS+h*128+row,mass)


def online(s,tau,preserve=True,weight=None):
    h,jt,q=s.log_mass.shape;r=s.mean.shape[-1];assert q==128 and r in (32,128)
    keep=torch.empty((h,jt),device=s.mean.device,dtype=torch.bool);state=torch.empty_like(s.mean[:,0]);mass=torch.empty_like(s.log_mass[:,0]);risk=torch.zeros_like(keep,dtype=torch.float32)
    w=torch.ones_like(s.nu) if weight is None else weight.contiguous()
    _online[(h,)](s.log_mass,s.mean,s.nu,s.invalid,w,keep,state,mass,risk,jt,r,tau,preserve,num_warps=8)
    keep|=s.invalid.any((1,2))[:,None]
    return keep,state,mass,risk


def cumulative_reference(s,epsilon):
    lm,mu=s.log_mass,s.mean;valid=torch.isfinite(lm);p=(lm-torch.logsumexp(lm,1,keepdim=True)).exp().masked_fill(~valid,0.)
    output=(p[...,None]*mu).sum(1);distance=(mu-output[:,None]).norm(dim=-1)/s.nu[:,None].clamp_min(1e-12)
    cost=p*distance;score=cost.amax(-1);score[:,-1]=math.inf
    order=score.argsort(dim=-1,stable=True);keep=valid.any(-1);mass=torch.zeros_like(p[:,0]);bound=torch.zeros_like(mass)
    bad=s.invalid.any((1,2))|(~torch.isfinite(mu)&valid[...,None]).any((1,2,3))
    for h in range(lm.shape[0]):
        if bad[h]:continue
        for j in order[h].tolist():
            if j==lm.shape[1]-1:continue
            nm=mass[h]+p[h,j];nb=bound[h]+cost[h,j]
            live=valid[h].any(0)
            if bool(((nm<1)&(nb/(1-nm).clamp_min(1e-30)<epsilon)|~live).all()):
                keep[h,j]=False;mass[h]=nm;bound[h]=nb
    keep[bad]=valid.any(-1)[bad]
    return keep,dict(probability=p,output=output,omitted_mass=mass,bound_numerator=bound)


@tr.jit
def _cumulative(P,COST,ORDER,KEEP,JT:tl.constexpr,EPS):
    h=tl.program_id(0);row=tl.arange(0,128);mass=tl.full((128,),0.,tl.float32);bound=mass
    for index in range(JT):
        j=tl.load(ORDER+h*JT+index);p=tl.load(P+(h*JT+j)*128+row);c=tl.load(COST+(h*JT+j)*128+row)
        nm=mass+p;nb=bound+c
        safe=(nm<1.)&(nb/tl.maximum(1.-nm,1.e-30)<EPS)
        skip=(j!=JT-1)&(tl.sum((~safe).to(tl.int32),0)==0)
        tl.store(KEEP+h*JT+j,~skip);mass=tl.where(skip,nm,mass);bound=tl.where(skip,nb,bound)


def cumulative(s,epsilon):
    valid=torch.isfinite(s.log_mass)
    p=(s.log_mass-torch.logsumexp(s.log_mass,1,keepdim=True)).exp().masked_fill(~valid,0.)
    output=(p[...,None]*s.mean).sum(1)
    cost=p*(s.mean-output[:,None]).norm(dim=-1)/s.nu[:,None].clamp_min(1e-12)
    score=cost.masked_fill(~valid,0.).amax(-1);score[:,-1]=math.inf
    order=score.argsort(dim=-1,stable=True);h,jt,_=p.shape;keep=torch.empty((h,jt),device=p.device,dtype=torch.bool)
    _cumulative[(h,)](p,cost,order,keep,jt,epsilon,num_warps=4)
    keep|=s.invalid.any((1,2))[:,None];keep&=valid.any(-1)
    return keep,dict(probability=p,output=output,cost=cost)
