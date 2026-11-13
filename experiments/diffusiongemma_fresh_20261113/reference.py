"""CPU FP64 mathematical oracles. No imports from previous sparse code."""
import math
import torch


def mandatory_tiles(length,current_start,current_end,tile=64):
    if not 0 <= current_start <= current_end <= length: raise ValueError('invalid current interval')
    return torch.tensor([j*tile < current_end and min((j+1)*tile,length)>current_start
                         for j in range((length+tile-1)//tile)],dtype=torch.bool)


def statistics(q,k,v,scale,legal=None,tile=64):
    # [query, query-head, D], [key, KV-head, D], FP64 independent full oracle.
    q,k,v=q.double(),k.double(),v.double();n,h,d=q.shape;length,hk,_=k.shape
    if h%hk:raise ValueError('GQA head mismatch')
    mapping=torch.arange(h)//(h//hk)
    score=torch.einsum('qhd,khd->hqk',q,k[:,mapping])*scale
    if legal is not None:score.masked_fill_(~legal[None],-math.inf)
    ls=[];means=[];maxima=[]
    for start in range(0,length,tile):
        s=score[:,:,start:start+tile];lm=torch.logsumexp(s,-1);valid=torch.isfinite(lm)
        w=torch.exp(s-torch.where(valid,lm,0.)[...,None]);w.masked_fill_(~torch.isfinite(s),0.)
        means.append(torch.einsum('hqk,khr->hqr',w,v[start:start+tile,mapping]))
        ls.append(lm);maxima.append(s.amax(-1))
    nu=v.square().sum(-1).mean(0).sqrt()[mapping]
    return torch.stack(ls,1),torch.stack(means,1),torch.stack(maxima,1),nu


def select(lm,mu,maximum,nu,mandatory,method,parameter=0.,weight=None):
    # One physical Q128 unit/head; padding is expressed by lm=-inf.
    lm,mu=lm.double(),mu.double();maximum=maximum.double();h,jt,n=lm.shape
    mandatory=mandatory.expand(h,jt);valid=torch.isfinite(lm)
    keep=valid.any(-1).clone();bad=(torch.isnan(lm)|torch.isposinf(lm)).any((1,2))
    if method in ('v2','bound'):bad|=(~torch.isfinite(mu)&valid[...,None]).any((1,2,3))
    if method=='blasst':bad|=(torch.isnan(maximum)|torch.isposinf(maximum)).any((1,2))
    weight=torch.ones((h,n),dtype=lm.dtype) if weight is None else weight.double()
    nu=nu.reshape(h,1).clamp_min(1e-12)
    if method=='allkept':return keep
    if method=='mass':
        p=(lm-torch.logsumexp(lm,1,keepdim=True)).exp().masked_fill(~valid,0.);score=p.amax(-1)
        for a in range(h):
            eligible=keep[a].sum().item();target=min(eligible,max(int(mandatory[a].sum()),math.floor(eligible/2+.5)))
            keep[a]=mandatory[a]&keep[a]
            order=sorted([j for j in range(jt) if valid[a,j].any() and not mandatory[a,j]],key=lambda j:(-score[a,j].item(),j))
            keep[a,order[:target-int(keep[a].sum())]]=True
    elif method=='bound':
        p=(lm-torch.logsumexp(lm,1,keepdim=True)).exp().masked_fill(~valid,0.)
        full=(p[...,None]*mu).sum(1);cost=p*(mu-full[:,None]).norm(dim=-1)/nu[:,None]
        for a in range(h):
            mass=torch.zeros(n,dtype=lm.dtype);error=mass.clone();live=valid[a].any(0)
            for j in sorted(range(jt),key=lambda j:(cost[a,j].max().item(),j)):
                if mandatory[a,j] or bad[a]:continue
                nm=mass+p[a,j];ne=error+cost[a,j]
                if bool((((nm<1)&(ne/(1-nm).clamp_min(1e-30)<parameter))|~live).all()):
                    keep[a,j]=False;mass=nm;error=ne
    elif method in ('v2','blasst'):
        keep.zero_();mass=torch.full((h,n),-math.inf,dtype=lm.dtype);state=torch.zeros_like(mu[:,0]);seen=mass.clone();support=torch.zeros_like(mass,dtype=torch.bool)
        # All mandatory tiles exactly initialized, ascending tile index.
        for j in range(jt):
            current=mandatory[:,j,None]&valid[:,j];combined=torch.logaddexp(mass,lm[:,j])
            eta=torch.exp(lm[:,j]-torch.where(torch.isfinite(combined),combined,0.)).masked_fill(~current,0.)
            state=(1-eta[...,None])*state+eta[...,None]*mu[:,j]
            mass=torch.where(current,combined,mass);seen=torch.where(current,torch.maximum(seen,maximum[:,j]),seen)
            support|=current;keep[:,j]=current.any(-1)
        for j in range(jt):
            active=valid[:,j]&~mandatory[:,j,None];combined=torch.logaddexp(mass,lm[:,j])
            eta=torch.exp(lm[:,j]-torch.where(torch.isfinite(combined),combined,0.)).masked_fill(~active,0.)
            if method=='v2':risk=eta*(mu[:,j]-state).norm(dim=-1)/nu*weight;take=(risk.masked_fill(~active,0.)>=parameter).any(-1)
            else:take=((maximum[:,j]-seen>=parameter)&active).any(-1)
            take=(take|(active&~support).any(-1)|bad)&active.any(-1)
            keep[:,j]|=take
            state=torch.where((take[:,None]&active)[...,None],(1-eta[...,None])*state+eta[...,None]*mu[:,j],state)
            mass=torch.where(active,combined,mass);seen=torch.where(active,torch.maximum(seen,maximum[:,j]),seen)
            support|=active&take[:,None]
    else:raise ValueError(method)
    keep[bad]=valid.any(-1)[bad];return keep


class Gate:
    def __init__(self):self.clear()
    def clear(self):self.q=self.r=self.u=self.previous=None
    def weights(self,length):
        if self.q is None:return torch.full((length,),4.)
        return 1+3*(1-(1-torch.exp(-self.r/2.5))*(1-self.q)*(1-self.u))
    def observe(self,top,probability,accepted):
        q=torch.ones_like(probability) if self.q is None else self.q
        r=torch.zeros_like(probability) if self.r is None else self.r
        flip=torch.zeros_like(accepted) if self.previous is None else top!=self.previous
        self.q=.65*q+.35*(~accepted).float();self.r=torch.where(flip,0.,(r+1)*accepted)
        self.u=(1-probability).clamp_min(0).sqrt();self.previous=top.clone()
