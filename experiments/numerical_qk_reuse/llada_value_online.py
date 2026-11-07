"""LLaDA D128 streaming V2-CTI; projected routing and retained output separate."""
import math
import torch
import triton as tr
import triton.language as tl
from triton.language.extra.cuda import libdevice as lib


@tr.jit(do_not_specialize=['NK','KS0','VS0','ZS0'])
def _stream(Q,K,V,Z,NU,W,OUT,KEEP,STATE,LMOUT,RISK,COUNT,INDEX,INVALID,
            N:tl.constexpr,NK,H:tl.constexpr,HK:tl.constexpr,
            QS0:tl.constexpr,QS1:tl.constexpr,KS0,KS1:tl.constexpr,
            VS0,VS1:tl.constexpr,ZS0,SCALE:tl.constexpr,LOG_TAU,
            BM:tl.constexpr,STAGES:tl.constexpr,WEIGHTED:tl.constexpr,
            TRACE:tl.constexpr,OUTPUT:tl.constexpr,LISTS:tl.constexpr):
    h=tl.program_id(0);kh=h//(H//HK);jt=tl.cdiv(NK,64)
    row=tl.arange(0,BM);dim=tl.arange(0,128);kk=tl.arange(0,64);rr=tl.arange(0,32)
    q=tl.load(Q+h*QS0+row[:,None]*QS1+dim[None],row[:,None]<N,0.)
    nu=tl.maximum(tl.load(NU+kh),1e-12)
    weight=tl.load(W+row,row<N,1.) if WEIGHTED else tl.full((BM,),1.,tl.float32)
    state=tl.full((BM,32),0.,tl.float32)
    previous=tl.full((BM,),-float('inf'),tl.float32)
    support=tl.full((BM,),False,tl.int1)
    out=tl.full((BM,128),0.,tl.float32)
    om=tl.full((BM,),-float('inf'),tl.float32);od=tl.full((BM,),0.,tl.float32)
    bad_unit=tl.full((),False,tl.int1);count=tl.full((),0,tl.int32)
    for step in tl.range(jt,num_stages=STAGES):
        j=tl.where(step==0,jt-1,step-1);key=j*64+kk
        k=tl.load(K+kh*KS0+key[None]*KS1+dim[:,None],key[None]<NK,0.)
        scores=tl.dot(q,k)*SCALE
        legal=(row[:,None]<N)&(key[None]<NK)
        bad=tl.sum((legal&((scores!=scores)|(scores==float('inf')))).to(tl.int32),1)>0
        scores=tl.where(legal,scores,-float('inf'))
        mx=tl.max(scores,1);active=mx > -float('inf');safe=tl.where(active,mx,0.)
        p=lib.exp(scores-safe[:,None]);den=tl.sum(p,1)
        pn=p/tl.maximum(den,1e-30)[:,None]
        z=tl.load(Z+kh*ZS0+key[:,None]*32+rr[None],key[:,None]<NK,0.)
        mu=tl.dot(pn,z,input_precision='tf32x3')
        bad|=tl.sum(((mu!=mu)|(tl.abs(mu)==float('inf'))).to(tl.int32),1)>0
        lm=tl.where(active&~bad,safe+lib.log(tl.maximum(den,1e-30)),-float('inf'))
        mu=tl.where(bad[:,None],0.,mu)
        top=tl.maximum(previous,lm);safe_top=tl.where(top > -float('inf'),top,0.)
        combined=tl.where(top > -float('inf'),safe_top+lib.log(1.+lib.exp(-tl.abs(previous-lm))),-float('inf'))
        eta=tl.where(active,lib.exp(lm-tl.where(combined > -float('inf'),combined,0.)),0.)
        delta=mu-state
        rho=eta*tl.sqrt(tl.sum(delta*delta,1))/nu
        risk=lib.log(tl.max(tl.where(active,rho*weight,0.),0))
        first=tl.sum((active&~support).to(tl.int32),0)>0
        bad_unit|=tl.sum(bad.to(tl.int32),0)>0
        take=(tl.sum(active.to(tl.int32),0)>0)&((step==0)|first|bad_unit|(risk>=LOG_TAU))
        tl.store(KEEP+h*jt+j,take)
        if TRACE:tl.store(RISK+h*jt+j,risk)
        if LISTS:
            if take:tl.store(INDEX+h*jt+count,j)
        count+=take.to(tl.int32)
        state=tl.where(take,(1-eta[:,None])*state+eta[:,None]*mu,state)
        previous=combined;support|=active&take
        if OUTPUT:
            if take:
                newmax=tl.maximum(om,mx);newmax=tl.where(newmax > -float('inf'),newmax,0.)
                alpha=lib.exp(om-newmax)
                mass=lib.exp(mx-newmax)
                probability=p*mass[:,None]
                value=tl.load(V+kh*VS0+key[:,None]*VS1+dim[None],key[:,None]<NK,0.)
                out=out*alpha[:,None]+tl.dot(probability.to(tl.bfloat16),value)
                od=od*alpha+den*mass;om=newmax
    if bad_unit:
        for j in range(jt):tl.store(KEEP+h*jt+j,True)
    if OUTPUT:
        tl.store(OUT+(row[:,None]*H+h)*128+dim[None],out/tl.maximum(od,1e-30)[:,None],row[:,None]<N)
    if TRACE:
        tl.store(STATE+(h*N+row[:,None])*32+rr[None],state,row[:,None]<N)
        tl.store(LMOUT+h*N+row,previous,row<N)
    if LISTS:tl.store(COUNT+h,count)
    tl.store(INVALID+h,bad_unit)


@tr.jit(do_not_specialize=['NK','KS0','VS0'])
def _invalid_fallback(Q,K,V,BAD,OUT,KEEP,N:tl.constexpr,NK,H:tl.constexpr,HK:tl.constexpr,
                      QS0:tl.constexpr,QS1:tl.constexpr,KS0,KS1:tl.constexpr,VS0,VS1:tl.constexpr,
                      SCALE:tl.constexpr,TILE_BAD:tl.constexpr,B:tl.constexpr):
    h=tl.program_id(0);jt=tl.cdiv(NK,64);j=tl.arange(0,B)
    if TILE_BAD:bad=tl.sum(tl.load(BAD+h*jt+j,j<jt,False).to(tl.int32),0)>0
    else:bad=tl.load(BAD+h)
    if bad:
        row=tl.arange(0,32);d=tl.arange(0,128);kk=tl.arange(0,64)
        q=tl.load(Q+h*QS0+row[:,None]*QS1+d[None],row[:,None]<N,0.)
        acc=tl.full((32,128),0.,tl.float32);den=tl.full((32,),0.,tl.float32)
        maximum=tl.full((32,),-float('inf'),tl.float32)
        for tile in range(jt):
            key=tile*64+kk
            k=tl.load(K+(h//(H//HK))*KS0+key[None]*KS1+d[:,None],key[None]<NK,0.)
            score=tl.dot(q,k)*SCALE;score=tl.where((row[:,None]<N)&(key[None]<NK),score,-float('inf'))
            top=tl.maximum(maximum,tl.max(score,1));safe=tl.where(top > -float('inf'),top,0.)
            old=tl.exp2((maximum-safe)*1.4426950408889634);p=tl.exp2((score-safe[:,None])*1.4426950408889634)
            v=tl.load(V+(h//(H//HK))*VS0+key[:,None]*VS1+d[None],key[:,None]<NK,0.)
            acc=acc*old[:,None]+tl.dot(p.to(tl.bfloat16),v);den=den*old+tl.sum(p,1);maximum=top
            tl.store(KEEP+h*jt+tile,True)
        tl.store(OUT+(row[:,None]*H+h)*128+d[None],acc/tl.maximum(den,1e-30)[:,None],row[:,None]<N)


def stream(q,k,v,z,nu,scale,threshold,*,weight=None,warps=4,stages=1,trace=False,output=True,lists=False):
    b,h,n,d=q.shape;hk,nk=k.shape[1:3];jt=tr.cdiv(nk,64)
    if b!=1 or d!=128 or not 0<n<=32 or h%hk or k.shape!=v.shape:
        raise ValueError('LLaDA B1 Q<=32 D128 GQA required')
    if math.isnan(threshold) or threshold<0:raise ValueError('nonnegative threshold')
    if z.shape!=(1,hk,nk,32) or z.dtype!=torch.float32:raise ValueError('current Gaussian32 required')
    if weight is not None and weight.numel()!=n:raise ValueError('native causal weights')
    out=torch.empty((1,n,h,128),device=q.device,dtype=q.dtype)
    keep=torch.empty((h,jt),device=q.device,dtype=torch.bool)
    state=torch.empty((h,n,32),device=q.device) if trace else keep
    lm=torch.empty((h,n),device=q.device) if trace else keep
    risks=torch.empty((h,jt),device=q.device) if trace else keep
    count=torch.empty((h,),device=q.device,dtype=torch.int32) if lists else keep
    indices=torch.empty((h,jt),device=q.device,dtype=torch.int32) if lists else keep
    invalid=torch.empty((h,),device=q.device,dtype=torch.bool)
    _stream[(h,)](q,k,v,z,nu,weight if weight is not None else nu,out,keep,state,lm,risks,count,indices,invalid,
        n,nk,h,hk,q.stride(1),q.stride(2),k.stride(1),k.stride(2),v.stride(1),v.stride(2),
        z.stride(1),float(scale),math.log(threshold) if threshold else -math.inf,32,stages,weight is not None,
        trace,output,lists,num_warps=warps)
    if output:
        _invalid_fallback[(h,)](q,k,v,invalid,out,keep,n,nk,h,hk,*q.stride()[1:3],*k.stride()[1:3],*v.stride()[1:3],scale,False,1,num_warps=4)
    return out,keep,state,lm,risks,count,indices


@tr.jit
def _project(V,M,Z,PART,NK:tl.constexpr,VS0:tl.constexpr,VS1:tl.constexpr,BLOCK:tl.constexpr,CHUNKS:tl.constexpr):
    h,b=tl.program_id(0),tl.program_id(1);row=b*BLOCK+tl.arange(0,BLOCK);d=tl.arange(0,128);r=tl.arange(0,32)
    v=tl.load(V+h*VS0+row[:,None]*VS1+d[None],row[:,None]<NK,0.).to(tl.float32)
    m=tl.load(M+h*128*32+d[:,None]*32+r[None])
    z=tl.dot(v,m,input_precision='tf32x3')
    tl.store(Z+(h*NK+row[:,None])*32+r[None],z,row[:,None]<NK)
    norm=tl.sum(v*v,1)
    tl.store(PART+h*CHUNKS+b,tl.sum(norm,0))


@tr.jit
def _reference_scale(PART,NU,NK:tl.constexpr,CHUNKS:tl.constexpr,B:tl.constexpr):
    h=tl.program_id(0);r=tl.arange(0,B)
    total=tl.sum(tl.load(PART+h*CHUNKS+r,r<CHUNKS,0.),0)
    tl.store(NU+h,tl.maximum(tl.sqrt(total/NK),1e-12))


class Projection:
    def __init__(self,v):
        _,h,nk,_=v.shape;self.chunks=tr.cdiv(nk,32)
        self.z=torch.empty((1,h,nk,32),device=v.device)
        self.part=torch.empty((h,self.chunks),device=v.device);self.nu=torch.empty((h,),device=v.device)

    def __call__(self,v,matrix):
        _,h,nk,_=v.shape
        _project[(h,self.chunks)](v,matrix,self.z,self.part,nk,*v.stride()[1:3],32,self.chunks,num_warps=4)
        _reference_scale[(h,)](self.part,self.nu,nk,self.chunks,tr.next_power_of_2(self.chunks),num_warps=4)
        return self.z,self.nu


@tr.jit(do_not_specialize=['NK','START','VS0'])
def _cache_project(V,M,Z,NORM,NK,START,CAP:tl.constexpr,VS0,VS1:tl.constexpr):
    h,b=tl.program_id(0),tl.program_id(1);row=START+b*32+tl.arange(0,32);d=tl.arange(0,128);r=tl.arange(0,32)
    v=tl.load(V+h*VS0+row[:,None]*VS1+d[None],row[:,None]<NK,0.).to(tl.float32)
    m=tl.load(M+h*4096+d[:,None]*32+r[None]);z=tl.dot(v,m,input_precision='tf32x3')
    tl.store(Z+(h*CAP+row[:,None])*32+r[None],z,row[:,None]<NK)
    tl.store(NORM+h*CAP+row,tl.sum(v*v,1),row<NK)


@tr.jit(do_not_specialize=['NK'])
def _cache_norm_parts(NORM,PART,NK,CAP:tl.constexpr,CHUNKS:tl.constexpr):
    h,b=tl.program_id(0),tl.program_id(1);row=b*1024+tl.arange(0,1024)
    values=tl.load(NORM+h*CAP+row,row<NK,0.)
    tl.store(PART+h*CHUNKS+b,tl.sum(values,0))


@tr.jit(do_not_specialize=['NK','START','VS0'])
def _cache_norm_write(V,NORM,NK,START,CAP:tl.constexpr,VS0,VS1:tl.constexpr):
    h,b=tl.program_id(0),tl.program_id(1);row=START+b*32+tl.arange(0,32);d=tl.arange(0,128)
    v=tl.load(V+h*VS0+row[:,None]*VS1+d[None],row[:,None]<NK,0.).to(tl.float32)
    tl.store(NORM+h*CAP+row,tl.sum(v*v,1),row<NK)


@tr.jit(do_not_specialize=['NK'])
def _cache_norm_finish(PART,NU,NK,CHUNKS:tl.constexpr,B:tl.constexpr):
    h=tl.program_id(0);b=tl.arange(0,B)
    norm=tl.sum(tl.load(PART+h*CHUNKS+b,b<CHUNKS,0.),0)
    tl.store(NU+h,tl.maximum(tl.sqrt(norm/NK),1e-12))


class PrefixProjection:
    """Reuse only the causally committed prefix; always refresh the active V.

    `committed` is the start of the active canvas, never its end. A later canvas
    recomputes the previous active block from its final committed V before
    extending the prefix. Structural edits inside the active block cannot make
    a cached value stale. Reset this object at every request boundary.
    """
    def __init__(self,v,capacity=131072,*,fused_projection=False):
        _,h,n,_=v.shape
        if n>capacity:raise ValueError('prefix capacity')
        self.capacity=capacity;self.committed=0;self.chunks=tr.cdiv(capacity,1024)
        self.fused_projection=fused_projection
        self.z=torch.empty((1,h,capacity,32),device=v.device)
        self.norm=torch.empty((h,capacity),device=v.device);self.part=torch.empty((h,self.chunks),device=v.device)
        self.nu=torch.empty((h,),device=v.device)

    def reset(self):self.committed=0

    def __call__(self,v,matrix,canvas_start):
        _,h,nk,_=v.shape
        if not self.committed<=canvas_start<nk<=self.capacity:raise ValueError('committed prefix/canvas identity')
        start=self.committed
        if self.fused_projection:
            _cache_project[(h,tr.cdiv(nk-start,32))](v,matrix,self.z,self.norm,nk,start,self.capacity,*v.stride()[1:3],num_warps=4)
        else:
            # Keep the reference FP32 CUBLAS projection, including its compute
            # mode. Only values after the committed prefix are recomputed.
            torch.bmm(v[0,:,start:].float(),matrix,out=self.z[0,:,start:nk])
            _cache_norm_write[(h,tr.cdiv(nk-start,32))](v,self.norm,nk,start,self.capacity,*v.stride()[1:3],num_warps=4)
        _cache_norm_parts[(h,self.chunks)](self.norm,self.part,nk,self.capacity,self.chunks,num_warps=4)
        _cache_norm_finish[(h,)](self.part,self.nu,nk,self.chunks,tr.next_power_of_2(self.chunks),num_warps=4)
        self.committed=canvas_start
        return self.z[:,:,:nk],self.nu,h*(nk-start)
