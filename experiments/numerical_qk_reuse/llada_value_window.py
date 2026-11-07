"""Bounded look-ahead V2-CTI: each QK evaluated once, conditional retained PV.

Independent QK/PZ tiles execute in parallel inside a fixed-size window. The
ordered admission kernel consumes only the current tile's summary and prior
state. No future summary changes a decision; no full-PV runs before admission.
"""
import math
import torch
import triton as tr
import triton.language as tl
import triton.experimental.gluon as gluon
import triton.experimental.gluon.language as gl
from triton.language.extra.cuda import libdevice as lib


@tr.jit(do_not_specialize=['NK','KS0','ZS0','START'])
def _prepare(Q,K,Z,LM,MU,P,BAD,NORM,TILEBAD,N:tl.constexpr,NK,H:tl.constexpr,HK:tl.constexpr,
             QS0:tl.constexpr,QS1:tl.constexpr,KS0,KS1:tl.constexpr,ZS0,
             START,WINDOW:tl.constexpr,SCALE:tl.constexpr):
    h,t=tl.program_id(0),tl.program_id(1);jt=tl.cdiv(NK,64);step=START+t
    j=tl.where(step==0,jt-1,step-1)
    row=tl.arange(0,32);dim=tl.arange(0,128);kk=j*64+tl.arange(0,64);rr=tl.arange(0,32)
    q=tl.load(Q+h*QS0+row[:,None]*QS1+dim[None],row[:,None]<N,0.)
    k=tl.load(K+(h//(H//HK))*KS0+kk[None]*KS1+dim[:,None],(step<jt)&(kk[None]<NK),0.)
    score=tl.dot(q,k)*SCALE;legal=(row[:,None]<N)&(kk[None]<NK)&(step<jt)
    bad=tl.sum((legal&((score!=score)|(score==float('inf')))).to(tl.int32),1)>0
    score=tl.where(legal,score,-float('inf'));mx=tl.max(score,1);active=mx > -float('inf')
    safe=tl.where(active,mx,0.);p=lib.exp(score-safe[:,None]);den=tl.sum(p,1)
    normalized=p/tl.maximum(den,1e-30)[:,None]
    z=tl.load(Z+(h//(H//HK))*ZS0+kk[:,None]*32+rr[None],(step<jt)&(kk[:,None]<NK),0.)
    mu=tl.dot(normalized,z,input_precision='tf32x3')
    bad|=tl.sum(((mu!=mu)|(tl.abs(mu)==float('inf'))).to(tl.int32),1)>0
    base=(h*WINDOW+t)*32+row
    tl.store(LM+base,tl.where(active&~bad,safe+lib.log(tl.maximum(den,1e-30)),-float('inf')))
    mu_base=(h*WINDOW+t)*1024
    tl.store(MU+mu_base+rr[None]*32+row[:,None],tl.where(bad[:,None],0.,mu))
    tl.store(P+base[:,None]*64+tl.arange(0,64)[None],normalized)
    tl.store(BAD+base,bad)
    tl.store(NORM+base,tl.sqrt(tl.sum(mu*mu,1)))
    tl.store(TILEBAD+h*jt+j,tl.sum(bad.to(tl.int32),0)>0,step<jt)


@tr.jit
def _mass_pair(ma,da,mb,db):
    m=tl.maximum(ma,mb);safe=tl.where(m > -float('inf'),m,0.)
    d=da*tl.exp2((ma-safe)*1.4426950408889634)+db*tl.exp2((mb-safe)*1.4426950408889634)
    return m,d


@tr.jit(do_not_specialize=['NK','START'])
def _prefix(LM,NORM,NU,W,BAD,ETA,RMAX,RSUM,NMAX,PREVIOUS,KEEP,CAND,NUM,
            N:tl.constexpr,NK,H:tl.constexpr,HK:tl.constexpr,START,
            WINDOW:tl.constexpr,TAU,WEIGHTED:tl.constexpr):
    h=tl.program_id(0);jt=tl.cdiv(NK,64);t=tl.arange(0,WINDOW);row=tl.arange(0,32)
    base=(h*WINDOW+t[:,None])*32+row[None]
    live=(START+t[:,None]<jt)&(row[None]<N)
    lm=tl.load(LM+base);lm=tl.where(live,lm,-float('inf'))
    mass=tl.where(lm > -float('inf'),1.,0.)
    maximum,den=tl.associative_scan((lm,mass),0,_mass_pair)
    if START>0:
        pm=tl.load(RMAX+h*32+row);pd=tl.load(RSUM+h*32+row)
        top=tl.maximum(maximum,pm[None]);safe=tl.where(top > -float('inf'),top,0.)
        den=den*tl.exp2((maximum-safe)*1.4426950408889634)+pd[None]*tl.exp2((pm[None]-safe)*1.4426950408889634)
        maximum=top
    safe=tl.where(maximum > -float('inf'),maximum,0.)
    eta=tl.where(live,tl.exp2((lm-safe)*1.4426950408889634)/tl.maximum(den,1e-30),0.)
    tl.store(ETA+base,eta)
    norm=tl.load(NORM+base);norm=tl.where(live,norm,0.)
    largest=tl.associative_scan(norm,0,_maximum)
    if START>0:largest=tl.maximum(largest,tl.load(NMAX+h*32+row)[None])
    weight=tl.load(W+row,row<N,1.) if WEIGHTED else tl.full((32,),1.,tl.float32)
    nu=tl.maximum(tl.load(NU+h//(H//HK)),1e-12)
    # The selector is a convex update on takes. Its state norm cannot exceed
    # the largest seen tile mean norm. A strict, padded triangle bound can
    # certify a skip without reading the full projected vector in the scan.
    bound=eta*(norm+largest)*weight[None]*1.0001
    possible=tl.max(tl.where(live,bound,0.),1)>=TAU*nu
    possible|=tl.sum(tl.load(BAD+base).to(tl.int32),1)>0
    possible|=(START+t)==0
    possible&=START+t<jt
    index=tl.cumsum(possible.to(tl.int32),0)-1
    tl.store(CAND+h*WINDOW+index,t,possible)
    tl.store(NUM+h,tl.sum(possible.to(tl.int32),0))
    j=tl.where(START+t==0,jt-1,START+t-1)
    tl.store(KEEP+h*jt+j,False,START+t<jt)
    last=tl.minimum(WINDOW,jt-START)-1
    final_max=tl.sum(tl.where(t[:,None]==last,maximum,0.),0)
    final_den=tl.sum(tl.where(t[:,None]==last,den,0.),0)
    final_norm=tl.sum(tl.where(t[:,None]==last,largest,0.),0)
    tl.store(RMAX+h*32+row,final_max);tl.store(RSUM+h*32+row,final_den);tl.store(NMAX+h*32+row,final_norm)
    tl.store(PREVIOUS+h*32+row,final_max+lib.log(tl.maximum(final_den,1e-30)))


@tr.jit
def _maximum(a,b):return tl.maximum(a,b)


@tr.jit(do_not_specialize=['NK','START'])
def _scan_candidates(LM,MU,ETA,NU,W,BAD,STATE,SUPPORT,KEEP,CAND,NUM,
                     N:tl.constexpr,NK,H:tl.constexpr,HK:tl.constexpr,
                     START,WINDOW:tl.constexpr,TAU,WEIGHTED:tl.constexpr):
    h=tl.program_id(0);jt=tl.cdiv(NK,64);row=tl.arange(0,32);r=tl.arange(0,32)
    if START==0:
        state=tl.full((32,32),0.,tl.float32);support=tl.full((32,),False,tl.int1)
    else:
        state=tl.load(STATE+(h*32+row[:,None])*32+r[None]);support=tl.load(SUPPORT+h*32+row)
    nu=tl.maximum(tl.load(NU+h//(H//HK)),1e-12)
    weight=tl.load(W+row,row<N,1.) if WEIGHTED else tl.full((32,),1.,tl.float32)
    count=tl.load(NUM+h)
    for index in range(count):
        t=tl.load(CAND+h*WINDOW+index);base=(h*WINDOW+t)*32+row
        lm=tl.load(LM+base);active=lm > -float('inf');eta=tl.load(ETA+base)
        mu=tl.load(MU+(h*WINDOW+t)*1024+r[None]*32+row[:,None]);delta=mu-state
        risk=tl.max(tl.where(active,tl.sum(delta*delta,1)*(eta*weight)*(eta*weight),0.),0)
        first=tl.sum((active&~support).to(tl.int32),0)>0;bad=tl.sum(tl.load(BAD+base).to(tl.int32),0)>0
        take=(tl.sum(active.to(tl.int32),0)>0)&((START+t==0)|first|bad|(risk>=(TAU*nu)*(TAU*nu)))
        j=tl.where(START+t==0,jt-1,START+t-1);tl.store(KEEP+h*jt+j,take)
        state=tl.where(take,(1-eta[:,None])*state+eta[:,None]*mu,state)
        support|=active&take
    tl.store(STATE+(h*32+row[:,None])*32+r[None],state);tl.store(SUPPORT+h*32+row,support)


@tr.jit(do_not_specialize=['NK','START'])
def _scan(LM,MU,NU,W,BAD,STATE,PREVIOUS,SUPPORT,KEEP,N:tl.constexpr,NK,
          H:tl.constexpr,HK:tl.constexpr,START,WINDOW:tl.constexpr,LOG_TAU,WEIGHTED:tl.constexpr,PIPE:tl.constexpr=1):
    h=tl.program_id(0);jt=tl.cdiv(NK,64);row=tl.arange(0,32);rr=tl.arange(0,32)
    if START==0:
        state=tl.full((32,32),0.,tl.float32);previous=tl.full((32,),-float('inf'),tl.float32)
        support=tl.full((32,),False,tl.int1)
    else:
        state=tl.load(STATE+(h*32+row[:,None])*32+rr[None]);previous=tl.load(PREVIOUS+h*32+row)
        support=tl.load(SUPPORT+h*32+row)
    nu=tl.maximum(tl.load(NU+h//(H//HK)),1e-12)
    weight=tl.load(W+row,row<N,1.) if WEIGHTED else tl.full((32,),1.,tl.float32)
    for t in tl.range(tl.minimum(WINDOW,jt-START),num_stages=PIPE):
        step=START+t;j=tl.where(step==0,jt-1,step-1);base=(h*WINDOW+t)*32+row
        lm=tl.load(LM+base);active=lm > -float('inf');mx=tl.maximum(previous,lm);safe=tl.where(mx > -float('inf'),mx,0.)
        # One input of logaddexp is the maximum, hence its exponential is
        # exactly one. Keep the original FP32 add/log order (not log1p).
        combined=tl.where(mx > -float('inf'),safe+lib.log(1.+lib.exp(-tl.abs(previous-lm))),-float('inf'))
        eta=tl.where(active,lib.exp(lm-tl.where(combined > -float('inf'),combined,0.)),0.)
        mu=tl.load(MU+(h*WINDOW+t)*1024+rr[None]*32+row[:,None]);delta=mu-state
        rho=eta*tl.sqrt(tl.sum(delta*delta,1))/nu
        # log is monotone: reducing before log avoids a log for every row.
        risk=lib.log(tl.max(tl.where(active,rho*weight,0.),0))
        first=tl.sum((active&~support).to(tl.int32),0)>0;bad=tl.sum(tl.load(BAD+base).to(tl.int32),0)>0
        take=(tl.sum(active.to(tl.int32),0)>0)&((step==0)|first|bad|(risk>=LOG_TAU))
        tl.store(KEEP+h*jt+j,take)
        state=tl.where(take,(1-eta[:,None])*state+eta[:,None]*mu,state)
        previous=combined;support|=active&take
    tl.store(STATE+(h*32+row[:,None])*32+rr[None],state)
    tl.store(PREVIOUS+h*32+row,previous);tl.store(SUPPORT+h*32+row,support)


@tr.jit(do_not_specialize=['NK','START'])
def _scan_scaled(LM,MU,NU,W,BAD,STATE,PREVIOUS,SUPPORT,KEEP,RMAX,RSUM,
                 N:tl.constexpr,NK,H:tl.constexpr,HK:tl.constexpr,START,
                 WINDOW:tl.constexpr,TAU,WEIGHTED:tl.constexpr):
    h=tl.program_id(0);jt=tl.cdiv(NK,64);row=tl.arange(0,32);rr=tl.arange(0,32)
    if START==0:
        state=tl.full((32,32),0.,tl.float32);maximum=tl.full((32,),-float('inf'),tl.float32)
        denominator=tl.full((32,),0.,tl.float32);support=tl.full((32,),False,tl.int1)
    else:
        state=tl.load(STATE+(h*32+row[:,None])*32+rr[None]);maximum=tl.load(RMAX+h*32+row)
        denominator=tl.load(RSUM+h*32+row);support=tl.load(SUPPORT+h*32+row)
    nu=tl.maximum(tl.load(NU+h//(H//HK)),1e-12)
    weight=tl.load(W+row,row<N,1.) if WEIGHTED else tl.full((32,),1.,tl.float32)
    limit=(TAU*nu)*(TAU*nu)
    for t in tl.range(tl.minimum(WINDOW,jt-START),num_stages=3):
        step=START+t;j=tl.where(step==0,jt-1,step-1);base=(h*WINDOW+t)*32+row
        lm=tl.load(LM+base);active=lm > -float('inf');mx=tl.maximum(maximum,lm);safe=tl.where(mx > -float('inf'),mx,0.)
        old=tl.exp2((maximum-safe)*1.4426950408889634);mass=tl.exp2((lm-safe)*1.4426950408889634)
        denominator=denominator*old+mass
        eta=tl.where(active,mass/tl.maximum(denominator,1e-30),0.)
        mu=tl.load(MU+(h*WINDOW+t)*1024+rr[None]*32+row[:,None]);delta=mu-state
        square=tl.sum(delta*delta,1)*(eta*weight)*(eta*weight)
        risk=tl.max(tl.where(active,square,0.),0)
        first=tl.sum((active&~support).to(tl.int32),0)>0;bad=tl.sum(tl.load(BAD+base).to(tl.int32),0)>0
        take=(tl.sum(active.to(tl.int32),0)>0)&((step==0)|first|bad|(risk>=limit))
        tl.store(KEEP+h*jt+j,take)
        state=tl.where(take,(1-eta[:,None])*state+eta[:,None]*mu,state)
        maximum=mx;support|=active&take
    tl.store(STATE+(h*32+row[:,None])*32+rr[None],state)
    tl.store(RMAX+h*32+row,maximum);tl.store(RSUM+h*32+row,denominator)
    tl.store(PREVIOUS+h*32+row,maximum+lib.log(tl.maximum(denominator,1e-30)))
    tl.store(SUPPORT+h*32+row,support)


@gluon.jit(do_not_specialize=['NK','START'])
def _scan_warp(LM,MU,NU,W,BAD,STATE,PREVIOUS,SUPPORT,KEEP,RMAX,RSUM,
               N:gl.constexpr,NK,H:gl.constexpr,HK:gl.constexpr,START,
               WINDOW:gl.constexpr,TAU,WEIGHTED:gl.constexpr):
    h=gl.program_id(0);jt=gl.cdiv(NK,64)
    layout:gl.constexpr=gl.BlockedLayout([1,1],[1,32],[1,1],[1,0])
    row=gl.arange(0,32,layout=gl.SliceLayout(0,layout))
    rank=gl.arange(0,32,layout=gl.SliceLayout(1,layout))
    if START==0:
        state=gl.full((32,32),0.,gl.float32,layout)
        maximum=gl.full((32,),-float('inf'),gl.float32,gl.SliceLayout(0,layout))
        denominator=gl.full((32,),0.,gl.float32,gl.SliceLayout(0,layout))
        support=gl.full((32,),False,gl.int1,gl.SliceLayout(0,layout))
    else:
        state=gl.load(STATE+(h*32+row[None])*32+rank[:,None])
        maximum=gl.load(RMAX+h*32+row);denominator=gl.load(RSUM+h*32+row)
        support=gl.load(SUPPORT+h*32+row)
    nu=gl.maximum(gl.load(NU+h//(H//HK)),1e-12)
    weight=gl.load(W+row,row<N,1.) if WEIGHTED else gl.full((32,),1.,gl.float32,gl.SliceLayout(0,layout))
    limit=(TAU*nu)*(TAU*nu)
    for t in range(gl.minimum(WINDOW,jt-START)):
        step=START+t;j=gl.where(step==0,jt-1,step-1);base=(h*WINDOW+t)*32+row
        lm=gl.load(LM+base);active=lm > -float('inf');mx=gl.maximum(maximum,lm);safe=gl.where(mx > -float('inf'),mx,0.)
        old=gl.exp2((maximum-safe)*1.4426950408889634);mass=gl.exp2((lm-safe)*1.4426950408889634)
        denominator=denominator*old+mass
        eta=gl.where(active,mass/gl.maximum(denominator,1e-30),0.)
        mu=gl.load(MU+(h*WINDOW+t)*1024+rank[:,None]*32+row[None]);delta=mu-state
        square=gl.sum(delta*delta,0)*(eta*weight)*(eta*weight)
        risk=gl.max(gl.where(active,square,0.),0)
        first=gl.sum((active&~support).to(gl.int32),0)>0;bad=gl.sum(gl.load(BAD+base).to(gl.int32),0)>0
        take=(gl.sum(active.to(gl.int32),0)>0)&((step==0)|first|bad|(risk>=limit))
        gl.store(KEEP+h*jt+j,take)
        state=gl.where(take,(1-eta[None])*state+eta[None]*mu,state)
        maximum=mx;support|=active&take
    gl.store(STATE+(h*32+row[None])*32+rank[:,None],state)
    gl.store(RMAX+h*32+row,maximum);gl.store(RSUM+h*32+row,denominator)
    gl.store(PREVIOUS+h*32+row,maximum+gl.log2(gl.maximum(denominator,1e-30))*.6931471805599453)
    gl.store(SUPPORT+h*32+row,support)


@tr.jit(do_not_specialize=['NK','VS0','START'])
def _consume(P,LM,V,KEEP,ACC,OM,OD,N:tl.constexpr,NK,H:tl.constexpr,HK:tl.constexpr,
             VS0,VS1:tl.constexpr,START,WINDOW:tl.constexpr,SPLITS:tl.constexpr):
    h,s=tl.program_id(0),tl.program_id(1);jt=tl.cdiv(NK,64);row=tl.arange(0,32);d=tl.arange(0,128);kk=tl.arange(0,64)
    if START==0:
        out=tl.full((32,128),0.,tl.float32);maximum=tl.full((32,),-float('inf'),tl.float32);den=tl.full((32,),0.,tl.float32)
    else:
        out=tl.load(ACC+((h*SPLITS+s)*32+row[:,None])*128+d[None])
        maximum=tl.load(OM+(h*SPLITS+s)*32+row);den=tl.load(OD+(h*SPLITS+s)*32+row)
    for t in range(s,tl.minimum(WINDOW,jt-START),SPLITS):
        step=START+t;j=tl.where(step==0,jt-1,step-1)
        if tl.load(KEEP+h*jt+j):
            lm=tl.load(LM+(h*WINDOW+t)*32+row)
            newmax=tl.maximum(maximum,lm);safe=tl.where(newmax > -float('inf'),newmax,0.)
            old=lib.exp(maximum-safe);mass=lib.exp(lm-safe)
            p=tl.load(P+((h*WINDOW+t)*32+row[:,None])*64+kk[None])
            v=tl.load(V+(h//(H//HK))*VS0+(j*64+kk[:,None])*VS1+d[None],j*64+kk[:,None]<NK,0.)
            out=out*old[:,None]+tl.dot((p*mass[:,None]).to(tl.bfloat16),v)
            den=den*old+mass;maximum=newmax
    tl.store(ACC+((h*SPLITS+s)*32+row[:,None])*128+d[None],out)
    tl.store(OM+(h*SPLITS+s)*32+row,maximum);tl.store(OD+(h*SPLITS+s)*32+row,den)


@tr.jit
def _combine(ACC,OM,OD,OUT,N:tl.constexpr,H:tl.constexpr,SPLITS:tl.constexpr,BS:tl.constexpr):
    h,row=tl.program_id(0),tl.program_id(1);s=tl.arange(0,BS);d=tl.arange(0,128)
    maximum=tl.load(OM+(h*SPLITS+s)*32+row,s<SPLITS,-float('inf'));mx=tl.max(maximum,0)
    alpha=lib.exp(maximum-mx);den=tl.sum(tl.load(OD+(h*SPLITS+s)*32+row,s<SPLITS,0.)*alpha,0)
    out=tl.load(ACC+((h*SPLITS+s[:,None])*32+row)*128+d[None],s[:,None]<SPLITS,0.)
    output=tl.sum(out*alpha[:,None],0)/tl.maximum(den,1e-30)
    tl.store(OUT+(row*H+h)*128+d,output,row<N)


class Window:
    def __init__(self,q,k,*,window=64,splits=4,probability_dtype=torch.float32,fast_scan=False,scan=None,certified=False,overlap=False,scan_layout='scalar',exact_warps=2):
        _,h,n,d=q.shape;hk,nk=k.shape[1:3]
        if n>32 or d!=128 or h%hk:raise ValueError('LLaDA Q32 D128')
        self.window=min(window,tr.next_power_of_2(tr.cdiv(nk,64)));self.splits=splits;self.fast_scan=fast_scan;self.scan=scan;self.certified=certified
        self.scan_layout=scan_layout
        self.exact_warps=exact_warps
        self.keep=torch.empty((h,tr.cdiv(nk,64)),device=q.device,dtype=torch.bool)
        self.tile_bad=torch.empty_like(self.keep)
        self.lm=torch.empty((h,self.window,32),device=q.device);self.mu=torch.empty((h,self.window,32,32),device=q.device)
        self.p=torch.empty((h,self.window,32,64),device=q.device,dtype=probability_dtype)
        self.bad=torch.empty((h,self.window,32),device=q.device,dtype=torch.bool)
        self.norm=torch.empty_like(self.lm);self.eta=torch.empty_like(self.lm)
        self.nmax=torch.empty((h,32),device=q.device)
        self.candidates=torch.empty((h,self.window),device=q.device,dtype=torch.int32);self.number=torch.empty((h,),device=q.device,dtype=torch.int32)
        self.state=torch.empty((h,32,32),device=q.device);self.previous=torch.empty((h,32),device=q.device)
        self.support=torch.empty((h,32),device=q.device,dtype=torch.bool)
        self.rmax=torch.empty((h,32),device=q.device);self.rsum=torch.empty_like(self.rmax)
        self.acc=torch.empty((h,splits,32,128),device=q.device);self.om=torch.empty((h,splits,32),device=q.device);self.od=torch.empty_like(self.om)
        self.out=torch.empty((1,n,h,128),device=q.device,dtype=q.dtype)
        path=__import__('pathlib').Path(__file__).with_name('llada_value_online.py')
        spec=__import__('importlib.util',fromlist=['']).spec_from_file_location('online_fallback',path)
        self.fallback_module=__import__('importlib.util',fromlist=['']).module_from_spec(spec);spec.loader.exec_module(self.fallback_module)
        self.overlap=overlap
        if overlap:
            self.buffers=[(self.lm,self.mu,self.p,self.bad,self.norm),
                tuple(torch.empty_like(x) for x in (self.lm,self.mu,self.p,self.bad,self.norm))]
            self.producer=torch.cuda.Stream(device=q.device)
            self.ready=[torch.cuda.Event(),torch.cuda.Event()];self.done=[torch.cuda.Event(),torch.cuda.Event()]

    def __call__(self,q,k,v,z,nu,scale,threshold,weight=None):
        _,h,n,_=q.shape;hk,nk=k.shape[1:3];jt=tr.cdiv(nk,64)
        if self.keep.shape!=(h,jt):self.keep=torch.empty((h,jt),device=q.device,dtype=torch.bool)
        if self.tile_bad.shape!=(h,jt):self.tile_bad=torch.empty((h,jt),device=q.device,dtype=torch.bool)
        def prepare(start,buffer):
            _prepare[(h,min(self.window,jt-start))](q,k,z,*buffer,self.tile_bad,n,nk,h,hk,*q.stride()[1:3],*k.stride()[1:3],z.stride(1),start,self.window,scale,num_warps=4)
        starts=range(0,jt,self.window)
        if self.overlap:
            main=torch.cuda.current_stream(q.device);self.producer.wait_stream(main)
            with torch.cuda.stream(self.producer):prepare(0,self.buffers[0]);self.ready[0].record()
        for index,start in enumerate(starts):
            if self.overlap:
                slot=index%2;main.wait_event(self.ready[slot])
                self.lm,self.mu,self.p,self.bad,self.norm=self.buffers[slot]
                if start+self.window<jt:
                    nextslot=1-slot
                    with torch.cuda.stream(self.producer):
                        if index>=1:self.producer.wait_event(self.done[nextslot])
                        prepare(start+self.window,self.buffers[nextslot]);self.ready[nextslot].record()
            else:prepare(start,(self.lm,self.mu,self.p,self.bad,self.norm))
            if self.certified:
                _prefix[(h,)](self.lm,self.norm,nu,weight if weight is not None else nu,self.bad,self.eta,self.rmax,self.rsum,self.nmax,self.previous,self.keep,self.candidates,self.number,n,nk,h,hk,start,self.window,threshold,weight is not None,num_warps=4)
                _scan_candidates[(h,)](self.lm,self.mu,self.eta,nu,weight if weight is not None else nu,self.bad,self.state,self.support,self.keep,self.candidates,self.number,n,nk,h,hk,start,self.window,threshold,weight is not None,num_warps=1)
            elif self.scan is not None:
                self.scan(self,nu,weight,n,nk,h,hk,start,threshold)
            elif self.fast_scan:
                kernel=_scan_warp if self.scan_layout=='warp' else _scan_scaled
                kernel[(h,)](self.lm,self.mu,nu,weight if weight is not None else nu,self.bad,self.state,self.previous,self.support,self.keep,self.rmax,self.rsum,n,nk,h,hk,start,self.window,threshold,weight is not None,num_warps=1)
            else:
                _scan[(h,)](self.lm,self.mu,nu,weight if weight is not None else nu,self.bad,self.state,self.previous,self.support,self.keep,n,nk,h,hk,start,self.window,math.log(threshold) if threshold else -math.inf,weight is not None,num_warps=self.exact_warps)
            _consume[(h,self.splits)](self.p,self.lm,v,self.keep,self.acc,self.om,self.od,n,nk,h,hk,*v.stride()[1:3],start,self.window,self.splits,num_warps=4)
            if self.overlap:self.done[slot].record()
        if self.overlap:main.wait_stream(self.producer)
        _combine[(h,n)](self.acc,self.om,self.od,self.out,n,h,self.splits,tr.next_power_of_2(self.splits),num_warps=4)
        self.fallback_module._invalid_fallback[(h,)](q,k,v,self.tile_bad,self.out,self.keep,n,nk,h,hk,*q.stride()[1:3],*k.stride()[1:3],*v.stride()[1:3],scale,True,tr.next_power_of_2(jt),num_warps=4)
        return self.out,self.keep,self.state,self.previous
