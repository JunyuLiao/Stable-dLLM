"""Exact all-seen mass runs ahead of the conditional projected-state scan.

V2 preserve-mass is independent of admission. Compute its original FP32
recurrence once on the producer stream, distributed across row groups; the
consumer only updates the admission-dependent projected state. No QK, PZ,
mass update or full PV is repeated. This is an unpromoted scheduling variant.
"""
import importlib.util, math
from pathlib import Path
import torch
import triton as tr
import triton.language as tl
from triton.language.extra.cuda import libdevice as lib

def base():
    p=Path(__file__).with_name('llada_value_window.py');s=importlib.util.spec_from_file_location('eta_window_base',p)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

@tr.jit(do_not_specialize=['NK','KS0','ZS0','START'])
def _prepare(Q,K,Z,LM,MU,P,BAD,NORM,TILEBAD,N:tl.constexpr,NK,H:tl.constexpr,HK:tl.constexpr,
             QS0:tl.constexpr,QS1:tl.constexpr,KS0,KS1:tl.constexpr,ZS0,
             START,WINDOW:tl.constexpr,SCALE:tl.constexpr,ROWMAJOR:tl.constexpr,GROUP:tl.constexpr):
    group,t=tl.program_id(0),tl.program_id(1);jt=tl.cdiv(NK,64);step=START+t
    j=tl.where(step==0,jt-1,step-1)
    row=tl.arange(0,32*GROUP);qi=row%32;h=group*GROUP+row//32;kh=(group*GROUP)//(H//HK)
    dim=tl.arange(0,128);kk=j*64+tl.arange(0,64);rr=tl.arange(0,32)
    q=tl.load(Q+h[:,None]*QS0+qi[:,None]*QS1+dim[None],qi[:,None]<N,0.)
    k=tl.load(K+kh*KS0+kk[None]*KS1+dim[:,None],(step<jt)&(kk[None]<NK),0.)
    score=tl.dot(q,k)*SCALE;legal=(qi[:,None]<N)&(kk[None]<NK)&(step<jt)
    bad=tl.sum((legal&((score!=score)|(score==float('inf')))).to(tl.int32),1)>0
    score=tl.where(legal,score,-float('inf'));mx=tl.max(score,1);active=mx > -float('inf')
    safe=tl.where(active,mx,0.);p=lib.exp(score-safe[:,None]);den=tl.sum(p,1)
    normalized=p/tl.maximum(den,1e-30)[:,None]
    z=tl.load(Z+kh*ZS0+kk[:,None]*32+rr[None],(step<jt)&(kk[:,None]<NK),0.)
    mu=tl.dot(normalized,z,input_precision='tf32x3')
    bad|=tl.sum(((mu!=mu)|(tl.abs(mu)==float('inf'))).to(tl.int32),1)>0
    address=(h*WINDOW+t)*32+qi
    tl.store(LM+address,tl.where(active&~bad,safe+lib.log(tl.maximum(den,1e-30)),-float('inf')))
    index=qi[:,None]*32+rr[None] if ROWMAJOR else rr[None]*32+qi[:,None]
    tl.store(MU+(h[:,None]*WINDOW+t)*1024+index,tl.where(bad[:,None],0.,mu))
    tl.store(P+address[:,None]*64+tl.arange(0,64)[None],normalized)
    # No norm certificate is used here; avoid the old unused mean-norm pass.
    tl.store(BAD+address,bad)
    head=group*GROUP+tl.arange(0,GROUP)
    tl.store(TILEBAD+head*jt+j,tl.sum(bad.reshape((GROUP,32)).to(tl.int32),1)>0,step<jt)

@tr.jit(do_not_specialize=['NK','START'])
def _mass(LM,ETA,PREVIOUS,N:tl.constexpr,NK,START,WINDOW:tl.constexpr,ROWS:tl.constexpr):
    h,b=tl.program_id(0),tl.program_id(1);row=b*ROWS+tl.arange(0,ROWS);jt=tl.cdiv(NK,64)
    previous=tl.full((ROWS,),-float('inf'),tl.float32) if START==0 else tl.load(PREVIOUS+h*32+row)
    for t in range(tl.minimum(WINDOW,jt-START)):
        lm=tl.load(LM+(h*WINDOW+t)*32+row);mx=tl.maximum(previous,lm);safe=tl.where(mx > -float('inf'),mx,0.)
        combined=tl.where(mx > -float('inf'),safe+lib.log(1.+lib.exp(-tl.abs(previous-lm))),-float('inf'))
        eta=tl.where(lm > -float('inf'),lib.exp(lm-tl.where(combined > -float('inf'),combined,0.)),0.)
        tl.store(ETA+(h*WINDOW+t)*32+row,eta);previous=combined
    tl.store(PREVIOUS+h*32+row,previous)

@tr.jit(do_not_specialize=['NK','START'])
def _admit(MU,LM,ETA,NU,W,BAD,STATE,SUPPORT,KEEP,N:tl.constexpr,NK,H:tl.constexpr,HK:tl.constexpr,START,WINDOW:tl.constexpr,LOG_TAU,WEIGHTED:tl.constexpr,ROWMAJOR:tl.constexpr=True):
    h=tl.program_id(0);jt=tl.cdiv(NK,64);row=tl.arange(0,32);rank=tl.arange(0,32)
    if START==0:
        state=tl.full((32,32),0.,tl.float32);support=tl.full((32,),False,tl.int1)
    else:
        state=tl.load(STATE+(h*32+row[:,None])*32+rank[None]);support=tl.load(SUPPORT+h*32+row)
    nu=tl.maximum(tl.load(NU+h//(H//HK)),1e-12)
    weight=tl.load(W+row,row<N,1.) if WEIGHTED else tl.full((32,),1.,tl.float32)
    for t in tl.range(tl.minimum(WINDOW,jt-START),num_stages=1):
        step=START+t;j=tl.where(step==0,jt-1,step-1);address=(h*WINDOW+t)*32+row
        eta=tl.load(ETA+address);active=tl.load(LM+address)>-float('inf')
        index=row[:,None]*32+rank[None] if ROWMAJOR else rank[None]*32+row[:,None]
        mu=tl.load(MU+(h*WINDOW+t)*1024+index);delta=mu-state
        rho=eta*tl.sqrt(tl.sum(delta*delta,1))/nu
        risk=lib.log(tl.max(tl.where(active,rho*weight,0.),0))
        first=tl.sum((active&~support).to(tl.int32),0)>0;bad=tl.sum(tl.load(BAD+address).to(tl.int32),0)>0
        take=(tl.sum(active.to(tl.int32),0)>0)&((step==0)|first|bad|(risk>=LOG_TAU))
        tl.store(KEEP+h*jt+j,take)
        if take:state=(1-eta[:,None])*state+eta[:,None]*mu
        support|=active&take
    tl.store(STATE+(h*32+row[:,None])*32+rank[None],state);tl.store(SUPPORT+h*32+row,support)

class Window:
    def __init__(self,q,k,window=256,splits=4,mass_rows=4,admit_warps=2,row_major=True,packed_q=True):
        self.m=base();self.w=self.m.Window(q,k,window=window,splits=splits,overlap=True)
        self.mass_rows=mass_rows;self.admit_warps=admit_warps;self.row_major=row_major
        self.groups=q.shape[1]//k.shape[1] if packed_q and q.shape[2]==32 else 1
        if self.groups not in (1,2,4):raise ValueError('supported LLaDA GQA group')
        self.eta=[torch.empty_like(self.w.lm),torch.empty_like(self.w.lm)]

    def __call__(self,q,k,v,z,nu,scale,threshold,weight=None):
        w=self.w;_,h,n,_=q.shape;hk,nk=k.shape[1:3];jt=tr.cdiv(nk,64)
        if w.keep.shape!=(h,jt):w.keep=torch.empty((h,jt),device=q.device,dtype=torch.bool)
        if w.tile_bad.shape!=(h,jt):w.tile_bad=torch.empty_like(w.keep)
        def produce(start,slot):
            _prepare[(h//self.groups,min(w.window,jt-start))](q,k,z,*w.buffers[slot],w.tile_bad,n,nk,h,hk,*q.stride()[1:3],*k.stride()[1:3],z.stride(1),start,w.window,scale,self.row_major,self.groups,num_warps=8 if self.groups>1 else 4)
            _mass[(h,32//self.mass_rows)](w.buffers[slot][0],self.eta[slot],w.previous,n,nk,start,w.window,self.mass_rows,num_warps=1)
        main=torch.cuda.current_stream(q.device);w.producer.wait_stream(main)
        with torch.cuda.stream(w.producer):produce(0,0);w.ready[0].record()
        for index,start in enumerate(range(0,jt,w.window)):
            slot=index%2;main.wait_event(w.ready[slot]);lm,mu,p,bad,norm=w.buffers[slot]
            if start+w.window<jt:
                nextslot=1-slot
                with torch.cuda.stream(w.producer):
                    if index>=1:w.producer.wait_event(w.done[nextslot])
                    produce(start+w.window,nextslot);w.ready[nextslot].record()
            _admit[(h,)](mu,lm,self.eta[slot],nu,weight if weight is not None else nu,bad,w.state,w.support,w.keep,n,nk,h,hk,start,w.window,math.log(threshold) if threshold else -math.inf,weight is not None,self.row_major,num_warps=self.admit_warps)
            self.m._consume[(h,w.splits)](p,lm,v,w.keep,w.acc,w.om,w.od,n,nk,h,hk,*v.stride()[1:3],start,w.window,w.splits,num_warps=4)
            w.done[slot].record()
        main.wait_stream(w.producer)
        self.m._combine[(h,n)](w.acc,w.om,w.od,w.out,n,h,w.splits,tr.next_power_of_2(w.splits),num_warps=4)
        w.fallback_module._invalid_fallback[(h,)](q,k,v,w.tile_bad,w.out,w.keep,n,nk,h,hk,*q.stride()[1:3],*k.stride()[1:3],*v.stride()[1:3],scale,True,tr.next_power_of_2(jt),num_warps=4)
        return w.out,w.keep,w.state,w.previous
