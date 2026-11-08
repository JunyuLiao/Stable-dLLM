"""One lane per query: register-local rank reduction and warp-only admission."""
import importlib.util
from pathlib import Path
import triton.experimental.gluon as g
import triton.experimental.gluon.language as l
from triton.language.extra.cuda import libdevice as lib

@g.jit(do_not_specialize=['NK','START'])
def _admit(MU,LM,ETA,NU,W,BAD,STATE,SUPPORT,KEEP,N:l.constexpr,NK,H:l.constexpr,HK:l.constexpr,START,WINDOW:l.constexpr,LOG_TAU,WEIGHTED:l.constexpr,ROWMAJOR:l.constexpr=False):
    h=l.program_id(0);jt=l.cdiv(NK,64)
    layout:l.constexpr=l.BlockedLayout([1,1],[1,32],[1,1],[1,0])
    row=l.arange(0,32,layout=l.SliceLayout(0,layout));rank=l.arange(0,32,layout=l.SliceLayout(1,layout))
    if START==0:
        state=l.full((32,32),0.,l.float32,layout);support=l.full((32,),False,l.int1,l.SliceLayout(0,layout))
    else:
        state=l.load(STATE+(h*32+row[None])*32+rank[:,None]);support=l.load(SUPPORT+h*32+row)
    nu=l.maximum(l.load(NU+h//(H//HK)),1e-12)
    weight=l.load(W+row,row<N,1.) if WEIGHTED else l.full((32,),1.,l.float32,l.SliceLayout(0,layout))
    for t in range(l.minimum(WINDOW,jt-START)):
        step=START+t;j=l.where(step==0,jt-1,step-1);address=(h*WINDOW+t)*32+row
        eta=l.load(ETA+address);active=l.load(LM+address)>-float('inf')
        index=row[None]*32+rank[:,None] if ROWMAJOR else rank[:,None]*32+row[None]
        mu=l.load(MU+(h*WINDOW+t)*1024+index);delta=mu-state
        rho=eta*l.sqrt(l.sum(delta*delta,0))/nu
        risk=lib.log(l.max(l.where(active,rho*weight,0.),0))
        first=l.sum((active&~support).to(l.int32),0)>0;bad=l.sum(l.load(BAD+address).to(l.int32),0)>0
        take=(l.sum(active.to(l.int32),0)>0)&((step==0)|first|bad|(risk>=LOG_TAU))
        l.store(KEEP+h*jt+j,take)
        if take:state=(1-eta[None])*state+eta[None]*mu
        support|=active&take
    l.store(STATE+(h*32+row[None])*32+rank[:,None],state);l.store(SUPPORT+h*32+row,support)

class Dispatch:
    def __getitem__(self,grid):
        def call(*args,**kwargs):
            kwargs['num_warps']=1
            return _admit[grid](*args,**kwargs)
        return call

def window(q,k,window=256,*,mass_prefetch=None,**kwargs):
    p=Path(__file__).with_name('llada_value_eta.py');s=importlib.util.spec_from_file_location('warp_admit_eta',p)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);m._admit=Dispatch()
    kwargs['row_major']=False
    return m.Window(q,k,window=window,**kwargs)
