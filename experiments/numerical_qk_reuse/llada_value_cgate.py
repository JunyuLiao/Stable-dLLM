"""C-gate observation fusion; original native weight computation is retained.

No sampler writes. History uses exactly the prior accepted/top1/probability
observations. First-call protection, resets and native begin() stay unchanged.
"""
import types
import torch
import triton as tr
import triton.language as tl
from triton.language.extra.cuda import libdevice as lib


@tr.jit
def _observe(TOP,P,ACCEPT,Q,R,U,PREVIOUS,COUNTERS,N:tl.constexpr,B:tl.constexpr,FIRST:tl.constexpr):
    row=tl.arange(0,B);live=row<N
    top=tl.load(TOP+row,live,0);p=tl.load(P+row,live,1.).to(tl.float32)
    accepted=tl.load(ACCEPT+row,live,False).to(tl.int1)
    oldq=tl.full((B,),1.,tl.float32) if FIRST else tl.load(Q+row,live,1.)
    oldr=tl.full((B,),0.,tl.float32) if FIRST else tl.load(R+row,live,0.)
    flip=tl.full((B,),False,tl.int1) if FIRST else top!=tl.load(PREVIOUS+row,live,0)
    q=.65*oldq+.35*(~accepted).to(tl.float32)
    r=tl.where(flip,0.,(oldr+1.)*accepted.to(tl.float32))
    difference=1.-p;difference=tl.where(difference!=difference,difference,tl.maximum(difference,0.))
    u=lib.sqrt_rn(difference)
    tl.store(Q+row,q,live);tl.store(R+row,r,live);tl.store(U+row,u,live);tl.store(PREVIOUS+row,top,live)
    naccepted=tl.sum((live&accepted).to(tl.int32),0);flips=tl.sum((live&flip).to(tl.int32),0)
    tl.store(COUNTERS,tl.load(COUNTERS)+naccepted)
    tl.store(COUNTERS+1,tl.load(COUNTERS+1)+N-naccepted)
    tl.store(COUNTERS+2,tl.load(COUNTERS+2)+flips)


class ObservationFusion:
    def __init__(self,gate):
        self.gate=gate;self.counters=None
        def observe(g,top,probability,accepted):
            top,probability,accepted=(x.reshape(1,-1).detach() for x in (top,probability,accepted))
            if top.shape!=probability.shape or top.shape!=accepted.shape:raise ValueError('native observation coordinates')
            first=g.q is None
            if first:
                g.q=torch.empty(top.shape,device=top.device,dtype=torch.float32);g.r=torch.empty_like(g.q);g.u=torch.empty_like(g.q)
                g.previous_top=torch.empty_like(top)
            if self.counters is None:self.counters=torch.zeros(3,device=top.device,dtype=torch.int32)
            _observe[(1,)](top,probability,accepted,g.q,g.r,g.u,g.previous_top,self.counters,top.numel(),tr.next_power_of_2(top.numel()),first,num_warps=1,enable_fp_fusion=False)
            g.audit['completed_calls']+=1
        gate.observe=types.MethodType(observe,gate)

    def reset_request(self):
        self.counters=None

    def finish_audit(self):
        if self.counters is not None:
            values=self.counters.tolist()
            for key,value in zip(('accepted','renoised','top1_flips'),values):self.gate.audit[key]=value
        return dict(self.gate.audit)


def install(harness):
    """Keep canvas/edit clear() hooks and native begin(); defer only telemetry."""
    if harness.key!='llada22' or not hasattr(harness,'cgate'):raise ValueError('native LLaDA C-gate required')
    fusion=ObservationFusion(harness.cgate);old=harness.runtime.reset
    def reset():old();fusion.reset_request()
    harness.runtime.reset=reset
    harness.source_changes['cgate_observation_fusion']={'native_begin_unchanged':True,'first_reset_weight':4.,'observation_only':True,'enable_fp_fusion':False,'telemetry':'GPU counters reduced after clean request timing'}
    return fusion
