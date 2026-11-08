"""Opt-in method study adapter using the unchanged pinned FA4 consumer."""
from collections import Counter, defaultdict
import math
import types
import torch


ARMS=('dense_flash','allkept_fa4','v2_cti','blasst_cti','cgate_v2_cti',
      'v2_cti_length','v2_cti_retained','blasst_cti_value','cgate_v2_cti_early2')
LENGTH_EDGES=(256,512,1024,2048,4096,8192,16384)


def install(h,attention,cti,selectors,followup,blasst,refine,arm):
    if arm not in ARMS:raise ValueError(arm)
    gate=None
    if 'cgate' in arm:
        gate,_=followup.install_cgate(h,attention,selectors)
    else:
        h.install()
    rt=h.runtime
    rt.arm='dense_native' if arm=='dense_flash' else 'allkept_fa4' if arm=='allkept_fa4' else 'value_v2_gaussian32_reuse_r4'
    original=rt.attention
    adapter=Adapter(h,attention,cti,selectors,blasst,refine,arm,gate,original)
    return adapter


class Adapter:
    def __init__(self,h,attention,cti,selectors,blasst,refine,arm,gate,original):
        self.h,self.rt,self.attention=h,h.runtime,attention
        self.cti,self.selectors,self.blasst,self.refine=cti,selectors,blasst,refine
        self.arm,self.gate,self.original=arm,gate,original
        self.parameter=0.;self.entries=[];self.maps={};self.age=0;self.snapshots=None
        self.current=None;self.canvas_calls=[];self.extra=Counter()
        r=self.rt;reset,block,invalidate,begin=r.reset,r.block,r.invalidate,r.begin_forward
        def reset_request():
            reset();self.entries.clear();self.maps.clear();self.age=0;self.canvas_calls.clear();self.extra.clear()
        def canvas(start,end):
            if r.call_in_block:self.canvas_calls.append(r.call_in_block)
            block(start,end);self.maps.clear();self.age=0
        def edited():
            invalidate();self.maps.clear();self.age=0
        def forward():
            begin();self.age+=1
        def routed(runtime,q,k,v,layer,scale,**kwargs):
            return self.route(q,k,v,layer,scale,**kwargs)
        r.reset,r.block,r.invalidate,r.begin_forward=reset_request,canvas,edited,forward
        r.attention=types.MethodType(routed,r)

    def route(self,q,k,v,layer,scale,**kwargs):
        r=self.rt
        if r.phase!='denoise':return self.original(q,k,v,layer,scale,**kwargs)
        nq,nk,heads=q.shape[2],k.shape[2],q.shape[1]
        assert nq<=32 and q.shape[-1]==128
        jt=(nk+63)//64;key=(layer,nq,nk)
        phase='first' if self.age==1 else 'history'
        sparse=self.arm not in ('dense_flash','allkept_fa4')
        refresh=self.refine.needs_refresh(r.call_in_block,self.age,key not in self.maps,self.arm=='cgate_v2_cti_early2')
        if not sparse:
            out=self.original(q,k,v,layer,scale,**kwargs)
            # Dense allocation records use the same eligible denominator.
            self.extra['dense_layer_calls']+=1
            if self.snapshots:self.snapshots(self,q,k,v,layer,scale,None,True,out)
            return out
        r.counts['eligible_tiles']+=heads*jt
        if refresh:
            r.counts['selection_layer_calls']+=1
            if self.arm=='cgate_v2_cti_early2' and self.age==2 and (r.call_in_block-1)%4:
                r.counts['extra_history_selection_layer_calls']+=1
            mandatory=torch.zeros((heads,jt),device=q.device,dtype=torch.bool);mandatory[:,-1]=True
            maximum=None;stats=None;weight=None
            if self.arm.startswith('blasst'):
                maximum=self.blasst.block_maxima(q,k,scale)
                log_lambda=self.parameter-math.log(nk)
            if self.arm!='blasst_cti':
                z,nu=r.project(v,layer)
                stats=self.attention.statistics_cuda(q,k,z,nu,scale,jt)
                if self.gate is not None:
                    weight=torch.ones_like(stats.nu);weight[:,:nq]=self.gate.weights
            if self.arm=='blasst_cti':
                keep=self.selectors.blasst_cti_select(maximum,log_lambda,mandatory)
            elif self.arm=='blasst_cti_value':
                keep=self.refine.hybrid_cuda(stats,maximum,log_lambda,mandatory)[0]
                r.counts['additional_maximum_discovery_qk_pairs']+=heads*nq*nk
            elif self.arm=='v2_cti_retained':
                keep=self.refine.retained_cuda(stats,self.parameter,mandatory)[0]
            elif self.gate is not None:
                keep=self.selectors.current_tile_cgate_cuda(stats,self.parameter,mandatory,torch.zeros_like(mandatory),weight)[0]
            else:
                tau=self.refine.length_threshold(self.parameter,nk) if self.arm=='v2_cti_length' else self.parameter
                keep=self.cti.current_tile_cuda(stats,tau,True,mandatory,torch.zeros_like(mandatory),0.)[0]
            r.counts['discovery_qk_pairs']+=heads*nq*nk
            torch._assert_async(keep[:,-1].all(),'mandatory current tile missing')
            entry=dict(keep=keep,layer=layer,nk=nk,nq=nq,first_calls=0,history_calls=0,held_calls=0,
                       lists=self.attention.v27_fa4.block_sparse_tensors(keep.reshape(1,heads,1,jt)))
            if weight is not None:
                # A small per-refresh summary; reduced after generation.
                entry['weights']=torch.stack((weight[:,:nq].min(),weight[:,:nq].max(),weight[:,:nq].mean()))
            self.maps[key]=entry;self.entries.append(entry)
        else:
            r.counts['held_layer_calls']+=1;phase='held'
        entry=self.maps[key];entry[phase+'_calls']+=1
        out=self.attention.v27_fa4.sparse_lists(q,k,v,entry['lists'],scale)
        if self.snapshots:self.snapshots(self,q,k,v,layer,scale,entry['keep'],refresh,out)
        return out

    def finish(self):
        r=self.rt;allocation=defaultdict(lambda:dict(eligible=0,kept=0,calls=0))
        total=0;weights=[]
        # Each mask is copied once only after generation; held calls share it.
        for e in self.entries:
            counts=e['keep'].sum(-1).tolist();jt=e['keep'].shape[1]
            position=[int(e['keep'][:,a*jt//3:(a+1)*jt//3].sum()) for a in range(3)]
            length=next((f'lt{x}' for x in LENGTH_EDGES if e['nk']<x),'ge16384')
            for phase in ('first','history','held'):
                calls=e[phase+'_calls']
                if not calls:continue
                total+=sum(counts)*calls
                for head,kept in enumerate(counts):
                    for label in (f'length/{length}',f'phase/{phase}',f'layer/{e["layer"]:02}',f'head/{head:02}'):
                        a=allocation[label];a['eligible']+=jt*calls;a['kept']+=kept*calls;a['calls']+=calls
                for third in range(3):
                    label=f'position/{third}';a=allocation[label]
                    a['eligible']+=((third+1)*jt//3-third*jt//3)*len(counts)*calls
                    a['kept']+=position[third]*calls;a['calls']+=calls
            if 'weights' in e:weights.append(e['weights'])
        if self.entries:r.counts['kept_tiles']=total
        canvases=[*self.canvas_calls,r.call_in_block]
        assert sum(canvases)==r.counts['denoising_forwards']
        assert len(canvases)==r.counts['canvases']
        result={'allocation':dict(allocation),'native_safety_cap_canvases':sum(c>=1000 for c in canvases),
                'canvas_call_histogram':dict(Counter(map(str,canvases)))}
        if self.gate is not None:result['cgate_audit']=dict(self.gate.audit)
        if weights:
            w=torch.stack(weights).cpu()
            result['cgate_weight_summary']={'selection_layers':len(weights),'min':float(w[:,0].min()),
                'max':float(w[:,1].max()),'mean_of_selection_means':float(w[:,2].mean()),
                'uniform_four_selection_layers':int(((w[:,0]==4)&(w[:,1]==4)).sum())}
        return result
