"""New LLaDA online runtime; historical snapshots are never edited."""
import importlib.util
from pathlib import Path
import types

import torch


def module(name):
    path=Path(__file__).with_name(name+'.py')
    spec=importlib.util.spec_from_file_location('optimized_'+name,path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result


class OnlineRuntime:
    """Projection identity, native lifecycle and map reuse with deferred audits.

    Clean calls do no host mask readback and no map/list reconstruction on
    holds. Audit reductions run after the clean request timer has stopped.
    """
    def __init__(self,harness,*,capacity=131072,short_limit=1024,window=256,overlap=True):
        if harness.key!='llada22':raise ValueError('LLaDA-only numerical/runtime optimization')
        self.h=harness;self.r=harness.runtime;self.capacity=capacity
        self.short_limit=short_limit;self.window=window;self.overlap=overlap
        self.online=module('llada_value_online');self.window_module=module('llada_value_window');self.reuse=module('llada_value_reuse')
        self.projectors={};self.workspaces={};self.held={};self.maps={};self.entries=[]
        self.audit={'refresh':0,'held':0,'projected_tokens':0,'logical_projected_tokens':0,'prefix_projection_hits':0}
        reference=self.r.attention
        def attention(runtime,q,k,v,layer,scale,*,offset=0,block_size=0):
            if runtime.phase!='denoise' or runtime.arm in ('dense_native','allkept_fa4'):
                return reference(q,k,v,layer,scale,offset=offset,block_size=block_size)
            return self.attention(q,k,v,layer,scale,offset)
        self.r.attention=types.MethodType(attention,self.r)
        reset,block,invalidate=self.r.reset,self.r.block,self.r.invalidate
        def request_reset():
            reset();self.maps.clear();self.entries.clear()
            for p in self.projectors.values():p.reset()
            self.audit={key:0 for key in self.audit}
        def canvas(*args):block(*args);self.maps.clear()
        def edited():invalidate();self.maps.clear()
        self.r.reset,self.r.block,self.r.invalidate=request_reset,canvas,edited

    def attention(self,q,k,v,layer,scale,offset):
        _,heads,n,d=q.shape;hk,nk=k.shape[1:3];jt=(nk+63)//64
        if not n<=32 or d!=128 or nk-n!=offset:raise ValueError('unexpected LLaDA active-canvas geometry')
        self.r.counts['eligible_tiles']+=heads*jt
        key=layer,n,nk
        refresh=key not in self.maps or (self.r.call_in_block-1)%4==0
        if refresh:
            self.audit['refresh']+=1;self.r.counts['selection_layer_calls']+=1
            weighted=hasattr(self.h,'cgate')
            counter='cgate_current_tile_selection_layer_calls' if weighted else 'current_tile_init_selection_layer_calls'
            self.r.counts[counter]+=1
            matrix_key=layer,hk,d,str(v.device)
            if matrix_key not in self.r.matrices:
                g=torch.Generator(device='cpu').manual_seed(1729+layer)
                self.r.matrices[matrix_key]=(torch.randn((hk,d,32),generator=g)/32**.5).to(v.device)
            if layer not in self.projectors:self.projectors[layer]=self.online.PrefixProjection(v,self.capacity)
            projector=self.projectors[layer]
            if projector.committed:self.audit['prefix_projection_hits']+=1
            z,nu,projected=projector(v,self.r.matrices[matrix_key],self.r.block_start)
            self.audit['projected_tokens']+=projected;self.audit['logical_projected_tokens']+=hk*nk
            self.r.counts['projected_value_tokens']+=projected
            self.r.counts['logical_projected_value_tokens']+=hk*nk
            self.r.counts['discovery_qk_pairs']+=heads*n*nk
            weight=self.h.cgate.weights if weighted else None
            if nk<=self.short_limit:
                out,keep,*_=self.online.stream(q,k,v,z,nu,scale,self.r.threshold,weight=weight)
            else:
                geometry=n,min(self.window,1<<(jt-1).bit_length())
                if geometry not in self.workspaces:
                    self.workspaces[geometry]=self.window_module.Window(q,k,window=self.window,splits=4,fast_scan=False,overlap=self.overlap)
                workspace=self.workspaces[geometry]
                workspace.keep=torch.empty((heads,jt),device=q.device,dtype=torch.bool)
                out,keep,*_=workspace(q,k,v,z,nu,scale,self.r.threshold,weight)
            entry={'keep':keep,'calls':0,'n':n,'nk':nk,'layer':layer}
            entry['lists']=self.reuse.compact(keep)
            self.entries.append(entry);self.maps[key]=entry
        else:
            self.audit['held']+=1;self.r.counts['held_layer_calls']+=1
            entry=self.maps[key];splits=1 if jt<4 else 4 if jt<8 else 8 if jt<32 else 16
            geometry=n,splits
            if geometry not in self.held:self.held[geometry]=self.reuse.Held(q,splits)
            out=self.held[geometry](q,k,v,entry['keep'],scale,lists=entry['lists'])
        self.maps[key]['calls']+=1
        return out

    def finish_audit(self):
        """Call after synchronization and stopping clean wall/CUDA timers."""
        if self.entries:
            counts=torch.stack([entry['keep'].sum()*entry['calls'] for entry in self.entries])
            self.r.counts['kept_tiles']=int(counts.sum().item())
        return dict(self.audit)
