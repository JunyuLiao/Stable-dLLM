"""Opt-in schedule: qualified online refresh, FA4 held splits, fused C-gate.

Retains the exact log-mass selector and reference projection. This wrapper
changes held execution and observer scheduling only. New consumer/all-kept
and native output/count checks are required; it is not a historical arm.
"""
import importlib.util
from pathlib import Path
import torch

def module(name):
    path=Path(__file__).with_name(name+'.py');s=importlib.util.spec_from_file_location('fast_'+name,path)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

_base=module('llada_value_runtime')

class OnlineRuntime(_base.OnlineRuntime):
    def __init__(self,harness,directory,fa4,*,pool=None):
        super().__init__(harness)
        self.fa4=fa4;self.directory=Path(directory);self.pool=pool
        self.split=module('llada_value_fa4_split');original=self.split.launcher;cache={}
        def cached_launcher(fa4,directory):
            key=id(fa4),str(directory)
            if key not in cache:cache[key]=original(fa4,directory)
            return cache[key]
        self.split.launcher=cached_launcher
        self.gate=module('llada_value_cgate').install(harness) if hasattr(harness,'cgate') else None

    def attention(self,q,k,v,layer,scale,offset):
        _,h,n,_=q.shape;nk=k.shape[2];key=layer,n,nk
        refresh=key not in self.maps or (self.r.call_in_block-1)%4==0
        if refresh:
            out=super().attention(q,k,v,layer,scale,offset)
            if nk>=8192:
                self.maps[key]['fa4_split']=self.split.Held(q,k,self.maps[key]['keep'],self.fa4,self.directory,splits=16)
            return out
        entry=self.maps[key]
        if 'fa4_split' not in entry:return super().attention(q,k,v,layer,scale,offset)
        self.r.counts['eligible_tiles']+=h*((nk+63)//64)
        self.r.counts['held_layer_calls']+=1;self.audit['held']+=1;entry['calls']+=1
        self.r.counts['fa4_split_held_layer_calls']+=1
        return entry['fa4_split'](q,k,v,scale)

    def finish_audit(self):
        result=super().finish_audit()
        if self.gate:result['cgate']=self.gate.finish_audit()
        if self.pool:result['kv_pool']=dict(self.pool.audit)
        return result
