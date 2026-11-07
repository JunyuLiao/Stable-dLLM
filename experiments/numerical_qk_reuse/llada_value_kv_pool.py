"""Unpromoted byte-exact LLaDA cache staging: no full-prefix cat per call.

This is an adapter IO optimization, shared by dense and sparse controls when
tested. It does not change attention arithmetic or native sampler decisions.
Native all-kept output/count replay is required before promotion.
"""
import hashlib,inspect,textwrap,types
import torch

class Pool:
    def __init__(self,capacity=131072):
        self.capacity=capacity;self.buffers={};self.reset_audit()
    def reset_audit(self):
        self.audit={'calls':0,'active_tokens_written':0,'avoided_prefix_tokens_per_kv':0,'prefix_resync_tokens':0}
    def __call__(self,h,layer,k,v):
        if k.shape!=v.shape or k.ndim!=4:raise ValueError('matching B/HKV/N/D values required')
        old=h.cache.get(layer);prefix=old[0].shape[2] if old else 0
        total=prefix+k.shape[2]
        if total>self.capacity:raise ValueError('KV pool capacity exceeded')
        geometry=k.shape[0],k.shape[1],k.shape[3],k.dtype,k.device
        key=layer,geometry
        if key not in self.buffers:
            self.buffers[key]=tuple(torch.empty((k.shape[0],k.shape[1],self.capacity,k.shape[3]),device=k.device,dtype=k.dtype) for _ in range(2))
        bk,bv=self.buffers[key]
        if old and (old[0].data_ptr()!=bk.data_ptr() or old[1].data_ptr()!=bv.data_ptr()):
            bk[:,:,:prefix].copy_(old[0]);bv[:,:,:prefix].copy_(old[1]);self.audit['prefix_resync_tokens']+=prefix
            h.cache[layer]=(bk[:,:,:prefix],bv[:,:,:prefix])
        bk[:,:,prefix:total].copy_(k);bv[:,:,prefix:total].copy_(v)
        result=bk[:,:,:total],bv[:,:,:total]
        if h.store_cache:h.cache[layer]=result
        self.audit['calls']+=1;self.audit['active_tokens_written']+=k.shape[2]
        self.audit['avoided_prefix_tokens_per_kv']+=prefix
        return result

def install(h,capacity=131072):
    if h.key!='llada22':raise ValueError('LLaDA adapter only')
    pool=Pool(capacity);old=h._llada_attention
    source=textwrap.dedent(inspect.getsource(old.__func__))
    needle='''    if layer in self.cache:
        old_k, old_v = self.cache[layer]
        k, v = torch.cat((old_k, k), 2), torch.cat((old_v, v), 2)
    if self.store_cache:
        self.cache[layer] = (k, v)
'''
    assert source.count(needle)==1,'unknown frozen LLaDA cache assembly'
    edited=source.replace(needle,'    k, v = _owned_kv_pool(self, layer, k, v)\n')
    namespace=dict(old.__func__.__globals__,_owned_kv_pool=pool)
    exec(compile(edited,'<owned_llada_kv_staging>','exec'),namespace)
    h._llada_attention=types.MethodType(namespace['_llada_attention'],h)
    reset=h.runtime.reset
    def request_reset():reset();pool.reset_audit()
    h.runtime.reset=request_reset
    h.source_changes['owned_llada_kv_pool']={'original_sha256':hashlib.sha256(source.encode()).hexdigest(),'staged_sha256':hashlib.sha256(edited.encode()).hexdigest(),'capacity':capacity,'only_changed':'concatenation and cache storage; same K/V bytes and logical prefix lengths','requires_matched_dense_and_allkept_native_replay':True}
    return pool
