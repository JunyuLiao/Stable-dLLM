"""Unpromoted SM90 FA4 held-mask split by disjoint virtual KV batches.

Uses the installed FlashAttention-4 implementation, with its original source
fingerprint. The owned private launcher requests one FP32 partial per virtual
batch and exposes it before combine; no shared library or peer file is edited.
SM90's ordinary sparse helpers do not consume split_idx, so simply setting
num_splits>1 would repeat each full sparse list and is deliberately avoided.
"""
import ast,hashlib,inspect,json,math,sys,types
from pathlib import Path
import torch
import triton as tr
import triton.language as tl

def launcher(fa4,directory):
    fa4.load();original=sys.modules[fa4._FWD.__module__]
    source=inspect.getsource(original._flash_attn_fwd)
    assert source.count('is_split_kv = num_splits > 1')==1
    start=source.index('    if is_split_kv:\n        _flash_attn_fwd_combine(')
    end=source.index('    if reuse_scheduler_metadata and tile_count_semaphore is not None:',start)
    edited=source[:start]+'    if is_split_kv:\n        return out_partial[0], lse_partial[0], None, None\n'+source[end:]
    edited=edited.replace('is_split_kv = num_splits > 1','is_split_kv = True  # one FP32 partial, no internal split replication')
    identity=hashlib.sha256(edited.encode()).hexdigest();root=Path(directory)/identity[:16];root.mkdir(parents=True,exist_ok=True)
    path=root/'owned_fwd.py'
    if path.exists():assert path.read_text()==edited
    else:path.write_text(edited)
    name='owned_llada_fa4_'+identity[:16];m=types.ModuleType(name)
    m.__dict__.update(original.__dict__);m.__dict__.update(__name__=name,__file__=str(path));sys.modules[name]=m
    exec(compile(edited,str(path),'exec'),m.__dict__)
    fwd=m._flash_attn_fwd;fwd.compile_cache={}
    receipt=json.dumps({'source_module':original.__name__,'source_sha256':hashlib.sha256(source.encode()).hexdigest(),'owned_source_sha256':identity,'changes':['force native FP32 partial path with num_splits1','return FP32 partial and LSE before native combine'],'shared_source_modified':False,'partition':'disjoint virtual batches of the original KV sequence; every kept tile belongs to one batch'},indent=2)+'\n'
    if (root/'receipt.json').exists():assert (root/'receipt.json').read_text()==receipt
    else:(root/'receipt.json').write_text(receipt)
    return fwd

@tr.jit
def _combine(O,LSE,OUT,N:tl.constexpr,H:tl.constexpr,S:tl.constexpr,B:tl.constexpr):
    h,row=tl.program_id(0),tl.program_id(1);s=tl.arange(0,B);d=tl.arange(0,128)
    lse=tl.load(LSE+(s*H+h)*N+row,s<S,-float('inf'));maximum=tl.max(lse,0)
    weight=tl.exp2((lse-maximum)*1.4426950408889634)
    output=tl.load(O+((s[:,None]*N+row)*H+h)*128+d[None],(s[:,None]<S)&(weight[:,None]>0),0.)
    den=tl.sum(weight,0);value=tl.sum(output*weight[:,None],0)/tl.maximum(den,1e-30)
    tl.store(OUT+(row*H+h)*128+d,value)

class Held:
    def __init__(self,q,k,keep,fa4,directory,splits=16):
        _,h,n,d=q.shape;nk=k.shape[2];jt=tr.cdiv(nk,64)
        if d!=128 or n>32:raise ValueError('LLaDA Q32 D128 only')
        self.splits=min(splits,jt);s=self.splits;self.chunk=tr.cdiv(jt,s)
        padded=torch.nn.functional.pad(keep,(0,s*self.chunk-jt),value=False)
        mask=padded.reshape(h,s,self.chunk).permute(1,0,2)[:,:,None].contiguous()
        self.lists=fa4.block_sparse_tensors(mask)
        # Batch boundaries align with KV64; the final variable-length batch
        # ends at the actual key count. No KV padding, copies or duplication.
        self.cu=torch.tensor([min(i*self.chunk*64,nk) for i in range(s+1)],device=q.device,dtype=torch.int32)
        self.q=torch.empty(s,n,h,d,device=q.device,dtype=q.dtype)
        self.out=torch.empty(1,n,h,d,device=q.device,dtype=q.dtype)
        self.fwd=launcher(fa4,directory);self.n=n;self.h=h

    def __call__(self,q,k,v,scale):
        self.q.copy_(q.transpose(1,2).expand_as(self.q))
        out,lse,*_=self.fwd(self.q,k[0].transpose(0,1),v[0].transpose(0,1),cu_seqlens_k=self.cu,max_seqlen_k=self.chunk*64,
            softmax_scale=scale,causal=False,tile_mn=(128,64),num_splits=1,pack_gqa=False,block_sparse_tensors=self.lists,return_lse=True,_arch=90)
        _combine[(self.h,self.n)](out,lse,self.out,self.n,self.h,self.splits,tr.next_power_of_2(self.splits),num_warps=4)
        return self.out
