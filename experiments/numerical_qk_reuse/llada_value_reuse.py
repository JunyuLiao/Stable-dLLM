"""Held-mask D128 attention: split KV for Q32 occupancy, no discovery/setup."""
import torch
import triton as tr
import triton.language as tl


@tr.jit(do_not_specialize=['NK','KS0','VS0'])
def _held(Q,K,V,KEEP,A,M,D,N:tl.constexpr,NK,H:tl.constexpr,HK:tl.constexpr,
          QS0:tl.constexpr,QS1:tl.constexpr,KS0,KS1:tl.constexpr,VS0,VS1:tl.constexpr,
          SCALE:tl.constexpr,SPLITS:tl.constexpr,DENSE:tl.constexpr):
    h,s=tl.program_id(0),tl.program_id(1);jt=tl.cdiv(NK,64)
    row=tl.arange(0,32);dim=tl.arange(0,128);kk=tl.arange(0,64)
    q=tl.load(Q+h*QS0+row[:,None]*QS1+dim[None],row[:,None]<N,0.)
    maximum=tl.full((32,),-float('inf'),tl.float32);den=tl.full((32,),0.,tl.float32)
    acc=tl.full((32,128),0.,tl.float32)
    chunk=tl.cdiv(jt,SPLITS)
    for j in tl.range(s*chunk,tl.minimum((s+1)*chunk,jt),num_stages=2):
        keep=True if DENSE else tl.load(KEEP+h*jt+j)
        if keep:
            key=j*64+kk
            k=tl.load(K+(h//(H//HK))*KS0+key[None]*KS1+dim[:,None],key[None]<NK,0.)
            scores=tl.dot(q,k)*SCALE
            scores=tl.where((row[:,None]<N)&(key[None]<NK),scores,-float('inf'))
            top=tl.max(scores,1);newmax=tl.maximum(maximum,top);safe=tl.where(newmax > -float('inf'),newmax,0.)
            old=tl.exp2((maximum-safe)*1.4426950408889634)
            p=tl.exp2((scores-safe[:,None])*1.4426950408889634)
            v=tl.load(V+(h//(H//HK))*VS0+key[:,None]*VS1+dim[None],key[:,None]<NK,0.)
            acc=acc*old[:,None]+tl.dot(p.to(tl.bfloat16),v)
            den=den*old+tl.sum(p,1);maximum=newmax
    tl.store(A+((h*SPLITS+s)*32+row[:,None])*128+dim[None],acc)
    tl.store(M+(h*SPLITS+s)*32+row,maximum);tl.store(D+(h*SPLITS+s)*32+row,den)


@tr.jit
def _combine(A,M,D,OUT,N:tl.constexpr,H:tl.constexpr,SPLITS:tl.constexpr,BS:tl.constexpr):
    h,row=tl.program_id(0),tl.program_id(1);s=tl.arange(0,BS);dim=tl.arange(0,128)
    mx=tl.load(M+(h*SPLITS+s)*32+row,s<SPLITS,-float('inf'));top=tl.max(mx,0)
    weight=tl.exp2((mx-top)*1.4426950408889634)
    den=tl.sum(tl.load(D+(h*SPLITS+s)*32+row,s<SPLITS,0.)*weight,0)
    out=tl.load(A+((h*SPLITS+s[:,None])*32+row)*128+dim[None],s[:,None]<SPLITS,0.)
    value=tl.sum(out*weight[:,None],0)/tl.maximum(den,1e-30)
    tl.store(OUT+(row*H+h)*128+dim,value,row<N)


class Held:
    def __init__(self,q,splits=8):
        _,h,n,d=q.shape
        if d!=128 or n>32:raise ValueError('Q<=32,D128')
        self.splits=splits
        self.a=torch.empty((h,splits,32,128),device=q.device)
        self.m=torch.empty((h,splits,32),device=q.device);self.d=torch.empty_like(self.m)
        self.out=torch.empty((1,n,h,d),device=q.device,dtype=q.dtype)

    def __call__(self,q,k,v,keep,scale,*,dense=False):
        _,h,n,_=q.shape;hk,nk=k.shape[1:3]
        _held[(h,self.splits)](q,k,v,keep,self.a,self.m,self.d,n,nk,h,hk,
            *q.stride()[1:3],*k.stride()[1:3],*v.stride()[1:3],scale,self.splits,dense,num_warps=4)
        _combine[(h,n)](self.a,self.m,self.d,self.out,n,h,self.splits,tr.next_power_of_2(self.splits),num_warps=4)
        return self.out
