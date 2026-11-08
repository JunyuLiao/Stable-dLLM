"""Exact mass recurrence with register look-ahead for its scalar summaries.

Batch loads are independent of decisions; arithmetic still consumes tile
log-masses in current-first order. No associative/reordered summation.
"""
import importlib.util
from pathlib import Path
import triton as tr
import triton.language as tl
from triton.language.extra.cuda import libdevice as lib

@tr.jit(do_not_specialize=['NK','START'])
def _mass(LM,ETA,PREVIOUS,N:tl.constexpr,NK,START,WINDOW:tl.constexpr,ROWS:tl.constexpr,PREFETCH:tl.constexpr):
    h,b=tl.program_id(0),tl.program_id(1);row=b*ROWS+tl.arange(0,ROWS);jt=tl.cdiv(NK,64)
    previous=tl.full((ROWS,),-float('inf'),tl.float32) if START==0 else tl.load(PREVIOUS+h*32+row)
    steps=tl.minimum(WINDOW,jt-START);tt=tl.arange(0,PREFETCH)
    for block in range(tl.cdiv(steps,PREFETCH)):
        tiles=block*PREFETCH+tt
        chunk=tl.load(LM+(h*WINDOW+tiles[:,None])*32+row[None],tiles[:,None]<steps,-float('inf'))
        for i in tl.static_range(PREFETCH):
            t=block*PREFETCH+i
            if t<steps:
                lm=tl.gather(chunk,tl.full((1,ROWS),i,tl.int32),0).reshape((ROWS,))
                mx=tl.maximum(previous,lm);safe=tl.where(mx > -float('inf'),mx,0.)
                combined=tl.where(mx > -float('inf'),safe+lib.log(1.+lib.exp(-tl.abs(previous-lm))),-float('inf'))
                eta=tl.where(lm > -float('inf'),lib.exp(lm-tl.where(combined > -float('inf'),combined,0.)),0.)
                tl.store(ETA+(h*WINDOW+t)*32+row,eta);previous=combined
    tl.store(PREVIOUS+h*32+row,previous)

def module():
    p=Path(__file__).with_name('llada_value_eta.py');s=importlib.util.spec_from_file_location('prefetched_mass_eta',p)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

class Dispatch:
    def __init__(self,prefetch):self.prefetch=prefetch
    def __getitem__(self,grid):
        def call(*args,**kw):return _mass[grid](*args,self.prefetch,**kw)
        return call

def window(q,k,*,prefetch=16,**kwargs):
    m=module();m._mass=Dispatch(prefetch)
    return m.Window(q,k,**kwargs)
