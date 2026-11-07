"""Exact recurrence launch/layout sweep; no generation or threshold tuning."""
import argparse, json, math, os, statistics, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.llada_value_native import local, write, sha
def run(root):
    root.mkdir(parents=True,exist_ok=False);(root/'private').mkdir();os.environ['TRITON_CACHE_DIR']=str(root/'private/cache')
    import torch
    torch.set_num_threads(4);torch.manual_seed(20261107)
    m=local('llada_value_window');source=Path(m.__file__)
    write(root/'protocol.json',{'source_sha256':sha(source),'keys':32768,'queries':32,'scope':'synthetic exact scan only; public launch parameters, fixed threshold'})
    q=torch.randn(1,16,32,128,device='cuda',dtype=torch.bfloat16);k=torch.randn(1,4,32768,128,device='cuda',dtype=q.dtype)
    z=torch.randn(1,4,32768,32,device='cuda');nu=torch.ones(4,device='cuda');w=torch.linspace(1,4,32,device='cuda');records=[]
    for window in (64,512):
        a=m.Window(q,k,window=window);m._prepare[(16,window)](q,k,z,a.lm,a.mu,a.p,a.bad,a.norm,a.tile_bad,32,32768,16,4,*q.stride()[1:3],*k.stride()[1:3],z.stride(1),0,window,128**-.5,num_warps=4)
        expected=None
        for pipe in (1,2,3):
            for warps in (1,2,4,8):
                def call():
                    m._scan[(16,)](a.lm,a.mu,nu,w,a.bad,a.state,a.previous,a.support,a.keep,32,32768,16,4,0,window,math.log(.002),True,PIPE=pipe,num_warps=warps)
                call();torch.cuda.synchronize();mask=a.keep[:,:window-1].clone()
                if expected is None:expected=mask
                diff=int((mask!=expected).sum());assert diff==0
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):call()
                for _ in range(3):g.replay()
                times=[]
                for _ in range(3):
                    b,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);b.record()
                    for repeat in range(20):g.replay()
                    e.record();e.synchronize();times.append(b.elapsed_time(e)*1000/20)
                r={'window':window,'pipe':pipe,'warps':warps,'scan_us':statistics.median(times),'mask_mismatches':diff};records.append(r);print(json.dumps(r),flush=True)
                with (root/'records.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
    assert sha(source)==json.load(open(root/'protocol.json'))['source_sha256']
    write(root/'receipt.json',{'status':'pass','records':records})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
