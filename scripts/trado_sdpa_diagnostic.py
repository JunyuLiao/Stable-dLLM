"""Bounded SDPA dispatch/identical-input diagnostic, private tensors only."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.trado_repro_diagnostic import run


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--mode',choices=['cold','he_warm','qualified'],default='cold')
    p.add_argument('--backend',choices=['auto','flash'],default='auto');p.add_argument('--calls',type=int,default=100)
    a=p.parse_args();a.root=a.root.resolve()
    import torch
    from torch.nn.attention import sdpa_kernel,SDPBackend
    import torch.nn.functional as F
    original=F.scaled_dot_product_attention;captured=[];meta=[]
    def attention(q,k,v,*args,**kwargs):
        first=not captured
        if first:
            choice=int(torch.ops.aten._fused_sdp_choice(q,k,v,*args,**kwargs))
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                out=original(q,k,v,*args,**kwargs)
            captured.append((q.detach().clone(),k.detach().clone(),v.detach().clone(),args,kwargs,out.detach().clone()))
            meta.append({'automatic_choice':choice,'operators':[x.key for x in prof.key_averages() if 'attention' in x.key or 'sdp' in x.key]})
            return out
        return original(q,k,v,*args,**kwargs)
    F.scaled_dot_product_attention=attention
    context=sdpa_kernel(SDPBackend.FLASH_ATTENTION) if a.backend=='flash' else __import__('contextlib').nullcontext()
    with context:
        run(a.root,a.mode,'dense_native',a.calls,42,True,4)
        q,k,v,args,kwargs,y=captured[0]
        repetitions=[]
        for i in range(10):
            z=original(q,k,v,*args,**kwargs)
            repetitions.append({'exact':torch.equal(z,y),'changed_values':int((z!=y).sum()),'max_abs_error':float((z-y).abs().max())})
    torch.save({'q':q.cpu(),'k':k.cpu(),'v':v.cpu(),'out':y.cpu()},a.root/'private/sdpa.pt')
    receipt={'status':'bounded_diagnostic','backend':a.backend,'metadata':meta,'identical_input_repeats':repetitions,
        'cudnn_benchmark':torch.backends.cudnn.benchmark,'cudnn_deterministic':torch.backends.cudnn.deterministic,
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    with (a.root/'sdpa_receipt.json').open('x') as f:json.dump(receipt,f,indent=2)
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':main()
