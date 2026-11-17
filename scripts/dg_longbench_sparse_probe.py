"""Unscored native 128K initialization and repeatability gate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.update(VLLM_USE_V2_MODEL_RUNNER='1',VLLM_ENABLE_V1_MULTIPROCESSING='0',
    VLLM_WORKER_MULTIPROC_METHOD='fork',TOKENIZERS_PARALLELISM='false')
from scripts.gpu_reservation import environment
from scripts.dg_longbench_qualify import sha,write


def main(root,reservation,mode,source_binding,arm):
    root.mkdir(parents=True,exist_ok=False)
    binding=json.loads(source_binding.read_text())
    for name,digest in binding['sources'].items():assert sha(ROOT/name)==digest,('source drift',name)
    os.environ.update(environment(reservation));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
    write(root/'binding.json',dict(source_binding_sha256=sha(source_binding),mode=mode,
        context=131072,cap=8192,thinking=True,benchmark_generation=False,accuracy_used=False))
    import numpy as np
    import torch
    from vllm import SamplingParams
    from experiments.diffusiongemma_longbench_20261117 import native,runtime
    rt=runtime.Runtime(arm,parameter=.05)
    integration=runtime.install(rt);write(root/'integration.json',integration)
    captures=[0];orig=torch.cuda.CUDAGraph.capture_begin
    def capture(self,*args,**kwargs):captures[0]+=1;return orig(self,*args,**kwargs)
    torch.cuda.CUDAGraph.capture_begin=capture
    try:
        model=native.build(mode)
        write(root/'model_ready.json',dict(status='initialized_common128k',allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved()))
        pool=ROOT/'results/current_tile_multimodel_20261103/attempt001/private/pools/diffusiongemma/aime26/aime26_generation_manifest.json'
        short=json.loads(pool.read_text())[0]
        inputs=[dict(id=short['id'],prompt_token_ids=short['prompt_tokens'],kind='historical_short')]
        ready=list((root.parent.parent/'inputs/attempt001/private/inputs').glob('*.json'))
        long=max((json.loads(p.read_text()) for p in ready),key=lambda r:r['prompt_tokens'])
        assert long['prompt_tokens']>=120000
        inputs.append(dict(long,kind='long_context_unscored'))
        for item in inputs:
            prior=None
            for repeat in range(2):
                rng=int.from_bytes(hashlib.sha256(f'dg_fresh|{"aime26" if item["kind"]=="historical_short" else "longbench_v2"}|{item["id"]}|42'.encode()).digest()[:4],'big')%(2**31)
                random.seed(rng);np.random.seed(rng);torch.manual_seed(rng);torch.cuda.manual_seed_all(rng)
                rt.reset(len(item['prompt_token_ids']));native.STATE.update(active=True,calls=[]);before=captures[0]
                torch.cuda.reset_peak_memory_stats();t=time.time()
                result=model.generate([{'prompt_token_ids':item['prompt_token_ids']}],SamplingParams(max_tokens=8192,temperature=1.),use_tqdm=False)[0].outputs[0]
                torch.cuda.synchronize();native.STATE['active']=False
                metrics=rt.finish();r=dict(kind=item['kind'],id=item['id'],repeat=repeat,seconds=time.time()-t,
                    prompt_tokens=len(item['prompt_token_ids']),output_sha256=hashlib.sha256(json.dumps(list(result.token_ids)).encode()).hexdigest(),
                    T=len(result.token_ids),finish_reason=result.finish_reason,counts=metrics['counts'],
                    captures_inside=captures[0]-before,peak_bytes=torch.cuda.max_memory_allocated())
                write(root/f'request_{item["kind"]}_{repeat}.json',r);print(json.dumps(r),flush=True)
                if prior is not None:
                    assert all(r[k]==prior[k] for k in ['output_sha256','T','finish_reason','counts']),'within-process replay mismatch'
                    assert r['captures_inside']==0,'captures on warmed replay'
                prior=r
        write(root/'final_complete.json',dict(status='pass_native_initialization_and_within_process_replay',mode=mode,
            cross_process_pending=True,all_sparse_memory_pending=True,primary_generation=0))
    except BaseException as e:
        write(root/'failure.json',dict(type=type(e).__name__,error=str(e),context=131072,cap=8192,primary_generation=0))
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('reservation',type=Path)
    p.add_argument('--arm',default='allkept_global_sparse_consumer');p.add_argument('--mode',choices=['FULL','PIECEWISE'],default='PIECEWISE');p.add_argument('--source-binding',required=True,type=Path)
    a=p.parse_args();main(a.root.resolve(),a.reservation.resolve(),a.mode,a.source_binding.resolve(),a.arm)
