"""Final source-bound native/control/method paths, audit/clean and process replays."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.update(VLLM_USE_V2_MODEL_RUNNER='1',VLLM_ENABLE_V1_MULTIPROCESSING='0',VLLM_WORKER_MULTIPROC_METHOD='fork',TOKENIZERS_PARALLELISM='false')
from scripts.gpu_reservation import environment
from scripts.dg_longbench_qualify import sha,write
from scripts.dg_longbench_panel import STAGE_A,STAGE_B,actual_seed


def main(root,reservation,source_binding,mode,compare):
    root.mkdir(parents=True,exist_ok=False);binding=json.loads(source_binding.read_text())
    for name,digest in binding['sources'].items():assert sha(ROOT/name)==digest,('source drift',name)
    os.environ.update(environment(reservation));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
    write(root/'binding.json',dict(mode=mode,source_binding_sha256=sha(source_binding),context_limit=131072,
        cap=8192,thinking=True,calibration=False,primary_generation=0,accuracy_used=False,
        deployment=str(ROOT),comparison=str(compare) if compare else None))
    import numpy as np
    import torch
    from vllm import SamplingParams
    from vllm.model_executor.models import diffusion_gemma as dg
    from vllm.utils import jit_monitor
    from experiments.diffusiongemma_longbench_20261117 import native,runtime,timing_observer
    rt=runtime.Runtime(STAGE_A[0] if mode=='FULL' else STAGE_A[1])
    # Install a static callback wrapper once, switching the observer's extra
    # return values off for clean non-Cgate runs, exactly as final panels do.
    original_sampler=dg._compiled_sample_step
    integration=runtime.install(rt);observed_sampler=dg._compiled_sample_step
    integration['timing']=timing_observer.install(rt,native.STATE)
    write(root/'integration.json',integration)
    captures=[0];compiles=[0];capture=torch.cuda.CUDAGraph.capture_begin;event=jit_monitor._handle_jit_event
    def captured(self,*a,**kw):captures[0]+=1;return capture(self,*a,**kw)
    def compiled(**kw):compiles[0]+=1;return event(**kw)
    torch.cuda.CUDAGraph.capture_begin=captured;jit_monitor._handle_jit_event=compiled
    try:
        model=native.build(mode)
        inputs=root.parent.parent/'inputs/attempt001';manifest=json.loads((inputs/'manifest.json').read_text())
        item=next(r for r in manifest if r['id']=='66f61d7dbb02136c067c1802')
        tokens=json.loads((inputs/item['input_file']).read_text())['prompt_token_ids']
        arms=[STAGE_A[0]] if mode=='FULL' else [STAGE_A[1],STAGE_A[2],STAGE_A[3],*STAGE_B]
        parameters={STAGE_A[3]:0.,'v2_cti_r4':.003,'blasst_cti_r4':6.,'v2_cti_length_r4':.03,'v2_cti_cgate_r4':.01,'cumulative_d512_r4':.05}
        class NoStore:
            def append(self,value):pass
        short_pool=ROOT/'results/current_tile_multimodel_20261103/attempt001/private/pools/diffusiongemma/aime26/aime26_generation_manifest.json'
        short=json.loads(short_pool.read_text())[0]
        for arm in arms:
            if arm.startswith('dense_'):
                short_seed=int.from_bytes(hashlib.sha256(f'dg_fresh|aime26|{short["id"]}|42'.encode()).digest()[:4],'big')%(2**31)
                random.seed(short_seed);np.random.seed(short_seed);torch.manual_seed(short_seed);torch.cuda.manual_seed_all(short_seed)
                rt.arm=arm;rt.audit=True;rt.reset(len(short['prompt_tokens']));rt.timing_spans=[]
                dg._compiled_sample_step=observed_sampler;native.STATE.update(active=True,calls=[])
                short_output=model.generate([{'prompt_token_ids':short['prompt_tokens']}],SamplingParams(max_tokens=8192,temperature=1.),use_tqdm=False)[0].outputs[0]
                torch.cuda.synchronize();native.STATE['active']=False;short_metrics=rt.finish()
                assert hashlib.sha256(json.dumps(list(short_output.token_ids)).encode()).hexdigest()=='35dd6e296b7369e9747810c107081eb5b953f832b0f064ee99bbf7fabd494d22'
                assert short_metrics['counts']['N']==60 and len(short_output.token_ids)==1840
                write(root/f'{arm}_historical_short.json',dict(status='exact_historical_native_output_N_T',id=short['id'],N=60,T=1840,counts=short_metrics['counts']))
            audit=None;repeats=['audit','audit','clean_warm','clean'] if compare is None else ['audit','clean_warm','clean']
            for repeat,phase in enumerate(repeats):
                clean=phase.startswith('clean');seed=actual_seed(item['id'])
                random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
                dg._compiled_sample_step=observed_sampler if not clean or arm=='v2_cti_cgate_r4' else original_sampler
                rt.arm=arm;rt.parameter=parameters.get(arm,0.);rt.audit=not clean;rt.reset(len(tokens));rt.timing_spans=[]
                native.STATE.update(active=True,calls=NoStore() if clean else [])
                retry=torch.cuda.memory_stats()['num_alloc_retries'];before=(captures[0],compiles[0])
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                result=model.generate([{'prompt_token_ids':tokens}],SamplingParams(max_tokens=8192,temperature=1.),use_tqdm=False)[0].outputs[0]
                torch.cuda.synchronize();span=time.perf_counter()-start;native.STATE['active']=False
                metrics=rt.finish()
                if not clean:metrics.update(timing_observer.finish(rt))
                r=dict(arm=arm,phase=phase,repeat=repeat,id=item['id'],seed=42,T=len(result.token_ids),finish_reason=result.finish_reason,
                    output_sha256=hashlib.sha256(json.dumps(list(result.token_ids)).encode()).hexdigest(),
                    seconds=span,peak_bytes=torch.cuda.max_memory_allocated(),captures_inside=captures[0]-before[0],
                    compiles_inside=compiles[0]-before[1],allocation_retries=torch.cuda.memory_stats()['num_alloc_retries']-retry,**metrics)
                write(root/f'{arm}_{repeat:03}_{phase}.json',r)
                assert r['allocation_retries']==0,('allocator retry',arm,phase)
                if audit is None:audit=r
                else:
                    assert all(r[k]==audit[k] for k in ['output_sha256','T','finish_reason']),('trajectory mismatch',arm,phase)
                    if not clean:
                        for field in ['counts','allocation','support_sequence_sha256']:assert r[field]==audit[field],('work replay',arm,field)
                    else:
                        assert all(value==audit['counts'][key] for key,value in r['counts'].items()),('clean trajectory counts',arm)
                if phase=='clean':assert r['captures_inside']==r['compiles_inside']==0,('capture/JIT in clean',arm)
                if phase=='audit' and compare is not None:
                    previous=json.loads(next(compare.glob(f'{arm}_*_audit.json')).read_text())
                    for field in ['output_sha256','T','finish_reason','counts','allocation','support_sequence_sha256']:
                        assert r[field]==previous[field],('cross-process mismatch',arm,field)
                print(json.dumps(dict(arm=arm,phase=phase,N=r['counts']['N'],C=r['counts']['C'],T=r['T'],seconds=span,
                    allocation_retries=r['allocation_retries'],captures=r['captures_inside'],JIT=r['compiles_inside'])),flush=True)
        write(root/'final_complete.json',dict(status='pass_final_paths',mode=mode,arms=arms,
            cross_process=compare is not None,audit_clean_exact=True,source_binding_sha256=sha(source_binding),primary_generation=0))
    except BaseException as e:
        write(root/'failure.json',dict(type=type(e).__name__,error=str(e),primary_generation=0));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('reservation',type=Path)
    p.add_argument('--source-binding',type=Path,required=True);p.add_argument('--mode',choices=['FULL','PIECEWISE'],required=True);p.add_argument('--compare',type=Path)
    a=p.parse_args();main(a.root.resolve(),a.reservation.resolve(),a.source_binding.resolve(),a.mode,a.compare.resolve() if a.compare else None)
