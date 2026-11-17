"""Full-model long-context smoke/replay for all six named selectors.

One prespecified unscored request per method. Parameters are development
probes, never selected as final thresholds and never informed by correctness.
"""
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

PARAMETERS={'mass_prefix_k8192_r4':0.,'v2_cti_r4':.003,'blasst_cti_r4':6.,
            'v2_cti_length_r4':.03,'v2_cti_cgate_r4':.01,'cumulative_d512_r4':.05}


def main(root,reservation,source_binding):
    root.mkdir(parents=True,exist_ok=False);binding=json.loads(source_binding.read_text())
    for name,digest in binding['sources'].items():assert sha(ROOT/name)==digest,('source drift',name)
    os.environ.update(environment(reservation));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
    write(root/'binding.json',dict(status='frozen_unscored_smoke',source_binding_sha256=sha(source_binding),
        context=131072,cap=8192,thinking=True,parameters=PARAMETERS,calibration=False,primary_generation=False))
    import numpy as np
    import torch
    from vllm import SamplingParams
    from experiments.diffusiongemma_longbench_20261117 import native,runtime
    rt=runtime.Runtime('mass_prefix_k8192_r4');integration=runtime.install(rt)
    write(root/'integration.json',integration)
    captures=[0];original=torch.cuda.CUDAGraph.capture_begin
    def capture(self,*a,**kw):captures[0]+=1;return original(self,*a,**kw)
    torch.cuda.CUDAGraph.capture_begin=capture
    try:
        model=native.build('PIECEWISE')
        inputs=root.parent.parent/'inputs/attempt001'
        manifest=json.loads((inputs/'manifest.json').read_text())
        # Fixed ID from the previously bound native FULL long-context gate.
        item=next(r for r in manifest if r['id']=='66f61d7dbb02136c067c1802')
        tokens=json.loads((inputs/item['input_file']).read_text())['prompt_token_ids']
        captured=[]
        def snapshot(state,q,k,v,layer,scale):
            if layer!=5 or state.call!=1 or state.canvas!=1:return
            target=root/'private/real_state.pt';target.parent.mkdir(exist_ok=True)
            torch.save(dict(q=q.detach().cpu(),k=k.detach().cpu(),v=v.detach().cpu(),scale=scale,
                current_start=state.current_start,current_end=state.current_end,layer=layer),target)
            captured.append(dict(file='private/real_state.pt',sha256=sha(target),
                scope='first mass request, first canvas/call, GLOBAL5',
                extra_full_value_gather_bytes=v.numel()*v.element_size(),
                cpu_copy_bytes=q.numel()*q.element_size()+k.numel()*k.element_size()+v.numel()*v.element_size()))
            rt.snapshot=None
        for arm,parameter in PARAMETERS.items():
            prior=None
            for repeat in range(3):
                rng=int.from_bytes(hashlib.sha256(f'dg_fresh|longbench_v2|{item["id"]}|42'.encode()).digest()[:4],'big')%(2**31)
                random.seed(rng);np.random.seed(rng);torch.manual_seed(rng);torch.cuda.manual_seed_all(rng)
                rt.arm=arm;rt.parameter=parameter;rt.audit=repeat!=2;rt.reset(len(tokens));native.STATE.update(active=True,calls=[])
                rt.snapshot=snapshot if arm=='mass_prefix_k8192_r4' and repeat==0 else None
                before=captures[0];retry_before=torch.cuda.memory_stats()['num_alloc_retries'];torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                result=model.generate([{'prompt_token_ids':tokens}],SamplingParams(max_tokens=8192,temperature=1.),use_tqdm=False)[0].outputs[0]
                torch.cuda.synchronize();span=time.perf_counter()-start;native.STATE['active']=False
                metrics=rt.finish();r=dict(arm=arm,parameter=parameter,id=item['id'],repeat=repeat,seed=42,
                    prompt_tokens=len(tokens),T=len(result.token_ids),finish_reason=result.finish_reason,
                    output_sha256=hashlib.sha256(json.dumps(list(result.token_ids)).encode()).hexdigest(),
                    instrumented_span_seconds=span,peak_bytes=torch.cuda.max_memory_allocated(),
                    captures_inside=captures[0]-before,allocation_retries=torch.cuda.memory_stats()['num_alloc_retries']-retry_before,**metrics)
                write(root/f'{arm}_repeat{repeat:03}.json',r)
                assert r['allocation_retries']==0,('allocator retry',arm,repeat)
                print(json.dumps(dict(arm=arm,repeat=repeat,N=r['counts']['N'],C=r['counts']['C'],T=r['T'],peak_bytes=r['peak_bytes'])),flush=True)
                if repeat==1:
                    assert all(r[k]==prior[k] for k in ['output_sha256','T','finish_reason','counts','allocation','support_sequence_sha256']),('replay mismatch',arm)
                    assert r['captures_inside']==0
                if repeat==2:
                    assert all(r[k]==prior[k] for k in ['output_sha256','T','finish_reason']),('clean trajectory mismatch',arm)
                    assert all(value==prior['counts'][key] for key,value in r['counts'].items()),('clean counts mismatch',arm)
                    assert r['captures_inside']==0
                prior=r
        write(root/'capture_receipt.json',dict(states=captured,timing_excluded=True,private_tensor_not_published=True))
        write(root/'final_complete.json',dict(status='pass_six_methods_audit_clean_long_smoke',methods=6,requests=18,
            cross_process_pending=True,clean_timing_pending=True,audit_free_trajectory_pass=True,primary_generation=0,calibration=False))
    except BaseException as e:
        write(root/'failure.json',dict(type=type(e).__name__,error=str(e),primary_generation=0,calibration=False))
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('reservation',type=Path)
    p.add_argument('--source-binding',type=Path,required=True);a=p.parse_args()
    main(a.root.resolve(),a.reservation.resolve(),a.source_binding.resolve())
