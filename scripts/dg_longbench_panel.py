"""Source-bound immutable audit shards and separate clean timing replays.

Not executable until a final protocol and complete qualification receipt exist.
"""
import argparse
from collections import Counter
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

STAGE_A=('dense_full_native_fix51994','dense_piecewise_native','allkept_global_sparse_consumer','mass_prefix_k8192_r4')
STAGE_B=('v2_cti_r4','blasst_cti_r4','v2_cti_length_r4','v2_cti_cgate_r4','cumulative_d512_r4')


def read(p):return json.loads(p.read_text())
def actual_seed(id_):return int.from_bytes(hashlib.sha256(f'dg_fresh|longbench_v2|{id_}|42'.encode()).digest()[:4],'big')%(2**31)
def append(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a') as f:f.write(json.dumps(data)+'\n');f.flush();os.fsync(f.fileno())


def verify(root,arm):
    p=read(root/'protocol.json')
    assert p['status']=='frozen_for_primary_generation'
    for name,digest in p['sources'].items():assert sha(ROOT/name)==digest,('source drift',name)
    assert read(root/p['qualification']/'final_complete.json')['status']=='pass_all_required_gates'
    assert sha(root/p['inputs']/'manifest.json')==p['input_manifest_sha256']
    if arm in STAGE_B:
        assert read(root/'stage_A/final_complete.json')['status']=='complete_scored_audited_clean_timing'
        assert sha(root/'reference_work.json')==read(root/'calibration'/arm/'selected.json')['reference_work_sha256']
    environment(ROOT/p['reservation'])
    return p


def run(root,arm,shard,phase):
    p=verify(root,arm);inputs=root/p['inputs'];manifest=read(inputs/'manifest.json')
    assert len(manifest)==len({r['id'] for r in manifest})==503
    selected=[r for i,r in enumerate(manifest) if i%p['shards']==shard]
    base=root/'panels'/arm/'audit'/f'shard{shard+1:03}'/'attempt001'
    out=base if phase=='audit' else root/'panels'/arm/'clean'/f'shard{shard+1:03}'/'attempt001'
    out.mkdir(parents=True,exist_ok=False)
    parameter=read(root/'calibration'/arm/'selected.json')['parameter'] if arm in STAGE_B else 0.
    write(out/'config.json',dict(arm=arm,seed=42,shard=shard,phase=phase,expected_ids=[r['id'] for r in selected],
        protocol_sha256=sha(root/'protocol.json'),parameter=parameter))
    os.environ.update(environment(ROOT/p['reservation']));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
    import numpy as np
    import torch
    from vllm import SamplingParams
    from experiments.diffusiongemma_longbench_20261117 import native,runtime
    rt=runtime.Runtime(arm,parameter);integration=runtime.install(rt,observe_sampler=phase=='audit' or arm=='v2_cti_cgate_r4')
    from experiments.diffusiongemma_longbench_20261117 import timing_observer
    integration['timing_spans']=timing_observer.install(rt,native.STATE)
    from vllm.utils import jit_monitor
    captures=[0];compiles=[0];original=torch.cuda.CUDAGraph.capture_begin;original_jit=jit_monitor._handle_jit_event
    def capture(self,*args,**kwargs):captures[0]+=1;return original(self,*args,**kwargs)
    def jit_event(**kwargs):compiles[0]+=1;return original_jit(**kwargs)
    torch.cuda.CUDAGraph.capture_begin=capture;jit_monitor._handle_jit_event=jit_event
    model=native.build('FULL' if arm==STAGE_A[0] else 'PIECEWISE')
    forbidden=[n for n in sys.modules if n.startswith('experiments.') and not n.startswith(('experiments.diffusiongemma_longbench_20261117','experiments.diffusiongemma_fresh_20261113'))]
    assert not forbidden,forbidden
    write(out/'import_receipt.json',dict(integration=integration,modules=sorted(n for n in sys.modules if n.startswith(('experiments.','scripts.')))))
    class NoStore:
        def append(self,value):pass
    def generate(row,clean):
        private=read(inputs/row['input_file']);tokens=private['prompt_token_ids']
        assert hashlib.sha256(json.dumps(tokens).encode()).hexdigest()==row['input_sha256']
        assert len(tokens)+8192+512<=131072
        seed=actual_seed(row['id']);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        rt.audit=not clean;rt.reset(len(tokens));rt.timing_spans=[];native.STATE.update(active=True,calls=NoStore() if clean else [])
        before=captures[0];jit_start=compiles[0];retry_start=torch.cuda.memory_stats()['num_alloc_retries']
        from torch._dynamo.utils import counters
        jit_before=sum(counters['stats'].values())
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        result=model.generate([{'prompt_token_ids':tokens}],SamplingParams(max_tokens=8192,temperature=1.),use_tqdm=False)[0].outputs[0]
        torch.cuda.synchronize();elapsed=time.perf_counter()-start;native.STATE['active']=False
        # Post-request stores/accounting occur outside the clean timer.
        metrics=rt.finish();output=list(result.token_ids)
        if not clean:
            metrics.update(timing_observer.finish(rt))
            from scripts.dg_longbench_component_accounting import work_model
            metrics['component_work_model']=work_model(arm,rt.geometry,metrics['counts'])
            metrics['component_work_definition']='source-level copy/read requests and valid PV pairs; includes GQA duplication; traffic models are not measured HBM bytes or total-model FLOPs'
        record=dict(id=row['id'],arm=arm,seed=42,rng_seed=seed,phase=phase,T=len(output),finish_reason=result.finish_reason,
            output_sha256=hashlib.sha256(json.dumps(output).encode()).hexdigest(),input_sha256=row['input_sha256'],
            protocol_sha256=sha(root/'protocol.json'),captures_inside=captures[0]-before,compiles_inside=compiles[0]-jit_start,
            allocation_retries=torch.cuda.memory_stats()['num_alloc_retries']-retry_start,
            dynamo_stat_delta=sum(counters['stats'].values())-jit_before,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            clean_seconds=elapsed if clean else None,instrumented_seconds=None if clean else elapsed,**metrics)
        assert record['allocation_retries']==0,'allocator retry; preserve failed attempt, no automatic retry'
        return record,output
    # Warm the complete upcoming request shapes before recording any latency.
    # A per-input unmeasured replay is mandatory for the clean pass.
    first=selected[0]
    a,_=generate(first,phase=='clean');b,_=generate(first,phase=='clean')
    assert all(a[k]==b[k] for k in ['output_sha256','T','finish_reason','counts'])
    assert b['captures_inside']==0
    write(out/'warmup_receipt.json',dict(replay_exact=True,counts=b['counts'],output_sha256=b['output_sha256']))
    expected={r['id']:r for r in (json.loads(l) for l in (base/'records.jsonl').read_text().splitlines())} if phase=='clean' else None
    try:
        latency_ids=set(read(inputs/'development_ids.json')['latency'])
        for row in selected:
            if phase=='clean':
                # Dedicated untimed exact work replay precedes audit-free timing.
                warm,_=generate(row,False);e=expected[row['id']]
                for field in ['output_sha256','T','finish_reason','allocation','support_sequence_sha256','component_work_model']:
                    assert warm[field]==e[field],('work replay mismatch',row['id'],field)
                for field,value in warm['counts'].items():
                    assert value==e['counts'].get(field,0),('work count replay',field)
                generate(row,True) # warm clean-only specialization, never timed.
            repeats=3 if phase=='clean' and row['id'] in latency_ids else 1
            if phase=='audit':
                # Warm each input without writing records. This prevents the
                # audit from accidentally treating first-time capture as a
                # measured request; its full resource cost remains disclosed.
                generate(row,False)
            for repeat in range(repeats):
                r,tokens=generate(row,phase=='clean');r['repeat']=repeat
                assert r['captures_inside']==0,'new request-time graph capture'
                if phase=='clean':
                    e=expected[row['id']]
                    assert all(r[k]==e[k] for k in ['output_sha256','T','finish_reason']),('timing parity',row['id'])
                    assert all(value==e['counts'][field] for field,value in r['counts'].items()),'timing N/C mismatch'
                    assert r['compiles_inside']==0,'timed compilation'
                    if row['id'] in latency_ids:append(out/'subset_repeats.jsonl',r)
                else:append(out/'private/generations.jsonl',dict(id=r['id'],tokens=tokens,output_sha256=r['output_sha256']))
                if repeat==0:append(out/'records.jsonl',r)
            progress=dict(arm=arm,phase=phase,shard=shard,id=row['id'],completed=len((out/'records.jsonl').read_text().splitlines()))
            temp=root/'private/progress.tmp';temp.parent.mkdir(exist_ok=True);temp.write_text(json.dumps(progress));temp.replace(root/'private/progress.json')
        write(out/'final_complete.json',dict(status='complete',requests=len(selected),records_sha256=sha(out/'records.jsonl'),
            config_sha256=sha(out/'config.json'),privacy='raw output IDs only in private/'))
    except BaseException as exc:
        write(out/'failure.json',dict(error=str(exc),type=type(exc).__name__,arm=arm,phase=phase))
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('arm',choices=STAGE_A+STAGE_B)
    p.add_argument('shard',type=int);p.add_argument('--phase',choices=['audit','clean'],default='audit');a=p.parse_args()
    run(a.root.resolve(),a.arm,a.shard,a.phase)
