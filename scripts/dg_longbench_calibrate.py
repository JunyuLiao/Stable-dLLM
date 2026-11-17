"""Independent small-sample count-only search AFTER the complete mass reference."""
import argparse
import hashlib
import json
import math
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
from scripts.dg_longbench_panel import verify,actual_seed,STAGE_A,STAGE_B,append
from experiments.diffusiongemma_longbench_20261117.calibration import weighted_work,next_log_parameter,choose,sample_interval


def main(root,arm):
    # Stage A is verified independently of the current adaptive arm, whose
    # selected scalar cannot exist until this program finishes.
    p=verify(root,STAGE_A[0]);read=lambda p:json.loads(p.read_text())
    assert read(root/'stage_A/final_complete.json')['status']=='complete_scored_audited_clean_timing'
    reference=read(root/'reference_work.json')
    assert reference['status']=='frozen_complete_mass_reference_counts_only' and reference['requests']==503
    assert reference['accuracy_included'] is False
    inputs=root/p['inputs'];ids=read(inputs/'development_ids.json')['calibration']
    manifest=read(inputs/'manifest.json');by={r['id']:r for r in manifest}
    assert len(ids)==len(set(ids))==6
    selected=[by[id_] for id_ in ids];out=root/'calibration'/arm;out.mkdir(parents=True,exist_ok=False)
    initial=p['calibration']['initial'][arm];center=initial if arm=='blasst_cti_r4' else math.log(initial)
    write(out/'protocol.json',dict(arm=arm,reference_work_sha256=sha(root/'reference_work.json'),ids=ids,
        category_weights={'short':90.,'medium':107.5,'long':54.},target=reference['sparsity'],
        candidate_limit=10,initial_log_parameter=center,search='two_sided_log_offsets_0_4_m4_8_m8_12_m12_then_all_segment_refinement',
        tolerance=.02,selection='closest measured category-weighted work; candidate-order ties',quality_used=False,
        native_full_cap=8192,source_sha256=sha(Path(__file__)),gold_loaded=False))
    os.environ.update(environment(ROOT/p['reservation']));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
    import numpy as np
    import torch
    from vllm import SamplingParams
    from experiments.diffusiongemma_longbench_20261117 import runtime,native
    rt=runtime.Runtime(arm);runtime.install(rt);model=native.build('PIECEWISE');points=[]
    try:
        for trial in range(10):
            log_parameter=next_log_parameter(points,center,reference['sparsity'])
            parameter=log_parameter if arm=='blasst_cti_r4' else math.exp(log_parameter)
            counts=[]
            for item in selected:
                seed=actual_seed(item['id']);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
                tokens=read(inputs/item['input_file'])['prompt_token_ids']
                assert hashlib.sha256(json.dumps(tokens).encode()).hexdigest()==item['input_sha256']
                rt.parameter=parameter;rt.reset(len(tokens));native.STATE.update(active=True,calls=[])
                retry_start=torch.cuda.memory_stats()['num_alloc_retries']
                model.generate([{'prompt_token_ids':tokens}],SamplingParams(max_tokens=8192,temperature=1.),use_tqdm=False)
                torch.cuda.synchronize();native.STATE['active']=False
                assert torch.cuda.memory_stats()['num_alloc_retries']==retry_start,'allocation retry in count-only search'
                metrics=rt.finish()['counts']
                row=dict(length=item['length'],eligible=metrics['global_eligible'],kept=metrics['global_kept'])
                counts.append(row)
                append(out/'records.jsonl',dict(trial=trial,id=item['id'],seed=42,parameter=parameter,**row))
            point=dict(candidate=trial,parameter=parameter,log_parameter=log_parameter,
                sample_uncertainty=sample_interval(counts),**weighted_work(counts))
            points.append(point);append(out/'trials.jsonl',point);print(json.dumps(point),flush=True)
            if abs(point['sparsity']-reference['sparsity'])<=.02:break
        chosen=choose(points,reference['sparsity'])
        write(out/'selected.json',dict(chosen,arm=arm,target=reference['sparsity'],
            miss=chosen['sparsity']-reference['sparsity'],quality_used=False,reference_work_sha256=sha(root/'reference_work.json'),
            trial_records_sha256=sha(out/'records.jsonl'),full_panel_allowed_once=True))
        write(out/'final_complete.json',dict(status='count_only_parameter_frozen',selected_sha256=sha(out/'selected.json'),
            candidates=len(points),requests=6*len(points),quality_used=False))
    except BaseException as e:
        write(out/'failure.json',dict(type=type(e).__name__,error=str(e),quality_used=False));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('arm',choices=STAGE_B);a=p.parse_args()
    main(a.root.resolve(),a.arm)
