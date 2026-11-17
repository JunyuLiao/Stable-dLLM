"""Create a NEW final run only after explicit all-path development gates pass."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.dg_longbench_qualify import sha,write
from scripts.dg_longbench_panel import STAGE_A,STAGE_B


def main(development,root,reservation,qualification):
    q=json.loads((qualification/'final_complete.json').read_text())
    assert q['status']=='pass_all_required_gates'
    assert q['context_limit']==131072 and q['all_nine_arms_fit'] and q['zero_allocation_retries']
    assert q['cross_process_all_paths'] and q['audit_clean_exact_trajectory_and_work']
    assert q['native_partial_canvas_invariance'] and q['actual_consumer_skip_profile_verified']
    source_paths=[*list((ROOT/'experiments/diffusiongemma_longbench_20261117').glob('*.py')),
                  *list((ROOT/'scripts').glob('dg_longbench*.py')),
                  *list((ROOT/'tests').glob('test_dg_longbench*.py')),
                  ROOT/'scripts/gpu_reservation.py',ROOT/'scripts/v31_official.py',
                  ROOT/'experiments/diffusion_gemma_aime26_modes/protocol.py',
                  *list((ROOT/'experiments/diffusiongemma_fresh_20261113').glob('*.py'))]
    sources={str(p.relative_to(ROOT)):sha(p) for p in source_paths}
    assert q['final_sources']==sources,'qualification source binding mismatch'
    assert subprocess.check_output(['git','diff','--name-only','--',*sources],cwd=ROOT,text=True).strip()==''
    root.mkdir(parents=True,exist_ok=False)
    model=json.loads((development/'model_runtime_identity.json').read_text())
    old=json.loads((ROOT/'results/diffusiongemma_fresh_methods_20261113/attempt004/protocol.json').read_text())
    inputs=development/'inputs/attempt001';input_receipt=json.loads((inputs/'receipt.json').read_text());assert input_receipt['requests']==503
    relative=lambda path:str(path.relative_to(ROOT))
    # Explicit path joins preserve the immutable development input manifest.
    input_relative=Path(__import__('os').path.relpath(inputs,root))
    qualification_relative=Path(__import__('os').path.relpath(qualification,root))
    lease=json.loads((reservation/'lease.json').read_text());assert lease['status']=='held'
    from scripts.gpu_reservation import environment
    environment(reservation)
    lease_fields=['pid','pid_start_ticks','gpu_uuid','started_utc','mps_server_pid','mps_server_start_ticks',
                  'keeper_pid','keeper_start_ticks','client_environment_sha256','source_sha256','original_compute_mode']
    gpu_info=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,driver_version,memory.total,compute_mode','--format=csv'],text=True)
    (root/'historical_inventory.json').write_bytes((development/'historical_inventory.json').read_bytes())
    p=dict(status='frozen_for_primary_generation',source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        reservation_identity={k:lease[k] for k in lease_fields},GPU_runtime=gpu_info,
        host_identity_sha256=__import__('hashlib').sha256(__import__('os').uname().nodename.encode()).hexdigest(),
        sources=sources,model_path='/home/exouser/.cache/huggingface/hub/models--google--diffusiongemma-26B-A4B-it/snapshots/'+old['model_revision'],
        model_revision=old['model_revision'],model_files=old['model_files'],packages=model['packages'],upstream_sources=model['upstream_sources'],
        tokenizer_sha256=old['model_files']['tokenizer.json']['sha256'],inputs=str(input_relative),
        input_receipt_sha256=sha(inputs/'receipt.json'),dataset_revision='2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9',
        dataset_sha256=input_receipt['dataset_sha256'],official_code_pin=input_receipt['official_pin'],official_sources=input_receipt['official_sources'],
        gaussian_bank_sha256=old['gaussian_bank_sha256'],
        gaussian_bank_construction='CPU torch.Generator seed1729+layer, float32[2,512,32] Normal(0,1)/sqrt32; sampler RNG untouched',
        input_manifest_sha256=sha(inputs/'manifest.json'),qualification=str(qualification_relative),
        qualification_sha256=sha(qualification/'final_complete.json'),reservation=relative(reservation),
        arms=list(STAGE_A+STAGE_B),expected_primary=4527,expected_clean_replays=4527,
        shards=8,seed=42,seed_law='int(sha256(dg_fresh|longbench_v2|id|42)[:4],big) %2**31',
        thinking=True,output_cap=8192,context_limit=131072,prompt_ceiling=122368,extra_headroom=512,
        max_canvases_native=True,canvas_length=256,max_calls_per_canvas=48,dtype='bfloat16',batch=1,
        native_sampling=dict(entropy_bound=.1,confidence_threshold=.005,stability_threshold=1,t_min=.4,t_max=.8,
            proposal_acceptance_renoising_self_conditioning_stopping='unchanged pinned native sampler',outer_sampling_temperature=1.),
        runtime=dict(backend='eager',native_FULL=True,native_PIECEWISE=True,FA4=True,persistent_int32_fix51994=True,private_MPS=True,
            kv_cache_bytes=6*1024**3,consumer_identity=q['consumer_identity'],native_sampler_unchanged=True),
        sparsity=dict(scope='GLOBAL5/11/17/23/29 denoising only',query_tile=128,key_tile=64,
            local_prefill_commit='native dense',optional_prefix_tiles=128,mandatory_additional=True,
            refresh_output='ordinary selected-support fullD512 attention',held_output='same consumer, live current KV',
            reuse='refresh1/5/9; no mask carry across canvases/requests; no sticky'),
        calibration=dict(initial={'v2_cti_r4':1.e-4,'blasst_cti_r4':6.,'v2_cti_length_r4':.05,'v2_cti_cgate_r4':3.e-4,'cumulative_d512_r4':.15},
            initial_is_final=False,max_candidates=10,requests_per_candidate=6,
            reference='measured complete503 mass consumer sparsity including mandatory/all calls',
            rule='two-sided log exploration then closest-segment refinement, nonmonotonic counts allowed',
            target_tolerance=.02,quality_used=False,full_panel_retune=False,
            development_ids_sha256=sha(inputs/'development_ids.json')),
        timing=dict(cohort='all503 separate audit-free warmed replays',subset_repeats=3,subset_questions=18,
            exact_dedicated_untimed_work_replay=True,actual_capture_and_JIT_counters=True),
        historical_inventory_sha256=sha(root/'historical_inventory.json'),
        provenance='Yuhan inherited reuse/mass lineage; Junyu Gaussian32 value/query protection; new LongBench engineering variants',
        independence='Only audited fresh November13 sparse/native code, upstream primitives and neutral scorer/reservation infrastructure reused',
        exploratory_previously_examined=True,supervisor_review_pending=True)
    write(root/'protocol.json',p)
    schedule=[]
    for stage,arms in [('A',STAGE_A),('B',STAGE_B)]:
        for phase in ['audit','clean']:
            for shard in range(8):
                for offset in range(len(arms)):
                    schedule.append(dict(stage=stage,phase=phase,shard=shard,arm=arms[(shard+offset)%len(arms)]))
    # StageB panels must be completed individually after their count-only
    # freeze. This rotation records prospective timing order within that gate.
    write(root/'schedule.json',dict(stage_A=[x for x in schedule if x['stage']=='A'],
        stage_B_order=list(STAGE_B),stage_B_shards=[(i+j)%8 for i in range(8) for j in [0]],
        stage_B_timing_note='independent calibration then audit+clean per method in mandatory order; within-arm shard order rotates'))
    write(root/'preparation_receipt.json',dict(status='final_protocol_frozen',protocol_sha256=sha(root/'protocol.json'),sources=sources,
        primary_generation=0,calibration=0,inputs=503))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('development',type=Path);p.add_argument('root',type=Path);p.add_argument('reservation',type=Path);p.add_argument('qualification',type=Path)
    a=p.parse_args();main(a.development.resolve(),a.root.resolve(),a.reservation.resolve(),a.qualification.resolve())
