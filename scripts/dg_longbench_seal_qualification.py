"""Evidence join plus final standalone D512 baseline; missing gates fail closed."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.dg_longbench_qualify import sha,write
from scripts.dg_longbench_panel import STAGE_A,STAGE_B


def main(development,out):
    out.mkdir(parents=True,exist_ok=False);read=lambda p:json.loads(p.read_text());evidence={}
    def bind(name,relative,status):
        path=development/relative;data=read(path)
        assert data['status']==status,(name,data['status'])
        evidence[name]=dict(path=str(path.relative_to(ROOT)),sha256=sha(path));return data
    bind('queue','qualification_queue/attempt001/final_complete.json','pass_sequential_path_and_profile_jobs')
    original_queue=development/'original_controls_queue/attempt001'
    while not (original_queue/'final_complete.json').exists():
        if (original_queue/'failure.json').exists():raise RuntimeError(('original frozen control failure',read(original_queue/'failure.json')))
        __import__('time').sleep(10)
    bind('original_controls','original_controls_queue/attempt001/final_complete.json','pass_three_original_frozen_controls')
    baseline=development/'original_cumulative_profile/attempt001'
    if not baseline.exists():
        with (out/'standalone_D512_profile.log').open('x') as f:
            result=subprocess.run([sys.executable,str(ROOT/'scripts/dg_longbench_cumulative_baseline.py'),str(baseline),
                str(development.parent/'reservation/attempt001'),str(development/'methods_native/attempt003/private/real_state.pt')],
                cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        assert result.returncode==0,('standalone D512 profile failed',result.returncode)
    bind('original_fullD512_standalone_profile','original_cumulative_profile/attempt001/final_complete.json','pass_standalone_D512_profile')
    for mode,folder in [('FULL','final_paths_full'),('PIECEWISE','final_paths_piecewise')]:
        for attempt in ['attempt001','attempt002']:
            r=bind(mode+'_'+attempt,f'{folder}/{attempt}/final_complete.json','pass_final_paths')
            assert r['cross_process']==(attempt=='attempt002') and r['audit_clean_exact']
    bind('partial_sampler','partial_sampler/attempt001/final_complete.json','pass_native_partial_sampler_invariance')
    bind('strided_consumer','fa4_strides/attempt001/final_complete.json','pass_operator_only')
    bind('independent_synthetic_full_geometry','long_masks/attempt003/final_complete.json','pass_full_geometry_independent_masks')
    bind('derived_cache','derived_cache/attempt002/final_complete.json','pass_derived_cache_operator_only')
    bind('workspace','workspace/attempt001/final_complete.json','pass_operator_only')
    bind('integrated_audit_clean','methods_native/attempt003/final_complete.json','pass_six_methods_audit_clean_long_smoke')
    profile=bind('native_common_state_profiles','real_profile/attempt002/final_complete.json','pass_common_state_profiles_only')
    for path in (development/'real_profile/attempt002').glob('*profile_receipt.json'):
        r=read(path);assert r['no_full_KV_gather_in_held'] and r['selected_page_count']>0
        assert any('flash' in e['name'].lower() or 'cutlass' in e['name'].lower() for e in r['CUDA_events'])
        assert not any('_gather' in e['name'] for e in r['CUDA_events'])
    native_masks=read(development/'real_masks_layer05/attempt001/receipt.json')
    exception=read(development/'numerical_contract_amendment.json')
    assert native_masks['status']=='fail' and len(native_masks['differences'])==1
    assert exception['status']=='prospective_FP32_contract_explicit_before_primary' and not exception['strict_FP64_native_mask_gate_pass']
    boundary=read(development/'risk_boundary/attempt001/receipt.json')
    assert boundary['optimized_vs_original_tiles']==[] and boundary['CUDA_vs_independent_cpu_FP32_tiles']==[]
    assert boundary['optimized_vs_fp64_tiles']==boundary['original_vs_fp64_tiles']==[659]
    evidence['FP32_boundary_adjudication']=dict(path=str((development/'numerical_contract_amendment.json').relative_to(ROOT)),
        sha256=sha(development/'numerical_contract_amendment.json'),strict_FP64_gate_failed_and_preserved=True,
        accepted_FP32_contract_shared_with_original=True)
    sources={str(path.relative_to(ROOT)):sha(path) for path in [
        *list((ROOT/'experiments/diffusiongemma_longbench_20261117').glob('*.py')),
        *list((ROOT/'scripts').glob('dg_longbench*.py')),*list((ROOT/'tests').glob('test_dg_longbench*.py')),
        ROOT/'scripts/gpu_reservation.py',ROOT/'scripts/v31_official.py',
        ROOT/'experiments/diffusion_gemma_aime26_modes/protocol.py',
        *list((ROOT/'experiments/diffusiongemma_fresh_20261113').glob('*.py'))]}
    # All numerical sources must match every final replay snapshot. Reporting
    # helpers can be completed after development without changing arithmetic.
    for folder in ['final_paths_full','final_paths_piecewise']:
        for attempt in ['attempt001','attempt002']:
            b=read(development/folder/attempt/'binding.json')
            candidates=[p for p in development.glob('development_sources*.json') if sha(p)==b['source_binding_sha256']]
            assert len(candidates)==1
            bound=read(candidates[0])['sources']
            for name,digest in sources.items():
                if name.startswith('experiments/diffusiongemma_longbench_20261117/'):
                    assert bound[name]==digest,('numerical source changed after path gate',name)
    result=subprocess.run([sys.executable,'-m','pytest','-q',
        'tests/test_dg_longbench_harness.py','tests/test_dg_longbench_20261117.py','tests/test_dg_fresh_math.py',
        'tests/test_dg_longbench_work_accounting.py','tests/test_dg_longbench_top128.py','tests/test_dg_longbench_component_accounting.py'],cwd=ROOT,
        env=dict(__import__('os').environ,PYTHONPATH='src:.'),capture_output=True,text=True)
    write(out/'cpu_tests.json',dict(exit_code=result.returncode,stdout=result.stdout,stderr=result.stderr));assert result.returncode==0
    retries=[];records=[]
    for folder in ['final_paths_full','final_paths_piecewise']:
        for attempt in ['attempt001','attempt002']:
            for path in (development/folder/attempt).glob('*.json'):
                r=read(path)
                if 'allocation_retries' in r:
                    retries.append(r['allocation_retries']);records.append(r)
    assert retries and not any(retries)
    assert {r['arm'] for r in records}==set(STAGE_A+STAGE_B)
    for r in records:
        if r['phase']=='clean':assert r['captures_inside']==r['compiles_inside']==0
    historical=read(development/'historical_inventory.json')
    differences=[name for name,digest in historical.items() if not (ROOT/name).exists() or sha(ROOT/name)!=digest]
    assert not differences,('protected history drift',differences)
    cache_checks=[json.loads(l) for l in (development/'cache_native/attempt001/cache_checks.jsonl').read_text().splitlines()]
    assert len(cache_checks)>=90 and all(r['native_K_exact'] and r['native_V_exact'] for r in cache_checks)
    write(out/'receipt.json',dict(status='pass_all_required_gates_with_explicit_FP32_boundary_adjudication',evidence=evidence,
        protected_files=len(historical),protected_differences=differences,model_runtime_identity_sha256=sha(development/'model_runtime_identity.json'),
        native_cache_checks=len(cache_checks),final_path_requests=len(records),max_peak_allocated=max(r['peak_bytes'] for r in records),
        no_primary_generation=True,no_accuracy_tuning=True))
    write(out/'final_complete.json',dict(status='pass_all_required_gates',receipt_sha256=sha(out/'receipt.json'),
        final_sources=sources,context_limit=131072,all_nine_arms_fit=True,zero_allocation_retries=True,
        cross_process_all_paths=True,audit_clean_exact_trajectory_and_work=True,native_partial_canvas_invariance=True,
        actual_consumer_skip_profile_verified=True,strict_FP64_native_mask_gate=False,
        explicit_original_shared_FP32_threshold_boundary=True,
        consumer_identity='selected-page native-cache-alias FA4 SM90 D512; two strided KV-head launches, per-Qhead/Q128 supports, physicalQ64/KV64; FP32 online selector arithmetic',
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),primary_generation=0))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('development',type=Path);p.add_argument('out',type=Path);a=p.parse_args();main(a.development.resolve(),a.out.resolve())
