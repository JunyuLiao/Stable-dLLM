"""Final source-bound report, sanitized evidence export and owned GPU release."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
CANONICAL=Path(os.environ.get('DLM_CANONICAL_ROOT',str(ROOT)))
from scripts.dg_longbench_qualify import sha,write
from scripts.dg_longbench_panel import STAGE_A,STAGE_B
from scripts.gpu_reservation import environment,control,start_ticks


def main(root):
    read=lambda p:json.loads(p.read_text())
    pipeline=read(root/'pipeline_complete.json')
    assert pipeline['status']=='all_primary_clean_scoring_audits_tables_complete'
    assert read(root/'cohort_audit/attempt001/final_complete.json')['status']=='pass'
    p=read(root/'protocol.json');reservation=ROOT/p['reservation'];lease=read(reservation/'lease.json')
    env=dict(os.environ,**environment(reservation))
    clients=[int(x) for x in control('get_client_list '+str(lease['mps_server_pid']),env).split() if x.isdigit()]
    assert clients==[lease['keeper_pid']] or set(clients)=={lease['keeper_pid']},('own workers still present',clients)
    out=root/'final_report/attempt001';out.mkdir(parents=True,exist_ok=False)
    table=read(root/'tables/attempt001/totals.json');paired=read(root/'tables/attempt001/paired_intervals.json')
    native=table[0];mass=next(r for r in table if r['arm']=='mass_prefix_k8192_r4');reference=read(root/'reference_work.json')
    calibration={arm:read(root/'calibration'/arm/'selected.json') for arm in STAGE_B}
    diagnostics={arm:read(root/'scoring'/arm/'attempt001/summary.json')['diagnostics'] for arm in STAGE_A+STAGE_B}
    development=(root/p['qualification']).resolve().parent.parent
    kernel_rows=[json.loads(l) for l in (development/'real_profile/attempt002/records.jsonl').read_text().splitlines()]
    cumulative_profile=read(development/'original_cumulative_profile/attempt003/receipt.json')
    for k in kernel_rows:
        totals=next(row for row in table if row['arm']==k['arm'])
        calls=totals['refresh_layer_calls']+totals['held_layer_calls']
        k['actual_full_panel_refresh_layer_calls']=totals['refresh_layer_calls']
        k['actual_full_panel_held_layer_calls']=totals['held_layer_calls']
        k['common_state_ms_weighted_by_actual_incomplete_groups']=(k['new_refresh_ms']*totals['refresh_layer_calls']+k['new_held_ms']*totals['held_layer_calls'])/calls
        k['weighted_scope']='same-state cost weighted by complete-panel call mix; states/context vary, so this is an explanatory model, not measured full-panel module latency'
    write(out/'kernel_components.json',dict(native_common_state=kernel_rows,standalone_cumulative=cumulative_profile,
        profile_scope='prespecified unscored native state, development scalars; operator-only; final calibrated full-panel W reported separately'))
    write(out/'qualification_receipt.json',read(root/p['qualification']/'receipt.json'))
    disclosures=read(development/'procedural_disclosures.json')
    disclosures['original_control_replay_order']=read(development/'original_controls_queue/attempt001/final_complete.json')['procedural_disclosure']
    write(out/'procedural_disclosures.json',disclosures)
    report=['# DiffusionGemma LongBench v2: revision002 full503 results','',
        'All503 official problems, seed42, thinkingON,8192 output-token cap, common131072 runtime tokens. '
        '230 prompts were middle-truncated with an intact chat wrapper and512 tokens of canvas/lookahead reserve. '
        'The prompt ceiling is122368 tokens. This is a full503 evaluation with disclosed truncation.','',
        'The headline baseline is corrected native FULL. Native PIECEWISE and the separately qualified selected-page FA4 '
        'all-kept consumer expose substrate/consumer differences. All sparse arms use GLOBAL5/11/17/23/29 only; '
        'LOCAL,prefill and canvas commits stay native dense. Refresh and reuse both consume selected sparse support; '
        'maps refresh every four calls and reset per canvas/request.','',
        '| Arm | Correct/503 | Accuracy | GLOBAL sparsity | N/request | N/C | T/request | Clean cohort W(s) | FULL W / arm W |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in table:
        report.append(f"|{r['arm']}|{r['correct']}/503|{100*r['accuracy']:.2f}%|{100*r['global_sparsity']:.3f}%|{r['N']/503:.2f}|{r['calls_per_canvas']:.3f}|{r['T']/503:.1f}|{r['clean_full_cohort_seconds']:.3f}|{r['cohort_speedup_vs_native_FULL']:.4f}|")
    report+=['','Ratios above1 indicate measured full-cohort speedup; ratios below1 are slowdowns. '
        'Accuracy and native trajectories can change with each selector and numerical consumer. '
        'Nonsignificance does not establish noninferiority, and one seed does not establish seed robustness.','',
        f"Mass ranking retained128 optional prefix KV64 tiles PLUS every mandatory current/boundary tile. Its complete-panel target is "
        f"S_ref=1-{reference['kept']}/{reference['eligible']}={100*reference['sparsity']:.6f}%. "
        'This counts mandatory support and every denoising call, including refresh, reuse and fallbacks. '
        'The five adaptive thresholds were independently chosen afterward from small count-only samples; quality did not choose parameters.','',
        '| Adaptive arm | Parameter | Calibration sparsity | Target miss(pp) | Full-panel sparsity | Full drift(pp) |',
        '|---|---:|---:|---:|---:|---:|']
    for arm in STAGE_B:
        c=calibration[arm];r=next(r for r in table if r['arm']==arm)
        report.append(f"|{arm}|{c['parameter']:.12g}|{100*c['sparsity']:.4f}%|{100*c['miss']:+.4f}|{100*r['global_sparsity']:.4f}%|{100*(r['global_sparsity']-reference['sparsity']):+.4f}|")
    report+=['','The six calibration questions are balanced by official length category and pooled with category weights90,107.5,54. '
        'Matching pooled sparsity does not match per-request/state allocation; calibration misses and full-panel drift remain reported. '
        'No full panel was used merely to calibrate and no accuracy-directed threshold retuning occurred.','',
        '| Arm vs corrected native FULL | Accuracy difference(pp) | Question bootstrap95%(pp) | Wins/losses | Geometric latency ratio95% |',
        '|---|---:|---:|---:|---:|']
    for arm in STAGE_A+STAGE_B:
        c=paired[arm];lo,hi=c['accuracy_difference_95_pp'];a,b=c['geometric_latency_ratio_95']
        report.append(f"|{arm}|{c['accuracy_difference_pp']:+.2f}|[{lo:+.2f},{hi:+.2f}]|{c['wins']}/{c['losses']}|[{a:.4f},{b:.4f}]|")
    report+=['','Intervals use10000 paired question bootstrap resamples over503 clusters. '
        'These are exploratory, previously examined/transductive benchmark prompts. The clean replays are timing replications, '
        'not additional accuracy observations.','',
        'The kernel engineering pass profiled the same captured native long-context state before/after optimization. '
        'The table uses fixed unscored development parameters; selected support differences between arithmetic implementations '
        'are disclosed in [component receipts](kernel_components.json). These operator measurements do not replace the complete-cohort latency comparison.','',
        '| Method | Old refresh(ms) | New refresh(ms) | Old held(ms) | New held(ms) | Old(F+3H)/4(ms) | New(F+3H)/4(ms) |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in kernel_rows:
        report.append(f"|{r['arm']}|{r['old_refresh_ms']:.3f}|{r['new_refresh_ms']:.3f}|{r['old_held_ms']:.3f}|{r['new_held_ms']:.3f}|{r['old_uniform4_ms']:.3f}|{r['new_uniform4_ms']:.3f}|")
    original=cumulative_profile['results']['original_full_means'];bounded=cumulative_profile['results']['bounded_fused']
    report+=['',f"The standalone original fullD512 discovery used {original['peak_extra_allocated_bytes']/1024**3:.3f}GiB "
        f"extra peak allocations versus {bounded['peak_extra_allocated_bytes']/1024**3:.3f}GiB for bounded fused discovery, "
        f"at {original['discovery_ms']:.3f} versus {bounded['discovery_ms']:.3f}ms on that native state. "
        'This standalone comparison uses a32K prefix substate with no resident model. The original full-native-length '
        'attempt failed with an illegal address; signed32-bit mean-tensor offsets exceed their limit at that size, '
        'which is consistent with the source but has not been confirmed by CUDA-sanitizer. The failed original attempt '
        'remains preserved. The original uses one discovery QK/PV pass; bounded discovery '
        'uses three QK and two fullD512 PV passes. Model-resident stress and allocation retries are qualified separately.','',
        'Detailed [CSV cohort totals](../../tables/attempt001/cohort.csv), '
        '[length/token-length/truncation strata](../../tables/attempt001/strata.csv), '
        '[per-request allocation/trajectory/latency](../../tables/attempt001/request_work.csv), '
        '[adaptive allocation differences vs mass](../../tables/attempt001/allocation_differences.csv), '
        '[refresh/reuse/canvas/support work](../../tables/attempt001/work_by_phase_canvas_support.csv), '
        '[paired intervals](../../tables/attempt001/paired_intervals.json) and '
        '[full integrity/fairness audit](../../cohort_audit/attempt001/receipt.json) accompany this report.','',
        'Clean W includes synchronized request prefill, native denoising/commit, discovery, routing, movement and consumers. '
        'Loading, tokenization, warmup, audit stores, scoring, profiling, JIT and CUDA capture are excluded from its measured span. '
        'Every timed replay matches its audit output/T/finish/N/C; a dedicated untimed replay verifies support/work. '
        'Actual capture/JIT counters are zero during timed requests. The18 prespecified latency questions have at least three timed repeats.','',
        'Audit S is the sum of prepare-through-native-sampler CUDA denoising spans. It includes scheduling gaps and instrumentation; '
        'S/N is an amortized per-step quantity. CUDA spans are not GPU busy seconds. Separate discovery QK/PV passes, '
        'selected FA4 CTA work, duplicated GQA reads, derived-cache updates and dense scopes are retained in the records/tables. '
        'The overall valid-pair denominator is GLOBAL denoising + LOCAL denoising + GLOBAL/LOCAL prefill + GLOBAL/LOCAL commit. '
        'Its skipped numerator is eligible minus kept GLOBAL denoising pairs. This exact valid-pair opportunity measure '
        'excludes CTA tail padding and discovery; those are counted separately. It is not total-model FLOP savings.','',
        'The implementation preserves native sampler mathematics and validated partial-canvas observations. '
        'FullD512 cumulative discovery uses bounded full-dimensional reductions, with three QK and two PV passes; '
        'its discovery can remain costly. Selected-page consumers read only retained live native pages. '
        'Committed-prefix derived data is cached, while current/boundary data is refreshed and all mask histories reset per canvas.','',
        'Qualification preserved one native-state C-gate FP64 mask disagreement: the risk was1.31e-8 above the0.01 '
        'threshold in FP64, while both the original/optimized CUDA and independent FP32 recurrence skipped it. '
        'The final contract uses the original FP32 risk comparison, retains threshold ties, adds no tolerance band, '
        'and makes no FP64 mask-bit-identity claim. Failed qualification/engineering attempts and the recovered allocator '
        'failure are retained in the development record.','',
        'Development-order deviations are explicit: the deterministic six-question calibration rule was implemented '
        'before native smoke generation, but the complete ID list was materialized only when full503 tokenization finished. '
        'The explicit three-control original12288-limit replay occurred after development128K/operator checks. '
        'All final IDs and original-control replays were bound before primary generation, scoring or adaptive calibration. '
        'See [procedural disclosures](procedural_disclosures.json); these data are not a held-out confirmation study.','',
        'Yuhan owns the inherited reuse/mass lineage; Junyu’s Gaussian32 value-direction and query-protection families '
        'remain distinct. These LongBench kernel/cache integrations are separate study variants based on the audited November13 sources.','',
        'Independent canonical-ID rescoring agrees on every primary answer. Source/model/tokenizer/scorer/input/seed, '
        'coverage/shard/reuse/mandatory/LOCAL/work, timing-parity, privacy and historical-integrity audits pass. '
        'Supervisor scientific review is separate and remains pending.']
    (out/'README.md').write_text('\n'.join(report)+'\n')
    write(out/'diagnostics.json',diagnostics)
    # Publish a compact explicit allowlist; private IDs, raw completions/tensors
    # and local host paths are excluded from this portable evidence set.
    publish=root/'publication/attempt001';publish.mkdir(parents=True,exist_ok=False)
    selected=[out/'README.md',out/'diagnostics.json',out/'kernel_components.json',out/'qualification_receipt.json',out/'procedural_disclosures.json',root/'generation_source_freeze.json',
        root/'tables/attempt001/cohort.csv',root/'tables/attempt001/strata.csv',root/'tables/attempt001/request_work.csv',
        root/'tables/attempt001/allocation_differences.csv',root/'tables/attempt001/allocation_differences.json',
        root/'tables/attempt001/work_by_phase_canvas_support.csv',root/'tables/attempt001/totals.json',root/'tables/attempt001/paired_intervals.json',
        root/'reference_work.json',root/'cohort_audit/attempt001/receipt.json',root/'pipeline_complete.json',
        *[root/'calibration'/arm/name for arm in STAGE_B for name in ['protocol.json','selected.json','trials.jsonl','final_complete.json']],
        *[root/'scoring'/arm/'attempt001/summary.json' for arm in STAGE_A+STAGE_B],
        *[root/'scoring'/arm/'attempt002/receipt.json' for arm in STAGE_A+STAGE_B]]
    manifest={}
    for source in selected:
        relative=source.relative_to(root);data=source.read_text()
        for private_root in [str(ROOT),'/home/exouser/ljy/dlm','/home/exouser/.cache','/home/exouser/dyh']:
            data=data.replace(private_root,'<local_root>')
        target=publish/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_text(data)
        manifest[str(relative)]=dict(source_sha256=sha(source),export_sha256=sha(target))
    write(publish/'manifest.json',dict(status='sanitized_explicit_allowlist',files=manifest,private_raw_payloads_excluded=True))
    for source in publish.rglob('*'):
        if source.is_file():assert '/home/exouser/' not in source.read_text(),str(source)
    worker_exits=[r for r in (json.loads(l) for l in (root/'worker_receipts.jsonl').read_text().splitlines()) if r['event']=='exit']
    prior_releases=[]
    for path in reservation.parent.glob('attempt*/released.json'):
        if path.parent!=reservation:prior_releases.append(dict(attempt=path.parent.name,receipt_sha256=sha(path),**read(path)))
    write(root/'resource_accounting.json',dict(reservation_started_utc=lease['started_utc'],prior_reservations=prior_releases,
        worker_elapsed_seconds=sum(r.get('elapsed_seconds',0.) for r in worker_exits),
        primary_campaign_GPU_worker_allocation_seconds=sum(r.get('elapsed_seconds',0.) for r in worker_exits if r.get('gpu_worker')),
        primary_campaign_CPU_worker_seconds=sum(r.get('elapsed_seconds',0.) for r in worker_exits if not r.get('gpu_worker')),
        development_GPU_worker_wall_seconds='not comprehensively instrumented; complete exclusive allocation including development is in release_verification.json',
        definition='sum sequential child process wall allocations, including loading/warmup/CPU scoring; reservation duration reported separately; not GPU busy seconds',
        GPU_busy_seconds_available=False))
    write(root/'ready_for_release.json',dict(status='report_scoring_audits_complete',report_sha256=sha(out/'README.md'),
        publication_manifest_sha256=sha(publish/'manifest.json'),pipeline_complete_sha256=sha(root/'pipeline_complete.json')))
    # Only this exact owned holder may be released. Verify the live start identity.
    assert start_ticks(lease['pid'])==lease['pid_start_ticks']
    write(reservation/'release_requested.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        reason='LongBench full cohort/scoring/audits/report complete',root_protocol_sha256=sha(root/'protocol.json')))
    deadline=time.monotonic()+60
    while not (reservation/'released.json').exists():
        if time.monotonic()>deadline:raise RuntimeError('owned reservation release timeout; preserve receipt and inspect')
        time.sleep(.5)
    release=read(reservation/'released.json');assert release['status']=='released'
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,compute_mode,memory.used,utilization.gpu,ecc.errors.uncorrected.volatile.total','--format=csv'],text=True)
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv'],text=True)
    assert lease['original_compute_mode'].replace('_',' ').lower() in gpu.lower()
    for key in ['keeper_pid','mps_server_pid']:
        process=Path('/proc')/str(lease[key]);assert not process.exists() or start_ticks(lease[key])!=lease[key.replace('_pid','_start_ticks')],('owned process still live',key)
    write(root/'release_verification.json',dict(status='owned_reservation_released',release_receipt_sha256=sha(reservation/'released.json'),
        restored_compute_mode=release['restored_compute_mode'],exclusive_allocation_seconds=release['elapsed_seconds'],
        prior_reservation_allocation_seconds=sum(r['elapsed_seconds'] for r in prior_releases),
        total_task_exclusive_allocation_seconds=release['elapsed_seconds']+sum(r['elapsed_seconds'] for r in prior_releases),
        nvidia_smi=gpu,compute_processes=apps,not_GPU_busy_seconds=True))
    handoff=dict(status='complete_scored_audited_resource_released',source_commit=p['source_commit'],
        protocol_sha256=sha(root/'protocol.json'),primary_requests=4527,clean_full_cohort_requests=4527,
        calibration_quality_used=False,mass_reference_sparsity=reference['sparsity'],
        report=str((out/'README.md').relative_to(CANONICAL)),publication=str((publish/'manifest.json').relative_to(CANONICAL)),
        tables=str((root/'tables/attempt001').relative_to(CANONICAL)),report_sha256=sha(out/'README.md'),
        reservation_released=True,release_verification_sha256=sha(root/'release_verification.json'),supervisor_review_pending=True)
    write(root/'worker_handoff.json',handoff)
    write(root/'final_complete.json',dict(status='complete_experiment_scored_audited_resource_released',
        protocol_sha256=sha(root/'protocol.json'),report_sha256=sha(out/'README.md'),
        worker_handoff_sha256=sha(root/'worker_handoff.json'),release_verification_sha256=sha(root/'release_verification.json'),
        publication_manifest_sha256=sha(publish/'manifest.json'),primary_requests=4527,supervisor_review_pending=True))
    # Append completion facts only after scoring, full-cohort clean parity,
    # audits/reporting and verified owned release. Preserve shared dirty text.
    stamp=datetime.datetime.now(datetime.timezone.utc).isoformat()
    report_relative=str((out/'README.md').relative_to(CANONICAL))
    lines=[f'\n\n## {stamp} — DiffusionGemma LongBench503 revision002 complete; ownGPUreleased\n',
        f'Protocol{sha(root/"protocol.json")},source{p["source_commit"]};4527primary +4527clean full-cohort replays. '
        'All503IDs/seed42/thinkingON/cap8192/common128K;230middle-truncated. '
        'StageAfull503controls/mass completed before independentcount-onlyStageBcalibration. '
        f'MassreferenceS_ref={100*reference["sparsity"]:.6f}%.\n',
        'Correct/503 andactualGLOBALsparsity: '+ '; '.join(f'{r["arm"]} {r["correct"]}/503,{100*r["global_sparsity"]:.4f}%' for r in table)+'.\n',
        'CleanFULLcohortspeedup ratios(FULLW/armW): '+ '; '.join(f'{r["arm"]} {r["cohort_speedup_vs_native_FULL"]:.4f}' for r in table)+'.\n',
        'Allprimary independentofficialscoresagree;source/model/scorer/input/shard/reuse/mandatory/LOCAL/work/privacy/history/timing audits pass. '
        'FP32thresholdboundary anddevelopment-order deviations remain disclosed;noFP64maskidentity/noninferiority/seedrobustness claim. '
        'Failedattempts including oldfullD512illegaladdress/MPSrecovery preserved.\n',
        f'Report:{report_relative};tables:{str((root/"tables/attempt001").relative_to(CANONICAL))};'
        f'handoff:{str((root/"worker_handoff.json").relative_to(CANONICAL))}. '
        f'Ownlease{reservation.name} released/restored{release["restored_compute_mode"]},freshGPUreceipt:{str((root/"release_verification.json").relative_to(CANONICAL))}. '
        'Noowncomputationalworker;supervisor scientificreviewremains separate/pending.\n']
    text=''.join(lines)
    for shared in [CANONICAL/'HANDOFF.md',CANONICAL/'docs/DECISIONS.md',CANONICAL/'docs/RESULTS_LEDGER.md',root.parent/'WORKER_HANDOFF.md']:
        with shared.open('a') as f:f.write(text)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();main(a.root.resolve())
