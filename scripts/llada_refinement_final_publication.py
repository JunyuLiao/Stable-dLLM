"""Render source-reviewed, reduced-scope results without changing generation evidence."""
import argparse,csv,json
from pathlib import Path
from scripts import llada_refinement_campaign as c

LABELS={'dense_flash':'Dense Flash','allkept_fa4':'All-kept FA4','v2_cti':'V2-CTI',
 'blasst_cti':'BLASST-CTI','cgate_v2_cti':'Native C-gated V2-CTI','v2_cti_length':'Length-adapted V2',
 'v2_cti_retained':'Retained-support V2','blasst_cti_value':'BLASST × value',
 'cgate_v2_cti_early2':'C-gate + early history refresh'}


def run(root,review):
    assert c.read(review/'review_complete.json')['status']=='complete'
    x=c.read(review/'summary.json');paired=c.read(review/'paired.json');audit=c.read(review/'audit.json')
    out=review/'publication001';out.mkdir(exist_ok=False)
    lines=['# Final review: LLaDA2.2-mini value-method refinement','',
      'All authorized panels are complete: nine HumanEval arms (1,476 requests) and seven AIME26 arms (630 requests), totaling2,106requests. The worker recorded the user instruction to stop AIME after retained-support V2; BLASST×value and early-refresh C-gate were cancelled before generation on AIME. Their HumanEval panels remain complete.','',
      '**Conclusion:** Native C-gated V2-CTI is strongest among tested sparse HumanEval arms (137/164); length adaptation reaches135/164. BLASST-CTI is strongest among tested sparse AIME arms (33/90). No tested refinement demonstrates a consistent improvement across both tasks. These are previously examined exploratory cohorts, with unadjusted paired intervals and several unmatched-sparsity cells.','']
    for suite,label in [('aime26','AIME26:30questions×3seeds'),('humaneval','HumanEval:164questions')]:
        lines+=['## '+label,'','| Method | Correct | Accuracy | Calibration → full sparsity | N/request | C/request | N/C | Tokens/request | EOS / cap |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for arm in c.ARMS:
            if suite+'/'+arm not in x:continue
            r=x[suite+'/'+arm];mark='†' if r['target_met'] is False else ''
            sp=f'{100*r["calibration_sparsity"]:.2f}% → {100*r["consumer_sparsity"]:.2f}%{mark}' if r['calibration_candidates'] else '0%'
            lines.append(f'| {LABELS[arm]} | {r["full_credit"]}/{r["requests"]} | {100*r["accuracy"]:.2f}% | {sp} | {r["N_per_request"]:.2f} | {r["C_per_request"]:.2f} | {r["N_per_C"]:.3f} | {r["mean_output_tokens"]:.1f} | {r["finished"]}/{r["caps"]} |')
        lines.append('')
    lines+=['†Outside48–52% full-panel target: AIME V2 56.95%,C-gate44.93%,retained-support52.44%;HumanEval V2 54.46%. All calibrations reached48–52%; final drift is retained without retuning. These cells cannot support an exact matched-sparsity claim. N=denoising forwards,C=canvases,T=output tokens. All16panels have zero native1000-call safety-cap canvases.','',
       '## What changed and what the native results establish','',
       '- **Length adaptation:** tau(L)=theta*256/L, leaving the preserve-mass recurrence and reuse unchanged. HumanEval124→135correct, with more consumer work (54.46→49.71%sparsity). AIME26→25correct while N/request rises1200.13→1769.06(+47.4%). It makes allocation much more uniform without establishing an accuracy benefit on AIME. In AIME contexts8192–16383tokens, sparsity falls68.51→51.65%,close to BLASST53.08%; for256–511tokens it rises3.52→28.34%,close to BLASST30.86%. Comparable length allocation is therefore insufficient by itself to match BLASST accuracy.',
       '- **Retained-support recurrence:** skipped mass no longer enters the running denominator; the projected selector state follows the retained support consumed by FA4. It changes neither EOS nor the consumer. HumanEval124→128,AIME26→28, but AIME N/request rises43.2%. The paired gains are uncertain; it does not outperform BLASST in these panels. Fixing a surrogate mismatch does not guarantee preservation of final dense output or task quality.',
       '- **BLASST×value:** exp(maximum_gap)*(1+min(normalized_value_discrepancy,2)), with retained-support value state, current-first initialization and all-seen maximum updates. HumanEval128→130correct,9paired gains/7losses; +1.22pp CI[-3.66,+6.10]. Its implementation performs two QK discovery passes,15.05B total QK pairs versus7.15B for BLASST. AIME was cancelled, so no cross-benchmark conclusion.',
       '- **Native C-gate:** causal confidence/acceptance/stability weights multiply row risk before Q128 aggregation. The primary first/reset weight4 and sampler remain unchanged. Recalibrated HumanEval137correct at49.20%sparsity, but AIME22correct at44.93%sparsity, despite retaining more than V2. It is not a consistently useful protection policy across these tasks.',
       '- **Early history refresh:** add a selection at call2 after canvas/edit reset while retaining regular four-call refresh. On HumanEval it lowers the share of uniform-weight4 selection events from81.36% to46.10%, but accuracy falls137→130(5gains/12losses) and QK discovery rises6.96B→12.07B(+73.4%). This revision did not help; AIME was cancelled.','',
       '## Paired accuracy differences','',
       '| Benchmark | Comparison | Difference | 95% question-cluster interval | Gains / losses |',
       '|---|---|---:|---:|---:|']
    comparisons=[('aime26','blasst_cti','v2_cti'),('aime26','v2_cti_length','v2_cti'),('aime26','v2_cti_retained','v2_cti'),
       ('aime26','cgate_v2_cti','blasst_cti'),('humaneval','cgate_v2_cti','v2_cti'),('humaneval','v2_cti_length','v2_cti'),
       ('humaneval','v2_cti_length','blasst_cti'),('humaneval','blasst_cti_value','blasst_cti'),('humaneval','cgate_v2_cti_early2','cgate_v2_cti')]
    for suite,a,b in comparisons:
        r=paired[suite+'/'+a+'/'+b]
        lines.append(f'| {suite} | {LABELS[a]} − {LABELS[b]} | {100*r["accuracy_delta"]:+.2f}pp | [{100*r["ci95"][0]:+.2f},{100*r["ci95"][1]:+.2f}]pp | {r["gains"]}/{r["losses"]} |')
    lines+=['','AIME has30independent question clusters, grouping42/43/44; request-level gains/losses are not independent trials.10,000bootstrap draws,seed738. Wide AIME intervals do not establish equivalence or noninferiority.','',
       '## HumanEval completeness','',
       '| Method | Substantive function | Syntax error | Docstring-only |',
       '|---|---:|---:|---:|']
    for arm in c.ARMS:
        r=x['humaneval/'+arm]['humaneval_diagnostics'];lines.append(f'| {LABELS[arm]} | {r["substantive_function"]}/164 | {r["syntax_error"]} | {r["docstring_only"]} |')
    lines+=['','## Diagnostic interpretation','',
       'Six previously examined requests, three per task;114same-Q/K/V layer states from all-kept trajectories at layers0/9/19,canvases1/4,calls1–4. Actual-policy threshold sweeps choose by tile count only; diagnostic per-head thresholds are not deployed end-to-end policies. Preserve-mass V2 versus BLASST at exactly matched per-head counts: HumanEval648/720matched cases,IoU.9869,mean output error/valueRMS.03284 versus.03195,retained mass92.85% versus93.06%;AIME1072/1104,IoU.9983,error.006393 versus.006388. BLASST has a small HumanEval error edge on this sample; near-identical masks do not establish accuracy equivalence. Early all-kept-path states underrepresent long native trajectories, and the diagnostic does not prove the causal origin of benchmark gaps.','',
       'Preserve-mass state is selector-only on both refresh and reuse; FA4 recomputes ordinary masked attention. Equal-mass tile means0(current),0(skipped),3(retained) yield surrogate/dense1but retained-only1.5: zero local skip error is insufficient after later tiles change the retained output. Retained-support V2 aligns this projected state with the consumer, but is still a local greedy rule. Gaussian32 can miss full-dimensional directions. The results do not establish that value information is useless or that BLASST is intrinsically optimal.','',
       'Use corrected diagnostic analysis/attempt003. The earlier mass-ranking CPU control mishandled padded rows; its failed result and the separate API/sandbox-start failures remain preserved. The other1,344diagnostic records are unchanged. None of these CPU corrections changed generation sources.','',
       '## Setup and audit','',
       'LLaDA2.2-mini revisione4f77d25ab5ca86f2223c6cdc6a72b887e20c8a5; numerical snapshot224f8f11; frozen sourceefd3cee2,CPUdiagnostic-only recoverycc1c2996/binding1222dfe9. AIME30×seeds42/43/44,output cap32768;HumanEval164seed42,cap1024. Official numeric exact/isolated functional scorers. Native block32,steps32,M2T.5,T2T0,max_post_steps16,temperature0,EOS,structural edits and loop escape unchanged.','',
       'All20denoising layers,Q128/KV64,full-D128 pinnedFA4consumer,dense prefill/commit,four-call reuse,no cross-canvas carry. Early2arm adds a selection only. DenseFlash explicitly pins native SDPA Flash; it is not the old automatic-backend dense control. All arms use the same reserved exclusive-process/private-MPS configuration. Yuhan inherited map reuse and Junyu value-direction methods remain separate provenance.','',
       'Six count-only prompt-length-stratified development items per sparse cell,seed42,at most8candidates,independent thresholds; no gold/correctness/parseability/output-length tuning and no final sparsity retry. Calibration is transductive. Per-request,context-length,layer/head,phase and tile-position allocation is retained. Pooled sparsity weights large-work trajectories; it is not mean request sparsity.','',
       f'Independent review passed:2,106official scores exactly reproduce the worker/partial scores;128complete shards;{audit["source_files_checked"]}source fingerprints;model-file identity stats;20CPUtests;80CUDA/mask/FP32checks;native replay gates;private output/count/prompt/seed/cap joins;calibration reconstruction;allocation totals;{audit["historical_files_unchanged"]}historical hashes unchanged. A full extra read-only historical replay comparison confirms164/164HumanEval and90/90AIMEall-kept output/count identities. No generation failures.','',
       f'Automatic reservation health log:{audit["health"]["checks"]}checks through{audit["health"]["last"]},maximum gap{audit["health"]["max_gap_seconds"]:.2f}s;zero driver-failure strings or multiple compute clients. The execution worker checked interactively hourly, while the holder maintained the requested900sautomatic schedule.','',
       'The report corrects discovery accounting by adding the hybrid’s separately recorded second QK pass. GPUseconds are instrumented request/generation accounting, not clean GPUbusy time or end-to-end latency comparisons. Deferred telemetry and compilation are not isolated as clean timings. No speedup is inferred from sparsity, N or these timings.','',
       'All failed/historical/stopped scopes remain untouched. GPU reservation is released only after this report and audit are complete; see resource_release.json for the final receipt.','',
       '- [Full numeric table: totals, calibration, thresholds, work, GPU accounting](../results.csv)',
       '- [Paired intervals](../paired.json)',
       '- [Fine-grained allocation](../allocation.json)',
       '- [Fixed prompt terciles](../prompt_terciles.json)',
       '- [Independent audit](../audit.json)',
       '- [Independent official score replay](../scorer_replay.json)','']
    (out/'README.md').write_text('\n'.join(lines))
    c.write(out/'publication_receipt.json',dict(status='pass',source_sha256=c.sha(Path(__file__)),
        report_sha256=c.sha(out/'README.md'),review_receipt_sha256=c.sha(review/'review_complete.json'),
        runtime_artifacts_unchanged=True,scope_requests=2106,unrun_AIME_cells_explicit=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('review',type=Path);x=p.parse_args();run(x.root.resolve(),x.review.resolve())
