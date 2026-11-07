"""Readable tables from already audited immutable follow-up evidence."""
from __future__ import annotations
import argparse,csv,json,hashlib
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.multimodel_followups import read,write,sha

LABEL={'dense_native':'Native dense','allkept_fa4':'All-kept FA4',
       'mass_topk_reuse_r4':'V31','mass_topk_k512_reuse_r4':'V31 K512',
       'value_v3a_singleton_reuse_r4':'V3a','value_v3a_singleton_k512_reuse_r4':'V3a K512',
       'value_v2_current_tile_init_gaussian32_reuse_r4':'V2-CTI',
       'blasst_aggressive_inverse_length_reuse_r4':'BLASST',
       'blasst_aggressive_current_tile_init_inverse_length_reuse_r4':'BLASST-CTI',
       'value_v2_current_tile_init_cgate_gaussian32_reuse_r4':'C-gated V2-CTI'}


def csv_write(path,records):
    fields=list(dict.fromkeys(k for r in records for k in r))
    with path.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(records)


def publish(root):
    assert read(root/'final_publication_audit.json')['status']=='pass'
    out=root/'publication001';out.mkdir(exist_ok=False)
    comparison=read(root/'analysis001/comparison.json');summary=read(root/'analysis001/summary.json')
    records=[];human=[];calibration=[];pairs=[]
    for key,arms in comparison.items():
        model,suite=key.split('/')
        for arm,x in arms.items():
            row={'model':model,'benchmark':suite,'method':LABEL[arm],
                 'reference_scope':'fresh_matched' if (model,suite)==('trado','aime26') else 'historical_baseline' if arm not in
                 ('blasst_aggressive_current_tile_init_inverse_length_reuse_r4','value_v2_current_tile_init_cgate_gaussian32_reuse_r4') and suite!='longbench_v2' else 'current_followup_or_preserved_longbench'}
            row.update({k:v for k,v in x.items() if k not in ('counts','humaneval_diagnostics') and not isinstance(v,(dict,list))})
            records.append(row)
            if 'humaneval_diagnostics' in x:human.append(dict(model=model,method=LABEL[arm],requests=x['requests'],full_credit=x['full_credit'],**x['humaneval_diagnostics']))
    for key,x in summary.items():
        variant,model,suite=key.split('/');cal=x['calibration']
        calibration.append({'model':model,'benchmark':suite,'variant':variant,'parameter_name':cal['parameter_name'],
            'parameter':x['parameter'],'calibration_sparsity':cal['sparsity'],'full_sparsity':x['consumer_sparsity'],
            'calibration_target_met':cal['target_reached'],'full_target_met':x['target_reached'],
            'calibration_candidates':len(cal['trials']),'calibration_transductive':x['calibration_transductive'],
            'lambda_min':x.get('lambda_min'),'lambda_max':x.get('lambda_max'),
            'eligible_tiles':x['eligible_tiles'],'kept_tiles':x['kept_tiles'],'skipped_tiles':x['skipped_tiles'],
            'discovery_qk_pairs':x['discovery_qk_pairs'],'projected_value_tokens':x['projected_value_tokens'],
            'instrumented_generation_seconds':x['instrumented_gpu_seconds'],'worker_gpu_ownership_seconds':x['gpu_ownership_seconds'],
            'calibration_generation_seconds':sum(t['generation_gpu_seconds'] for t in cal['trials']),
            'native_safety_cap_canvases':x['native_safety_cap_canvases'],'native_safety_cap_rate':x['native_safety_cap_rate']})
    for key,arms in read(root/'analysis001/paired.json').items():
        for arm,contrasts in arms.items():
            for reference,x in contrasts.items():pairs.append({'model_benchmark':key,'method':LABEL[arm],'reference':LABEL[reference],
                'delta_pp':100*x['accuracy_delta'],'ci95_low_pp':100*x['ci95'][0],'ci95_high_pp':100*x['ci95'][1],
                'problem_clusters':x['problem_clusters'],'bootstrap_resamples':10000})
    csv_write(out/'all_methods.csv',records);csv_write(out/'calibration_work.csv',calibration)
    csv_write(out/'humaneval_diagnostics.csv',human);csv_write(out/'paired_intervals.csv',pairs)
    setup=[]
    for model in ('llada22','trado'):
        for suite in ('aime26','humaneval','ruler128k' if model=='llada22' else 'ruler32k','longbench_v2'):
            setup.append({'model':model,'benchmark':suite,'problems':30 if suite=='aime26' else 164 if suite=='humaneval' else
                (395 if model=='llada22' else 180) if suite=='longbench_v2' else 130,
                'seeds':'42/43/44' if suite=='aime26' else '42','cap':(32768 if model=='llada22' else 2000) if suite=='aime26' else
                (1024 if model=='llada22' else 2000) if suite=='humaneval' else 128,
                'native_canvas_tokens':32 if model=='llada22' else 4,'max_model_context_tokens':131072 if model=='llada22' else 32768,
                'prompt_truncated_items':(99 if model=='llada22' else 64) if suite=='longbench_v2' else 0,
                'calibration_prompts':13 if suite.startswith('ruler') else (12 if model=='llada22' else 6) if suite=='longbench_v2' else 6})
    csv_write(out/'setup.csv',setup)
    lines=['# Follow-up results: BLASST, CTI and native C-gate','',
        '**Complete:** 18 variant panels / 3,261 requests, plus 180 fresh TraDo AIME controls. Official scoring and final audits passed. H100 idle after completion. These are previously examined exploratory cohorts.','',
        '## Accuracy across all benchmarks','',
        'Percentages below are official scores. RULER uses fractional credit. “Fresh” TraDo AIME controls replace the old controls for these two new variants; old AIME methods remain in a separate historical table.','',
        '| Model / benchmark | Native dense | All-kept FA4 | V31 | V3a | V2-CTI | BLASST | BLASST-CTI | C-gated V2-CTI |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key,arms in comparison.items():
        vals={LABEL[a].replace(' K512',''):f"{100*x['accuracy']:.2f}" for a,x in arms.items()}
        lines.append('| '+key+(' (fresh controls)' if key=='trado/aime26' else '')+' | '+' | '.join(vals.get(k,'—') for k in
            ('Native dense','All-kept FA4','V31','V3a','V2-CTI','BLASST','BLASST-CTI','C-gated V2-CTI'))+' |')
    lines+=['','## New variants: trajectory, accuracy and achieved sparsity','',
        '`N` = denoising calls, `C` = canvases, `T` = generated tokens, including EOS. Values below are per request except pooled N/C. `†` marks full sparsity outside the frozen target band. Full integer totals, full-credit counts, EOS/cap counts and rates are in [all_methods.csv](all_methods.csv).','',
        '| Model | Benchmark | Variant | Score | Full credit | N/request | C/request | N/C | T/request | Cal. sparsity | Full sparsity | EOS / output cap |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    vlabel={'blasst':'BLASST','blasst_cti':'BLASST-CTI','cgate_v2_cti':'C-gated V2-CTI'}
    for key,x in summary.items():
        v,m,s=key.split('/');mark='' if x['target_reached'] else '†'
        lines.append(f"| {m} | {s} | {vlabel[v]} | {100*x['accuracy']:.2f}% | {x['full_credit']}/{x['requests']} | {x['N_per_request']:.2f} | {x['C_per_request']:.2f} | {x['N_per_C']:.3f} | {x['mean_output_tokens']:.1f} | {100*x['calibration']['sparsity']:.3f}% | {100*x['consumer_sparsity']:.3f}%{mark} | {x['finished']} / {x['caps']} |")
    lines+=['','Targets: 48–52% on AIME/HumanEval/RULER; 97.5–98.5% on LongBench. Every threshold was calibrated independently from counts. Five full-panel misses are retained: all three LLaDA non-LongBench C-gate cells and TraDo AIME/HumanEval C-gate. LLaDA AIME calibration itself missed (closest 46.142%); the other four drifted after calibration. These cells are not matched-sparsity comparisons.','',
        'LongBench V31/V3a use K512. Actual LLaDA sparsity is 99.443%/99.441%, versus approximately 98% for the new online variants; TraDo fixed-budget sparsity is 97.988%/97.971%. The LLaDA comparison is an approximate operating-point comparison, not equal physical work.','',
        '## Interpretation','',
        '- BLASST-CTI avoids the original BLASST short-output collapse on LLaDA: AIME 33/90 versus 0/90; HumanEval 128/164 versus 2/164, with mean output 233.5 versus 32.5 tokens. CTI and independent recalibration changed together; this is not a fixed-threshold causal ablation.','',
        '- LLaDA HumanEval BLASST-CTI improves over V31 by +27.44 pp (paired question 95% CI [19.51, 35.98]), but remains below all-kept FA4 by −6.10 pp [−11.59, −0.61]. HumanEval substantive functions: 160/164 for BLASST-CTI, 151/164 for C-gated V2-CTI; syntax errors 3/5.','',
        '- TraDo LongBench BLASST-CTI scores 83/180 versus V31 76/180: +3.89 pp [0.56, 7.78]. LLaDA LongBench BLASST-CTI 140/395 remains below V31 145/395 by −1.27 pp [−3.80, 1.27], at different achieved sparsities.','',
        '- Native C-gate does not show a consistent improvement over preserved V2-CTI across these cells. Its sparsity misses prevent several matched-work conclusions. The question-cluster intervals are exploratory and unadjusted for multiple comparisons; nonsignificance is not noninferiority.','',
        '## Exact setup','',
        '| Benchmark | LLaDA2.2-mini | TraDo-8B-Instruct | Seeds | Output cap LLaDA / TraDo | Scoring |',
        '|---|---|---|---|---|---|',
        '| AIME26 | 30 questions × 3 seeds | Same | 42/43/44 | 32,768 / 2,000 | Existing official numeric exact |',
        '| HumanEval | All 164 | Same | 42 | 1,024 / 2,000 | Existing complete-function extraction and isolated official tests |',
        '| RULER | 130 at 128K | 130 at 32K | 42 | 128 / 128 | 10/task across 13 tasks; official fractional credit |',
        '| LongBench v2 | 395 official Short + Medium | 180 official Short | 42 | 128 / 128 | Existing official zero-shot prompt and answer extraction |','',
        'Model revisions: LLaDA `e4f77d25ab5ca86f2223c6cdc6a72b887e20c8a5`, TraDo `2d37bd3ebb743a62a3bfecc4cd27b92cf396c5a7`. Numerical snapshots `224f8f11` / `8c0d14b0`; original Python 3.12.13 / torch 2.13.0+cu130 / Triton 3.7.1 and pinned per-model Transformers compatibility. All 37 checkpoint files verified.','',
        'LLaDA native block32/steps32, M2T confidence0.5, editing threshold0, max_post_steps16, temperature0, native EOS/structural edits/loop escape, safety cap1000calls/canvas. TraDo native block4/steps4, temperature1/top-k0/top-p1, dynamic confidence0.9 and native EOS. No proposal, acceptance, re-noising, editing, EOS or stopping changes.','',
        'All denoising layers (20 LLaDA, 36 TraDo), Q128/KV64, full-D128 pinned FA4 sparse consumer, dense prefill/commit, four-call cross-step map reuse, no cross-canvas carry. Native dense uses original SDPA; all-kept FA4 exposes the consumer difference. Yuhan’s inherited map-reuse machinery and the value-direction selectors remain separate provenance.','',
        'LongBench keeps the existing middle truncation and chat wrapper with a128-token output reserve: LLaDA99/395 truncated (2Short,97Medium), TraDo64/180. Same exact prepared prompt hashes, groups, contexts and scorer across methods. No Long group is tested.','',
        'BLASST: preceding maximum over every seen tile, including skipped tiles; strict skip and retained ties; lambda(L)=exp(log_kappa)/L, lambda may exceed1. BLASST-CTI first computes/retains current tiles and seeds per-row maximum, then scans remaining prefix oldest-to-newest; missing current-row support retains its first valid prefix. This is a separate order-dependent variant.','',
        'C-gated V2-CTI retains current-tile initialization, Gaussian32 preserve-mass recurrence and reuse. Exact native completed-call accepted/transfer masks and confidence feed causal q/r/u state; beta3,tau2.5,gamma0.65, first-call maximum weight4. Row weights multiply V2 risk before Q128 maximum aggregation. Canvas/structural edits reset position history.','',
        'Count-only calibration: six fixed prompt-length strata for AIME/HumanEval;13 independent RULER dev items (seed142);six frozen strata per LongBench group (12LLaDA/6TraDo). Short-task and LongBench calibration are transductive on previously examined prompts. Up to10candidates, closest pooled physical tile count, no accuracy/parseability/output-length selection or full-panel target retry.','',
        '## Controls, accounting and audit files','',
        'TraDo AIME old all-kept could not replay despite identical model/runtime/prompt/seed/cap identity: two fresh native repeats match at1164tokens,N469,C292 versus old1439,N563,C361. Cause unresolved. User approved new90native-dense+90all-kept controls; both new variants replay the fresh all-kept record exactly. New controls score9/90 and6/90. Old AIME references are preserved separately, without exact matched-trajectory comparisons.','',
        'Sparsity = pooled skipped/eligible physical denoising-consumer tiles, including mandatory and held maps. Selector discovery and dense prefill/commit are excluded and reported separately. Calibration/achieved thresholds,lambda ranges,eligible/kept/skipped counts,QK pairs,projection work and GPU seconds: [calibration_work.csv](calibration_work.csv). Instrumented generation seconds and worker GPU ownership seconds are distinct; no clean latency/speedup claim. All new LLaDA cells recorded zero1000-call safety-cap canvases; old arms without instrumentation remain null.','',
        '23focused CPU tests, native observer AST/RNG replay, independent CPU/CUDA masks for both BLASST orders and weighted V2 recurrence, FP32 masked-attention consumer checks, exact model/benchmark all-kept replay (fresh authorized TraDo AIME exception), complete shard/hash joins, calibration reconstruction, all-layer work, privacy/fairness/scorer audits and769protected historical hashes pass. Failed attempts and stopped DiffusionGemma preserved. Health polling every900seconds during execution, no driver failures and no overlapping generation workers in recorded checks.','',
        '- [All methods: full accuracy/count/trajectory/EOS/work statistics](all_methods.csv)','- [Calibration, thresholds, physical work and GPU accounting](calibration_work.csv)',
        '- [HumanEval extraction, syntax and substantive functions](humaneval_diagnostics.csv)','- [Paired question-cluster intervals](paired_intervals.csv)',
        '- [Model/benchmark setup](setup.csv)','- [Complete final audit](../final_publication_audit.json)','- [Historical TraDo AIME references](../historical_trado_aime_references.json)','']
    (out/'README.md').write_text('\n'.join(lines))
    write(out/'receipt.json',{'status':'pass','source_sha256':sha(Path(__file__)),'final_audit_sha256':sha(root/'final_publication_audit.json'),
        'files':{p.name:sha(p) for p in out.iterdir() if p.is_file()},'no_new_generation_or_scoring':True})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();publish(a.root.resolve())
