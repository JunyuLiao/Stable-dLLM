"""Readable, sanitized release report for verified native runs."""
from pathlib import Path
import json
import sys

run, out = (Path(x) for x in sys.argv[1:])
summary=json.loads((run/'final_review/summary.json').read_bytes())
verified=json.loads((run/'postprocessing/attempt001/verification.json').read_bytes())
protocol=json.loads((run/'protocol.json').read_bytes())
q=json.loads((Path(protocol['qualification'])/'final_complete.json').read_bytes())
arms=summary['arms']

labels={
'dense_flash':'Dense Flash SDPA',
'dense_fa4':'Dense FA4',
'allkept_fa4':'All-kept sparse FA4',
'mass_top30_r4':'Mass ranking',
'blasst_cti_r4':'BLASST-CTI',
'v2_cti_r4':'Gaussian32 V2-CTI',
'cumulative_d128_r4':'Cumulative D128',
}
dense=arms['dense_flash']['statistics']['W']['mean']

lines=['# LLaDA2.2-mini RULER4K at 70% denoising sparsity','',
'130 archived RULER4K prompts, 10 per task and seed 42. Score is the official equal-task mean out of 100. '
'Sparsity pools consumed denoise tiles across all 20 layers, including mandatory tiles and every denoising call. '
'The overall rate additionally counts dense prefill and commit. Mean W and p90 W use synchronized, warmed request replays. '
'The released panel uses the prior set of prompts, which has been examined on DiffusionGemma.','',
'| Arm | RULER | Denoise skipped | Overall skipped | N / request | C / request | N / C pooled | Output T | W mean / p90 (ms) | W / Flash SDPA |',
'|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for k,a in arms.items():
 r=a['statistics']
 lines.append(f"| {labels[k]} | {a['official_score']:.2f} | {a['physical']['sparsity']:.2%}"
 f" | {a['overall_sparsity']:.2%} | {r['N']['mean']:.2f} | {r['C']['mean']:.2f} | {a['pooled_calls_per_canvas']:.2f}"
 f" | {r['T']['mean']:.1f} | {r['W']['mean']*1000:.1f} / {r['W']['p90']*1000:.1f} | {r['W']['mean']/dense:.3f}× |")

lines += ['','## Value-aware comparisons','',
'| Method | Baseline | Paired score delta, pp [95% CI] | Improved / worsened items | W ratio [95% CI] | Mean absolute paired sparsity gap, pp |',
'|---|---|---:|---:|---:|---:|']
for arm in ('v2_cti_r4','cumulative_d128_r4'):
 for ref in ('mass_top30_r4','blasst_cti_r4','dense_flash'):
  p=summary['pairs'][arm+' vs '+ref]
  sl,sh=p['score_delta_ci95']
  wl,wh=p['mean_W_ratio_ci95']
  lines.append(f"| {labels[arm]} | {labels[ref]} | {p['score_delta_pp']:+.2f} [{sl:+.2f}, {sh:+.2f}]"
  f" | {p['score_gains']} / {p['score_losses']} | {p['mean_W_ratio']:.3f} [{wl:.3f}, {wh:.3f}]"
  f" | {p['paired_sparsity_absolute_gap_pp']:.2f} |")
lines += ['','Intervals resample paired IDs within each of the 13 tasks using unrounded answer credit. '
'Intervals are unadjusted and describe this cohort. W ratios divide paired aggregate mean request times.','',
'| Method vs baseline | Item score change | n | Δ N | Δ C | Δ T | Δ W (ms) |',
'|---|---|---:|---:|---:|---:|---:|']
for contrast, groups in verified['paired_trajectories'].items():
 arm, base=contrast.split(' vs ')
 for group in ('gains','losses','ties'):
  if group in groups:
   row=groups[group]
   t=row['mean_changes']
   lines.append(f"| {labels[arm]} vs {labels[base]} | {group} | {row['n']} | {t['N']:+.2f}"
   f" | {t['C']:+.2f} | {t['T']:+.2f} | {1000*t['W']:+.1f} |")
lines += ['','Each group pairs the exact same prompts. Deltas are descriptive means within each item-credit group.','',
'## Physical work and native trajectory','',
'| Method | Denoise kept / eligible tiles (M) | Valid denoise pairs skipped | Discovery QK / PV pairs (B) | Held-call share | Mean S (ms) | Amortized S / N (ms) | EOS / cap requests |',
'|---|---:|---:|---:|---:|---:|---:|---:|']
for k,a in arms.items():
 c=a['counts']
 p=a['physical']
 held=c.get('held_layer_calls',0)/c['denoise_layer_calls']
 lines.append(f"| {labels[k]} | {p['kept_tiles']/1e6:.2f} / {p['eligible_tiles']/1e6:.2f} | {a['valid_denoise_pairs_skipped']:.2%}"
 f" | {c.get('discovery_qk_pairs',0)/1e9:.2f} / {c.get('discovery_pv_pairs',0)/1e9:.2f} | {held:.1%}"
 f" | {a['statistics']['S']['mean']*1000:.1f} | {a['amortized_S_per_N']*1000:.2f}"
 f" | {a['eos_requests']} / {a['output_cap_requests']} |")
lines += ['','Discovery PV pairs are evaluated at D32 for Gaussian32 V2-CTI and D128 for the cumulative bound. '
'The FA4 consumer runs at D128 for each retained tile. S runs from native generate entry to token decode and includes prefill, '
'commit and native denoising. S / N is an amortized generation cost.','',
'| Method | Dense prefill + commit (ms) | Discovery + selection (ms) | Support packing (ms) | Denoise consumer (ms) |',
'|---|---:|---:|---:|---:|']
for k,a in arms.items():
 span=a['audit_attention_seconds']
 def avg(*names):
  return 1000*sum(span.get(name,0) for name in names)/130
 lines.append(f"| {labels[k]} | {avg('prefill_attention','commit_attention'):.1f} | {avg('complete_discovery'):.1f}"
 f" | {avg('support_compaction'):.1f} | {avg('dense_denoise_attention','consumer_refresh','consumer_held'):.1f} |")
lines += ['','Audit CUDA event spans per request cover attention and selector dispatch. These measurements include stream gaps '
'and are collected separately from clean timing.','',
'## Official task scores','',
'| Task | '+' | '.join(labels.values())+' |',
'|---|'+'---:|'*len(labels)]
for task in sorted(arms['dense_flash']['task_scores']):
 lines.append(f"| {task} | "+' | '.join(f"{arms[k]['task_scores'][task]:.2f}" for k in labels)+" |")
lines += ['',
'## Calibrated operating points','',
'| Method | Candidates | Threshold parameter | Calibration skipped | Final skipped | Final minus calibration, pp |',
'|---|---:|---:|---:|---:|---:|']
for k,v in verified['calibrations'].items():
 lines.append(f"| {labels[k]} | {v['trials']} | {v['parameter']:.7g} | {v['calibration_sparsity']:.2%}"
 f" | {v['final_sparsity']:.2%} | {v['final_drift_pp']:+.2f} |")
lines += ['','Calibration uses only physical counts from 26 disjoint prompts after Stage A freezes the measured mass reference. '
'BLASST’s parameter is its log offset before subtraction of log KV length.','',
'## Development kernel checks','',
'| Method | Mean reference discovery span (µs) | Mean optimized discovery span (µs) |',
'|---|---:|---:|']
for key,t in q['optimized_refresh_mean_seconds'].items():
 lines.append(f"| {labels[key.removesuffix('_refresh')]} | {t['baseline']*1e6:.1f} | {t['optimized']*1e6:.1f} |")
lines += ['','Development CUDA event spans use the 13 separate development prompts. Each span covers discovery and selection at a refresh. '
'Measured spans are diagnostic and exclude support packing and attention consumption. '
'The main report retains these components and full attention-route spans separately from request timing.','',
'[Frozen protocol](../../protocol.json) · [Per-task, timing and work tables](../../final_review/summary.json) · '
'[Independent verification](../../postprocessing/attempt001/verification.json) · [Completion](../../final_complete.json)']
out.parent.mkdir(parents=True,exist_ok=True)
with out.open('x') as f:
 f.write('\n'.join(lines)+'\n')
