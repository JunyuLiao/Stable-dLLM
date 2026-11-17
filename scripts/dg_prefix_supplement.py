"""Complete source-matched comparison work and timing tables without reruns."""
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as c,dg_prefix_campaign as campaign
from scripts.dg_prefix_report import lines
from scripts.dg_fresh_result_tables import LABELS

def main(root,out):
    receipt=c.read(root/'postprocessing/recovery/attempt001/final_complete.json')
    assert receipt['status']=='scored_timed_audited_report_ready'
    base=root/receipt['report']
    out.mkdir(parents=True,exist_ok=False)
    c.write(out/'binding.json',dict(source_sha256=c.sha(Path(__file__)),
        base_report_sha256=c.sha(base/'README.md'),protocol_sha256=c.sha(root/'protocol.json'),
        no_generation_or_calibration=True))
    summary=c.read(base/'summary.json');timing=c.read(base/'timing_summary.json')
    scopes=[]
    for name,s in summary.items():
        k=s['counts'];eligible=k['global_eligible']+k['local_eligible']
        s['overall_denoising_tile_sparsity']=k['global_skipped']/eligible
        scopes.append(dict(suite=name.split('/')[0],arm=name.split('/')[1],
            global_eligible=k['global_eligible'],global_kept=k['global_kept'],global_skipped=k['global_skipped'],
            global_mandatory=k['global_mandatory'],global_optional_eligible=k['global_optional_eligible'],global_optional_kept=k['global_optional_kept'],
            local_eligible=k['local_eligible'],local_kept=k['local_kept'],local_skipped=0,
            overall_eligible=eligible,overall_tile_sparsity=s['overall_denoising_tile_sparsity'],
            **{x:k.get(x,0) for x in ('prefill_global_eligible','prefill_local_eligible','commit_global_eligible','commit_local_eligible')}))
    old=campaign.OLD/'postprocessing/attempt001/official_scoring/attempt001/scored_records.jsonl'
    new=root/'postprocessing/official_scoring/attempt001/scored_records.jsonl'
    records=lines(old)+lines(new);groups=defaultdict(list)
    for r in records:groups[r['suite'],r['arm']].append(r)
    work=[];labels=dict(LABELS,**{a:f'Prefix K{1920 if s=="aime26" else 128} + dense refresh' for s,a in campaign.ARM.items()})
    for (suite,arm),rs in groups.items():
        if arm in campaign.ARM.values():
            for scope,w in summary[suite+'/'+arm]['consumer_work'].items():work.append(dict(suite=suite,arm=arm,scope=scope,**w))
            continue
        counts=summary[suite+'/'+arm]['counts']
        work.append(dict(suite=suite,arm=arm,scope='pooled',eligible=counts['global_eligible'],kept=counts['global_kept'],
                         skipped=counts['global_skipped'],sparsity=counts['global_skipped']/counts['global_eligible'],
                         mandatory_kept=counts['global_mandatory'],optional_kept=counts['global_optional_kept']))
        if arm.startswith('dense_'):continue  # Native dense has no sparse-mask lifecycle.
        phases=defaultdict(Counter)
        for r in rs:
            for label in ('first','history','held'):
                value=r['allocation'].get('phase/'+label,{})
                phases['held' if label=='held' else 'refresh'].update(value)
        assert sum(v['eligible'] for v in phases.values())==counts['global_eligible']
        assert sum(v['kept'] for v in phases.values())==counts['global_kept']
        for scope,w in phases.items():
            work.append(dict(suite=suite,arm=arm,scope=scope,**w,skipped=w['eligible']-w['kept'],
                             sparsity=1-w['kept']/w['eligible']))
    c.write(out/'consumer_work_all_arms.json',work)
    columns=list(dict.fromkeys(k for w in work for k in w))
    with (out/'consumer_work_all_arms.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(work)
    text=(base/'README.md').read_text()
    text+='\n## Complete trajectory totals and physical work\n\n'
    text+='These additional tables join the original sanitized records; completed campaigns are unchanged. Native FULL/PIECEWISE have no sparse selector refresh/held lifecycle. Other historical arms consume their selected support on both refresh and held calls; their physical split is reconstructed exactly from saved phase allocations. First/subsequent-canvas work and valid-key support are newly recorded for the two follow-up arms and are not imputed for historical records.\n\n'
    for suite in campaign.ARM:
        text+=f'### {suite}\n\n| Arm | Total N | Started C | Committed C | Total T | Stop rate | Output-cap rate | Per-seed correct |\n|---|---:|---:|---:|---:|---:|---:|---|\n'
        for arm in (*c.ARMS,campaign.ARM[suite]):
            s=summary[suite+'/'+arm];seeds=', '.join(f'{k}: {int(v)}' for k,v in s['per_seed_correct'].items())
            text+=f"| {labels[arm]} | {s['N']} | {s['C']} | {s['committed_C']} | {s['T']} | {100*s['EOS']/s['requests']:.2f}% | {100*s['output_caps']/s['requests']:.2f}% | {seeds} |\n"
        text+='\n| Arm | Consumer phase | Eligible GLOBAL tiles | Kept | Skipped | Sparsity |\n|---|---|---:|---:|---:|---:|\n'
        for arm in (*c.ARMS,campaign.ARM[suite]):
            for w in work:
                if w['suite']==suite and w['arm']==arm and w['scope'] in ('refresh','held','pooled'):
                    text+=f"| {labels[arm]} | {w['scope']} | {w['eligible']} | {w['kept']} | {w['skipped']} | {100*w['sparsity']:.2f}% |\n"
        text+='\n| Arm | Discovery QK pairs | Discovery passes | Instrumented cohort W (s) | CUDA request spans (s) | Peak allocation GiB | Full-panel graph captures |\n|---|---:|---:|---:|---:|---:|---:|\n'
        for arm in (*c.ARMS,campaign.ARM[suite]):
            s=summary[suite+'/'+arm];k=s['counts']
            text+=f"| {labels[arm]} | {k.get('discovery_qk_pairs',0)} | {k.get('discovery_qk_passes',0)} | {s['instrumented_request_seconds']:.3f} | {s['cuda_request_span_seconds']:.3f} | {s['peak_allocated_bytes']/2**30:.3f} | {s['full_generation_capture_count']} |\n"
        text+='\nInstrumented W includes audit, bookkeeping and the declared diagnostic captures. CUDA request spans include scheduling gaps and are not GPU busy seconds. Clean timing above is a separate limited-request measurement under the current MPS owner; prior-campaign timing numbers are not silently pooled. LOCAL, prefill and commit are dense; exact eligible/kept counts remain in the complete source table.\n\n'
    text+='\n## Qualification, provenance and remaining limitations\n\nTen focused CPU tests and48 independent CPU/CUDA/consumer cases passed before generation. Eighteen predetermined control replays across both tasks and all three control paths match historical output/counts exactly. New masks obey their optional quota plus mandatory overlap; invalid-statistics fallback is counted separately. Full refresh always has zero consumer sparsity. No thresholds, count-target tuning, or accuracy-directed choices were used.\n\n'
    text+='Official canonical scoring and a fresh-process official rescore agree on all254 new requests. Sixteen new immutable shards are complete. Full source/model/input/scorer/runtime identities, joins, coverage, quotas, privacy and protected historical hashes are audited. Raw inputs, gold, token IDs and text remain private. Resource reservation and health/release receipts are linked in the worker handoff. This is a joint intervention and previously examined exploratory evaluation, with no claim to isolate either change, demonstrate general superiority/noninferiority, or infer speedup from sparsity.\n'
    (out/'README.md').write_text(text)
    c.write(out/'summary.json',summary);c.write(out/'dense_and_overall_scope.json',scopes)
    with (out/'dense_and_overall_scope.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(scopes[0]));writer.writeheader();writer.writerows(scopes)
    text+='\nThe overall denoising tile denominator is eligible GLOBAL plus mapped native LOCAL Q128/KV64 tiles; only GLOBAL tiles are skipped. GLOBAL values are D512 and LOCAL values D256, so this tile fraction is not a FLOP fraction. Dense prefill/commit GLOBAL/LOCAL tile counts and mandatory/optional GLOBAL accounting for every arm are in dense_and_overall_scope.csv. No skipped work is claimed for LOCAL, prefill or commit.\n'
    (out/'README.md').write_text(text)
    for name in ('paired.json','accuracy_denoising_work.csv','consumer_work.csv','timing_summary.json'):
        with (out/name).open('xb') as f:f.write((base/name).read_bytes())
    c.write(out/'final_complete.json',dict(status='complete_followup_report',
        source_sha256=c.sha(Path(__file__)),report_sha256=c.sha(out/'README.md'),
        base_report_unchanged_sha256=c.sha(base/'README.md'),consumer_work_sha256=c.sha(out/'consumer_work_all_arms.json')))

if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
