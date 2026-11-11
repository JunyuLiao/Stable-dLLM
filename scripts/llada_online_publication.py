"""Sanitized complete tables for supervisor review; historical files stay immutable."""
import argparse,csv,json,statistics,hashlib
from pathlib import Path
from collections import defaultdict
from scripts import llada_online_study as c


def run(base,out):
    assert c.read(base/'final_audit/attempt001/audit.json')['status']=='pass'
    out.mkdir(parents=True,exist_ok=False)
    old=c.read(c.REVIEW/'summary.json');oldrows=c.rows(c.REVIEW/'scored_records.jsonl')
    tables=[];perquestion=[];paired={};cal={};quality={};inputs={}
    for key,s in old.items():
        suite,arm=key.split('/')
        if arm not in c.CONTROLS and arm!='v2_cti_retained':continue
        tables.append(dict(benchmark=suite,arm=arm,scope='qualified_preserved_reference',requests=s['requests'],correct=s['full_credit'],
            accuracy=s['accuracy'],N=s['N'],C=s['C'],T=s['T'],N_per_request=s['N_per_request'],C_per_request=s['C_per_request'],
            N_per_C=s['N_per_C'],tokens_per_request=s['mean_output_tokens'],sparsity=s['consumer_sparsity'],
            mean_request_sparsity=s['mean_request_sparsity'],eligible_tiles=s['eligible_tiles'],kept_tiles=s['kept_tiles'],
            skipped_tiles=s['skipped_tiles'],EOS=s['finished'],caps=s['caps'],calibration_sparsity=s['calibration_sparsity'],
            parameter=s['parameter'],discovery_qk_pairs=s['total_discovery_qk_pairs'],value_tokens=s['projected_value_tokens'],
            selector_dimension=32 if 'v2' in arm or 'cgate' in arm else 0,instrumented_seconds=s['instrumented_gpu_seconds']))
    roots=[ROOT for ROOT in [c.ROOT/'results/llada_full128_omission_20261110/attempt001',base.parent/'candidates/length_retained/attempt001',base.parent/'candidates/scalar_gate/attempt001']]
    for root in roots:
        p=c.read(root/'candidate_protocol.json');summary=c.read(root/'analysis/attempt001/summary.json');rs=c.rows(root/'analysis/attempt001/scored_records.jsonl')
        arm=p['arm'];paired[arm]=c.read(root/'analysis/attempt001/paired.json');inputs[str(root.relative_to(c.ROOT))]=c.sha(root/'analysis/attempt001/final_complete.json')
        for suite in c.CAPS:
            s=summary[suite+'/full'];cnt=s['counts'];cl=c.read(root/'panels'/suite/'focused/attempt001/calibration.json')
            value_tokens=cnt.get('projected_value_tokens',0)+cnt.get('full_value_statistic_tokens',0)
            tables.append(dict(benchmark=suite,arm=arm,scope='new_full_exploratory',requests=s['requests'],correct=s['correct'],accuracy=s['accuracy'],
                N=s['N'],C=s['C'],T=s['T'],N_per_request=s['N_per_request'],C_per_request=s['C_per_request'],N_per_C=s['N_per_C'],
                tokens_per_request=s['T_per_request'],sparsity=s['sparsity'],mean_request_sparsity=s['mean_request_sparsity'],eligible_tiles=s['eligible_tiles'],
                kept_tiles=s['kept_tiles'],skipped_tiles=s['skipped_tiles'],EOS=s['EOS'],caps=s['caps'],calibration_sparsity=cl['chosen']['sparsity'],
                parameter=cl['chosen']['parameter'],discovery_qk_pairs=cnt['discovery_qk_pairs'],value_tokens=value_tokens,
                selector_dimension=p['candidate_value_dimension'],instrumented_seconds=s['instrumented_seconds']))
            cal[suite+'/'+arm]=cl
            if suite=='humaneval':quality[arm]=s['code_diagnostics']
            for r in rs:
                if r['phase']=='full' and r['suite']==suite:
                    perquestion.append(dict(model='llada22',suite=suite,arm=arm,id=r['id'],seed=r['seed'],correct=r['quality'],
                        output_sha256=r['output_sha256'],N=r['counts']['denoising_forwards'],C=r['counts']['canvases'],T=r['output_tokens'],
                        sparsity=1-r['counts']['kept_tiles']/r['counts']['eligible_tiles']))
    with (out/'results.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(tables[0]),lineterminator='\n');w.writeheader();w.writerows(tables)
    c.write(out/'summary.json',tables);c.write(out/'paired.json',paired);c.write(out/'calibration.json',cal);c.write(out/'humaneval_diagnostics.json',quality)
    for r in perquestion:c.append(out/'scored_numeric_records.jsonl',r)
    allocation=c.read(base/'final_audit/attempt001/allocation.json');c.write(out/'allocation.json',allocation)
    # Full128 bound tightness independently computed on already observed summary
    # statistics in CPU audits; no statement about native held-step bounds.
    c.write(out/'publication_receipt.json',dict(status='pass',source_sha256=c.sha(Path(__file__)),candidate_inputs=inputs,
        reference_review_sha256=c.sha(c.REVIEW/'final_complete.json'),independent_audit_sha256=c.sha(base/'final_audit/attempt001/audit.json'),
        methods=len(tables),new_full_records=len(perquestion),no_prompts_gold_tokens_raw_text=True,
        previously_examined_exploratory=True,latency='instrumented accounting only; no speedup inference'))
    print({'public_rows':len(tables),'new_full_records':len(perquestion)})


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('base',type=Path);a.add_argument('out',type=Path);x=a.parse_args();run(x.base.resolve(),x.out.resolve())
