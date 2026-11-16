"""Aggregate conditional matched-mask evidence with coverage kept explicit."""
import argparse,json,statistics,sys
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as c


def main(post,out):
    out.mkdir(parents=True,exist_ok=False)
    source=post/'common_state/attempt001/records.jsonl'
    rows=[json.loads(l) for l in source.read_text().splitlines()]
    groups=defaultdict(list)
    for row in rows:groups[row['suite'],row['method']].append(row)
    aggregate=[]
    for (suite,method),items in groups.items():
        matched=[r for r in items if 'matched_error' in r];units=sum(r['nontrivial_exact_units'] for r in matched)
        def weighted(field):return sum(r[field]*r['nontrivial_exact_units'] for r in matched)/units if units else None
        aggregate.append(dict(suite=suite,method=method,states=len(items),total_units=sum(r['units'] for r in items),
            nontrivial_matched_units=units,matched_coverage=units/sum(r['units'] for r in items),
            normalized_error=weighted('matched_error'),same_units_mass_reference_error=weighted('matched_reference_error'),
            retained_mass=weighted('matched_mass'),same_units_mass_reference_retained_mass=weighted('matched_reference_mass'),
            mask_iou=weighted('matched_iou'),
            limitation='Each method has a different matched subset; compare each only to its same-unit mass reference, not to another method aggregate'))
    timing=[json.loads(l) for l in (post/'adapter_timing/attempt001/records.jsonl').read_text().splitlines()]
    grouped=defaultdict(list)
    for row in timing:grouped[row['arm'],row['phase']].append(row['median_ms'])
    adapter=[dict(arm=arm,phase=phase,states=len(values),median_of_state_medians_ms=statistics.median(values),
        scope='isolated GLOBAL adapter including gather/discovery/consumer and host launch gaps in CUDA event span; excludes native QKV projections and other layers') for (arm,phase),values in grouped.items()]
    c.write(out/'matched_mask.json',aggregate);c.write(out/'adapter_timing.json',adapter)
    c.write(out/'final_complete.json',dict(status='complete_descriptive_diagnostic_summary',source_sha256=c.sha(Path(__file__)),
        common_state_records_sha256=c.sha(source),no_accuracy_based_selection=True,
        limitations=['Not a task-accuracy or native-decision guarantee','Normalized error denominator is full-value RMS, not norm of dense output',
            'Unit is query head/Q128 on GLOBAL5; conditional exact-count coverage excludes trivial mandatory-only units',
            'Actual held-mask fields on refresh snapshots refer to the pre-refresh old map, not the new consumed map',
            'Adapter medians are common-tensor measurements, not full native module/request speedups']))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('post',type=Path);p.add_argument('out',type=Path);x=p.parse_args();main(x.post.resolve(),x.out.resolve())
