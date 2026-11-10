"""Offline diagnostic synthesis only; no parameter selection or model calls."""
import argparse,json,statistics
from collections import defaultdict,Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def rows(p):return [json.loads(x) for x in p.read_text().splitlines()]
def write(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2);f.write('\n')
def run(root,out):
 out.mkdir(parents=True,exist_ok=False);table={};all_diagnostics=[];divergences=[]
 events={}
 for marker in root.glob('traces/*/*/attempt001/final_complete.json'):
  leaf=marker.parent;suite,arm=leaf.parts[-3:-1];rs=rows(leaf/'records.jsonl')
  assert json.loads(marker.read_text())['historical_output_counts_exact']
  counts=Counter()
  for r in rs:counts.update(r['observer_counts'])
  ds=rows(leaf/'diagnostic.jsonl');all_diagnostics.extend(dict(x,suite=suite) for x in ds)
  table[suite+'/'+arm]=dict(requests=len(rs),observer_counts=dict(counts),diagnostic_states=len({(r['id'],r['event'],r['layer']) for r in ds}),
                          capture_coverage=rows(leaf/'capture_coverage.jsonl'))
  for r in rows(leaf/'private/events.private.jsonl'):events[suite,arm,r['id']]=r['events']
 # Locate first differing native proposals/executed writes, not a causal verdict.
 for suite in ('aime26','humaneval'):
  ids=sorted({key[2] for key in events if key[0]==suite})
  for id_ in ids:
   for a,b in [('v2_cti_length','blasst_cti'),('cgate_v2_cti','v2_cti'),('v2_cti','allkept_fa4')]:
    if (suite,a,id_) not in events or (suite,b,id_) not in events:continue
    left,right=events[suite,a,id_],events[suite,b,id_]
    result=dict(suite=suite,id=id_,arm=a,reference=b,shared_calls=min(len(left),len(right)))
    for field in ('top','m2t','t2t','executed','post'):
     result['first_'+field]=next((i+1 for i,(x,y) in enumerate(zip(left,right)) if x['block_start']!=y['block_start'] or x[field]!=y[field]),None)
    result['causal_site_call']=result['first_top'];result['causal_site_layer']=9
    result['site_rule']='first proposal divergence; frozen before scoring continuations'
    divergences.append(result)
 by=defaultdict(list)
 for r in all_diagnostics:by[r['suite'],r['method'],r['nk']>=1024].append(r)
 summary={}
 for (suite,method,long),rs in by.items():
  summary[suite+'/'+method+'/'+('ge1024' if long else 'lt1024')]=dict(states=len(rs),
    sparsity=1-sum(r['kept'] for r in rs)/sum(r['eligible'] for r in rs),
    **{f:statistics.mean(r[f] for r in rs) for f in ('retained_mass','error_value_rms','error_p95','error_max','output_projected_l2','critical_row_error','raw_centered_scale_ratio','residual_coherence')},
    nontrivial_iou=statistics.mean(r['nontrivial_iou'] for r in rs if r['nontrivial_iou'] is not None) if any(r['nontrivial_iou'] is not None for r in rs) else None)
 write(out/'observer.json',table);write(out/'diagnostics.json',summary);write(out/'first_divergences.json',divergences)
 write(out/'receipt.json',dict(status='partial' if len(table)<12 else 'complete_focused_seed42_traces',
    trace_families=len(table),reference_paths='dense and sparse, historical replay exact',
    limitations='counts/mask errors are diagnostic associations; no final accuracy or causal conclusion',
    private_trace_text_or_tokens_published=False))
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('root',type=Path);a.add_argument('out',type=Path);x=a.parse_args();run(x.root.resolve(),x.out.resolve())
