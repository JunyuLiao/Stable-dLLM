"""Offline allocation/paired supplements; uses frozen scored records only."""
import argparse
from collections import defaultdict
from pathlib import Path
from scripts import llada_online_study as c


def run(base,out):
    from scripts.current_tile_campaign_report import contrasts
    out.mkdir(parents=True,exist_ok=False)
    old=c.rows(c.REVIEW/'scored_records.jsonl');by={(r['suite'],r['id']):r['prompt_tercile'] for r in old}
    roots=[c.ROOT/'results/llada_full128_omission_20261110/attempt001',base.parent/'candidates/length_retained/attempt001',base.parent/'candidates/scalar_gate/attempt001']
    new=[r for root in roots for r in c.rows(root/'analysis/attempt001/scored_records.jsonl') if r['phase']=='full']
    newarms={r['arm'] for r in new}
    groups=defaultdict(list);strata=defaultdict(list)
    for r in old+new:
        if r['arm'] not in (*c.CONTROLS,'v2_cti_retained',*newarms):continue
        groups[r['suite'],r['arm']].append(r)
        strata[r['suite'],r['arm'],by[r['suite'],r['id']]].append(r)
    result={};work={};paired={}
    for (suite,arm,t),rs in strata.items():
        e=sum(r['counts']['eligible_tiles'] for r in rs);k=sum(r['counts']['kept_tiles'] for r in rs)
        result[f'{suite}/{arm}/{t}']=dict(requests=len(rs),correct=sum(r['quality'] for r in rs),sparsity=1-k/e,
            eligible_tiles=e,kept_tiles=k,N=sum(r['counts']['denoising_forwards'] for r in rs),T=sum(r['output_tokens'] for r in rs))
    for (suite,arm),rs in groups.items():
        e=sum(r['counts']['eligible_tiles'] for r in rs);k=sum(r['counts']['kept_tiles'] for r in rs)
        mandatory=sum(r['counts']['denoising_forwards'] for r in rs)*20*16
        work[f'{suite}/{arm}']=dict(eligible_tiles=e,kept_tiles=k,mandatory_current_tiles=mandatory,
            optional_eligible_tiles=e-mandatory,optional_kept_tiles=k-mandatory,
            safety_cap_canvases=sum(r['native_safety_cap_canvases'] for r in rs),
            scope='All20layers x16queryheads xonecurrenttile per denoising call; prefix row support always valid in native panels')
        if arm not in newarms:continue
        for (s,reference),ref in groups.items():
            if s!=suite or reference==arm:continue
            val=contrasts(rs,ref);lookup={(r['id'],r['seed']):r for r in ref}
            val.update(gains=sum(r['quality']>lookup[r['id'],r['seed']]['quality'] for r in rs),
                losses=sum(r['quality']<lookup[r['id'],r['seed']]['quality'] for r in rs))
            paired[f'{suite}/{arm}/{reference}']=val
    c.write(out/'prompt_terciles.json',result);c.write(out/'mandatory_optional.json',work);c.write(out/'paired_all.json',paired)
    c.write(out/'receipt.json',dict(status='pass',source_sha256=c.sha(Path(__file__)),new_full_requests=len(new),
        strata='Historical fixed pre-generation prompt-token terciles reused by ID; descriptive full trajectories',
        uncertainty='unadjusted paired question bootstrap; three AIME seeds clustered by question',
        positions='Historical full panels record relative KV thirds, not exact prompt/generated split; extra replay probe records exact positions only for its five requests'))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('base',type=Path);a.add_argument('out',type=Path);x=a.parse_args();run(x.base.resolve(),x.out.resolve())
