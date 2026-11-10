"""Offline completed-evidence analysis. No native forwards or CUDA work."""
import argparse,hashlib,json,math,statistics,sys
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import llada_refinement_campaign as c
CAMPAIGN=ROOT/'results/llada_value_refinement_20261108/attempt002'
REVIEW=CAMPAIGN.parent/'final_review_20261110/attempt002'


def summary(rs):
    counts={k:sum(r['counts'].get(k,0) for r in rs) for k in ('eligible_tiles','kept_tiles','denoising_forwards','canvases')}
    return dict(n=len(rs),correct=sum(r['quality'] for r in rs),mean_T=statistics.mean(r['output_tokens'] for r in rs),
        median_T=statistics.median(r['output_tokens'] for r in rs),
        pooled_sparsity=1-counts['kept_tiles']/counts['eligible_tiles'],
        mean_request_sparsity=statistics.mean(1-r['counts']['kept_tiles']/r['counts']['eligible_tiles'] for r in rs),
        mean_N=counts['denoising_forwards']/len(rs),mean_C=counts['canvases']/len(rs),
        N_per_C=counts['denoising_forwards']/counts['canvases'],counts=counts)


def run(out):
    import numpy as np
    out.mkdir(parents=True,exist_ok=False)
    source=REVIEW/'scored_records.jsonl';rs=c.rows(source)
    assert c.sha(source)==c.read(REVIEW/'review_complete.json')['artifacts_sha256']['scored_records.jsonl']
    inputs=[source,REVIEW/'paired.json',CAMPAIGN/'protocol.json',
            CAMPAIGN/'diagnostic/capture/attempt001/frames.jsonl',
            CAMPAIGN/'diagnostic/matched_counts/attempt001/records.jsonl']
    c.write(out/'protocol.json',dict(status='frozen_offline_analysis',source_sha256=c.sha(Path(__file__)),
        dependencies={str(p.relative_to(ROOT)):c.sha(p) for p in inputs},
        no_GPU=True,no_model_forwards=True,no_method_revision=True,
        snapshots='existing all-kept states only, actual deployed benchmark thresholds, fresh masks',
        no_causal_claim_from_native_trajectory_grouping=True))
    bysuite={s:{a:{(r['id'],r['seed']):r for r in rs if r['suite']==s and r['arm']==a}
        for a in sorted({r['arm'] for r in rs if r['suite']==s})} for s in ('aime26','humaneval')}
    result={}
    for suite,arms in bysuite.items():
        section={'arms':{},'pairs':{}}
        for arm,index in arms.items():
            rows=list(index.values());s=summary(rows);alloc=defaultdict(lambda:dict(eligible=0,kept=0))
            for row in rows:
                for key,v in row['allocation'].items():
                    alloc[key]['eligible']+=v['eligible'];alloc[key]['kept']+=v['kept']
            for v in alloc.values():v['sparsity']=1-v['kept']/v['eligible'] if v['eligible'] else None
            s['allocation']=dict(alloc)
            s['prompt_terciles']={str(t):dict(summary([r for r in rows if r['prompt_tercile']==t]),
                 prompt_min=min(r['prompt_tokens'] for r in rows if r['prompt_tercile']==t),
                 prompt_max=max(r['prompt_tokens'] for r in rows if r['prompt_tercile']==t)) for t in range(3)}
            if 'cgate_audit' in rows[0]:
                g={k:sum(r['cgate_audit'][k] for r in rows) for k in rows[0]['cgate_audit']}
                w=[r['cgate_weight_summary'] for r in rows]
                s['gate']=dict(g,accepted_fraction=g['accepted']/(g['accepted']+g['renoised']),
                    flip_fraction=g['top1_flips']/(g['accepted']+g['renoised']),
                    uniform4_share=sum(x['uniform_four_selection_layers'] for x in w)/sum(x['selection_layers'] for x in w),
                    selection_mean_weight=sum(x['mean_of_selection_means']*x['selection_layers'] for x in w)/sum(x['selection_layers'] for x in w))
            section['arms'][arm]=s
        for arm in ('v2_cti_length','cgate_v2_cti','v2_cti','allkept_fa4','dense_flash'):
            a=arms[arm];b=arms['blasst_cti'];assert a.keys()==b.keys()
            def sp(r):return 1-r['counts']['kept_tiles']/r['counts']['eligible_tiles']
            for k in a:
                for field in ('prompt_sha256','prompt_tokens','generation_cap'):assert a[k][field]==b[k][field]
            pair={'mean_abs_request_sparsity_difference':statistics.mean(abs(sp(a[k])-sp(b[k])) for k in a),
                  'request_sparsity_within_2pp':sum(abs(sp(a[k])-sp(b[k]))<=.02 for k in a),
                  'request_sparsity_within_5pp':sum(abs(sp(a[k])-sp(b[k]))<=.05 for k in a),'groups':{}}
            for group,condition in [('both_correct',lambda x,y:x==y==1),('both_wrong',lambda x,y:x==y==0),
                                     ('blasst_only',lambda x,y:x==0 and y==1),('other_only',lambda x,y:x==1 and y==0)]:
                keys=[k for k in a if condition(a[k]['quality'],b[k]['quality'])]
                if keys:pair['groups'][group]=dict(other=summary([a[k] for k in keys]),blasst=summary([b[k] for k in keys]),
                    IDs=sorted({k[0] for k in keys}),total_token_difference=sum(a[k]['output_tokens']-b[k]['output_tokens'] for k in keys))
            # Problem clustered bootstrap of mean output-length difference.
            clusters=defaultdict(list)
            for k in a:clusters[k[0]].append(a[k]['output_tokens']-b[k]['output_tokens'])
            values=np.array([statistics.mean(v) for v in clusters.values()]);rng=np.random.default_rng(738)
            boot=values[rng.integers(len(values),size=(10000,len(values)))].mean(1)
            pair['output_delta_other_minus_blasst']={'mean':float(values.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist()}
            section['pairs'][arm]=pair
        result[suite]=section
    # Final-answer diagnostics, no raw text or numeric answers written publicly.
    from scripts.v31_official import aime_numeric_score
    from scripts.multi_model_score import final_text
    score,_=aime_numeric_score();data={r['id']:r for r in c.read(CAMPAIGN/'private/data/llada22/aime26.json')}
    extracted={}
    for arm in bysuite['aime26']:
        d={}
        for path in (CAMPAIGN/'panels/aime26'/arm/'attempt001/runs').glob('shard*/attempt001/private/generation.private.jsonl'):
            for row in c.rows(path):
                scored=score(final_text(row['text']),data[row['id']]['gold']);public=bysuite['aime26'][arm][row['id'],row['seed']]
                assert scored['correct']==bool(public['quality']) and public['output_sha256']==row['output_sha256']
                tokens=row['tokens'];ngrams=[tuple(tokens[i:i+16]) for i in range(max(0,len(tokens)-15))]
                repeated=1-len(set(ngrams))/len(ngrams) if ngrams else 0
                d[row['id'],row['seed']]={'numeric_extracted':scored['extracted'] is not None,'extraction':scored['extraction'],
                    'correct':scored['correct'],'repeat16_fraction':repeated}
        extracted[arm]=dict(requests=len(d),numeric_extracted=sum(x['numeric_extracted'] for x in d.values()),
            correct=sum(x['correct'] for x in d.values()),extraction_sources=dict(Counter(x['extraction'] for x in d.values())),
            mean_repeated16_fraction=statistics.mean(x['repeat16_fraction'] for x in d.values()),
            repeated16_above_half=sum(x['repeat16_fraction']>.5 for x in d.values()))
        if arm!='blasst_cti':
            b=bysuite['aime26']['blasst_cti'];keys=[k for k in d if not d[k]['correct'] and b[k]['quality']==1]
            extracted[arm]['blasst_only_group']=dict(n=len(keys),numeric_extracted=sum(d[k]['numeric_extracted'] for k in keys),
                extraction_sources=dict(Counter(d[k]['extraction'] for k in keys)))
    result['final_answer_diagnostics']=extracted
    c.write(out/'native_statistics.json',result)
    # Audit the scope of the earlier high-IoU number.
    frames=c.rows(inputs[3]);matched=c.rows(inputs[4]);coverage={}
    for suite in bysuite:
        f=[x for x in frames if x['suite']==suite];m=[x for x in matched if x['suite']==suite and x['method']=='v2_preserve' and x['exact_count_match']]
        coverage[suite]=dict(frames=len(f),questions=sorted({x['id'] for x in f}),min_keys=min(x['keys'] for x in f),max_keys=max(x['keys'] for x in f),
            matched_head_cases=len(m),all_kept=sum(x['target_kept']==x['eligible'] for x in m),
            only_mandatory=sum(x['target_kept']==1 for x in m),different_masks=sum(x['iou_blasst']<1 for x in m),
            mask_iou=statistics.mean(x['iou_blasst'] for x in m),
            native_length_and_cgate_masks_not_measured=True,per_head_threshold_retuned_for_count=True)
    c.write(out/'old_diagnostic_coverage.json',coverage)
    saved_states(out)
    for p in inputs:assert c.sha(p)==c.read(out/'protocol.json')['dependencies'][str(p.relative_to(ROOT))]
    c.write(out/'final_complete.json',dict(status='complete',new_model_requests=0,new_GPU_work=False,
        private_outputs_excluded=True,source_sha256=c.sha(Path(__file__)),
        artifacts_sha256={p.name:c.sha(p) for p in out.iterdir() if p.is_file()}))


def saved_states(out):
    """Re-evaluate saved QKV on CPU with actual calibrated thresholds; no tuning."""
    import torch
    torch.set_num_threads(4)
    from experiments.numerical_qk_reuse.v31_value_selectors import statistics_reference
    ref=c.local('llada_refinement_selectors');sel=c.local('multi_model_followup_selectors')
    capture=CAMPAIGN/'diagnostic/capture/attempt001';records=[]
    params={s:{a:c.read(CAMPAIGN/'panels'/s/a/'attempt001/calibration.json')['chosen']['parameter']
        for a in ('v2_cti','v2_cti_length','cgate_v2_cti','blasst_cti')} for s in ('aime26','humaneval')}
    for f in c.rows(capture/'frames.jsonl'):
        path=capture/'private'/f['frame'];assert c.sha(path)==f['sha256']
        x=torch.load(path,weights_only=False,map_location='cpu');q,k,v=[x[n].float() for n in ('q','k','v')]
        h,n=q.shape[1:3];hk,nk=k.shape[1:3];jt=(nk+63)//64;kv=torch.arange(h)//(h//hk)
        scores=q[0]@k[0,kv].transpose(-1,-2)*f['scale'];probs=scores.softmax(-1);dense=probs@v[0,kv]
        gen=torch.Generator().manual_seed(1729+f['layer']);mat=torch.randn(hk,128,32,generator=gen)/32**.5
        nu=v[0].square().sum(-1).mean(-1).sqrt();stats=statistics_reference(scores,v[0]@mat,nu,jt)
        padded=torch.full((h,128,jt*64),-math.inf);padded[:,:n,:nk]=scores
        mx=padded.reshape(h,128,jt,64).amax(-1).transpose(1,2);mandatory=torch.zeros(h,jt,dtype=torch.bool);mandatory[:,-1]=True
        w=torch.ones(h,128);w[:,:n]=x['weight'];p=params[f['suite']]
        b=sel.blasst_cti_reference(mx,p['blasst_cti']-math.log(nk),mandatory)
        masks={'blasst_cti':b,'v2_cti':ref.reference(stats,p['v2_cti'],mandatory)[0],
               'v2_cti_length':ref.reference(stats,ref.length_threshold(p['v2_cti_length'],nk),mandatory)[0],
               'cgate_v2_cti':ref.reference(stats,p['cgate_v2_cti'],mandatory,row_weight=w)[0]}
        for arm,keep in masks.items():
            legal=keep.repeat_interleave(64,-1)[:,:nk];y=scores.masked_fill(~legal[:,None],-math.inf).softmax(-1)@v[0,kv]
            error=(y-dense).norm(dim=-1)/nu[kv,None]
            row={k:f[k] for k in ('suite','id','layer','canvas','call','keys','queries')}
            row.update(arm=arm,eligible=keep.numel(),kept=int(keep.sum()),mask_iou_blasst=float((keep&b).sum()/(keep|b).sum()),
                retained_mass=float((probs*legal[:,None]).sum(-1).mean()),error_value_rms=float(error.mean()),error_p95=float(error.quantile(.95)))
            records.append(row);c.append(out/'saved_state_records.jsonl',row)
    result={}
    for s in params:
        result[s]={}
        for a in params[s]:
            r=[x for x in records if x['suite']==s and x['arm']==a]
            result[s][a]=dict(cases=len(r),sparsity=1-sum(x['kept'] for x in r)/sum(x['eligible'] for x in r),
                **{k:statistics.mean(x[k] for x in r) for k in ('mask_iou_blasst','retained_mass','error_value_rms','error_p95')})
    c.write(out/'saved_state_summary.json',dict(limitation='Early all-kept-path states only; actual fixed thresholds but not count-matched and not native sparse trajectories',results=result,parameters=params))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args();run(a.out.resolve())
