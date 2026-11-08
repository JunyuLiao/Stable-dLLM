"""Count-only threshold matching of actual online policies on saved CPU states.

Thresholds vary by diagnostic head to isolate mask identity from head allocation.
This is not an executable calibrated end-to-end policy or an accuracy claim.
"""
import hashlib,json,math
from pathlib import Path
import argparse
from scripts import llada_refinement_campaign as c


def run(root,out):
    import torch
    torch.set_num_threads(4)
    out.mkdir(parents=True,exist_ok=False)
    capture=root/'diagnostic/capture/attempt001'
    assert c.read(capture/'final_complete.json')['status']=='complete'
    ref=c.local('llada_refinement_selectors');sel=c.local('multi_model_followup_selectors')
    from experiments.numerical_qk_reuse.v31_value_selectors import statistics_reference
    frames=c.rows(capture/'frames.jsonl')
    c.write(out/'protocol.json',dict(status='frozen',source_sha256=c.sha(Path(__file__)),
        reference_sha256=c.sha(c.ROOT/'experiments/numerical_qk_reuse/llada_refinement_selectors.py'),
        capture_marker_sha256=c.sha(capture/'final_complete.json'),frames_sha256=c.sha(capture/'frames.jsonl'),
        thresholds='31 log-spaced points 1e-8..1e3 plus native tau, zero and 1e8',
        selection='minimum count difference; then smallest log-distance to native threshold; no error/accuracy selection',
        matched_unit='same layer/head/query group; actual online policies at independently chosen diagnostic thresholds',
        no_model_forwards=True,not_an_end_to_end_policy=True))
    totals={};records=[]
    for frame in frames:
        path=capture/'private'/frame['frame'];assert c.sha(path)==frame['sha256']
        raw=torch.load(path,weights_only=False,map_location='cpu')
        q,k,v=raw['q'].float(),raw['k'].float(),raw['v'].float();h,nq=q.shape[1:3];hk,nk=k.shape[1:3];jt=(nk+63)//64
        kv=torch.arange(h)//(h//hk);score=q[0]@k[0,kv].transpose(-1,-2)*frame['scale'];prob=score.softmax(-1)
        dense=prob@v[0,kv];nu=v[0].square().sum(-1).mean(-1).sqrt()
        g=torch.Generator().manual_seed(1729+frame['layer']);matrix=torch.randn(hk,128,32,generator=g)/32**.5
        s=statistics_reference(score,v[0]@matrix,nu,jt);full=statistics_reference(score,v[0],nu,jt)
        pad=torch.full((h,128,jt*64),-math.inf);pad[:,:nq,:nk]=score
        mx=pad.reshape(h,128,jt,64).amax(-1).transpose(1,2)
        mandatory=torch.zeros(h,jt,dtype=torch.bool);mandatory[:,-1]=True
        lam=math.exp(c.STARTS[frame['suite']]['blasst_cti'])/nk
        base=sel.blasst_cti_reference(mx,math.log(lam),mandatory);target=base.sum(-1)
        tau=c.STARTS[frame['suite']]['v2_cti'];grid=sorted(set([0.,1e8,tau,*torch.logspace(-8,3,31).tolist()]))
        base_legal=base.repeat_interleave(64,-1)[:,:nk]
        base_out=score.masked_fill(~base_legal[:,None],-math.inf).softmax(-1)@v[0,kv]
        base_error=(base_out-dense).norm(dim=-1)/nu[kv,None]
        base_mass=(prob*base_legal[:,None]).sum(-1)
        for name,stats,preserve in [('v2_preserve',s,True),('v2_retained',s,False),('v2_full_value',full,True)]:
            masks=[ref.reference(stats,t,mandatory,preserve=preserve)[0] for t in grid]
            best=[];chosen=[]
            for head in range(h):
                index=min(range(len(grid)),key=lambda j:(abs(int(masks[j][head].sum())-int(target[head])),
                        abs(math.log(max(grid[j],1e-30)/tau))))
                best.append(masks[index][head]);chosen.append(grid[index])
            keep=torch.stack(best);legal=keep.repeat_interleave(64,-1)[:,:nk]
            out_value=score.masked_fill(~legal[:,None],-math.inf).softmax(-1)@v[0,kv]
            error=(out_value-dense).norm(dim=-1)/nu[kv,None];mass=(prob*legal[:,None]).sum(-1)
            for head in range(h):
                n=int(keep[head].sum());matched=n==int(target[head])
                record={k:frame[k] for k in ('suite','id','seed','layer','canvas','call','keys','queries')}
                record.update(method=name,head=head,threshold=chosen[head],target_kept=int(target[head]),actual_kept=n,
                    exact_count_match=matched,eligible=jt,error_value_rms_mean=float(error[head].mean()),
                    error_value_rms_p95=float(error[head].quantile(.95)),blasst_error_value_rms_mean=float(base_error[head].mean()),
                    blasst_error_value_rms_p95=float(base_error[head].quantile(.95)),retained_mass=float(mass[head].mean()),
                    blasst_retained_mass=float(base_mass[head].mean()),iou_blasst=float((keep[head]&base[head]).sum()/(keep[head]|base[head]).sum()))
                c.append(out/'records.jsonl',record);records.append(record)
        print(json.dumps({'count_match_frame':frame['frame'],'rows':len(records)}),flush=True)
    for method in ('v2_preserve','v2_retained','v2_full_value'):
        for suite in c.CAPS:
            allrs=[r for r in records if r['method']==method and r['suite']==suite]
            rs=[r for r in allrs if r['exact_count_match']]
            totals[method+'/'+suite]={'total_heads':len(allrs),'matched_heads':len(rs),
                'value_better':sum(r['error_value_rms_mean']<r['blasst_error_value_rms_mean']-1e-7 for r in rs),
                'blasst_better':sum(r['error_value_rms_mean']>r['blasst_error_value_rms_mean']+1e-7 for r in rs),
                **{k:sum(r[k] for r in rs)/len(rs) for k in ('error_value_rms_mean','blasst_error_value_rms_mean','retained_mass','blasst_retained_mass','iou_blasst')}}
    c.write(out/'summary.json',totals)
    c.write(out/'final_complete.json',dict(status='complete',records=len(records),frames=len(frames),
        protocol_sha256=c.sha(out/'protocol.json'),records_sha256=c.sha(out/'records.jsonl'),
        count_only_threshold_selection=True,limitations='six exploratory questions, dense trajectory, matched subset selection; no accuracy inference'))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('root',type=Path);a.add_argument('out',type=Path);x=a.parse_args()
    run(x.root.resolve(),x.out.resolve())
