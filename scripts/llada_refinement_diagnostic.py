"""Same-state CPU analysis; never substitutes these errors for benchmark quality."""
import math
from pathlib import Path
from scripts import llada_refinement_campaign as c


def run(root):
    import torch
    torch.set_num_threads(4)
    p=c.verify(root);leaf=root/'diagnostic/analysis/attempt001';leaf.mkdir(parents=True,exist_ok=False)
    capture=root/'diagnostic/capture/attempt001'
    assert c.read(capture/'final_complete.json')['status']=='complete'
    from experiments.numerical_qk_reuse.v31_value_selectors import statistics_reference
    ref=c.local('llada_refinement_selectors');sel=c.local('multi_model_followup_selectors')
    records=[];held={}
    for frame in c.rows(capture/'frames.jsonl'):
        path=capture/'private'/frame['frame'];assert c.sha(path)==frame['sha256']
        raw=torch.load(path,weights_only=False,map_location='cpu')
        q,k,v=raw['q'].float(),raw['k'].float(),raw['v'].float();h,nq=q.shape[1:3];hk,nk=k.shape[1:3];jt=(nk+63)//64
        kv=torch.arange(h)//(h//hk);scores=q[0]@k[0,kv].transpose(-1,-2)*frame['scale'];prob=scores.softmax(-1)
        dense=prob@v[0,kv];nu=v[0].square().sum(-1).mean(-1).sqrt()
        g=torch.Generator().manual_seed(1729+frame['layer']);matrix=torch.randn(hk,128,32,generator=g)/32**.5
        z=v[0]@matrix;s=statistics_reference(scores,z,nu,jt);full=statistics_reference(scores,v[0],nu,jt)
        padded=torch.full((h,128,jt*64),-math.inf);padded[:,:nq,:nk]=scores
        maxima=padded.reshape(h,128,jt,64).amax(-1).transpose(1,2)
        mandatory=torch.zeros(h,jt,dtype=torch.bool);mandatory[:,-1]=True
        tau=c.STARTS[frame['suite']]['v2_cti'];cg=c.STARTS[frame['suite']]['cgate_v2_cti']
        lam=math.exp(c.STARTS[frame['suite']]['blasst_cti'])/nk
        weight=torch.ones(h,128);weight[:,:nq]=raw['weight']
        v2=ref.reference(s,tau,mandatory);b=sel.blasst_cti_reference(maxima,math.log(lam),mandatory)
        candidates={'v2_native_threshold':v2[0],'blasst_native_threshold':b,
            'v2_retained_same_threshold':ref.reference(s,tau,mandatory,preserve=False)[0],
            'v2_full_value_same_threshold':ref.reference(full,tau,mandatory)[0],
            'hybrid_same_lambda':ref.reference(s,lam,mandatory,maxima=maxima)[0],
            'cgate_native_threshold':ref.reference(s,cg,mandatory,row_weight=weight)[0]}
        # Exact-cardinality ranking controls: not relabeled threshold policies.
        masses=(s.log_mass-torch.logsumexp(s.log_mass,1,keepdim=True)).exp()
        for name,score in [('v2_risk_rank_blasst_count',v2[3]),('mass_rank_blasst_count',masses.amax(-1))]:
            rank=score.masked_fill(mandatory,math.inf).argsort(dim=-1,descending=True,stable=True)
            keep=torch.zeros_like(b);keep.scatter_(1,rank,torch.arange(jt)[None]<b.sum(-1)[:,None]);candidates[name]=keep
        for name,keep in list(candidates.items()):
            key=(frame['suite'],frame['id'],frame['canvas'],frame['layer'],name,nk)
            if frame['call']==1:held[key]=keep.clone()
            elif key in held:candidates[name+'_held_age'+str(frame['call']-1)]=held[key]
        for name,keep in candidates.items():
            legal=keep.repeat_interleave(64,-1)[:,:nk]
            retained=(prob*legal[:,None]).sum(-1)
            out=scores.masked_fill(~legal[:,None],-math.inf).softmax(-1)@v[0,kv]
            diff=(out-dense).norm(dim=-1);normalized=diff/nu[kv,None].clamp_min(1e-12)
            rel=diff/dense.norm(dim=-1).clamp_min(1e-12)
            projdiff=torch.einsum('hqd,hdr->hqr',out-dense,matrix[kv]).norm(dim=-1)/nu[kv,None]
            item={k:v for k,v in frame.items() if k not in ('sha256','frame')}
            item.update(method=name,eligible=keep.numel(),kept=int(keep.sum()),retained_mass_mean=float(retained.mean()),
                retained_mass_p05=float(retained.quantile(.05)),error_value_rms_mean=float(normalized.mean()),
                error_value_rms_p95=float(normalized.quantile(.95)),error_dense_norm_mean=float(rel.mean()),
                projected_error_value_rms_mean=float(projdiff.mean()),iou_blasst=float((keep&b).sum()/(keep|b).sum()))
            c.append(leaf/'records.jsonl',item);records.append(item)
    from collections import defaultdict
    by=defaultdict(list)
    for r in records:by[r['method']].append(r)
    summary={name:{'cases':len(rs),**{k:sum(r[k] for r in rs)/len(rs) for k in (
        'retained_mass_mean','error_value_rms_mean','error_value_rms_p95','error_dense_norm_mean','projected_error_value_rms_mean','iou_blasst')},
        'sparsity':1-sum(r['kept'] for r in rs)/sum(r['eligible'] for r in rs)} for name,rs in by.items()}
    c.write(leaf/'summary.json',summary)
    c.write(leaf/'final_complete.json',dict(status='complete',frames=len(c.rows(capture/'frames.jsonl')),cases=len(records),
        masks_scope='same-state CPU diagnostic; threshold policies not count matched; named ranking controls exactly match BLASST counts',
        reference_path='all-kept only; not a universal causal mask-quality conclusion',
        no_benchmark_accuracy_inference=True,root_protocol_sha256=c.sha(root/'protocol.json')))
