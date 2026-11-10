"""Deterministic request-start branches at predeclared layer/call boundaries."""
import argparse,hashlib,json,math,types
from pathlib import Path
from scripts import llada_online_study as c


def prepare(root,trace_summary,out,dynamic=False):
    assert not out.exists();out.mkdir(parents=True)
    sites=c.read(trace_summary/'first_divergences.json');selected=[]
    for suite,ids in [('aime26',['aime26/02','aime26/04','aime26/16']),('humaneval',['humaneval/99','humaneval/110'])]:
        for id_ in ids:
            for original,alternate in [('v2_cti_length','blasst_cti'),('blasst_cti','v2_cti_length'),('cgate_v2_cti','v2_cti')]:
                pair=next(x for x in sites if x['suite']==suite and x['id']==id_ and
                    x['arm']==('v2_cti_length' if original=='blasst_cti' else original) and
                    x['reference']==('blasst_cti' if original in ('blasst_cti','v2_cti_length') else alternate))
                if pair['causal_site_call'] is None:continue
                for change in ['sham',alternate,'matched_'+alternate]+(['scalar','permute'] if original=='cgate_v2_cti' else []):
                    selected.append(dict(suite=suite,id=id_,seed=42,original=original,intervention=change,
                                         call=pair['causal_site_call'],layer=-1 if dynamic else 9,
                                         site_rule='first different alternative mask layer at first proposal divergence call' if dynamic else pair['site_rule']))
    c.write(out/'protocol.json',dict(status='frozen',source_sha256=c.sha(Path(__file__)),
        root_protocol_sha256=c.sha(root/'protocol.json'),site_locator_sha256=c.sha(trace_summary/'first_divergences.json'),
        cells=selected,no_gold_site_selection=True,one_layer_one_call=True,subsequent_original_policy=True,dynamic_first_difference=dynamic,
        no_added_model_forwards=True,checkpoint='deterministic request-start replay, no serialized state',
        intervention_sparsity='natural and count-only per-head matched proposals; seven-point threshold grid, unreachable cardinalities recorded'))


def run(root,out):
    import torch
    from scripts.multi_model_score import final_text
    from scripts import v31_official as official,v27_humaneval as he
    p=c.verify(root);protocol=c.read(out/'protocol.json');assert protocol['source_sha256']==c.sha(Path(__file__))
    assert protocol['root_protocol_sha256']==c.sha(root/'protocol.json')
    numeric,ns=official.aime_numeric_score();he.sandbox_preflight();historic=c.rows(c.REVIEW/'scored_records.jsonl')
    allrs=[]
    for original in ('v2_cti_length','blasst_cti','cgate_v2_cti'):
        h,worker,a,obs,receipt,kernels=c.harness(root,original,False)
        reference_route=a.rt.attention;active={};fired=[]
        def route(rt,q,k,v,layer,scale,**kwargs):
            output=reference_route(q,k,v,layer,scale,**kwargs)
            if rt.phase!='denoise' or rt.counts['denoising_forwards']!=active['call']:return output
            dynamic=active['layer']==-1
            if (not dynamic and layer!=active['layer']) or fired:return output
            base=a.maps[layer,q.shape[2],k.shape[2]]['keep'];label=active['intervention'];matched=label.startswith('matched_')
            method=label.removeprefix('matched_');new=base
            if method!='sham':
                jt=(k.shape[2]+63)//64;mandatory=torch.zeros_like(base);mandatory[:,-1]=True
                if method=='blasst_cti':
                    mx=a.blasst.block_maxima(q,k,scale);theta=p['thresholds'][active['suite']+'/blasst_cti']-math.log(k.shape[2])
                    propose=lambda factor:a.selectors.blasst_cti_select(mx,theta+math.log(factor),mandatory)
                    new=propose(1.)
                else:
                    z,nu=rt.project(v,layer);stats=a.attention.statistics_cuda(q,k,z,nu,scale,jt)
                    tau=p['thresholds'][active['suite']+'/v2_cti']
                    if method=='v2_cti_length':tau=p['thresholds'][active['suite']+'/v2_cti_length']*256/k.shape[2]
                    if method in ('scalar','permute'):
                        w=torch.ones_like(stats.nu);live=obs.gate.weights
                        w[:,:q.shape[2]]=live.mean(-1,keepdim=True).expand_as(live) if method=='scalar' else live.roll(1,-1)
                        tau=p['thresholds'][active['suite']+'/cgate_v2_cti']
                        new=a.selectors.current_tile_cgate_cuda(stats,tau,mandatory,torch.zeros_like(mandatory),w)[0]
                    else:
                        propose=lambda factor:a.cti.current_tile_cuda(stats,tau*factor,True,mandatory,torch.zeros_like(mandatory),0.)[0]
                        new=propose(1.)
                if matched:
                    masks=[propose(f) for f in (.125,.25,.5,1.,2.,4.,8.)]
                    delta=torch.stack([(m.sum(-1)-base.sum(-1)).abs() for m in masks]);chosen=delta.argmin(0)
                    new=torch.stack([masks[int(chosen[head])][head] for head in range(base.shape[0])])
            if dynamic and torch.equal(base,new) and layer<19 and method!='sham':return output
            record=dict(layer=layer,eligible=base.numel(),base_kept=int(base.sum()),intervention_kept=int(new.sum()),
                changed_tiles=int((new!=base).sum()),exact_count_matched_heads=int((new.sum(-1)==base.sum(-1)).sum()),
                heads=base.shape[0],count_matching_attempted=matched,
                qk_diagnostic_pairs=q.shape[1]*q.shape[2]*k.shape[2] if method!='sham' else 0)
            if method=='sham':changed=output
            else:changed=a.attention.v27_fa4.sparse_lists(q,k,v,a.attention.v27_fa4.block_sparse_tensors(new.reshape(1,q.shape[1],1,-1)),scale)
            record['output_relative_l2']=float((changed.float()-output.float()).norm()/output.float().norm().clamp_min(1e-12));fired.append(record)
            return changed
        a.rt.attention=types.MethodType(route,a.rt)
        for cell in [x for x in protocol['cells'] if x['original']==original]:
            active.clear();active.update(cell);fired.clear();a.parameter=p['thresholds'][cell['suite']+'/'+original]
            row=next(r for r in c.read(root/'private/data/llada22'/f'{cell["suite"]}.json') if r['id']==cell['id'])
            pub,priv=c.generate(h,worker,a,obs,row,cell['suite'],42);assert len(fired)==1,(cell,len(fired))
            old=next(r for r in historic if (r['suite'],r['arm'],r['id'],r['seed'])==(cell['suite'],original,cell['id'],42))
            if cell['intervention']=='sham':
                assert pub['output_sha256']==old['output_sha256'] and pub['output_tokens']==old['output_tokens']
                for f in ('denoising_forwards','canvases','eligible_tiles','kept_tiles'):assert pub['counts'][f]==old['counts'][f]
            if cell['suite']=='aime26':score=float(numeric(final_text(priv['text']),row['gold'])['correct'])
            else:
                code,_=he.extract_code('<channel|>'+final_text(priv['text']),row['gold']['entry_point']);score=float(he.run_test(he.program_for(row['gold'],code))[0]) if code else 0.
            pub['counts']['kept_tiles']+=fired[0]['intervention_kept']-fired[0]['base_kept']
            rec=dict(cell,quality=score,baseline_quality=old['quality'],output_sha256=pub['output_sha256'],N=pub['counts']['denoising_forwards'],
                C=pub['counts']['canvases'],T=pub['output_tokens'],intervention_effect=fired[0],sham_replay_exact=cell['intervention']=='sham')
            c.append(out/'records.jsonl',rec);c.append(out/'private/generation.private.jsonl',dict(priv,cell=cell));allrs.append(rec)
            print(json.dumps({'continuation':cell,'quality':score}),flush=True)
        del h,a,obs,reference_route,route;import gc;gc.collect();torch.cuda.empty_cache()
    c.write(out/'final_complete.json',dict(status='complete',requests=len(allrs),protocol_sha256=c.sha(out/'protocol.json'),
        site_selection_before_scoring=True,limitations='single-layer natural-count intervention; downstream answer effects are exploratory, not matched-budget proof'))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['prepare','run']);a.add_argument('root',type=Path);a.add_argument('out',type=Path);a.add_argument('--summary',type=Path);a.add_argument('--dynamic',action='store_true');x=a.parse_args()
    if x.mode=='prepare':prepare(x.root.resolve(),x.summary.resolve(),x.out.resolve(),x.dynamic)
    else:run(x.root.resolve(),x.out.resolve())
