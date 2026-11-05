"""Official follow-up scoring, complete shard joins and protected-evidence audit."""
from __future__ import annotations
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.multimodel_followups import (ORDER,ARMS,BASE,PINS,HISTORICAL,PREVIOUS,LONGBENCH,BLASST,
    historical_records,read,rows,sha,write,verify)
from scripts.current_tile_campaign_report import aggregate,contrasts
from scripts.longbench_multimodel_report import extractor
from scripts.multi_model_score import final_text
from scripts import v27_humaneval as he,v31_official as op


def code_diagnostics(code,detail,entry):
    result={'code_extracted':code is not None,'syntax_error':detail=='syntax_error',
            'entry_point_present':False,'substantive_function':False,'stub_only':False,'docstring_only':False}
    if code is None:return result
    tree=ast.parse(code)
    fn=next((n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==entry),None)
    if fn is None:return result
    result['entry_point_present']=True
    body=list(fn.body)
    if body and isinstance(body[0],ast.Expr) and isinstance(body[0].value,ast.Constant) and isinstance(body[0].value.value,str):body=body[1:]
    result['docstring_only']=not body
    stub=bool(body) and all(isinstance(n,ast.Pass) or isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant) and n.value.value is Ellipsis for n in body)
    result['stub_only']=stub;result['substantive_function']=bool(body) and not stub
    return result


def summarize(rs):
    x=aggregate(rs);x['skipped_tiles']=x['eligible_tiles']-x['kept_tiles']
    x['eos_rate']=x['finished']/x['requests'];x['output_cap_rate']=x['caps']/x['requests']
    x['instrumented_gpu_seconds']=sum(r.get('instrumented_seconds',0.) for r in rs)
    x['discovery_qk_pairs']=x['counts'].get('discovery_qk_pairs',0)
    x['projected_value_tokens']=x['counts'].get('projected_value_tokens',0)
    x['native_safety_cap_canvases']=sum(r.get('native_safety_cap_canvases',0) for r in rs) if all('native_safety_cap_canvases' in r for r in rs) else None
    x['native_safety_cap_rate']=x['native_safety_cap_canvases']/x['C'] if x['native_safety_cap_canvases'] is not None else None
    if all('code_diagnostics' in r for r in rs):
        x['humaneval_diagnostics']={key:sum(r['code_diagnostics'][key] for r in rs) for key in rs[0]['code_diagnostics']}
    return x


def compatible(new,old):
    a={(r['id'],r['seed']):r for r in new};b={(r['id'],r['seed']):r for r in old}
    assert a.keys()==b.keys()
    for key,r in a.items():
        q=b[key]
        for f in ('prompt_sha256','prompt_tokens','generation_cap'):assert r[f]==q[f],(key,f)
    return contrasts(new,old)


def baselines(model,suite):
    source=HISTORICAL[3] if suite=='longbench_v2' else HISTORICAL[2] if (model,suite)==('trado','ruler32k') else HISTORICAL[0]
    old=[r for r in rows(source) if (r['model'],r['suite'])==(model,suite)]
    wanted=['dense_native','allkept_fa4','mass_topk_k512_reuse_r4' if suite=='longbench_v2' else 'mass_topk_reuse_r4',
            'value_v3a_singleton_k512_reuse_r4' if suite=='longbench_v2' else 'value_v3a_singleton_reuse_r4']
    if suite=='longbench_v2':wanted.append('value_v2_current_tile_init_gaussian32_reuse_r4')
    else:
        old.extend(r for r in rows(HISTORICAL[1]) if (r['model'],r['suite'])==(model,suite))
        wanted.append('value_v2_current_tile_init_gaussian32_reuse_r4')
        if (model,suite)!=('trado','ruler32k'):
            old.extend(r for r in rows(HISTORICAL[4]) if (r['model'],r['suite'])==(model,suite))
            wanted.append(ARMS['blasst'])
        else:
            old.extend(r for r in rows(HISTORICAL[4]) if (r['model'],r['suite'])==(model,suite))
            wanted.append(ARMS['blasst'])
    result={}
    for arm in wanted:
        part=[dict(r,quality=r.get('quality',float(r.get('correct',False)))) for r in old if r['arm']==arm]
        # TraDo RULER supplement includes the preserved V2 records as well.
        unique={}
        for r in part:
            key=r['id'],r['seed']
            if key in unique:assert r['output_sha256']==unique[key]['output_sha256']
            unique[key]=r
        assert unique,(model,suite,arm,'missing baseline')
        result[arm]=list(unique.values())
    return result


def historical_he_diagnostics(model,arm,records,dataset):
    if all('code_diagnostics' in r for r in records):return
    if arm==ARMS['blasst']:
        paths=(BLASST/'panels'/model/'humaneval').glob('attempt*/runs/shard*/attempt*/private/generation.private.jsonl')
    elif arm=='value_v2_current_tile_init_gaussian32_reuse_r4':
        paths=(PREVIOUS/'panels'/model/'humaneval').glob('attempt*/runs/shard*/attempt*/private/generation.private.jsonl')
    else:paths=(BASE/'runs'/model/'humaneval'/arm).glob('shard*/attempt*/private/generation.private.jsonl')
    raw={}
    for path in paths:
        for r in rows(path):raw[(r['id'],r['seed'],r['output_sha256'])]=r
    for r in records:
        private=raw.get((r['id'],r['seed'],r['output_sha256']))
        if private is None:continue
        row=dataset[r['id']];code,detail=he.extract_code('<channel|>'+final_text(private['text']),row['gold']['entry_point'])
        r['code_diagnostics']=code_diagnostics(code,detail,row['gold']['entry_point'])


def main(root):
    p=verify(root);index=1
    while (root/f'analysis{index:03}').exists():index+=1
    out=root/f'analysis{index:03}';out.mkdir()
    he.sandbox_preflight();numeric,numeric_source=op.aime_numeric_score();extract=extractor()
    from dllm.evaluation.ruler.official import load_scorers,verify_checkout
    ruler_source=verify_checkout(ROOT/'reference/RULER');scorers=load_scorers(ROOT/'reference/RULER')
    scored=[];summaries={};shards=[];panels={}
    for variant,model,suite in ORDER:
        markers=list((root/'panels'/variant/model/suite).glob('attempt*/generation_complete.json'))
        assert len(markers)==1,(variant,model,suite,'complete attempt uniqueness')
        leaf=markers[0].parent;panel=read(leaf/'protocol.json');done=read(markers[0])
        assert done['status']=='complete' and done['panel_protocol_sha256']==sha(leaf/'protocol.json')
        assert panel['root_protocol_sha256']==sha(root/'protocol.json') and panel['source_sha256']==p['source_sha256']
        assert panel['manifest_sha256']==p['input_sha256'][model+'/'+suite]
        assert read(leaf/'qualification/kernel_receipt.json')['status']=='pass'
        assert read(leaf/'qualification/control_receipt.json')['status']=='pass'
        selected=read(leaf/'calibration/selected_threshold.json')
        assert not selected['accuracy_used'] and not selected['threshold_transfer'] and selected['status']=='frozen'
        data=read(root/'private/data'/model/f'{suite}.json');byid={r['id']:r for r in data}
        cells=[(r,s) for r in data for s in r['seeds']];records=[]
        for shard in range(1,9):
            dest=leaf/'runs'/f'shard{shard:03}'/'attempt001';config=read(dest/'config.json');receipt=read(dest/'receipt.json')
            assert read(dest/'final_complete.json')['status']=='complete'
            assert receipt['records_sha256']==sha(dest/'records.jsonl') and receipt['config_sha256']==sha(dest/'config.json')
            assert config['root_protocol_sha256']==sha(root/'protocol.json') and config['panel_protocol_sha256']==sha(leaf/'protocol.json')
            assert config['manifest_sha256']==p['input_sha256'][model+'/'+suite] and config['model_revision']==p['model_revisions'][model]
            assert config['parameter']==selected['parameter']
            public=rows(dest/'records.jsonl');private=rows(dest/'private/generation.private.jsonl')
            expected={(r['id'],s) for i,(r,s) in enumerate(cells) if i%8==shard-1}
            assert len(public)==len(private)==len(expected)==receipt['requests']==config['requests']
            assert {(r['id'],r['seed']) for r in public}==expected
            for r,pr in zip(public,private):
                row=byid[r['id']]
                for key in ('id','seed','counts','output_tokens','output_sha256','prompt_sha256','prompt_tokens','finished','generation_cap'):assert r[key]==pr[key]
                assert hashlib.sha256(json.dumps(pr['tokens']).encode()).hexdigest()==r['output_sha256']
                assert hashlib.sha256(row['prompt'].encode()).hexdigest()==r['prompt_sha256']
                assert r['root_protocol_sha256']==sha(root/'protocol.json') and r['panel_protocol_sha256']==sha(leaf/'protocol.json')
                assert r['generation_cap']==p['caps'][model][suite] and r['parameter']==selected['parameter']
                c=r['counts'];counter='blasst_selection_layer_calls' if variant.startswith('blasst') else 'cgate_current_tile_selection_layer_calls'
                assert c[counter]==c['selection_layer_calls']>0 and 0<c['kept_tiles']<=c['eligible_tiles']
                if variant.startswith('blasst'):assert not c.get('projected_value_tokens',0) and 0<r['lambda_min']<=r['lambda_max']
                else:
                    assert r['cgate_audit']['completed_calls']==c['denoising_forwards']
                    assert r['cgate_audit']['first_calls']>=c['canvases']
                text=final_text(pr['text']);extra={}
                if suite=='humaneval':
                    code,detail=he.extract_code('<channel|>'+text,row['gold']['entry_point'])
                    quality=float(he.run_test(he.program_for(row['gold'],code))[0]) if code else 0.
                    extra['code_diagnostics']=code_diagnostics(code,detail,row['gold']['entry_point'])
                elif suite=='aime26':quality=float(numeric(text,row['gold'])['correct']);detail='official_aime_exact'
                elif suite=='longbench_v2':
                    answer=extract(pr['text'].strip());quality=float(answer==row['gold']);detail='official_longbench_v2'
                    extra['parsed']=answer is not None
                    assert r['input_sha256']==row['input_sha256'] and r['prompt_tokens']==row['prompt_tokens']
                else:quality=scorers[row['task_base']]([row.get('answer_prefix','')+text],[row['gold']])/100.;detail='official_ruler_fractional'
                records.append(dict(r,quality=quality,score_detail=detail,**extra))
            shards.append({'variant':variant,'model':model,'suite':suite,'shard':shard,
                           'records_sha256':sha(dest/'records.jsonl'),'receipt_sha256':sha(dest/'receipt.json'),'gpu_uuid':config['gpu_uuid']})
        assert len(records)==len(cells) and len({(r['id'],r['seed']) for r in records})==len(cells)
        x=summarize(records)
        assert (x['eligible_tiles'],x['kept_tiles'])==(done['eligible_tiles'],done['kept_tiles'])
        x.update(calibration=selected,parameter=selected['parameter'],target=panel['target'],target_reached=done['target_reached'],
                 gpu_ownership_seconds=done['gpu_ownership_seconds'],calibration_transductive=panel['transductive'])
        if variant.startswith('blasst'):x.update(lambda_min=min(r['lambda_min'] for r in records),lambda_max=max(r['lambda_max'] for r in records))
        key='/'.join((variant,model,suite));summaries[key]=x;panels[key]=records;scored.extend(records)
    assert len(scored)==p['requests']==3261 and len({s['gpu_uuid'] for s in shards})==1
    comparisons={};paired={};fairness={}
    for model in PINS:
        for suite in ('aime26','humaneval','ruler128k' if model=='llada22' else 'ruler32k','longbench_v2'):
            reference=baselines(model,suite);fresh={ARMS[v]:panels['/'.join((v,model,suite))] for v,m,s in ORDER if (m,s)==(model,suite)}
            allarms={**reference,**fresh};key=model+'/'+suite
            if suite=='humaneval':
                dataset={r['id']:r for r in read(root/'private/data'/model/'humaneval.json')}
                for arm,rs in allarms.items():historical_he_diagnostics(model,arm,rs,dataset)
            comparisons[key]={a:summarize(rs) for a,rs in allarms.items()}
            paired[key]={a:{b:compatible(rs,ref) for b,ref in reference.items() if a!=b} for a,rs in fresh.items()}
            fairness[key]={'prompt_seed_cap_identity':True,'reference_arms':list(reference),
                           'numerical_snapshot':PINS[model],'model_revision':p['model_revisions'][model]}
    # Verify the prior completed runtime pins against the new frozen numerical snapshots.
    for historical in (read(LONGBENCH/'protocol.json'),read(BLASST/'protocol.json')):
        for m in PINS:
            for name in ('multi_model_attention','multi_model_runtime','v31_value_kernels','v31_value_selectors','v31_value_summary','v27_fa4','worker'):
                assert historical['source_sha256'][m+'_'+name]==p['source_sha256'][m+'_'+name]
            assert historical['model_revisions'][m]==p['model_revisions'][m] if 'model_revisions' in historical else True
    write(out/'summary.json',summaries);write(out/'comparison.json',comparisons);write(out/'paired.json',paired);write(out/'fairness.json',fairness)
    with (out/'scored_records.jsonl').open('x') as f:
        for r in scored:f.write(json.dumps(r)+'\n')
    lines=['# BLASST, CTI and native C-gate follow-up','',
        'Previously examined exploratory cohorts. Official scores; all full-panel sparsity misses retained.','',
        '| Model | Benchmark | Method | Accuracy | Full credit | N | C | T | N/request | C/request | N/C | T/request | Sparsity | EOS / output cap |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key,arms in comparisons.items():
        m,s=key.split('/')
        for a,x in arms.items():
            lines.append(f"| {m} | {s} | {a} | {100*x['accuracy']:.2f}% | {x['full_credit']}/{x['requests']} | {x['N']} | {x['C']} | {x['T']} | {x['N_per_request']:.2f} | {x['C_per_request']:.2f} | {x['N_per_C']:.3f} | {x['mean_output_tokens']:.1f} | {100*x['consumer_sparsity']:.3f}% | {x['finished']} / {x['caps']} |")
    lines+=['','New-cell calibration and physical work:','',
        '| Variant/model/task | Parameter | Calibration sparsity | Full sparsity | Target met | Eligible | Kept | Skipped | Discovery QK pairs | GPU ownership seconds |',
        '|---|---:|---:|---:|---|---:|---:|---:|---:|---:|']
    for key,x in summaries.items():
        lines.append(f"| {key} | {x['parameter']:.9g} | {100*x['calibration']['sparsity']:.3f}% | {100*x['consumer_sparsity']:.3f}% | {x['target_reached']} | {x['eligible_tiles']} | {x['kept_tiles']} | {x['skipped_tiles']} | {x['discovery_qk_pairs']} | {x['gpu_ownership_seconds']:.1f} |")
    lines+=['','Native samplers/output caps, input contexts, exact benchmark cohorts and selector definitions are frozen in the linked specification and protocol.json. AIME has 30 questions x seeds42/43/44, HumanEval164 seed42, RULER130 balanced10/task seed42 at128K LLaDA/32K TraDo; LongBench395 Short+Medium LLaDA/180 Short TraDo seed42 cap128 with existing middle truncation.','',
        'All denoising layers; Q128/KV64; full-D128 FA4 sparse consumer; dense prefill/commit; four-call reuse; no cross-canvas carry. BLASST-CTI seeds all current mandatory tiles before its oldest-to-newest prefix scan and updates seen-max on skipped tiles. C-gated V2-CTI weights row risk before Q128 maximum, with native first-call weight4, causal prior-call native transfer/confidence and structural reset; native proposal/acceptance/edit/EOS/stopping untouched.','',
        'Count-only calibration is independent per cell, with no accuracy/output-length/parseability selection. The target is48-52% for AIME/HumanEval/RULER and97.5-98.5% for LongBench. Calibration and full-panel misses remain; no matched-sparsity claim for misses. Parameter means log_kappa for BLASST variants (lambda=exp(log_kappa)/context_tokens) or V2 risk threshold for C-gate; exact achieved lambda ranges and candidate records are in summary.json.','',
        'Sparsity is skipped/eligible physical denoising-consumer tiles including mandatory and reused tiles. Selector discovery, dense prefill/commits are excluded and reported separately. GPU ownership seconds include model loading/qualification/calibration/generation within each worker; instrumented generation seconds are also retained. These are accounting runs, not clean latency measurements; no speedup inference.','',
        'HumanEval parse/syntax/substantive-function diagnostics are in comparison.json. Native safety-cap rates are recorded for new variants; historical arms without per-canvas cap instrumentation are null, not zero. EOS/output-cap counts and rates are separate.','',
        'Paired 10000-resample question bootstrap intervals are in paired.json. Three AIME seeds cluster by problem. Previously examined cohorts are exploratory; nonsignificance does not establish noninferiority. Source, official scorer, native observer AST, exact all-kept replay, CPU/CUDA mask/FP32 consumer, shard/private hash, coverage/privacy/fairness and protected historical-file audits pass. Stopped DiffusionGemma remains stopped.','']
    (out/'README.md').write_text('\n'.join(lines))
    for path,digest in read(root/'historical_readonly_inventory.json').items():assert sha(ROOT/path)==digest,('historical drift',path)
    forbidden={'prompt','gold','text','tokens','answer','completion'}
    for r in scored:assert not (set(r)&forbidden)
    verify(root)
    write(out/'receipt.json',{'status':'pass','cells':18,'requests':3261,'source_sha256':p['source_sha256'],
          'protocol_sha256':sha(root/'protocol.json'),'summary_sha256':sha(out/'summary.json'),
          'report_sha256':sha(out/'README.md'),'scored_records_sha256':sha(out/'scored_records.jsonl'),
          'shards':shards,'historical_hashes_unchanged':True,'private_token_hashes_verified':True,
          'fairness_audit':True,'privacy_audit':True,'aime_scorer':numeric_source,'ruler_scorer':ruler_source,
          'humaneval_scorer_sha256':sha(Path(he.__file__))})
    write(root/'final_complete.json',{'status':'complete','cells':18,'requests':3261,'analysis':out.name,'receipt_sha256':sha(out/'receipt.json')})
    print(json.dumps({'status':'complete','cells':18,'requests':3261}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);a=parser.parse_args();main(a.root.resolve())
