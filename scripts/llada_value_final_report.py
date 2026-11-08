"""Official descriptive quality and clean latency for both frozen pilot families."""
import argparse,ast,collections,hashlib,json,statistics,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.llada_value_native import read,rows,write,append,sha
from scripts.multi_model_score import final_text
def main(base_root,fast_root,out):
    from scripts import llada_value_reserved as standard,llada_value_fast_native as fast
    if read(fast_root/'protocol.json').get('control_reuse'):
        from scripts import llada_value_warp_native as fast
    def arms(p):return [*p.get('control_reuse',{}),*p['arms']]
    families={'reference_pipeline':(base_root,standard),'optimized_io_reuse':(fast_root,fast)}
    for root,runner in families.values():
        p=runner.verify(root);marker=read(root/'generation_complete.json');assert marker['status']=='complete' and marker['protocol_sha256']==sha(root/'protocol.json')
    bp=standard.verify(base_root);fp=fast.verify(fast_root)
    assert all(bp[k]==fp[k] for k in ('inputs','cohort','thresholds','model_revision','model_files','reservation','native_output_caps')),'family fairness mismatch'
    out.mkdir(parents=True,exist_ok=False)
    from scripts import v27_humaneval as he
    from scripts.v31_official import aime_numeric_score
    from scripts.longbench_multimodel_report import extractor
    from dllm.evaluation.ruler.official import load_scorers,verify_checkout
    he.sandbox_preflight();aime,asource=aime_numeric_score();ruler=load_scorers('reference/RULER');lb=extractor()
    write(out/'scorer_identity.json',{'aime':asource,'humaneval_source_sha256':sha(Path(he.__file__)),'ruler':verify_checkout('reference/RULER'),'longbench_scorer_sha256':sha(ROOT/'scripts/longbench_multimodel_report.py'),'text_extraction_sha256':sha(ROOT/'scripts/multi_model_score.py'),'report_source_sha256':sha(Path(__file__)),'held_out':False,'cohorts':'previously examined bounded performance pilot; no full benchmark quality claim'})
    scored={};receipts=[]
    for family,(root,runner) in families.items():
        p=runner.verify(root)
        for arm in arms(p):
            source_root=root
            if arm in p.get('control_reuse',{}):
                reuse=p['control_reuse'][arm];source_root=ROOT/reuse['root']
                assert sha(source_root/'benchmark'/arm/'attempt001/final_complete.json')==reuse['marker_sha256']
                assert sha(source_root/'benchmark'/arm/'attempt001/records.jsonl')==reuse['records_sha256']
                original=read(source_root/'protocol.json')
                assert all(original[k]==p[k] for k in ('inputs','cohort','thresholds','model_revision','model_files','reservation','native_output_caps')),'reused control identity mismatch'
            leaf=source_root/'benchmark'/arm/'attempt001';done=read(leaf/'final_complete.json');assert done['source_protocol_sha256']==sha(source_root/'protocol.json')
            pub=rows(leaf/'records.jsonl');private=rows(leaf/'private/generation.private.jsonl');assert len(pub)==len(private)==done['requests']==12
            grouped=collections.defaultdict(list)
            for r,pr in zip(pub,private):
                assert all(pr[k]==v for k,v in r.items()),'public/private mismatch'
                assert hashlib.sha256(json.dumps(pr['tokens']).encode()).hexdigest()==r['output_sha256'] and len(pr['tokens'])==r['T']
                assert r['timed_triton_compiles']==r['timed_cute_compiles']==r['timed_cuda_graph_captures']==0
                c=next(c for c in p['cohort'] if (c['suite'],c['id'],c['seed'])==(r['suite'],r['id'],r['seed']))
                assert all(r[k]==v for k,v in c.items())
                grouped[(r['suite'],r['id'])].append(pr)
            assert len(grouped)==6
            for (suite,qid),rs in grouped.items():
                assert len(rs)==2 and {r['repeat'] for r in rs}=={0,1}
                assert all(rs[0][k]==rs[1][k] for k in ('N','C','T','finished','counts','output_sha256')),'repeat drift'
                item=next(r for r in read(root/'private/data'/f'{suite}.json') if r['id']==qid)
                assert hashlib.sha256(item['prompt'].encode()).hexdigest()==rs[0]['prompt_sha256']
                text=final_text(rs[0]['text']);diag={}
                if suite=='aime26':quality=float(aime(text,item['gold'])['correct'])
                elif suite=='humaneval':
                    code,detail=he.extract_code('<channel|>'+text,item['gold']['entry_point'])
                    quality=float(he.run_test(he.program_for(item['gold'],code))[0]) if code else 0.
                    diag={'code_extracted':code is not None,'syntax_error':detail=='syntax_error','entry_point_present':False,'substantive_function':False}
                    if code:
                        tree=ast.parse(code);fn=next((n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==item['gold']['entry_point']),None);diag['entry_point_present']=fn is not None
                        body=list(fn.body) if fn else []
                        if body and isinstance(body[0],ast.Expr) and isinstance(body[0].value,ast.Constant) and isinstance(body[0].value.value,str):body=body[1:]
                        diag['substantive_function']=bool(body) and not all(isinstance(n,ast.Pass) or isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant) and n.value.value is Ellipsis for n in body)
                elif suite=='ruler128k':quality=ruler[item['task_base']]([item.get('answer_prefix','')+text],[item['gold']])/100.
                else:quality=float(lb(rs[0]['text'].strip())==item['gold'])
                r={k:v for k,v in rs[0].items() if k not in ('text','tokens','repeat','request_wall_seconds','request_cuda_seconds')}
                r.update(family=family,quality=quality,full_credit=quality==1.,code_diagnostics=diag,request_wall_seconds=statistics.median(x['request_wall_seconds'] for x in rs),request_cuda_seconds=statistics.median(x['request_cuda_seconds'] for x in rs),N_per_C=r['N']/r['C'],sparsity=1-r['counts']['kept_tiles']/r['counts']['eligible_tiles'],eos=r['finished'],output_cap=(not r['finished'] and r['T']>=r['cap']))
                scored[(family,arm,suite,qid)]=r;append(out/'scored_records.jsonl',r)
            receipts.append({'family':family,'arm':arm,'protocol_sha256':sha(root/'protocol.json'),'source_protocol_sha256':sha(source_root/'protocol.json'),'reused_control':source_root!=root,'public_sha256':sha(leaf/'records.jsonl'),'private_sha256':sha(leaf/'private/generation.private.jsonl'),'completion_sha256':sha(leaf/'final_complete.json')})
    summaries={}
    for family,(root,_) in families.items():
        p=read(root/'protocol.json')
        for arm in arms(p):
            for suite in ('aime26','humaneval','ruler128k','longbench_v2'):
                rs=[r for (f,a,s,i),r in scored.items() if (f,a,s)==(family,arm,suite)]
                count=collections.Counter()
                for r in rs:count.update(r['counts'])
                n=len(rs);N=sum(r['N'] for r in rs);C=sum(r['C'] for r in rs);T=sum(r['T'] for r in rs)
                summaries[f'{family}/{arm}/{suite}']={'requests':n,'official_score':statistics.mean(r['quality'] for r in rs),'full_credit':sum(r['full_credit'] for r in rs),'N':N,'C':C,'T':T,'N_per_request':N/n,'C_per_request':C/n,'N_per_C':N/C,'T_per_request':T/n,'eos':sum(r['eos'] for r in rs),'cap_hits':sum(r['output_cap'] for r in rs),'eligible_tiles':count['eligible_tiles'],'kept_tiles':count['kept_tiles'],'skipped_tiles':count['eligible_tiles']-count['kept_tiles'],'sparsity':1-count['kept_tiles']/count['eligible_tiles'],'median_repeat_wall_seconds_total':sum(r['request_wall_seconds'] for r in rs),'counts':dict(count)}
    write(out/'summary.json',summaries)
    comparisons=[]
    for cell in bp['cohort']:
        s,i=cell['suite'],cell['id']
        for method in ('online_v2_cti','online_cgate'):
            a=scored[('optimized_io_reuse',method,s,i)];d=scored[('optimized_io_reuse','dense_flash',s,i)]
            refmethod='reference_cgate' if 'cgate' in method else 'reference_v2_cti';r=scored[('reference_pipeline',refmethod,s,i)]
            old=scored[('reference_pipeline',method,s,i)];dense_old=scored[('reference_pipeline','dense_flash',s,i)]
            comparisons.append({'suite':s,'id':i,'method':method,'vs_matched_dense':d['request_wall_seconds']/a['request_wall_seconds'],'vs_original_reference_pipeline':r['request_wall_seconds']/a['request_wall_seconds'],'vs_previous_optimized_consumer':old['request_wall_seconds']/a['request_wall_seconds'],'dense_KV_staging_gain':dense_old['request_wall_seconds']/d['request_wall_seconds'],'same_reference_output':a['output_sha256']==r['output_sha256'],'same_reference_NCT':(a['N'],a['C'],a['T'])==(r['N'],r['C'],r['T']),'quality_delta':a['quality']-r['quality']})
    write(out/'comparison.json',{'records':comparisons,'descriptive_only':True,'quality_replicates':'timing repeats deduplicated; only six unique questions across four benchmarks','noninferiority_claim':False})
    lines=['# LLaDA value-aware kernel optimization','','Six previously examined questions, seed42: one AIME26, two HumanEval, one RULER128K and one each LongBench Short/Medium. Original prompts, native samplers and caps (32768/1024/128/128) are unchanged. Each arm has one full warmup plus two timed repeats. Scores below describe this pilot only.','',
    'All arms run under the same exclusive GPU reservation and private MPS configuration. Both families use the original Triton block-causal dense prefill/commit. The second family applies KV staging to its dense controls too. Reference/optimized physical-work readbacks occur after timing. Zero Triton/CuTe compilations and zero graph captures occurred during clean requests.','',
    '| Cell | Implementation | Method | Official score | N | C | N/C | T | Sparsity | Request s | EOS / cap |','|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for cell in bp['cohort']:
        s,i=cell['suite'],cell['id']
        for family,(root,_) in families.items():
            for arm in arms(read(root/'protocol.json')):
                r=scored[(family,arm,s,i)]
                lines.append(f"| {s}/{i} | {family} | {arm} | {100*r['quality']:.1f}% | {r['N']} | {r['C']} | {r['N_per_C']:.2f} | {r['T']} | {100*r['sparsity']:.2f}% | {r['request_wall_seconds']:.3f} | {int(r['eos'])}/{int(r['output_cap'])} |")
    lines+=['','Ratios above1 mean faster. Changed outputs/trajectories prevent attributing the full request difference to kernel scheduling. The reference-pipeline comparison also includes the separately measured common KV staging benefit.','',
    '| Cell | Method | Versus matched dense | Versus original value pipeline | Same reference output | Same N/C/T |','|---|---|---:|---:|---|---|']
    for r in comparisons:lines.append(f"| {r['suite']}/{r['id']} | {r['method']} | {r['vs_matched_dense']:.3f}x | {r['vs_original_reference_pipeline']:.3f}x | {r['same_reference_output']} | {r['same_reference_NCT']} |")
    lines+=['','Completed dense/all-kept controls are reused only after source receipts and model/prompt/seed/cap/threshold/runtime identity checks. Their source protocols remain explicit in audit.json. The second family runtime is: '+fp['runtime']+'.','',
    'Refresh, held and dense attention timings on identical captured tensors are in the parent operator records; GPU-event spans include launch gaps and are distinct from native request times. Exact masks passed60 native states; output relative-L2 limit0.004 was frozen before testing. C-gate history/weights passed120 bitwise cases; staging passed byte-identity and all-kept native replay. The new-consumer all-kept arm exposes floating-point reduction effects.','',
    'Failed attempts, the stopped non-MPS family and all historical results remain preserved. No full-benchmark quality, noninferiority or speedup from sparsity is claimed. Small exploratory cohorts cannot establish accuracy preservation. Prompts, gold, tokens, raw generations and activation tensors remain private. Complete numeric work and HumanEval diagnostics are in scored_records.jsonl and summary.json.']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    for root,runner in families.values():runner.verify(root)
    historical=read(ROOT/'results/llada22_value_blasst_analysis_20261107/attempt001/analysis_receipt.json')['input_sha256']
    assert all(sha(ROOT/p)==d for p,d in historical.items()),'historical evidence drift'
    write(out/'audit.json',{'status':'pass','families':2,'arms':len(receipts),'unique_questions':6,'timing_requests':132,'public_private_and_input_joins':True,'same_runtime_repeat_output_NCT_counts_exact':True,'historical_input_files_unchanged':len(historical),'receipts':receipts,'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()})
    write(out/'final_complete.json',{'status':'complete','summary_sha256':sha(out/'README.md'),'audit_sha256':sha(out/'audit.json'),'scored_sha256':sha(out/'scored_records.jsonl')})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('fast',type=Path);p.add_argument('output',type=Path);a=p.parse_args();main(a.base.resolve(),a.fast.resolve(),a.output.resolve())
