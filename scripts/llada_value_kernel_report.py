"""Sanitized completed-pilot report, official scorers and identity audits."""
import argparse,ast,collections,hashlib,json,statistics,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.llada_value_native import verify,read,rows,sha,write,append,ARMS,sources
from scripts.multi_model_score import final_text

def main(root,out):
 p=verify(root);assert read(root/'generation_complete.json')['status']=='complete'
 assert read(root/'native_states/attempt001/final_complete.json')['status']=='complete'
 assert read(root/'operators/attempt001/final_complete.json')['status']=='complete'
 out.mkdir(parents=True,exist_ok=False)
 from scripts import v27_humaneval as he
 from scripts.v31_official import aime_numeric_score
 from scripts.longbench_multimodel_report import extractor
 from dllm.evaluation.ruler.official import load_scorers,verify_checkout
 numeric,ns=aime_numeric_score();ruler=load_scorers('reference/RULER');he.sandbox_preflight();lb=extractor()
 write(out/'scorer_identity.json',{'report_source_sha256':sha(Path(__file__)),'aime':ns,'ruler':verify_checkout('reference/RULER'),'official_scorers':{n:sha(v) for n,v in sources().items() if 'scorer' in n or n=='text_extraction'},'same_runtime_repeats_deduplicated':True,'cohorts':'previously examined six-case performance pilot; not full benchmark accuracy'})
 tables={};evidence=[]
 for arm in ARMS:
  leaf=root/'benchmark'/arm/'attempt001';marker=read(leaf/'final_complete.json')
  assert marker['source_protocol_sha256']==sha(root/'protocol.json')
  pub=rows(leaf/'records.jsonl');private=rows(leaf/'private/generation.private.jsonl');assert len(pub)==len(private)==marker['requests']==12
  joined=collections.defaultdict(list)
  for r,pr in zip(pub,private):
   assert all(r[k]==pr[k] for k in r)
   assert hashlib.sha256(json.dumps(pr['tokens']).encode()).hexdigest()==r['output_sha256']
   assert r['arm']==arm and r['timed_triton_compiles']==r['timed_cuda_graph_captures']==0
   expected=next(c for c in p['cohort'] if (c['suite'],c['id'],c['seed'])==(r['suite'],r['id'],r['seed']))
   assert all(r[k]==v for k,v in expected.items())
   joined[(r['suite'],r['id'])].append(pr)
  assert len(joined)==len(p['cohort'])
  for (suite,qid),rs in joined.items():
   assert len(rs)==2 and {r['repeat'] for r in rs}=={0,1}
   assert all(rs[0][k]==rs[1][k] for k in ('N','C','T','output_sha256','counts','finished')),'repeat drift'
   item=next(r for r in read(root/'private/data'/f'{suite}.json') if r['id']==qid)
   assert hashlib.sha256(item['prompt'].encode()).hexdigest()==rs[0]['prompt_sha256']
   text=final_text(rs[0]['text']);diag={}
   if suite=='aime26':score=float(numeric(text,item['gold'])['correct'])
   elif suite=='humaneval':
    code,detail=he.extract_code('<channel|>'+text,item['gold']['entry_point'])
    score=float(he.run_test(he.program_for(item['gold'],code))[0]) if code else 0.
    diag={'code_extracted':code is not None,'syntax_error':detail=='syntax_error','substantive_function':False}
    if code:
     tree=ast.parse(code);fn=next((n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==item['gold']['entry_point']),None)
     body=list(fn.body) if fn else []
     if body and isinstance(body[0],ast.Expr) and isinstance(body[0].value,ast.Constant) and isinstance(body[0].value.value,str):body=body[1:]
     diag['substantive_function']=bool(body) and not all(isinstance(n,ast.Pass) or isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant) and n.value.value is Ellipsis for n in body)
   elif suite=='ruler128k':score=ruler[item['task_base']]([item.get('answer_prefix','')+text],[item['gold']])/100.
   else:score=float(lb(rs[0]['text'].strip())==item['gold'])
   base={k:v for k,v in rs[0].items() if k not in ('text','tokens','repeat','request_wall_seconds','request_cuda_seconds')}
   base.update(quality=score,full_credit=score==1.,official_score=score,code_diagnostics=diag,request_wall_seconds=statistics.median(r['request_wall_seconds'] for r in rs),request_cuda_seconds=statistics.median(r['request_cuda_seconds'] for r in rs),N_per_C=rs[0]['N']/rs[0]['C'],sparsity=1-rs[0]['counts']['kept_tiles']/rs[0]['counts']['eligible_tiles'])
   tables[(arm,suite,qid)]=base;append(out/'scored_records.jsonl',base)
  evidence.append({'arm':arm,'records_sha256':sha(leaf/'records.jsonl'),'private_sha256':sha(leaf/'private/generation.private.jsonl'),'marker_sha256':sha(leaf/'final_complete.json')})
 comparisons=[]
 for arm in ('online_v2_cti','online_cgate'):
  reference='reference_cgate' if arm=='online_cgate' else 'reference_v2_cti'
  for cell in p['cohort']:
   s,i=cell['suite'],cell['id'];a=tables[(arm,s,i)];b=tables[(reference,s,i)];d=tables[('dense_flash',s,i)]
   comparisons.append({'arm':arm,'suite':s,'id':i,'relative_to_reference':b['request_wall_seconds']/a['request_wall_seconds'],'relative_to_dense':d['request_wall_seconds']/a['request_wall_seconds'],'same_reference_output':a['output_sha256']==b['output_sha256'],'same_reference_NCT':(a['N'],a['C'],a['T'])==(b['N'],b['C'],b['T']),'accuracy_difference_vs_reference':a['quality']-b['quality'],'kept_work_ratio_vs_reference':a['counts']['kept_tiles']/b['counts']['kept_tiles']})
 write(out/'comparison.json',{'records':comparisons,'paired_unit':'problem; one seed, two repeats are timing replicates, not quality replicates','accuracy_intervals':'not informative with one or two questions per benchmark; no general accuracy claim','noninferiority_claim':False})
 operators=rows(root/'operators/attempt001/records.jsonl')
 lines=['# LLaDA online value kernel optimization','','Previously examined six-case native performance pilot, seed42. Two clean timing repeats after one full warmup; official scores use one output per question. This is not a full benchmark rerun. Dense decode explicitly uses Flash SDPA; all arms share the established Triton block-causal dense prefill/commit, native samplers, prompts and caps.','',
 '| Benchmark / item | Method | Official score | N | C | N/C | T | Sparsity | Request s | CUDA elapsed s | EOS |',
 '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 labels={'dense_flash':'Dense Flash','allkept_fa4':'All-kept FA4','reference_v2_cti':'Reference V2-CTI','online_v2_cti':'Optimized V2-CTI','reference_cgate':'Reference C-gate','online_cgate':'Optimized C-gate'}
 for cell in p['cohort']:
  for arm in ARMS:
   r=tables[(arm,cell['suite'],cell['id'])]
   lines.append(f"| {cell['suite']} / {cell['id']} | {labels[arm]} | {100*r['quality']:.1f}% | {r['N']} | {r['C']} | {r['N_per_C']:.2f} | {r['T']} | {100*r['sparsity']:.2f}% | {r['request_wall_seconds']:.3f} | {r['request_cuda_seconds']:.3f} | {int(r['finished'])} |")
 lines+=['','Latency ratios below are native request comparisons. A changed output/trajectory prevents attributing the entire difference to kernel scheduling.','',
 '| Benchmark / item | Method | Speed ratio vs reference | Speed ratio vs dense | Same reference output | Same N/C/T |',
 '|---|---|---:|---:|---|---|']
 for r in comparisons:lines.append(f"| {r['suite']} / {r['id']} | {labels[r['arm']]} | {r['relative_to_reference']:.3f}x | {r['relative_to_dense']:.3f}x | {r['same_reference_output']} | {r['same_reference_NCT']} |")
 lines+=['','Same-input operator CUDA event times (microseconds), including projection and once-per-refresh list compaction. Cached refresh uses committed-prefix projections; held calls use the frozen list only. Graph setup/capture is excluded; native request timings above are eager.','',
 '| Benchmark / keys | Method | Kept sparsity | Dense | Reference refresh | First refresh | Cached refresh | Held | Graph cached refresh | Graph held |',
 '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for r in operators:
  nums=[r[x]['cuda_us'] for x in ('dense_flash','reference_refresh','refresh_first','refresh_cached','held','refresh_cached_graph','held_graph')]
  lines.append(f"| {r['suite']} / {r['keys']} | {'C-gate' if r['gated'] else 'V2-CTI'} | {100*r['sparsity']:.2f}% | "+' | '.join(f'{v:.1f}' for v in nums)+' |')
 lines+=['','Exact reference masks are required on captured native states. Output consumers are checked against FP32 within the predeclared relative-L2 limit0.004; fused/tiled reductions need not be bitwise identical to FA4. Failed attempts are preserved. Thresholds, first-call C-gate protection, native stopping and output limits are unchanged. No speedup is inferred from sparsity; no noninferiority claim is made.','',
 'Raw prompts, answers, token IDs, activation tensors and generations remain private. Public numeric records include physical tile counts, discovery work and projection work. GPU event spans include launch gaps; they are not a measurement of summed kernel busy time.']
 (out/'README.md').write_text('\n'.join(lines)+'\n')
 verify(root)
 write(out/'audit.json',{'status':'pass','protocol_sha256':sha(root/'protocol.json'),'sources_match':True,'complete_arm_count':len(ARMS),'unique_cells':len(p['cohort']),'timing_requests':72,'timed_compiles':0,'timed_graph_captures':0,'repeat_hash_and_NCT_count_replay':True,'source_receipts':evidence,'native_mask_gate':read(root/'native_states/attempt001/final_complete.json')})
 write(out/'final_complete.json',{'status':'complete','summary_sha256':sha(out/'README.md'),'audit_sha256':sha(out/'audit.json'),'scored_sha256':sha(out/'scored_records.jsonl')})

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('root',type=Path);a.add_argument('output',type=Path);x=a.parse_args();main(x.root.resolve(),x.output.resolve())
