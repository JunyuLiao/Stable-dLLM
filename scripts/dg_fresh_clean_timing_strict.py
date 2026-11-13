"""Clean request pass, removing only observer/audit reductions with AST proofs."""
import os
os.environ.update(VLLM_USE_V2_MODEL_RUNNER='1',VLLM_ENABLE_V1_MULTIPROCESSING='0',VLLM_WORKER_MULTIPROC_METHOD='fork',TOKENIZERS_PARALLELISM='false')
import argparse,json,hashlib,sys,time,random,ast,inspect,textwrap,copy,types
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as c
from scripts.gpu_reservation import environment


def strip_audit(fn,kind):
 source=textwrap.dedent(inspect.getsource(fn));tree=ast.parse(source);reference=copy.deepcopy(tree);removed=[]
 class Remove(ast.NodeTransformer):
  def visit_Return(self,node):
   if kind=='gate':removed.append(ast.dump(node.value,include_attributes=False));node.value=ast.Constant(None)
   return node
  def visit_Assign(self,node):
   dump=ast.unparse(node)
   if kind=='route' and (dump.startswith("entry['weights'] =") or dump.startswith("entry['voters'] =")):
    removed.append(dump);return None
   return self.generic_visit(node)
  def visit_Expr(self,node):
   if kind=='route' and ast.unparse(node).startswith('torch._assert_async('):removed.append(ast.unparse(node));return None
   return self.generic_visit(node)
 result=Remove().visit(tree)
 # Remove any newly empty conditional left by observational assignments.
 class Empty(ast.NodeTransformer):
  def visit_If(self,node):
   self.generic_visit(node)
   if not node.body:node.body=[ast.Pass()]
   return node
 result=Empty().visit(result);ast.fix_missing_locations(result);namespace=dict(fn.__globals__);exec(compile(result,'<fresh_clean_audit_removal>','exec'),namespace)
 return namespace[fn.__name__],dict(kind=kind,original_sha256=hashlib.sha256(source.encode()).hexdigest(),removed=removed,
   retained_ast_sha256=hashlib.sha256(ast.dump(result,include_attributes=False).encode()).hexdigest(),scope='only return statistics, audit weight/voter stores and asynchronous assertion; routing/sampler state math untouched')


def main(root,arm,suite,out):
 p=c.verify(root);os.environ.update(environment(ROOT/p['reservation']));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
 import torch
 from experiments.diffusiongemma_fresh_20261113 import native,runtime,sampler
 from vllm.model_executor.models import diffusion_gemma as dg
 from vllm import SamplingParams
 from vllm.utils import jit_monitor
 out.mkdir(parents=True,exist_ok=False)
 rt=runtime.Runtime(arm);rt.audit=False;original_sampler=dg._compiled_sample_step
 gate,gate_receipt=strip_audit(sampler.Gate.observe,'gate');rt.gate.observe=types.MethodType(gate,rt.gate)
 route,route_receipt=strip_audit(runtime.Runtime.attention,'route');rt.attention=types.MethodType(route,rt)
 def after(accepted,top,prob):
  if arm=='v2_cti_cgate_r4' and native.STATE.get('active') and rt.phase=='denoise':rt.gate.observe(accepted,top,prob)
 rt.after_sampler=after;runtime.install(rt)
 if arm!='v2_cti_cgate_r4':dg._compiled_sample_step=original_sampler
 c.write(out/'protocol.json',dict(status='frozen_before_generation',source_sha256=c.sha(Path(__file__)),root_protocol_sha256=c.sha(root/'protocol.json'),arm=arm,suite=suite,
   id='aime26/29' if suite=='aime26' else 'humaneval/127',seed=42,cap=8192,warm_repeats=2,timed_repeats=3,
   audit_removal=[gate_receipt,route_receipt],sampler='native unchanged' if arm!='v2_cti_cgate_r4' else 'native observation outputs plus unchanged Cgate history; removed statistics return only'))
 captures=[0];compiles=[0];capture=torch.cuda.CUDAGraph.capture_begin;event=jit_monitor._handle_jit_event
 def captured(self,*a,**kw):captures[0]+=1;return capture(self,*a,**kw)
 def compiled(**kw):compiles[0]+=1;return event(**kw)
 torch.cuda.CUDAGraph.capture_begin=captured;jit_monitor._handle_jit_event=compiled
 llm=native.build('FULL' if arm=='dense_full_native_fix51994' else 'PIECEWISE')
 id_='aime26/29' if suite=='aime26' else 'humaneval/127';row=next(r for r in c.read(root/'private/pools'/suite/(suite+'_generation_manifest.json')) if r['id']==id_)
 leaf=root/'panels'/suite/arm/'attempt001';parameter=c.read(leaf/'calibration.json')['chosen']['parameter']
 expected=next(r for path in leaf.glob('runs/shard*/attempt001/records.jsonl') for r in [json.loads(x) for x in path.read_text().splitlines()] if r['id']==id_ and r['seed']==42)
 records=[]
 for repeat in range(5):
  rng=c.actual_seed(suite,id_,42);random.seed(rng);np.random.seed(rng);torch.manual_seed(rng);torch.cuda.manual_seed_all(rng)
  rt.parameter=parameter;rt.reset(len(row['prompt_tokens']));native.STATE.update(active=True,calls=[]);before=(captures[0],compiles[0]);torch.cuda.synchronize();start=time.perf_counter()
  output=llm.generate([{'prompt_token_ids':row['prompt_tokens']}],SamplingParams(max_tokens=8192,temperature=1.),use_tqdm=False)[0].outputs[0]
  torch.cuda.synchronize();seconds=time.perf_counter()-start;native.STATE['active']=False
  counts=rt.finish()['counts']
  r=dict(repeat=repeat,timed=repeat>=2,W_seconds=seconds,N=rt.counts['N'],C=rt.canvas,T=len(output.token_ids),output_sha256=hashlib.sha256(json.dumps(list(output.token_ids)).encode()).hexdigest(),captures_inside=captures[0]-before[0],compiles_inside=compiles[0]-before[1])
  c.append(out/'records.jsonl',r);records.append(r)
  assert r['output_sha256']==expected['output_sha256'] and r['N']==expected['counts']['N'] and r['C']==expected['counts']['C'] and r['T']==expected['T'],'audit removal changed benchmark trajectory; retain failed timing'
  for field in ('global_eligible','global_kept','local_eligible','local_kept'):
   assert counts[field]==expected['counts'][field],('clean physical work mismatch',field)
  if repeat>=2:assert r['captures_inside']==r['compiles_inside']==0,'new capture/compile in timed region'
 c.write(out/'final_complete.json',dict(status='complete_clean_timing',timed_requests=3,median_W_seconds=float(np.median([r['W_seconds'] for r in records if r['timed']])),audit_benchmark_output_N_C_T_exact=True,no_capture_compile_inside=True,
   scope='one fixed previously examined request per suite/arm, three repeats; no all-panel latency inference; host request wall includes prefill/commit; GPUbusy and isolated denoising S unavailable'))

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('root',type=Path);a.add_argument('arm',choices=c.ARMS);a.add_argument('suite',choices=['aime26','humaneval']);a.add_argument('out',type=Path);x=a.parse_args();main(x.root.resolve(),x.arm,x.suite,x.out.resolve())
