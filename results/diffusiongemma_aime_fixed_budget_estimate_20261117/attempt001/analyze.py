"""Count-only bounds for fixed-prefix quota on existing AIME trajectories.
No generation, model loading, accuracy, output text, gold or GPU use.
LP relaxes the unknown ordering of per-canvas call counts; bounds therefore
include every ordering consistent with all observed count constraints.
"""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib,json,math,time
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
NEW=ROOT/'results/diffusiongemma_prefix_dense_refresh_20261117/attempt001'
OLD=ROOT/'results/diffusiongemma_fresh_methods_20261113/attempt004'
BUDGETS=[768,832,896,960,1024,1088,1152,1280,1920]

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2);f.write('\n')
def model(record,kind):
 c=record['counts'];C=c['C'];prompt=record['prompt_tokens'];hist={int(n):v for n,v in record['canvas_call_histogram'].items()};choices=sorted(hist)
 assert C==sum(hist.values()) and c['N']==sum(n*v for n,v in hist.items())
 variables=[(j,n) for j in range(C) for n in choices]
 P=np.array([prompt//64+4*j for j,n in variables]);m=math.ceil((prompt+256)/64)-prompt//64
 J=P+m;n=np.array([n for j,n in variables]);r=(n+3)//4;h=n-r
 mats=[];targets=[];names=[]
 def eq(name,coeff,value):
  mats.append(np.asarray(coeff,dtype=float));targets.append(float(value));names.append(name)
 for j in range(C):eq('canvas/'+str(j),[int(x==j) for x,_ in variables],1)
 for nn in choices:eq('hist/'+str(nn),n==nn,hist[nn])
 eq('all_eligible',n*J,c['global_eligible']/160)
 assert c['global_eligible']%160==0
 for label,v in record['allocation'].items():
  if not label.startswith('length/'):continue
  edge=int(label.removeprefix('length/lt'));previous={256:0,512:256,1024:512,2048:1024,4096:2048,8192:4096,16384:8192}[edge]
  lengths=np.array([prompt+256*(j+1) for j,_ in variables]);valid=(lengths>=previous)&(lengths<edge)
  eq(label+'/calls',n*valid,v['calls']/5)
  eq(label+'/eligible',n*J*valid,v['eligible']/160)
  if kind=='prefix_k1920':eq(label+'/kept',(n*m+r*P+h*np.minimum(P,30))*valid,v['kept']/160)
 if 'refresh_layer_calls' in c:
  eq('refresh_calls',r,c['refresh_layer_calls']/5)
  eq('held_calls',h,c['held_layer_calls']/5)
 if kind=='prefix_k1920':
  w=record['consumer_work']
  eq('refresh_eligible',r*J,w['refresh']['eligible']/160)
  eq('held_kept_optional',h*np.minimum(P,30),w['held']['optional_kept']/160)
  eq('selected_refresh_optional',r*np.minimum(P,30),w['selected_on_refresh']['optional_kept']/160)
  first=w['first_canvas']['eligible']/(160*(prompt//64+m))
  eq('first_canvas_N',[nn if j==0 else 0 for j,nn in variables],first)
  eq('first_canvas_R',[((nn+3)//4)*(prompt//64+m) if j==0 else 0 for j,nn in variables],w['refresh/first_canvas']['eligible']/160)
 else:
  phase=record['allocation']
  refresh_eligible=sum(phase.get('phase/'+s,{}).get('eligible',0) for s in ('first','history'))
  eq('refresh_eligible',r*J,refresh_eligible/160)
  if 'phase/first' in phase:
   eq('first_canvas_R',[(nn+3)//4 if j==0 else 0 for j,nn in variables],phase['phase/first']['calls']/5)
 A=csr_matrix(np.stack(mats));b=np.array(targets)
 records=[]
 for K in BUDGETS:
  obj=h*np.maximum(P-K//64,0)
  low=linprog(obj,A_eq=A,b_eq=b,bounds=(0,1),method='highs')
  high=linprog(-obj,A_eq=A,b_eq=b,bounds=(0,1),method='highs')
  assert low.success and high.success,(record['id'],record['seed'],low.message,high.message)
  assert np.max(np.abs(A@low.x-b))<1e-5 and np.max(np.abs(A@high.x-b))<1e-5
  records.append(dict(K=K,minimum_skipped=160*low.fun,maximum_skipped=-160*high.fun))
 return records

def main():
 start=time.time();sources={};panels={}
 for kind,base,arm in [('prefix_k1920',NEW,'mass_prefix_k1920_dense_refresh_r4'),('allkept',OLD,'allkept_global_sparse_consumer')]:
  paths=sorted((base/'panels/aime26'/arm/'attempt001').glob('runs/shard*/attempt001/records.jsonl'))
  records=[]
  for p in paths:
   sources[str(p.relative_to(ROOT))]=sha(p)
   for line in p.read_text().splitlines():
    source=json.loads(line)
    records.append({k:source[k] for k in ('id','seed','prompt_tokens','counts','allocation','canvas_call_histogram','consumer_work') if k in source})
  assert len(records)==len({(r['id'],r['seed']) for r in records})==90
  panels[kind]=records
 write(OUT/'binding.json',dict(status='frozen_before_count_analysis',source_sha256=sha(Path(__file__)),input_record_hashes=sources,
  accuracy_used=False,GPU_used=False,new_generation=0,method='LP relaxation of unknown canvas call-count ordering; rigorous fixed-trajectory bounds from saved count constraints',
  target='50% pooled GLOBAL denoising consumer tile sparsity including dense refresh and mandatory current/boundary tiles',budgets=BUDGETS))
 summary={}
 for kind,records in panels.items():
  E=sum(r['counts']['global_eligible'] for r in records)
  for i,record in enumerate(records):
   estimates=model(record,kind)
   with (OUT/'count_bounds.jsonl').open('a') as f:f.write(json.dumps(dict(panel=kind,id=record['id'],seed=record['seed'],eligible=record['counts']['global_eligible'],bounds=estimates))+'\n')
   if (i+1)%15==0:print(kind,i+1,flush=True)
  rows=[json.loads(x) for x in (OUT/'count_bounds.jsonl').read_text().splitlines() if json.loads(x)['panel']==kind]
  H=sum(r.get('consumer_work',{}).get('held',{}).get('eligible',r['allocation'].get('phase/held',{}).get('eligible',0)) for r in records)
  table=[]
  for K in BUDGETS:
   vals=[next(x for x in row['bounds'] if x['K']==K) for row in rows]
   lo=sum(x['minimum_skipped'] for x in vals)/E;hi=sum(x['maximum_skipped'] for x in vals)/E
   if kind=='prefix_k1920' and K==1920:
    observed=sum(r['counts']['global_skipped'] for r in records)/E;assert abs(lo-observed)<1e-8 and abs(hi-observed)<1e-8
   table.append(dict(K=K,optional_prefix_tiles=K//64,pooled_sparsity_lower_bound=lo,pooled_sparsity_upper_bound=hi,
                     held_sparsity_lower_bound=lo*E/H,held_sparsity_upper_bound=hi*E/H))
  summary[kind]=dict(requests=len(records),N=sum(r['counts']['N'] for r in records),started_C=sum(r['counts']['C'] for r in records),
    T_not_used=True,eligible_tiles=E,held_eligible_tiles=H,refresh_eligible_tiles=E-H,refresh_work_fraction=(E-H)/E,
    required_held_sparsity_for_50pct=.5*E/H,budgets=table)
 write(OUT/'summary.json',summary)
 write(OUT/'final_complete.json',dict(status='complete_count_only_estimate',requests=180,new_generation=0,GPU_used=False,
  source_sha256=sha(Path(__file__)),summary_sha256=sha(OUT/'summary.json'),seconds=time.time()-start,
  fixed_trajectory_only=True,limitation='New K changes native trajectory; these bounds predict work on existing trajectories, not new end-to-end achieved sparsity or accuracy.'))
 print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
