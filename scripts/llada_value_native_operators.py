"""Clean module timings on captured native inputs, outside model generation."""
import argparse,json,math,os,statistics,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.llada_value_native import local,modules,verify,rows,sha,write,append

def main(root):
 p=verify(root);leaf=root/'operators/attempt001';leaf.mkdir(parents=True,exist_ok=False)
 import torch
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
 attention,_,cti=modules('llada22');online=local('llada_value_online');window=local('llada_value_window');reuse=local('llada_value_reuse');sel=local('multi_model_followup_selectors')
 from experiments.numerical_qk_reuse.v31_value_kernels import statistics_cuda
 from torch.nn.attention import sdpa_kernel,SDPBackend
 def timing(fn,graph=False):
  for _ in range(3):fn()
  torch.cuda.synchronize()
  if graph:
   g=torch.cuda.CUDAGraph()
   with torch.cuda.graph(g):fn()
   fn=g.replay
  times=[];walls=[];repeats=10 if graph else 3
  for _ in range(5):
   b,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
   torch.cuda.synchronize();started=time.perf_counter();b.record()
   for i in range(repeats):fn()
   e.record();e.synchronize();times.append(b.elapsed_time(e)*1000/repeats);walls.append((time.perf_counter()-started)*1e6/repeats)
  return {'cuda_us':statistics.median(times),'wall_us':statistics.median(walls),'pre_captured_graph':graph}
 records=[]
 for frame in rows(root/'capture/attempt001/frames.jsonl'):
  if frame['call']!=1 or frame['layer']!=0:continue
  raw=root/'capture/attempt001/private'/frame['frame'];assert sha(raw)==frame['tensor_sha256']
  d=torch.load(raw,weights_only=False);q,k,v,weight=[d[n].cuda() for n in ('q','k','v','weight')]
  _,h,n,_=q.shape;hk,nk=k.shape[1:3];jt=(nk+63)//64;scale=128**-.5
  matrix=(torch.randn((hk,128,32),generator=torch.Generator().manual_seed(1729))/32**.5).cuda()
  projector=online.PrefixProjection(v,131072);engine=window.Window(q,k,window=256,overlap=True)
  mandatory=torch.zeros((h,jt),device=q.device,dtype=torch.bool);mandatory[:,-1]=True;held=torch.zeros_like(mandatory)
  for gated in (False,True):
   tau=p['thresholds']['cgate' if gated else 'v2'][frame['suite']]
   def reference():
    z=(v[0].float()@matrix)[None];nu=v[0].float().square().sum(-1).mean(-1).sqrt()
    stats=statistics_cuda(q,k,z,nu,scale,jt)
    if gated:
     ww=torch.ones((h,128),device=q.device);ww[:,:n]=weight
     mask=sel.current_tile_cgate_cuda(stats,tau,mandatory,held,ww)[0]
    else:mask=cti.current_tile_cuda(stats,tau,True,mandatory,held,0.)[0]
    return attention.v27_fa4.sparse_lists(q,k,v,attention.v27_fa4.block_sparse_tensors(mask[None,:,None]),scale),mask
   def refresh(first=False):
    if first:projector.reset()
    z,nu,_=projector(v,matrix,nk-n)
    result=online.stream(q,k,v,z,nu,scale,tau,weight=weight if gated else None) if nk<=1024 else engine(q,k,v,z,nu,scale,tau,weight if gated else None)
    reuse.compact(result[1])
    return result[:2]
   expected,mask=reference();out,actual=refresh(True)
   assert torch.equal(mask,actual),'native operator mask drift'
   error=float((expected.float()-out.float()).norm()/expected.float().norm());assert error<.004
   stable_mask=actual.clone();lists=reuse.compact(stable_mask);splits=1 if jt<4 else 4 if jt<8 else 8 if jt<32 else 16
   consumer=reuse.Held(q,splits);fa4_lists=attention.v27_fa4.block_sparse_tensors(stable_mask[None,:,None])
   def held_call():return consumer(q,k,v,stable_mask,scale,lists=lists)
   held_error=float((held_call().float()-expected.float()).norm()/expected.float().norm());assert held_error<.004
   r={k:v for k,v in frame.items() if k!='tensor_sha256'};r.update(gated=gated,threshold=tau,eligible=h*jt,kept=int(stable_mask.sum()),sparsity=1-float(stable_mask.float().mean()),refresh_l2=error,held_l2=held_error,splits=splits)
   with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
    r['dense_flash']=timing(lambda:torch.nn.functional.scaled_dot_product_attention(q,k,v,scale=scale,enable_gqa=True))
    r['dense_flash_graph']=timing(lambda:torch.nn.functional.scaled_dot_product_attention(q,k,v,scale=scale,enable_gqa=True),True)
   r['reference_refresh']=timing(reference)
   r['refresh_first']=timing(lambda:refresh(True));r['refresh_cached']=timing(refresh)
   r['refresh_cached_graph']=timing(refresh,True)
   r['held']=timing(held_call);r['held_graph']=timing(held_call,True)
   r['reference_held']=timing(lambda:attention.v27_fa4.sparse_lists(q,k,v,fa4_lists,scale))
   r['reference_held_graph']=timing(lambda:attention.v27_fa4.sparse_lists(q,k,v,fa4_lists,scale),True)
   # Include the once-per-refresh map compaction in a separate measured term.
   r['compact']=timing(lambda:reuse.compact(stable_mask))
   records.append(r);append(leaf/'records.jsonl',r)
   print(json.dumps({'suite':frame['suite'],'keys':nk,'gated':gated,'sparsity':r['sparsity'],'refresh_us':r['refresh_cached']['cuda_us'],'held_us':r['held']['cuda_us'],'dense_us':r['dense_flash']['cuda_us']}),flush=True)
 verify(root);write(leaf/'final_complete.json',{'status':'complete','cases':len(records),'protocol_sha256':sha(root/'protocol.json'),'graph_captures_outside_timing':True})

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();main(a.root.resolve())
