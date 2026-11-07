"""Independent mask/FP32 checks and timings for virtual-batch FA4 reuse."""
import argparse,json,math,os,statistics,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.llada_value_native import local,modules,write,sha,append
def main(root):
 root.mkdir(parents=True,exist_ok=False);(root/'private').mkdir();os.environ['TRITON_CACHE_DIR']=str(root/'private/cache')
 import torch
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.manual_seed(20261107)
 attention,_,_=modules('llada22');mod=local('llada_value_fa4_split');records=[]
 write(root/'protocol.json',{'source_sha256':sha(Path(mod.__file__)),'runner_sha256':sha(Path(__file__)),'scope':'held consumer only; synthetic identical tensors/masks; no model forwards','fp32_l2_limit':.004})
 def timing(fn,graph=False):
  for _ in range(3):fn()
  if graph:
   g=torch.cuda.CUDAGraph()
   with torch.cuda.graph(g):fn()
   fn=g.replay
  times=[]
  for _ in range(3):
   b,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);b.record()
   for _ in range(10):fn()
   e.record();e.synchronize();times.append(b.elapsed_time(e)*100)
  return statistics.median(times)
 try:
  for nk in (96,224,512,4096,32768,130720):
   q=torch.randn(1,16,32,128,device='cuda',dtype=torch.bfloat16);k=torch.randn(1,4,nk,128,device='cuda',dtype=q.dtype);v=torch.randn_like(k);jt=(nk+63)//64
   for fraction in (1.,.5,.02):
    keep=torch.rand(16,jt,device='cuda')<fraction;keep[:,-1]=True
    expected=attention.v27_fa4.sparse_lists(q,k,v,attention.v27_fa4.block_sparse_tensors(keep[None,:,None]),128**-.5)
    for splits in (4,16,32):
     engine=mod.Held(q,k,keep,attention.v27_fa4,root/'private/owned_source',splits)
     out=engine(q,k,v,128**-.5)
     error=float((out.float()-expected.float()).norm()/expected.float().norm());assert error<.004,(nk,fraction,splits,error)
     r={'keys':nk,'splits':engine.splits,'sparsity':1-float(keep.float().mean()),'relative_vs_fa4':error}
     if nk<=512:
      legal=keep.repeat_interleave(64,-1)[:,:nk]
      prob=((q[0].float()@k[0].repeat_interleave(4,0).float().transpose(-1,-2))*128**-.5).masked_fill(~legal[:,None],-math.inf).softmax(-1)
      exact=(prob@v[0].repeat_interleave(4,0).float()).transpose(0,1)[None]
      fp=float((out.float()-exact).norm()/exact.norm());assert fp<.004;r['fp32_l2']=fp
     r['eager_cuda_us']=timing(lambda:engine(q,k,v,128**-.5));r['graph_cuda_us']=timing(lambda:engine(q,k,v,128**-.5),True)
     from torch.nn.attention import sdpa_kernel,SDPBackend
     with sdpa_kernel(SDPBackend.FLASH_ATTENTION):r['dense_graph_us']=timing(lambda:torch.nn.functional.scaled_dot_product_attention(q,k,v,enable_gqa=True),True)
     append(root/'records.jsonl',r);records.append(r);print(json.dumps(r),flush=True)
  assert read_protocol(root)['source_sha256']==sha(Path(mod.__file__))
  assert read_protocol(root)['runner_sha256']==sha(Path(__file__))
  write(root/'receipt.json',{'status':'pass','cases':len(records),'max_relative_vs_fa4':max(r['relative_vs_fa4'] for r in records)})
 except BaseException as e:
  write(root/'failed.json',{'error':str(e),'completed':len(records)});raise
def read_protocol(root):return json.loads((root/'protocol.json').read_text())
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();main(a.root)
