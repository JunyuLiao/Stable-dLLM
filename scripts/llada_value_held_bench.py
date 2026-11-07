"""Held-mask split scheduling sweep on identical Q/K/V and fixed masks."""
import argparse,json,math,os,statistics,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.llada_value_native import local,modules,write,sha
def main(root):
 root.mkdir(parents=True,exist_ok=False);(root/'private').mkdir();os.environ['TRITON_CACHE_DIR']=str(root/'private/cache')
 import torch
 torch.set_num_threads(4);torch.manual_seed(20261107)
 attention,_,_=modules('llada22');reuse=local('llada_value_reuse');source=Path(reuse.__file__)
 write(root/'protocol.json',{'source_sha256':sha(source),'scope':'synthetic held-mask timing; identical fixed masks; no selector or generation'})
 def timing(fn):
  for _ in range(3):fn()
  g=torch.cuda.CUDAGraph()
  with torch.cuda.graph(g):fn()
  times=[]
  for _ in range(5):
   b,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);b.record()
   for i in range(50):g.replay()
   e.record();e.synchronize();times.append(b.elapsed_time(e)*1000/50)
  return statistics.median(times)
 records=[]
 for nk in (128,512,4096,32768,131072):
  q=torch.randn(1,16,32,128,device='cuda',dtype=torch.bfloat16);k=torch.randn(1,4,nk,128,device='cuda',dtype=q.dtype);v=torch.randn_like(k)
  for fraction in (.5,.02):
   keep=torch.rand(16,(nk+63)//64,device='cuda')<fraction;keep[:,-1]=True
   lists=attention.v27_fa4.block_sparse_tensors(keep[None,:,None]);reference=attention.v27_fa4.sparse_lists(q,k,v,lists,128**-.5)
   from torch.nn.attention import sdpa_kernel,SDPBackend
   with sdpa_kernel(SDPBackend.FLASH_ATTENTION):dense=timing(lambda:torch.nn.functional.scaled_dot_product_attention(q,k,v,enable_gqa=True))
   fa4=timing(lambda:attention.v27_fa4.sparse_lists(q,k,v,lists,128**-.5))
   compact=reuse.compact(keep)
   for splits in (1,4,8,16,32,64):
    engine=reuse.Held(q,splits);out=engine(q,k,v,keep,128**-.5,lists=compact)
    error=float((out.float()-reference.float()).norm()/reference.float().norm());assert error<.004,(nk,splits,error)
    us=timing(lambda:engine(q,k,v,keep,128**-.5,lists=compact))
    record={'keys':nk,'sparsity':1-float(keep.float().mean()),'splits':splits,'held_graph_us':us,'reference_fa4_graph_us':fa4,'dense_flash_graph_us':dense,'output_l2':error}
    records.append(record);print(json.dumps(record),flush=True)
    with (root/'records.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
 assert sha(source)==json.load(open(root/'protocol.json'))['source_sha256']
 write(root/'receipt.json',{'status':'pass','cases':len(records)})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();main(a.root)
