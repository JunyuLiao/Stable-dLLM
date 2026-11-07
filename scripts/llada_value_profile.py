"""Focused CUDA event and profiler breakdown; diagnostics never clean timing."""
import argparse,importlib.util,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def main(root,nk):
 root.mkdir(parents=True,exist_ok=False);(root/'private').mkdir();os.environ['TRITON_CACHE_DIR']=str(root/'private/cache')
 import torch
 from scripts.longbench_multimodel import modules
 a,_,_=modules('llada22');new=load('online',ROOT/'experiments/numerical_qk_reuse/llada_value_online.py');window=load('window',ROOT/'experiments/numerical_qk_reuse/llada_value_window.py')
 torch.manual_seed(20261107);q=torch.randn(1,16,32,128,device='cuda',dtype=torch.bfloat16);k=torch.randn(1,4,nk,128,device='cuda',dtype=q.dtype);v=torch.randn_like(k);m=torch.randn(4,128,32,device='cuda')/32**.5
 p=new.Projection(v);z,nu=p(v,m);w=window.Window(q,k,window=256,splits=4,fast_scan=True)
 for _ in range(4):w(q,k,v,z,nu,128**-.5,.005)
 torch.cuda.synchronize()
 with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
  for _ in range(3):p(v,m);w(q,k,v,z,nu,128**-.5,.005)
 torch.cuda.synchronize();prof.export_chrome_trace(str(root/'private/trace.json'))
 result=[]
 for x in prof.key_averages():
  if x.device_time_total>0:result.append({'name':x.key,'calls':x.count,'cuda_us':x.device_time_total,'cpu_us':x.cpu_time_total})
 result.sort(key=lambda x:x['cuda_us'],reverse=True)
 (root/'receipt.json').write_text(json.dumps({'status':'diagnostic','keys':nk,'rows':result},indent=2)+'\n');print(json.dumps(result[:15]),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--keys',type=int,default=32768);a=p.parse_args();main(a.root,a.keys)
