"""Exact producer-mass schedule on private native states; no generation."""
import argparse,json,math,os,statistics,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.llada_value_native import local,modules,read,rows,write,sha,append,THRESHOLDS
def main(capture,out,all_frames,window_size,mass_rows,warps):
 out.mkdir(parents=True,exist_ok=False);(out/'private').mkdir();os.environ['TRITON_CACHE_DIR']=str(out/'private/cache')
 import torch
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
 attention,_,cti=modules('llada22');eta=local('llada_value_eta');old=local('llada_value_window');selectors=local('multi_model_followup_selectors')
 from experiments.numerical_qk_reuse.v31_value_kernels import statistics_cuda
 paths=[Path(x.__file__) for x in (eta,old,cti,selectors)]+[Path(__file__)]
 identity={str(p.relative_to(ROOT)):sha(p) for p in paths}
 write(out/'protocol.json',{'sources':identity,'capture_manifest_sha256':sha(capture/'frames.jsonl'),'all_frames':all_frames,'window':window_size,'mass_rows':mass_rows,'admit_warps':warps,'thresholds':THRESHOLDS,'scope':'same-state exact-mask qualification and operator timing only'})
 def timing(fn):
  for _ in range(3):fn()
  graph=torch.cuda.CUDAGraph()
  with torch.cuda.graph(graph):fn()
  vals=[]
  for _ in range(5):
   a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);a.record()
   for _ in range(10):graph.replay()
   b.record();b.synchronize();vals.append(a.elapsed_time(b)*1000/10)
  return statistics.median(vals)
 results=[];started=time.time()
 try:
  for f in rows(capture/'frames.jsonl'):
   if not all_frames and f['frame']!='frame0013.pt':continue
   raw=capture/'private'/f['frame'];assert sha(raw)==f['tensor_sha256']
   d=torch.load(raw,weights_only=False);q,k,v,w=[d[n].cuda() for n in ('q','k','v','weight')]
   _,h,n,_=q.shape;hk,nk=k.shape[1:3];jt=(nk+63)//64;scale=128**-.5
   matrix=(torch.randn(hk,128,32,generator=torch.Generator().manual_seed(1729+f['layer']))/32**.5).cuda()
   z=(v[0].float()@matrix)[None];nu=v[0].float().square().sum(-1).mean(-1).sqrt()
   stats=statistics_cuda(q,k,z,nu,scale,jt);mandatory=torch.zeros(h,jt,device=q.device,dtype=torch.bool);mandatory[:,-1]=True
   candidate=eta.Window(q,k,window_size,mass_rows=mass_rows,admit_warps=warps);baseline=old.Window(q,k,window=window_size,overlap=True)
   for gated in (False,True):
    tau=THRESHOLDS['cgate' if gated else 'v2'][f['suite']]
    if gated:
     weight=torch.ones(h,128,device=q.device);weight[:,:n]=w
     ref=selectors.current_tile_cgate_cuda(stats,tau,mandatory,torch.zeros_like(mandatory),weight)
    else:ref=cti.current_tile_cuda(stats,tau,True,mandatory,torch.zeros_like(mandatory),0.)
    result=candidate(q,k,v,z,nu,scale,tau,w if gated else None);output,keep,state,lm=result
    diff=int((keep!=ref[0]).sum());assert diff==0,(f,gated,diff)
    torch.testing.assert_close(lm,ref[2][:,:32],rtol=0,atol=0)
    torch.testing.assert_close(state,ref[1][:,:32],rtol=5e-4,atol=5e-5)
    reference=attention.v27_fa4.sparse_lists(q,k,v,attention.v27_fa4.block_sparse_tensors(ref[0][None,:,None]),scale)
    error=float((output.float()-reference.float()).norm()/reference.float().norm());assert error<.004
    r={k:v for k,v in f.items() if k!='tensor_sha256'};r.update(gated=gated,mask_mismatches=diff,output_l2=error,logmass_exact=True,eligible=h*jt,kept=int(keep.sum()),sparsity=1-float(keep.float().mean()),packed_q_groups=candidate.groups)
    if f['call']==1 and f['layer']==0:
     r['eta_graph_us']=timing(lambda:candidate(q,k,v,z,nu,scale,tau,w if gated else None))
     r['old_graph_us']=timing(lambda:baseline(q,k,v,z,nu,scale,tau,w if gated else None))
     from torch.nn.attention import sdpa_kernel,SDPBackend
     with sdpa_kernel(SDPBackend.FLASH_ATTENTION):r['dense_graph_us']=timing(lambda:torch.nn.functional.scaled_dot_product_attention(q,k,v,enable_gqa=True))
    append(out/'records.jsonl',r);results.append(r);print(json.dumps(r),flush=True)
  assert identity=={str(p.relative_to(ROOT)):sha(p) for p in paths},'source drift'
  write(out/'receipt.json',{'status':'pass','cases':len(results),'elapsed_seconds':time.time()-started,'mask_mismatches':0,'normalizers_exact':True,'max_output_l2':max(r['output_l2'] for r in results)})
 except BaseException as e:
  write(out/'failed.json',{'error':str(e),'completed':len(results)});raise
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('capture',type=Path);a.add_argument('output',type=Path);a.add_argument('--all',action='store_true');a.add_argument('--window',type=int,default=256);a.add_argument('--mass-rows',type=int,choices=[1,2,4,8,16,32],default=4);a.add_argument('--warps',type=int,default=2)
 x=a.parse_args();main(x.capture.resolve(),x.output.resolve(),x.all,x.window,x.mass_rows,x.warps)
