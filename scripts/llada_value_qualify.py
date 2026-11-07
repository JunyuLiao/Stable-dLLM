"""Independent finite-state correctness gates before native kernel timing."""
import argparse,hashlib,importlib.util,json,math,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def load(name):
 p=ROOT/'experiments/numerical_qk_reuse'/f'{name}.py';s=importlib.util.spec_from_file_location('qualified_'+name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def main(root):
 root.mkdir(parents=True,exist_ok=False);(root/'private').mkdir();os.environ['TRITON_CACHE_DIR']=str(root/'private/cache')
 from scripts.longbench_multimodel import modules
 attention,_,cti=modules('llada22');online=load('llada_value_online');window=load('llada_value_window');held=load('llada_value_reuse');selectors=load('multi_model_followup_selectors')
 import torch
 from experiments.numerical_qk_reuse.v31_value_kernels import statistics_cuda
 from experiments.numerical_qk_reuse.v31_value_selectors import Stats
 torch.set_num_threads(4);gen=torch.Generator(device='cuda').manual_seed(20261107)
 files=[Path(__file__),Path(online.__file__),Path(window.__file__),Path(held.__file__),Path(selectors.__file__),Path(cti.__file__)]
 identities={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
 (root/'protocol.json').write_text(json.dumps({'status':'frozen','sources':identities,'scope':'finite BF16 native geometry; independent CPU selector and FP32 full-PV oracle','consumer_l2_limit':.004,'state_rtol':.0005,'state_atol':.00005},indent=2)+'\n')
 results=[];started=time.time()
 try:
  for n,nk in [(1,1),(7,32),(17,65),(32,96),(7,129),(32,224),(32,512),(32,4096)]:
   q=torch.randn(1,16,n,128,device='cuda',dtype=torch.bfloat16,generator=gen)
   k=torch.randn(1,4,nk,128,device='cuda',dtype=q.dtype,generator=gen);v=torch.randn(k.shape,device='cuda',dtype=q.dtype,generator=gen)
   matrix=torch.randn((4,128,32),device='cuda',generator=gen)/32**.5
   projection=online.Projection(v);z,nu=projection(v,matrix);scale=128**-.5;jt=(nk+63)//64
   z0=(v[0].float()@matrix).unsqueeze(0);nu0=v[0].float().square().sum(-1).mean(-1).sqrt()
   torch.testing.assert_close(z,z0,rtol=5e-4,atol=2e-5);torch.testing.assert_close(nu,nu0,rtol=2e-6,atol=2e-6)
   stats=statistics_cuda(q,k,z0,nu0,scale,jt)
   cpu=Stats(*(t.cpu() for t in (stats.log_mass,stats.mean,stats.nu,stats.invalid)),jt,16,1)
   mandatory=torch.zeros(16,jt,dtype=torch.bool);mandatory[:,-1]=True
   reuse=held.Held(q,splits=1 if jt<4 else 4 if jt<8 else 8 if jt<32 else 16)
   engines={'serial':None,'window_exact':window.Window(q,k,window=64,splits=4),
            'window_overlap':window.Window(q,k,window=64,splits=4,fast_scan=False,overlap=True)}
   weight=torch.linspace(1,4,n,device='cuda');cw=torch.ones(16,128);cw[:,:n]=weight.cpu()
   for weighted in (False,True):
    for tau in (0.,.2,math.inf):
     expected=selectors.current_tile_cgate_reference(cpu,tau,mandatory,cw) if weighted else cti.current_tile_reference(cpu,tau,mandatory)
     for name,engine in engines.items():
      actual=online.stream(q,k,v,z,nu,scale,tau,weight=weight if weighted else None,trace=True) if engine is None else engine(q,k,v,z,nu,scale,tau,weight if weighted else None)
      out,keep,state,lm,*_=actual
      mismatches=int((keep.cpu()!=expected[0]).sum());assert mismatches==0,(n,nk,name,weighted,tau,'mask',mismatches)
      torch.testing.assert_close(state.cpu()[:,:n],expected[1][:,:n],rtol=5e-4,atol=5e-5)
      torch.testing.assert_close(lm.cpu()[:,:n],expected[2][:,:n],rtol=5e-4,atol=5e-5)
      dense=(q[0].float()@k[0].repeat_interleave(4,0).float().transpose(-1,-2))*scale
      legal=keep.repeat_interleave(64,-1)[:,:nk]
      exact=(dense.masked_fill(~legal[:,None],-math.inf).softmax(-1)@v[0].repeat_interleave(4,0).float()).transpose(0,1)[None]
      error=float((out.float()-exact).norm()/exact.norm());assert error<.004,(name,n,nk,error)
      lists=held.compact(keep)
      torch.testing.assert_close(lists[0],keep.sum(1).to(torch.int32),rtol=0,atol=0)
      reused=reuse(q,k,v,keep,scale,lists=lists);held_error=float((reused.float()-exact).norm()/exact.norm());assert held_error<.004
      record={'queries':n,'keys':nk,'engine':name,'weighted':weighted,'threshold':str(tau),'mask_mismatches':mismatches,'refresh_fp32_l2':error,'held_fp32_l2':held_error,'kept':int(keep.sum())}
      results.append(record)
      with (root/'records.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
  # Prefix invalidation: changing active values, entering a new canvas, reset.
  v=torch.randn(1,4,128,128,device='cuda',dtype=torch.bfloat16,generator=gen);matrix=torch.randn((4,128,32),device='cuda',generator=gen)/32**.5
  cache=online.PrefixProjection(v,256);projected=[]
  for case in range(4):
   if case==1:v[:,:,-32:]=torch.randn(v[:,:,-32:].shape,device='cuda',dtype=v.dtype,generator=gen)
   if case==2:v=torch.cat((v,torch.randn(1,4,32,128,device='cuda',dtype=v.dtype,generator=gen)),2)
   if case==3:cache.reset();v=torch.randn(v.shape,device='cuda',dtype=v.dtype,generator=gen)
   start=96 if case<2 else 128
   z,nu,count=cache(v,matrix,start);projected.append(count)
   exact=(v[0].float()@matrix)[None];exact_nu=v[0].float().square().sum(-1).mean(-1).sqrt()
   torch.testing.assert_close(z,exact,rtol=5e-4,atol=2e-5);torch.testing.assert_close(nu,exact_nu,rtol=2e-6,atol=2e-6)
  assert projected==[512,128,256,640],projected
  exceptional=[]
  for kind in ('q_nan','k_inf','v_nan'):
   q=torch.randn(1,16,32,128,device='cuda',dtype=torch.bfloat16,generator=gen);k=torch.randn(1,4,224,128,device='cuda',dtype=q.dtype,generator=gen);v=torch.randn(k.shape,device='cuda',dtype=q.dtype,generator=gen)
   if kind=='q_nan':q[0,0,0,0]=math.nan
   elif kind=='k_inf':k[0,0,0,0]=math.inf
   else:v[0,0,0,0]=math.nan
   z=(v[0].float()@matrix)[None];nu=v[0].float().square().sum(-1).mean(-1).sqrt()
   for name in ('serial','window'):
    result=online.stream(q,k,v,z,nu,128**-.5,.2) if name=='serial' else window.Window(q,k,fast_scan=False,overlap=True)(q,k,v,z,nu,128**-.5,.2)
    out,mask,*_=result
    expected_heads=1 if kind=='q_nan' else 4
    assert mask[:expected_heads].all(),(kind,name,'failclosed retention')
    assert not torch.isfinite(out[:,:,0]).all(),(kind,name,'full exceptional consumer')
    exceptional.append({'case':kind,'engine':name,'affected_heads_dense':expected_heads})
  assert identities=={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
  (root/'receipt.json').write_text(json.dumps({'status':'pass','cases':len(results),'projection_cache_cases':4,'projected_tokens':projected,'gpu_seconds':time.time()-started,'max_refresh_fp32_l2':max(r['refresh_fp32_l2'] for r in results),'max_held_fp32_l2':max(r['held_fp32_l2'] for r in results),'invalid_nonfinite_inputs':exceptional},indent=2)+'\n')
  print('PASS',len(results),'finite independent selector/consumer cases;4prefix cache cases',flush=True)
 except BaseException as e:
  (root/'failed.json').write_text(json.dumps({'error':str(e),'completed_cases':len(results)})+'\n');raise
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();main(a.root.resolve())
