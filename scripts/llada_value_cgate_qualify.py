"""Bitwise C-gate history/weight comparison, including first/reset protection."""
import argparse,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.llada_value_native import local,write,sha,append
def main(root):
 root.mkdir(parents=True,exist_ok=False);(root/'private').mkdir();os.environ['TRITON_CACHE_DIR']=str(root/'private/cache')
 import torch
 torch.set_num_threads(4);torch.manual_seed(20261107)
 native=local('multi_model_followup_runtime');opt=local('llada_value_cgate')
 sources={n:sha(Path(m.__file__)) for n,m in [('native',native),('optimized',opt)]}
 write(root/'protocol.json',{'sources':sources,'scope':'bitwise synthetic observation histories, no model forwards or threshold tuning'})
 ref=native.NativeCgate();actual=native.NativeCgate();fusion=opt.ObservationFusion(actual);cases=0
 try:
  for n in (1,7,17,32,32,7):
   ref.clear();actual.clear()
   for call in range(20):
    wr=ref.begin(n,'cuda');wa=actual.begin(n,'cuda');assert torch.equal(wr,wa),('weights',n,call,float((wr-wa).abs().max()))
    if call==0:assert bool((wa==4).all())
    top=torch.randint(0,4,(1,n),device='cuda');p=torch.rand(1,n,device='cuda');accepted=torch.rand(1,n,device='cuda')>.5
    if call<4:accepted.fill_(call%2==0);p.fill_(1. if call%2==0 else 0.)
    ref.observe(top,p,accepted);actual.observe(top,p,accepted)
    for field in ('q','r','u','previous_top'):assert torch.equal(getattr(ref,field),getattr(actual,field)),(field,n,call)
    cases+=1
  assert fusion.finish_audit()==ref.audit,('audit',actual.audit,ref.audit)
  assert sources=={n:sha(Path(m.__file__)) for n,m in [('native',native),('optimized',opt)]}
  write(root/'receipt.json',{'status':'pass','bitwise_state_weight_cases':cases,'native_audit':ref.audit,'first_reset_weight':4.,'native_begin_unchanged':True})
 except BaseException as e:
  write(root/'failed.json',{'error':str(e),'cases':cases});raise
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();main(a.root)
