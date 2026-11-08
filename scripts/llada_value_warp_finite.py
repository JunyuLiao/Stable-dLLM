"""Independent CPU/FP32/exceptional qualification of the warp schedule."""
import argparse,importlib.util,sys,types
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.llada_value_native import local,sha,write
def main(root):
    p=ROOT/'scripts/llada_value_qualify.py';s=importlib.util.spec_from_file_location('warp_independent_oracles',p);q=importlib.util.module_from_spec(s);s.loader.exec_module(q);old=q.load
    new=local('llada_value_admit_warp')
    class Adapter:
        def __new__(cls,q,k,*,window=64,splits=4,**kw):return new.window(q,k,window=window,splits=splits)
    q.load=lambda name:types.SimpleNamespace(Window=Adapter,__file__=new.__file__) if name=='llada_value_window' else old(name)
    paths=[Path(__file__),p,Path(new.__file__),ROOT/'experiments/numerical_qk_reuse/llada_value_eta.py',ROOT/'experiments/numerical_qk_reuse/llada_value_window.py']
    pins={str(p.relative_to(ROOT)):sha(p) for p in paths};q.main(root)
    assert pins=={n:sha(ROOT/n) for n in pins}
    write(root/'extended_receipt.json',{'status':'pass','sources':pins,'independent_CPU_FP32_oracles_unchanged':True})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();main(a.root.resolve())
