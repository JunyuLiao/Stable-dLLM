"""Reuse independent CPU/FP32 oracles for the new producer-mass schedule."""
import argparse,importlib.util,json,sys,types
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.llada_value_native import local,sha,write
def main(root):
    path=ROOT/'scripts/llada_value_qualify.py';s=importlib.util.spec_from_file_location('independent_eta_qualification',path)
    q=importlib.util.module_from_spec(s);s.loader.exec_module(q);original=q.load
    eta=local('llada_value_eta')
    class Adapter:
        def __new__(cls,q,k,*,window=64,splits=4,**unused):return eta.Window(q,k,window=window,splits=splits)
    q.load=lambda name:types.SimpleNamespace(Window=Adapter,__file__=eta.__file__) if name=='llada_value_window' else original(name)
    pins={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),path,Path(eta.__file__),ROOT/'experiments/numerical_qk_reuse/llada_value_window.py')}
    q.main(root)
    assert pins=={name:sha(ROOT/name) for name in pins},'extended source drift'
    write(root/'extension_receipt.json',{'status':'pass','sources':pins,'scope':'replace window engine only; original independent CPU selector and FP32 consumer oracles unchanged'})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();main(a.root.resolve())
