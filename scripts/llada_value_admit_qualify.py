"""Exact native-state mask gates for warp-local admission, plus module timing."""
import argparse,importlib.util,sys,types
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.llada_value_native import local,sha,write
def main(capture,root):
    path=ROOT/'scripts/llada_value_eta_qualify.py';s=importlib.util.spec_from_file_location('warp_native_gates',path);test=importlib.util.module_from_spec(s);s.loader.exec_module(test)
    original=test.local;new=local('llada_value_admit_warp')
    test.local=lambda n:types.SimpleNamespace(Window=new.window,__file__=new.__file__) if n=='llada_value_eta' else original(n)
    pins={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),path,Path(new.__file__),ROOT/'experiments/numerical_qk_reuse/llada_value_eta.py']}
    test.main(capture,root,True,256,4,1)
    assert pins=={p:sha(ROOT/p) for p in pins}
    write(root/'extended_receipt.json',{'status':'pass','sources':pins,'independent_reference_unchanged':True})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('capture',type=Path);a=p.parse_args();main(a.capture.resolve(),a.root.resolve())
