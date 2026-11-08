"""Best qualified long-refresh schedule; same short, held, C-gate and cache."""
import importlib.util,types
from pathlib import Path
def module(name):
    p=Path(__file__).with_name(name+'.py');s=importlib.util.spec_from_file_location('warp_native_'+name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
class Window:
    def __init__(self,q,k,*,window=256,splits=4,**unused):
        self.inner=module('llada_value_admit_warp').window(q,k,window=window,splits=splits)
    @property
    def keep(self):return self.inner.w.keep
    @keep.setter
    def keep(self,value):self.inner.w.keep=value
    def __call__(self,*args,**kwargs):return self.inner(*args,**kwargs)
base=module('llada_value_runtime_fast')
class OnlineRuntime(base.OnlineRuntime):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.window_module=types.SimpleNamespace(Window=Window)
