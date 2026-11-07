"""Private cached build of the H100 bounded-summary online scan."""
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import subprocess
import torch


class Params(ct.Structure):
    _fields_=[(k,ct.c_void_p) for k in ('lm','mu','nu','weight','bad','state','previous','rmax','rsum','support','keep')]+[(k,ct.c_int) for k in ('n','nk','h','hk','start','window')]+[('threshold',ct.c_float),('weighted',ct.c_int)]


class Scan:
    def __init__(self,directory,cluster=False,shared=False):
        source=Path(__file__).with_name('csrc')/('llada_value_scan_shared_sm90.cu' if shared else 'llada_value_scan_cluster_sm90.cu' if cluster else 'llada_value_scan_sm90.cu')
        digest=hashlib.sha256(source.read_bytes()).hexdigest();root=Path(directory)/digest[:16];root.mkdir(parents=True,exist_ok=True)
        target=root/'scan.so'
        if not target.exists():
            local=root/source.name;local.write_bytes(source.read_bytes());tmp=root/'tmp';tmp.mkdir(exist_ok=True)
            cmd=['/usr/local/cuda/bin/nvcc','-std=c++17','-O3','-arch=sm_90a','--shared','-Xcompiler=-fPIC','--ptxas-options=-v','-lineinfo',str(local),'-o',str(target)]
            r=subprocess.run(cmd,capture_output=True,text=True,env=dict(os.environ,TMPDIR=str(tmp.resolve())))
            (root/'receipt.json').write_text(json.dumps({'source_sha256':digest,'command':cmd,'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr},indent=2)+'\n')
            if r.returncode:raise RuntimeError(r.stderr)
        self.library=ct.CDLL(str(target));self.fn=self.library.llada_scan_launch;self.fn.argtypes=[ct.POINTER(Params),ct.c_void_p];self.fn.restype=ct.c_int

    def __call__(self,w,nu,weight,n,nk,h,hk,start,threshold):
        p=Params(*(v.data_ptr() if v is not None else 0 for v in (w.lm,w.mu,nu,weight,w.bad,w.state,w.previous,w.rmax,w.rsum,w.support,w.keep)),n,nk,h,hk,start,w.window,threshold,int(weight is not None))
        status=self.fn(ct.byref(p),torch.cuda.current_stream().cuda_stream)
        if status:raise RuntimeError('online scan CUDA launch error '+str(status))
