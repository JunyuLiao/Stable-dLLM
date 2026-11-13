"""Prospective native runtime isolation using upstream batch-invariant kernels."""
import os
os.environ.update(VLLM_BATCH_INVARIANT='1',PYTHONHASHSEED='0',CUBLAS_WORKSPACE_CONFIG=':4096:8')
import argparse,hashlib,json
from pathlib import Path
from scripts import dg_fresh_rng_probe as probe

def main(base,out):
 from experiments.diffusiongemma_fresh_20261113 import native
 original=native.install
 def install(*args,**kwargs):
  (out/'runtime_amendment.json').write_text(json.dumps(dict(status='prospective_diagnostic_runtime_only',
    VLLM_BATCH_INVARIANT=True,PYTHONHASHSEED='0',CUBLAS_WORKSPACE_CONFIG=':4096:8',
    reason='Native cross-process first-layer FFN numerical drift; test official deterministic runtime option before choosing final runtime.',
    sampler_changed=False,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')
  return original(*args,**kwargs)
 native.install=install;probe.main(base,out)

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('base',type=Path);a.add_argument('out',type=Path);x=a.parse_args();main(x.base.resolve(),x.out.resolve())
