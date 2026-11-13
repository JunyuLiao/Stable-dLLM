"""Native RNG fingerprints with the fresh adapter installed, routing disabled."""
import argparse,json,hashlib,os
from pathlib import Path
from scripts import dg_fresh_rng_probe as probe

def main(base,out):
 os.environ.update(probe.environment(base.parent/'reservation/attempt001'));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
 from experiments.diffusiongemma_fresh_20261113 import native,runtime
 from vllm.model_executor.models import diffusion_gemma as dg
 original_install=native.install;original_build=native.build;original_sampler=dg._compiled_sample_step
 observed=[None]
 def install(*args,**kwargs):
  (out/'integration_binding.json').write_text(json.dumps(dict(status='frozen_before_model_load',
      source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      runtime_sha256=hashlib.sha256(Path(runtime.__file__).read_bytes()).hexdigest(),
      native_sampler_for_generation=True,observed_sampler_during_engine_warmup=True,
      python_hash_seed=os.environ.get('PYTHONHASHSEED'),hash_sentinel=hash('dg_fresh')),indent=2)+'\n')
  native.install=original_install
  rt=runtime.Runtime('dense_piecewise_native');receipt=runtime.install(rt)
  observed[0]=dg._compiled_sample_step;dg._compiled_sample_step=original_sampler
  return receipt
 def build(*args,**kwargs):
  traced=dg._compiled_sample_step;dg._compiled_sample_step=observed[0]
  model=original_build(*args,**kwargs);dg._compiled_sample_step=traced;return model
 native.install=install;native.build=build
 probe.main(base,out)

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('base',type=Path);a.add_argument('out',type=Path);x=a.parse_args();main(x.base.resolve(),x.out.resolve())
