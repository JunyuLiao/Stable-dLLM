"""Qualify K960 with the same independent CPU/CUDA/consumer gates."""
import inspect
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as base,dg_prefix_qualify as original,dg_k960_campaign as campaign

def main(root):
    source=inspect.getsource(original.main)
    edits=[('tests/test_dg_prefix_20261117.py','tests/test_dg_prefix_k960_20261117.py'),
           ('experiments.diffusiongemma_prefix_20261117.runtime','experiments.diffusiongemma_prefix_k960_20261117.runtime'),
           ('(128,1920)','(128,960,1920)')]
    for old,new in edits:assert old in source;source=source.replace(old,new)
    namespace=dict(vars(original),verify=campaign.verify,__file__=__file__)
    exec(compile(source,__file__+':qualification','exec'),namespace)
    base.write(root/'qualification_source_binding.json',dict(original_source_sha256=base.sha(Path(original.__file__)),
        transformed_source_sha256=base.hashlib.sha256(source.encode()).hexdigest(),edits=[dict(old=a,new=b) for a,b in edits]))
    namespace['main'](root)

if __name__=='__main__':main(Path(sys.argv[1]).resolve())
