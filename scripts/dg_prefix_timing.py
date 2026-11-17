"""Matched clean fixed-request timing, preserving fresh audit-removal proofs."""
import argparse
import inspect
import sys
import types
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as c, dg_fresh_clean_timing_strict as timing
from scripts import dg_prefix_campaign as campaign

def main(root,arm,suite,out):
    source=inspect.getsource(timing.main)
    edits=[('from experiments.diffusiongemma_fresh_20261113 import native,runtime,sampler',
            'from experiments.diffusiongemma_fresh_20261113 import native,sampler\n from experiments.diffusiongemma_prefix_20261117 import runtime'),
           ("leaf=root/'panels'/suite/arm/'attempt001'",
            "leaf=(root if arm in NEW_ARMS else OLD)/'panels'/suite/arm/'attempt001'"),
           ("strip_audit(runtime.Runtime.attention,'route')",
            "strip_audit(runtime.Runtime.attention if arm in NEW_ARMS else runtime.FreshRuntime.attention,'route')")]
    for old,new in edits:
        assert source.count(old)==1;source=source.replace(old,new)
    namespace=dict(vars(timing),c=types.SimpleNamespace(**dict(vars(c),verify=campaign.verify)),
                   NEW_ARMS=list(campaign.ARM.values()),OLD=campaign.OLD,__file__=__file__)
    exec(compile(source,__file__+':matched_clean_timing','exec'),namespace)
    c.write(out.parent/(out.name+'_binding.json'),dict(source_sha256=c.sha(Path(__file__)),
        fresh_strict_timing_sha256=c.sha(Path(timing.__file__)),
        transformed_main_sha256=c.hashlib.sha256(source.encode()).hexdigest(),
        edits=[dict(old=a,new=b) for a,b in edits],
        reservation=str(campaign.STUDY/'reservation/attempt001'),
        scope='fixed AIME29 or HE127 seed42; two warmups then three clean repeats, not full-cohort timing'))
    namespace['main'](root,arm,suite,out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('arm');p.add_argument('suite');p.add_argument('out',type=Path)
    a=p.parse_args();main(a.root.resolve(),a.arm,a.suite,a.out.resolve())
