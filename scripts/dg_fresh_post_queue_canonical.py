"""Serial postprocessing recovery: canonical scoring, generation unchanged."""
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as c,dg_fresh_post_queue as base,dg_fresh_canonical as decode


def run(root,out):
    replacements=[]
    # Each name appears in both source bindings and a worker command; one edit
    # replaces the complete function source containing those identical tokens.
    import inspect,hashlib
    source=inspect.getsource(base.run);revised=source
    for old,new,count in [('dg_fresh_score.py','dg_fresh_score_canonical.py',1),
                    ('dg_fresh_independent_audit.py','dg_fresh_independent_audit_canonical.py',2),
                    ('dg_fresh_result_tables.py','dg_fresh_result_tables_canonical.py',2)]:
        assert revised.count(old)==count,(old,revised.count(old));revised=revised.replace(old,new);replacements.append((old,new))
    insertion="    c.write(out / 'protocol.json', dict(status='frozen_before_postprocessing',"
    expanded="    source_paths.extend([ROOT / ('scripts/' + name) for name in ('dg_fresh_canonical.py','dg_fresh_score_canonical.py','dg_fresh_post_queue.py','dg_fresh_score.py','dg_fresh_independent_audit.py','dg_fresh_result_tables.py')])\n"+insertion
    assert revised.count(insertion)==1;revised=revised.replace(insertion,expanded)
    undone=revised.replace(expanded,insertion)
    for old,new in reversed(replacements):undone=undone.replace(new,old)
    assert undone==source
    namespace=dict(base.run.__globals__,__file__=__file__)
    exec(compile(revised,'<canonical_serial_postprocessing>','exec'),namespace)
    c.write(out.parent/(out.name+'_canonical_binding.json'),dict(decode.binding(root),
        original_post_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        revised_post_source_sha256=hashlib.sha256(revised.encode()).hexdigest(),
        generation_unchanged=True,official_scoring_policy_unchanged=True,source_sha256=c.sha(Path(__file__))))
    namespace['run'](root,out)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('root',type=Path);a.add_argument('out',type=Path);x=a.parse_args();run(x.root.resolve(),x.out.resolve())
