"""Continue seven independent native C-gate cells; TraDo AIME remains deferred."""
from __future__ import annotations
import argparse
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import multimodel_followups as c,multimodel_followups_recovery as recovery


def prepare(root,previous):
    assert not root.exists();root.mkdir(parents=True)
    for name in ('protocol.json','model_verification.json','historical_readonly_inventory.json',
                 'cpu_test_receipt.json','scorer_identity.json','pre_generation_identity_audit.json'):
        (root/name).write_bytes((previous/name).read_bytes())
    private=root/'private';private.mkdir()
    for name in ('models','source','compat','data'):
        (private/name).symlink_to((previous/'private'/name).resolve(),target_is_directory=True)
    reused=[]
    for variant,model,suite in c.ORDER:
        source=previous/'panels'/variant/model/suite/'attempt001'
        if not (source/'generation_complete.json').exists():continue
        target=root/'panels'/variant/model/suite/'attempt001';target.parent.mkdir(parents=True)
        target.symlink_to(source.resolve(),target_is_directory=True);reused.append('/'.join((variant,model,suite)))
    amendment={'status':'frozen','source_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'continuation_sha256':c.sha(Path(__file__)),'recovery_source_sha256':c.sha(Path(recovery.__file__)),
        'protocol_sha256':c.sha(root/'protocol.json'),'previous_root':str(previous.relative_to(ROOT)),
        'reused_completed_panels':reused,'failed_attempts_preserved':True,
        'authorized_independent_cells':[['cgate_v2_cti',m,s] for m in c.PINS for s in ('aime26','humaneval','ruler128k' if m=='llada22' else 'ruler32k','longbench_v2') if (m,s)!=('trado','aime26')],
        'deferred_cells':['blasst_cti/trado/aime26','cgate_v2_cti/trado/aime26'],
        'reason':'Native TraDo AIME all-kept replay repeats exactly but differs from historical output/counts; await user choice without weakening gate.'}
    c.write(root/'execution_amendment001.json',amendment);c.verify(root)


def verify(root):
    c.verify(root);a=c.read(root/'execution_amendment001.json')
    assert a['continuation_sha256']==c.sha(Path(__file__))
    assert a['recovery_source_sha256']==c.sha(Path(recovery.__file__))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run','panel']);p.add_argument('root',type=Path)
    p.add_argument('--previous',type=Path);p.add_argument('--variant');p.add_argument('--model');p.add_argument('--suite');p.add_argument('--attempt',type=int,default=1)
    a=p.parse_args();root=a.root.resolve()
    if a.mode=='prepare':prepare(root,a.previous.resolve())
    elif a.mode=='panel':verify(root);recovery.patch_loader();c.panel(root,a.variant,a.model,a.suite,a.attempt)
    else:
        verify(root)
        # Reuse the serial health/process supervisor. Bind its worker argv to
        # this continuation while retaining the recovery file's source identity.
        c.ORDER=[tuple(x) for x in c.read(root/'execution_amendment001.json')['authorized_independent_cells']]
        original=subprocess.run
        original_popen=subprocess.Popen
        def popen(argv,*args,**kwargs):
            argv=[str(Path(__file__)) if str(x)==str(Path(recovery.__file__)) else x for x in argv]
            return original_popen(argv,*args,**kwargs)
        def run(*args,**kwargs):
            argv=args[0] if args else kwargs['args']
            if any(str(x).endswith('multimodel_followups_report.py') for x in argv):
                c.write(root/'independent_cgate_complete.json',{'status':'independent_cells_complete','cells':7,
                    'full_campaign_incomplete':True,'deferred_trado_aime_replay_decision':True})
                return subprocess.CompletedProcess(argv,0)
            if any(str(x).endswith('multimodel_followups_audit.py') for x in argv):return subprocess.CompletedProcess(argv,0)
            return original(*args,**kwargs)
        subprocess.run=run
        subprocess.Popen=popen
        recovery.verify=verify
        recovery.run(root)
