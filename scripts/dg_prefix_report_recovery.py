"""Preserve the failed formatter; recover tables with one reversible edit."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as c,dg_prefix_report as original
from scripts.dg_fresh_canonical import clone

def main(root,out):
    recovery=root/'postprocessing/recovery/attempt001'
    recovery.mkdir(parents=True,exist_ok=False)
    failed=c.read(root/'postprocessing/failed.json')
    assert 'report' in failed['error']
    assert c.read(root/'postprocessing/audit/attempt001/audit.json')['status']=='pass'
    old="flat.append(dict(suite=suite,arm=arm,**{k:v for k,v in s.items() if not isinstance(v,dict)},**counts))"
    new="flat.append(dict(dict(suite=suite,arm=arm,**{k:v for k,v in s.items() if not isinstance(v,dict)}),**counts))"
    function,proof=clone(original.report,[(old,new)],file=__file__)
    c.write(recovery/'binding.json',dict(status='frozen_before_report_recovery',edit=proof,
        original_source_sha256=c.sha(Path(original.__file__)),source_sha256=c.sha(Path(__file__)),
        failure_sha256=c.sha(root/'postprocessing/failed.json'),
        cause='Duplicate N/C keys were passed as separate kwargs to dict() in CSV assembly. Values agree; merge into existing mapping instead.',
        scope='report formatting only; no generation/scoring/kernel/sampler/calibration changes',
        old_partial_report='final_report/attempt001',new_report=str(out.relative_to(root))))
    function(root,out,root/'postprocessing/official_scoring/attempt001')
    c.write(recovery/'final_complete.json',dict(status='scored_timed_audited_report_ready',
        report=str(out.relative_to(root)),report_sha256=c.sha(out/'README.md'),
        failed_attempt_preserved=True,scientific_results_unchanged=True,generation_and_scoring_reruns=0))

if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
