"""Separate CPU documentation watcher; frozen execution sources stay unchanged."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]


def main(root,leaf):
    leaf.mkdir(parents=True,exist_ok=False)
    while not (root/'final_complete.json').exists():
        failures=[root/'pipeline_failure.json',root.parent/'attempt001/campaign_coordinator/attempt002/failure.json']
        existing=[p for p in failures if p.exists()]
        if existing:
            with (leaf/'failure.json').open('x') as f:json.dump(dict(status='no_completion_docs_written',failures=[str(p.relative_to(ROOT)) for p in existing]),f,indent=2)
            return
        time.sleep(30)
    read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    marker=read(root/'final_complete.json');assert marker['status']=='complete_experiment_scored_audited_resource_released'
    release=read(root/'release_verification.json');assert release['status']=='owned_reservation_released'
    handoff=read(root/'worker_handoff.json');table=read(root/'tables/attempt001/totals.json')
    ref=read(root/'reference_work.json');protocol=read(root/'protocol.json')
    report=root/'final_report/attempt001/README.md';assert sha(report)==marker['report_sha256']
    stamp=datetime.datetime.now(datetime.timezone.utc).isoformat()
    lines=[f'\n\n## {stamp} — DiffusionGemma LongBench503 revision002 complete; ownGPUreleased\n',
        f'Protocol{sha(root/"protocol.json")},source{protocol["source_commit"]};4527primary +4527clean full-cohort replays. '
        'All503IDs/seed42/thinkingON/cap8192/common128K;230middle-truncated. '
        'StageAfull503controls/mass completed before independentcount-onlyStageBcalibration. '
        f'MassreferenceS_ref={100*ref["sparsity"]:.6f}%.\n',
        'Correct/503 andactualGLOBALsparsity: '+ '; '.join(f'{r["arm"]} {r["correct"]}/503,{100*r["global_sparsity"]:.4f}%' for r in table)+'.\n',
        'CleanFULLcohortspeedup ratios(FULLW/armW): '+ '; '.join(f'{r["arm"]} {r["cohort_speedup_vs_native_FULL"]:.4f}' for r in table)+'.\n',
        'Allprimary independentofficialscoresagree;source/model/scorer/input/shard/reuse/mandatory/LOCAL/work/privacy/history/timing audits pass. '
        'FP32thresholdboundary anddevelopment-order deviations remain disclosed;noFP64maskidentity/noninferiority/seedrobustness claim. '
        'Failedattempts including oldfullD512illegaladdress/MPSrecovery preserved.\n',
        f'Report:{str(report.relative_to(ROOT))};tables:{str((root/"tables/attempt001").relative_to(ROOT))};'
        f'handoff:{str((root/"worker_handoff.json").relative_to(ROOT))}. '
        f'OwnGPUrestored{release["restored_compute_mode"]};releaseverification:{str((root/"release_verification.json").relative_to(ROOT))}. '
        'Noowncomputationalworker;supervisor scientificreviewremains separate/pending.\n']
    text=''.join(lines);paths=[ROOT/'HANDOFF.md',ROOT/'docs/DECISIONS.md',ROOT/'docs/RESULTS_LEDGER.md',root.parent/'WORKER_HANDOFF.md']
    for path in paths:
        with path.open('a') as f:f.write(text)
    (leaf/'completion_entry.md').write_text(text)
    with (leaf/'final_complete.json').open('x') as f:json.dump(dict(status='verified_completion_documented',
        final_complete_sha256=sha(root/'final_complete.json'),entry_sha256=sha(leaf/'completion_entry.md'),
        updated=[str(p.relative_to(ROOT)) for p in paths],supervisor_review_pending=True),f,indent=2)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('leaf',type=Path);a=p.parse_args();main(a.root.resolve(),a.leaf.resolve())
