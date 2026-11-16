"""Separate observed request spans, worker allocation time and reservation time."""
import argparse,datetime,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as c


def load(path):return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


def main(root,post,out):
    assert c.read(post/'final_complete.json')['status']=='complete_postprocessing'
    out.mkdir(parents=True,exist_ok=False);study=root.parent
    scored=load(post/'official_scoring/attempt001/scored_records.jsonl')
    panels=[]
    for suite in ('aime26','humaneval'):
        for arm in c.ARMS:
            rows=[r for r in scored if r['suite']==suite and r['arm']==arm]
            panels.append(dict(suite=suite,arm=arm,requests=len(rows),
                audit_request_wall_seconds=sum(r['instrumented_generation_seconds'] for r in rows),
                audit_CUDA_request_span_seconds=sum(r['cuda_request_span_seconds'] for r in rows),
                span_definition='Includes host scheduling gaps and selected snapshot overhead; not GPU busytime',
                peak_torch_allocated_bytes=max(r['peak_allocated_bytes'] for r in rows)))
    workers=[]
    for attempt in ('attempt002','attempt003','attempt004'):
        for r in load(study/attempt/'worker_receipts.jsonl'):workers.append(dict(attempt=attempt,**r))
    post_workers=load(post/'worker_receipts.jsonl')
    reservations=[]
    for leaf in sorted((study/'reservation').glob('attempt*')):
        if not(leaf/'lease.json').exists():continue
        lease=c.read(leaf/'lease.json');release=c.read(leaf/'released.json') if (leaf/'released.json').exists() else None
        started=datetime.datetime.fromisoformat(lease['started_utc'])
        end=datetime.datetime.fromisoformat(release['utc']) if release else datetime.datetime.now(datetime.timezone.utc)
        reservations.append(dict(attempt=leaf.name,status=lease['status'],started_utc=lease['started_utc'],
            end_utc=end.isoformat(),reservation_wall_seconds=(end-started).total_seconds(),
            scope='One H100 reserved including coding/calibration/audit/idle gaps; not GPU busytime'))
    c.write(out/'request_spans.json',panels);c.write(out/'worker_receipts.json',workers)
    c.write(out/'reservation_intervals.json',reservations)
    c.write(out/'summary.json',dict(primary_requests=2286,
        primary_audit_request_wall_seconds=sum(r['audit_request_wall_seconds'] for r in panels),
        primary_audit_CUDA_request_span_seconds=sum(r['audit_CUDA_request_span_seconds'] for r in panels),
        recorded_generation_worker_wall_seconds=sum(r['worker_seconds'] for r in workers),
        recorded_postprocessing_worker_wall_seconds=sum(r['worker_seconds'] for r in post_workers),
        reserved_H100_wall_seconds=sum(r['reservation_wall_seconds'] for r in reservations),
        worker_wall_definition='One model worker on H100; includes model load, compile, warmup, calibration, request loops and audit reductions; post workers also include CPU scoring stages',
        incomplete_historical_worker_receipts=['Superseded old V2 HE coordinator stopped before its receipt','Paused first Cgate AIME worker stopped mid-panel'],
        exact_total_GPU_busy_seconds_available=False,isolated_denoising_S_available=False,
        limitations='Do not add request, worker and reservation times: they overlap. Reservation intervals include released preflight attempt002. No GPU busytime or FLOP estimate is inferred from these spans.'))
    c.write(out/'final_complete.json',dict(status='complete_resource_accounting_snapshot',source_sha256=c.sha(Path(__file__)),
        current_reservation_may_still_be_held=any(r['status']=='held' for r in reservations),final_release_receipt_separate=True))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('root','post','out'):p.add_argument(name,type=Path)
    x=p.parse_args();main(x.root.resolve(),x.post.resolve(),x.out.resolve())
