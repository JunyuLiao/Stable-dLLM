"""Run serial post-generation evidence passes, preserving every failed leaf."""
import argparse, datetime, os, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import dg_fresh_campaign as c
from scripts.gpu_reservation import environment, control, apps, start_ticks


def run(root, out):
    p = c.verify(root); out.mkdir(parents=True, exist_ok=False)
    if 'calibration_amendment' in p:
        from scripts.dg_fresh_recovery import verify
        verify(root)
    lease = ROOT / p['reservation']; identity = c.read(lease / 'lease.json')
    env = dict(os.environ, **environment(lease), PYTHONPATH='src:.', PYTHONDONTWRITEBYTECODE='1',
               PYTHONHASHSEED='0', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    env.pop('CUDA_VISIBLE_DEVICES', None)
    source_paths = [Path(__file__), ROOT / 'scripts/dg_fresh_clean_timing_strict.py',
                    ROOT / 'scripts/dg_fresh_adapter_timing.py', ROOT / 'scripts/dg_fresh_independent_audit.py',
                    ROOT / 'scripts/dg_fresh_fairness_audit.py', ROOT / 'scripts/dg_fresh_result_tables.py',
                    ROOT / 'scripts/dg_fresh_recovery.py', ROOT / 'scripts/dg_fresh_count_search.py']
    c.write(out / 'protocol.json', dict(status='frozen_before_postprocessing',
        sources={str(f.relative_to(ROOT)): c.sha(f) for f in source_paths},
        root_protocol_sha256=c.sha(root / 'protocol.json'), reservation_release=False,
        stop_on_failure=True, main_agent_final_report_pending=True))
    def healthy(stage, worker=None):
        gpu = subprocess.run(['nvidia-smi'], capture_output=True, text=True, check=True)
        c.append(out / 'private/health.jsonl', dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            stage=stage, pid=None if worker is None else worker.pid,
            start_ticks=None if worker is None else start_ticks(worker.pid), nvidia_smi=gpu.stdout))
    def idle():
        clients = {int(x) for x in control('get_client_list ' + str(identity['mps_server_pid']), env).split() if x.isdigit()}
        assert not clients - {identity['keeper_pid']}, clients
        assert not set(apps(identity['gpu_uuid'])) - {identity['keeper_pid'], identity['mps_server_pid']}
    last = 0.
    while not (root / 'generation_complete.json').exists():
        assert not (root / 'failed.json').exists(), 'generation failed: preserve all attempts and stop'
        if time.time() - last >= 900:
            healthy('waiting_for_all_generation'); last = time.time()
        time.sleep(10)
    assert c.read(root / 'generation_complete.json')['requests'] == 2286
    for suite in ('aime26', 'humaneval'):
        for arm in c.ARMS:
            done = c.read(root / 'panels' / suite / arm / 'attempt001/final_complete.json')
            assert done['status'] == 'complete' and done['requests'] == (90 if suite == 'aime26' else 164)
    # The generation marker is written just before its coordinator exits.
    for _ in range(12):
        try:
            idle(); break
        except AssertionError:
            time.sleep(5)
    idle(); c.verify(root)
    jobs = [('official_scoring', ['scripts/dg_fresh_score.py', str(root), str(out / 'official_scoring/attempt001')], False),
            ('fairness_audit', ['scripts/dg_fresh_fairness_audit.py', str(root), str(out / 'official_scoring/attempt001'), str(out / 'fairness_audit/attempt001')], False),
            ('descriptive_tables', ['scripts/dg_fresh_result_tables.py', str(root), str(out), str(out / 'tables/attempt001')], False),
            ('common_state', ['scripts/dg_fresh_operator_diagnostic.py', str(root), str(out / 'common_state/attempt001')], True),
            ('adapter_timing', ['scripts/dg_fresh_adapter_timing.py', str(root), str(out / 'adapter_timing/attempt001')], True)]
    for suite in ('humaneval', 'aime26'):
        for arm in c.ARMS:
            jobs.append((suite + '_' + arm, ['scripts/dg_fresh_clean_timing_strict.py', str(root), arm, suite,
                str(out / 'clean_timing' / suite / arm / 'attempt001')], True))
    jobs.append(('independent_audit', ['scripts/dg_fresh_independent_audit.py', str(root),
        str(out / 'official_scoring/attempt001'), str(out / 'independent_audit/attempt001')], False))
    for stage, arguments, gpu_job in jobs:
        c.verify(root)
        for name, digest in c.read(out / 'protocol.json')['sources'].items(): assert c.sha(ROOT / name) == digest
        idle(); log = out / 'private/logs' / (stage + '.log'); log.parent.mkdir(parents=True, exist_ok=True)
        with log.open('x') as stream:
            started = time.time()
            worker = subprocess.Popen([sys.executable, *arguments], cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
            c.state(out / 'private/active_worker.json', dict(stage=stage, gpu_job=gpu_job, pid=worker.pid,
                start_ticks=start_ticks(worker.pid), started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
            last = 0.
            while worker.poll() is None:
                if time.time() - last >= 900:
                    healthy(stage, worker); last = time.time()
                time.sleep(10)
        c.append(out / 'worker_receipts.jsonl', dict(stage=stage, gpu_job=gpu_job,
            exit_code=worker.returncode, worker_seconds=time.time() - started))
        if worker.returncode:
            c.write(out / 'failed.json', dict(stage=stage, exit_code=worker.returncode,
                preserved=True, reservation_held=True, recovery_requires_new_attempt=True))
            raise RuntimeError('postprocessing failed: preserve evidence, no next launch')
    idle()
    c.write(out / 'final_complete.json', dict(status='complete_postprocessing', reservation_held=True,
        official_scoring_complete=True, common_state_complete=True, clean_timing_complete=True,
        independent_audit_complete=True, final_report_publication_audit_release_pending_main_agent=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('root', type=Path); parser.add_argument('out', type=Path)
    a = parser.parse_args(); run(a.root.resolve(), a.out.resolve())
