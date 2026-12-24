"""Gate 1.17 queue tests (CPU): include splicing (generated plans run in place, in order), optional fix slots
(missing include skipped when halt_on_error is false, halts otherwise), CPU steps bypass the lease exec wrapper,
admission limits and halt-on-error."""
import argparse
from datetime import datetime, timezone
import json
import sys

import pytest

from experiments import gate1_17_common as g
from experiments import gate1_17_queue as q


@pytest.fixture
def qenv(tmp_path, monkeypatch):
    lease = tmp_path / "lease"
    lease.mkdir()
    (lease / "lease.json").write_text(json.dumps(dict(started_utc=datetime.now(timezone.utc).isoformat())))
    monkeypatch.setattr(g, "LEASE", lease)
    monkeypatch.setattr(g, "QUEUE", tmp_path / "queue")
    monkeypatch.setattr(q, "QDIR", tmp_path / "queue")
    monkeypatch.setattr(g, "PIN_PYTHON", sys.executable)
    (tmp_path / "queue" / "plans").mkdir(parents=True)
    return tmp_path


def _step(label, out, cpu=True, **kw):
    return dict(label=label, cpu=cpu, limit=5.0,
                argv=["-c", f"open({str(out)!r}, 'a').write({label!r} + chr(10))"], **kw)


def _events(tmp):
    return [json.loads(x) for x in (tmp / "queue" / "queue.jsonl").read_text().splitlines()]


def test_include_order_and_fix_slots(qenv):
    out = qenv / "order.txt"
    plans = qenv / "queue" / "plans"
    (plans / "gen.json").write_text(json.dumps([_step("g1", out), _step("g2", out)]))
    plan = [_step("a", out), dict(label="fix", include=str(plans / "absent.json"), halt_on_error=False),
            dict(label="inc", include=str(plans / "gen.json")), _step("b", out),
            dict(label="late", include=str(plans / "late.json"), halt_on_error=False)]
    pf = plans / "main.json"
    pf.write_text(json.dumps(plan))
    q.run(argparse.Namespace(plan=str(pf), only=None))
    assert out.read_text().split() == ["a", "g1", "g2", "b"]
    ev = [e["event"] for e in _events(qenv)]
    assert ev.count("include_missing") == 2 and "halt" not in ev and ev[-1] == "queue_done"


def test_missing_required_include_halts_and_errors_halt(qenv):
    out = qenv / "o.txt"
    plans = qenv / "queue" / "plans"
    pf = plans / "p.json"
    pf.write_text(json.dumps([dict(label="inc", include=str(plans / "absent.json")), _step("never", out)]))
    q.run(argparse.Namespace(plan=str(pf), only=None))
    assert not out.exists() and "halt" in [e["event"] for e in _events(qenv)]
    bad = dict(label="bad", cpu=True, limit=5.0, argv=["-c", "raise SystemExit(3)"])
    pf.write_text(json.dumps([bad, _step("after", out)]))
    q.run(argparse.Namespace(plan=str(pf), only=None))
    assert not out.exists()
    pf.write_text(json.dumps([dict(bad, halt_on_error=False), _step("after", out)]))
    q.run(argparse.Namespace(plan=str(pf), only=None))
    assert out.read_text().split() == ["after"]


def test_admission_limit_and_sealed(qenv):
    out = qenv / "o.txt"
    pf = qenv / "queue" / "plans" / "p.json"
    pf.write_text(json.dumps([dict(_step("late", out), limit=0.0), _step("ok", out)]))
    q.run(argparse.Namespace(plan=str(pf), only=None))
    assert out.read_text().split() == ["ok"]
    assert any(e["event"] == "skipped_time" and e["step"] == "late" for e in _events(qenv))
    sealed = next(iter(g.SEALED_MARKERS)) if hasattr(g, "SEALED_MARKERS") else None
    if sealed:
        pf.write_text(json.dumps([dict(label="s", cpu=True, limit=5.0, argv=["-c", "pass", str(sealed)])]))
        with pytest.raises(SystemExit):
            q.run(argparse.Namespace(plan=str(pf), only=None))
