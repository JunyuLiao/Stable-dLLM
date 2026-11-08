"""Lifecycle gates for the GPU reservation; CPU only, no privileged changes."""
import hashlib,importlib.util,json
from pathlib import Path
import pytest

p=Path(__file__).resolve().parents[1]/'scripts/gpu_reservation.py'
s=importlib.util.spec_from_file_location('lease_test',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)

def setup_lease(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'start_ticks',lambda pid:{10:100,20:200}[pid])
    private=tmp_path/'private';private.mkdir()
    text=json.dumps({'CUDA_MPS_PIPE_DIRECTORY':'/owned/private/pipe'})
    (private/'client_environment.json').write_text(text)
    state={'status':'held','pid':10,'pid_start_ticks':100,'mps_server_pid':20,'mps_server_start_ticks':200,'client_environment_sha256':hashlib.sha256(text.encode()).hexdigest()}
    (tmp_path/'lease.json').write_text(json.dumps(state))
    return state

def test_live_bound_environment(tmp_path,monkeypatch):
    setup_lease(tmp_path,monkeypatch)
    assert m.environment(tmp_path)=={'CUDA_MPS_PIPE_DIRECTORY':'/owned/private/pipe'}

def test_released_or_reused_pid_cannot_launch(tmp_path,monkeypatch):
    state=setup_lease(tmp_path,monkeypatch)
    (tmp_path/'released.json').write_text('{}')
    with pytest.raises(AssertionError):m.environment(tmp_path)
    (tmp_path/'released.json').unlink();state['pid_start_ticks']=99
    (tmp_path/'lease.json').write_text(json.dumps(state))
    with pytest.raises(AssertionError,match='stale reservation owner'):m.environment(tmp_path)

def test_tampered_client_route_is_rejected(tmp_path,monkeypatch):
    setup_lease(tmp_path,monkeypatch)
    (tmp_path/'private/client_environment.json').write_text('{}')
    with pytest.raises(AssertionError):m.environment(tmp_path)
