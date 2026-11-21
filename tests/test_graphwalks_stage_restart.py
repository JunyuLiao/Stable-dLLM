import json

import pytest

from experiments.diffusiongemma_graphwalks_20261121.checkpoints import Checkpoints


def attempt(root, name, previous=(), **identity):
    path = root / name
    path.mkdir()
    return Checkpoints(path, previous, identity or {"commit": "fixture"})


def test_recovers_only_complete_bound_stages(tmp_path):
    original = attempt(tmp_path, "attempt001")
    finished = original.root / "calibration" / "mass"
    finished.mkdir(parents=True)
    (finished / "final_complete.json").write_text('{"requests": 8}')
    original.seal(finished, {"budget": 128})
    interrupted = original.root / "calibration" / "value"
    interrupted.mkdir()
    (interrupted / "result.json").write_text("{}")
    resumed = attempt(tmp_path, "attempt002", [original.root])
    new = resumed.root / "calibration" / "mass"
    assert resumed.reuse(new, {"budget": 128})
    assert json.loads((new / "final_complete.json").read_text()) == {"requests": 8}
    assert not resumed.reuse(resumed.root / "calibration" / "value", {"budget": 128})


def test_rejects_changed_source_settings_or_receipts(tmp_path):
    first = attempt(tmp_path, "attempt001")
    leaf = first.root / "phase"
    leaf.mkdir()
    (leaf / "receipt.json").write_text("{}")
    first.seal(leaf, {"budget": 128})
    with pytest.raises(ValueError, match="identity|across attempts"):
        attempt(tmp_path, "attempt002", [first.root], commit="different")
    next_run = attempt(tmp_path, "attempt003", [first.root])
    with pytest.raises(ValueError, match="settings"):
        next_run.reuse(next_run.root / "phase", {"budget": 64})
    (leaf / "receipt.json").write_text('{"tampered": true}')
    with pytest.raises(ValueError, match="checksum"):
        next_run.reuse(next_run.root / "phase", {"budget": 128})
