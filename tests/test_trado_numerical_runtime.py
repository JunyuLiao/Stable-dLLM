"""Fail-closed numerical identity tests; CUDA generation is a separate gate."""
import hashlib
from types import SimpleNamespace

import pytest

from experiments.numerical_qk_reuse.trado_numerical_runtime import pin_rmsnorm, verify_rmsnorm, sdpa_flash_context, verify_sdpa_flash


def source(tmp_path):
    p = tmp_path / "norm.py"
    p.write_text("# independent source identity fixture\n")
    return SimpleNamespace(__file__=str(p), _layer_norm_fwd_1pass_kernel=SimpleNamespace(cache={}, configs=[]))


def test_pin_rejects_source_change(tmp_path):
    with pytest.raises(RuntimeError, match="source differs"):
        pin_rmsnorm(source(tmp_path), expected_source_sha256="0" * 64)


def test_pin_rejects_late_installation(tmp_path):
    s = source(tmp_path)
    s._layer_norm_fwd_1pass_kernel.cache["prior"] = object()
    with pytest.raises(RuntimeError, match="before the first"):
        pin_rmsnorm(s)
    s._layer_norm_fwd_1pass_kernel.cache.clear()
    s._layer_norm_fwd_1pass_kernel.best_config = object()
    with pytest.raises(RuntimeError, match="before the first"):
        pin_rmsnorm(s)


def test_guard_rejects_drift_and_allows_idempotent_install(tmp_path):
    s = source(tmp_path)
    expected = hashlib.sha256(open(s.__file__, "rb").read()).hexdigest()
    r = pin_rmsnorm(s, expected_source_sha256=expected)
    assert pin_rmsnorm(s) == r
    k = s._layer_norm_fwd_1pass_kernel
    k.best_config = k.configs[0]
    verify_rmsnorm(s)
    k.configs[0].num_warps = 8
    with pytest.raises(RuntimeError, match="configuration changed"):
        verify_rmsnorm(s)


def test_backend_pin_rejects_global_import_side_effect_or_override():
    import torch
    with sdpa_flash_context():
        assert verify_sdpa_flash()['flags']['flash']
        torch.backends.cuda.enable_cudnn_sdp(True)
        with pytest.raises(RuntimeError, match="backend differs"):
            verify_sdpa_flash()
