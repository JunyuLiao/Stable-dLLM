"""The source edit that keeps FlashAttention-4's local layers inside their window, on a stand-in package (CPU)."""
import sys

import pytest

from stable_dllm import fa4_backend

KERNEL = '''
def const_expr(x):
    return x


class FlashAttentionForwardSm90:
    _mDynamicCausal = [0]

    def __init__(self, is_local):
        self.is_local = is_local

    def load(self, batch_idx=0):
        if True:
            if True:
                if True:
                    if const_expr(self._mDynamicCausal is not None):
                        psc_producer = self._mDynamicCausal[batch_idx]
                        if not psc_producer:
                            return "everything"
                    return "window"

    def consume(self):
        if True:
            if const_expr(self._mDynamicCausal is not None):
                # Per-sequence causal: psc == 0 means this sequence is processed
                if not self._mDynamicCausal[0]:
                    return "everything"
            return "window"
'''


@pytest.fixture
def package(tmp_path, monkeypatch):
    for name in [n for n in sys.modules if n == "vllm" or n.startswith("vllm.")]:
        monkeypatch.delitem(sys.modules, name)
    cute = tmp_path / "site" / "vllm" / "vllm_flash_attn" / "cute"
    cute.mkdir(parents=True)
    for folder in (cute, cute.parent, cute.parent.parent):
        (folder / "__init__.py").touch()
    (cute / "flash_fwd_sm90.py").write_text(KERNEL)
    (cute / "interface.py").write_text("from vllm.vllm_flash_attn.cute.flash_fwd_sm90 import FlashAttentionForwardSm90\n")
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    yield cute
    for name in [n for n in sys.modules if n == "vllm" or n.startswith("vllm.")]:
        del sys.modules[name]


@pytest.mark.parametrize("interface_first", [True, False])
def test_only_local_kernels_change(package, interface_first):
    if interface_first:
        import vllm.vllm_flash_attn.cute.interface                                                          # noqa: F401
    assert fa4_backend.skip_blocks_outside_window() and fa4_backend.skip_blocks_outside_window()
    from vllm.vllm_flash_attn.cute import interface
    local, other = interface.FlashAttentionForwardSm90(True), interface.FlashAttentionForwardSm90(False)
    assert local.load() == local.consume() == "window"
    assert other.load() == other.consume() == "everything"
    assert (package / "flash_fwd_sm90.py").read_text() == KERNEL                          # the installed file is untouched


def test_unknown_source_is_left_alone(package):
    (package / "flash_fwd_sm90.py").write_text(KERNEL.replace("psc_producer = ", "causal = "))
    with pytest.warns(UserWarning, match="unexpected FlashAttention-4"):
        assert not fa4_backend.skip_blocks_outside_window()
    from vllm.vllm_flash_attn.cute import interface
    assert interface.FlashAttentionForwardSm90(True).consume() == "everything"
