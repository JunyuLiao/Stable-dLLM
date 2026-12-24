"""Refresh schedule: which pass runs at every step."""
import pytest

from stable_dllm import Action, RefreshSchedule, StableDLLMConfig

LONG = 32768


def actions(block, transition="fuse", steps=10, length=LONG, **config):
    schedule = RefreshSchedule(StableDLLMConfig(**config), transition)
    return [schedule.action(block, s, length) for s in range(steps)]


def test_first_block_selects_at_step_zero():
    a = actions(1)
    assert [i for i, x in enumerate(a) if x == Action.SELECT] == [0, 4, 8]
    assert set(a) == {Action.SELECT, Action.REUSE}


@pytest.mark.parametrize("transition,first", [("fuse", Action.FUSED), ("carry", Action.CARRY)])
def test_later_blocks_use_the_transition(transition, first):
    a = actions(2, transition)
    assert a[0] == first and [i for i, x in enumerate(a) if x == Action.SELECT] == [1, 5, 9]
    assert a.count(Action.REUSE) == 6


def test_without_transition_every_block_starts_with_a_selection():
    assert [i for i, x in enumerate(actions(3, "none")) if x == Action.SELECT] == [0, 4, 8]


def test_dense_below_the_crossover_but_transitions_stay_fused():
    a = actions(2, "fuse", length=2048, crossover_length=4096)
    assert a[0] == Action.FUSED and set(a[1:]) == {Action.DENSE}


def test_zero_skip_rate_is_dense():
    assert set(actions(2, "none", skip_rate=0.0)) == {Action.DENSE}


def test_fusion_removes_the_separate_commit():
    config = StableDLLMConfig()
    assert not RefreshSchedule(config, "fuse").commits_separately(1)
    assert RefreshSchedule(config, "carry").commits_separately(1)
