"""End-to-end decoding with a small random model (CPU)."""
import torch

from stable_dllm import Action, StableDLLMConfig
from stable_dllm.models import Block32Engine
from stable_dllm.models.block32_engine import EditSampler, ThresholdSampler


class ToyModel:
    """Three attention layers with random weights and SDAR's sampler."""

    layers, heads, kv_heads, head_dim, block, mask_id, stop_ids = 3, 4, 1, 128, 32, 99, ()
    device, dtype = "cpu", torch.float32

    def __init__(self, seed=0):
        g = torch.Generator().manual_seed(seed)
        w = lambda *s: torch.randn(*s, generator=g) / s[-1] ** 0.5
        self.table, self.positions = torch.randn(100, 64, generator=g), torch.randn(4096, 64, generator=g)
        self.q, self.o = [w(512, 64) for _ in range(3)], [w(64, 512) for _ in range(3)]
        self.k, self.v = [w(128, 64) for _ in range(3)], [w(128, 64) for _ in range(3)]
        self.head = torch.randn(100, 64, generator=g)
        self.head[self.mask_id] = 0

    def embed(self, ids):
        return self.table[ids]

    def rotary(self, start, rows):
        return self.positions[start:start + rows]

    def norm(self, layer, x):
        return torch.nn.functional.layer_norm(x, (64,))

    def keys_values(self, layer, h, rotary):
        return (((h + rotary) @ self.k[layer].T).unflatten(-1, (1, 128)) * 4, (h @ self.v[layer].T).unflatten(-1, (1, 128)))

    def queries(self, layer, h, rotary):
        return ((h + rotary) @ self.q[layer].T).unflatten(-1, (4, 128)) * 4

    def qkv(self, layer, h, rotary):
        return self.queries(layer, h, rotary), *self.keys_values(layer, h, rotary)

    def finish(self, layer, x, attention):
        x = x + attention @ self.o[layer].T
        return x + torch.tanh(x)

    def logits(self, x):
        return self.norm(0, x) @ self.head.T * 0.12

    def sampler(self, tokens):
        return ThresholdSampler(tokens, self.mask_id, 0.5)


def decode(config, batch=2, length=328, new=88, **kw):
    g = torch.Generator().manual_seed(3)
    prompts = torch.randint(0, 99, (batch, length), generator=g).tolist()
    return Block32Engine(ToyModel(), config, batch=batch, capacity=1024).generate(prompts, new, **kw)


def test_fused_transition_does_not_change_the_output():
    plain = decode(StableDLLMConfig(skip_rate=0.0, transition_mode="none"))
    fused = decode(StableDLLMConfig(skip_rate=0.0, transition_mode="fuse"))
    assert fused.tokens == plain.tokens and fused.steps_per_block == plain.steps_per_block
    assert plain.passes["commit"] == fused.passes[Action.FUSED.value] == len(plain.steps_per_block) - 1
    assert sum(fused.passes.values()) == sum(plain.passes.values()) - fused.passes[Action.FUSED.value]


def test_reading_every_tile_equals_dense():
    dense = decode(StableDLLMConfig(skip_rate=0.0, transition_mode="none"))
    for mode in ("fuse", "carry", "none"):
        config = StableDLLMConfig(skip_rate=1e-9, head_cap_factor=100., transition_mode=mode)
        kept = decode(config)
        assert kept.tokens == dense.tokens, mode
        assert kept.passes[Action.SELECT.value] and kept.passes[Action.REUSE.value]


def test_sparse_decoding_runs_the_schedule():
    out = decode(StableDLLMConfig(skip_rate=0.6))
    assert [len(t) for t in out.tokens] == [88, 88] and all(99 not in t for t in out.tokens)
    assert set(out.passes) == {Action.SELECT.value, Action.REUSE.value, Action.FUSED.value}


def test_partial_prompt_block_is_preserved():
    sampler = ThresholdSampler([5, 6, 99, 99], 99, 0.9)
    sampler.update([1, 2, 3, 4], [1., 1., .95, .2])
    assert sampler.current == [5, 6, 3, 99] and not sampler.done
    sampler.update([1, 2, 7, 4], [1., 1., .99, .2])                               # below the threshold: best one is taken
    assert sampler.current == [5, 6, 3, 4] and sampler.done


def test_edit_sampler_rewrites_and_deletes():
    rows = lambda i: torch.zeros(100)
    s = EditSampler([5, 99, 99, 99], 99, 98, 97, steps=2, post_steps=2)
    s.update([1, 2, 3, 98], [.9, .9, .9, .9], rows)
    assert s.current == [5, 2, 3, 99] and s.masked == [False, False, False, True]        # deleted, then padded
    s.update([1, 4, 3, 6], [.9, .9, .9, .9], rows)
    assert s.current == [5, 4, 3, 6] and not s.done
    s.update([1, 4, 3, 6], [.9, .9, .9, .9], rows)
    assert s.done
