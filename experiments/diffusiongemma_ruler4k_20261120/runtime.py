"""RULER4K GLOBAL-only routing on the qualified November paged FA4 consumer."""
from collections import defaultdict
import math
import re

import torch

from experiments.diffusiongemma_fresh_20261113 import native
from experiments.diffusiongemma_longbench_20261117 import kernels
from experiments.diffusiongemma_longbench_20261117.runtime import GLOBAL, Runtime as LongBenchRuntime
from experiments.diffusiongemma_longbench_20261117.runtime import install as install_runtime

DENSE_FULL = 'dense_full_fix51994'
DENSE_PIECEWISE = 'dense_piecewise'
ALL_KEPT = 'allkept_fa4'
MASS = 'mass_keep30_global_r4'
BLASST = 'blasst_cti_r4'
VALUE = 'v2_cti_r4'
CUMULATIVE = 'cumulative_d512_r4'
REFERENCE = (DENSE_FULL, DENSE_PIECEWISE, ALL_KEPT, MASS)
ADAPTIVE = (BLASST, VALUE, CUMULATIVE)
ARMS = REFERENCE + ADAPTIVE
CONTEXT_LIMIT = 8192
KEY_TILE = 64
QUERY_TILE = 128
INITIAL = {BLASST: 6.0, VALUE: .003, CUMULATIVE: .05}


def optional_quota(eligible, mandatory):
    return ((3 * eligible + 9) // 10 - mandatory).clamp_min(0)


def mass_mask(stats, mandatory):
    """Worst-row FP32 tile softmax mass, with ascending logical tile ties."""
    lm = stats.lm
    if lm.dtype != torch.float32:
        raise ValueError('expected FP32 tile log masses')
    finite = torch.isfinite(lm)
    eligible = finite.any(-1)
    mandatory = eligible & mandatory[None, :]
    quota = optional_quota(eligible.sum(-1), mandatory.sum(-1))
    probabilities = (lm - torch.logsumexp(lm, dim=1, keepdim=True)).exp()
    score = probabilities.masked_fill(~finite, 0).amax(-1)
    eligible_optional = eligible & ~mandatory
    score = score.masked_fill(~eligible_optional, -torch.inf)
    tiles = lm.shape[1]
    index = torch.arange(tiles, device=lm.device, dtype=torch.int64)
    # Nonnegative FP32 masses have the same ordering as their int32 bits.
    # Lower bits make the top-k order unique, including equal/zero scores.
    rank_key = (score.view(torch.int32).long() << 32) | ((2**32 - 1) - index)
    order = rank_key.topk((3 * tiles + 9) // 10, sorted=True).indices
    take = index[:order.shape[1]][None, :] < quota[:, None]
    keep = torch.zeros_like(eligible).scatter_(1, order, take) | mandatory
    stats.fallback_units = (torch.isnan(lm) | torch.isposinf(lm)).any((1, 2))
    return torch.where(stats.fallback_units[:, None], eligible, keep)


def refresh_due(call):
    return (call - 1) % 4 == 0


def build(arm):
    from vllm import LLM
    from experiments.diffusiongemma_longbench_20261117.native import MODEL

    return LLM(
        model=MODEL, tokenizer=MODEL, dtype='bfloat16', max_model_len=CONTEXT_LIMIT,
        max_num_seqs=1, max_num_batched_tokens=2048, gpu_memory_utilization=.90,
        kv_cache_memory_bytes=2 * 1024**3, enable_prefix_caching=False,
        language_model_only=True,
        enforce_eager=False,
        compilation_config=dict(
            mode=3, cudagraph_mode='FULL' if arm == DENSE_FULL else 'PIECEWISE',
            cudagraph_capture_sizes=[256], backend='eager', custom_ops=['all'],
        ),
        attention_config=dict(backend='FLASH_ATTN', flash_attn_version=4),
        diffusion_config=dict(canvas_length=256, max_denoising_steps=48),
        seed=42,
    )


class Runtime(LongBenchRuntime):
    """Retain the qualified geometry, native adapter, and physical work audit."""

    profile = False

    def reset(self, prompt_length):
        super().reset(prompt_length)
        self.module_spans = []
        self.timing_spans = []

    def mark(self, group, call, *args, **kwargs):
        if not self.audit or not self.profile:
            return call(*args, **kwargs)
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        result = call(*args, **kwargs)
        end.record()
        self.module_spans.append((group, start, end))
        return result

    def select(self, q, cache, table, index, mandatory, impl):
        n, heads, _ = q.shape
        length = self.length
        units = heads * math.ceil(n / QUERY_TILE)
        tiles = len(mandatory)
        needs_value = self.arm in (VALUE, CUMULATIVE)
        rank = 32 if self.arm == VALUE else 0
        workspace = self.workspace(q, rank, needs_value, allocate_kv=False)
        derived = self.derived(index, q, needs_value, rank)
        k, v, cached_nu, changed = self.mark(
            'discovery_derived_cache', derived.update,
            cache, table, length, self.current_start, self.canvas, self.bank.get(index),
        )
        projected = derived.projected[:length] if rank else None
        rows = 128 if rank else 32
        stats = self.mark(
            'discovery_qk_projected_pv' if rank else 'discovery_qk',
            kernels.statistics, q, k, projected, impl.scale, rows=rows,
            buffers=workspace['stats'],
        )
        nu = (cached_nu[torch.arange(heads, device=q.device) // 8].repeat_interleave(math.ceil(n / QUERY_TILE))
              if needs_value else torch.ones(units, device=q.device))
        if self.arm == MASS:
            keep = self.mark('mass_selection', mass_mask, stats, mandatory)
        elif self.arm == CUMULATIVE:
            keep = self.mark(
                'd512_discovery_pv_and_bound', kernels.cumulative_fused,
                q, k, v, stats, nu, mandatory, self.parameter, impl.scale,
                rows_full=32, rows_cost=32,
            )
        else:
            threshold = self.parameter if rank else self.parameter - math.log(length)
            keep = self.mark(
                'online_selection', kernels.online, stats, nu, mandatory, threshold,
                value=bool(rank), mandatory_interval=(
                    self.current_start // KEY_TILE, math.ceil(self.current_end / KEY_TILE)),
                audit=False,
            )
        if self.audit:
            self.counts['discovery_qk_passes'] += 1
            self.counts['discovery_qk_pairs'] += heads * n * length
            self.counts['discovery_qk_tile_iterations'] += units * tiles * (QUERY_TILE // rows)
            self.counts['discovery_qk_ctas'] += units * tiles * (QUERY_TILE // rows)
            self.counts['discovery_k_read_token_requests'] += units * (QUERY_TILE // rows) * length
            self.counts['discovery_gather_kv_bytes'] += (length - changed) * 2 * 512 * 2 * (1 + needs_value)
            self.counts['derived_cache_updated_keys'] += length - changed
            self.counts['derived_cache_reused_prefix_keys'] += changed
            if rank:
                self.counts['projected_value_tokens'] += (length - changed) * 2
                self.counts['derived_projection_updated_tokens'] += (length - changed) * 2
            if self.arm == CUMULATIVE:
                self.counts['discovery_qk_pairs'] += 2 * heads * n * length
                self.counts['discovery_qk_passes'] += 2
                self.counts['full_pv_tokens'] += 2 * length * 2
                self.counts['discovery_qk_tile_iterations'] += 2 * units * tiles * 4
                self.counts['discovery_qk_ctas'] += (math.ceil(tiles / 64) + tiles) * units * 4
                self.counts['discovery_k_read_token_requests'] += 2 * units * 4 * length
                self.counts['discovery_full_v_read_token_requests'] += 2 * units * 4 * length
        return keep, stats.fallback_units

    def attention(self, impl, layer, q, key, value, cache, metadata, output, *args, **kwargs):
        if self.phase != 'denoise' or self.arm in (DENSE_FULL, DENSE_PIECEWISE):
            return None
        index = int(re.search(r'layers\.(\d+)\.', layer.layer_name).group(1))
        if index not in GLOBAL:
            return None
        assert (impl.head_size, impl.num_heads, impl.num_kv_heads) == (512, 16, 2)
        assert impl.scale == 1. and impl.logits_soft_cap in (None, 0.)
        n = metadata.num_actual_tokens
        q = q[:n]
        length = self.length
        table = metadata.block_table[0]
        signature = (index, length, n, self.current_start, self.current_end)
        refresh = refresh_due(self.call)
        if self.snapshot is not None:
            k, v = kernels.gather(cache, table, length, 512)
            self.snapshot(self, q, k, v, index, impl.scale)
        return self.mark(
            'module_refresh' if refresh else 'module_held', self.consume,
            q, cache, table, output, index, impl, signature, refresh,
        )

    def consume(self, q, cache, table, output, index, impl, signature, refresh):
        n, heads, _ = q.shape
        length = self.length
        if refresh:
            start = torch.arange(math.ceil(length / KEY_TILE), device=q.device) * KEY_TILE
            mandatory = (start < self.current_end) & (start + KEY_TILE > self.current_start)
            if self.arm == ALL_KEPT:
                keep = torch.ones((heads * math.ceil(n / QUERY_TILE), len(mandatory)),
                                  device=q.device, dtype=torch.bool)
                fallback = None
            else:
                keep, fallback = self.select(q, cache, table, index, mandatory, impl)
            if self.audit:
                torch._assert_async((keep | ~mandatory[None, :]).all(), 'missing mandatory support')
            lists = self.mark('compaction', kernels.make_lists, keep)
            layout = self.mark('selected_pages', kernels.fa4_layout, cache, table, length, lists, n, heads)
            entry = dict(keep=keep, mandatory=mandatory, layer=index, length=length, nquery=n,
                         current_start=self.current_start, current_end=self.current_end, canvas=self.canvas,
                         first=0, history=0, held=0, fa4_layout=layout)
            if fallback is not None:
                entry['fallback_units'] = fallback
            if self.audit:
                self.entries.append(entry)
                self.counts['refresh_layer_calls'] += 1
            prior = self.maps.get(signature)
            if prior is not None:
                prior.pop('fa4_layout', None)
            self.maps[signature] = entry
        else:
            entry = self.maps[signature]
            if self.audit:
                self.counts['held_layer_calls'] += 1
        if self.audit:
            entry['first' if self.call == 1 else 'history' if refresh else 'held'] += 1
            self.counts['consumer_paged_calls'] += 1
            self.counts['consumer_fa4_launches'] += 1 if entry['fa4_layout'][3] else 2
            self.counts['consumer_full_kv_gathers'] += 0
        result = self.mark('selected_consumer_refresh' if refresh else 'selected_consumer_held',
                           kernels.consume_paged_fa4, q, cache, entry['fa4_layout'], length, impl.scale)
        output[:n].copy_(result)
        return output

    def finish(self):
        result = super().finish()
        if self.audit and self.arm == MASS:
            entries = self.entries
            violations = 0
            for entry in entries:
                keep, mandatory = entry['keep'], entry['mandatory']
                expected = max(int(mandatory.sum()), (3 * keep.shape[1] + 9) // 10)
                violations += int((keep.sum(-1) != expected).sum())
            result['counts']['mass_quota_violations'] = violations
        if self.audit and self.profile:
            totals = defaultdict(float)
            counts = defaultdict(int)
            for key, start, end in self.module_spans:
                totals[key] += start.elapsed_time(end) / 1000
                counts[key] += 1
            result.update(attention_cuda_seconds=dict(totals), attention_span_calls=dict(counts))
        return result


def install(runtime):
    from experiments.diffusiongemma_longbench_20261117 import timing_observer
    from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl

    original = FlashAttentionImpl.forward

    def native_forward(self, layer, q, k, v, cache, metadata, output, *args, **kwargs):
        if (native.STATE.get('active') and runtime.phase == 'denoise' and self.head_size == 512
                and runtime.arm == DENSE_PIECEWISE):
            return runtime.mark('native_dense_global_module', original,
                                self, layer, q, k, v, cache, metadata, output, *args, **kwargs)
        return original(self, layer, q, k, v, cache, metadata, output, *args, **kwargs)

    FlashAttentionImpl.forward = native_forward
    receipt = install_runtime(runtime, observe_sampler=False)
    receipt['timing_spans'] = timing_observer.install(runtime, native.STATE)
    return receipt
