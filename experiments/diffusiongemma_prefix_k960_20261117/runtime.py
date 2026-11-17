"""Two changes to fresh mass ranking: prefix quota and dense refresh output.

The fresh statistics, list compactor, D512 consumer, sampler and adapter are
imported unchanged. This is not the October progress/sticky/carry method.
"""
import math
import re
from collections import defaultdict
import torch
from experiments.diffusiongemma_fresh_20261113 import kernels, native
from experiments.diffusiongemma_fresh_20261113.runtime import Runtime as FreshRuntime, install

ARMS = {'mass_prefix_k960_dense_refresh_r4': 960,
        'mass_prefix_k1920_dense_refresh_r4': 1920,
        'mass_prefix_k128_dense_refresh_r4': 128}


def prefix_rank(stats, current_start, current_end, prefix_tokens):
    assert prefix_tokens in (128, 960, 1920) and prefix_tokens % 64 == 0
    # Identical fresh full-softmax mass score and valid-row Q128 maximum.
    p = (stats.lm - torch.logsumexp(stats.lm, 1, keepdim=True)).exp().masked_fill(~torch.isfinite(stats.lm), 0.)
    score = p.amax(-1)
    eligible = torch.isfinite(stats.lm).any(-1)
    j = torch.arange(score.shape[-1], device=score.device)
    mandatory = (j * 64 < current_end) & ((j + 1) * 64 > current_start)
    optional = eligible & (((j + 1) * 64 <= current_start)[None, :])
    ranked = score.masked_fill(~optional, -math.inf)
    order = ranked.argsort(dim=-1, descending=True, stable=True)
    quota = optional.sum(-1).clamp(max=prefix_tokens // 64)
    take = torch.arange(score.shape[-1], device=score.device)[None, :] < quota[:, None]
    selected = torch.zeros_like(eligible).scatter_(1, order, take) & optional
    keep = selected | (mandatory[None, :] & eligible)
    # Preserve fresh exceptional invalid-statistics full-support behavior.
    stats.fallback_units = (~torch.isfinite(stats.lm) & ~torch.isneginf(stats.lm)).any((1, 2))
    keep[stats.fallback_units] = eligible[stats.fallback_units]
    return keep


class Runtime(FreshRuntime):
    def reset(self, prompt_length):
        super().reset(prompt_length)
        self.selected_entries = []

    def attention(self, impl, layer, q, key, value, cache, metadata, output, *args, **kwargs):
        n = metadata.num_actual_tokens
        index = int(re.search(r'layers\.(\d+)\.', layer.layer_name).group(1))
        if self.phase != 'denoise' or index not in (5, 11, 17, 23, 29) or self.arm.startswith('dense_'):
            return None
        if self.arm not in ARMS:
            return super().attention(impl, layer, q, key, value, cache, metadata, output, *args, **kwargs)
        assert impl.head_size == 512 and impl.num_heads == 16 and impl.num_kv_heads == 2
        assert impl.scale == 1. and impl.logits_soft_cap in (None, 0., 0)
        length = self.length
        qb, jt = math.ceil(n / 128), math.ceil(length / 64)
        k, v = kernels.gather(cache, metadata.block_table[0], length, 512)
        if self.snapshot is not None:
            self.snapshot(self, q[:n], k, v, index, impl.scale)
        j = torch.arange(jt, device=q.device)
        mapping = (j * 64 < self.current_end) & ((j + 1) * 64 > self.current_start)
        signature = (index, length, n, self.current_start, self.current_end)
        refresh = (self.call - 1) % 4 == 0 or signature not in self.maps
        if refresh:
            stats = kernels.statistics(q[:n], k, None, impl.scale)
            # Retain fresh mass arm's numerical work, including unused V norm.
            nu = v.float().square().sum(-1).mean(0).sqrt()
            nu = nu[torch.arange(16, device=q.device) // 8].repeat_interleave(qb)
            self.counts['discovery_qk_pairs'] += 16 * n * length
            keep = prefix_rank(stats, self.current_start, self.current_end, ARMS[self.arm])
            torch._assert_async(keep[:, mapping].all(), 'mandatory current support missing')
            common = dict(layer=index, length=length, nquery=n, current_start=self.current_start,
                          current_end=self.current_end, mandatory=mapping, canvas=self.canvas,
                          fallback_units=stats.fallback_units)
            entry = dict(common, keep=keep, first=0, history=0, held=0,
                         lists=kernels.make_lists(keep))
            self.selected_entries.append(entry)
            self.entries.append(entry)  # Only its held calls are charged below.
            self.maps[signature] = entry
            full = torch.ones_like(keep)
            consumed = dict(common, keep=full, first=int(self.call == 1),
                            history=int(self.call != 1), held=0)
            self.entries.append(consumed)
            lists = kernels.make_lists(full)
            self.counts['discovery_qk_passes'] += 1
            self.counts['refresh_layer_calls'] += 1
            self.counts['geometry_refresh_layer_calls'] += int((self.call - 1) % 4 != 0)
        else:
            entry = self.maps[signature]
            entry['held'] += 1
            lists = entry['lists']
            self.counts['held_layer_calls'] += 1
        result = kernels.consume_lists(q[:n], k, v, lists, impl.scale)
        output[:n].copy_(result)
        return output

    @staticmethod
    def work(entry):
        mask = entry['keep'].cpu().reshape(16, math.ceil(entry['nquery'] / 128), -1)
        jt = mask.shape[-1]
        j = torch.arange(jt)
        keys = (entry['length'] - j * 64).clamp(min=0, max=64)
        rows = (entry['nquery'] - torch.arange(mask.shape[1]) * 128).clamp(min=0, max=128)
        must = entry['mandatory'].cpu()
        # Prefix keys inside a mandatory mixed boundary are explicitly separate.
        prefix_keys = (entry['current_start'] - j * 64).clamp(min=0, max=64).minimum(keys)
        return dict(eligible=mask.numel(), kept=int(mask.sum()),
                    skipped=mask.numel() - int(mask.sum()),
                    eligible_valid_keys=int(keys.sum()) * mask.shape[0] * mask.shape[1],
                    kept_valid_keys=int((mask * keys).sum()),
                    eligible_qk_pairs=16 * entry['nquery'] * entry['length'],
                    kept_qk_pairs=int((mask * keys * rows[None, :, None]).sum()),
                    mandatory_eligible=int(must.sum()) * mask.shape[0] * mask.shape[1],
                    mandatory_kept=int(mask[:, :, must].sum()),
                    optional_eligible=int((~must).sum()) * mask.shape[0] * mask.shape[1],
                    optional_kept=int(mask[:, :, ~must].sum()),
                    mandatory_valid_keys=int((mask * keys * must).sum()),
                    optional_valid_keys=int((mask * keys * ~must).sum()),
                    mandatory_prefix_valid_keys=int((mask * prefix_keys * must).sum()))

    def finish(self):
        if self.arm not in ARMS:
            return super().finish()
        result = super().finish()
        totals = defaultdict(lambda: defaultdict(int))
        for e in self.entries:
            phase = 'held' if e['held'] else 'refresh'
            uses = e['first'] + e['history'] + e['held']
            if not uses:
                continue
            w = self.work(e)
            for label in ('pooled', phase, 'first_canvas' if e['canvas'] == 1 else 'subsequent_canvases',
                          phase + ('/first_canvas' if e['canvas'] == 1 else '/subsequent_canvases')):
                for key, value in w.items(): totals[label][key] += value * uses
        violations = fallback_units = selected_units = 0
        for e in self.selected_entries:
            w = self.work(e)
            for key, value in w.items(): totals['selected_on_refresh'][key] += value
            mask = e['keep'].cpu()
            eligible_optional = e['current_start'] // 64
            actual = mask[:, :eligible_optional].sum(-1)
            fallback = e['fallback_units'].cpu()
            # Native states have all query units valid; synthetic invalid rows
            # are qualified independently before generation.
            violations += int(((actual != min(ARMS[self.arm] // 64, eligible_optional)) & ~fallback).sum())
            fallback_units += int(fallback.sum())
            selected_units += len(mask)
        for v in totals.values():
            v['sparsity'] = v['skipped'] / v['eligible'] if v['eligible'] else 0.
        c = result['counts']
        assert totals['pooled']['eligible'] == c['global_eligible']
        assert totals['pooled']['kept'] == c['global_kept']
        assert totals['refresh']['kept'] == totals['refresh']['eligible']
        assert violations == 0, ('optional quota violations', violations)
        result.update(consumer_work=dict(totals), fixed_prefix_budget=dict(
            prefix_tokens=ARMS[self.arm], optional_tiles=ARMS[self.arm] // 64,
            selected_refresh_units=selected_units, normal_quota_violations=violations,
            exceptional_fallback_refresh_units=fallback_units,
            valid_key_definition='sum of actual valid keys per head/Q128 unit; qk_pairs weights each valid query row',
            selected_refresh_is_not_consumed_refresh=True))
        return result
