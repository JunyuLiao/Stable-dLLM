"""Measure the qualified GLOBAL adapter on common captured native tensors.

This is an isolated adapter measurement, excluding QKV projections/cache writes
and the rest of the native attention module. It makes no trajectory claim.
"""
import argparse, math, os, sys, statistics
from pathlib import Path
from types import SimpleNamespace
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import dg_fresh_campaign as c
from scripts.gpu_reservation import environment


def main(root, out):
    p = c.verify(root)
    os.environ.update(environment(ROOT / p['reservation']))
    os.environ.pop('CUDA_VISIBLE_DEVICES', None)
    import torch
    from experiments.diffusiongemma_fresh_20261113.runtime import Runtime
    from experiments.diffusiongemma_fresh_20261113 import kernels
    from scripts.dg_fresh_clean_timing_strict import strip_audit
    import types
    out.mkdir(parents=True, exist_ok=False)
    c.write(out / 'protocol.json', dict(source_sha256=c.sha(Path(__file__)),
        root_protocol_sha256=c.sha(root / 'protocol.json'), warm=3, repeats=10,
        selection='all-kept path: first call, later canvas, 1K/4K/8K crossings; all available, no accuracy selection',
        scope='isolated qualified GLOBAL adapter: gather, optional discovery, list construction, D512 consumer; excludes native QKV projection/cache write/other layers',
        held='current same-state QKV with the just-refreshed mask; no claim about mask aging or native request time'))
    measurements = 0
    for suite in ('aime26', 'humaneval'):
        leaf = root / 'panels' / suite / 'allkept_global_sparse_consumer' / 'attempt001'
        manifest = c.read(leaf / 'diagnostic_capture_manifest.json')
        for item in manifest['states']:
            if item['event'] not in ('first_canvas_call1', 'later_canvas', 'cross1024', 'cross4096', 'cross8192'):
                continue
            raw = torch.load(leaf / 'private/diagnostics' / item['file'], weights_only=True)
            q, k, v = [raw[x].cuda() for x in ('q', 'k', 'v')]
            length, hk, d = k.shape
            pages = math.ceil(length / 32)
            cache = torch.zeros((pages, hk, 32, 2 * d), device=q.device, dtype=k.dtype)
            packed = torch.zeros((pages * 32, hk, 2 * d), device=q.device, dtype=k.dtype)
            packed[:length] = torch.cat((k, v), -1)
            cache.copy_(packed.reshape(pages, 32, hk, 2 * d).permute(0, 2, 1, 3))
            table = torch.arange(pages, device=q.device, dtype=torch.int32)
            kg, vg = kernels.gather(cache, table, length, d)
            assert torch.equal(kg, k) and torch.equal(vg, v)
            metadata = SimpleNamespace(num_actual_tokens=q.shape[0], block_table=table[None])
            impl = SimpleNamespace(head_size=512, num_heads=16, num_kv_heads=2, scale=raw['scale'], logits_soft_cap=0.)
            layer = SimpleNamespace(layer_name='model.layers.5.attention')
            output = torch.empty_like(q)
            for arm in c.ARMS[2:]:
                parameter = c.read(root / 'panels' / suite / arm / 'attempt001/calibration.json')['chosen']['parameter']
                rt = Runtime(arm, parameter)
                rt.audit = False
                clean, removal = strip_audit(Runtime.attention, 'route')
                rt.attention = types.MethodType(clean, rt)
                rt.phase, rt.length, rt.current_start, rt.current_end = 'denoise', length, raw['current_start'], raw['current_end']
                weights = raw['weights'].cuda()
                rt.gate.weights = lambda n, device: weights
                for phase in ('refresh', 'held'):
                    rt.call = 1 if phase == 'refresh' else 2
                    samples = []
                    for repeat in range(13):
                        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        a.record()
                        result = rt.attention(impl, layer, q, k, v, cache, metadata, output)
                        b.record(); b.synchronize()
                        assert result is output
                        if repeat >= 3:
                            samples.append(a.elapsed_time(b))
                    c.append(out / 'records.jsonl', dict(suite=suite, event=item['event'], arm=arm,
                        phase=phase, length=length, parameter=parameter, samples_ms=samples,
                        median_ms=statistics.median(samples), eligible_tiles=rt.entries[-1]['keep'].numel(),
                        kept_tiles=int(rt.entries[-1]['keep'].sum()), cache_gather_exact=True))
                    measurements += 1
            del q, k, v, cache, packed, kg, vg
    c.write(out / 'final_complete.json', dict(status='complete_adapter_timing', cells=measurements,
        records_sha256=c.sha(out / 'records.jsonl'), limitations='Common frozen tensors; separately timed refresh/held; excludes native QKV projections, cache update, other layers, and host request; no speedup inferred from sparsity'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path); parser.add_argument('out', type=Path)
    a = parser.parse_args(); main(a.root.resolve(), a.out.resolve())
