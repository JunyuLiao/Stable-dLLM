"""Gate 2J (D-094) power-headroom timing. Every timed burst starts after an idle gap (150 ms) so that average power stays
below the 700 W board limit, and an external process samples the SM clock, throttle reasons and power through NVML every
4 ms. Each operation is reported with ``mean_mhz`` / ``min_mhz`` / ``bursts_below_lock``."""
from __future__ import annotations

from collections import defaultdict
import random
import subprocess
import sys
import time

import numpy as np

from experiments import gate2j_common as c
from experiments.gate2i_clockcheck import SAMPLER


class PowerTimer:
    """``with PowerTimer(tag) as pt: ms = pt.time_jobs(graphs, jobs, rounds, repeats, gate)``; ``pt.stats(prefix)``."""

    def __init__(self, tag, gap_ms=c.GAP_MS):
        self.dir = c.private_dir(c.PRIVATE / "clock" / f"{tag}_{int(time.time())}")
        self.gap, self.bursts, self.proc, self.scope = gap_ms / 1e3, [], None, ""

    def __enter__(self):
        self.proc = subprocess.Popen([sys.executable, "-c", SAMPLER, c.GPU_UUID, str(self.dir / "clock.txt")])
        time.sleep(.3)
        return self

    def __exit__(self, *exc):
        self.stop()
        return False

    def stop(self):
        if self.proc is not None:
            self.proc.terminate()                                       # our own sampler process
            self.proc.wait()
            self.proc = None

    def time_jobs(self, graphs, jobs, rounds, repeats, gate, *, seed=1, warmup=2):
        """``jobs``: label -> (graph key, untimed setup or None). Medians in ms; random order per round."""
        import torch
        rng, labels, samples = random.Random(seed), list(jobs), defaultdict(list)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

        def one(label, timed):
            key, setup = jobs[label]
            g = graphs[key][0]
            if setup is not None:
                setup()
                g.replay()
            torch.cuda.synchronize()
            if not timed:
                for _ in range(repeats):
                    g.replay()
                return
            time.sleep(self.gap)
            t0 = time.monotonic()
            start.record()
            for _ in range(repeats):
                g.replay()
            end.record()
            end.synchronize()
            ms = start.elapsed_time(end) / repeats
            samples[label].append(ms)
            self.bursts.append((self.scope, label, t0, time.monotonic(), ms))
        for _ in range(warmup):
            for label in labels:
                one(label, False)
        torch.cuda.synchronize()
        before = gate.snapshot()
        for _ in range(rounds):
            for label in rng.sample(labels, len(labels)):
                one(label, True)
        after = gate.snapshot()
        assert before == after, ("graph capture or compile inside timing", before, after)
        return {k: float(np.median(v)) for k, v in samples.items()}

    def clock_window(self, t0, t1):
        S = self.samples()
        i, j = np.searchsorted(S[:, 0], [t0, t1])
        if j <= i:                                                     # burst shorter than the 4 ms sampling period
            i, j = max(0, i - 1), min(len(S), i + 1)
        return S[i:j]

    def samples(self):
        time.sleep(.02)
        rows = [l.split() for l in open(self.dir / "clock.txt")]
        return np.array([[float(x) for x in r] for r in rows if len(r) == 4])

    def stats(self, scope=None):
        """label -> median ms and clock statistics of the bursts recorded under ``scope`` (default: the current one)."""
        scope, S, by = self.scope if scope is None else scope, self.samples(), defaultdict(list)
        for sc, label, t0, t1, ms in self.bursts:
            if sc != scope:
                continue
            i, j = np.searchsorted(S[:, 0], [t0, t1])
            if j <= i:
                i, j = max(0, i - 1), min(len(S), i + 1)
            by[label].append((ms, S[i:j, 1].mean(), S[i:j, 1].min(), S[i:j, 3].max() / 1e3))
        out = {}
        for label, v in by.items():
            v = np.array(v)
            out[label] = dict(ms=round(float(np.median(v[:, 0])), 5), bursts=len(v),
                              iqr_ms=round(float(np.subtract(*np.percentile(v[:, 0], [75, 25]))), 5),
                              mean_mhz=round(float(v[:, 1].mean()), 1), min_mhz=int(v[:, 2].min()),
                              bursts_below_lock=int((v[:, 2] < c.LOCK_MHZ).sum()), max_power_w=round(float(v[:, 3].max()), 1))
        return out
