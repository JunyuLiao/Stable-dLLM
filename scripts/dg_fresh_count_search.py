"""Bounded nonmonotonic calibration proposals from sparsity counts only."""
import math


OFFSETS = (0., 2., 4., 6., -2., -4., -6.)


def next_log_parameter(initial, trials):
    """Seven fixed log-grid probes, then three count-only interval refinements.

    A target-crossing interval is preferred. Otherwise refine a neighborhood
    of the closest measured sparsity. Both sides remain eligible; no global
    monotonicity assumption discards unexplored lower thresholds.
    """
    if len(trials) >= 10:
        raise ValueError('ten-candidate limit reached')
    if len(trials) < len(OFFSETS):
        return initial + OFFSETS[len(trials)]
    points = sorted((float(t['log_parameter']), float(t['sparsity'])) for t in trials)
    intervals = []
    for (a, sa), (b, sb) in zip(points, points[1:]):
        assert math.isfinite(sa) and math.isfinite(sb) and 0 <= sa <= 1 and 0 <= sb <= 1
        width = b-a
        if width <= 1e-10:
            continue
        crossing = (sa-.5)*(sb-.5) <= 0
        priority = (0 if crossing else 1, min(abs(sa-.5), abs(sb-.5)), -width, a)
        intervals.append((priority, (a+b)/2))
    if not intervals:
        raise ValueError('no unused interval')
    return min(intervals)[1]
