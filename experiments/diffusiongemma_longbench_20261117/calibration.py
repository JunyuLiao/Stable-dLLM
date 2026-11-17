"""Count-only target and nonmonotone scalar search; no quality inputs."""
import math

WEIGHTS={'short':90.,'medium':107.5,'long':54.}


def weighted_work(rows):
    if len(rows)!=6 or {x:sum(r['length']==x for r in rows) for x in WEIGHTS}!={x:2 for x in WEIGHTS}:
        raise ValueError('expected exactly two count rows per length stratum')
    allowed={'length','eligible','kept'}
    if any(set(r)!=allowed for r in rows):raise ValueError('calibrator accepts only stratum and work counts')
    if any(not 0<=r['kept']<=r['eligible'] or r['eligible']<=0 for r in rows):raise ValueError('invalid work counts')
    eligible=sum(WEIGHTS[r['length']]*r['eligible'] for r in rows)
    kept=sum(WEIGHTS[r['length']]*r['kept'] for r in rows)
    raw_e=sum(r['eligible'] for r in rows);raw_k=sum(r['kept'] for r in rows)
    return dict(weighted_eligible=eligible,weighted_kept=kept,sparsity=1-kept/eligible,
                unweighted_sparsity=1-raw_k/raw_e)


def next_log_parameter(points,center,target):
    """Seven two-sided log probes, then nearest bracketing-gap refinement.

    All observed segments are eligible for refinement, including reversals.
    No assumption of global trajectory monotonicity or bisection convergence.
    """
    offsets=[0.,4.,-4.,8.,-8.,12.,-12.]
    if len(points)<7:return center+offsets[len(points)]
    if len(points)>=10:return None
    ordered=sorted(points,key=lambda p:p['log_parameter'])
    brackets=[]
    for a,b in zip(ordered,ordered[1:]):
        if (a['sparsity']-target)*(b['sparsity']-target)<=0:
            brackets.append((min(abs(a['sparsity']-target),abs(b['sparsity']-target)),
                             -(b['log_parameter']-a['log_parameter']),a['log_parameter'],b['log_parameter']))
    if brackets:
        _,_,a,b=min(brackets);return (a+b)/2
    nearest=min(enumerate(points),key=lambda pair:(abs(pair[1]['sparsity']-target),pair[0]))[1]
    used={p['log_parameter'] for p in points}
    candidates=[nearest['log_parameter']+x for x in [-2.,2.,-1.,1.,-6.,6.]]
    return next(x for x in candidates if x not in used)


def choose(points,target):
    if not points or len(points)>10:raise ValueError('invalid candidate count')
    return min(enumerate(points),key=lambda pair:(abs(pair[1]['sparsity']-target),pair[0]))[1]


def sample_interval(rows):
    """Enumerate the stratified two-draw bootstrap (64 equally likely draws).

    This only describes variability among the six chosen questions; it cannot
    certify that their native trajectories represent the complete cohort.
    """
    import itertools
    weighted_work(rows)
    categories={category:[r for r in rows if r['length']==category] for category in WEIGHTS}
    values=[]
    choices=[(0,0),(0,1),(1,0),(1,1)]
    for groups in itertools.product(choices,repeat=3):
        sample=[]
        for category,indices in zip(WEIGHTS,groups):sample.extend(categories[category][i] for i in indices)
        values.append(weighted_work(sample)['sparsity'])
    values.sort()
    return dict(lower=values[1],upper=values[-2],resamples=64,
                interpretation='six-question within-stratum bootstrap only; full-panel drift must be reported')
