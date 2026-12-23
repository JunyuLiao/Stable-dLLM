"""Gate 2K (D-099) Phase 1: CPU checks of every statement in ``theory/propositions.md`` (NumPy FP64, no GPU, no data).

Each check draws random instances and tries to break the statement. A statement that fails here is not in the document.
``python3 -m experiments.gate2k_theory_checks`` writes ``theory/theory_checks.json``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results/gate2k_paper_hardening_20261223/theory/theory_checks.json"


def sig(x):
    return 1 / (1 + np.exp(-x))


def lse(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True)
    return np.squeeze(m, axis) + np.log(np.exp(x - m).sum(axis))


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


# ------------------------------------------------------------------------------------------------ C1
def pass_time(gb, ridge):
    """Roofline time of one attention pass in units of its memory time (4 L D bytes per KV head at full bandwidth)."""
    return max(1., gb / ridge)


def fusion_speedup(gb, ridge):
    return 2 * pass_time(gb, ridge) / pass_time(2 * gb, ridge)


def fusion_speedup_piecewise(gb, ridge):
    x = gb / ridge
    return 2. if x <= .5 else 1 / x if x <= 1 else 1.


def check_c1():
    x = np.exp(np.random.default_rng(0).uniform(-4, 4, 20000))
    err = max(abs(fusion_speedup(v, 1.) - fusion_speedup_piecewise(v, 1.)) for v in x)
    # FLOP and bytes of one KV head: G query heads, b rows, L keys, BF16 K and V, one QK product and one PV product
    G, b, L, D = 4, 32, 32768, 128
    flop, byte = 2 * 2 * G * b * L * D, 2 * 2 * L * D
    return dict(piecewise_max_abs_error=float(err), intensity=flop / byte, equals_G_times_b=flop / byte == G * b)


# ------------------------------------------------------------------------------------------------ C2
def check_c2(trials=200_000):
    rng = np.random.default_rng(1)
    out = {}
    V = 12
    z = rng.normal(size=(trials, V)) * rng.uniform(.3, 6, (trials, 1))
    dz = rng.normal(size=(trials, V)) * np.exp(rng.uniform(-3, 2, (trials, 1)))
    zh, y1, yh = z + dz, z.argmax(-1), (z + dz).argmax(-1)
    idx = np.arange(trials)
    ph, p = softmax(zh), softmax(z)
    logit = lambda q: np.log(q) - np.log1p(-q)
    osc = np.abs(dz - dz[idx, yh][:, None]).max(-1)
    for tau in (.5, .9):
        th = math.log(tau / (1 - tau))
        wrong = (ph[idx, yh] > tau) & (yh != y1)
        need = th - logit(np.minimum(p[idx, yh], 1 - 1e-12))            # distance of the wrong token to the threshold
        gap = z[idx, y1] - z[idx, yh]
        out[f"wrong_accept_tau{tau}"] = dict(
            events=int(wrong.sum()), min_slack_pairwise=float((osc - need)[wrong].min()),
            min_slack_half_inf_norm=float((np.abs(dz).max(-1) - .5 * (th + gap))[wrong].min()),
            min_required_distance=float(need[wrong].min()), theta=th)
        # tightness of the false-reject distance: moving every competitor up by (distance + tiny) flips acceptance
        ok = p[idx, y1] > tau
        d = logit(np.minimum(p[idx, y1], 1 - 1e-15))[ok] - th
        zz = z[ok] + (d + 1e-6)[:, None]
        zz[np.arange(len(d)), y1[ok]] = z[ok, :][np.arange(len(d)), y1[ok]]
        out[f"false_reject_tau{tau}"] = dict(cases=int(ok.sum()), all_flip=bool((softmax(zz).max(-1) <= tau).all()),
                                             smallest_distance=float(d.min()))
    # sigma under symmetric zero-mean noise: never above the noise-free value for any margin > 0 (not only p > 0.73)
    m = np.linspace(1e-3, 12, 400)[:, None]
    s = np.linspace(0, 20, 2001)[None]
    out["sigma_symmetric_noise_max_gain"] = float((.5 * (sig(m + s) + sig(m - s)) - sig(m)).max())
    # curvature of the two-token entropy as a function of the margin: convex iff m tanh(m / 2) > 1
    f = lambda t: t * math.tanh(t / 2) - 1
    lo, hi = 1., 2.
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    h = lambda t: -(sig(t) * np.log(sig(t)) + sig(-t) * np.log(sig(-t)))
    grid, e = np.linspace(-8, 8, 3201), 1e-3
    d2 = (h(grid + e) - 2 * h(grid) + h(grid - e)) / e ** 2
    ana = sig(grid) * sig(-grid) * (grid * np.tanh(grid / 2) - 1)
    out["binary_entropy"] = dict(convex_from_margin=lo, convex_from_probability=float(sig(lo)),
                                 second_derivative_max_abs_error=float(np.abs(d2 - ana).max()),
                                 handoff_range_p_gt=.73, second_derivative_at_p_0_75=float(
                                     sig(math.log(3)) * sig(-math.log(3)) * (math.log(3) * math.tanh(math.log(3) / 2) - 1)))
    # sharpening z -> beta z lowers the entropy of any distribution: dH / d beta = -beta Var_p(z)
    zz = rng.normal(size=(2000, 50)) * 3
    H = lambda x: -(softmax(x) * np.log(softmax(x))).sum(-1)
    num = (H(zz * 1.0001) - H(zz * .9999)) / 2e-4
    pz = softmax(zz)
    var = (pz * zz ** 2).sum(-1) - (pz * zz).sum(-1) ** 2
    out["sharpening_derivative_max_abs_error"] = float(np.abs(num + var).max())
    # acceptance change under small noise with mean m and variance s^2: m f(theta) - s^2 f'(theta) / 2
    sd, mu, th, bias, noise = 2.5, 3., math.log(9), .12, .35
    phi = lambda x, s_: math.exp(-x * x / (2 * s_ * s_)) / (s_ * math.sqrt(2 * math.pi))
    cdf = lambda x: .5 * (1 + math.erf(x / math.sqrt(2)))
    exact = cdf((mu + bias - th) / math.hypot(sd, noise)) - cdf((mu - th) / sd)
    f0 = phi(th - mu, sd)
    out["acceptance_change_small_noise"] = dict(exact=exact, formula=bias * f0 - .5 * noise ** 2 * f0 * (mu - th) / sd ** 2)
    return out


# ------------------------------------------------------------------------------------------------ C4
def allocate(S, K, c):
    """Tiles per head of Algorithm 1: the first ``K`` pairs (h, r), r < c, by priority, ties to lower r then lower h."""
    H, J = S.shape
    c = min(c, J - 1)
    pairs = sorted(((-S[h, r], r, h) for h in range(H) for r in range(c)))
    k = np.zeros(H, int)
    for _, _, h in pairs[:K]:
        k[h] += 1
    rest = pairs[K:]
    lam = -rest[0][0] if rest else 0.
    capped = k == c
    M = max((S[h, c] for h in range(H) if capped[h]), default=0.)
    return k, lam, M, capped


def check_c4(trials=1500):
    rng = np.random.default_rng(2)
    bad = dict(lam_decreases=0, M_increases=0, zero_set_shrinks=0, capped_set_grows=0, uncapped_head_gains=0,
               worst_priority_increases=0)
    strict = dict(lam=0, M=0, zero=0)
    l1_up = l1_down = 0
    for t in range(trials):
        H, J, k = int(rng.integers(2, 9)), int(rng.integers(8, 40)), int(rng.integers(1, 5))
        w = np.sort(rng.dirichlet(np.full(J, rng.choice([.05, .3, 2.])), H), 1)[:, ::-1]
        if t % 3 == 0:
            w = np.round(w, 2)                                           # many ties
        S = w.sum(1, keepdims=True) - np.concatenate((np.zeros((H, 1)), np.cumsum(w, 1)), 1)
        S = np.maximum(S, 0) * rng.uniform(.1, 1, (H, 1))
        S = np.minimum.accumulate(S, 1)
        gam = rng.uniform(.4, 1.2, (H, 1))
        prev = None
        for c in range(k, J + 1):
            if H * min(c, J - 1) < H * k:
                continue
            now = allocate(S, H * k, c)
            err = (S[np.arange(H), now[0]][:, None] ** gam).sum()
            if prev is not None:
                (k0, l0, M0, C0, e0), (k1, l1, M1, C1) = prev, now
                bad["lam_decreases"] += l1 < l0 - 1e-15
                bad["M_increases"] += M1 > M0 + 1e-15
                bad["zero_set_shrinks"] += bool(((k0 == 0) & (k1 > 0)).any())
                bad["capped_set_grows"] += bool((C1 & ~C0).any())
                bad["uncapped_head_gains"] += bool((k1 > k0)[~C0].any())
                bad["worst_priority_increases"] += max(l1, M1) > max(l0, M0) + 1e-15
                strict["lam"] += l1 > l0
                strict["M"] += M1 < M0
                strict["zero"] += int((k1 == 0).sum() > (k0 == 0).sum())
                l1_up += err > e0 + 1e-12
                l1_down += err < e0 - 1e-12
            prev = (*now, err)
    return dict(violations=bad, strict_changes_seen=strict, summed_error_went_up=int(l1_up), summed_error_went_down=int(l1_down))


# ------------------------------------------------------------------------------------------------ C5
def check_c5(trials=4000):
    rng = np.random.default_rng(3)
    n, d = 64, 16
    e1 = e2 = e3 = 0.
    std_ratio = []
    for _ in range(trials):
        k = rng.normal(size=(n, d)) * rng.uniform(.2, 2, d) + rng.normal(size=d) * 3
        q0 = rng.normal(size=d)
        q = q0 + rng.normal(size=d) * .3
        k1 = k.copy()
        k1[-8:] += rng.normal(size=(8, d)) * .3                          # the current block's own keys change
        D = np.zeros(n, bool)
        D[rng.choice(n - 8, 40, replace=False)] = True                   # dropped tokens are all in the fixed prefix
        z0, z1 = k @ q0 / math.sqrt(d), k1 @ q / math.sqrt(d)
        om = lambda z: lse(z[D]) - lse(z[~D])
        dz = z1 - z0
        rhs = lambda x: math.log((softmax(z0[D]) * np.exp(x[D])).sum()) - math.log((softmax(z0[~D]) * np.exp(x[~D])).sum())
        e1 = max(e1, abs(om(z1) - om(z0) - rhs(dz)))
        e2 = max(e2, abs(rhs(dz) - rhs(dz - (q - q0) @ k.mean(0) / math.sqrt(d))))   # mean key cancels
        R = softmax(z0)[D].sum()
        e3 = max(e3, abs(math.log(R / (1 - R)) - om(z0)))
        fixed = k @ (q - q0) / math.sqrt(d)
        std_ratio.append(math.sqrt((((q - q0) * k.std(0)) ** 2).sum() / d) / fixed.std())
    # a large typical change with no change of the omitted mass: every token's twin sits on the other side
    a = rng.normal(size=32)
    z0, dz = np.concatenate((a, a)), np.tile(rng.normal(size=32) * 5, 2)
    D = np.arange(64) < 32
    drift = (lse((z0 + dz)[D]) - lse((z0 + dz)[~D])) - (lse(z0[D]) - lse(z0[~D]))
    return dict(identity_max_abs_error=float(e1), mean_key_shift_max_abs_error=float(e2), logit_R_max_abs_error=float(e3),
                predicted_over_true_std=dict(median=float(np.median(std_ratio)), p05=float(np.quantile(std_ratio, .05)),
                                             p95=float(np.quantile(std_ratio, .95))),
                counterexample=dict(std_of_change=float(dz.std()), drift=float(drift)))


# ------------------------------------------------------------------------------------------------ A.1 and Corollary 3.2
def check_a1(trials=20000):
    rng = np.random.default_rng(4)
    e1 = e2 = worst = 0.
    near = []
    for _ in range(trials):
        n, d = 24, 6
        v = rng.normal(size=(n, d))
        p = softmax(rng.normal(size=n) * rng.uniform(.5, 8))
        D = rng.random(n) < rng.uniform(.1, .9)
        if D.all() or not D.any():
            continue
        R = p[D].sum()
        o, oh, vd = p @ v, p[~D] @ v[~D] / (1 - R), p[D] @ v[D] / R
        e1 = max(e1, np.abs((o - vd) - (1 - R) * (oh - vd)).max())
        e2 = max(e2, np.abs((oh - o) - R * (oh - vd)).max())
        worst = max(worst, np.linalg.norm(oh - o) / (2 * np.linalg.norm(v, axis=1).max() * R))
        if R > .999:
            near.append(np.linalg.norm(oh - o) / (2 * np.linalg.norm(v, axis=1).max()))
    return dict(o_minus_vD_factor_error=float(e1), identity_error=float(e2), max_error_over_2VR=float(worst),
                cases_R_above_0_999=len(near), max_error_over_2V_there=float(max(near)))


def main():
    res = dict(gate="2K", stage="phase1_theory_checks", c1=check_c1(), c2=check_c2(), c4=check_c4(), c5=check_c5(),
               a1=check_a1())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(json.dumps(res, default=lambda x: x.item()))
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
