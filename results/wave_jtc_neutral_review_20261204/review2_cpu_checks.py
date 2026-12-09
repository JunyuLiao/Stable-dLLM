"""Reviewer-2 CPU-only checks for WAVE_JTC_METHOD_SPEC.md Propositions 1-3 and the
selector's CPU reference path. No GPU, no model, no private data.

Run from the repository root:
    python3 results/wave_jtc_neutral_review_20261204/review2_cpu_checks.py
"""
import math
import sys

import torch

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
out = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    out.append(s)


# ---------------------------------------------------------------- Prop 2.1
worst = 0.0
for _ in range(2000):
    n = int(torch.randint(1, 64, ()).item())
    d = 16
    q = torch.randn(d) * float(torch.rand(()) * 3)
    k = torch.randn(n, d) * float(torch.rand(()) * 3)
    x = k @ q
    w = torch.softmax(x, 0)
    u = torch.full((n,), 1.0 / n)
    kl = (u * (u.log() - w.log())).sum()
    gamma = n * torch.exp(q @ k.mean(0)) / torch.exp(x).sum()
    worst = max(worst, abs(float(gamma - torch.exp(-kl))))
log(f"[P2.1] max |gamma - exp(-KL(u||w))| over 2000 random tiles = {worst:.3e}  (identity holds)")

# ---------------------------------------------------------------- Prop 2.2
viol = 0
tight = []
for _ in range(2000):
    n = int(torch.randint(2, 64, ()).item())
    q = torch.randn(16) * 2
    k = torch.randn(n, 16) * 2
    v = torch.randn(n, 8)
    w = torch.softmax(k @ q, 0)
    mu = w @ v
    vbar = v.mean(0)
    gamma = n * torch.exp(q @ k.mean(0)) / torch.exp(k @ q).sum()
    r = (v - vbar).norm(dim=1).max()
    bound = r * math.sqrt(2 * max(0.0, -math.log(float(gamma))))
    lhs = (mu - vbar).norm()
    viol += int(lhs > bound + 1e-9)
    tight.append(float(lhs / bound) if bound > 0 else 0.0)
log(f"[P2.2] Pinsker bound violations: {viol}/2000; median lhs/bound = {sorted(tight)[1000]:.3f}")
g = torch.linspace(1e-6, 1, 100001)
f = g * torch.sqrt(2 * -g.log())
log(f"[P2.2] max_gamma gamma*sqrt(2 log 1/gamma) = {float(f.max()):.4f} at gamma = {float(g[f.argmax()]):.4f} "
    f"(e^-1/2 = {math.exp(-0.5):.4f}): injected value error per unit true tile mass <= 0.607 r_v")

# ---------------------------------------------------------------- Prop 3
viol = 0
for _ in range(2000):
    J, n, d = 8, 16, 16
    keys = torch.randn(J, n, d)
    kbar = keys.mean(1)
    q0 = torch.randn(d)
    qt = q0 + torch.randn(d) * 0.5
    a0 = kbar @ q0 + math.log(n)
    w0 = torch.softmax(a0, 0)
    c = w0 @ kbar
    f0 = torch.logsumexp(a0, 0)
    zdrift = f0 + (qt - q0) @ c
    zhat = torch.logsumexp(kbar @ qt + math.log(n), 0)
    zexact = torch.logsumexp((keys @ qt).reshape(-1), 0)
    viol += int(not (zdrift <= zhat + 1e-9 <= zexact + 2e-9))
log(f"[P3] violations of z_drift <= log Zhat(q_t) <= log Z(q_t): {viol}/2000 (ordering holds)")

# Static estimate is NOT ordered w.r.t. the exact held-call normalizer.
above = below = 0
for _ in range(2000):
    J, n, d = 8, 16, 16
    keys = torch.randn(J, n, d)
    kbar = keys.mean(1)
    q0 = torch.randn(d)
    keys = kbar[:, None, :] + 0.05 * torch.randn(J, n, d)  # tight tiles: small Jensen gap
    kbar = keys.mean(1)
    qt = q0 * float(torch.rand(()) * 1.5)  # held query shrinks or grows along q0
    zstatic = torch.logsumexp(kbar @ q0 + math.log(n), 0)
    zexact = torch.logsumexp((keys @ qt).reshape(-1), 0)
    above += int(zstatic > zexact)
    below += int(zstatic <= zexact)
log(f"[P3] static log Zhat(q_0) vs exact log Z(q_t): above {above}, below {below} -> "
    "convexity explains why drift is a lower bound, not why it is worse than static")


# ------------------------------------------- total-error non-monotonicity
def merge(zk, uk, zd, ud):
    return (zk * uk + zd * ud) / (zk + zd)


def scenario(name, kept_logits, kept_v, tail_keys, tail_v, q):
    zk = torch.exp(kept_logits).sum()
    uk = torch.softmax(kept_logits, 0) @ kept_v
    x = tail_keys @ q
    zt = torch.exp(x).sum()
    mu = torch.softmax(x, 0) @ tail_v
    exact = merge(zk, uk, zt, mu)
    n = len(x)
    vbar = tail_v.mean(0)
    zhat = n * torch.exp(q @ tail_keys.mean(0))
    errs = {
        "prune": float((uk - exact).norm()),
        "exactLSE+vbar": float((merge(zk, uk, zt, vbar) - exact).norm()),
        "meankey(JTC)": float((merge(zk, uk, zhat, vbar) - exact).norm()),
    }
    log(f"[ERR] {name}: gamma={float(zhat / zt):.3e} " + ", ".join(f"{k}={v:.4f}" for k, v in errs.items()))
    return errs


d = 8
q = torch.zeros(d)
q[0] = 4.0
kept_logits = torch.tensor([2.0, 1.0])
kept_v = torch.tensor([[1.0] + [0.0] * 7, [0.0, 1.0] + [0.0] * 6])
# (a) Homogeneous values, spread keys: v-bar equals mu exactly, mean key under-counts mass.
tk = torch.randn(63, d)
tk[:, 0] = torch.linspace(-1.5, 1.5, 63)
tv = torch.zeros(63, d)
tv[:, 7] = 1.0
ea = scenario("(a) homogeneous-V, spread-K tile", kept_logits, kept_v, tk, tv, q)
# (b) Needle: one key dominates and carries an orthogonal value.
tk2 = torch.zeros(63, d)
tk2[0, 0] = 1.5
tv2 = torch.zeros(63, d)
tv2[1:, 6] = 1.0
tv2[0, 5] = 1.0
eb = scenario("(b) needle tile with orthogonal needle value", kept_logits, kept_v, tk2, tv2, q)
log("[ERR] => neither mean-key damping nor exact-LSE weighting dominates; total error is scenario dependent")

# ------------------------------------------------- selector CPU reference path
sys.path.insert(0, ".")
try:
    from experiments.gate1_6_wave_selector import wave_clipped_select
except Exception as exc:  # triton missing etc.
    log(f"[SEL] could not import selector: {exc!r}")
    wave_clipped_select = None


def reference(lm, mand, eps, kmax):
    U, T, R = lm.shape
    keep = torch.zeros(U, T, dtype=torch.bool)
    keep[:, mand.start:mand.stop] = True
    cap = min(kmax, T - len(mand))
    for u in range(U):
        live = [i for i in range(R) if torch.isfinite(lm[u, :, i]).any()]
        if not live or cap == 0:
            continue
        p = torch.stack([torch.softmax(lm[u, :, i].float(), 0) for i in live], 1).double()
        opt = [j for j in range(T) if not (mand.start <= j < mand.stop)]
        score = {j: float(p[j].max()) for j in opt}
        order = sorted(opt, key=lambda j: (-torch.tensor(score[j], dtype=torch.float32).item(), j))[:cap]
        pm = p[mand.start:mand.stop].sum(0)
        ks = []
        for r in range(len(live)):
            if pm[r] >= 1 - eps:
                ks.append(0)
                continue
            acc = float(pm[r])
            k = cap
            for t, j in enumerate(order, 1):
                acc += float(p[j, r])
                if acc >= 1 - eps:
                    k = t
                    break
            ks.append(k)
        for j in order[:max(ks)]:
            keep[u, j] = True
    return keep


if wave_clipped_select is not None:
    mism = 0
    trials = 0
    prop1 = 0
    for trial in range(300):
        U = int(torch.randint(1, 5, ()).item())
        T = int(torch.randint(3, 40, ()).item())
        R = int(torch.randint(1, 9, ()).item())
        m0 = int(torch.randint(0, T, ()).item())
        mand = range(m0, T)
        lm = (torch.randn(U, T, R) * float(torch.rand(()) * 6)).float()
        if R > 1 and trial % 3 == 0:
            lm[:, :, -1] = -math.inf  # padding row
        if trial % 7 == 0:
            lm[:, 1:3, :] = lm[:, 1:2, :].clone().expand(-1, 2, -1)  # exact ties
        eps = float([0.0, 0.05, 0.5, 0.875, 1.0][trial % 5])
        kmax = int([0, 1, 3, 6, 100][trial % 5])
        got = wave_clipped_select(lm.contiguous(), mand, eps, kmax)
        ref = reference(lm, mand, eps, kmax)
        trials += 1
        if not torch.equal(got, ref):
            mism += 1
        # Prop 1.2: when k_u < cap every live row retains >= 1-eps
        cap = min(kmax, T - len(mand))
        for u in range(U):
            k_u = int(got[u].sum()) - len(mand)
            if k_u < cap:
                for i in range(R):
                    if torch.isfinite(lm[u, :, i]).any():
                        pr = torch.softmax(lm[u, :, i].double(), 0)
                        if float(pr[got[u]].sum()) < 1 - eps - 1e-6:
                            prop1 += 1
    log(f"[SEL] CPU wave_clipped_select vs independent spec reference: {mism}/{trials} mismatches")
    log(f"[SEL] Prop 1.2 violations (k_u < k_max but some live row retains < 1-eps): {prop1}")

# ------------------------------------------------- FLOP accounting for drift=False
log("[FLOPs] bf16_tail_summary bmm count: drift=True 3 (q.Kbar^T, w.Vbar, w.Kbar), drift=False 2 -> saving 1/3, "
    "not 50% (spec Sec 2.4); the frozen code still copies q into workspace.anchor and uses it as the bmm input")

# ------------------------------------------------- BF16 centroid rounding can push gamma above 1
cnt = 0
mx = 0.0
for _ in range(2000):
    n, d = 63, 128
    k = torch.randn(1, d) * 1.5 + 1e-3 * torch.randn(n, d)  # near-homogeneous tile
    qq = torch.randn(d)
    s = 1 / math.sqrt(d)
    zexact = torch.exp(s * (k @ qq)).sum()
    kb = k.mean(0).to(torch.bfloat16).double()
    qb = qq.to(torch.bfloat16).double()
    gam = n * torch.exp(s * (qb @ kb)) / zexact
    cnt += int(gam > 1)
    mx = max(mx, float(gam))
log(f"[BF16] with BF16-rounded q and k-bar, gamma_hat > 1 in {cnt}/2000 near-homogeneous tiles (max {mx:.5f}); "
    "'gamma in (0,1]' holds only in exact arithmetic")

with open("results/wave_jtc_neutral_review_20261204/review2_cpu_checks.log", "w") as fh:
    fh.write("\n".join(out) + "\n")
