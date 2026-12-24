# Gate 2K theory: what is proven, what is not

**Takeaway.** Four short exact results survive: when fusing the commit pass with the next Step 0 saves attention time (C1), why
a confidence threshold rejects far more often than it accepts a wrong token (C2), what a larger per-head cap does to the
allocation (C4), and an exact formula for how the omitted attention mass changes between refreshes (C5). Two claims in the
handoff are wrong as worded and are corrected below: the range where noise raises entropy, and the reach of the threshold
result (it says nothing for LLaDA's threshold of 0.5, or for DiffusionGemma).

Every statement marked **Proven** was also attacked with random instances on the CPU (`experiments/gate2k_theory_checks.py`,
output in `theory_checks.json`). Statements marked **Measured** or **Predicted** are not proofs. Whether each result goes into
the paper is decided by the Phase 2 data, not here.

---

## C1. When does fusing two blocks save attention time?

**Idea.** A block of `b` query rows must read the whole key/value prefix from memory. If the block is small, the GPU mostly waits
for memory, so a second block can use the same read for free. If the block is large, the GPU is already busy computing, and a
second block costs as much as the first.

**Setup.** One KV head serves `G` query heads. The prefix has `L` keys of width `D`, stored in BF16 (2 bytes). `P` is the
compute rate and `W` the memory bandwidth that attention actually reaches; their ratio `I_r = P / W` (FLOP per byte) is the
ridge. A pass takes the larger of its compute time and its memory time (the roofline model).

**Proposition C1 (Proven, given the roofline model).** Per KV head an attention pass reads `4LD` bytes and does `4GbLD` FLOP, so
its intensity is

    I_attn = G b    (independent of L and D).

With `x = G b / I_r`, replacing two separate passes by one pass with `2b` rows over the same keys speeds attention up by

    S(x) = 2 max(1, x) / max(1, 2x)  =  2 for x <= 1/2,   1/x for 1/2 <= x <= 1,   1 for x >= 1.

*Proof.* Keys and values take `2 * 2 * L * D` bytes. Scores cost `2 G b L D` FLOP and the weighted sum of values costs the same.
The ratio is `G b`. A separate pass takes `max(4LD/W, 4GbLD/P) = (4LD/W) max(1, x)`; the fused pass reads the same bytes and does
twice the FLOP, so it takes `(4LD/W) max(1, 2x)`. Divide. ∎

**Corollary (Proven).** Fusion helps attention exactly when `b < I_r / G`. The block size alone does not decide it, as
`methodology.tex` now says; `G b` does. The three models have `G b` = 128 (SDAR, LLaDA) and 2048 (DiffusionGemma).

**The rest of the model has its own intensity (Proven, same argument).** Weights are read once per pass, whatever the number of
rows. A dense layer on `B` requests has `I_dense = B b`. A mixture-of-experts layer that sends each row to `k` experts and
touches `E_act` distinct experts has `I_MoE = B b k / E_act`. A pass can therefore be compute-bound in attention and
memory-bound in its feed-forward layers.

**Fuse or carry (Proven as an identity).** Write the commit pass as `T_c`, the fused pass as `T_f` and a separate sparse Step 0
as `T_s`. Fusion beats a separate Step 0 exactly when `T_f - T_c < T_s`: the extra cost of adding Step 0 to a commit pass that
must run anyway, against the full price of a separate sparse pass. That sparse pass still reads every weight of the model.

**Measured (Gate 2J, 1755 MHz, `T_f - T_c` against a held 95%-sparse step).**

| Setting | added by fusion | separate sparse Step 0 | ratio |
|---|---|---|---|
| SDAR 1x32K | 1.13 ms | 8.93 ms | 7.9x |
| SDAR 8x32K | 7.67 ms | 14.21 ms | 1.9x |
| LLaDA 4x128K | 3.74 ms | 11.25 ms | 3.0x |
| LLaDA 8x32K | 3.85 ms | 12.34 ms | 3.2x |

**Limits to state in the paper.**

- `I_r` is **one fitted number**, so the formula is not "parameter-free". Datasheet values give 283 FLOP/byte at 1755 MHz (4096
  BF16 FLOP per SM per cycle on 132 SMs, over 3.35 TB/s). What attention reaches must come from the sweep.
- The model assumes the kernel keeps the whole GPU busy. A native pass over few KV heads does not, so timing only the native
  kernel shows a false 2x gain from fusion at any block size. *Corrected 2026-12-24:* an earlier version of this note quoted
  1.95-2.00x for 32 or fewer KV heads in Gate 2J. That was this artifact. With the fastest kernel for each pass (what production
  uses), the same Gate 2J data give 1.69x for SDAR 8x32K and 1.70-1.90x for the smaller settings, all at `G b` = 128, where the
  fitted formula says 1.58x. The new sweep repeats the few-head cells with the fastest kernel for each pass.
- **The DiffusionGemma full-model claim is a prediction.** Only its five GLOBAL attention layers were ever timed fused. "Carry
  wins beyond 96K" follows from adding up a dense GLOBAL pass (13.7 ms at 98K, 18.2 ms at 131K, measured) and one avoided read of
  the MoE weights (about 13 ms from the datasheet, not measured). Write "we predict", or leave it out.

---

## C2. Why does a confidence threshold reject more often than it accepts a wrong token?

**Idea.** A token is accepted when its probability exceeds `tau`. A correct token can sit just above the threshold, so a tiny
disturbance can reject it. A wrong token always starts below probability 1/2, so with `tau = 0.9` it has a long way to climb.

**Setup.** Dense logits `z`, sparse logits `z + d`, probabilities `p` and `p'`. `theta = log(tau / (1 - tau))`, and
`logit(p) = log(p / (1 - p))`. `y1` is the dense top token. Size the disturbance by `r_y(d) = max_j |d_j - d_y|`, which ignores
shifts common to all logits, as the softmax does.

**Proposition C2 (Proven).**

1. For every token `y`, `|logit(p'_y) - logit(p_y)| <= r_y(d)`, and equality is attained.
2. *Wrong acceptance is far.* If the sparse pass accepts `y != y1`, then `r_y(d) >= theta - logit(p_y) >= theta`. In the maximum norm,
   `||d||_inf >= (theta + z_y1 - z_y) / 2 >= theta / 2`.
3. *False rejection can be arbitrarily near.* If the dense pass accepts `y1`, a disturbance with `r_y1(d)` just above
   `logit(p_y1) - theta` is enough to reject it, and this distance has no positive lower bound.

*Proof.* `-logit(p_y) = log sum_{j != y} exp(z_j - z_y)`. Changing each exponent by at most `r_y(d)` changes the log-sum by at most
`r_y(d)`, with equality when all competitors move together. That is (1). For (2), acceptance means `logit(p'_y) > theta`. Since
`p_y <= p_y1` and `p_y + p_y1 <= 1`, we have `p_y <= 1/2` and `logit(p_y) <= 0`; apply (1). For the norm form,
`logit(p'_y) <= (z_y + d_y) - (z_y1 + d_y1)`, so `d_y - d_y1 > theta + z_y1 - z_y`, and one of the two entries is at least half of
that. For (3), raise every competitor of `y1` by the stated amount. ∎

**Where it applies.**

| Model | Rule | `theta` | What (2) gives |
|---|---|---|---|
| SDAR | probability above 0.9 | 2.20 | a real barrier: `r >= 2.20`, or `||d||_inf >= 1.10` |
| LLaDA | probability above 0.5 | 0 | **nothing beyond a positive distance**; both errors can be near |
| DiffusionGemma | entropy budget, sampled tokens | none | **does not apply** |

SDAR and LLaDA also accept their most confident token when none passes the threshold. Those forced acceptances are outside the
proposition and must be counted separately. LLaDA is a useful test: if the barrier is what matters, wrong acceptances should be more
common there than on SDAR at the same disturbance.

**Noise lowers confidence (Proven, and stronger than the handoff version).** Let `m > 0` be the log-odds of the top token and `e` a
symmetric zero-mean disturbance of it. Then `E[sigma(m + e)] <= sigma(m)`. *Proof.* The derivative of
`sigma(m + s) + sigma(m - s)` in `s >= 0` is `sigma'(m + s) - sigma'(m - s) <= 0`, because `sigma'` is even and decreasing in
distance from 0. ∎ This holds for every top token above 1/2, not only above 0.73.

**Noise raises entropy only for confident tokens (correction).** For two tokens with log-odds `m`, the entropy has second
derivative `sigma'(m) (m tanh(m/2) - 1)`. It is convex only for `m > 1.543`, that is **top probability above 0.824**. The handoff's
"above 0.73" is wrong: at 0.75 the curvature is negative, and zero-mean noise *lowers* the entropy there.

**Sharper logits lower entropy (Proven).** For `p ∝ exp(beta z)`, `dH/dbeta = -beta Var_p(z) <= 0`.

**What this does not show.** The threshold acts on the log-odds, not on expected confidence, so the Jensen drop alone does not
create rejections: a symmetric disturbance also lifts tokens from just below the threshold. For a disturbance with small mean `mu`
and variance `s^2`, independent of the log-odds, the accepted share changes by

    mu f(theta) - (s^2 / 2) f'(theta) + higher order,

where `f` is the density of log-odds over masked positions. Whether variance costs steps therefore depends on the slope of `f`
at the threshold, which is a measurement. The replay reports `mu` and `s^2` separately for this reason.

**Kill rule.** If wrong acceptances on SDAR are not rare, if they do not grow as `theta` shrinks, or if the mean and variance
terms do not match the measured change, keep only the per-model curves.

---

## C4. What does a larger per-head cap do?

**Idea.** All heads share one budget. A larger cap lets greedy heads take more tiles, and those tiles come from the others.

**Setup.** Head `h` has non-increasing priorities `S_h(0) >= S_h(1) >= ...`. Candidates are the pairs `(h, r)` with `r < c`, ordered
by priority with ties to lower `r`, then lower `h` (the paper's order). The first `K` are selected, giving `k_h(c)` tiles. `lambda(c)` is
the largest unselected candidate priority. `M(c)` is the largest leftover priority `S_h(c)` among heads at the cap.

**Proposition C4 (Proven).** For `c < c'`, with the same `K` and the same priorities:

1. `lambda(c') >= lambda(c)`;
2. a head below its cap at `c` never gains tiles: `k_h(c') <= k_h(c)`;
3. the set of heads with zero tiles can only grow;
4. every head at its cap under `c'` was at its cap under `c`, and `M(c') <= M(c)`;
5. `max(lambda, M)`, the worst leftover priority over all heads, does **not** increase.

*Proof.* The candidates for `c` are a subset of those for `c'` in the same strict order. Selected pairs form an initial segment, so
adding candidates can only push old ones out: an old pair selected at `c'` was selected at `c`. That gives (2), and (3) for `c >= 1`,
because a head with no tile at `c` is below its cap. For (1), the first `K + 1` candidates of the larger set cannot have a smaller
last priority than those of the subset. For (4), if `k_h(c') = c'` and `k_h(c) < c`, then (2) gives `c' <= k_h(c) < c`, a contradiction;
so the capped set shrinks, and `S_h(c') <= S_h(c)`. For (5), `max(lambda, M)` is the optimum of the paper's minimax problem, and a
larger cap only enlarges its feasible set. ∎

**Read (5) carefully.** By our own objective, a larger cap is never worse. The theory therefore does **not** justify `cap = 2k`. A
case for it must come from a different quantity: the hardware balance (the paper's load-balance bound) or the true output error.

**When a larger cap raises the summed error (Proven, by accounting).** Suppose head `h`'s error is `C_h R^gamma_h` at leftover `R`. Moving to
the larger cap raises the leftover of donors (`D`) from `R` to `R+` and lowers that of receivers (`A`) from `R` to `R-`. The sum
rises exactly when

    sum_{D} C_h (R+^gamma_h - R^gamma_h)  >  sum_{A} C_h (R^gamma_h - R-^gamma_h).

A head with `gamma < 1` and a large leftover is on the flat part of its curve and gains little from extra tiles, which makes the
condition easier to meet. In random instances the sum went up in 670 cases and down in 2,390, so **neither direction is guaranteed**.
The values 0.69 and 1.00 for `gamma` are earlier fits on SDAR, not consequences of the theory.

**Kill rule.** Keep C4 only if the measured mean head error, or the worst retrieval-head error, gets worse above `2k`.

---

## C5. How does the omitted mass drift between refreshes?

**Idea.** What matters is not how far the query moved, but whether it moved toward the dropped keys more than toward the kept ones.

**Setup.** For one row, `D` is the set of dropped keys and `A` the set of attended keys, both fixed since the refresh at `t0`.
`z_j` is the scaled score of key `j` and `dz_j` its change from `t0` to `t`. `R` is the omitted mass and `w = log(R / (1 - R))`.

**Proposition C5 (Proven).**

    w(t) - w(t0) = log E_{pD}[exp(dz_j)] - log E_{pA}[exp(dz_j)],

where `pD` and `pA` are the attention weights at `t0`, renormalized within `D` and within `A`.

*Proof.* The normalizer cancels in `R / (1 - R)`, so `w = LSE_D(z) - LSE_A(z)`, where `LSE` is log-sum-exp. Next,
`LSE_D(z + dz) - LSE_D(z) = log sum_D exp(z_j + dz_j) / sum_D exp(z_j) = log E_{pD}[exp(dz_j)]`, and likewise for `A`. Subtract. ∎

**The mean key cancels (Proven).** Adding a constant to every `dz_j` changes both terms equally. With fixed keys and scale `s`,
`dz_j = s (q - q0) . k_j`, so `k_j` may be replaced by `k_j - k_mean`.

**The proxy (Proven only under an assumption).** For a uniformly random key whose coordinates are uncorrelated, with standard deviations
`sigma_K`, the standard deviation of `dz_j` is

    dz_std = s ||(q - q0) * sigma_K||_2    (s = 1 / sqrt(d) for SDAR and LLaDA).

**Limits.**

- **The proxy does not bound or predict the drift.** It measures the spread of `dz` and has no sign. If dropped and kept keys
  move alike, the drift is zero however large the proxy is (`theory_checks.json` has a case with spread 4.8 and drift 0).
- The identity allows keys to change; the formula for the proxy does not. The current block's own keys change at every step, and
  they are always attended. Measured `dz` must include that change.
- For small changes, the drift is about `E_pD[dz] - E_pA[dz] + (Var_pD[dz] - Var_pA[dz]) / 2`.

**Kill rule.** Keep C5 as a predictor only if the correlation is tight on all three models. The identity itself stays true either way,
but an identity that predicts nothing does not belong in the paper.

---

## Corrected wording for the paper (for Gate 4C; the paper was not edited)

**Appendix A.1, the sentence about `R_i / (1 - R_i)`.** It says the factor is "unbounded as `R_i -> 1`". The factor is, but the
error is not, because the other factor shrinks at the same rate. Replace the sentence with:

> The factor $R_i/(1-R_i)$ does not mean that the error diverges as $R_i\to1$: since
> $o_i-\bar v_{D,i}=(1-R_i)(\hat o_i-\bar v_{D,i})$, the factor $1-R_i$ cancels, and the error never exceeds $2V_{\max}R_i$.

*Check.* `o_i = (1 - R_i) ô_i + R_i v̄_D`, so `o_i - v̄_D = (1 - R_i)(ô_i - v̄_D)`. In 1,513 random cases with `R_i > 0.999`, the
error stayed below `2 V_max`.

**Corollary 3.2.** The statement ends in the weaker `2 V_max lambda*`. Keep the tight form:

> If the estimated masses are exact, its output error at the refresh is at most $2V_{\max}\lambda^*\sqrt{R_{h,i,0}}$. The bound covers
> heads below their cap; a head at its cap can end with a larger leftover, up to $M\sqrt{R_{h,i,0}}$.

*Check.* `R_{h,i,k} <= lambda* sqrt(R_{h,i,0})` for uncapped heads is already Eq. (threshold); multiply by `2 V_max`. For a capped head,
`S_h(c_h) <= M` gives the second sentence. Both need `R_{h,i,0} >= epsilon`.
