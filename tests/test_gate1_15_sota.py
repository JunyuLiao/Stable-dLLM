"""Gate 1.15 faithful SOTA re-implementations: schedules, scoring / tie-breaking vs independent references, physical
skip accounting (dense calls = 0 %), non-degeneracy (RISA != MAGE, Step-dLLM k_min = 1 + dense anchor, BLASST
dynamic threshold) and exact FlashBlock LSE merges. Runs on CPU and, when available, CUDA."""
import math

import pytest
import torch

from experiments import gate1_15_sota as S

DEVICES = ["cpu", pytest.param("cuda", marks=[pytest.mark.cuda, pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable")])]


def rnd(*shape, device, seed=0, dtype=torch.bfloat16):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(*shape, generator=g).to(device=device, dtype=dtype)


def toy(device, H=4, KV=2, R=32, L=700, D=16, seed=0):
    q = rnd(H, R, D, device=device, seed=seed)
    k = rnd(KV, L, D, device=device, seed=seed + 1)
    v = rnd(KV, L, D, device=device, seed=seed + 2)
    return q, k, v


def ref_attention(q, k, v, scale, mask=None):
    """float64 reference; ``mask`` bool [H, R, L]."""
    H, R, D = q.shape
    G = H // k.shape[0]
    kk = k.double().repeat_interleave(G, 0)
    vv = v.double().repeat_interleave(G, 0)
    s = q.double() @ kk.transpose(1, 2) * scale
    if mask is not None:
        s = s.masked_fill(~mask, float("-inf"))
    return torch.softmax(s, -1) @ vv, torch.logsumexp(s, -1)


def ctx(q, k, v, *, layer=0, call=1, start=None, budget=2, changed=32, gen_start=None, prompt_len=None, scale=None):
    start = k.shape[1] - q.shape[1] if start is None else start
    return S.Ctx(layer=layer, call=call, start=start, q=q, k=k, v=v, scale=scale or 1 / math.sqrt(q.shape[-1]),
                 budget_tiles=budget, changed=changed, gen_start=start if gen_start is None else gen_start,
                 prompt_len=prompt_len)


def row_mask(read, R, qblock):
    return S.expand_rows(read, R, qblock if read.shape[1] > 1 else R)


# ----------------------------------------------------------------------------------------------- exact consumer
@pytest.mark.parametrize("device", DEVICES)
def test_exact_attention_dense_and_masked(device):
    q, k, v = toy(device)
    sc = 1 / 4
    out, lse, _ = S.exact_attention(q, k, v, sc)
    ro, rl = ref_attention(q, k, v, sc)
    assert (out.double() - ro).abs().max() < 1e-4 and (lse.double() - rl).abs().max() < 1e-4
    keep = torch.rand(4, 1, 700, generator=torch.Generator().manual_seed(3)).to(device) < .3
    keep[..., -32:] = True
    out, lse, _ = S.exact_attention(q, k, v, sc, keep=keep, qblock=32)
    ro, rl = ref_attention(q, k, v, sc, keep.expand(4, 32, 700))
    assert (out.double() - ro).abs().max() < 1e-4 and (lse.double() - rl).abs().max() < 1e-4


@pytest.mark.parametrize("device", DEVICES)
def test_merge_lse_partition_is_exact(device):
    q, k, v = toy(device)
    part = torch.zeros(4, 1, 700, dtype=torch.bool, device=device)
    part[..., ::3] = True
    a = S.exact_attention(q, k, v, .25, keep=part, qblock=32)
    b = S.exact_attention(q, k, v, .25, keep=~part, qblock=32)
    out, lse = S.merge_lse(a[0], a[1], b[0], b[1])
    ro, rl = ref_attention(q, k, v, .25)
    assert (out.double() - ro).abs().max() < 1e-4 and (lse.double() - rl).abs().max() < 1e-4


def test_stable_topk_tie_break_lower_index_first():
    x = torch.tensor([[1., 3., 3., 0., 3.]])
    assert S.stable_topk_mask(x, 2).tolist() == [[False, True, True, False, False]]
    assert S.stable_topk_mask(x, torch.tensor([3])).tolist() == [[False, True, True, False, True]]


# ----------------------------------------------------------------------------------------------- FlashBlock
@pytest.mark.parametrize("device", DEVICES)
def test_flashblock_reuse_exact_on_static_q(device):
    q, k, v = toy(device)
    fb = S.FlashBlock(tau=2)
    fb.new_canvas(668, 700)
    ro, _ = ref_attention(q, k, v, .25)
    first = fb.call(ctx(q, k, v, call=1, scale=.25))
    again = fb.call(ctx(q, k, v, call=2, changed=1, scale=.25))
    assert first[2] == "dense_first" and again[2] == "reuse"
    for o in (first[0], again[0]):
        assert (o.double() - ro).abs().max() < 1e-4
    assert again[4][..., :668].sum() == 0 and bool(again[4][..., 668:].all())
    assert fb.call(ctx(q, k, v, call=3, changed=2, scale=.25))[2] == "recompute"     # M >= tau


@pytest.mark.parametrize("device", DEVICES)
def test_flashblock_sparsed_residual_merge_exact_on_static_q(device):
    q, k, v = toy(device, L=1500)
    m = S.FlashBlockSparseD(rho=.1, block=128)
    m.new_canvas(1468, 1500)
    first = m.call(ctx(q, k, v, call=1, scale=.25))
    second = m.call(ctx(q, k, v, call=2, scale=.25))
    ro, _ = ref_attention(q, k, v, .25)
    assert first[2] == "dense_select" and second[2] == "sparse_merge"
    assert (second[0].double() - ro).abs().max() < 1e-4
    assert 0 < second[4][..., :1468].float().mean() < .5


# ----------------------------------------------------------------------------------------------- SparseD
def official_create_attention_block_mask(attn_weights, block_size, keep_ratio):
    """Verbatim logic of SparseD ``SparseD_utils.create_attention_block_mask`` (github.com/INV-WZQ/SparseD)."""
    F = torch.nn.functional
    bsz, num_heads, q_len, kv_len = attn_weights.shape
    nq, nkv = (q_len + block_size - 1) // block_size, (kv_len + block_size - 1) // block_size
    padded = F.pad(attn_weights, (0, (nkv * block_size - kv_len) % block_size, 0, (nq * block_size - q_len) % block_size))
    blocks = padded.unfold(2, block_size, block_size).unfold(3, block_size, block_size)
    importance = blocks.abs().mean(dim=(-1, -2))
    keep_per_q = max(1, int(nkv * keep_ratio) + 1)
    _, idx = torch.topk(importance, k=keep_per_q, dim=-1)
    mask = torch.zeros_like(importance, dtype=torch.bool)
    return mask.scatter_(-1, idx, True)


def official_sparsed(q, k, scale, block, rho, prompt_len):
    """Official two-stage isolated selection (modeling_llada.py L747-769) with the logit scale as a parameter."""
    H = q.shape[0]
    kk = k.float().repeat_interleave(H // k.shape[0], 0)[None]
    qq = q.float()[None]
    last = -(-prompt_len // block)
    w = torch.softmax(qq @ kk.transpose(-1, -2) * scale, -1)
    fine = official_create_attention_block_mask(w, block, rho)[0, :, 0, :]
    fine[:, last:] = False
    w2 = torch.softmax(qq @ kk[..., last * block:, :].transpose(-1, -2) * scale, -1)
    fine[:, last:] |= official_create_attention_block_mask(w2, block, rho)[0, :, 0, :]
    return fine                                                                     # [H, nkv]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rho", [.05, .3])
def test_sparse_d_selection_matches_official(device, rho):
    q, k, v = toy(device, L=1500, D=32, seed=5)
    m = S.SparseD(rho=rho, block=128)
    c = ctx(q, k, v, gen_start=1100, prompt_len=1100)
    got = m.select(c)[:, 0]                                                         # [H, L]
    ref = official_sparsed(q, k, c.scale, 128, rho, 1100)
    ref_rows = ref.repeat_interleave(128, -1)[:, :1500]
    ref_rows[:, c.start:] = True
    assert torch.equal(got.cpu(), ref_rows.cpu())


@pytest.mark.parametrize("device", DEVICES)
def test_sparse_d_schedule_dense_first_then_reuse(device):
    q, k, v = toy(device, L=1500)
    m = S.SparseD(rho=.1)
    m.new_canvas(1468, 1500)
    r1 = m.call(ctx(q, k, v, call=1))
    r2 = m.call(ctx(q, k, v, call=2))
    r3 = m.call(ctx(rnd(4, 32, 16, device=device, seed=9), k, v, call=3))
    assert r1[2] == "dense_select" and r1[4] is None
    assert r2[2] == r3[2] == "sparse" and torch.equal(r2[4], r3[4])
    m.new_canvas(1468, 1500)
    assert m.call(ctx(q, k, v, call=1))[2] == "dense_select"


# ----------------------------------------------------------------------------------------------- MAGE
@pytest.mark.parametrize("device", DEVICES)
def test_mage_matches_reference_and_schedule(device):
    q, k, v = toy(device, L=900, seed=2)
    m = S.Mage(k_tokens=100)
    m.new_canvas(868, 900)
    c = ctx(q, k, v)
    got = m.select(c)
    # reference: per KV head, prefix-only softmax averaged over the G mapped heads x B rows (MAGE Eq. 5)
    for g in range(2):
        s = q[2 * g:2 * g + 2].double() @ k[g, :868].double().T * c.scale
        imp = torch.softmax(s, -1).mean((0, 1))
        top = set(torch.topk(imp, 100).indices.tolist())
        assert set(got[g, :868].nonzero().flatten().tolist()) == top
        assert bool(got[g, 868:].all())
    r1, r2 = m.call(c), m.call(ctx(q, k, v, call=2))
    assert r1[2] == "dense_select" and r1[4] is None and r2[2] == "sparse"
    assert int(r2[4][0, 0, :868].sum()) == 100


# ----------------------------------------------------------------------------------------------- Step-dLLM
def ref_step_counts(sal, rho, k_min):
    """Independent Eq. 4: brute-force global top-K over (head, key block) per query block, then max with k_min."""
    H, nkb = sal.shape
    K = H * math.floor((1 - rho) * nkb)
    items = sorted(((float(sal[h, j]), -h, -j) for h in range(H) for j in range(nkb)), reverse=True)[:K]
    c = [0] * H
    for _, h, _ in items:
        c[-h] += 1
    return [max(x, k_min) for x in c]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rho", [.5, .99])
def test_step_dllm_budget_kmin_and_anchor(device, rho):
    q, k, v = toy(device, L=1000, seed=4)
    m = S.StepDLLM(rho=rho, delta=3, block=16, k_min=1)
    m.new_canvas(968, 1000)
    c = ctx(q, k, v)
    mask = m.anchor(c)                                                              # [H, P=2, L]
    nkb = -(-968 // 16)
    for p in range(2):
        s = q[:, 16 * p:16 * p + 16].float()
        kk = k.float().repeat_interleave(2, 0)[:, :968]
        sal = torch.nn.functional.pad((s @ kk.transpose(1, 2)) * c.scale, (0, nkb * 16 - 968),
                                      value=float("-inf")).view(4, 16, nkb, 16).amax((1, 3))
        counts = ref_step_counts(sal.cpu(), rho, 1)
        for h in range(4):
            sel = mask[h, p, :968]
            nsel = len({i // 16 for i in sel.nonzero().flatten().tolist()})
            assert nsel == counts[h] and nsel >= 1                                  # k_min = 1 floor
            top = torch.argsort(sal[h], descending=True, stable=True)[:counts[h]].tolist()
            assert {i // 16 for i in sel.nonzero().flatten().tolist()} == set(top)
        assert bool(mask[:, p, 968:].all())
    kinds = [m.call(ctx(q, k, v, call=i))[2] for i in range(1, 8)]
    assert kinds == ["dense_anchor", "sparse", "sparse", "dense_anchor", "sparse", "sparse", "dense_anchor"]


# ----------------------------------------------------------------------------------------------- BLASST
def ref_blasst(bm, log_lambda, unit_rows):
    """Algorithm 1 as a literal loop: running max includes the current block; a tile is skipped for a unit only if
    every row of the unit satisfies the skip predicate (VOTE + ATOMIC)."""
    H, R, J = bm.shape
    P = -(-R // unit_rows)
    out = torch.zeros(H, P, J, dtype=torch.bool)
    for h in range(H):
        for p in range(P):
            rows = range(p * unit_rows, min(R, (p + 1) * unit_rows))
            m = {r: float("-inf") for r in rows}
            for j in range(J):
                flags = []
                for r in rows:
                    local = float(bm[h, r, j])
                    m[r] = max(m[r], local)
                    flags.append(local - m[r] < log_lambda)
                out[h, p, j] = all(flags)
    return out


@pytest.mark.parametrize("device", DEVICES)
def test_blasst_skip_matches_algorithm1_and_threshold_is_dynamic(device):
    q, k, v = toy(device, L=1000, seed=6)
    c = ctx(q, k, v)
    bm = S.blasst_block_max(c)
    for lam in (.5, .05, .005):
        got = S.blasst_skip(bm, math.log(lam), unit_rows=16)
        assert torch.equal(got.cpu(), ref_blasst(bm.cpu(), math.log(lam), 16))
    sk = [float(S.blasst_skip(bm, math.log(cc / 1000), 128).float().mean()) for cc in (1, 10, 100, 1000)]
    assert sk == sorted(sk) and sk[0] < sk[-1]                                      # monotone in c
    m = S.Blasst(c=100.)
    small = m.call(ctx(q, k[:, :500], v[:, :500], start=468))
    big = m.call(c)
    assert small[3] is None and big[3] is None                                      # QK^T for every tile
    # lambda = c / L: the same c gives a different (dynamic) per-call threshold
    assert math.log(100 / 500) != math.log(100 / 1000)
    out_ref, _ = ref_attention(q, k, v, c.scale, row_mask(big[4], 32, 128))
    assert (big[0].double() - out_ref).abs().max() < 1e-4


def test_blasst_calibration_fit_recovers_exponential():
    alpha, beta = 3e-3, 9.
    pts = [(alpha * math.exp(beta * s), s) for s in (.1, .3, .5, .7, .9)] + [(1e9, 1.)]
    a, b, n = S.blasst_fit(pts)
    assert n == 5 and abs(a / alpha - 1) < 1e-9 and abs(b - beta) < 1e-9


@pytest.mark.parametrize("device", DEVICES)
def test_blasst_calibration_call_is_dense(device):
    q, k, v = toy(device, L=1000)
    m = S.Blasst(calibrate=True, grid=[1, 10, 100])
    r = m.call(ctx(q, k, v))
    assert r[2] == "dense_calibration" and r[4] is None and m.cal_total > 0
    assert m.cal_skipped[0] <= m.cal_skipped[1] <= m.cal_skipped[2]


# ----------------------------------------------------------------------------------------------- RISA vs MAGE
def run_blocks(method, device, *, prompt=600, blocks=12, calls=3, R=32, D=16, H=4, KV=2, seed=0, budget=2):
    """Drive a method over a synthetic block-diffusion trajectory; returns per-(canvas, call) read masks of layer 0."""
    L_total = prompt + blocks * R
    kfull = rnd(KV, L_total, D, device=device, seed=seed + 1)
    vfull = rnd(KV, L_total, D, device=device, seed=seed + 2)
    method.new_request(prompt_len=prompt)
    reads = []
    for b in range(blocks):
        start, end = prompt + b * R, prompt + (b + 1) * R
        method.new_canvas(start, end)
        for c in range(1, calls + 1):
            q = rnd(H, R, D, device=device, seed=seed + 100 * b + c)
            r = method.call(ctx(q, kfull[:, :end], vfull[:, :end], call=c, start=start, budget=budget,
                                gen_start=prompt, prompt_len=prompt))
            reads.append((b, c, r[2], r[4]))
    return reads


@pytest.mark.parametrize("device", DEVICES)
def test_risa_hot_cold_tiers_grace_and_recovery(device):
    risa = S.Risa(rho=.5, block=32, cap_pages=None, cold_pages=None, dense_below=512)
    reads = run_blocks(risa, device, blocks=14)
    st = risa.layers[0]
    admitted_blocks = len(risa.blocks) - risa.grace + 1                             # 13 committed, G = 8 -> 6
    assert admitted_blocks == 6 and st.seen_blocks == 6
    for g in range(2):
        hot_gen = st.hot[g][st.hot[g] >= 600]
        cold = st.cold[g]
        assert hot_gen.numel() + cold.numel() == 6 * 32                             # every aged token stored once
        assert len(set(hot_gen.tolist()) & set(cold.tolist())) == 0
        per_block = torch.bincount((hot_gen - 600) // 32, minlength=6)
        assert per_block[0] == 8                                                    # first admission: top 8 of 32
        assert bool(((per_block >= 2) & (per_block <= 24)).all())
    kinds = [k for _, _, k, _ in reads]
    assert kinds[:3] == ["seed", "plan", "plan"]
    # COLD recovery: some plan reads hit COLD rows; the plan keeps fewer HOT pages than the seed (protected + top-k)
    last_seed = [r for b, c, k, r in reads if b == 13 and c == 1][0][0, 0]
    last_plan = [r for b, c, k, r in reads if b == 13 and c == 2][0][0, 0]
    cold0 = st.cold[0]
    assert bool(last_plan[cold0].any())
    assert int(last_plan[:600].sum()) < int(last_seed[:600].sum())
    # grace: the seed reads all 8 most recent blocks, the plan the 7 more recent ones
    start = 600 + 13 * 32
    assert bool(last_seed[start - 8 * 32:start].all()) and bool(last_plan[start - 7 * 32:start].all())


@pytest.mark.parametrize("device", DEVICES)
def test_risa_differs_from_mage_on_long_trajectory(device):
    risa = S.Risa(rho=.5, block=32, cap_pages=None, cold_pages=None)
    mage = S.Mage()
    r_reads = run_blocks(risa, device, blocks=12)
    m_reads = run_blocks(mage, device, blocks=12)
    differ = 0
    for (b, c, _, rr), (_, _, _, mr) in zip(r_reads, m_reads):
        if c > 1 and b >= 8:
            differ += int(not torch.equal(rr[:, 0].cpu(), mr[:, 0].cpu()))
    assert differ == 2 * 4                                                          # every plan call of blocks 8..11


def ref_admission_count(pi, history, n=32):
    """Independent App. B allocator: quantile threshold over the previous min(n, 24) blocks, clamp [2, 24]."""
    if not history:
        return 8
    flat = torch.cat(history[-24:])
    thr = torch.quantile(flat, 1 - 8 / 32)
    return min(max(int((pi > thr).sum()), 2), 24)


def test_risa_admission_allocator_matches_reference():
    risa = S.Risa(rho=.5, block=32)
    risa.new_request(prompt_len=0)
    st = S._RisaLayer(1, "cpu")
    st.hot = [torch.empty(0, dtype=torch.long)]
    c = ctx(torch.zeros(2, 32, 4), torch.zeros(1, 2000, 4), torch.zeros(1, 2000, 4))
    gen = torch.Generator().manual_seed(1)
    history = []
    for b in range(30):
        w = torch.rand(1, 32, generator=gen) * (1 + b % 5) ** 2
        st.w[b * 32] = w
        before = st.hot[0].numel()
        risa._admit(st, c, b * 32)
        pi = torch.log1p(w[0])
        assert st.hot[0].numel() - before == ref_admission_count(pi, history)
        history.append(pi)


# ----------------------------------------------------------------------------------------------- DUET / LoSA
@pytest.mark.parametrize("device", DEVICES)
def test_duet_shared_prefix_set(device):
    q, k, v = toy(device, L=1000, seed=8)
    m = S.Duet(l_q=1, budget_tokens=200)
    m.new_canvas(968, 1000)
    c = ctx(q, k, v, layer=2)
    sel = m.select(c)
    assert int(sel[:968].sum()) == 200 and bool(sel[968:].all())
    # reference: r_j = max_{i,h} <q, k_j> (unscaled), per-row top-m union, fill/trim by r_j
    kk = k.float().repeat_interleave(2, 0)[:, :968]
    a = (q.float() @ kk.transpose(1, 2)).reshape(-1, 968)
    r = a.amax(0)
    mm = max(1, math.ceil(200 / (32 * 4)))
    cand = set(torch.topk(a, mm, -1).indices.flatten().tolist())
    if len(cand) < 200:
        rest = [j for j in torch.argsort(r, descending=True, stable=True).tolist() if j not in cand]
        cand |= set(rest[:200 - len(cand)])
    else:
        cand = set(sorted(cand, key=lambda j: -float(r[j]))[:200])
    assert set(sel[:968].nonzero().flatten().tolist()) == cand
    assert m.call(ctx(q, k, v, layer=0, call=2))[2] == "dense_layer"               # layers <= l_Q dense


@pytest.mark.parametrize("device", DEVICES)
def test_losa_dense_first_then_active_rows(device):
    q, k, v = toy(device, L=1000, seed=9)
    m = S.Losa(n_active=5, budget_tokens=128)
    m.new_canvas(968, 1000)
    r1 = m.call(ctx(q, k, v, call=1))
    ro, _ = ref_attention(q, k, v, 1 / 4)
    assert r1[2] == "dense_first" and (r1[0].double() - ro).abs().max() < 1e-4
    q2 = q.clone()
    q2[:, 3] += 1.
    q2[:, 7] -= 1.
    r2 = m.call(ctx(q2, k, v, call=2))
    reads = r2[4]                                                                   # [H, R, L]
    active = reads[0, :, :968].any(-1)
    assert int(active.sum()) == 5 and bool(active[3]) and bool(active[7])
    assert int(reads[0, 3, :968].sum()) == 128                                      # QUEST: 8 pages x 16 rows
    # stable rows: cached prefix state merged with the fresh block part
    st_rows = (~active).nonzero().flatten()
    o_p, l_p, _ = S.exact_attention(q, k, v, 1 / 4, keep=S.canvas_rows(ctx(q, k, v), (4, 1)).logical_not())
    o_b, l_b, _ = S.exact_attention(q2, k, v, 1 / 4, keep=S.canvas_rows(ctx(q, k, v), (4, 1)))
    expect, _ = S.merge_lse(o_p, l_p, o_b, l_b)
    assert (r2[0][:, st_rows] - expect[:, st_rows]).abs().max() < 1e-5


# ----------------------------------------------------------------------------------------------- accounting / route
@pytest.mark.parametrize("device", DEVICES)
def test_stats_dense_calls_count_zero_skip(device):
    st = S.Stats(device)
    st.add("dense_select", 4, 1, 640, 576)
    read = torch.zeros(4, 1, 640, dtype=torch.bool, device=device)
    read[..., 576:] = True
    read[..., :64] = True
    st.add("sparse", 4, 1, 640, 576, read, read)
    s = st.summary()
    assert s["dense_layer_calls"] == 1 and s["eligible_tiles"] == 2 * 4 * 10
    assert s["touched_tiles"] == 4 * 10 + 4 * 2
    assert abs(s["skip_tiles"] - (1 - 48 / 80)) < 1e-12
    assert abs(s["optional_skip_tiles"] - (1 - (36 + 4) / 72)) < 1e-12
    st.add("dynamic", 4, 1, 640, 576, None, read)                                   # BLASST: K always read
    s = st.summary()
    assert s["touched_tiles"] == 48 + 40 and s["pv_tiles"] == 48 + 8


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", list(S.ARMS))
def test_route_runs_every_arm_finite(device, name):
    from experiments.gate1_bvsa_selectors import prefix_budget
    m = S.build(name, model="llada", skip=.9, block=32, steps_nominal=32, blasst_c=50.)
    route = S.SotaRoute(m, budget_fn=lambda t, mand: prefix_budget(t, mand, .9), scale=1 / 4)
    prompt = 700
    kfull = rnd(2, prompt + 10 * 32, 16, device=device, seed=1)
    vfull = rnd(2, prompt + 10 * 32, 16, device=device, seed=2)
    route.new_request(prompt_len=prompt)
    for b in range(10):
        start, end = prompt + 32 * b, prompt + 32 * (b + 1)
        route.new_canvas(start, end)
        for c in range(1, 4):
            route.begin_call(c)
            for layer in range(3):
                q = rnd(4, 32, 16, device=device, seed=1000 * b + 10 * c + layer)
                out = route(layer, q, kfull[:, :end], vfull[:, :end])
                assert out.shape == q.shape and out.dtype == q.dtype
    s = route.summary()
    assert s["nonfinite_layer_calls"] == 0 and s["layer_calls"] == 90
    assert 0 <= s["skip_tiles"] < 1
    if name in ("allkept_exact",):
        assert s["skip_tiles"] == 0 and s["dense_layer_calls"] == 90
    if name in ("sparse_d", "mage", "flashblock_sparsed"):
        assert s["events"]["dense_select"] == 30 and s["skip_tiles"] > 0
    if name == "step_dllm":
        assert s["events"]["dense_anchor"] == 30                                    # Delta = 6 > 3 calls / canvas
    if name == "blasst":
        assert s["skip_tiles"] == 0 and s["skip_pv_tiles"] >= 0 and s["skip_k_rows"] == 0   # QK^T always


@pytest.mark.parametrize("device", DEVICES)
def test_route_unit_mapping_for_sub_blocks(device):
    read = torch.zeros(2, 16, 300, dtype=torch.bool, device=device)               # Step-dLLM b = 16, R = 256
    read[:, 3, 10] = True
    read[:, 12, 20] = True
    u = S.to_units(read, 256, 16)
    assert u.shape == (2, 2, 300) and bool(u[:, 0, 10].all()) and bool(u[:, 1, 20].all())
    assert not bool(u[:, 0, 20].any()) and not bool(u[:, 1, 10].any())
