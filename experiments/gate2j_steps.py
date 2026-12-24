"""Gate 2J (D-094) model-level decode steps for SDAR-8B-Chat-b32 (36 layers) and LLaDA2.2-mini (20 layers).

One builder makes the three passes that a block-diffusion decoder needs, with each optimization as a switch so that it can
be timed alone:

* ``dense``  : 32 rows, LM head (one denoising step; the attention closure decides dense / held / refresh);
* ``commit`` : 32 rows, no LM head (the clean block is written to the cache);
* ``fused``  : 64 rows ``[Commit(c) || Step 0(c+1)]``, LM head on the last 32 rows.

Switches. ``prune``: in the last layer the Commit rows only need their K and V, so their query, attention, output
projection and MLP / MoE are skipped (nothing reads them). ``store``: one kernel writes K, V and, for the Commit rows,
the FP8 key copy. ``native``: attention closures take and return the model layout ``[B, rows, heads, D]``, so no
transposed copies are made. ``prune``, ``store`` and ``native`` are general, so the same switches build the optimized
separate Commit and dense steps used for the baselines.
"""
from __future__ import annotations

import torch

from experiments import gate2j_kernels as kj

BLOCK, D = 32, 128
SHAPE = {"sdar": dict(NH=32, NKV=8, L=36), "llada": dict(NH=16, NKV=4, L=20)}


def legacy(fn):
    """Adapter: a ``[U, R, D] -> [R, U, D]`` closure of the earlier gates used in the native layout."""
    def run(l, q, k, v):
        b, r, nh, d = q.shape
        o = fn(l, q.permute(0, 2, 1, 3).reshape(b * nh, r, d), k, v)
        return o.reshape(r, b, nh, d).transpose(0, 1)
    return run


def make_step(model, eng, batch, length_total, K, V, attn, *, kind="dense", attn_last=None, prune=False, store=False,
              f8=None, native=True, routes=None, ids=None, layers=None):
    """Returns ``(step, ids)``. New tokens occupy ``[length_total - rows, length_total)``. ``attn(l, q, K_l, V_l)``;
    ``attn_last`` serves the 32 Step 0 rows of the pruned last fused layer. ``layers`` limits the depth (tests)."""
    rows = 2 * BLOCK if kind == "fused" else BLOCK
    start = length_total - rows
    s = SHAPE[model]
    L = layers or s["L"]
    if ids is None:
        ids = torch.zeros((batch, rows), dtype=torch.long, device="cuda")
    commit_rows = BLOCK if kind in ("commit", "fused") else 0
    attn = attn if native or attn is None else legacy(attn)
    attn_last = attn_last if native or attn_last is None else legacy(attn_last)

    def write(l, k, v):
        if store:
            kj.kv_store(k, v, K[l], V[l], start, f8[l] if f8 is not None else None, commit_rows if f8 is not None else 0)
        else:
            K[l].view(batch, s["NKV"], K[l].shape[1], D)[:, :, start:length_total].copy_(k.transpose(1, 2))
            V[l].view(batch, s["NKV"], V[l].shape[1], D)[:, :, start:length_total].copy_(v.transpose(1, 2))
    return (_sdar if model == "sdar" else _llada)(eng, batch, rows, start, L, attn, attn_last, kind, prune, write,
                                                  K, V, ids, routes), ids


def _sdar(b, batch, rows, start, L, attn, attn_last, kind, prune, write, K, V, ids, routes):
    NH, NKV = 32, 8
    cos, sin = b.cos_sin(start, rows)
    cos, sin = cos[:, :, None], sin[:, :, None]
    rot = b.source.rotate_half
    layers = b.layers[:L]

    def step():
        h = b.core.embed_tokens(ids)
        for l, layer in enumerate(layers):
            a = layer.self_attn
            last = prune and kind != "dense" and l == L - 1
            r = layer.input_layernorm(h)
            k = a.k_norm(a.k_proj(r).view(batch, rows, NKV, D))
            v = a.v_proj(r).view(batch, rows, NKV, D)
            k = (k * cos) + (rot(k) * sin)
            if last and kind == "commit":
                write(l, k, v)
                return k
            c, s, n = cos, sin, rows
            if last:                                                       # fused: only the Step 0 rows go on
                r, h, c, s, n = r[:, BLOCK:], h[:, BLOCK:], cos[:, BLOCK:], sin[:, BLOCK:], BLOCK
            q = a.q_norm(a.q_proj(r).view(batch, n, NH, D))
            q = (q * c) + (rot(q) * s)
            write(l, k, v)
            o = (attn_last if last else attn)(l, q, K[l], V[l])
            h = h + a.o_proj(o.reshape(batch, n, NH * D))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        if kind == "commit":
            return h
        return b.model.lm_head(b.core.norm(h if h.shape[1] == BLOCK else h[:, BLOCK:]))
    return step


def ffn(eng, l, h, route=None):
    """LLaDA MoE. With a recorded ``route`` the router still runs (its cost is real) but the experts use the recorded
    assignment, so every arm loads exactly the same experts."""
    if l == 0 or route is None:
        return eng.ffn(l, h)
    import torch.nn.functional as F
    p = eng.L[l]
    router(eng, l, h)
    tid, w = route
    assert tid.shape[0] == h.shape[0]
    y = eng.fused_experts(h, eng.w1[l], eng.w2[l], w, tid)
    g, u = (h @ p["sw13"].T).chunk(2, -1)
    return y + (F.silu(g) * u) @ p["sw2"].T


def router(eng, l, h):
    """The model's own routing (``gate1_10_batched_e2e.Engine.ffn``): per 32-token block, 48 of 256 experts, top 8."""
    import torch.nn.functional as F
    from experiments import gate1_10_batched_e2e as be
    p, n = eng.L[l], h.shape[0]
    scores = torch.sigmoid(F.linear(h.float(), p["gate"]))
    sr, nb = scores + p["bias"], n // be.BLOCK
    _, bidx = sr.view(nb, be.BLOCK, be.EXPERTS).amax(1).topk(be.CAPACITY, dim=-1)
    allowed = torch.zeros((nb, be.EXPERTS), dtype=torch.bool, device=h.device).scatter_(1, bidx, True)
    allowed = allowed[:, None, :].expand(nb, be.BLOCK, be.EXPERTS).reshape(n, be.EXPERTS)
    _, tid = sr.masked_fill(~allowed, -float("inf")).topk(be.TOPK, dim=-1)
    w = scores.gather(1, tid)
    w = w / (w.sum(-1, keepdim=True) + 1e-20) * 2.5
    return tid.to(torch.int32), w.float()


def _llada(eng, batch, rows, start, L, attn, attn_last, kind, prune, write, K, V, ids, routes):
    from experiments.gate1_10_batched_e2e import H, rms, rope
    NH, NKV = 16, 4
    cos, sin = eng.cos_sin(start, rows)

    def bottom(x):
        return x.view(batch, rows, H)[:, BLOCK:].reshape(batch * BLOCK, H)

    def step():
        x = eng.embed[ids.reshape(-1)]
        n = rows
        for l in range(L):
            p = eng.L[l]
            last = prune and kind != "dense" and l == L - 1
            route = None if routes is None or l == 0 else routes[l]
            if not last:
                q, k, v = eng.qkv(l, x, cos, sin, batch, rows)
            else:
                h, w = rms(x, p["input_layernorm.weight"]), p["attention.query_key_value.weight"]
                kv = (h @ w[NH * D:].T).view(batch, rows, 2 * NKV, D)
                k, v = rope(rms(kv[:, :, :NKV], p["attention.key_layernorm.weight"]), cos, sin), kv[:, :, NKV:]
                if kind == "commit":
                    write(l, k, v)
                    return k
                q = (bottom(h) @ w[:NH * D].T).view(batch, BLOCK, NH, D)
                q = rope(rms(q, p["attention.query_layernorm.weight"]), cos[BLOCK:], sin[BLOCK:])
                x, n = bottom(x), BLOCK
                if route is not None:
                    route = tuple(t.view(batch, rows, -1)[:, BLOCK:].reshape(batch * BLOCK, -1) for t in route)
            write(l, k, v)
            o = (attn_last if last else attn)(l, q, K[l], V[l])
            x = x + o.reshape(batch * n, NH * D) @ p["attention.dense.weight"].T
            x = x + ffn(eng, l, rms(x, p["post_attention_layernorm.weight"]), route)
        if kind == "commit":
            return x
        return rms(x if n == BLOCK else bottom(x), eng.norm) @ eng.lm.T
    return step


def record_routes(eng, batch, length_total, K, V, attn, kind, ids):
    """Expert assignment of one pass (LLaDA), recorded from the dense path and reused by every timed arm."""
    rec, native = {}, eng.ffn

    def spy(l, h):
        if l:
            rec[l] = tuple(t.clone() for t in router(eng, l, h))
        return native(l, h)
    eng.ffn = spy
    try:
        make_step("llada", eng, batch, length_total, K, V, attn, kind=kind, ids=ids)[0]()
    finally:
        eng.ffn = native
    return rec
