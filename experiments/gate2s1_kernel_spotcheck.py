"""Gate 2S-1 (D-064) Stage 4B: best-effort H100 attention-module spot-check of the OFFICIAL open-source SOTA kernels
next to our serving kernels, at matched geometry (L in {32K, 128K}, B in {1, 4, 8}, sparsity in {70, 90, 95} %),
locked 1755 MHz, CUDA-graph replays, 0 timed captures / compiles.

Official code is used read-only from a shallow fetch into the mode-0700 ``private_cache/sota_kernels/`` (no install,
no shared site-packages change; modules loaded by file path):

* SparseD (INV-WZQ/SparseD): ``models/LLaDA/SparseD_utils.py`` -- ``create_attention_block_mask`` /
  ``customize_mask`` / ``create_block_mask_cached`` and the official sparse consumer
  ``torch.compile(flex_attention, dynamic=False)`` with the 128-block mask (the held / reuse step; the block-mask
  construction from a full attention map is excluded = charitable);
* MAGE (SNU-ARC/MAGE): ``sglang/python/sglang/srt/dllm/mage/attention_kernels.py`` -- the official Triton
  ``_partial_attention`` (SRC_SPARSE + SRC_BLOCK) + ``_merge`` sparse forward, launched exactly as
  ``MageAttention.forward_triton(mixed=False)`` (top-k token gather; selection forward excluded = charitable);
* FlashBlock (caesarhhh/FlashBlock): the pinned repository contains only a web demo / project page, no kernel code
  -> recorded as not available (its sparse path is the SparseD flex-attention consumer above).

Ours: ``SplitDenseFused`` (dense, best split) and ``FoldedSparse`` (best split) over balanced KV64 maps at the same
kept fraction; reference: PyTorch SDPA (flash) dense. Query = one 32-token canvas per request; one layer
(LLaDA2.2 geometry: 16 query heads, 4 KV heads, head dim 128). Attention-module level only (not E2E).
"""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2s1_common as c  # noqa: E402

KDIR = c.PRIVATE_CACHE / "sota_kernels"
GEOMS = [(1, 32768), (4, 32768), (8, 32768), (1, 131072), (4, 131072), (8, 131072)]
SPARSITY = (0.70, 0.90, 0.95)
NH, NKV, D, BQ = 16, 4, 128, 32


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def git_head(d):
    import subprocess
    r = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or None


class MageSparse:
    """Official MAGE Triton sparse forward (``forward_triton(mixed=False)`` launch, standalone)."""

    def __init__(self, ak, batch, L, topk, q, kc, vc, kb, vb, gen):
        import torch
        import triton
        self.ak, self.triton = ak, triton
        self.batch, self.topk = batch, topk
        self.q, self.kc, self.vc, self.kb, self.vb = q, kc, vc, kb, vb
        P = L - BQ
        self.req_to_token = torch.arange(batch * L, device="cuda", dtype=torch.int32).view(batch, L)
        self.req_pool = torch.arange(batch, device="cuda", dtype=torch.int32)
        self.seq_lens = torch.full((batch,), L, device="cuda", dtype=torch.int32)
        self.select = torch.zeros(batch, device="cuda", dtype=torch.int32)
        idx = torch.stack([torch.stack([torch.randperm(P, generator=gen)[:topk] for _ in range(NKV)])
                           for _ in range(batch)]).to(torch.int32)
        self.topk_idx = (idx + (torch.arange(batch, dtype=torch.int32) * L)[:, None, None]).cuda().contiguous()
        self.G, self.rows = NH // NKV, (NH // NKV) * BQ
        self.entries = batch * NKV
        self.r_tiles = triton.cdiv(self.rows, 64)
        sms = torch.cuda.get_device_properties(0).multi_processor_count
        self.splits = max(1, min(triton.cdiv(topk, 64), triton.cdiv(2 * sms, self.entries * self.r_tiles)))
        self.total = self.splits + 1
        n = self.entries * self.total * self.rows
        self.o = torch.empty(n * D, device="cuda", dtype=torch.float32)
        self.m = torch.empty(n, device="cuda", dtype=torch.float32)
        self.l = torch.empty(n, device="cuda", dtype=torch.float32)
        self.lse = torch.empty(batch * BQ * NH, device="cuda", dtype=torch.float32)
        self.out = torch.empty_like(q)
        self.scale = D ** -0.5

    def __call__(self):
        ak = self.ak
        common = dict(NUM_KV_HEADS=NKV, G=self.G, B=BQ, R=self.rows, D=D, TOPK=self.topk, ALL_SPARSE=True,
                      BLOCK_R=64, BLOCK_N=64, num_warps=4, num_stages=2)
        for src, base, splits in ((ak.SRC_SPARSE, 0, self.splits), (ak.SRC_BLOCK, self.splits, 1)):
            ak._partial_attention[(self.entries, self.r_tiles, splits)](
                self.q, self.kc, self.vc, self.kb, self.vb, self.req_to_token, self.req_pool, self.seq_lens,
                self.select, self.topk_idx, self.o, self.m, self.l, self.q.stride(0), self.q.stride(1),
                self.kc.stride(0), self.kc.stride(1), self.kb.stride(0), self.kb.stride(1),
                self.req_to_token.stride(0), self.topk_idx.stride(0), self.topk_idx.stride(1), base, splits,
                self.total, self.scale * ak.LOG2E, SRC=src, **common)
        lse = self.lse.view(-1, NH)
        ak._merge[(self.entries, self.r_tiles)](
            self.o, self.m, self.l, self.out, lse, self.out.stride(0), self.out.stride(1), lse.stride(0),
            lse.stride(1), self.total, 0, NUM_KV_HEADS=NKV, G=self.G, B=BQ, R=self.rows, D=D, BLOCK_R=64,
            WRITE_LSE=False, num_warps=4)
        return self.out


def mage_reference_check(ms, P):
    """Numerical check of the official MAGE launch: exact attention over (top-k prefix tokens + the block)."""
    import torch
    out = ms().float()
    b, h = 0, 0
    sel = ms.topk_idx[b, h].long()
    keys = torch.cat([ms.kc[sel, h], ms.kb[b * BQ:(b + 1) * BQ, h]]).float()
    vals = torch.cat([ms.vc[sel, h], ms.vb[b * BQ:(b + 1) * BQ, h]]).float()
    q = ms.q[b * BQ:(b + 1) * BQ, h * ms.G:(h + 1) * ms.G].float()                 # [BQ, G, D]
    p = torch.softmax(torch.einsum("tgd,nd->tgn", q, keys) * ms.scale, -1)
    ref = torch.einsum("tgn,nd->tgd", p, vals)
    return float((out[b * BQ:(b + 1) * BQ, h * ms.G:(h + 1) * ms.G] - ref).abs().max())


def run(args):
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments.gate3_stage1 import locked_clocks, med, time_ops
    from scripts.llada_value_compile_gate import Gate
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.attention.flex_attention import flex_attention
    out_dir = Path(args.output).resolve()
    assert out_dir.is_relative_to(c.STUDY)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = dict(gate="2S-1", stage="4B_official_kernel_spotcheck", utc=c.utc(), **c.git_identity(),
               torch=torch.__version__, lock_mhz=args.lock, geometry=dict(NH=NH, NKV=NKV, D=D, query_tokens=BQ),
               sources={}, results=[], errors=[])
    sdu = mage = None
    try:
        sdu = load("sparsed_utils", KDIR / "SparseD/models/LLaDA/SparseD_utils.py")
        rec["sources"]["SparseD"] = dict(commit=git_head(KDIR / "SparseD"), used="models/LLaDA/SparseD_utils.py "
                                         "(create_attention_block_mask, customize_mask, create_block_mask_cached) + "
                                         "torch.compile(flex_attention, dynamic=False) as in modeling_llada.py")
    except Exception as e:                                       # noqa: BLE001
        rec["sources"]["SparseD"] = dict(status="unavailable", error=f"{type(e).__name__}: {e}"[:300])
    try:
        mage = load("mage_attention_kernels", KDIR / "MAGE/sglang/python/sglang/srt/dllm/mage/attention_kernels.py")
        rec["sources"]["MAGE"] = dict(commit=git_head(KDIR / "MAGE"), used="sglang/srt/dllm/mage/attention_kernels.py "
                                      "_partial_attention (SRC_SPARSE + SRC_BLOCK) + _merge, launched as "
                                      "MageAttention.forward_triton(mixed=False)")
    except Exception as e:                                       # noqa: BLE001
        rec["sources"]["MAGE"] = dict(status="unavailable", error=f"{type(e).__name__}: {e}"[:300])
    fb = KDIR / "FlashBlock"
    rec["sources"]["FlashBlock"] = dict(commit=git_head(fb), status="no kernel code in the official repository",
                                        files=sorted(p.name for p in fb.iterdir() if not p.name.startswith(".")),
                                        note="demo/app.py is a FastAPI static web demo; FlashBlock's sparse consumer "
                                             "is the SparseD flex-attention path measured above")
    flex = torch.compile(flex_attention, dynamic=False)
    geoms = [g for g in GEOMS if f"{g[0]}x{g[1]}" in args.only] if args.only else GEOMS
    gen = torch.Generator().manual_seed(20261215)
    with torch.inference_mode(), Gate() as gate, locked_clocks(args.lock) as clk:
        rec["clock"] = clk
        for batch, L in geoms:
            c.checkpoint(args.stop_hours)
            key = f"{batch}x{L}"
            t0 = time.time()
            try:
                g = torch.Generator(device="cuda").manual_seed(7 + batch)
                T, P = math.ceil(L / 64), L - BQ
                m0 = P // 64
                U, KVu = batch * NH, batch * NKV
                Kf = torch.randn((KVu, L, D), device="cuda", dtype=torch.bfloat16, generator=g)
                Vf = torch.randn((KVu, L, D), device="cuda", dtype=torch.bfloat16, generator=g)
                qs = torch.randn((U, BQ, D), device="cuda", dtype=torch.bfloat16, generator=g)
                ops, meta = {}, {}
                # ours: dense best split, FoldedSparse best split per sparsity
                cand = {}
                for s_ in (1, 2, 4, 8, 16, 32):
                    op = k8.SplitDenseFused(U, KVu, L, s_, D ** -0.5, "cuda")
                    cand[f"dense|s{s_}"] = (lambda op=op: op(qs, Kf, Vf))
                folds = {}
                for sp in SPARSITY:
                    k = int(round((1 - sp) * m0))
                    keep = torch.zeros(U, T, dtype=torch.bool)
                    keep[:, m0:] = True
                    rank = torch.rand((U, m0), generator=gen).argsort(1).argsort(1)
                    keep[:, :m0] = rank < k
                    keep = keep.cuda()
                    for s_ in (1, 2, 4, 8):
                        cn = k8.FoldedSparse(U, T, s_, D ** -0.5, "cuda", bos=False)
                        cn.pack(keep)
                        folds[(sp, s_)] = cn
                        cand[f"fold{sp}|s{s_}"] = (lambda cn=cn: cn(qs, Kf, Vf))
                samples, _, _ = time_ops(cand, 5, 5, gate, warmup=1)
                mc = {k_: med(v) for k_, v in samples.items()}
                best = {}
                for k_, v in mc.items():
                    a = k_.rsplit("|", 1)[0]
                    if a not in best or v < mc[best[a]]:
                        best[a] = k_
                dsplit = int(best["dense"].rsplit("|s", 1)[1])
                dense_op = k8.SplitDenseFused(U, KVu, L, dsplit, D ** -0.5, "cuda")
                ops["ours_dense_splitdensefused"] = lambda: dense_op(qs, Kf, Vf)
                for sp in SPARSITY:
                    s_ = int(best[f"fold{sp}"].rsplit("|s", 1)[1])
                    cn = folds[(sp, s_)]
                    ops[f"ours_foldedsparse@{sp}"] = (lambda cn=cn: cn(qs, Kf, Vf))
                del cand, samples
                # reference dense SDPA (flash), GQA
                q4 = qs.view(batch, NH, BQ, D)
                k4, v4 = Kf.view(batch, NKV, L, D), Vf.view(batch, NKV, L, D)

                def sdpa():
                    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                        return torch.nn.functional.scaled_dot_product_attention(q4, k4, v4, enable_gqa=True)
                ops["ref_sdpa_flash_dense"] = sdpa
                if sdu is not None:
                    nqb, nkb = 1, math.ceil(L / 128)
                    full = torch.ones((batch, NH, nqb, nkb), dtype=torch.bool, device="cuda")
                    blk_full = sdu.create_block_mask_cached(sdu.customize_mask(full, block_size=128), batch, NH, BQ, L,
                                                            device="cuda", _compile=True)
                    ops["sparsed_flex_dense_fullmask"] = (lambda: flex(q4, k4, v4, block_mask=blk_full,
                                                                       enable_gqa=True))
                    for sp in SPARSITY:
                        # block importance -> official top-k block selection (keep_ratio = 1 - sparsity); the
                        # attention-map input is replaced by random block scores (selection cost excluded)
                        scores = torch.rand((batch, NH, nqb, nkb), generator=gen).cuda()
                        keep_per_q = max(1, int(nkb * (1 - sp)) + 1)
                        _, top = torch.topk(scores, k=keep_per_q, dim=-1, sorted=False)
                        bm = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top, True)
                        bm[..., -1] = True                                           # current block always kept
                        mask_mod = sdu.customize_mask(bm, block_size=128)
                        blk = sdu.create_block_mask_cached(mask_mod, batch, NH, BQ, L, device="cuda", _compile=True)
                        meta[f"sparsed_kept_blocks@{sp}"] = float(bm.float().mean())
                        ops[f"sparsed_flex_sparse@{sp}"] = (lambda blk=blk: flex(q4, k4, v4, block_mask=blk,
                                                                                 enable_gqa=True))
                if mage is not None:
                    kc = Kf.view(batch, NKV, L, D).permute(0, 2, 1, 3).reshape(batch * L, NKV, D).contiguous()
                    vc = Vf.view(batch, NKV, L, D).permute(0, 2, 1, 3).reshape(batch * L, NKV, D).contiguous()
                    qm = qs.view(batch, NH, BQ, D).permute(0, 2, 1, 3).reshape(batch * BQ, NH, D).contiguous()
                    kb = kc.view(batch, L, NKV, D)[:, P:].reshape(batch * BQ, NKV, D).contiguous()
                    vb = vc.view(batch, L, NKV, D)[:, P:].reshape(batch * BQ, NKV, D).contiguous()
                    for sp in SPARSITY:
                        topk = int(round((1 - sp) * P))
                        ms = MageSparse(mage, batch, L, topk, qm, kc, vc, kb, vb, gen)
                        if sp == SPARSITY[-1]:
                            meta["mage_max_abs_err_vs_exact"] = mage_reference_check(ms, P)
                        ops[f"mage_triton_sparse@{sp}"] = ms
                    for kt in (512, 1024):
                        ops[f"mage_triton_sparse@k{kt}"] = MageSparse(mage, batch, L, kt, qm, kc, vc, kb, vb, gen)
                samples, _, untimed = time_ops(ops, args.rounds, args.repeats, gate, seed=batch * 7 + L)
                for name, v in samples.items():
                    rec["results"].append(dict(geometry=key, batch=batch, length=L, op=name, median_us=med(v),
                                               p10_us=sorted(v)[len(v) // 10], p90_us=sorted(v)[(9 * len(v)) // 10],
                                               n=len(v)))
                dense_us = med(samples["ours_dense_splitdensefused"])
                for r in rec["results"]:
                    if r["geometry"] == key:
                        r["ratio_vs_ours_dense"] = r["median_us"] / dense_us
                rec.setdefault("meta", {})[key] = dict(meta, dense_split=dsplit, seconds=time.time() - t0)
                print("geom", key, json.dumps({k_: round(med(v), 1) for k_, v in samples.items()}), flush=True)
                del ops, folds, Kf, Vf, qs
            except TimeoutError:
                raise
            except Exception as e:                                       # noqa: BLE001
                import traceback
                rec["errors"].append(dict(geometry=key, error=f"{type(e).__name__}: {str(e)[:400]}",
                                          where=[f"{Path(fr.filename).name}:{fr.lineno}"
                                                 for fr in traceback.extract_tb(e.__traceback__)][-6:]))
                print("FAILED", key, rec["errors"][-1], flush=True)
            torch.cuda.empty_cache()
            c.write_public(out_dir / "official_kernel_spotcheck.partial.json", rec, exist_ok=True)
        rec["gate_cumulative"] = gate.snapshot()
    rec["status"] = "complete" if not rec["errors"] else "partial"
    c.write_public(out_dir / "official_kernel_spotcheck.json", rec, exist_ok=True)
    print("spotcheck", rec["status"], len(rec["results"]), "errors", len(rec["errors"]), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("output")
    ap.add_argument("--rounds", type=int, default=11)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--lock", type=int, default=c.LOCK_MHZ)
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--stop-hours", type=float, default=9.3)
    args = ap.parse_args(argv)
    c.sealed_guard(args.output)
    c.lease_env()
    run(args)


if __name__ == "__main__":
    main()
