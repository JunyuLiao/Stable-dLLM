"""Offline, sanitized Full-D versus projected-V replay for Gate 0C.

The input snapshots remain private.  Only aggregate rows with geometry and
error statistics are written to the requested campaign directory.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
from pathlib import Path

import torch


def _load(path: str):
    item = torch.load(path, map_location="cpu", weights_only=True)
    q, k, v = item["q"], item["k"], item["v"]
    if q.ndim == 4:
        q = q[0]
    if k.ndim == 4:
        k = k[0]
    if v.ndim == 4:
        v = v[0]
    if q.ndim == 3 and k.ndim == 3 and q.shape[0] > 64 and k.shape[0] > 64:
        # DiffusionGemma snapshots use [query_rows, heads, D].
        q = q.transpose(0, 1)
        k = k.transpose(0, 1)
        v = v.transpose(0, 1)
    elif q.ndim == 3 and k.ndim == 3 and q.shape[0] == 1:
        q = q[0]
    if k.ndim == 3 and k.shape[0] == 1:
        k = k[0]
    if v.ndim == 3 and v.shape[0] == 1:
        v = v[0]
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError(f"unsupported snapshot geometry {tuple(q.shape)} {tuple(k.shape)} {tuple(v.shape)}")
    return q.float(), k.float(), v.float()


def _softmax(x):
    return torch.softmax(x, dim=-1)


def _metrics(path: str, model: str, rank: int, seed: int):
    q, k, v = _load(path)
    heads, rows, dim = q.shape
    kv_heads, keys, vdim = k.shape
    if dim != vdim:
        raise ValueError("Q and V dimensions differ")
    tile = 64
    tiles = keys // tile
    if tiles < 2:
        return []
    rows = min(rows, 32)
    q = q[:, :rows]
    scale = dim ** -0.5
    generator = torch.Generator().manual_seed(seed + rank * 1009)
    projections = {r: torch.randn(dim, r, generator=generator) / math.sqrt(r)
                   for r in (16, 32, 64) if r <= dim}
    out = []
    for head in range(heads):
        kv = min(kv_heads - 1, head * kv_heads // heads)
        logits = q[head] @ k[kv].transpose(0, 1) * scale
        probs = _softmax(logits)
        dense_out = probs @ v[kv]
        mass = probs[:, : tiles * tile].reshape(rows, tiles, tile).sum(-1).mean(0)
        centroids = v[kv, : tiles * tile].reshape(tiles, tile, dim).mean(1)
        reference = dense_out.mean(0)
        full_score = mass * (centroids - reference).norm(dim=-1)
        keep = max(1, math.ceil(tiles * 0.10))
        ref_idx = set(torch.topk(full_score, keep).indices.tolist())
        mass_order = torch.argsort(mass, descending=True).tolist()
        rank_of = {idx: pos + 1 for pos, idx in enumerate(mass_order)}
        cdf = {f"top_{cap}": sum(rank_of[i] <= min(cap, tiles) for i in ref_idx) / len(ref_idx)
               for cap in (2, 4, 8)}
        cdf["top_15pct"] = sum(rank_of[i] <= max(1, math.ceil(tiles * .15)) for i in ref_idx) / len(ref_idx)
        for label, score in [("full_d", full_score)]:
            selected = set(torch.topk(score, keep).indices.tolist())
            out.append(dict(model=model, source_id=hashlib.sha256(path.encode()).hexdigest()[:12],
                            head=head, tiles=tiles, rank="full", representation=label,
                            mask_iou=1.0, output_l2=0.0, needle_recall=1.0, **cdf))
        for r, proj in projections.items():
            projected = (centroids @ proj - reference @ proj).norm(dim=-1) * mass
            selected = set(torch.topk(projected, keep).indices.tolist())
            union = len(ref_idx | selected)
            iou = len(ref_idx & selected) / union if union else 1.0
            chosen = torch.tensor(sorted(selected), dtype=torch.long)
            p = probs[:, : tiles * tile].reshape(rows, tiles, tile)[:, chosen].reshape(rows, -1)
            vv = v[kv, : tiles * tile].reshape(tiles, tile, dim)[chosen].reshape(-1, dim)
            approx = (p / p.sum(-1, keepdim=True).clamp_min(1e-12)) @ vv
            err = (approx - dense_out).norm(dim=-1).mean() / dense_out.norm(dim=-1).mean().clamp_min(1e-12)
            out.append(dict(model=model, source_id=hashlib.sha256(path.encode()).hexdigest()[:12],
                            head=head, tiles=tiles, rank=r, representation="centroid",
                            mask_iou=iou, output_l2=float(err), needle_recall=len(ref_idx & selected) / len(ref_idx), **cdf))
        tile_values = v[kv, : tiles * tile].reshape(tiles, tile, dim)
        tile_probs = probs[:, : tiles * tile].reshape(rows, tiles, tile)
        for multiplier in (2, 4):
            shortlist = torch.topk(mass, min(keep * multiplier, tiles)).indices
            shortlist_probs = tile_probs.index_select(1, shortlist)
            shortlist_values = tile_values.index_select(0, shortlist)
            weighted = torch.einsum("rmt,mtd->rmd", shortlist_probs, shortlist_values)
            denom = shortlist_probs.sum(-1, keepdim=True).clamp_min(1e-12)
            mu = weighted / denom
            base_score = shortlist_probs.sum(-1) * (mu - dense_out[:, None]).norm(dim=-1)
            base_score = base_score.mean(0)
            base_selected_local = torch.topk(base_score, min(keep, len(shortlist))).indices
            base_selected = set(shortlist[base_selected_local].tolist())
            for r, proj in projections.items():
                projected_mu = mu @ proj
                projected_out = dense_out @ proj
                score = shortlist_probs.sum(-1) * (projected_mu - projected_out[:, None]).norm(dim=-1)
                selected = set(shortlist[torch.topk(score.mean(0), min(keep, len(shortlist))).indices].tolist())
                union = len(base_selected | selected)
                iou = len(base_selected & selected) / union if union else 1.0
                out.append(dict(model=model, source_id=hashlib.sha256(path.encode()).hexdigest()[:12],
                                head=head, tiles=tiles, rank=r, representation=f"shortlist_{multiplier}b",
                                mask_iou=iou, output_l2="", needle_recall=len(base_selected & selected) / len(base_selected), **cdf))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--llada", nargs="*", default=[])
    p.add_argument("--gemma", nargs="*", default=[])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--receipt", type=Path, required=True)
    args = p.parse_args()
    rows = []
    failures = []
    sources = [("llada22_mini", x) for x in args.llada] + [("diffusiongemma", x) for x in args.gemma]
    for idx, (model, path) in enumerate(sources):
        try:
            rows.extend(_metrics(path, model, idx, 1729))
        except Exception as exc:
            failures.append({"model": model, "source_id": hashlib.sha256(path.encode()).hexdigest()[:12],
                             "error": type(exc).__name__ + ": " + str(exc)[:200]})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["model", "source_id", "head", "tiles", "rank", "representation", "mask_iou",
              "output_l2", "needle_recall", "top_2", "top_4", "top_8", "top_15pct"]
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    args.receipt.write_text(json.dumps({"status": "complete" if not failures else "partial",
                                        "rows": len(rows), "source_count": len(sources),
                                        "failures": failures, "raw_inputs_published": False,
                                        "selection": "top 10 percent of prefix tiles by Full-D omission score",
                                        "projection_ranks": [16, 32, 64]}, indent=2) + "\n")


if __name__ == "__main__":
    main()
