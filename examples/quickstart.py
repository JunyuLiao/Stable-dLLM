"""Select tiles, read them exactly, and cross a block boundary. Runs on CPU or on a Hopper GPU."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))                              # works without installation
import stable_dllm as sd                                                                                     # noqa: E402

device = "cuda" if sd.is_available() else "cpu"
heads, kv_heads, block, dim, prompt = 32, 8, 32, 128, 8192              # SDAR-8B geometry
generator, scale, length = torch.Generator().manual_seed(0), dim ** -0.5, prompt + block
noise = lambda *shape: torch.randn(*shape, generator=generator).to(device, torch.bfloat16)
q, k, v = noise(heads, 2 * block, dim), noise(kv_heads, length + block, dim), noise(kv_heads, length + block, dim)
q *= torch.logspace(-1, 1, heads, device=device)[:, None, None]                    # from broad to very focused heads

# 1. Budget: skip 95% of the KV tiles (64 keys each); the shared budget is split across heads by the allocator.
config = sd.StableDLLMConfig(skip_rate=0.95)
budget = config.budget(length, prompt)

# 2. Select: approximate FP8 scores rank the prefix tiles, heads with more unread mass receive more tiles.
keys8 = sd.FP8KeyStore(kv_heads, k.shape[1], dim, device).extend(k, prompt)
step = q[:, :block].contiguous()
log_mass = sd.discover_tiles(step, k, keys8, scale, budget.prefix_tiles, length)
keep = sd.allocate_tiles(log_mass, first_mandatory=budget.prefix_tiles, per_head=budget.per_head, cap=budget.cap,
                         bos=sd.BosInputs(step, k, scale))
print(f"tiles skipped: {1 - keep.float().mean().item():.1%}   per head: {keep.sum(1).min()} to {keep.sum(1).max()}")

# 3. Execute: exact sparse attention with current queries, keys and values. Reuse `attention` for the next steps.
attention = sd.SparseAttention(heads, budget.tiles, scale, device)
attention.update(keep)
output = attention(step, k[:, :length], v[:, :length])                                    # [block, heads, dim]
exact, _ = sd.attention_reference(step, k[:, :length], v[:, :length], scale, keep=keep, include_bos=True)
print(f"sparse attention {tuple(output.shape)}, max error {(output.float() - exact.transpose(0, 1)).abs().max():.1e}")

# 4. Next block: commit this block and run step 0 of the next one in a single pass.
print("transition:", config.resolve_transition(block, heads // kv_heads))
fused = sd.SplitFused(heads, kv_heads, length + block, scale, device)(q, k, v)
print(f"fused attention {tuple(fused.shape)}, max error "
      f"{(fused.float() - sd.fused_reference(q, k, v, scale)).abs().max():.1e}")
