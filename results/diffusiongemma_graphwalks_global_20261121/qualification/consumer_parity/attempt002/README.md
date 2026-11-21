# Native and selected-page attention parity on GraphWalks

Execution commit `937e6ea8` on the reserved H100. These measurements use the two exposed development graphs. The selected consumer still reads the actual compacted page tables separately for each head and Q128 block.

| Same native Q/K/V and GLOBAL layers | BF16 elements compared | Unequal, original consumer | Unequal, static with native split count | Unequal, repaired dynamic bidirectional |
|---|---:|---:|---:|---:|
| 45K, 15 tensors | 31,457,280 | 1,552,071 | 1,552,071 | 0 |
| 90K, 15 tensors | 31,457,280 | 1,738,911 | 1,738,911 | 0 |

Every comparison used the same live cache, valid length and ordered physical page mapping. It covered the five GLOBAL layers on calls 1 and 5 of canvas 1 and call 1 of canvas 2. Both shadowed native requests reproduced their historical full output hash and ordered canvas-call sequence. [Protocol](protocol.json) · [30-state completion](records/final_complete.json)

The original sparse consumer called FA4 with static noncausal attention and one KV split. The pinned native denoising backend passes per-sequence int32 zeros through its dynamic-causal entry point and resolves the split count from native grouped-query geometry. The repair uses that same bidirectional reduction for each compacted support. At the tested native states the resolved count was two. On the shuffled 44,995-token synthetic cache, either static attention with two splits or dynamic attention with one split produced 237,923 unequal elements. The dynamic two-split selected-page operation matched all 2,097,152 native elements. [Operator comparisons](../operator_attempt001/records)

Four additional synthetic cases checked independently indexed FP64 attention on heterogeneous per-head masks and partial query/KV tiles. Their worst sampled relative L2 error was 0.002365 against a prespecified 0.01 limit. The request-level gate also checks returned tokens, stop reason, every canvas, independent official scoring and clean replays. [Masked FP64 receipt](masked_fp64.json) · [Request-level qualification](../../attempt002)
