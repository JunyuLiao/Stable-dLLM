# LLaDA2.2-mini RULER4K130 at 70% denoising sparsity

Compare native dense Flash SDPA, dense FA4, all-kept through the sparse FA4
consumer, exact mass ranking, BLASST-CTI, Gaussian32 V2-CTI and cumulative D128.
The final cohort is the same 130 source prompts and task caps used in the
DiffusionGemma study, retokenized with pinned LLaDA chat formatting and the
original RULER answer cues. Use 26 disjoint calibration and 13 development
prompts from the same archive. Seed 42 for every request. Native block32,
steps32, M2T 0.5, T2T 0, max post steps 16, temperature 0 and EOS/edit/loop
behavior are inherited from the pinned LLaDA harness. Only denoising
attention is sparse, in all 20 layers. KV64 and one logical Q128 group
with 32 valid rows. All sparse arms consume current Q/K/V on selected
support at refresh and during four-call reuse, with block/edit resets.

Freeze operator and native qualification before primary generation. Use
the fastest qualified exact-parity kernel settings found on development
states. Bind model revision e4f77d25ab5ca86f2223c6cdc6a72b887e20c8a5, numerical
source 224f8f11173bd16e5cf10054a963c74233758cf2, official metric source,
tokenizer and request identities. Use one H100 under the task's private
MPS reservation. The four reference arms run first. Per head, mass keeps
ceil(0.30 * eligible) tiles including mandatory support, with stable
low-index ties. Bind the full mass panel's pooled consumed denoising
sparsity. Independently select BLASST, V2 and D128 thresholds using only
physical counts on the 26 prompts. Search up to 12 candidates with a
0.5-point calibration tolerance, select the closest measured point and
retain final sparsity drift. The requested full-panel range is 65–70%.

Use two task-balanced shards per arm, with separate warmed synchronized
clean timing. Count actual compilation and capture. Audit output hashes,
calls, blocks, token caps, support, discovery, dense prefill and commit.
Report all 910 official predictions and clean replays via private tokens
and sanitized aggregates, paired task-stratified uncertainty, mean and
p90 request time, actual refresh/held mix and cap/EOS effects. Release
only the campaign's GPU reservation after final checks. Source and run
changes receive new immutable attempts. Reuse lineage is Yuhan's and the
Gaussian32 value-direction routing is Junyu's.
