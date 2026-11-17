# Fixed prefix mass-ranking + dense refresh follow-up

Active task; final scoring/audit/report/release pending. Previously examined exploratory cohorts.

- Base: completed d752f667, fresh_methods_20261113/attempt004, supervisor_review_20261117/attempt001. Historical results, private generations, failed attempts and stopped scopes preserved.
- Implementation: experiments/diffusiongemma_prefix_20261117/runtime.py; imports only unchanged fresh math/native infrastructure. Spec: docs/DIFFUSIONGEMMA_PREFIX_DENSE_REFRESH_20261117.md. Source commit79aeffe1; analysis commit a4210bf3.
- New attempt001 protocol SHA256 597f60524a08f5437001ab4337662a4b6fde1749d387a8dd111c01801c8b126f. Preparation verified full checkpoint/package/upstream/input/scorer/source identities and saved historical_inventory.json.
- Arms: AIME mass_prefix_k1920_dense_refresh_r4 (30x3seed=90); HumanEval mass_prefix_k128_dense_refresh_r4 (164). Fixed optional prefix30/2 tiles plus all mandatory overlapping canvas tiles. No threshold calibration. Dense refresh consumes full support with unchanged D512 consumer; held calls consume saved mask. No change to native sampler, LOCAL/prefill/commit or numerical runtime.
- Qualification passed10 CPU tests and48 independent CPU/CUDA/consumer cases. Exact within-path historical replay gate: first ID seed42 of each task, FULL/PIECEWISE/all-kept, three repeats per cell; do not pool controls if it fails. Native versus all-kept bit equality is not required.
- Eight immutable shards per new panel. Active coordinator and child identities/logs are in attempt001/private; verify PID start ticks before action. Generation and postprocessing have separate completion/failure markers. Never overwrite partial/failed leaves.
- Postprocessor waits for all generation before canonical official scoring, clean fixed-request timing under this reservation, independent official rescore, full audits and descriptive report. It intentionally keeps the reservation held for main-agent review.
- Reservation reservation/attempt001 held by tested UUID lock/exclusive_process/private MPS owner; task_binding.json explains legacy tool label. Health nvidia-smi is logged every900seconds under reservation/private/health.jsonl. One computational worker at a time, including timing/replays. Do not release until final task validation/reporting or explicit user stop.
- Final hand-back must verify budgets, actual refresh/held/pooled/first/later work, valid keys and discovery work separately; source/model/input/scorer/shard/privacy/fairness/historical integrity; canonical HE diagnostics; paired question intervals (AIME seeds clustered). Do not attribute the joint intervention to either change alone. Do not infer speedup or noninferiority.

## Generation launch gate

2026-11-17T04:23:16.853757+00:00 — all six historical control cells passed, three repeats each (18 exact output/count replays). Qualification10 CPU/48 GPU cases passed. AIME fixed K1920 panel has started; HumanEval K128 queued. No threshold calibration. Source/protocol unchanged. Scoring/timing/audits/reporting/release remain pending.

## AIME generation complete

2026-11-17T04:40:48.396679+00:00 — AIME90/90 unique requests, seeds42/43/44, eight complete shards. HumanEval panel started; official scoring still pending. Numeric scorer dependency hash matches the immutable supervisor review. GPU remains reserved, health900s.

## COMPLETE — 2026-11-17

All254 requests/16 shards complete. AIME47/90 (52.22%), actual GLOBAL36.51%; HE158/164 (96.34%),49.80%. Refresh0% consumer sparsity; held50.70%/70.99%; selected refresh masks50.71%/71.14% are not consumed refresh work. First/later canvas and valid-key accounting are explicit. No threshold calibration, K adjustment, normal quota violation, exceptional fallback or source/runtime drift.

Compared with fresh half-budget mass: AIME47 vs47 (paired delta0pp, question-cluster95%[-11.11,+11.11]); HE158 vs149 (+5.49pp,[+1.22,+10.37],13 wins/4 losses). Native FULL47/90 and158/164; all-kept50/90 and157/164. These exploratory joint-intervention results do not isolate either change or establish noninferiority. Output T/req rises to5628.9/1238.7; N/req300.68/56.16; started C/req23.28/6.33, committed22.28/5.33, N/C12.92/8.87. Stop/cap52/38 AIME and163/1 HE; one canvas reaches48 calls in each new panel. HE160 extracted/parsed substantive functions,3 syntax failures,1 no-final/cap,0 missing entries/stubs;158 official passes.

Report: attempt001/final_report/attempt003/README.md. Complete CSVs, global/local/dense scopes, actual selected/consumed support, discovery and paired statistics are alongside it. Clean fixed AIME29/HE127 timing (seed42,warm2,timed3) is under attempt001/timing. New medians14.119060s and1.723130s; nativeFULL9.411743/1.012034, all-kept13.681552/1.436692, half-mass17.279516/.655099. Their outputs and denoising counts differ; not cohort speedup. All eight current-reservation timing cells exactly replay output/N/C/T/work and have zero timed captures/JIT.

Qualification10CPU/48GPU checks and18 historical exact control replays pass. Official and independent official rescoring agree on all254. Full checkpoint17/source/input/scorer/shard/fairness/privacy and4693 protected historical hashes pass; supplemental checks verify actual token counts,48 cap, discovery/full-refresh accounting and sole-worker health. Health interval max900.456s. Two analysis-only failures are preserved: duplicate metric kwargs in original formatter and import-scope error in supplemental audit helper. Recovered immutable leaves are reportattempt002 plus comprehensiveattempt003 and final_checksattempt002; generation/scoring unaffected. See analysis_failures.json and exact recovery bindings. The original source files and failed partial leaves remain immutable.

H100 RELEASE VERIFIED: DEFAULT,0MiB,0processes,ECC0,UUID advisory lock available, owned MPS/keeper exited. Exclusive resource duration4729.298s (includes coding/startup/scoring/audits, not busy-GPU seconds). Receipt: attempt001/resource_accounting/attempt001/release_verification.json. No generation/coordinator remains active. No further GPU work pending. Final artifact manifest/publication audit: attempt001/publication/attempt002/ and publication_audit/attempt002/. Source/run hashes and remaining limitations: attempt001/worker_handoff.json. Main agent can independently review these frozen artifacts; do not auto-resume or reacquire.
