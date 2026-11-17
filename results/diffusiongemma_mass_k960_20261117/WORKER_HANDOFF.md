# AIME mass ranking K960 dense refresh

Active authorized follow-up. No final result yet. Source commit9fc261e7.
New namespace experiments/diffusiongemma_prefix_k960_20261117 and scripts/dg_k960_*.py.
Spec docs/DIFFUSIONGEMMA_AIME_K960_20261117.md. Original campaigns and sources remain unchanged.

Exactly one methodological change from completedK1920: optional prefix quota15KV64tiles (K960), plus every mandatory current/boundary tile. Identical full-softmax mass score, D512 consumer, dense refresh on1/5/9, next3held calls, resets and geometry invalidation; no sticky/carry. Model/runtime/sampler/prompts/seeds/thinking/output caps unchanged. No threshold calibration or K retuning.

AIME30 x seeds42/43/44,90requests,eight immutable shards. One H100 worker at a time. Reservation reservation/attempt001 uses testedUUID lock/exclusive_process/privateMPS; automatic900s health. Legacy tool label is explained in task_binding.json. Hold through final reporting/audits; release only at completion or explicit user stop.

Prepare verifies full model/source/runtime/scorer/input identities and protects historical file hashes. Qualification repeats10CPUtests plus independent CPU/CUDA/consumer gates forK128/960/1920, then first AIME IDseed42 FULL/PIECEWISE/all-kept historical exact replay,3repeats each. Only then full90generation. Queue launches canonical official score, five current-owner fixedAIME29 clean timing cells, independent official rescore and audits/report. Final pipeline marker intentionally leaves reservation held for main validation. Logs and PID/starttick identities under attempt001/private. Never overwrite failed/partial attempts; new directory after interruption/source change.

Check attempt001/{protocol.json,generation_complete.json,pipeline_complete.json,failed.json}; private/active_worker.json and worker_receipts.jsonl identify live state. Verify PIDs live before acting. Do not treat stale active_worker record as live after completion.

Before final reporting verify official all90 scores, source/model/scorer/input/shard/coverage/budget/privacy/fairness/history integrity, all mandatory/optional selected-versus-consumed refresh/held/pooled work, first/subsequent canvases, actual valid keys and discovery QK, native started/committed canvas counts,EOS/cap/48cap, paired question-level intervals withAIMEseedsclustered, and clean timingoutput/count/work equality andzero capture/JIT. Previously examined exploratory cohorts; no noninferiority or speedup from sparsity.

Report under attempt001/final_report/attempt001, source-bound numeric CSV/JSON. Preserve oldK1920 and newK960 separately. Update root HANDOFF/decisions/ledger only for verified completed results, preserve concurrent LongBench preparation notes. Sanitize exported public artifacts; raw text/gold/inputs/tokens/privatepaths out ofGit. Verify released receipt, prior compute mode, no computational clients andlockavailable. Finish with worker_handoff.json/final_complete.json and immutable sanitized publication for independent review.

## Generation gate passed

2026-11-17T07:48:20.207108+00:00 — protocol942aa35cc2abe1464e9a0f008f3e1d60d60cc2f9b5e1843da4a031500e7aed66. All10CPUtests and72 independentCPU/CUDA/consumer cases pass. FULL/PIECEWISE/all-kept firstAIMEseed42 each replay3times exactly:9historical outputs/counts match. Full90requestK960panel launched. All5326protected historical files inventoried;17checkpoint hashes verified. No threshold calibration or source changes. GPU reservation remains held, health900s. Official scoring/timing/audits pending.

## Generation complete

2026-11-17T08:04:02.423318+00:00 —90uniqueAIMErequests,seed42/43/44,eightshards complete. ActualpooledGLOBALconsumer sparsity49.9561967%; refresh0%,held69.4448258%,selectedrefreshmask69.4660032%. No K adjustment. Officialscoring complete; independent score/timing/audits remain pending. No final accuracy claim until independent verification. New and old sources remain immutable;GPUreservation stillheld.

## COMPLETE — 2026-11-17

All90requests/eightshards complete, independentofficialrescore90/90agrees. K96045/90(50.00%)at49.9561967%actualGLOBALconsumer sparsity. Seeds42/43/44correct16/17/12. NoKadjustment/thresholdcalibration. Refresh0%,held69.4448258%,selectedrefreshmask69.4660032%;actualdense refreshcounted correctly. Eligible264089920,kept132160640,skipped131929280GLOBALtiles. Discovery602336133120QKpairs,37480passes,5GLOBALlayers only;LOCAL/prefill/commit dense. Mandatory/optional/boundary/validkey andfirst/subsequentcanvas work retained in reportJSON/CSV.

N26710,startedC2082,committedC1992,T503258;N/request296.7778,startedC/request23.1333,committed22.1333,N/C12.8290,T/request5591.7556. Native stop51/90,outputcap39/90;threecanvases reach48calls. Compared withK1920(47/90,36.51%sparse),delta-2.22pp,95%question-clusterCI[-8.89,+4.44],4wins/6losses. Half-mass47/90,48.93%;nativeFULL47/90,all-kept50/90,V2-CTI48/90,lengthV254/90. No superiority/noninferiority claim. Previously examined exploratory cohorts; pooledworkmatching does not fix requestallocation.

All10CPUtests/72independentCPU/CUDA/consumer cases,9historicalFULL/PW/all-kept replayrequests,5cleantimingcells pass. FixedAIME29seed42warm2/timed3:K96013.515614s,N483,C33,T8192;K192014.106740,N515;half-mass17.465837,N641;all-kept13.715948,N508;nativeFULL9.418015,N460. All timedoutputs/counts/workexact andcapture/JIT0. Different native trajectories; not cohortspeedup. Instrumented90requestgeneration spans748.358155s includeobservations;CUDArequestspans748.354262s includeschedulinggaps,neitherGPUbusyseconds. ActualGPUbusy unavailable.

Source/model/scorer/input/shard/budget/privacy/fairness/history audits pass;all5326protectedfiles and17fullcheckpointhashes unchanged. All computeclientsidentified,oneworkeratatime,healthmaxgap900.443919s. No generation/replay/qualification/timing/report failures in this campaign. Oldfailedattempts andstoppedscopes preserved.

Final report:attempt001/final_report/attempt001/README.md;completeCSV/summary/consumerwork/paired/timing besideit. Provenance/results/limits:attempt001/worker_handoff.json;completion:final_complete.json. Source9fc261e7,protocol942aa35cc2abe1464e9a0f008f3e1d60d60cc2f9b5e1843da4a031500e7aed66. Portableartifactmanifest publication/attempt002,independentaudit publication_audit/attempt002.

H100 RELEASE VERIFIED:DEFAULT,0MiB,0computeprocesses,ECC0,UUIDlockavailable,ownedMPS/keeperexited. Exclusiveallocation3151.351550s(.8754h),notGPUbusytime. Exactreceipt attempt001/resource_accounting/attempt001/release_verification.json. No generation/coordinatororremainingGPUwork. Independentreviewmayread frozenartifacts;noautomaticresume/reacquisition.
