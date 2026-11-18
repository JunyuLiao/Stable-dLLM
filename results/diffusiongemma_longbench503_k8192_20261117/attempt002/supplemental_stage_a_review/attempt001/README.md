# Stage A completed-generation review; clean full-cohort timing pending

CPU-only review of all503 requests in each of four reference arms. Independent canonical-ID official rescoring agrees on all2012 records. All32 shard manifests, expected IDs, source/input/seed/output hashes, native trajectory histograms, mandatory support, quotas and GLOBAL/LOCAL accounting pass.

| Arm | Correct/503 | Accuracy | Actual GLOBAL sparsity | N/request | N/C | T/request |
|---|---:|---:|---:|---:|---:|---:|
|dense_full_native_fix51994|253/503|50.30%|0.00000%|247.25|18.741|2993.6|
|dense_piecewise_native|253/503|50.30%|0.00000%|247.25|18.741|2993.6|
|allkept_global_sparse_consumer|250/503|49.70%|0.00000%|237.84|17.883|3028.3|
|mass_prefix_k8192_r4|251/503|49.90%|91.15585%|215.46|17.238|2821.0|

The mass sparsity is computed from the complete primary counts, including mandatory support and all native denoising calls. It remains an independently checked provisional count result until the frozen pipeline completes Stage A scoring, full503 clean timing and audits, then binds reference_work.json. This review cannot start adaptive calibration.

ThinkingON,8192-token output cap,common128K limit;230/503 prompts are middle-truncated. Clean full-cohort latency is pending; instrumented generation spans are not clean W. No speedup or noninferiority claim follows from this review.
