# DiffusionGemma AIME26 fixed-prefix K960 rerun

Complete90requests, scored and independently audited; H100 released. K960:45/90(50.00%)accuracy,49.96%actual pooledGLOBALconsumer sparsity. Dense refresh unchanged; noKretuning.

- [Comprehensive report](attempt001/publication/attempt002/artifacts/final_report/attempt001/README.md)
- [Accuracy and denoising table](attempt001/publication/attempt002/artifacts/final_report/attempt001/accuracy_denoising_work.csv)
- [Actual consumer work](attempt001/publication/attempt002/artifacts/final_report/attempt001/consumer_work.csv)
- [Paired question-clustered intervals](attempt001/publication/attempt002/artifacts/final_report/attempt001/paired.json)
- [Worker handoff and exact identities](attempt001/publication/attempt002/artifacts/worker_handoff.json)
- [Final audit](attempt001/publication/attempt002/artifacts/final_audit/attempt001/audit.json)
- [Publication manifest](attempt001/publication/attempt002/manifest.json)
- [Resource release](attempt001/publication/attempt002/artifacts/resource_accounting/attempt001/release_verification.json)

The only change from completedK1920 is15optionalprefixKV64tiles instead of30, with mandatorycanvas tiles additional. Native/model/runtime/prompt/seed/scorer/cap settings preserved. These are previously examined exploratory cohorts; actualpooledsparsitymatching does not establish equal requestallocation or noninferiority. No full-cohort latency claim. All historical results/failedattempts/stoppedscopes remain intact.
