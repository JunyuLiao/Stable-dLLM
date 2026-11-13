# Fresh DiffusionGemma campaign — stage A

Worker brief results/diffusiongemma_fresh_methods_20261113/WORKER_HANDOFF.md
is the method/setup contract, preserved in attempt001/initial_worker_handoff.md.
New implementations only in experiments/diffusiongemma_fresh_20261113/;
no project sparse modules may be read/imported/copied. Native vLLM/model,
upstream FA4 and reservation/scoring/data infrastructure are allowed.

Stage A: native dtype correction for causal buffer corresponding to51994;
source/model/input/import binding and dense native probe (firstcanvas two
repeated requests, cap256 only for qualification, not final8192). Record
native transformed Q/K/V/cache geometry and sampler settings privately;
no scoring and no threshold choice. Independent CPU FP64 equations cover
multiple mandatory64tiles for256canvas, Q128groups, D512, GQA, ties,
invalid rows/support, prior-call Cgate and cumulative omitted mass bound.

Final planned scope ninearmsx(AIME90+HE164)=2286requests, thinkingON8192,
GLOBAL5/11/17/23/29only, LOCAL/prefill/commitdense. Uniformr4call1/5/9,
no sticky/carry, currentmaskordinaryattention everycall. Full/PIECEWISE/allkept
controls fresh. Allthresholds independent6requestcountonly max10candidates,
48–52%GLOBALtiletargetincludingmandatorysupport, finalmissesretained.
Qualification/profiling/optimization/finalsourcefreeze precede finalcalibration.
No remote push. Reservationpersists900shealth; releaseafterauditsandreport.

## 2026-11-13 native runtime amendment before final calibration

Default native Inductor compiled execution is not cross-process reproducible
on this environment: identical initialcanvas/RNG/900parameterfingerprints/
layer0attention, but firstlayer1inputs diverge and firstlogitsrelativeL2.1299.
Eager diagnostic26FFNboundaries/firstrequestoutputs match. FixedBLAS/hash
andnativecustomopsall didnotrepairInductor. Batch-invariantoptionforcesFA2
and wascancelledbeforegeneration; it is not a final runtime.

Selected prospective runtime: VLLM_COMPILE mode3, backend='eager', custom_ops
['all'], actual FULL orPIECEWISE CUDAgraphs, FA4, int32causal-bufferfix,
6GiBKVcache,context12288,batch1. This is not enforce_eager and doesnotchange
native sampling/acceptance/re-noising/EOS/stopping. Four native requests in
2freshprocesses match every per-call RNG/canvas/logit fingerprint and complete
outputs/callcounts. Requalify FULL/PIECEWISE/allkept/sixmethods andtiming under
this new numericalidentity before finalsourcefreeze. Historical/default
Inductor comparisons are development evidence only; do notpooltimings orclaim
unchangednative numericalruntime. Failure artifacts remain immutable.
