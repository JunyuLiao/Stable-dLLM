# Gate 1.5 tail compensation diagnostic

Attempt002 used the host H100 and the prescribed private MPS reservation. Stage 0 GPU parity passed for both model geometries. Forward FA4 LSE matched the FP32 natural-log reference with maximum absolute error `1.91e-6`; the independent scale probe confirmed that `softmax_scale` is absorbed. Timed captures and timed compiles were zero.

Filter 1 was not run. The workspace contained no exact saved-state tensors for the mandated 10 exposed LLaDA RULER4K-97% prompts and 3 exposed DiffusionGemma GW-45K-B64 graphs. AIME, HumanEval, RULER128K, and synthetic states were deliberately excluded rather than relabeled as the required cohorts. No causal or trajectory claim is made.

Filter 2 measured fresh operator controls. At native GW-45K shape, dense FA4 was `1839.272 us` for L=46080. Exact Mass @ B64 was `4376.506 us` per four-call r4 cycle and Exact Mass @ 2B was `5959.084 us`. At L=131072, dense FA4 was `5212.449 us`, Exact Mass @ B102 was `9749.915 us`, and Exact Mass @ 2B was `12323.925 us`. These are controls only. No tail estimator was timed because Filter 1 did not nominate a survivor.

The diagnostic therefore answers the FA4 convention question and refresh-control economics, while leaving the tail-compensation hypothesis unresolved. Filter 1 must resume only after the exact exposed state binding is available.

GPU release record status is `released`.
