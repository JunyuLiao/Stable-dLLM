# Run notes and deviations (Gate 5 Stage 0)

- **Amendment 001:** DiffusionGemma timing check repeated with compiled kernels (`probe/attempt001/timing/dg_settled.jsonl`). The first pass had 1 to 14 compiles inside 6 of 16 requests.
- **SDAR and LLaDA timing:** their runner does not count compiles, and the first Stable-dLLM request on each looks slow (132 and 222 ms per step). The projection therefore uses the
  Stable-dLLM to dense ratio of Gate 2J (150 paired items per model), not the ratio from this probe. The probe's median is stored beside it.
- **Scorer smoke:** the first run deadlocked (forked math workers inherited the sandbox pipes) and was stopped. Workers are now spawned. A second run failed one math case; the grader now reads
  the last `\boxed{}`. Both changes predate the protocol freeze and any model output.
- **After scoring, nothing in the scorers was changed.** Failed DiffusionGemma programs were rerun with no memory limit, under Python 3.11, and with ordinary stdin. Only the stdin case differed.
- **LiveCodeBench counts:** the handoff's "v6 2024-08..2025-05 = 175" is the v6-minus-v5 increment. The probe's 15 items come from that increment.
- **LLaDA AIME items:** the first five of the interleaved list, three of 2024 and two of 2025.
- **Clocks:** not locked. The GPU ran at up to 1980 MHz, so these seconds are for budgeting and are not comparable with 1755 MHz speed results.
- **Queue:** the lease was taken after two clean checks 60 s apart, between two jobs of a groupmate's queue; their next job waited about 1.5 h. Another session of this project took its own
  lease about a minute after our verified release.
