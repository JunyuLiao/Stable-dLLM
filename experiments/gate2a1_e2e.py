"""Gate 2A-1 (D-060) Stage 3B: the frozen Gate 3 CUDA-graphed full-model E2E serving suite
(``experiments/gate3_e2e_suite.py``, imported read-only) fed with REAL LongBench-v2 keep maps and measured rates.

Only runtime attribute binding, no file modified:

* ``gate3_common`` study / lease / private / cutoff constants -> the Gate 2A-1 study (``S1`` stays the read-only Gate 3
  kernel-adoption directory); its sealed guard -> the Gate 2A-1 guard (LongBench-v2 is the unblinded cohort here).
* ``LEAVES``: ``primal@95`` / ``primal@90`` -> the Gate 2A-1 ``geo:2:disc=fast@95`` / ``@90`` arm directories of the
  LongBench-v2 stage (their ``records.jsonl`` give the measured refresh fraction f, N/C and N_req).
* ``real_maps``: the first full 36-layer (SDAR) / 20-layer (LLaDA) refresh event of each of the first 16 cohort items
  recorded in ``private/real_maps/<model>/`` (``gate1_16_e2e.ragged_batch`` placement, longest request first).
* ``CONFIGS``: SDAR {1, 4, 8} x 32K real; LLaDA {1, 4} x 128K real + 8 x 64K synthetic Primal-budget maps (8 x 128K
  K/V + weights exceed 80 GB; labelled ``synthetic`` in every row, rates still the measured LongBench-v2 ones).

Usage (under the lease): ``gate2a1_e2e.py <sdar|llada> <output> [--rounds 21 --repeats 10 --lock 1755]``.
"""
import argparse
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2a1_common as c  # noqa: E402

STAGE = {"sdar": c.S1, "llada": c.S2 / "unseen108"}
CONFIGS = {"sdar": [(1, 32768, "real"), (4, 32768, "real"), (8, 32768, "real")],
           "llada": [(1, 131072, "real"), (4, 131072, "real"), (8, 65536, "synthetic")]}


def first_events(mapdir, layers, limit=16):
    """``gate1_16_e2e.first_events`` over ``private/real_maps/<model>/<arm>/masks_*.pt`` (first ``limit`` items)."""
    import torch
    out = {}
    for f in sorted(Path(mapdir).glob("masks_*.pt"))[:limit]:
        masks = torch.load(f)
        first = masks[:layers]
        if len(first) == layers and len({m["layer"] for m in first}) == layers and \
                len({m["length"] for m in first}) == 1:
            out[f.stem[len("masks_"):]] = dict(length=first[0]["length"], m0=first[0]["m0"],
                                               maps=[m["keep"].bool() for m in first])
    if not out:
        raise FileNotFoundError(f"no complete {layers}-layer first refresh events under {mapdir}")
    return out


def repoint(model):
    from experiments import gate3_common as g3
    from experiments import gate3_e2e_suite as es
    g3.STUDY, g3.LEASE, g3.PRIVATE, g3.PRIVATE_CACHE = c.STUDY, c.LEASE, c.PRIVATE, c.PRIVATE_CACHE
    g3.S3, g3.FINAL, g3.QUEUE = c.S3, c.FINAL, c.QUEUE
    g3.TARGET_HOURS, g3.WORKER_CUTOFF_HOURS, g3.HARD_CAP_HOURS = c.TARGET_HOURS, c.WORKER_CUTOFF_HOURS, \
        c.HARD_CAP_HOURS
    g3.sealed_guard = c.sealed_guard
    g3.checkpoint = lambda stop_hours=c.WORKER_CUTOFF_HOURS: c.checkpoint(stop_hours)
    g3.lease_hours = lambda: c.lease_hours()
    stage = STAGE[model]
    es.LEAVES = {model: {"primal@95": stage / c.arm_dir(c.PRIMAL + "@95"),
                         "primal@90": stage / c.arm_dir(c.PRIMAL + "@90")}}
    mapdirs = {"primal@95": c.PRIVATE / "real_maps" / model / c.arm_dir(c.PRIMAL + "@95"),
               "primal@90": c.PRIVATE / "real_maps" / model / c.arm_dir(c.PRIMAL + "@90")}

    def real_maps(model_, batch, arms, layers):
        from experiments import gate1_16_e2e as e16
        events = {a: first_events(mapdirs[a], layers) for a in arms}
        maps, meta = e16.ragged_batch(events, batch, layers, order="primal@95")
        return maps, meta["m0"], dict(kind="real recorded LongBench-v2 Primal maps (Gate 2A-1 Stage 1/2A, first 16 "
                                           "cohort items)", **meta)
    es.real_maps = real_maps
    es.CONFIGS = {model: CONFIGS[model]}
    return es


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=c.MODELS)
    ap.add_argument("output")
    ap.add_argument("--rounds", type=int, default=21)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--lock", type=int, default=c.LOCK_MHZ)
    ap.add_argument("--skip-parity", action="store_true")
    ap.add_argument("--skip-hygiene", action="store_true")
    args = ap.parse_args(argv)
    c.sealed_guard(args.output)
    assert Path(args.output).resolve().is_relative_to(c.STUDY)
    assert c.read(c.PROTOCOL)["status"] == "frozen"
    es = repoint(args.model)
    ns = argparse.Namespace(model=args.model, output=args.output, rounds=args.rounds, repeats=args.repeats,
                            lock=args.lock, only=None, skip_parity=args.skip_parity, skip_hygiene=args.skip_hygiene,
                            skip_ragged=True)
    es.cmd_suite(ns)


if __name__ == "__main__":
    main()
