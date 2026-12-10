"""Gate 1.16 Stage 0C capture: real refresh-event snapshots across all 3 models and exposed tasks.

Driver: the frozen Primal ``geo:2:disc=fast`` at each panel's standard budget (its trajectories are the published
ones on LLaDA). At selected refresh events (every GLOBAL layer; canvases ``CANVASES[cell]``; every refresh call 1, 5,
9, ...) the recording policy stores into mode-0700 ``<out>/snapshots/private``:

* ``lm_fast``  the production all-row native-FP8 ``fast_lse`` per-tile log masses ``[U, W, R]`` (DG: the bos phantom
  column already applied, ``W = tiles + 1``) - exactly the selector input of every Dual / Primal arm;
* ``lm_exact`` the exact BF16 GQA per-tile ``lse`` ``[U, tiles, R]`` (Gate 1.8 exact discovery; FP32 accumulation);
* ``bos_logit`` the exact token-0 logit ``[U, R]`` (LLaDA / SDAR ``bos_subtract``; DG phantom source);
* ``layer``, ``canvas``, ``call``, ``length``, ``m0``, ``budget``.

Deviation (disclosed): the handoff lists ``(Q, K, ...)`` snapshots; the exact per-tile ``lse`` is a deterministic
function of the BF16 Q / K and is a sufficient statistic of every allocator metric (all of them read only per-tile
probabilities), so it is stored instead of the 32K-128K-token K cache (~100x smaller). Snapshots are purged after the
Stage 0C decision with SHA-256 receipts. No values, prompts, token ids or generated text are stored.

``python -m experiments.gate1_16_capture <llada|sdar|dg> <panel> <target> <out>``
"""
import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
DRIVER = "geo:2:disc=fast"
CANVASES = {("llada", "ruler32k"): (1, 2), ("llada", "ruler4k"): (1, 3, 5), ("llada", "humaneval"): (1, 8, 16),
            ("sdar", "ruler32k"): (1,), ("sdar", "ruler4k"): (1, 3), ("sdar", "humaneval"): (1, 8, 16),
            ("dg", "graphwalks45k"): (1, 4, 16), ("dg", "humaneval"): (1, 2, 4, 8)}
ITEMS = {("llada", "ruler32k"): 5, ("llada", "ruler4k"): 5, ("llada", "humaneval"): 5, ("sdar", "ruler32k"): 3,
         ("sdar", "ruler4k"): 5, ("sdar", "humaneval"): 5, ("dg", "graphwalks45k"): 3, ("dg", "humaneval"): 5}
RULER_PICK = (("niah_multikey_3", 1), ("niah_single_3", 1), ("cwe", 1), ("vt", 1), ("qa_1", 1))     # Gate 1.12
RULER4K_PICK = (("niah_multikey_3", 1), ("niah_multikey_2", 1), ("cwe", 1), ("vt", 1), ("qa_1", 1))


class _Snap:
    """Mixin buffering snapshot events per request and writing ``snap_<label>_<req>.pt``."""
    snap_dir = None
    snap_label = ""
    snap_canvases = ()
    instances = []

    def reset_request(self):
        super().reset_request()
        if getattr(self, "snap_buf", None):
            self.snap_flush()
        if not hasattr(self, "snap_req"):
            _Snap.instances.append(self)
        self.snap_req = getattr(self, "snap_req", -1) + 1
        self.snap_buf = []

    def snap_flush(self):
        import torch
        if self.snap_buf:
            torch.save(self.snap_buf, Path(self.snap_dir) / f"snap_{self.snap_label}_{self.snap_req:03d}.pt")
        self.snap_buf = []

    def snap_take(self):
        return getattr(self, "dual_canvas", 0) in self.snap_canvases


def llada_sdar_policy(model):
    from experiments import gate1_12_kernels as k12
    from experiments import gate1_16_policy as p16

    class SnapPolicy116(_Snap, p16.Policy116):
        def refresh19(self, layer, q, k, length, mandatory, budget, scale, *, discover, pool_discover=None,
                      instrument=True):
            m0 = mandatory.start
            if instrument and m0 > 0 and self.snap_take():
                lm_fast = self.principled_discovery(layer, q, k, length, m0, scale).detach().float().cpu().clone()
                lm_exact = discover().detach().float().cpu().clone()
                bos = k12.bos_logit_reference(q, k, scale, q.shape[0] // k.shape[0]).float().cpu()
                self.snap_buf.append(dict(kind="snapshot", model=model, layer=int(layer), canvas=int(self.dual_canvas),
                                          call=int(getattr(self, "dual_call", 1)), length=int(length), m0=int(m0),
                                          tiles=int(mandatory.stop), budget=int(budget), lm_fast=lm_fast,
                                          lm_exact=lm_exact, bos_logit=bos))
            return super().refresh19(layer, q, k, length, mandatory, budget, scale, discover=discover,
                                     pool_discover=pool_discover, instrument=instrument)
    return SnapPolicy116


def dg_policy():
    from experiments import gate1_16_policy as p16

    class SnapPolicy116DG(_Snap, p16.Policy116DG):
        def refresh(self, layer, q, length, mandatory, budget, *, kind, call=1, eps=None, discover=None,
                    pool_discover=None, group_discover=None, instrument=True):
            m0 = mandatory.start
            if instrument and m0 > 0 and self.snap_take():
                ext, cols = self.principled_discovery(layer, q, length, mandatory, discover)
                lm_fast = ext[:, :cols.stop].detach().float().cpu().clone()
                lm_exact = discover().detach().float().cpu().clone()
                bos = self.bos_logits(q, discover).detach().float().cpu().clone()
                self.snap_buf.append(dict(kind="snapshot", model="dg", layer=int(layer), canvas=int(self.dual_canvas),
                                          call=int(call), length=int(length), m0=int(m0), tiles=int(mandatory.stop),
                                          budget=int(budget), lm_fast=lm_fast, lm_exact=lm_exact, bos_logit=bos,
                                          nquery=int(q.shape[1])))
            return super().refresh(layer, q, length, mandatory, budget, kind=kind, call=call, eps=eps,
                                   discover=discover, pool_discover=pool_discover, group_discover=group_discover,
                                   instrument=instrument)
    return SnapPolicy116DG


def pick(rows, plan):
    chosen = []
    for task, n in plan:
        chosen += [r for r in rows if r["task"] == task][:n]
    return chosen


def receipt(out, snapdir, label, extra):
    from experiments import gate1_16_common as g
    files = sorted(Path(snapdir).glob("snap_*.pt"))
    rec = dict(status="complete", label=label, driver_arm=DRIVER, **extra,
               files={f.name: dict(sha256=g.sha(f), bytes=f.stat().st_size) for f in files},
               snapshot_dir=str(Path(snapdir).relative_to(REPO)),
               contents="per refresh event: production fast_lse log masses, exact BF16 per-tile lse, exact BOS "
                        "logit, layer / canvas / call / length / m0 (no values, prompts, token ids or text)")
    g.write(Path(out) / "capture_receipt.json", rec)
    print(label, "snapshot files", len(files), flush=True)


def capture_llada(args, snapdir):
    from experiments import gate1_16_llada_runner as r16
    cls = llada_sdar_policy("llada")
    cls.snap_dir, cls.snap_label, cls.snap_canvases = snapdir, f"llada_{args.panel}", CANVASES[("llada", args.panel)]
    r16.POLICY_CLASS = cls

    def rows_hook(r8):
        if args.panel == "humaneval":
            return
        original = r8.ruler_rows
        plan = RULER_PICK if args.panel == "ruler32k" else RULER4K_PICK

        def subset(panel):
            rows, gold, capacity, input_sha, expected = original(panel)
            assert len(rows) == expected
            chosen = pick(rows, plan)
            assert len(chosen) == len(plan)
            return chosen, gold, capacity, input_sha, len(chosen)
        r8.ruler_rows = subset
    ns = argparse.Namespace(panel=args.panel, target=args.target, output=Path(args.out) / "driver", arms=[DRIVER],
                            mode="screen", record_masks=0, stop_hours=11.5,
                            limit=ITEMS[("llada", "humaneval")] if args.panel == "humaneval" else 0)
    r16.run(ns, rows_hook)


def capture_sdar(args, snapdir):
    from experiments import gate1_14_sdar_runner as r14
    from experiments import gate1_16_sdar_runner as s16
    cls = llada_sdar_policy("sdar")
    cls.snap_dir, cls.snap_label, cls.snap_canvases = snapdir, f"sdar_{args.panel}", CANVASES[("sdar", args.panel)]
    s16.POLICY_CLASS = cls
    n = ITEMS[("sdar", args.panel)]
    if args.panel != "humaneval":
        load = r14.load_rows
        plan = (RULER_PICK if args.panel == "ruler32k" else RULER4K_PICK)[:n]

        def load_pick(panel):
            rows, sha_ = load(panel)
            chosen = pick(rows, plan)
            assert len(chosen) == len(plan), [r["task"] for r in rows][:30]
            return chosen, sha_
        r14.load_rows = load_pick
        limit = 0
    else:
        limit = n
    ns = argparse.Namespace(panel=args.panel, target=args.target, output=Path(args.out) / "driver", arms=[DRIVER],
                            mode="audit", clean_limit=0, record_masks=0, limit=limit, stop_hours=11.5)
    s16.run(ns)


def capture_dg(args, snapdir):
    from experiments import gate1_16_dg_runner as d16
    cls = dg_policy()
    cls.snap_dir, cls.snap_label, cls.snap_canvases = snapdir, f"dg_{args.panel}", CANVASES[("dg", args.panel)]
    d16.POLICY_CLASS = cls
    sys.argv = [sys.argv[0], args.panel, str(args.target), str(Path(args.out) / "driver"), "--arms", DRIVER,
                "--mode", "screen", "--limit", str(ITEMS[("dg", args.panel)])]
    d16.guard(sys.argv[1:], allow_limit=True)
    d16.run()


def main():
    from experiments import gate1_16_common as g
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", choices=("llada", "sdar", "dg"))
    ap.add_argument("panel")
    ap.add_argument("target", type=int)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    g.sealed_guard(args.panel, args.out)
    if (args.model, args.panel) not in CANVASES:
        raise SystemExit(f"no capture plan for {args.model} {args.panel}")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    snapdir = g.private_dir(args.out / "snapshots" / "private")
    try:
        {"llada": capture_llada, "sdar": capture_sdar, "dg": capture_dg}[args.model](args, snapdir)
    finally:
        for inst in _Snap.instances:
            inst.snap_flush()
    receipt(args.out, snapdir, f"{args.model}_{args.panel}",
            dict(model=args.model, panel=args.panel, target=args.target, canvases=list(CANVASES[(args.model,
                 args.panel)]), items=ITEMS[(args.model, args.panel)]))


if __name__ == "__main__":
    main()
