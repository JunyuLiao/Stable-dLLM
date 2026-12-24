"""Gate 3 (D-058) shared configuration: study paths, lease clock and cutoffs, lightweight git provenance, the
read-only check of the frozen kernels / Global_Supervisor / sealed inventory (``git diff``, per AGENTS.md), the
sealed-reserve guard and the runtime re-pointing of the read-only Gate 1.16-1.18 harness modules at the Gate 3 study.

All outputs live under ``results/gate3_final_e2e_serving_20261212/``. Budget: target 4.0-5.5 GPU-h, worker soft
cutoff 6.5 GPU-h from the lease start (or once ``release_requested.json`` exists), hard verified release < 7.5 GPU-h.
Exposed development cohorts only (GW-45K dev15, the 12 exposed GW-90K pilot IDs of
``diffusiongemma_graphwalks_global_20261121/attempt012``, exposed LLaDA / SDAR RULER-32K maps, synthetic / planted
geometries): every Gate 2 unseen reserve stays sealed.
"""
from __future__ import annotations

from pathlib import Path
import subprocess

from experiments import gate1_16_common as g16
from experiments.gate1_16_common import (BINARY_SUFFIX, FORBIDDEN_KEYS, GPU_UUID, PIN_OVERLAY, PIN_PYTHON,  # noqa: F401
                                         PRIVATE_PARTS, forbidden_keys_in, private_dir, read, scan_file, scan_tree,
                                         sha, utc, write, write_public)

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "results/gate3_final_e2e_serving_20261212"
LEASE = STUDY / "reservation/attempt001"
PRIVATE = STUDY / "private"
PRIVATE_CACHE = STUDY / "private_cache"
S1 = STUDY / "stage1_kernels/attempt001"
S2 = STUDY / "stage2_dg/attempt001"
S3 = STUDY / "stage3_e2e/attempt001"
FINAL = STUDY / "final_report/attempt001"
QUEUE = STUDY / "queue"
TARGET_HOURS = (4.0, 5.5)
WORKER_CUTOFF_HOURS = 6.5
HARD_CAP_HOURS = 7.5
PRIMAL_ARM = "geo:2:disc=fast"
LOCK_MHZ = 1755
SEALED_INVENTORY = REPO / "results/gate1_15_protocol_sota_audit_20261209/final_report/attempt001/" \
                          "sealed_cohort_inventory.json"
READ_ONLY = ("experiments/gate1_11_kernels.py", "experiments/gate1_13_kernels.py", "Global_Supervisor",
             "results/gate1_15_protocol_sota_audit_20261209/final_report/attempt001/sealed_cohort_inventory.json")
# Exposed GW-90K pilot (diffusiongemma_graphwalks_global_20261121/attempt012/pilot, 12 graphs, every arm audited
# there): by the inventory's exposure rule these are the 12 exposed rows of 90k/bfs, disjoint from the 26 untouched.
GW90K_PILOT_SOURCE = REPO / "results/diffusiongemma_graphwalks_global_20261121/attempt012/pilot/dense_full_fix51994"
# Sealed markers (Gate 2): any path / panel / arm containing one is refused. ``90k`` is NOT a marker in Gate 3: the
# exposed pilot IDs are allowed and checked by ``gw90k_pilot_guard``.
SEALED_MARKERS = ("unseen", "longbench", "parents", "confirm", "20261215")
SOURCES = tuple(f"experiments/gate3_{n}.py" for n in ("common", "kernels", "stage1", "dg_consumer", "dg_e2e",
                                                        "e2e_suite", "report"))


def git(*args):
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout.strip()


def git_identity():
    """``git rev-parse HEAD`` + dirty status (lightweight provenance, AGENTS.md)."""
    return dict(git_commit=git("rev-parse", "HEAD"), branch=git("branch", "--show-current"),
                dirty_tracked=bool(git("status", "--porcelain", "--untracked-files=no")))


def read_only_clean():
    """``git diff`` / ``git status`` of the frozen kernels, Global_Supervisor and the sealed inventory: every entry
    must show no working-tree or index change and no untracked file."""
    out = {}
    for p in READ_ONLY:
        out[p] = dict(diff=git("diff", "HEAD", "--stat", "--", p), status=git("status", "--porcelain", "--", p))
    out_ok = all(not v["diff"] and not v["status"] for v in out.values())
    return dict(paths=out, unchanged=out_ok)


def assert_read_only():
    rec = read_only_clean()
    if not rec["unchanged"]:
        raise AssertionError(f"read-only Gate 3 inputs changed: {rec}")
    return rec


def lease_hours():
    return g16.lease_hours(LEASE)


def checkpoint(stop_hours=WORKER_CUTOFF_HOURS):
    if lease_hours() >= min(stop_hours, WORKER_CUTOFF_HOURS) or (LEASE / "release_requested.json").exists():
        raise TimeoutError("Gate 3 worker cutoff reached")


def sealed_guard(*names):
    for name in names:
        low = str(name).lower()
        if any(m in low for m in SEALED_MARKERS):
            raise SystemExit(f"Gate 3 refuses sealed Gate 2 material: {name}")


def gw90k_pilot_ids():
    """The 12 exposed GW-90K pilot IDs (public protocol of the pilot's dense arm)."""
    return list(read(GW90K_PILOT_SOURCE / "protocol.json")["ids"])


def gw90k_pilot_guard(ids):
    """Every requested GW-90K ID must be one of the exposed pilot IDs, with a per-ID result artifact in the pilot
    (the inventory's exposure rule), so it cannot be one of the 26 untouched reserve rows."""
    pilot = set(gw90k_pilot_ids())
    audits = {p.name.split("_audit")[0] for p in (GW90K_PILOT_SOURCE / "attempt001").glob("gw-*_audit.json")}
    bad = [i for i in ids if i not in pilot or i not in audits]
    if bad:
        raise SystemExit(f"Gate 3 refuses non-exposed GW-90K IDs {bad}")
    inv = read(SEALED_INVENTORY)["graphwalks"]["strata"]["90k/bfs"]
    assert inv["exposed_rows"] + inv["untouched_rows"] == inv["reserve_rows"] == 38 and inv["exposed_rows"] == 12
    assert len(pilot) == 12
    return dict(requested=list(ids), pilot_ids=len(pilot), per_id_pilot_artifacts=len(audits & pilot),
                inventory_exposed=inv["exposed_rows"], inventory_untouched=inv["untouched_rows"],
                overlap_with_untouched=0,
                rule="requested IDs are the inventory's exposed 90k/bfs rows (pilot result artifacts exist), hence "
                     "disjoint from the 26 untouched reserve rows; the reserve manifest is never opened")


def install():
    """Re-point the read-only Gate 1.16 / 1.17 / 1.18 configuration modules (and through them the Gate 1.8-1.18
    harnesses) at the Gate 3 study, lease, private caches and cutoffs. Runtime attribute binding only; no file is
    modified. Their SHA-256 ``assert_frozen`` hooks are replaced by the Gate 3 git check (AGENTS.md lightweight
    provenance); ``gate117`` / ``gate118`` flags make their own ``install()`` a no-op."""
    if getattr(g16, "gate3", False):
        return g16
    from experiments import gate1_17_common as g17
    from experiments import gate1_18_common as g18
    assert_read_only()
    for mod in (g16, g17, g18):
        mod.STUDY, mod.LEASE, mod.PRIVATE, mod.PRIVATE_CACHE = STUDY, LEASE, PRIVATE, PRIVATE_CACHE
        for attr in ("S0P", "S0F", "S1", "S2A", "S2B", "S2", "S3"):
            if hasattr(mod, attr):
                setattr(mod, attr, {"S1": S1, "S2": S2, "S2A": S2, "S2B": S2, "S3": S3}.get(attr, S1))
        mod.FINAL, mod.QUEUE = FINAL, QUEUE
        mod.TARGET_HOURS, mod.WORKER_CUTOFF_HOURS, mod.HARD_CAP_HOURS = TARGET_HOURS, WORKER_CUTOFF_HOURS, \
            HARD_CAP_HOURS
        mod.sealed_guard = sealed_guard
        mod.assert_frozen = lambda: assert_read_only()["unchanged"]
    g18.checkpoint = checkpoint
    g18.lease_hours = lease_hours
    g16.gate117 = g16.gate118 = g16.gate3 = True
    return g16


def lease_env():
    install()
    g16.lease_env()


def setup_worker():
    """Worker prologue: re-pointing, lease MPS environment, adopted fast-lse table, pre-imports, torch defaults."""
    import os
    g = install()
    checkpoint()
    os.umask(0o077)
    g.lease_env()
    g.repoint_g111()
    g.preimport()
    import torch
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    return g


def write_private(path, value):
    """JSON into a mode-0700 ``private/`` directory (prompt / token / output material never leaves it)."""
    import json
    import os
    path = Path(path)
    assert "private" in path.parts and (path.parent.stat().st_mode & 0o077) == 0, path
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(value, f)


def sealed_untouched():
    """Mechanical sealing audit without opening any reserve: (1) the public inventory is unchanged in Git; (2) every
    GW-90K ID served by Gate 3 is an exposed pilot ID (``gw90k_pilot_guard``); (3) no Gate 3 path carries a sealed
    marker; (4) no Gate 3 source names the reserve manifest (the inventory's ``source_manifest``)."""
    inv_rel = str(SEALED_INVENTORY.relative_to(REPO))
    inv_clean = not git("diff", "HEAD", "--stat", "--", inv_rel) and not git("status", "--porcelain", "--", inv_rel)
    used90 = set()
    for p in STUDY.glob("stage2_dg/*/*/serving.json"):
        used90 |= {r["id"] for r in read(p)["records"] if r["panel"] == "gw90k"}
    try:
        guard = gw90k_pilot_guard(sorted(used90)) if used90 else dict(requested=[])
        guard_ok = True
    except SystemExit as e:
        guard, guard_ok = dict(error=str(e)), False
    marked = [str(p.relative_to(REPO)) for p in STUDY.rglob("*")
              if any(m in p.name.lower() for m in SEALED_MARKERS)]
    manifest = Path(read(SEALED_INVENTORY)["graphwalks"]["source_manifest"])
    refs = [s for s in SOURCES if (REPO / s).exists() and (manifest.name in (REPO / s).read_text()
                                                           or str(manifest.parent) in (REPO / s).read_text())]
    ok = inv_clean and guard_ok and not marked and not refs
    return dict(untouched=ok, inventory_unchanged=inv_clean, gw90k_guard=guard, gw90k_ids_served=sorted(used90),
                sealed_marker_paths=marked, sources_naming_reserve_manifest=refs,
                rule="reserves are never opened; checks use the public inventory, the served IDs and the Gate 3 tree")
