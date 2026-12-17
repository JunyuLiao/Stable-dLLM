"""Gate 2S-4 (D-070) Stage 0B (CPU): read-only binding of the frozen Gate 2S-2 ``dg_lbv2_strat60`` cohort and
verification of Gate 2S-2's completed prefix. Never prints prompts, gold, token IDs or generated text.

``python experiments/gate2s4_cohorts.py bind`` writes:

* ``cohorts/cohort_binding.json``: the Gate 2S-2 private render's sha256, which must equal the frozen Gate 2S-2
  manifest; 60 rows with 20/20/20 strata, interleaved s0, m0, l0, ...; the clean subset = the first 30 rows (10/10/10);
  cap 8192, thinking on; per-row token-file digests re-checked; the ordered public item keys;
* ``stage0/prefix_verification.json``: Gate 2S-2 ``dense_full_fix51994`` 60/60 audit + 30/30 clean (items 0..29),
  and ``allkept_fa4`` / ``em:2`` / ``geo@90`` / ``geo@95`` exactly items 0..40. Every private output shard matches its
  public record digest. The 16 real first-refresh keep maps (items 0..15) exist for each map arm.

``load()`` / ``tokens_of()`` / ``load_gold()`` delegate to ``gate2s2_cohorts`` (read-only; digest asserted).
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2s4_common as c  # noqa: E402


def load():
    from experiments import gate2s2_cohorts as co
    rows = co.load(c.PANEL)
    assert len(rows) == c.N_ITEMS
    return rows


def load_gold():
    from experiments import gate2s2_cohorts as co
    assert c.read(c.PROTOCOL).get("status") == "frozen", "gold before the Gate 2S-4 protocol freeze"
    return {r["item_key"]: r["gold"] for r in co.load(c.PANEL, gold=True)}


def tokens_of(row):
    from experiments import gate2s2_cohorts as co
    return co.tokens_of(row)


def check_order(rows):
    """Interleaved s0, m0, l0, s1, ... with 20/20/20 strata; clean subset = first 30 (10/10/10)."""
    strata = [r["length"] for r in rows]
    assert strata == [c.BUCKETS[i % 3] for i in range(len(rows))], "not interleaved s, m, l"
    assert Counter(strata) == {b: 20 for b in c.BUCKETS}
    assert [bool(r.get("clean_subset")) for r in rows] == [i < 30 for i in range(len(rows))]
    assert Counter(strata[:30]) == {b: 10 for b in c.BUCKETS}
    assert all(r["budget"] == 8192 for r in rows)
    return dict(strata=dict(Counter(strata)), clean30=dict(Counter(strata[:30])))


def verify_prefix(rows):
    from experiments.diffusiongemma_graphwalks_20261121.prepare import digest, json_bytes
    keys = [r["item_key"] for r in rows]
    out = dict(arms={})
    expected = {c.DENSE_FULL: set(keys)}
    for a in c.STAGE1_ARMS:
        expected[a] = set(keys[:c.PREFIX_N])
    for a, want in expected.items():
        recs = c.g2s2_records("audit", a)
        have = set(recs)
        bad = []
        for k in sorted(have):
            ids = c.read(c.G2S2_SHARDS / "audit" / c.arm_dir(a) / f"{k}.json")["output_ids"]
            if len(ids) != recs[k]["T"] or digest(json_bytes(ids)) != recs[k]["output_sha256"]:
                bad.append(recs[k]["idx"])
        idx = sorted(recs[k]["idx"] for k in have)
        out["arms"][a] = dict(n=len(have), idx_min=min(idx), idx_max=max(idx), exact_expected_set=have == want,
                              shard_digest_mismatches=bad,
                              nonfinite=sum(r.get("nonfinite_layer_calls", 0) for r in recs.values()))
    clean = c.g2s2_records("clean", c.DENSE_FULL)
    audit = c.g2s2_records("audit", c.DENSE_FULL)
    out["dense_full_clean30"] = dict(
        n=len(clean), exact_items_0_29=set(clean) == set(keys[:30]),
        clean_equals_audit=sum(c.same_trajectory(clean[k], audit[k]) for k in clean))
    maps = {}
    for a in c.MAP_ARMS:
        d = c.G2S2_REAL_MAPS / c.PANEL / c.arm_dir(a) / "private"
        files = sorted(p.stem[len("masks_"):] for p in d.glob("masks_*.pt"))
        maps[a] = dict(n=len(files), items_0_15=set(files) == set(keys[:c.REAL_MAP_ITEMS]))
    out["real_maps"] = maps
    out["passed"] = all(v["exact_expected_set"] and not v["shard_digest_mismatches"] and v["nonfinite"] == 0
                        for v in out["arms"].values()) and out["dense_full_clean30"]["exact_items_0_29"] and \
        out["dense_full_clean30"]["clean_equals_audit"] == 30 and \
        all(m["n"] == c.REAL_MAP_ITEMS and m["items_0_15"] for m in maps.values())
    return out


def cmd_bind(args):
    os.umask(0o077)
    ro = c.assert_read_only()
    man = c.read(c.G2S2_MANIFEST)["cohorts"][c.PANEL]
    file_sha = c.sha(c.G2S2_COHORT)
    assert file_sha == man["file_sha256"], "Gate 2S-2 render drifted from its frozen manifest"
    rows = load()
    order = check_order(rows)
    for r in rows:
        toks = tokens_of(r)                       # digest asserted inside gate2s2_cohorts.tokens_of
        assert len(toks) == r["prompt_tokens"] and len(toks) + r["budget"] + 512 <= 131072
        c.sealed_guard(r["token_file"])
    plens = {b: [r["prompt_tokens"] for r in rows if r["length"] == b] for b in c.BUCKETS}
    allp = [r["prompt_tokens"] for r in rows]
    binding = dict(
        gate="2S-4", panel=c.PANEL, label=c.LABEL, utc=c.utc(), **c.git_identity(),
        source="Gate 2S-2 frozen private render (read-only)",
        source_manifest=str(c.G2S2_MANIFEST.relative_to(c.REPO)), source_manifest_sha256=c.sha(c.G2S2_MANIFEST),
        file_sha256=file_sha, manifest_file_sha256=man["file_sha256"], gold_sha256=man["gold_sha256"],
        n=len(rows), order_rule="interleaved s0, m0, l0, s1, ...; the first 30 = pre-registered clean subset",
        **order, order_item_keys=[r["item_key"] for r in rows], order_strata=[r["length"] for r in rows],
        prompt_tokens={b: dict(min=min(v), max=max(v), median=sorted(v)[len(v) // 2]) for b, v in plens.items()},
        prompt_tokens_mean=sum(allp) / len(allp), cap=8192, thinking=True, seed_law=man["seed_law"],
        read_only_unchanged=ro["unchanged"])
    assert binding["order_item_keys"] == man["order_item_keys"]
    c.write_public(c.COHORTS / "cohort_binding.json", binding, exist_ok=True)
    pv = verify_prefix(rows)
    pv.update(gate="2S-4", utc=c.utc(), source=str(c.G2S2_STAGE5.relative_to(c.REPO)))
    c.write_public(c.S0 / "prefix_verification.json", pv, exist_ok=True)
    print("bound", c.PANEL, len(rows), json.dumps(order), "prefix passed", pv["passed"])
    if not pv["passed"]:
        raise SystemExit("Gate 2S-2 prefix verification failed")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("bind")
    args = ap.parse_args(argv)
    {"bind": cmd_bind}[args.cmd](args)


if __name__ == "__main__":
    main()
