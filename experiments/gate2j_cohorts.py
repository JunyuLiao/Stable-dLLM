"""Gate 2J (D-094) Stage 0 (CPU): the unseen multi-block LongBench v1 confirmation cohort, plus the loaders of every
Stage 2 panel. Never prints prompts, gold, token ids or text; per-item artifacts stay in mode-0700 ``private/``.

``lbv1_conf``: public ``THUDM/LongBench`` v1 ``data.zip`` (cached by Gate 2E, read-only), official templates, output
caps and metrics. Label-free selection per task: the first 40 items in file order that (a) are not one of the 42 Gate 2E
dev items and (b) have an LLaDA2.2 chat-rendered length in ``[8192, 32768 - cap - 64]``; all qualifying items when a
task has fewer than 40. SDAR and LLaDA use the official chat template, DiffusionGemma the non-thinking rule of Gate 2E
(``enable_thinking=False`` + empty thought block) on the first 25 items of its four tasks. Order: round-robin by task.
Zero overlap with Gate 2E dev is asserted on item ids and on SHA-256 of the prompt text and of the rendered ids.

``dg_gw90k_parents`` (Priority 4) is rendered only after the Stage 1 lock, by ``load_parents``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2j_common as c  # noqa: E402

N_PER, N_DG = 40, 25
LEN_LO, LEN_HI = 8192, 32768
FAMILY = {"gov_report": "summ", "multi_news": "summ", "qmsum": "summ", "lcc": "code", "repobench-p": "code"}
MANIFEST = c.COHORTS / "lbv1_confirmation_manifest.json"


def hsh(text):
    return hashlib.sha256(text.encode()).hexdigest()


def round_robin(rows, tasks, per):
    by = {t: [r for r in rows if r["task"] == t][:per] for t in tasks}
    return [by[t][i] for i in range(per) for t in tasks if i < len(by[t])]


def llada_lengths(task):
    """item id -> LLaDA2.2 chat-rendered prompt length of every item of one task file (worker process)."""
    import zipfile
    from experiments import gate2e_cohorts as co
    rt, toks = co.tokenizers()
    with zipfile.ZipFile(co.LBV1_ZIP) as z:
        name = next(n for n in z.namelist() if Path(n).stem == task and n.endswith(".jsonl") and "/._" not in n)
        objs = [json.loads(x) for x in z.read(name).decode().splitlines() if x.strip()]
    return {f"{task}/{o['_id']}": len(rt.encode(toks["llada"], co.lbv1_prompt(task, o), "")) for o in objs}


def cmd_prepare(args):
    os.umask(0o077)
    for d in (c.PRIVATE, c.RENDERED, c.PRIVATE_CACHE):
        c.private_dir(d)
    os.environ["HF_MODULES_CACHE"] = str(c.PRIVATE_CACHE / "hf_modules")
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import zipfile
    from transformers import AutoTokenizer
    from experiments import gate2e_cohorts as co
    from experiments import gate2s2_common as s2
    rt, toks = co.tokenizers()
    toks["dg"] = AutoTokenizer.from_pretrained(str(s2.MODEL), local_files_only=True)
    maxlen = json.loads((co.LB / "config/dataset2maxlen.json").read_text())
    dev_dir = c.GATE2E / "private/cohorts"
    dev = {m: json.loads((dev_dir / f"lbv1_dev.{m}.json").read_text()) for m in ("sdar", "llada", "dg")}
    dev_ids, dev_text = {r["id"] for r in dev["llada"]}, {hsh(r["prompt"]) for r in dev["llada"]}
    dev_ids_sha = {r["input_sha256"] for rows in dev.values() for r in rows}
    assert len(dev_ids) == 42 and len(dev_text) == 42
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(len(c.LBV1_TASKS)) as pool:                     # one CPU process per task
        lens = dict(zip(c.LBV1_TASKS, pool.map(llada_lengths, c.LBV1_TASKS)))
    picked, gold, scanned, seen = [], {}, {}, set()
    with zipfile.ZipFile(co.LBV1_ZIP) as z:
        names = {Path(n).stem: n for n in z.namelist() if n.endswith(".jsonl") and "/._" not in n}
        for task in c.LBV1_TASKS:
            cap, n, skipped_dev, in_range = int(maxlen[task]), 0, 0, 0
            objs = [json.loads(x) for x in z.read(names[task]).decode().splitlines() if x.strip()]
            for obj in objs:
                rid, text = f"{task}/{obj['_id']}", co.lbv1_prompt(task, obj)
                if rid in dev_ids or hsh(text) in dev_text:
                    skipped_dev += 1
                    continue
                if hsh(text) in seen or not LEN_LO <= lens[task][rid] <= LEN_HI - cap - 64:
                    continue
                in_range += 1
                if n < N_PER:
                    seen.add(hsh(text))
                    picked.append(dict(id=rid, task=task, family=FAMILY[task], cap=cap, _text=text))
                    gold[rid] = dict(task=task, answers=list(obj["answers"]), all_classes=obj.get("all_classes"))
                    n += 1
            scanned[task] = dict(selected=n, qualifying=in_range, file_items=len(objs), dev_items_excluded=skipped_dev,
                                 cap=cap)
    pub = dict(gate="2J", stage="0_lbv1_confirmation", utc=c.utc(), **c.git_identity(), label="unseen",
               source=dict(dataset="THUDM/LongBench v1 data.zip (public)", sha256=c.sha(co.LBV1_ZIP)),
               templates_sha256=c.sha(co.LB / "config/dataset2prompt.json"),
               maxlen_sha256=c.sha(co.LB / "config/dataset2maxlen.json"), metrics_sha256=c.sha(co.LB / "metrics.py"),
               selection=f"first {N_PER} non-dev items per task in file order with LLaDA2.2 chat-rendered length in "
                         f"[{LEN_LO}, {LEN_HI} - cap - 64]; label-free", scanned=scanned, cohorts={})
    overlap = dict(item=len({r["id"] for r in picked} & dev_ids), prompt_sha256=len(seen & dev_text), input_sha256=0)
    for model in ("sdar", "llada", "dg"):
        order = round_robin(picked, c.DG_LBV1_TASKS, N_DG) if model == "dg" else \
            round_robin(picked, c.LBV1_TASKS, N_PER)
        rows = []
        for r in order:
            ids = co.dg_ids(toks["dg"], r["_text"]) if model == "dg" else rt.encode(toks[model], r["_text"], "")
            row = dict(id=r["id"], cohort="lbv1", task=r["task"], family=r["family"], budget=r["cap"], seed=42,
                       ids=list(ids), input_sha256=hsh(json.dumps(list(ids))))
            if model == "llada":
                row.update(prompt=r["_text"], answer_prefix="")
            rows.append(row)
        overlap["input_sha256"] += len({r["input_sha256"] for r in rows} & dev_ids_sha)
        data, path = json.dumps(rows).encode(), c.RENDERED / f"lbv1_conf.{model}.json"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        size = [len(x["ids"]) for x in rows]
        pub["cohorts"][model] = dict(
            n=len(rows), per_task={t: sum(x["task"] == t for x in rows) for t in dict.fromkeys(x["task"] for x in rows)},
            prompt_tokens=dict(min=min(size), median=statistics.median(size), max=max(size)),
            file_sha256=hashlib.sha256(data).hexdigest(), order_tasks=[x["task"] for x in rows],
            order_item_keys=[c.item_key(model, x["id"]) for x in rows])
        print("lbv1_conf", model, len(rows), min(size), statistics.median(size), max(size), flush=True)
    gpath = c.RENDERED / "lbv1_conf.gold.json"
    gpath.write_bytes(json.dumps(gold).encode())
    gpath.chmod(0o600)
    assert not any(overlap.values()), overlap
    pub["overlap_with_gate2e_dev"] = overlap
    c.write_public(MANIFEST, pub)
    print(json.dumps(scanned), json.dumps(overlap))


def load_lbv1(model):
    """Rows with private gold; the render digest is checked against the frozen manifest."""
    c.unseen_guard(f"{model}_lbv1_unseen")
    man, path = c.read(MANIFEST)["cohorts"][model], c.RENDERED / f"lbv1_conf.{model}.json"
    assert c.sha(path) == man["file_sha256"], "render drifted from its manifest"
    gold = json.loads((c.RENDERED / "lbv1_conf.gold.json").read_text())
    rows = json.loads(path.read_text())
    for i, r in enumerate(rows):
        r.setdefault("prompt", "")
        r.setdefault("answer_prefix", "")
        r.update(_idx=i, item_key=c.item_key(model, r["id"]), stratum=r["task"], max_tokens=int(r["budget"]),
                 _gold=gold[r["id"]])
    return rows


def lbv1_score(task, prediction, gold):
    """Official per-item score x100; ``qmsum`` uses the same official Rouge-L metric as ``gov_report``."""
    from experiments import gate2e_cohorts as co
    return co.lbv1_score("gov_report" if task == "qmsum" else task, prediction, gold)


def load_parents():
    """The 38 sealed 90k/parents rows (Priority 4, after the Stage 1 lock only), checked against the sealed
    inventory's id and input commitments. Only 90k/parents rows are retained; no other stratum's token file is opened."""
    c.unseen_guard(c.PARENTS_PANEL)
    from experiments import gate2s2_common as s2
    from experiments.diffusiongemma_graphwalks_20261121.prepare import digest, json_bytes
    from experiments.diffusiongemma_graphwalks_20261121.runner import request_seed
    inv = c.read(s2.SEALED_INVENTORY)["graphwalks"]
    assert c.sha(s2.GW_RESERVE) == inv["source_manifest_sha256"]
    rows = [r for r in c.read(s2.GW_RESERVE) if r["bin"] == "90k" and r["problem_type"] == "parents"]
    want = inv["strata"]["90k/parents"]
    assert len(rows) == 38 == want["untouched_rows"]
    assert s2.id_commitment(sorted(r["id"] for r in rows)) == want["untouched_id_commitment"]
    assert s2.id_commitment(r["input_sha256"] for r in rows) == want["untouched_input_sha256_commitment"]
    out, golds = [], {}
    os.environ["GATE0_SEED_CONTEXT"] = "GraphWalks"
    for i, r in enumerate(sorted(rows, key=lambda x: int(x["id"].split("-")[1]))):
        p = s2.GW_RESERVE_PREP / "private" / f"{r['id']}.json"
        if not p.exists():                                            # attempt003 kept the manifest; same rule as Gate 2S-2
            p = s2.GW_ROOT / "preparation/attempt002/rendered/private" / f"{r['id']}.json"
        tokens = json.loads(p.read_text())
        assert digest(json_bytes(tokens)) == r["input_sha256"] and len(tokens) == r["prompt_tokens"]
        assert len(tokens) + s2.GW_CAP + s2.RESERVE <= s2.CONTEXT
        gp = p.parent / "gold.json"
        if gp not in golds:
            golds[gp] = c.read(gp)
        out.append(dict(id=r["id"], _idx=i, item_key=c.item_key("dg", r["id"]), task="parents", stratum="90k/parents",
                        seed=request_seed(r["id"], 42), max_tokens=s2.GW_CAP, budget=s2.GW_CAP, _tokens=tokens,
                        gold=golds[gp][r["id"]]))
    golds.clear()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("prepare",))
    cmd_prepare(ap.parse_args())
