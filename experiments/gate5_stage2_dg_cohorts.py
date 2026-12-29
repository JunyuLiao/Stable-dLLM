"""Gate 5 Stage 2 — Lease 2 Phase A (CPU only): render 100% official unfiltered ``dg_math500`` (500 items) and
``dg_longbench_v1`` (3,750 items) into ``private/cohorts/`` (``chmod 700``) and write public sanitized manifests.

CRITICAL LOCKS:
* ``dg_math500`` (500): ``enable_thinking=True``, ``max_new_tokens=16384``, identical prompt template to Stage 0.
* ``dg_longbench_v1`` (3,750): ``enable_thinking=False`` with frozen Stage 1B ``chat_no_prefill`` (DO NOT append
  ``<|channel>thought\\n<channel|>``), standard middle-truncation to ``131072 - max_gen``, official
  ``dataset2maxlen.json`` caps.
"""
from __future__ import annotations

import os
if "CUDA_VISIBLE_DEVICES" not in os.environ and __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse  # noqa: E402
from collections import Counter  # noqa: E402
import glob  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402
import zipfile  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments import gate5_stage2_dg_common as c  # noqa: E402

BOXED = "Please reason step by step, and put your final answer within \\boxed{}."
MANIFEST = c.COHORTS / "lease2_cohort_manifest.json"
MATH_PRIVATE = c.PRIVATE / "cohorts/dg_math500.json"
MATH_GOLD = c.PRIVATE / "cohorts/dg_math500.gold.json"
LBV1_PRIVATE = c.PRIVATE / "cohorts/dg_longbench_v1.json"
LBV1_GOLD = c.PRIVATE / "cohorts/dg_longbench_v1.gold.json"


def find_lb_zip() -> Path:
    matches = sorted(glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/datasets--THUDM--LongBench/snapshots/*/data.zip"
    )))
    if not matches:
        raise FileNotFoundError("THUDM/LongBench data.zip not found in ~/.cache/huggingface/hub")
    return Path(matches[0])


def load_dg_tokenizer():
    from transformers import AutoTokenizer
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_MODULES_CACHE=str(c.private_dir(c.PRIVATE_CACHE) / "hf_modules"))
    return AutoTokenizer.from_pretrained(str(c.MODEL), local_files_only=True)


def flat(ids) -> list[int]:
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(x) for x in ids]


def render_dg_chat(tok, text: str, *, thinking: bool) -> list[int]:
    """Canonical DiffusionGemma chat rendering.

    * ``thinking=True`` (``dg_math500``): official ``enable_thinking=True`` (matches Stage 0).
    * ``thinking=False`` (``dg_longbench_v1``): frozen Stage 1B ``chat_no_prefill`` — strictly NO manual
      ``<|channel>thought\\n<channel|>`` prefill appended!
    """
    msgs = [{"role": "user", "content": text}]
    ids = flat(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, enable_thinking=thinking))
    if not thinking:
        assert ids[-len(c.DG_EMPTY_THOUGHT_IDS):] != c.DG_EMPTY_THOUGHT_IDS, (
            "chat_no_prefill must NOT end with empty-thought token ids"
        )
    return ids


def middle_truncate_fit(tok, text: str, render_fn, limit: int) -> tuple[list[int], int, bool]:
    """Official middle truncation to ``limit`` tokens: keep first & last halves of raw tokens when exceeding limit."""
    ids = render_fn(text)
    n0 = len(ids)
    if n0 <= limit:
        return ids, n0, False
    raw = tok.encode(text, add_special_tokens=False)
    budget = limit - (n0 - len(raw)) - 8
    for _ in range(32):
        half = max(1, budget // 2)
        trimmed = tok.decode(raw[:half], skip_special_tokens=True) + tok.decode(raw[-half:], skip_special_tokens=True)
        ids = render_fn(trimmed)
        if len(ids) <= limit:
            return ids, n0, True
        budget -= max(8, len(ids) - limit + 8)
    raise ValueError(f"middle truncation failed to fit within limit={limit}")


def dist_stats(values) -> dict:
    v = sorted(int(x) for x in values)
    q = lambda p: v[min(len(v) - 1, int(p * (len(v) - 1) + 0.5))]
    return dict(n=len(v), min=v[0], p25=q(0.25), p50=q(0.50), p75=q(0.75), p90=q(0.90), max=v[-1],
                mean=round(sum(v) / len(v), 1))


def render_math500(tok) -> tuple[list[dict], dict, dict]:
    c.sealed_guard("dg_math500")
    assert c.STAGE0_MATH500.exists(), f"Missing MATH-500 source: {c.STAGE0_MATH500}"
    raw_rows = [json.loads(x) for x in c.STAGE0_MATH500.read_text().splitlines() if x.strip()]
    assert len(raw_rows) == 500, f"Expected 500 MATH-500 items, got {len(raw_rows)}"
    assert len({r["unique_id"] for r in raw_rows}) == 500, "Duplicate unique_id in MATH-500"

    rendered, gold = [], {}
    for idx, r in enumerate(raw_rows):
        lv = int(r["level"])
        uid = str(r["unique_id"])
        text = r["problem"] + "\n" + BOXED
        ids = render_dg_chat(tok, text, thinking=True)
        assert len(ids) + c.MATH_CAP + c.RESERVE <= c.CONTEXT, (idx, len(ids))
        ik = c.hsh(f"gate5_stage2:dg_math500:{uid}")[:16]
        rendered.append(dict(
            idx=idx,
            id=uid,
            item_key=ik,
            panel="dg_math500",
            task=f"level{lv}",
            level=lv,
            subject=str(r.get("subject", "")),
            max_tokens=c.MATH_CAP,
            seed=c.SEED,
            prompt_len=len(ids),
            original_prompt_len=len(ids),
            truncated=False,
            ids=ids,
            input_sha256=c.hsh(json.dumps(ids)),
        ))
        gold[uid] = dict(answer=str(r["answer"]), level=lv, subject=str(r.get("subject", "")))

    probe_dec = tok.decode(rendered[0]["ids"], skip_special_tokens=False)
    manifest = dict(
        panel="dg_math500",
        n=len(rendered),
        unfiltered=True,
        enable_thinking=True,
        max_new_tokens=c.MATH_CAP,
        seed=c.SEED,
        source_sha256=c.file_sha256(c.STAGE0_MATH500),
        thinking_tag_present="<|think|>" in probe_dec,
        levels={str(lv): sum(r["level"] == lv for r in rendered) for lv in range(1, 6)},
        subjects=dict(sorted(Counter(r["subject"] for r in rendered).items())),
        prompt_tokens=dist_stats([r["prompt_len"] for r in rendered]),
        truncated_count=sum(r["truncated"] for r in rendered),
        item_keys=[r["item_key"] for r in rendered],
    )
    assert manifest["levels"] == {"1": 43, "2": 90, "3": 105, "4": 128, "5": 134}, manifest["levels"]
    return rendered, gold, manifest


def render_longbench_v1(tok) -> tuple[list[dict], dict, dict]:
    c.sealed_guard("dg_longbench_v1")
    lb_zip = find_lb_zip()
    prompts_cfg = json.loads((c.LB_REF / "config/dataset2prompt.json").read_text())
    maxlen_cfg = json.loads((c.LB_REF / "config/dataset2maxlen.json").read_text())

    rendered, gold = [], {}
    per_task_lens = {}
    idx = 0
    with zipfile.ZipFile(lb_zip) as z:
        zmap = {Path(n).stem: n for n in z.namelist() if n.endswith(".jsonl") and "/._" not in n}
        for task, expected_n in c.LB_TASKS.items():
            assert task in zmap, f"Missing task {task} in {lb_zip}"
            items = [json.loads(x) for x in z.read(zmap[task]).decode().splitlines() if x.strip()]
            assert len(items) == expected_n, f"{task}: expected {expected_n}, got {len(items)}"
            cap = int(maxlen_cfg[task])
            limit = c.CONTEXT - cap  # handoff rule: standard middle-truncation to 131072 - max_gen
            cat = c.TASK_TO_CATEGORY[task]
            tmpl = prompts_cfg[task]
            tlens = []
            for local_i, obj in enumerate(items):
                uid = f"{task}/{obj['_id']}"
                text = tmpl.format(**obj)
                ids, n0, trunc = middle_truncate_fit(
                    tok, text, lambda s: render_dg_chat(tok, s, thinking=False), limit
                )
                assert len(ids) + cap <= c.CONTEXT, (uid, len(ids), cap)
                assert ids[-len(c.DG_EMPTY_THOUGHT_IDS):] != c.DG_EMPTY_THOUGHT_IDS
                ik = c.hsh(f"gate5_stage2:dg_longbench_v1:{uid}")[:16]
                rendered.append(dict(
                    idx=idx,
                    task_idx=local_i,
                    id=uid,
                    item_key=ik,
                    panel="dg_longbench_v1",
                    task=task,
                    category=cat,
                    level=None,
                    max_tokens=cap,
                    seed=c.SEED,
                    prompt_len=len(ids),
                    original_prompt_len=n0,
                    truncated=trunc,
                    ids=ids,
                    input_sha256=c.hsh(json.dumps(ids)),
                ))
                gold[uid] = dict(
                    answers=list(obj["answers"]),
                    all_classes=obj.get("all_classes"),
                    length=obj.get("length"),
                    task=task,
                    category=cat,
                )
                tlens.append(len(ids))
                idx += 1
            per_task_lens[task] = dict(
                n=len(tlens),
                category=cat,
                max_new_tokens=cap,
                prompt_tokens=dist_stats(tlens),
                over_32k_pct=round(100.0 * sum(x > 32768 for x in tlens) / len(tlens), 2),
            )

    assert len(rendered) == 3750, len(rendered)
    # Verify chat_no_prefill explicitly on decoded tail of sample items from every task
    sample_by_task = {}
    for r in rendered:
        if r["task"] not in sample_by_task:
            sample_by_task[r["task"]] = tok.decode(r["ids"][-12:], skip_special_tokens=False)
    assert all(c.DG_EMPTY_THOUGHT not in tail for tail in sample_by_task.values()), (
        "chat_no_prefill violated: empty thought tag present in rendered tail"
    )
    assert all("<|think|>" not in tok.decode(r["ids"][:16], skip_special_tokens=False) for r in rendered[:16])

    all_lens = [r["prompt_len"] for r in rendered]
    manifest = dict(
        panel="dg_longbench_v1",
        n=len(rendered),
        tasks_count=len(c.LB_TASKS),
        unfiltered=True,
        enable_thinking=False,
        prompt_format=c.LBV1_FORMAT,
        empty_thought_prefill_absent=True,
        middle_truncation_rule="131072 - max_gen",
        zip_sha256=c.file_sha256(lb_zip),
        dataset2maxlen={t: int(maxlen_cfg[t]) for t in c.LB_TASKS},
        categories={cat: list(ts) for cat, ts in c.LB_CATEGORIES.items()},
        prompt_tokens=dist_stats(all_lens),
        over_32k_pct=round(100.0 * sum(x > 32768 for x in all_lens) / len(all_lens), 2),
        truncated_count=sum(r["truncated"] for r in rendered),
        per_task=per_task_lens,
        item_keys=[r["item_key"] for r in rendered],
    )
    return rendered, gold, manifest


def write_private_bytes(path: Path, obj) -> str:
    path = Path(path)
    assert "private" in path.parts, path
    c.private_dir(path.parent)
    data = json.dumps(obj).encode()
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    os.replace(tmp, path)
    return hashlib.sha256(data).hexdigest()


def load_cohort(panel: str) -> tuple[list[dict], dict]:
    """Load private rendered cohort + gold (verified against public manifest SHA-256)."""
    c.sealed_guard(panel)
    man = c.read(MANIFEST)["cohorts"][panel]
    if panel == "dg_math500":
        p_path, g_path = MATH_PRIVATE, MATH_GOLD
    elif panel == "dg_longbench_v1":
        p_path, g_path = LBV1_PRIVATE, LBV1_GOLD
    else:
        raise KeyError(panel)
    assert c.file_sha256(p_path) == man["private_file_sha256"], f"{panel} render drifted from manifest"
    assert c.file_sha256(g_path) == man["gold_file_sha256"], f"{panel} gold drifted from manifest"
    rows = json.loads(p_path.read_text())
    gold = json.loads(g_path.read_text())
    assert len(rows) == man["n"], (panel, len(rows), man["n"])
    return rows, gold


def cmd_render():
    os.umask(0o022)
    c.private_dir(c.PRIVATE)
    c.private_dir(c.PRIVATE / "cohorts")
    tok = load_dg_tokenizer()

    m_rows, m_gold, m_man = render_math500(tok)
    m_man["private_file_sha256"] = write_private_bytes(MATH_PRIVATE, m_rows)
    m_man["gold_file_sha256"] = write_private_bytes(MATH_GOLD, m_gold)
    print(f"[cohorts] dg_math500: n={m_man['n']} levels={m_man['levels']} "
          f"prompt_len={m_man['prompt_tokens']} trunc={m_man['truncated_count']}", flush=True)

    l_rows, l_gold, l_man = render_longbench_v1(tok)
    l_man["private_file_sha256"] = write_private_bytes(LBV1_PRIVATE, l_rows)
    l_man["gold_file_sha256"] = write_private_bytes(LBV1_GOLD, l_gold)
    print(f"[cohorts] dg_longbench_v1: n={l_man['n']} tasks={l_man['tasks_count']} "
          f"format={l_man['prompt_format']} prompt_len={l_man['prompt_tokens']} "
          f"trunc={l_man['truncated_count']}", flush=True)

    # Confirm private directory mode 0700
    c.PRIVATE.chmod(0o700)
    (c.PRIVATE / "cohorts").chmod(0o700)

    doc = dict(
        gate=c.GATE,
        decisions=list(c.DECISIONS),
        utc=c.utc(),
        hostname=c.HOSTNAME,
        gpu_uuid=c.GPU_UUID,
        **c.git_identity(),
        sealed_inventory_sha256=c.file_sha256(c.SEALED_INVENTORY),
        cohorts=dict(dg_math500=m_man, dg_longbench_v1=l_man),
    )
    c.write_public(MANIFEST, c.scrub_paths(doc), exist_ok=True)
    print(f"wrote {c.rel(MANIFEST)} OK", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("render",), default="render", nargs="?")
    ap.parse_args()
    cmd_render()
