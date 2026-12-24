"""Gate 5 Stage 0 (D-104) official scorers, CPU only.

MATH-500 / AIME  ``math_verify`` symbolic equivalence on the final answer: the last ``\\boxed{}`` after the thinking block (the MATH convention),
                 or the whole final text when nothing is boxed.
LiveCodeBench    official ``extract_code`` + ``check_correctness`` (6 s per test), one network-isolated ``bwrap`` sandbox per problem
                 with a 4 GB address-space limit; pass@1 needs every public and hidden test.
LongBench v1     official ``metrics.py`` and ``eval.py`` rules (first line only for trec / triviaqa / samsum), best reference.

``smoke``  known-right / known-wrong checks -> ``scorer_smoke.json``.   ``score``  scores finished probe shards.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse  # noqa: E402
import base64  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor  # noqa: E402
import json  # noqa: E402
import multiprocessing  # noqa: E402
from pathlib import Path  # noqa: E402
import pickle  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import zlib  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate5_stage0_common as c  # noqa: E402

LCB = REPO / "reference/LiveCodeBench"
LB = REPO / "reference/LongBench/LongBench"
MEMORY, TEST_TIMEOUT = 4 * 2 ** 30, 6
FIRST_LINE = ("trec", "triviaqa", "samsum")
METRIC = {**dict.fromkeys(("narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique", "triviaqa"), "qa_f1_score"),
          **dict.fromkeys(("gov_report", "qmsum", "multi_news", "samsum"), "rouge_score"), "trec": "classification_score",
          "passage_retrieval_en": "retrieval_score", "passage_count": "count_score", "lcc": "code_sim_score", "repobench-p": "code_sim_score"}


def process_pool(n):
    """Spawned, never forked: a fork taken while sandbox threads run inherits their pipes and deadlocks both sides."""
    return ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("spawn"))


# ================================================================================================ final answers
def final_text(model, raw, thinking=True):
    """Text after the thinking block. A block that never closes has no final answer (scored as wrong)."""
    if model == "dg":
        if "<channel|>" in raw:
            raw = raw.rsplit("<channel|>", 1)[1]
        elif thinking:
            return ""
        for t in ("<turn|>", "<|endoftext|>", "<eos>"):
            raw = raw.split(t, 1)[0]
        return raw.strip()
    if "</think>" in raw:
        return raw.rsplit("</think>", 1)[1].strip()
    return "" if "<think>" in raw else raw.strip()


# ================================================================================================ math
_V = []


def last_box(text):
    """The last complete ``\\boxed{...}`` of the text, or the text itself when there is none."""
    for start in [i for i in range(len(text)) if text.startswith("\\boxed{", i)][::-1]:
        depth = 0
        for j in range(start + 6, len(text)):
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            if depth == 0:
                return text[start:j + 1]
    return text


def math_score(job):
    """(answer, final text) -> (correct, an answer was parsed). Uses SIGALRM, so it runs in a process pool's main thread."""
    import contextlib
    import io
    from math_verify.metric import math_metric
    from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig
    if not _V:
        _V.append(math_metric(gold_extraction_target=(LatexExtractionConfig(),), pred_extraction_target=(ExprExtractionConfig(), LatexExtractionConfig())))
    answer, text = job[0], last_box(job[1])
    if not text.strip():
        return False, False
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            score, got = _V[0]([f"\\boxed{{{answer}}}"], [text])
        return bool(score == 1), bool(got and got[1])
    except BaseException as e:                                       # noqa: BLE001  (math_verify raises a BaseException on timeout)
        if isinstance(e, KeyboardInterrupt):
            raise
        return False, False


# ================================================================================================ LiveCodeBench
WORKER = """
import json, resource, sys
resource.setrlimit(resource.RLIMIT_AS, (%d, %d)); resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
resource.setrlimit(resource.RLIMIT_FSIZE, (64 * 2 ** 20, 64 * 2 ** 20))
sys.path.insert(0, '/lcb')
job = json.load(sys.stdin); keep = sys.stdout; sys.stdout = sys.stderr
from lcb_runner.evaluation.compute_code_generation_metrics import check_correctness
try: res, meta = check_correctness(job['sample'], job['code'], timeout=%d, debug=False)
except Exception as e: res, meta = [-2], dict(error_code=-5)
res = [int(x) if not isinstance(x, bool) else int(x) for x in res]
keep.write(sys.argv[1] + json.dumps(dict(results=res, error_code=(meta or {}).get('error_code'))) + '\\n'); keep.flush()
""" % (MEMORY, MEMORY, TEST_TIMEOUT)


def sandbox_cmd(code, marker):
    env = Path(sys.prefix)
    return ["/usr/bin/bwrap", "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib", "--ro-bind", "/lib64", "/lib64", "--ro-bind", str(env), str(env),
            "--ro-bind", str(LCB), "/lcb", "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL", "--uid", "65534", "--gid", "65534",
            "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--chdir", "/lcb", "--clearenv", "--setenv", "PATH", "/usr/bin", "--setenv", "HOME", "/tmp",
            "--setenv", "TMPDIR", "/tmp", "--setenv", "OMP_NUM_THREADS", "1", "--setenv", "OPENBLAS_NUM_THREADS", "1", "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
            str(env / "bin/python"), "-I", "-c", code, marker]


def lcb_sample(gold):
    """Official test assembly (public then hidden tests; hidden ones may be zlib + pickle + base64 of the official dataset)."""
    public, private = json.loads(gold["public_test_cases"]), gold["private_test_cases"]
    try:
        private = json.loads(private)
    except ValueError:
        private = json.loads(pickle.loads(zlib.decompress(base64.b64decode(private.encode()))))
    t = public + private
    return dict(input_output=json.dumps(dict(inputs=[x["input"] for x in t], outputs=[x["output"] for x in t],
                                             fn_name=json.loads(gold["metadata"]).get("func_name")))), len(t)


def lcb_run(sample, code, tests, wall=None):
    marker = "GRADE_" + os.urandom(16).hex()
    try:
        r = subprocess.run(sandbox_cmd(WORKER, marker), input=json.dumps(dict(sample=sample, code=code)).encode(), capture_output=True,
                           timeout=wall or (TEST_TIMEOUT + 1) * tests + 60)
    except subprocess.TimeoutExpired:
        return dict(passed=False, status="outer_timeout", tests=tests)
    if b"bwrap:" in r.stderr[:4096]:
        raise RuntimeError("sandbox unavailable: " + r.stderr[:300].decode(errors="replace"))
    line = [x for x in r.stdout.decode(errors="replace").splitlines() if x.startswith(marker)]
    if not line:
        return dict(passed=False, status="no_grade", tests=tests, returncode=r.returncode)
    out = json.loads(line[-1][len(marker):])
    return dict(passed=len(out["results"]) == tests and all(x > 0 for x in out["results"]), status="graded", tests=tests, error_code=out["error_code"])


def lcb_extract(text):
    sys.path.append(str(LCB)) if str(LCB) not in sys.path else None
    from lcb_runner.lm_styles import LMStyle
    from lcb_runner.utils.extraction_utils import extract_code
    return extract_code(text, LMStyle.OpenAIChat)


def lcb_score(gold, text):
    code = lcb_extract(text)
    if not code.strip():
        return dict(passed=False, status="no_code")
    sample, n = lcb_sample(gold)
    return lcb_run(sample, code, n)


# ================================================================================================ LongBench v1
_LB = {}


def lb_score(task, text, gold):
    if not _LB:
        import runpy
        _LB.update(runpy.run_path(str(LB / "metrics.py")))
    if task in FIRST_LINE:
        text = text.lstrip("\n").split("\n")[0]
    return 100 * max(float(_LB[METRIC[task]](text, a, all_classes=gold.get("all_classes"))) for a in gold["answers"])


# ================================================================================================ smoke
def smoke_math():
    cases = [("\\frac{1}{2}", "So the answer is \\boxed{0.5}.", True), ("\\frac{1}{2}", "\\boxed{\\frac{2}{4}}", True), ("(3,\\pi)", "\\boxed{(3, \\pi)}", True),
             ("204", "Thus \\boxed{204}.", True), ("204", "Thus \\boxed{205}.", False), ("x^2+1", "\\boxed{1+x^2}", True), ("7", "", False),
             ("\\sqrt{2}", "\\boxed{\\sqrt{3}}", False), ("073", "\\boxed{73}", True), ("10", "first \\boxed{9}, no: \\boxed{10}", True)]
    with process_pool(2) as p:
        got = [x[0] for x in p.map(math_score, [(a, t) for a, t, _ in cases])]
    return dict(cases=len(cases), passed=sum(g == w for g, (_, _, w) in zip(got, cases)), wrong=[i for i, (g, x) in enumerate(zip(got, cases)) if g != x[2]])


def smoke_extract():
    f = [("dg", "<|channel>thought\nmaybe \\boxed{1}<channel|>It is \\boxed{2}.<turn|>", True, "It is \\boxed{2}."), ("dg", "<|channel>thought\nnever closed \\boxed{1}", True, ""),
         ("dg", "Paris<turn|>", False, "Paris"), ("sdar", "<think>\nmaybe 1\n</think>\n\nIt is 2.", True, "It is 2."), ("sdar", "<think>\nnever closed", True, ""),
         ("sdar", "No tags at all: 2", True, "No tags at all: 2"), ("llada", "Step 1. Answer 2", True, "Step 1. Answer 2")]
    bad = [i for i, (m, raw, th, want) in enumerate(f) if final_text(m, raw, th) != want]
    code = lcb_extract("draft\n```python\nprint(1)\n```\nfinal\n```python\nprint(2)\n```\n") == "print(2)" and lcb_extract("no fence") == ""
    return dict(cases=len(f) + 2, passed=len(f) - len(bad) + 2 * code, wrong=bad, note="the official LiveCodeBench rule takes the last fenced block")


def smoke_lcb():
    io_ = lambda i, o, fn=None: dict(input_output=json.dumps(dict(inputs=i, outputs=o, fn_name=fn)))
    std, fn = io_(["1 2\n", "5 7\n", "-3 3\n"], ["3\n", "12\n", "0\n"]), io_(["[1, 2]\n3", "[4]\n1"], ["6", "5"], "total")
    right_fn = "class Solution:\n    def total(self, a, b):\n        return sum(a) + b\n"
    leak = "import os, socket\nok = not os.path.exists('/home/exouser/.ssh') and not os.path.exists('/home/exouser/ljy')\ntry:\n    socket.create_connection(('1.1.1.1', 80), timeout=1)\n    ok = False\nexcept OSError:\n    pass\na, b = map(int, input().split())\nprint(a + b if ok else 'leak')"
    jobs = {"stdin_right": (std, "a, b = map(int, input().split())\nprint(a + b)", 3, True), "functional_right": (fn, right_fn, 2, True),
            "stdin_wrong": (std, "a, b = map(int, input().split())\nprint(a - b)", 3, False), "functional_wrong": (fn, right_fn.replace("+ b", "- b"), 2, False),
            "one_hidden_test_wrong": (std, "a, b = map(int, input().split())\nprint(max(a + b, 1))", 3, False), "syntax_error": (std, "print(", 3, False),
            "infinite_loop_times_out": (std, "while True:\n    pass", 3, False), "memory_over_4gb": (std, "x = bytearray(6 * 2 ** 30)\na, b = map(int, input().split())\nprint(a + b)", 3, False),
            "no_network_no_host_files": (std, leak, 3, True)}
    with ThreadPoolExecutor(len(jobs)) as pool:
        got = dict(zip(jobs, pool.map(lambda j: lcb_run(*j[:3], wall=90), jobs.values())))
    ok = {n: got[n]["passed"] == jobs[n][3] and got[n]["status"] == "graded" for n in jobs}
    return dict(cases=len(jobs), passed=sum(ok.values()), wrong=[n for n in ok if not ok[n]], detail=got, per_test_timeout_s=TEST_TIMEOUT, memory_limit_gb=4,
                sandbox="bwrap: no network, own pid / user namespace, read-only runtime, host files not mounted")


def smoke_longbench():
    one = lambda t, p, a, cl=None: lb_score(t, p, dict(answers=a, all_classes=cl))
    cases = [(t, "the red fox", ["red fox"], None, 100) for t, m in METRIC.items() if m == "qa_f1_score"] + \
            [(t, "blue whale", ["red fox"], None, 0) for t, m in METRIC.items() if m == "qa_f1_score"] + \
            [(t, "the cat sat on the mat", ["the cat sat on the mat"], None, 100) for t, m in METRIC.items() if m == "rouge_score"] + \
            [("trec", "Food\nQuestion: next", ["Food"], ["Food", "Date"], 100), ("trec", "Date", ["Food"], ["Food", "Date"], 0),
             ("passage_count", "There are 7", ["7"], None, 100), ("passage_count", "8", ["7"], None, 0), ("passage_retrieval_en", "Paragraph 12", ["Paragraph 12"], None, 100),
             ("passage_retrieval_en", "Paragraph 3", ["Paragraph 12"], None, 0), ("lcc", "x = a + b\n", ["x = a + b"], None, 100), ("repobench-p", "# note\nreturn foo", ["return foo"], None, 100)]
    bad = [i for i, (t, p, a, cl, w) in enumerate(cases) if abs(one(t, p, a, cl) - w) > .01]
    return dict(cases=len(cases), passed=len(cases) - len(bad), wrong=[cases[i][0] for i in bad], tasks_covered=len(METRIC))


def cmd_smoke(args):
    with ThreadPoolExecutor(4) as pool:                              # independent checks side by side
        f = dict(math_verify=pool.submit(smoke_math), livecodebench=pool.submit(smoke_lcb), final_answer_extraction=pool.submit(smoke_extract), longbench_v1=pool.submit(smoke_longbench))
        res = {k: v.result() for k, v in f.items()}
    ok = all(r["cases"] == r["passed"] for r in res.values())
    import importlib.metadata as md
    c.write_public(c.FINAL / "scorer_smoke.json", dict(gate=c.GATE, utc=c.utc(), **c.git_identity(), all_passed=ok, checks=res, math_verify_version=md.version("math-verify"),
                   livecodebench_commit=c.git("-C", str(LCB), "rev-parse", "HEAD").strip(), longbench_commit=c.git("-C", str(LB), "rev-parse", "HEAD").strip()), exist_ok=True)
    print(json.dumps({k: (v["passed"], v["cases"], v["wrong"]) for k, v in res.items()}), "all passed" if ok else "FAILED")
    if not ok:
        raise SystemExit(1)


# ================================================================================================ score
def cmd_score(args):
    """Score every finished dense probe shard; prints and stores aggregates only (per-item flags are public, texts are not)."""
    out = {}
    with process_pool(6) as procs, ThreadPoolExecutor(8) as threads:
        futures = []
        for model in args.models:
            for panel in c.PANELS:
                d = c.SHARDS / "dense" / panel / model
                if not d.exists():
                    continue
                gold = c.read(c.RENDERED / f"{panel}.gold.json")
                for f in sorted(d.glob("item_*.json")):
                    s = c.read(f)
                    text = final_text(model, s["raw"], thinking=panel not in ("lbv1", "lbv1_raw"))
                    g, pub = gold[s["id"]], s["public"]
                    fut = procs.submit(math_score, (g["answer"], text)) if panel in ("math", "aime") else \
                        threads.submit(lcb_score, g, text) if panel == "lcb" else procs.submit(lb_score, pub["task"], text, g)
                    futures.append((model, panel, pub, bool(text), fut))
        for model, panel, pub, has_final, fut in futures:
            r = fut.result()
            rec = dict(item_key=pub["item_key"], idx=pub["idx"], model=model, panel=panel, stratum=pub["stratum"], has_final_answer=has_final)
            if panel in ("math", "aime"):
                rec.update(score=100. * r[0], parsed=r[1])
            elif panel == "lcb":
                rec.update(score=100. * r["passed"], parsed=r["status"] != "no_code", status=r["status"], error_code=r.get("error_code"))
            else:
                rec.update(score=round(r, 2), parsed=has_final)
            out.setdefault((model, panel), []).append(rec)
    for (model, panel), rows in out.items():
        p = c.STUDY / "scoring/attempt001" / model / f"{panel}.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
        print(model, panel, len(rows), "mean", round(sum(r["score"] for r in rows) / len(rows), 1), "no final", sum(not r["has_final_answer"] for r in rows),
              "statuses", sorted({r.get("status", "") for r in rows}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("smoke", "score"))
    ap.add_argument("--models", nargs="+", default=list(c.MODELS))
    a = ap.parse_args()
    os.umask(0o077)
    dict(smoke=cmd_smoke, score=cmd_score)[a.cmd](a)
