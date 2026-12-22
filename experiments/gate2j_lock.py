"""Gate 2J (D-094): check the Stage 1 gate and write the Stage 1 lock (CPU). Refuses to lock unless every check passes."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2j_analyze as an  # noqa: E402
from experiments import gate2j_common as c  # noqa: E402

COS, ABS = 0.99999, 2e-2


def parity_checks(names):
    out = {}
    for n in names:
        for geom, r in c.read(c.STAGE1 / n)["results"].items():
            att = [v for k, v in r.items() if k.startswith("attn_fused") for v in v.values()] + \
                  [v for k, v in r.items() if k.startswith("attn_dense")]
            same = r["fused_native_vs_two_calls"]
            row = dict(
                attention_cos_min=min(a["cos"] for a in att), attention_max_abs=max(a["max_abs"] for a in att),
                fused_bf16_logit_cos=r["fused_final"]["logits"]["cos"], fused_bf16_prob_max_abs=r["fused_final"]["prob_max_abs"],
                fused_vs_two_dense_calls_max_abs=max(same["logits"]["max_abs"], same["kv_max_abs"]),
                prune_store_change_max_abs=abs(r["fused_final"]["logits"]["max_abs"] - r["fused_native"]["logits"]["max_abs"]),
                fp8_mismatches=max(v.get("fp8_mismatches", 0) for k, v in r.items() if k.endswith(("_all", "_final"))))
            if "noise_batch2" in r:
                row.update(unfused_batch2_logit_cos=r["noise_batch2"]["logits"]["cos"],
                           unfused_batch2_prob_max_abs=r["noise_batch2"]["prob_max_abs"])
            if "fused_fp32_vs_separate_fp32" in r:
                f = r["fused_fp32_vs_separate_fp32"]
                row.update(fp32_step_logit_cos=f["logits"]["cos"], fp32_step_prob_max_abs=f["prob_max_abs"], fp32_step_kv_cos=f["kv_min_cos"])
            row["attention_ok"] = row["attention_cos_min"] >= COS and row["attention_max_abs"] < ABS
            row["literal_bf16_step_bar_ok"] = row["fused_bf16_logit_cos"] >= COS and row["fused_bf16_prob_max_abs"] < ABS
            row["fused_equals_two_dense_calls"] = row["fused_vs_two_dense_calls_max_abs"] == 0.
            row["fp32_step_ok"] = None if "fp32_step_logit_cos" not in row else \
                row["fp32_step_logit_cos"] >= COS and row["fp32_step_prob_max_abs"] < ABS
            out[f"{geom}|{n}"] = row
    return out


def main():
    if c.STAGE1_LOCK.exists():
        raise SystemExit("Stage 1 lock already written")
    src = c.read(c.STAGE1 / "report_sources.json")
    par = parity_checks(src["parity"])
    period = c.read(c.STAGE1_DEV / "analysis/period_decision.json")
    amend = c.STUDY / "protocol/gate2j_amendment001.json"
    models = {k.split("_")[0] for k in par}
    checks = dict(
        attention_parity=all(r["attention_ok"] for r in par.values()),
        fused_attention_bit_identical_to_two_dense_calls=all(r["fused_equals_two_dense_calls"] for r in par.values()),
        fp32_full_step=any(r["fp32_step_ok"] for r in par.values()) and all(r["fp32_step_ok"] in (None, True) for r in par.values()),
        fp8_mismatches_zero=all(r["fp8_mismatches"] == 0 for r in par.values()), both_b32_models=models == {"sdar", "llada"},
        deviation_documented=amend.exists() or all(r["literal_bf16_step_bar_ok"] for r in par.values()),
        read_only_unchanged=c.read_only_clean()["unchanged"])
    t = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_gate2j.py"], capture_output=True, text=True, cwd=REPO)
    checks["unit_tests"] = t.returncode == 0
    print(json.dumps(par, indent=1), json.dumps(checks, indent=1), t.stdout.strip().splitlines()[-1])
    if not all(checks.values()):
        raise SystemExit("Stage 1 gate not passed")
    p = period["locked"]
    c.write_public(c.STAGE1_LOCK, dict(
        gate="2J", status="locked", utc=c.utc(), refresh_period=p,
        arms=dict(sdar=f"a4b:c2:{p}", llada=f"a4b:c2:{p}", dg=f"a2:carry:{p}"), period_rule=period["candidates"],
        literal_bf16_full_step_bar_met=all(r["literal_bf16_step_bar_ok"] for r in par.values()),
        amendment="protocol/gate2j_amendment001.json" if amend.exists() else None, parity=par, checks=checks,
        unit_tests=t.stdout.strip().splitlines()[-1], lease_hours=round(c.lease_hours(), 4), confirmation_panels_opened_before_lock=0,
        **c.git_identity()))
    print("locked", p)


if __name__ == "__main__":
    main()
