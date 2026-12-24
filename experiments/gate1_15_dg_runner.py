"""Gate 1.15 DiffusionGemma worker: the read-only Gate 1.8 DG worker (``gate1_8_dg_runner.main``: archived exposed
GW-45K dev15 protocol, FA4_LOCAL_FIX=1 / FIX_51994=1 runtime binding, native sampler, official GraphWalks scorer)
with the Gate 1.13 grammar (``geo:2:disc=fast``) and the faithful SOTA routes (``sota:<method>``), re-pointed at the
Gate 1.15 lease, caches and 3.5 h cutoff.

For ``sota:*`` arms the five GLOBAL layers gather the paged KV and run ``gate1_15_sota.SotaRoute`` (exact FP32
consumer over each method's read set); LOCAL layers, prefill and commit stay native. Each GLOBAL layer call is its own
accounted entry (``first`` on call 1, ``history`` after), so the inherited refresh / consumer-call checks hold.

Usage (host execution through ``scripts/gpu_reservation.py exec``; exposed dev15 only)::

    gate1_15_dg_runner.py graphwalks45k 64 <output> --arms geo:2:disc=fast sota:allkept_exact ... [--limit 5]
"""
import argparse
import math
from pathlib import Path
import re
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
GW_B = 64
GW_TYPICAL_TILES = 704           # 45K-token dev15 prompts: ratio-method skip target 1 - (B + 4 canvas tiles) / J


def ratio_skip(b=GW_B, tiles=GW_TYPICAL_TILES, mandatory=4):
    return 1 - (b + mandatory) / tiles


class DgSotaArm:
    eps = None
    needs_tail = False

    def __init__(self, name):
        self.name = name

    def is_refresh(self, call):
        return True

    def describe(self):
        from experiments import gate1_15_common as g15
        return dict(g15.describe(self.name, ratio_skip(), "dg"), budget=f"uniform B={GW_B} optional tiles",
                    ratio_skip_target=ratio_skip())


class _Stats:
    def __init__(self, policy):
        self.policy = policy

    def summary(self):
        return self.policy.route.summary()


class DgSotaPolicy:
    def __init__(self, arm, **kw):
        from experiments import gate1_15_common as g15
        self.arm, self.masks, self.diagnose = arm, [], False
        self.route = g15.build_route(arm.name, model="dg", skip=ratio_skip(), scale=1.0, panel_key=("dg", GW_B),
                                     audit=True, budget_fn=lambda tiles, mand: min(GW_B, tiles - mand))
        self.route.layer0 = 5                           # first GLOBAL layer: FlashBlock change counter
        self.stats = _Stats(self)
        self.pending, self.canvas = True, None

    def reset_request(self):
        self.pending, self.canvas = True, None

    def new_canvas(self):
        pass

    def event(self, layer, call):
        return "sota"


SOURCE_CHECK = {}


def patch_source_check(runner):
    """The archived GraphWalks protocol pins ``source_commit`` by equality with ``git HEAD``; HEAD has since advanced
    by the Gate 1.14 local commits. Replace the equality with: the protocol commit is an ancestor of HEAD AND every
    archived per-file source hash still matches (the same 43-file drift check the inherited verifier then runs)."""
    import subprocess
    from experiments.diffusiongemma_graphwalks_20261121.prepare import digest

    def verify_sources(config):
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        ancestor = subprocess.run(["git", "merge-base", "--is-ancestor", config["source_commit"], "HEAD"]).returncode
        if ancestor != 0:
            raise ValueError("Protocol source commit is not an ancestor of HEAD")
        for file, expected in config["source_hashes"].items():
            if digest(Path(file).read_bytes()) != expected:
                raise ValueError(f"Source drift in {file}")
        SOURCE_CHECK.update(head=head, protocol_source_commit=config["source_commit"], protocol_commit_is_ancestor=True,
                            source_files_verified=len(config["source_hashes"]),
                            rule="HEAD == source_commit replaced by ancestor + per-file SHA-256 identity (Gate 1.15)")
    runner.verify_sources = verify_sources


def patch_retry_accounting(runner):
    """The inherited Gate 1.8 worker aborts on any CUDA caching-allocator retry in an audit pass (a timing-hygiene
    guard). SOTA arms are untimed algorithmic emulations whose exact FP32 consumer allocates [G, R, L] temporaries inside
    vLLM's memory budget, so for ``sota:*`` arms a retry (a successful re-allocation, not an OOM) is recorded under
    ``sota_emulation_allocation_retries`` and the inherited field is zeroed. In-house arms keep the strict abort."""
    from experiments import gate1_15_common as g15
    request_phase = runner.request_phase

    def request_phase_any(worker, row, tokens, phase, progress):
        record, output = request_phase(worker, row, tokens, phase, progress)
        if g15.is_sota(worker.arm):
            record["sota_emulation_allocation_retries"] = record.get("allocation_retries", 0)
            record["allocation_retries"] = 0
        return record, output
    runner.request_phase = request_phase_any


def patch_runtime(r8dg):
    """Wrap ``install_runtime`` so the installed runtime class routes ``sota:*`` arms through ``SotaRoute``."""
    install = r8dg.install_runtime

    def install_any(skip, gqa):
        runner = install(skip, gqa)
        patch_source_check(runner)
        patch_retry_accounting(runner)
        import torch
        from experiments.diffusiongemma_longbench_20261117 import kernels, runtime
        base = runtime.Runtime

        class G115Runtime(base):
            def attention(self, impl, layer, query, key, value, cache, md, output, *args, **kwargs):
                policy = self.policy
                if not isinstance(policy, DgSotaPolicy):
                    return super().attention(impl, layer, query, key, value, cache, md, output, *args, **kwargs)
                index = int(re.search(r"layers\.(\d+)\.", layer.layer_name).group(1))
                if self.phase != "denoise" or index not in runtime.GLOBAL:
                    return None
                n, length = md.num_actual_tokens, self.length
                q = query[:n].transpose(0, 1)
                assert q.shape[0] == 16 and q.shape[-1] == 512 and impl.scale == 1.
                assert impl.logits_soft_cap in (None, 0.)
                k, v = kernels.gather(cache, md.block_table[0], length, 512)
                route = policy.route
                if policy.pending:
                    route.new_request(prompt_len=self.prompt_length)
                    policy.pending = False
                canvas = (self.current_start, self.current_end)
                if canvas != policy.canvas:
                    policy.canvas = canvas
                    route.new_canvas(*canvas)
                route.begin_call(self.call)
                out = route(index, q, k.transpose(0, 1).contiguous(), v.transpose(0, 1).contiguous())
                if self.audit:
                    tiles = math.ceil(length / 64)
                    mapping = torch.arange(tiles, device=q.device)
                    first = int(self.call == 1)
                    self.entries.append(dict(
                        keep=route.last_touched, layer=index, length=length, nquery=n,
                        current_start=self.current_start, current_end=self.current_end, canvas=self.canvas,
                        first=first, history=1 - first, held=0,
                        mandatory=mapping >= self.current_start // 64))
                    self.counts["refresh_layer_calls"] += 1
                    self.counts["consumer_paged_calls"] += 1
                    self.counts["sota_exact_consumer_calls"] += 1
                output[:n].copy_(out.transpose(0, 1))
                return output

        runtime.Runtime = G115Runtime
        return runner
    r8dg.install_runtime = install_any


def configure():
    from experiments import gate1_13_dg_runner as r13dg
    from experiments import gate1_15_common as g15
    r8dg = r13dg.configure()
    g15.repoint_g111()
    r8dg.STUDY, r8dg.LEASE, r8dg.WORKER_CUTOFF_HOURS = g15.STUDY, g15.LEASE, g15.WORKER_CUTOFF_HOURS
    if not getattr(r8dg, "gate115", False):
        import experiments.gate1_8_policy as p8
        parse, policy, write = p8.parse_arm, p8.Policy, r8dg.write

        def parse_any(name):
            return DgSotaArm(name) if g15.is_sota(name) else parse(name)

        def policy_any(arm, **kw):
            return DgSotaPolicy(arm, **kw) if isinstance(arm, DgSotaArm) else policy(arm, **kw)

        def write_any(path, value):
            if Path(path).name == "runtime_receipt.json":
                value = dict(value, gate115_source_sha256=g15.source_hashes(), frozen_kernels=g15.assert_frozen(),
                             gate115_source_check=dict(SOURCE_CHECK))
            return write(path, value)
        p8.parse_arm, p8.Policy, r8dg.write = parse_any, policy_any, write_any
        patch_runtime(r8dg)
        r8dg.gate115 = True
    return r8dg


def guard(argv):
    from experiments import gate1_15_common as g15
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("panel")
    p.add_argument("point", type=int)
    p.add_argument("output")
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--limit", type=int, default=0)
    known, _ = p.parse_known_args(argv)
    g15.sealed_guard(known.panel, known.output, *known.arms)
    if (known.panel, known.point) != ("graphwalks45k", GW_B):
        raise SystemExit("Gate 1.15 DG runs only the exposed GW-45K dev15 cohort at B=64")
    bad = [n for n in known.arms if not (g15.is_sota(n) or n == "geo:2:disc=fast")]
    if bad:
        raise SystemExit(f"Gate 1.15 DG worker refused arms {bad}")


def main():
    from experiments import gate1_13_common as g13
    from experiments import gate1_15_common as g15
    guard(sys.argv[1:])
    g15.assert_frozen()
    g13.preimport()
    import experiments.gate1_15_sota  # noqa: F401
    import experiments.gate1_bvsa_selectors  # noqa: F401
    r8dg = configure()
    if "--stop-hours" not in sys.argv:
        sys.argv += ["--stop-hours", str(g15.WORKER_CUTOFF_HOURS)]
    if "--kernels" not in sys.argv:
        sys.argv += ["--kernels", "v2"]
    import torch
    torch.set_grad_enabled(False)
    out = Path(sys.argv[3]).resolve()
    try:
        r8dg.main()
    finally:
        for key, cal in g15.CAL.items():
            if key[0] == "dg" and cal.cal_total and out.exists():
                g15.write(out / "blasst_calibration_dg_gw45k_b64.json", g15.calibration_record("dg", ratio_skip(), cal),
                          exist_ok=True)


if __name__ == "__main__":
    main()
