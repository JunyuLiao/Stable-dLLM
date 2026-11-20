"""Restart an interrupted, unchanged LLaDA RULER run in a new attempt."""
import argparse
import os
from pathlib import Path
import shutil

# The runner binds the repo/official-scoring imports before the review module.
from scripts.ruler.llada4k import ROOT, calibrate, panel, verify, worker
from scripts.ruler.llada4k_review import review
from scripts.ruler.llada4k_runtime import ADAPTIVE, ARMS, MASS, REFERENCE
from scripts.llada_value_compile_gate import Gate
from scripts.longbench_multimodel import read, sha, write


def reuse_shard(prior, out, arm, shard, inherited):
    relative = Path("panels") / arm / f"shard{shard+1:03}" / "attempt001"
    source, target = prior / relative, out / relative
    marker = source / "final_complete.json"
    if not marker.is_file():
        return False
    result = read(marker)
    cfg = read(source/"config.json")
    assert cfg["protocol_sha256"] == sha(out/"protocol.json")
    assert cfg["arm"] == arm and cfg["shard"] == shard and result["n"] == 65
    for name, path in (("audit","audit.jsonl"),("clean","clean.jsonl"),("raw","private/generations.jsonl")):
        assert sha(source/path) == result[f"{name}_sha256"]
    target.parent.mkdir(parents=True,exist_ok=True)
    target.symlink_to(source.resolve(),target_is_directory=True)
    inherited[str(relative)] = sha(marker)
    return True


def reuse_calibration(prior, out, arm, inherited):
    relative = Path("calibration")/arm
    source, target = prior/relative, out/relative
    selected = source/"selected.json"
    if not selected.is_file():
        return False
    result = read(selected)
    reference = out/"reference_work.json"
    if result["reference_sha256"] != sha(reference):
        return False
    for name in ("counts","trials"):
        assert sha(source/f"{name}.jsonl") == result[f"{name}_sha256"]
    target.parent.mkdir(parents=True,exist_ok=True)
    target.symlink_to(source.resolve(),target_is_directory=True)
    inherited[str(relative)] = sha(selected)
    return True


def resume(prior, out):
    assert not (prior/"final_complete.json").exists(), "run is already complete"
    protocol = verify(prior)
    out.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(prior/"protocol.json",out/"protocol.json")
    write(out/"restart_binding.json",dict(prior=str(prior.relative_to(ROOT)),
          protocol_sha256=sha(out/"protocol.json")))
    data = ROOT/protocol["data"]
    h, a = worker(out)
    inherited = {}
    with Gate() as gate:
        for shard in range(2):
            for i in range(len(REFERENCE)):
                arm = REFERENCE[(i+shard)%len(REFERENCE)]
                if not reuse_shard(prior,out,arm,shard,inherited):
                    panel(out,h,a,data,arm,shard,gate)
        primary = review(out,data,REFERENCE,out/"reference_review")
        write(out/"reference_work.json",dict(n=130,**primary[MASS]["physical"],
              review_sha256=sha(out/"reference_review/summary.json")))
        for arm in ADAPTIVE:
            if not reuse_calibration(prior,out,arm,inherited):
                calibrate(out,h,a,data,arm)
        barrier = {arm:sha(out/"calibration"/arm/"selected.json") for arm in ADAPTIVE}
        write(out/"threshold_barrier.json",barrier)
        previous_barrier = prior/"threshold_barrier.json"
        for shard in range(2):
            for i in range(len(ADAPTIVE)):
                arm = ADAPTIVE[(i+shard)%len(ADAPTIVE)]
                same_threshold = previous_barrier.is_file() and read(previous_barrier).get(arm) == barrier[arm]
                if not (same_threshold and reuse_shard(prior,out,arm,shard,inherited)):
                    panel(out,h,a,data,arm,shard,gate)
        review(out,data,ARMS,out/"final_review")
    write(out/"inherited_shards.json",inherited)
    write(out/"final_complete.json",dict(status="complete",audit_requests=protocol["primary_requests"],
          clean_replays=protocol["clean_replays"],protocol_sha256=sha(out/"protocol.json"),
          review_sha256=sha(out/"final_review/final_complete.json")))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    os.umask(0o077)
    resume(args.prior.resolve(),args.out.resolve())
