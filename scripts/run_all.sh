#!/usr/bin/env bash
# Prepare the data and reproduce the main results of one model.
#
#   scripts/run_all.sh sdar           PATH_TO_CHECKPOINT
#   scripts/run_all.sh llada2         PATH_TO_CHECKPOINT
#   scripts/run_all.sh diffusiongemma [PATH_TO_CHECKPOINT]
#
# LIMIT=20 scripts/run_all.sh ... evaluates 20 samples per benchmark.
# HumanEval executes generated code and is skipped unless RUN_HUMANEVAL=1.
set -euo pipefail
cd "$(dirname "$0")/.."

model=${1:?usage: scripts/run_all.sh MODEL [CHECKPOINT]}
checkpoint=${2:-}
if [[ -z $checkpoint ]]; then
  [[ $model == diffusiongemma ]] || { echo "a checkpoint path is required for $model" >&2; exit 2; }
  checkpoint=google/diffusiongemma-26B-A4B-it
fi
data=data out=outputs/$model length=${RULER_LENGTH:-32768} samples=${RULER_SAMPLES:-100}
mkdir -p "$data" "$out"

echo "== figures and unit tests"
python scripts/generate_readme_figures.py
python -m pytest -q tests/

echo "== data"
[[ -d $data/RULER ]] || git clone --depth 1 https://github.com/NVIDIA/RULER.git "$data/RULER"
[[ -d $data/LongBench ]] || git clone --depth 1 https://github.com/THUDM/LongBench.git "$data/LongBench"
if [[ ! -d $data/longbench_v1 ]]; then
  python - "$data" <<'PY'
import sys, zipfile
from pathlib import Path
from huggingface_hub import hf_hub_download
root = Path(sys.argv[1])
with zipfile.ZipFile(hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")) as archive:
    archive.extractall(root / "longbench_tmp")
(root / "longbench_tmp" / "data").rename(root / "longbench_v1")
PY
fi
ruler=$PWD/$data/ruler_${model}_$length
for task in niah_multikey_1 niah_multivalue niah_multiquery vt fwe; do
  [[ -f $ruler/$task/validation.jsonl ]] || (cd "$data/RULER/scripts/data" && python prepare.py --save_dir "$ruler" \
    --benchmark synthetic --task "$task" --tokenizer_path "$checkpoint" --tokenizer_type hf --max_seq_length "$length" \
    --model_template_type base --num_samples "$samples")
done

accuracy() { # benchmark, extra arguments
  local benchmark=$1; shift
  for method in dense stable; do
    python scripts/reproduce_accuracy.py --model "$model" --checkpoint "$checkpoint" --benchmark "$benchmark" \
      --method "$method" ${LIMIT:+--limit "$LIMIT"} --output "$out/${benchmark}_$method.json" "$@"
  done
}

echo "== speed"
if [[ $model == diffusiongemma ]]; then
  python scripts/reproduce_speed.py --model "$model" --checkpoint "$checkpoint" --prompt-tokens 90000 --new-tokens 2048 \
    --trials 5 --output "$out/speed.json"
else
  python scripts/reproduce_speed.py --model "$model" --checkpoint "$checkpoint" --prompt-tokens 32768 --batch 8 \
    --output "$out/speed.json"
fi

echo "== accuracy"
accuracy ruler --data "$ruler"
accuracy longbench --data "$data/longbench_v1" --tasks gov_report qmsum multi_news
accuracy longbench-v2
if [[ $model == diffusiongemma ]]; then accuracy graphwalks; fi
if [[ ${RUN_HUMANEVAL:-0} == 1 ]]; then accuracy humaneval; fi
echo "results are in $out"
