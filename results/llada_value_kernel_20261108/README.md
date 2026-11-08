# LLaDA value-aware kernel optimization complete

[Final report and concise results table](publication/attempt001/README.md).
[Full native pilot tables](report/attempt002/README.md).
[Operator measurements](operator_report/attempt001/README.md).

The best tested implementation preserves online selection and conditional
full PV, with14–35% lower long-refresh core latency than the prior qualified
schedule. It still does not beat dense Flash on refresh. Native request
results are mixed and include rounding-sensitive trajectory changes. The
six-question exploratory pilot does not establish full-benchmark accuracy.

All three native families, independent arithmetic gates, official scoring,
privacy/source/control/historical integrity audits and final reporting are
complete.168fresh timed requests were run. Failed and stopped attempts are
preserved. Raw inputs, activations and generations remain private.

The requested exclusive GPU reservation stayed held through coding, tests
and reporting. It is now released: original DEFAULT mode restored, owned
MPS/keeper stopped. See final_resource_receipt.json. Future experiments use
scripts/gpu_reservation.py and the task-wide rule in AGENTS.md.

Offline re-audit without CUDA:

```bash
PYTHONPATH=src:. python scripts/llada_value_offline_audit.py results/llada_value_kernel_20261108
```
