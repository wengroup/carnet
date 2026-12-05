# Model efficiency benchmarks

Measure CarNet inference and training on periodic silicon. The model benchmarks
use resident graphs and report step time and peak allocated CUDA memory.
Run the following commands from the CarNet repository root with the CarNet
environment’s Python interpreter.

| Program | Use |
|---|---|
| `bench_model.py` | Measure a nonmagnetic full-storage or compact model at one size. |
| `bench_magnetic.py` | Measure noncollinear energy, spatial and magnetic forces, or a training step. |
| `sweep.py` | Compare implementations across a model matrix. Use `--list` to preview it. |
| `capacity.py` | Double the atom count to CUDA OOM and refine the capacity bracket for one workload. |

```sh
python dev/benchmarks/bench_model.py --model compact --backend triton \
    --edge-strategy fused --atom-strategy fused --system si:1024 \
    --L 2 --layers 2 --F 128 --steps forces,train --device cuda --out timing.jsonl

python dev/benchmarks/capacity.py --mode noncollinear --model compact --step train \
    --out capacity.jsonl -- --backend triton --L 2 --layers 2 --F 128
```

For compact nonmagnetic capacity runs, the first size includes the strategy
comparison. Later sizes time the same strategy directly. Only an OOM during
workload warmup or timing sets the upper bound. Setup and validation failures
stop the search. Run tuning and profiling separately.

Use each program’s `--help` for execution, profiling, and measurement options.

## Diagnostics

`profiling/` contains the stage profiler used by `bench_model.py --profile`,
a saved-trace summarizer, and GPU kernel replay and weight-gradient tools.
Run the diagnostic CLIs as modules from the repository root, for example
`python -m dev.benchmarks.profiling.replay_kernels --help`.
The standalone full-storage operator comparison lives in
`legacy/bench_tensor_ops.py`.
