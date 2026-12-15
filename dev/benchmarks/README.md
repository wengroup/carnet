# Model efficiency benchmarks

Measure CarNet inference and training on periodic diamond Si or bcc Fe. The model benchmarks
use resident graphs and report step time and peak allocated CUDA memory.
Run the following commands from the CarNet repository root with the CarNet
environment’s Python interpreter.

| Program | Use |
|---|---|
| `bench_model.py` | Measure a nonmagnetic full-storage or compact model at one size. |
| `bench_magnetic.py` | Measure noncollinear energy, spatial and magnetic forces, or a training step. |
| `sweep.py` | Compare implementations across a model matrix. Use `--list` to preview it. |
| `capacity.py` | Double the atom count to CUDA OOM and refine the capacity bracket for one workload. |

TileLang is opt-in. Include it only when explicitly requested. Use
`--implementations full dense triton tilelang` for the sweep,
`--include-tilelang` for the magnetic comparison, or `--backend tilelang`
for a single compact model.

## Capacity and timing

Use the CarNet environment's interpreter from the repository root. These examples
use the lab environment. Each search runs on one CUDA device.

```sh
py=/home/mjwen/.conda/envs/carnet_dev/bin/python
"$py" dev/benchmarks/capacity.py --mode no_parity --structure si --step forces \
    --out si.jsonl -- --backend triton --backend-preset --L 2 --layers 2 --F 128
"$py" dev/benchmarks/capacity.py --mode noncollinear --structure fe --step train \
    --out fe.jsonl -- --backend triton --L 2 --layers 2 --F 128
"$py" dev/benchmarks/capacity.py --mode noncollinear --structure fe --step forces \
    --frozen --out fe-frozen.jsonl -- --backend triton --L 2 --layers 2 --F 128
```

The driver uses Si unless given `--structure fe`. Each worker also accepts
`--system si:1024`, `--system fe:1024` or explicit repeats such as `fe:8x8x8`.
The 5 Å cutoff gives 28 directed neighbors for diamond Si (5.43 Å with seeded
Gaussian displacements of 0.05 Å standard deviation per coordinate) and 58
for bcc Fe (2.87 Å). Uniform Fe coordinate offsets of ±0.0075 Å break force
cancellation while keeping the outer neighbor shell inside the cutoff.
Fe moment directions are isotropic with magnitudes uniform from 2.1 to 2.3 μB.
The benchmark uses seed zero with independent streams for Fe directions,
positions and magnitudes. Si retains the original standard normal moment components.

Pass `--model full` before `--` for the full-storage baseline. Compact
nonmagnetic runs can select the bundled settings with `--backend-preset`
after `--` or specify individual strategies. Magnetic compact runs already
use the bundled backend settings. The compact nonmagnetic strategy check
runs at the first size only. Verify numerical agreement separately before a sweep.
Frozen runs export the same seeded weights with 512 spline intervals and load
the artifact before timing. They support FP32 compact force inference only.
The capacity driver defaults to Triton for frozen runs. Use the torch backend
for CPU worker checks.

The first point is 1,024 atoms unless overridden with `--start`. An OOM there
ends the case with no success. Otherwise double to failure and bisect the
bracket with one warmup and one sample. The default resolution is 256 atoms
for full storage and 1,024 for compact. Confirm the highest success with five
warmups and eight samples, refining downward if necessary. Each successful
point must also complete a finite-output check.

The last JSONL row gives the search bounds (`largest_success`, `smallest_oom`)
and separate full timing bounds (`largest_timed_success`, `smallest_timed_oom`).
The latter upper bound can be farther away than the short-probe resolution.
Use accepted, successful records with `capacity_probe=false` for timing curves.
An OOM in warmup, timing or validation counts as failure. A cuBLAS allocation
error counts only with less than 64 MiB free and peak PyTorch allocation above
80% of the device. The record retains the error and memory readings. Setup
errors, nonfinite outputs and other failures stop the search.

To continue an interrupted search, repeat the same command with `--resume`
before `--`. Keep the same pinned packages, environment and GPU. The driver
checks its scripts, options and external GPU schedule file, then reuses
accepted points. It does not verify that installed dependencies stayed unchanged.

## Diagnostics

`profiling/` contains the stage profiler used by `bench_model.py --profile`,
a saved-trace summarizer, and GPU kernel replay and weight-gradient tools.
Run the diagnostic CLIs as modules from the repository root, for example
`python -m dev.benchmarks.profiling.replay_kernels --help`.
The standalone full-storage operator comparison lives in
`legacy/bench_tensor_ops.py`.
