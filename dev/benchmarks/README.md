# Model efficiency benchmarks

Measure CarNet inference and training on periodic diamond Si or bcc Fe. The model benchmarks
use resident graphs and report step time and peak allocated CUDA memory.
Run the following commands from the CarNet repository root with the CarNet
environment’s Python interpreter.

| Program | Use |
|---|---|
| `bench_ase.py` | Time ASE NVE or NVT steps through CarnetCalculator on moving Si. |
| `bench_model.py` | Measure a nonmagnetic full-storage or compact model at one size. |
| `bench_magnetic.py` | Measure noncollinear energy, spatial and magnetic forces, or a training step. |
| `sweep.py` | Compare implementations across a model matrix. Use `--list` to preview it. |
| `capacity.py` | Double the atom count to CUDA OOM and refine the capacity bracket for one workload. |

TileLang is opt-in. Include it only when explicitly requested. Use
`--implementations full dense triton tilelang` for the sweep,
`--include-tilelang` for the magnetic comparison, or `--backend tilelang`
for a single compact model.

## ASE molecular dynamics

Use the same Si-compatible checkpoint or exported model for each run. These
examples use an exported CUDA potential and append one JSON record per size.
The default is ALCHEMI on CUDA and matscipy otherwise. ALCHEMI runs require the optional `gpu` extra.

```bash
python dev/benchmarks/bench_ase.py si.pt --neighbor-backend matscipy --out md.jsonl
for skin in 0 0.25 0.5 1.0; do
    python dev/benchmarks/bench_ase.py si.pt --neighbor-backend alchemi --skin "$skin" --out md.jsonl
done
```

The default sweep doubles from 4,096 to 131,072 atoms. Use `--sizes 4096 8192`
for a shorter sweep. Each run starts from the same perturbed diamond Si
structure and seeded 300 K velocities. The model supplies the physical cutoff.
The default NVE run uses velocity Verlet. For a 300 K skin comparison, add
`--ensemble nvt --warmup 1000 --steps 1000` to both commands. This uses ASE
Langevin dynamics with a friction of 0.01 per fs. At a 1 fs timestep, the first
picosecond is discarded and the next is timed. Check that the temperature
and crystal structure have stabilized before interpreting timings.

Timings include temperature sampling every ten steps,
integration, ASE calculator calls, neighbor updates, transfers, energy and
forces. Stress, logging, trajectory writes and the initial force call are
excluded. The defaults are `--warmup 4 --steps 48 --timestep-fs 1`.

Throughput in ns/day uses the mean wall time including rebuilds. Check
`rebuilds` and increase `--steps` if the trajectory misses rebuild cycles.
Independent trajectories can diverge. Compare forces on identical structures
separately. The model-only `forces` workload reuses a graph
already on the device.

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

The capacity and sweep drivers share a `.bench-cache/` directory under the
results directory. Use a fresh results directory for each source revision and
environment. Single-size workers can opt in with `--cache-dir PATH`. Remove
the cache after the run if you no longer need it. It is separate from JSONL
measurements and can occupy several GiB for million-atom graphs.

- Initialize weights once per model configuration, seed and construction dtype
  from the full-storage reference. Compact workers load its CPU state strictly.
  The full-storage baseline still constructs its own model. Frozen workers
  reuse the exported model for the same parameters, configuration and profile.
- Reuse CPU graphs by cell, geometry settings, cutoff and seed. Store reciprocal
  indices with the exact edge ordering. Share doubling points across searches
  and retain the latest successful refinement graph for confirmation.
- Reuse one worker during doubling and bisection. Each point constructs a
  fresh model and optimizer, releases unused CUDA allocations and resets peak
  statistics. The worker retains imports, compiled kernels and CPU coupling
  tables. Shut it down and confirm the largest success in a fresh process,
  including when the limit is a doubling point. Use the final confirmation
  for a repeated size. Check
  `initial_parameters_sha256` against the same-weight verification run.
  Inspect `cache_hits`, `prepare_ms`, `setup_ms` and `worker_ms` (capacity
  searches only) separately from `samples_ms`. Setup includes preparation.

The first point is 1,024 atoms unless overridden with `--start`. An OOM there
ends the case with no success. Otherwise double to failure and bisect the
bracket with one warmup and one sample. The default resolution is 256 atoms
for full storage. Compact searches stop within 1,024 atoms or 2% of the
largest success, whichever is larger. Pass `--resolution` for a fixed interval. Confirm the highest success with five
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
accepted points. If fresh confirmation disagrees with a full timing at the
same size, the search stops and records the confirmation as unaccepted.
Resuming retries that confirmation. A short probe can still fail a longer
confirmation and trigger downward refinement. The driver does not verify
that installed dependencies stayed unchanged.

## Diagnostics

`profiling/` contains the stage profiler used by `bench_model.py --profile`,
a saved-trace summarizer, and GPU kernel replay and weight-gradient tools.
Run the diagnostic CLIs as modules from the repository root, for example
`python -m dev.benchmarks.profiling.replay_kernels --help`.
The standalone full-storage operator comparison lives in
`legacy/bench_tensor_ops.py`.
