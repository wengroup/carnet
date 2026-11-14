# Model efficiency benchmarks

`bench.py` measures a full-storage or compact model on jittered periodic
rocksalt NaCl or diamond Si. `forces` predicts energy and forces in evaluation
mode with parameter gradients disabled. `train` includes energy, force and stress
losses, parameter backward and an AdamW update. Neighbor construction is excluded
from these timed workloads. Model inputs are already on the execution device.
The legacy opt-in `md` workload is application-level and excluded from model
comparison and backend selection.

```sh
python dev/compact/bench.py --system nacl:1000 --model compact --L 2 --layers 2 \
    --F 128 --steps forces,train --device cuda --warmup 5 --repeats 20 \
    --out measurements.jsonl
```

Each workload starts from the same seeded model parameters. The benchmark
constructs canonical full-model parameters on CPU and copies them into compact
models before timing; `initial_parameters_sha256` verifies equality across
implementations. This is benchmark setup only, not production model execution.
The older 261113 pilot used a common seed without copying weights, so its
full/compact weights were not identical; the matched Stage 4 pilot supersedes
those measurements for strict implementation comparisons. Warmup times and all
individual measured times are retained alongside the median and quartiles. CUDA
peak memory is measured for the complete timed workload, both in total and above
its baseline allocation. Setup and first-use compilation are outside steady-state
timings. A failed dense-reference check prevents timing; reference OOM is labeled
explicitly and still allows candidate capacity measurements.

## Repeated model matrix

`sweep.py` runs one row of the matrix in serial subprocesses. The default pilot covers
NaCl with 1000 atoms, L=2, 128 channels, and two or three layers. Si, small
systems and other model settings remain available through explicit arguments;
the expanded matrix is reserved for requested or critical comparisons.
Each row compares full PyTorch, compact dense PyTorch, Triton and TileLang using
three trials, five warmups and twenty measurements per workload. Model and input
seeds stay fixed to measure timing variability; implementation order rotates
between trials. OOM results remain visible in the summary. An existing task
output directory prevents accidental overwriting.

```sh
python dev/compact/sweep.py --list
python dev/compact/sweep.py --task-index 0 --out results
```

For the expanded matrix, explicitly select `--systems nacl:1000 si:1000
--L 2 3 --layers 2 3 --channels 64 128 256`. Profiling is opt-in and should
be run separately from timing comparisons.

Slurm submission belongs in a dated experiment directory with its own
`submit.py`, source provenance and README. An array can select matrix rows through
`--task-index`; serialize tasks when sharing one reserved GPU. Raw measurements
and logs are kept per implementation/trial. `summary.jsonl` reports trial medians,
their standard deviation and the largest observed whole-workload peak memory.

## Major-stage profiling

`profiling.py` implements `bench.py --profile`, a profile-only invocation:
only warmups and one profiled step per workload run, with no timing samples.
`sweep.py --profile` completes every timing trial first, then launches separate
profile-only subprocesses per implementation. Profiles are stored in
`*-profile.jsonl` and excluded from `summary.jsonl`. A profile failure makes the
sweep exit unsuccessfully while preserving timing results.

CPU scope times are inclusive and may overlap, so they must not be summed.
Scope GPU times are omitted because asynchronous derivative work may escape CPU
scope attribution. CUDA activity records and `device/total_activity` report GPU
execution durations with overlapping annotation ranges excluded. These durations
exclude host idle gaps and are distinct from workload wall-clock time. Per-scope
memory is signed net allocation, not a peak. Whole-workload peak memory belongs
to the separate timing records. Profile failures are recorded as `profile_error`.

## Nonmagnetic acceptance and ASE integration

`tests/compact/test_acceptance.py` checks the direct float32 GPU backends against
full-storage and compact dense PyTorch references for energies, forces, stress
and force-loss parameter gradients. The whole-model cases use 216-atom NaCl,
L=2, 128 channels and two/three layers. Float64 is confined to the PyTorch
references. Construct those references natively in float64 before loading the
shared float32 weights, so reference coefficients retain double precision.

The integration test performs three Lightning training steps, saves and reloads
a checkpoint, checks running/EMA predictions through ASE and takes two short ASE
dynamics steps. Synthetic targets exercise the workflow; this is not a physical
accuracy or stability assessment.

```sh
python -m pytest tests/compact/test_acceptance.py -k triton
python -m pytest tests/compact/test_acceptance.py -k tilelang
```

Reconstruct compact checkpoints in ASE by explicitly selecting their model class:

```python
from carnet.compact.model import InteratomicPotential
from carnet.ext.ase.calculator import CarnetCalculator

atoms.calc = CarnetCalculator(
    "compact.ckpt", device="cuda", model_cls=InteratomicPotential
)
```

The checkpoint model configuration specifies the strategies and backend. Dense
PyTorch remains the explicit reference and portable alternative; GPU backends do
not silently fall back when unavailable.

## Execution selection

Model constructors retain portable defaults: `edge_strategy="dense"`,
`atom_strategy="dense"`, `backend="torch"`. These select the compact dense
PyTorch reference on CPU or CUDA. They do not automatically choose a GPU kernel.

For a fused GPU model, explicitly set both strategies and the backend:

```python
model = InteratomicPotential(
    **config,
    edge_strategy="fused",
    atom_strategy="fused",
    backend="tilelang"
)
```

Triton remains an independently selectable alternative (`backend="triton"`).
Both GPU backends passed the nonmagnetic acceptance and checkpoint/ASE workflow;
performance recommendations are scoped to the measured device and workload.
Normalization and path parameterization stay fixed in these implementation
comparisons. Scientific retraining, capacity sweeps, aligned-edge GPU kernels
and magnetic GPU optimization are separate deferred work.

### Matched pilot recommendation

The RTX 5090 pilot (`261114-stage4-matched-pilot`, array 17415) uses identical
initial weights across full PyTorch, compact dense, Triton and TileLang. For
1000-atom NaCl, L=2, 128 channels and two/three layers, TileLang is the measured
GPU recommendation: 2.3–2.5 times faster energy-plus-force inference and 2.0–2.1
times faster training than compact dense, with 73–75% less peak training GPU
allocation. These are medians across three trials. Triton remains an accepted
explicit alternative; portable constructor defaults remain dense PyTorch.

Use model energy-plus-force inference and training timing/memory for this
selection. Neighbor rebuilding, ASE stepping and host input/output transfers
are excluded. The opt-in `md` workload is an application-level experiment and
must be reported separately; its results do not determine the model backend.
The earlier fixed-seed pilot is preserved, but the matched run is the strict
implementation comparison. Detailed model-only measurements are in the design
report and the run's JSONL outputs.
