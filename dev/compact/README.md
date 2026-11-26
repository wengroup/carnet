# Model efficiency benchmarks

`bench.py` measures a full-storage or compact model on jittered periodic
diamond Si at a 5 Angstrom cutoff. `forces` predicts energy and forces in evaluation
mode with parameter gradients disabled. `train` includes energy, force and stress
losses, parameter backward and an AdamW update. Neighbor construction is excluded
from these timed workloads. Model inputs are already on the execution device.
The legacy opt-in `md` workload is application-level and excluded from model
comparison and backend selection.

```sh
python dev/compact/bench.py --system si:1024 --model compact --L 2 --layers 2 \
    --F 128 --steps forces,train --device cuda --warmup 5 --repeats 20 \
    --out measurements.jsonl
```

For single-sector nonmagnetic compact models, select weight preparation with
`--path-weight-mode original|packed|folded`. Triton and TileLang default to `folded` on the RTX 5090. Other targets default to `original`.
`packed` combines learned factors before multiplying radial outputs. `folded`
scales the rows and bias of the final radial projection before evaluating it.
The corresponding model constructor argument is `path_weight_mode`.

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

`sweep.py` runs one row of the matrix in serial subprocesses. The default development matrix has two rows:
L=2 and L=3, each with 128 channels, two layers and 1024 diamond Si atoms at a
5 Å cutoff. Use `--task-index 0` for L=2 and `--task-index 1` for L=3.
Each row compares full PyTorch, compact dense PyTorch, Triton and TileLang using
the default `--preset quick`, with one independent process per implementation.
Both timing presets exclude five warmup steps and measure ten steps per trial.
Use `--preset detailed` for three independent trials when comparing close results.
For exploratory scaling, including L=3 with 256 channels, use quick mode. Both entry points accept explicit warmup
and repeat counts; the sweep also accepts an explicit trial count. Model and input
seeds stay fixed to measure timing variability; implementation order rotates
between trials. OOM results remain visible in the summary. An existing task
output directory prevents accidental overwriting.

```sh
python dev/compact/sweep.py --list
python dev/compact/sweep.py --task-index 0 --out results
```

Use `--matrix full` for the 24 combinations of 512/1024 Si atoms, L=2/3,
two/three layers and 64/128/256 channels at the same cutoff. Preview them with
`python dev/compact/sweep.py --matrix full --list` and pass `--matrix full`
when executing a row. Explicit axis flags override either matrix. The timing
preset is independent of the matrix selection. Profiling is opt-in and should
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
Major-stage scope GPU times are omitted because asynchronous derivative work may escape CPU
scope attribution. CUDA activity records and `device/total_activity` report GPU
execution durations with overlapping annotation ranges excluded. These durations
exclude host idle gaps and are distinct from workload wall-clock time. Per-scope
memory is signed net allocation, not a peak. Whole-workload peak memory belongs
to the separate timing records. Profile failures are recorded as `profile_error`.

### Contraction attribution

During profiling, natto labels each contraction by backend class, output slot,
output row mode (`identity`, `indexed`, or `shared`), and whether channels are
retained or summed. This covers backward and double backward as well as forward.
The slots are `g` (output), `x` and `y` (inputs), and `w` (weights). A slot label
is **not** a derivative order: higher derivatives can evaluate `g` again.

`contraction/...` records attribute CUDA kernels through CUDA launch correlation IDs and the enclosing CPU scope on the
launching thread. GPU execution can occur after that CPU scope has ended. `direct_kernel_ms` and `direct_kernel_calls` count only Triton's direct
`_contract_kernel`; `device_ms` includes other CUDA work inside that call, such
as zero-filling and index preparation. These records overlap the aggregate
kernel records and must not be added to `device/total_activity`. Reconcile the
sum of direct kernel counts and durations with the aggregate `_contract_kernel`
record before interpreting a breakdown. This avoids substituting CPU scope
elapsed time for asynchronous GPU execution time.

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
`atom_strategy="fused"`, `backend="torch"`. For the fully dense PyTorch
reference, explicitly set `atom_strategy="dense"` as well as `edge_strategy="dense"`. They do not automatically choose a GPU kernel.

For a fused GPU model, explicitly set both strategies and the backend:

```python
model = InteratomicPotential(
    **config,
    edge_strategy="fused",
    atom_strategy="fused",
    backend="triton"
)
```

TileLang remains an independently selectable alternative (`backend="tilelang"`).
Both GPU backends passed the nonmagnetic acceptance and checkpoint/ASE workflow;
performance recommendations are scoped to the measured device and workload.
Normalization and path parameterization stay fixed in these implementation
comparisons. Scientific retraining, capacity sweeps, aligned-edge GPU kernels
and magnetic GPU optimization are separate deferred work.

### Measured GPU schedules

The RTX 5090 schedule comparison (`261115-schedule-final`, acceptance job 17460,
benchmark array 17461) uses identical initial weights across old and selected
implementations. The pilot is 1000-atom NaCl, L=2, 128 channels, and two/three layers.
Timings are medians of three independent trial medians, with five excluded warmups and
twenty measured steps per workload.

Triton is the recommended explicit GPU backend for this measured pilot after schedule
tuning. Its 32-channel tile now uses one warp. TileLang also improves with four ordinary
events per tile, retaining 32 channels, 128 threads, and 32-event shared-row reductions.
Both remain supported; the portable backend remains PyTorch, with no
automatic backend selection.

| Backend | Layers | Energy + forces, before → after (ms) | Training, before → after (ms) |
|---|---:|---:|---:|
| triton | 2 | 19.35 → 13.59 | 71.82 → 45.53 |
| tilelang | 2 | 16.58 → 15.82 | 55.06 → 51.71 |
| triton | 3 | 32.24 → 20.56 | 126.21 → 75.30 |
| tilelang | 3 | 26.86 → 25.29 | 96.14 → 89.47 |

Peak allocated GPU memory is unchanged by these schedule changes: 2 layers use 0.87 GiB
for inference and 1.49 GiB for training; 3 layers use 1.09 GiB for inference and 2.48
GiB for training.

All 18 final GPU acceptance checks passed, covering derivatives and the
training/checkpoint/ASE workflow. No test inputs or tolerances were changed. These are
the best schedules among the tested candidates on this pilot, not universal optima
across hardware and model sizes. Slower schedules and their tests are retained in the
run's `screening-summary.jsonl`; `comparison.jsonl` contains the repeated final
measurements. Run files live under
`/home/mjwen/playground/carnet_dev/261115-schedule-final/`.

Use model energy-plus-force inference and training timing/memory for selection. Neighbor
rebuilding, ASE stepping, host transfers, setup and compilation are excluded. The opt-in
`md` workload is an application-level experiment and must be reported separately. The
earlier `261114-stage4-matched-pilot` full/dense comparison is preserved as historical
evidence; its GPU recommendation predates these schedule changes. Detailed choices and
rejected alternatives are recorded in the technical design report.

### Optional harmonic-first GPU contraction

`edge_strategy="fused"` uses direct contraction on both Triton and TileLang.
Set `edge_strategy="fused_harmonic"` to opt into harmonic contraction shared across
channel tiles, with either GPU backend; keep `atom_strategy="fused"`.
The benchmark accepts the same choice via `--edge-strategy fused_harmonic`.
The existing `harmonic_first` strategy is a separate PyTorch implementation.
On `backend="torch"`, `fused_harmonic` uses the direct reference evaluation.

The RTX 5090 pilot found only a 2--3% whole-model benefit for TileLang and a
regression for Triton, so harmonic-first is not the default for either backend.
See `261115-harmonic-first-paired` under the lab development run directory for
repeated timings and memory; compilation and warmup were excluded.

### Explicit GPU calibration and profile comparison

Calibrate the actual model contractions, including force training, separately
from performance measurement:

```bash
python dev/compact/bench.py --model compact --backend triton --device cuda \
  --edge-strategy fused --atom-strategy fused --system si:1024 \
  --L 2 --F 128 --layers 2 --steps forces,train \
  --tune-gpu triton-profile.json --out calibration.jsonl

python dev/compact/bench.py --model compact --backend triton --device cuda \
  --edge-strategy fused --atom-strategy fused --system si:1024 \
  --L 2 --F 128 --layers 2 --steps forces,train --warmup 5 --repeats 20 \
  --gpu-profile triton-profile.json --out measured.jsonl
```

Use the same command without `--gpu-profile` for the paired default reference;
repeat trials and compare initial-parameter hashes. Substitute `tilelang` for
that backend. `--gpu-schedule '{"block_f":64,"num_warps":2}'` applies a validated
manual Triton override; TileLang accepts its own schedule fields. These settings
are not model hyperparameters or checkpoint contents. Profiles can also be
applied around a loaded model using `natto.ops.gpu_execution`.

Calibration writes the profile plus candidate JSONL (including rejected
candidates and setup cost). It does not emit model timing samples. Profile
application records the profile hash and cumulative hit/miss counts alongside
model timings and memory. Incompatible/missing entries fall back to defaults;
normal model execution never tunes. Compilation and warmup remain outside the
measured samples. Synthetic calibration is implementation/performance validation,
not scientific training or physical validation.


### Standard benchmark geometry

New runs use jittered diamond Si at a 5 Angstrom cutoff (28 directed neighbors
per atom for the standard cells). NaCl is no longer an active system choice;
historical run snapshots and measurements remain unchanged. Report both atoms
and directed edges. Use `--system si:512` or `si:1024`; capacity studies may use
explicit ASE conventional-cell repeats, for example `--system si:8x8x16`.
The architecture and feature-normalization settings otherwise remain unchanged.

## Reciprocal radial weights

The compact nonmagnetic benchmark defaults to `--radial-sharing reciprocal`.
Use `--radial-sharing directed` for the original one-weight-row-per-edge
calculation. Both modes retain all directed tensor products.

For a physical graph, prepare the indices once and pass them to the compact
potential on each evaluation:

```python
from carnet.compact.reciprocal import ReciprocalEdges

pairs = ReciprocalEdges.from_graph(edge_idx, integer_image_shifts).to(device)
energy, atomic_energies = model(
    edge_vectors, edge_idx.to(device), atom_types, num_atoms, reciprocal=pairs
)
```

Rebuild the metadata when the edge order, connectivity or image shifts change.
Reciprocal sharing requires a unique reverse for every edge. Omit the metadata for independent
directed-edge derivatives. Setting `radial_sharing="directed"` on the model
forces directed execution even when the caller supplies a pair map.

## Frozen inference export

Keep the regular compact checkpoint for exact inference and training resumption.
For a single-sector nonmagnetic potential, export a separate file after training:

```shell
python -m carnet.compact.frozen compact.ckpt inference.pt --weights ema
```

Select `running` (the default) or `ema` explicitly when comparing predictions.
Frozen inference requires float32 checkpoint weights for the selected parameter set
and records float32 as the inference dtype. The default table has 512 cubic intervals per layer. The export refuses an
existing destination. Reload with
`from carnet.compact.frozen import load_frozen` and
`model = load_frozen("inference.pt", device="cuda")`. Pass the usual compact
model inputs, including the optional reciprocal edge map. CUDA uses inline
Triton lookup; CPU uses the PyTorch reference. Keep coordinate gradients
enabled for forces and stress. Validate the approximation against the same
checkpoint and parameter set before deploying it, and export again after
fine-tuning.
