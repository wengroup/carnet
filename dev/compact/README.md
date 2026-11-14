# Model efficiency benchmarks

`bench.py` measures a full-storage or compact model on jittered periodic
rocksalt NaCl or diamond Si. `forces` predicts energy and forces in evaluation
mode with parameter gradients disabled. `train` includes energy, force and stress
losses, parameter backward and an AdamW update. Neighbor construction is excluded
from these timed workloads. `md` is available for a separate full-step workload.

```sh
python dev/compact/bench.py --system si:1000 --model compact --L 2 --layers 2 \
    --F 128 --steps forces,train --device cuda --warmup 5 --repeats 20 \
    --out measurements.jsonl
```

Each workload starts from the same seeded model parameters. Warmup times and all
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
