#!/bin/bash
# Submit the Stage 2.4 model-level benchmarks as parallel jobs, one per weight and
# depth. Run on the lab login node from this directory. Results go to
# ${BENCH_SCRATCH:-$HOME/playground/scratch}/carnet_compact/stage2/; set CODE and BENCH_SCRATCH to override.
set -eu
for L in 2 3; do
    for layers in 2 3; do
        sbatch --job-name="carnet-model-L$L-x$layers" model.sbatch "$L" "$layers"
    done
done
