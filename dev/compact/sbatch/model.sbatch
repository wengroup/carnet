#!/bin/bash -l
# Stage 2.4 model-level benchmark: the compact IP under each strategy combination,
# for one weight and depth: sbatch model.sbatch 2 3
# Submit all groups in parallel with submit_model.sh.

#SBATCH --job-name=carnet-model
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH --qos=high
#SBATCH --time=2-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --gpus=1

set -u
L=$1
LAYERS=$2
CODE=${CODE:-$HOME/Packages/carnet}
OUT=${BENCH_SCRATCH:-$HOME/playground/scratch}/carnet_compact/stage2/model_L${L}_layers${LAYERS}_${SLURM_JOB_ID}.jsonl

module purge
conda activate carnet  # read-only use

mkdir -p "$(dirname "$OUT")"
nvidia-smi
cd "$CODE/dev/compact"

# edge strategy : atom strategy; dense is the Stage 1 reference
COMBOS="dense:dense shared:shared harmonic_first:folded harmonic_first:self_folded edge_frame:folded edge_frame:self_folded"

status=0
for system in nacl:1000 nacl:4096; do
    for combo in $COMBOS; do
        python bench.py --model compact --L "$L" --layers "$LAYERS" --F 128 \
            --system "$system" --steps energy,forces,train \
            --edge-strategy "${combo%%:*}" --atom-strategy "${combo##*:}" \
            --device cuda --out "$OUT" || status=1
    done
done
exit $status
