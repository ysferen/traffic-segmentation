#!/usr/bin/env bash
#SBATCH --job-name=seg-transfer
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=../logs/transfer-%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
[[ "$(git rev-parse HEAD)" == "$SEG_COMMIT" && -z "$(git status --porcelain)" ]] || { echo "Checkout changed"; exit 1; }
root=$(cd .. && pwd -P)
models=(pidnet-s pidnet-m pidnet-l gcnet-s gcnet-m gcnet-l)
model=${models[$SLURM_ARRAY_TASK_ID]}
export ENROOT_MAX_PROCESSORS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mounts="$PWD:/work:ro,$root/cityscapes:/cityscapes:ro,$root/checkpoints:/weights:ro,$root/runs:/runs"
if [[ $model == gcnet-* ]]; then
    mounts+=",$root/GCNet:/model:ro,$SEG_CACHE:/cache:ro"
else
    mounts+=",$root/PIDNet:/model:ro"
fi
echo "$model $SEG_COMMIT $SEG_IMAGE"
srun --container-image="$SEG_IMAGE" --container-mounts="$mounts" --container-workdir=/work \
    env SEG_IMAGE="$SEG_IMAGE" SEG_COMMIT="$SEG_COMMIT" SLURM_JOB_ID="$SLURM_JOB_ID" \
    bash scripts/hpc/transfer_inside.sh "$model" "$SLURM_ARRAY_JOB_ID"
