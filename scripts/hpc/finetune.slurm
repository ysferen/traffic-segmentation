#!/usr/bin/env bash
#SBATCH --job-name=pidnet-pair
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=../logs/pidnet-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export ENROOT_MAX_PROCESSORS="${ENROOT_MAX_PROCESSORS:-1}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
: "${SEG_PIDNET:?}" "${SEG_DATA:?}" "${SEG_WEIGHTS:?}" "${SEG_IMAGE:?}" "${SEG_COMMIT:?}"
if [[ $(git rev-parse HEAD) != "$SEG_COMMIT" || -n $(git status --porcelain) ]]; then
    echo "Checkout changed after submission. Submit again from a clean checkout." >&2
    exit 1
fi
workspace=$(cd .. && pwd -P)
echo "Job $SLURM_JOB_ID, revision $SEG_COMMIT, image $SEG_IMAGE"
echo "Cityscapes $SEG_DATA, PIDNet $SEG_PIDNET, weights $SEG_WEIGHTS"
srun --container-image="$SEG_IMAGE" \
    --container-mounts="$PWD:/work:ro,$SEG_PIDNET:/pidnet:ro,$SEG_DATA:/cityscapes:ro,$SEG_WEIGHTS:/weights:ro,$workspace/runs:/runs" \
    --container-workdir=/work \
    env SEG_COMMIT="$SEG_COMMIT" SEG_IMAGE="$SEG_IMAGE" SLURM_JOB_ID="$SLURM_JOB_ID" \
    bash /work/scripts/hpc/train_inside.sh "$1"
