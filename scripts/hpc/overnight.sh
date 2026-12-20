#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
root=$(cd .. && pwd -P)
export SEG_COMMIT=$(git rev-parse HEAD)
export SEG_IMAGE="${SEG_IMAGE:-$HOME/containers/pytorch_24.03.sqsh}"
[[ -z $(git status --porcelain) ]] || { echo 'Dirty checkout'; exit 1; }
[[ -s $SEG_IMAGE ]] || { echo "Missing $SEG_IMAGE"; exit 1; }
mkdir -p "$root/logs" "$root/runs"
export SEG_CACHE="${SEG_CACHE:-}"
if [[ -z $SEG_CACHE ]]; then
    archive=$(find "$HOME" -maxdepth 7 -user "$USER" -name gcnet-pkgs.tar -type f -size +0c -print -quit 2>/dev/null || true)
    if [[ -n $archive ]]; then SEG_CACHE=$(dirname "$archive"); fi
fi
case "${1:-all}" in
    all) indices=0-5 ;;
    pidnet) indices=0-2 ;;
    gcnet) indices=3-5 ;;
    [0-5]) indices=$1 ;;
    *) echo 'Expected all, pidnet, gcnet or a task number 0-5'; exit 2 ;;
esac
if [[ $indices == 0-5 || $indices == 3-5 || $indices == [345] ]]; then
    if [[ -z $SEG_CACHE || ! -s $SEG_CACHE/gcnet-pkgs.tar ]]; then
        echo 'GCNet cache missing. Set SEG_CACHE to the directory containing gcnet-pkgs.tar.'
        if [[ $indices == 0-5 ]]; then indices=0-2; else exit 1; fi
    else
        echo "GCNet cache: $SEG_CACHE"
    fi
fi
echo "Revision $SEG_COMMIT, tasks $indices (0-2 PIDNet S/M/L, 3-5 GCNet S/M/L)"
job=$(sbatch --parsable --export=ALL --array="$indices%1" scripts/hpc/transfer.slurm)
job=${job%%;*}
echo "Submitted $job"
echo "squeue -j $job"
echo "tail -n 8 ../logs/transfer-${job}_*.log"
echo "cat ../runs/transfer-${job}/*/comparison.json"
