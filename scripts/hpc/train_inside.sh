#!/usr/bin/env bash
set -euo pipefail
case "${1:-}" in
    smoke|train) ;;
    *) echo "Expected smoke or train" >&2; exit 2 ;;
esac
args=(--cityscapes-root /cityscapes --pidnet-repo /pidnet
      --checkpoint /weights/PIDNet_S_Cityscapes_val.pt --batch-size 2 --workers 2)
out="/runs/pidnet-s_${SLURM_JOB_ID:?}"
python3 -B -u scripts/finetune_pidnet.py "${args[@]}" --smoke --output "${out}_smoke"
if [[ $1 == train ]]; then
    python3 -B -u scripts/finetune_pidnet.py "${args[@]}" --output "${out}_paired"
fi
