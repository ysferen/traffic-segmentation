#!/usr/bin/env bash
set -euo pipefail
case "${1:-}" in
    final) exec python3 -B -u scripts/final_eval.py ;;
    smoke|train|sweep|boundary|depth|combined) ;;
    *) echo "Unknown training group" >&2; exit 2 ;;
esac
args=(--cityscapes-root /cityscapes --pidnet-repo /pidnet
      --checkpoint /weights/PIDNet_S_Cityscapes_val.pt --batch-size 2 --workers 2)
out="/runs/pidnet-s_${SLURM_JOB_ID:?}"
if [[ $1 == boundary || $1 == depth || $1 == combined ]]; then
    python3 -B -u scripts/study.py "$1" "${args[@]}" --smoke --output "${out}_smoke"
    python3 -B -u scripts/study.py "$1" "${args[@]}" --output "${out}_$1"
    exit 0
fi
if [[ $1 == sweep ]]; then
    args+=(--sweep)
fi
python3 -B -u scripts/finetune_pidnet.py "${args[@]}" --smoke --output "${out}_smoke"
if [[ $1 == train ]]; then
    python3 -B -u scripts/finetune_pidnet.py "${args[@]}" --output "${out}_paired"
elif [[ $1 == sweep ]]; then
    python3 -B -u scripts/finetune_pidnet.py "${args[@]}" --output "${out}_sweep"
fi
