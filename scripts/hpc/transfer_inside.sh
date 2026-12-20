#!/usr/bin/env bash
set -euo pipefail
model=$1
if [[ $model == gcnet-* ]]; then
    pkg=$(mktemp -d /tmp/seg-transfer.XXXXXX)
    trap 'rm -rf "$pkg"' EXIT
    tar -xf /cache/gcnet-pkgs.tar -C "$pkg"
    export PYTHONPATH="$pkg:${PYTHONPATH:-}"
fi
out="/runs/transfer-$2"
args=("$model" --repo /model)
python3 -B -u scripts/transfer.py "${args[@]}" --smoke --output "$out/smoke/$model"
sweep=/runs/pidnet-s_37579_sweep
if [[ $model == pidnet-s && -f $sweep/complete.json && -f $sweep/w1_epoch5.pt && -f $sweep/w4_epoch5.pt && -f $sweep/w8_epoch5.pt ]]; then
    args+=(--reuse "$sweep")
fi
python3 -B -u scripts/transfer.py "${args[@]}" --output "$out/$model"
