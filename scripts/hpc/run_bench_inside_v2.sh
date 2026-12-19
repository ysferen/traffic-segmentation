#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-pidnet-s}"
LIMIT="${LIMIT:-5}"
RESOLUTIONS="${RESOLUTIONS:-512x1024 768x1536 1024x2048}"
SCRIPT="${SCRIPT:-/work/scripts/eval_benchmark_v2.py}"
PREPROC_DEVICE="${PREPROC_DEVICE:-gpu}"
SAVE_PREDS="${SAVE_PREDS:-0}"
NO_DEPLOY="${NO_DEPLOY:-0}"

# Optional overrides (auto-selected from MODEL if left empty)
CHECKPOINT="${CHECKPOINT:-}"
GCNET_CONFIG="${GCNET_CONFIG:-}"
ALIGN_CORNERS="${ALIGN_CORNERS:-}"

PKG_DIR=$(mktemp -d /tmp/seg-pkgs.XXXXXX)
trap 'rm -rf "$PKG_DIR"' EXIT

export PIP_CACHE_DIR=/cache/pip
export TORCH_HOME=/cache/torch
export PYTHONPATH="${PKG_DIR}:${PYTHONPATH:-}"

EXTRA_ARGS=(--preproc-device "$PREPROC_DEVICE")
[ "$SAVE_PREDS" = "1" ] && EXTRA_ARGS+=(--save-preds)
[ "$NO_DEPLOY" = "1" ] && EXTRA_ARGS+=(--no-deploy)

case "$MODEL" in
  gcnet-s|gcnet-m|gcnet-l)
    if [ -f /cache/gcnet-pkgs.tar ]; then
      tar -xf /cache/gcnet-pkgs.tar -C "$PKG_DIR"
    else
      pip install --target="$PKG_DIR" --no-deps \
        /cache/wheels/mmcv-2.1.0-cp310-cp310-linux_x86_64.whl \
        "mmengine==0.10.4" "addict" "yapf" "termcolor" "rich" \
        "pygments" "markdown-it-py" "mdurl" "ftfy" "regex" "prettytable" "wcwidth"
      tar -cf /cache/gcnet-pkgs.tar -C "$PKG_DIR" .
    fi

    if [ -z "$CHECKPOINT" ]; then
      CHECKPOINT="/work/checkpoints/${MODEL}_cityscapes.pth"
    fi
    [ -f "$CHECKPOINT" ] || { echo "ERROR: Checkpoint not found: $CHECKPOINT (pass CHECKPOINT=... to override)"; exit 1; }

    [ "${ALIGN_CORNERS:-0}" = "1" ] && EXTRA_ARGS+=(--align-corners)
    [ -n "$GCNET_CONFIG" ] && EXTRA_ARGS+=(--gcnet-config "$GCNET_CONFIG")

    python3 "$SCRIPT" \
      --model "$MODEL" \
      --gcnet-repo /work/GCNet \
      --checkpoint "$CHECKPOINT" \
      --cityscapes-root /work/cityscapes \
      --resolutions $RESOLUTIONS \
      --limit "$LIMIT" \
      --out-dir /work/runs \
      "${EXTRA_ARGS[@]}"
    ;;

  pidnet-s|pidnet-m|pidnet-l)
    if [ -z "$CHECKPOINT" ]; then
      case "$MODEL" in
        pidnet-s) CHECKPOINT="/work/checkpoints/PIDNet_S_Cityscapes_val.pt" ;;
        pidnet-m) CHECKPOINT="/work/checkpoints/PIDNet_M_Cityscapes_val.pt" ;;
        pidnet-l) CHECKPOINT="/work/checkpoints/PIDNet_L_Cityscapes_val.pt" ;;
      esac
    fi
    [ -f "$CHECKPOINT" ] || { echo "ERROR: Checkpoint not found: $CHECKPOINT (pass CHECKPOINT=... to override)"; exit 1; }

    # Default align_corners=True for PIDNet to match official validation mIoU
    [ "${ALIGN_CORNERS:-1}" = "1" ] && EXTRA_ARGS+=(--align-corners)

    python3 "$SCRIPT" \
      --model "$MODEL" \
      --pidnet-repo /work/PIDNet \
      --checkpoint "$CHECKPOINT" \
      --cityscapes-root /work/cityscapes \
      --resolutions $RESOLUTIONS \
      --limit "$LIMIT" \
      --out-dir /work/runs \
      "${EXTRA_ARGS[@]}"
    ;;

  *)
    echo "ERROR: Unsupported MODEL='$MODEL'. Expected one of: gcnet-s, gcnet-m, gcnet-l, pidnet-s, pidnet-m, pidnet-l"
    exit 1
    ;;
esac
