#!/usr/bin/env bash
set -u 

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
python train.py \
  --data-dir /path/to/deepglobe \
  --epochs 80 \
  --batch-size 6 \
  --patch-size 512 "$@"

echo "[DEV MODE] Script finished (even if errors occurred)"