#!/usr/bin/env bash
# Offline val_loss + (horizon x action-dim) attribution inside stage2-eval.
# Usage:
#   bash scripts/run_val_loss.sh <checkpoint_dir> <val_dataset> <out_json> [extra args...]
set -euo pipefail

CKPT="${1:?usage: $0 <checkpoint_dir> <val_dataset> <out_json> [extra...]}"
VAL_DS="${2:?usage: $0 <checkpoint_dir> <val_dataset> <out_json> [extra...]}"
OUT_JSON="${3:?usage: $0 <checkpoint_dir> <val_dataset> <out_json> [extra...]}"
shift 3

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HARNESS=$(cd "$HERE/.." && pwd)
PY=${PY:-/opt/conda/bin/python}

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export NO_ALBUMENTATIONS_UPDATE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$HARNESS:${PYTHONPATH:-}"

cd "$HARNESS"
exec "$PY" -m robofinals.applications.eval.entrypoints.val_loss_eval \
  --checkpoint "$CKPT" \
  --val-dataset "$VAL_DS" \
  --out-json "$OUT_JSON" \
  "$@"
