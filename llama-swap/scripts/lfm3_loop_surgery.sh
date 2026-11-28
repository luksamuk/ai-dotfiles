#!/usr/bin/env bash
# LFM3 1.7B depth-loop surgery (training-free):
# executes layers 8-11 twice with damping alpha 0.5 (post_attention_norm +
# post_ffw_norm scaled x0.5 on originals and copies). 24 -> 28 layers.
# Method: vaultpls/LFM3-1.7B-Looped (scripts loop_gguf_k.py + check_loop_gguf.py
# vendored here; LFM Open License v1.0 inherited from the base model).
# Source base GGUF comes from download-models.sh entry lfm3-1.7b-loop
# (LiquidAI/LFM3-1.7B-GGUF LFM3-1.7B-Q8_0.gguf, sha256 8f6b2418...af20b6).
# Expects python3 with numpy (env -u PYTHONPATH to dodge site overrides).
set -euo pipefail

MODELS_DIR="${HOME}/.llama-models/lfm3-1.7b"
SRC="${MODELS_DIR}/LFM3-1.7B-Q8_0.gguf"
DST="${MODELS_DIR}/LFM3-1.7B-loop-8-11-Q8_0.gguf"
HERE="$(cd "$(dirname "$0")" && pwd)"

if [ ! -f "$SRC" ]; then
  echo "missing source: $SRC (run ./download-models.sh lfm3-1.7b-loop first)"
  exit 1
fi
if [ -f "$DST" ]; then
  echo "output already exists: $DST (delete it to regenerate)"
  exit 0
fi

env -u PYTHONPATH python3 "${HERE}/loop_gguf_k.py" "$SRC" "$DST" 8 11 2 0.5
env -u PYTHONPATH python3 "${HERE}/check_loop_gguf.py" "$SRC" "$DST" 8 11 2 0.5
sha256sum "$DST"
