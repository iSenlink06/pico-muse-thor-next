#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
BIN="$ROOT_DIR/build/pico-muse"
if [[ ! -x "$BIN" && -x "$ROOT_DIR/bin/pico-muse" ]]; then
    BIN="$ROOT_DIR/bin/pico-muse"
fi

if [[ -d "$ROOT_DIR/cuda13/rt/bin" ]]; then
    export PATH="$ROOT_DIR/cuda13/rt/bin:$PATH"
fi
CUDA13_LD=""
for _d in "$ROOT_DIR/cuda13/cublas/lib" "$ROOT_DIR/cuda13/compat" "$ROOT_DIR/cuda13/rt/lib"; do
    if [[ -d "$_d" ]]; then
        CUDA13_LD="${CUDA13_LD:+$CUDA13_LD:}$_d"
    fi
done
if [[ -n "$CUDA13_LD" ]]; then
    export LD_LIBRARY_PATH="${CUDA13_LD}:${LD_LIBRARY_PATH:-}"
fi

MUSE_ROOT="${PICO_MUSE_ROOT:-$ROOT_DIR/models/muse-glimmer-1.5}"
MODEL_DIR="${PICO_MUSE_MODEL_DIR:-$MUSE_ROOT/Muse-Glimmer-1.5-30B-NVFP4}"
DFLASH2_DIR="${PICO_MUSE_DFLASH2_DIR:-$MUSE_ROOT/Muse-Glimmer-1.5-30B-NVFP4-assistant}"
SUBSPACE_PATH="${PICO_MUSE_SUBSPACE:-$MUSE_ROOT/abliteration_edit.safetensors}"
EFFORT="${PICO_EFFORT:-low}"
# Engine supports up to --max-slots 8 (1M ctx Q8_0); default 4 keeps per-slot latency higher and overflows cleanly in clusters.
MAX_SLOTS="${PICO_MAX_SLOTS:-4}"
MAX_CONTEXT="${PICO_MAX_CONTEXT:-1048576}"
KV_DTYPE="${PICO_KV_DTYPE:-q8_0}"
ALIAS="${PICO_ALIAS:-muse-glimmer-1.5-30b}"
HOST="${PICO_HOST:-0.0.0.0}"
PORT="${PICO_PORT:-8080}"
EXTRA_ARGS="${PICO_EXTRA_ARGS:-}"

exec "$BIN" \
    --model "$MODEL_DIR" \
    --dflash2 "$DFLASH2_DIR" \
    --subspace "$SUBSPACE_PATH" \
    --effort "$EFFORT" \
    --max-slots "$MAX_SLOTS" \
    --max-context "$MAX_CONTEXT" \
    --kv-dtype "$KV_DTYPE" \
    --vision-on-demand \
    --serve-http \
    --host "$HOST" \
    --port "$PORT" \
    --alias "$ALIAS" \
    $EXTRA_ARGS
