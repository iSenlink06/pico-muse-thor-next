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
SUBSPACE_ALPHA="${PICO_MUSE_SUBSPACE_ALPHA:-}"
EFFORT="${PICO_EFFORT:-low}"
MAX_SLOTS="${PICO_MAX_SLOTS:-4}"
MAX_CONTEXT="${PICO_MAX_CONTEXT:-1048576}"
KV_DTYPE="${PICO_KV_DTYPE:-q8_0}"
ALIAS="${PICO_ALIAS:-muse-glimmer-1.5-30b}"
HOST="${PICO_HOST:-0.0.0.0}"
PORT="${PICO_PORT:-8080}"
WEB_DIR="${PICO_WEB_DIR:-$ROOT_DIR/web}"
API_KEY="${PICO_API_KEY:-}"
API_KEY_FILE="${PICO_API_KEY_FILE:-}"
CORS_ORIGIN="${PICO_CORS_ORIGIN:-}"
EXTRA_ARGS="${PICO_EXTRA_ARGS:-}"

OPT_ARGS=()
if [[ -n "$DFLASH2_DIR" && "$DFLASH2_DIR" != "none" && "$DFLASH2_DIR" != "off" && -d "$DFLASH2_DIR" ]]; then
    OPT_ARGS+=(--dflash2 "$DFLASH2_DIR")
fi
if [[ -n "$SUBSPACE_PATH" && "$SUBSPACE_PATH" != "none" && "$SUBSPACE_PATH" != "off" && -f "$SUBSPACE_PATH" ]]; then
    OPT_ARGS+=(--subspace "$SUBSPACE_PATH")
fi
if [[ -n "$SUBSPACE_ALPHA" ]]; then
    OPT_ARGS+=(--subspace-alpha "$SUBSPACE_ALPHA")
fi
if [[ -n "$API_KEY_FILE" ]]; then
    OPT_ARGS+=(--api-key-file "$API_KEY_FILE")
elif [[ -n "$API_KEY" ]]; then
    OPT_ARGS+=(--api-key "$API_KEY")
fi
if [[ -n "$CORS_ORIGIN" ]]; then
    OPT_ARGS+=(--cors-origin "$CORS_ORIGIN")
fi

exec "$BIN" \
    --model "$MODEL_DIR" \
    ${OPT_ARGS[@]+"${OPT_ARGS[@]}"} \
    --effort "$EFFORT" \
    --max-slots "$MAX_SLOTS" \
    --max-context "$MAX_CONTEXT" \
    --kv-dtype "$KV_DTYPE" \
    --vision-on-demand \
    --serve-http \
    --host "$HOST" \
    --port "$PORT" \
    --alias "$ALIAS" \
    --web-dir "$WEB_DIR" \
    $EXTRA_ARGS
