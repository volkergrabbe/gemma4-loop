#!/bin/bash
# Trainingsfenster auf VM 502: GPU exklusiv, Produktions-Server wird garantiert
# wieder gestartet (trap auf EXIT/INT/TERM).
#
#   ./run_window.sh --steps 150 --seq-len 512 --4bit --out runs/pilot150
set -u

LLAMA_DIR=/home/administrator/src/llama.cpp
LLAMA_BIN=$LLAMA_DIR/build/bin/llama-server
LLAMA_MODEL=/home/administrator/models/Qwen3.5-9B-Q5_K_M.gguf
PROJ=/home/administrator/gemma4-loop
PY=$PROJ/.venv/bin/python
WLOG=/tmp/train_window.log

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$WLOG"; }

start_server() {
  if pgrep -f "port 8080" >/dev/null 2>&1; then
    log "llama-server already running"
    return
  fi
  log "restarting llama-server on :8080"
  cd "$LLAMA_DIR" || return
  nohup "$LLAMA_BIN" \
    --model "$LLAMA_MODEL" \
    --host 0.0.0.0 --port 8080 \
    --alias qwen3.5-9b-fast \
    --ctx-size 262144 --parallel 1 \
    --n-gpu-layers 99 --flash-attn on \
    --batch-size 2048 --ubatch-size 512 \
    --cache-type-k q8_0 --cache-type-v q8_0 \
    --threads 4 --threads-batch 4 --no-warmup --metrics \
    >> /tmp/llama9b.log 2>&1 &
  sleep 8
  curl -s --max-time 10 http://127.0.0.1:8080/v1/models >/dev/null && log "server back up" || log "WARNING: server did not answer yet"
}

stop_server() {
  log "stopping llama-server (VRAM handover)"
  pkill -f "port 8080" 2>/dev/null
  for _ in $(seq 1 20); do
    pgrep -f "port 8080" >/dev/null 2>&1 || break
    sleep 1
  done
  sleep 2
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader | sed 's/^/    VRAM: /' | tee -a "$WLOG"
}

trap 'log "exit trap"; start_server' EXIT INT TERM

log "=== training window start ==="
stop_server
cd "$PROJ" || exit 1
"$PY" -m gemma4_loop.train "$@" 2>&1 | tee -a "$WLOG"
rc=${PIPESTATUS[0]}
log "training exit code: $rc"
exit "$rc"
