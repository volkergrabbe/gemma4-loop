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
  if systemctl is-active --quiet llama-fast.service; then
    log "llama-fast.service already active"
    return
  fi
  log "starting llama-fast.service"
  systemctl start llama-fast.service
  for _ in $(seq 1 30); do
    curl -s --max-time 3 http://127.0.0.1:8080/v1/models >/dev/null 2>&1 && break
    sleep 2
  done
  curl -s --max-time 5 http://127.0.0.1:8080/v1/models >/dev/null && log "server back up" || log "WARNING: server did not answer yet"
}

stop_server() {
  log "stopping llama-fast.service (VRAM handover)"
  systemctl stop llama-fast.service
  for _ in $(seq 1 30); do
    systemctl is-active --quiet llama-fast.service || break
    sleep 1
  done
  sleep 3
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader | sed 's/^/    VRAM: /' | tee -a "$WLOG"
}

trap 'log "exit trap"; start_server' EXIT INT TERM

log "=== training window start ==="
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
stop_server
cd "$PROJ" || exit 1
"$PY" -m gemma4_loop.train "$@" 2>&1 | tee -a "$WLOG"
rc=${PIPESTATUS[0]}
log "training exit code: $rc"
exit "$rc"
