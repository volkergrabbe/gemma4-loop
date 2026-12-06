#!/bin/bash
# Trainingsfenster auf VM 502: GPU exklusiv, Produktions-Server wird garantiert
# wieder gestartet (trap auf EXIT/INT/TERM).
#
#   ./run_window.sh --steps 150 --seq-len 512 --4bit --out runs/pilot150
set -u

# One window at a time -- a second concurrent window races for VRAM and its
# exit trap can start llama-fast against the first window's allocation
# (2026-12-05 incident). Refuse to run if another window is active.
if [ -e /tmp/gemma4_window.lock ]; then
  age=$(( $(date +%s) - $(stat -c %Y /tmp/gemma4_window.lock 2>/dev/null || echo 0) ))
  if [ "$age" -lt 14400 ]; then
    echo "REFUSED: another window is active or ended <4h ago (/tmp/gemma4_window.lock). One window at a time." >&2
    exit 3
  fi
fi
touch /tmp/gemma4_window.lock
trap 'rm -f /tmp/gemma4_window.lock' INT TERM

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
  # NEVER start the production server against occupied VRAM: the model load
  # aborts hard (n_gpu_layers=99 is user-set) and Restart=always then hammers
  # the GPU in a 10s restart loop (2026-12-05: 34 attempts, card later fell
  # off the bus). Wait for the window's CUDA context to drain first.
  used=unknown
  for _ in $(seq 1 90); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    [ -z "$used" ] && break
    [ "$used" -lt 1500 ] && break
    sleep 2
  done
  log "VRAM settled at ${used:-unknown} MiB; starting llama-fast.service"
  systemctl reset-failed llama-fast.service 2>/dev/null || true
  systemctl start llama-fast.service
  # /v1/models answers DURING model load; /health reflects full readiness
  for _ in $(seq 1 150); do
    curl -sf --max-time 3 http://127.0.0.1:8080/health >/dev/null 2>&1 && break
    sleep 2
  done
  if curl -sf --max-time 5 http://127.0.0.1:8080/health >/dev/null 2>&1; then
    log "server back up"
    gpu_used=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits 2>/dev/null | awk '{s+=$1} END {print s+0}')
    [ "$gpu_used" -lt 1000 ] && log "WARNING: llama-fast answers but holds only ${gpu_used} MiB VRAM -- possible CPU-only fallback"
  else
    log "WARNING: server did not answer yet"
  fi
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

trap 'log "exit trap"; start_server; rm -f /tmp/gemma4_window.lock' EXIT INT TERM

log "=== training window start ==="
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
stop_server
cd "$PROJ" || exit 1
"$PY" -m gemma4_loop.train "$@" 2>&1 | tee -a "$WLOG"
rc=${PIPESTATUS[0]}
log "training exit code: $rc"
exit "$rc"
