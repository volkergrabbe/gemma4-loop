#!/bin/bash
# Runs an arbitrary command with exclusive GPU access, guaranteeing that
# llama-fast.service is back afterwards.
#
#   ./run_in_window.sh .venv/bin/python -m gemma4_loop.eval --run runs/pilot300 --limit 40
set -u
WLOG=/tmp/eval_window.log
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$WLOG"; }

start_server() {
  systemctl is-active --quiet llama-fast.service && { log "service already active"; return; }
  log "starting llama-fast.service"
  systemctl start llama-fast.service
  for _ in $(seq 1 30); do
    curl -s --max-time 3 http://127.0.0.1:8080/v1/models >/dev/null 2>&1 && break
    sleep 2
  done
  curl -s --max-time 5 http://127.0.0.1:8080/v1/models >/dev/null && log "server back up" || log "WARNING: no answer yet"
}

trap 'log "exit trap"; start_server' EXIT INT TERM
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

log "=== window start ==="
systemctl stop llama-fast.service
for _ in $(seq 1 30); do systemctl is-active --quiet llama-fast.service || break; sleep 1; done
sleep 3
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader | sed 's/^/    VRAM: /' | tee -a "$WLOG"

cd /home/administrator/gemma4-loop || exit 1
"$@" 2>&1 | tee -a "$WLOG"
rc=${PIPESTATUS[0]}
log "command exit code: $rc"
exit "$rc"
