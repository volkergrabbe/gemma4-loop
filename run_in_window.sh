#!/bin/bash
# Runs an arbitrary command with exclusive GPU access, guaranteeing that
# llama-fast.service is back afterwards.
#
#   ./run_in_window.sh .venv/bin/python -m gemma4_loop.eval --run runs/pilot300 --limit 40
set -u
# One window at a time: a second concurrent window races for VRAM and its exit
# trap can start llama-fast against the first window's allocation (see
# 2026-12-05 incident). Refuse to run if another window is active.
if [ -e /tmp/gemma4_window.lock ]; then
  age=$(( $(date +%s) - $(stat -c %Y /tmp/gemma4_window.lock 2>/dev/null || echo 0) ))
  if [ "$age" -lt 14400 ]; then
    echo "REFUSED: another window is active or ended <4h ago (/tmp/gemma4_window.lock). One window at a time." >&2
    exit 3
  fi
fi
touch /tmp/gemma4_window.lock
trap 'rm -f /tmp/gemma4_window.lock' INT TERM
WLOG=/tmp/eval_window.log
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$WLOG"; }

start_server() {
  systemctl is-active --quiet llama-fast.service && { log "service already active"; return; }
  # NEVER start the production server against occupied VRAM. A failed model
  # load aborts hard (n_gpu_layers is user-set to 99) and Restart=always then
  # hammers the GPU in a 10s loop -- on 2026-12-05 that produced 34 restart
  # attempts and the card later fell off the bus (D3hot, host-side PCIe
  # rescan needed). So: wait for the window's CUDA context to drain first.
  used=unknown
  for _ in $(seq 1 90); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    [ -z "$used" ] && break        # driver unreachable: nothing to guard
    [ "$used" -lt 1500 ] && break  # VRAM drained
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
    # GPU sanity: a server that fell back to CPU is degraded production --
    # make that loud, not silent.
    gpu_used=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits 2>/dev/null | awk '{s+=$1} END {print s+0}')
    [ "$gpu_used" -lt 1000 ] && log "WARNING: llama-fast answers but holds only ${gpu_used} MiB VRAM -- possible CPU-only fallback"
  else
    log "WARNING: no answer yet"
  fi
}

trap 'log "exit trap"; start_server; rm -f /tmp/gemma4_window.lock' EXIT INT TERM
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
