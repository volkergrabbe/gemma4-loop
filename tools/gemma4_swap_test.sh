#!/bin/bash
# Gemma 4 12B swap test: load Q4_K_M + MTP head at 128k on a scratch port,
# measure VRAM, throughput and MTP acceptance. Production stays untouched.
set -u
M=/home/administrator/models
BIN=/home/administrator/src/llama.cpp/build/bin/llama-server
LOG=/tmp/gemma4_swap_test.log

: > "$LOG"
"$BIN" \
  --model "$M/gemma-4-12B-it-Q4_K_M.gguf" \
  --host 127.0.0.1 --port 8090 --alias gemma4-12b-test \
  --ctx-size 131072 --parallel 1 --n-gpu-layers 99 --flash-attn on \
  --batch-size 2048 --ubatch-size 512 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --threads 4 --threads-batch 4 --no-warmup --metrics \
  --spec-type draft-mtp --spec-draft-model "$M/mtp-gemma-4-12B-it.gguf" \
  >> "$LOG" 2>&1 &
SPID=$!

# /v1/models answers DURING loading -- only /health reflects full readiness
# (weights + speculative module), so wait for that instead.
for i in $(seq 1 200); do
  curl -sf --max-time 3 http://127.0.0.1:8090/health >/dev/null 2>&1 && break
  sleep 2
done
if ! curl -sf --max-time 3 http://127.0.0.1:8090/health >/dev/null 2>&1; then
  echo "TEST-FAILED: server did not become healthy"; kill $SPID 2>/dev/null; exit 1
fi
echo "=== healthy after ~$((i*2))s ==="

echo "=== VRAM after load ==="
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader

# timed decode: 200 completion tokens
T0=$(date +%s.%N)
curl -s --max-time 120 http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma4-12b-test","messages":[{"role":"user","content":"Erkläre kurz den Unterschied zwischen KV-Cache und KV-Sharing."}],"max_tokens":200}' \
  -o /tmp/g4_resp.json
T1=$(date +%s.%N)
python3 - <<'EOF'
import json, sys
d = json.load(open("/tmp/g4_resp.json"))
u = d.get("usage", {})
print("=== response ===")
print("completion_tokens:", u.get("completion_tokens"), "| prompt_tokens:", u.get("prompt_tokens"))
print("content head:", (d["choices"][0]["message"].get("content") or "")[:120].replace("\n", " "))
EOF
python3 -c "print(f'decode wall: {$T1-$T0:.1f}s')"

# timed prefill: ~2000-token prompt
LONGP=$(python3 -c "print('Zähle die Schritte einer Migration von llama.cpp zu einem neuen Modell sehr ausführlich. ' * 40)")
T0=$(date +%s.%N)
curl -s --max-time 180 http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"gemma4-12b-test\",\"messages\":[{\"role\":\"user\",\"content\":\"$LONGP\"}],\"max_tokens\":64}" \
  -o /tmp/g4_resp2.json
T1=$(date +%s.%N)
python3 -c "import json;u=json.load(open('/tmp/g4_resp2.json'))['usage'];print('prefill prompt_tokens:',u.get('prompt_tokens'))"
python3 -c "print(f'pp+decode wall: {$T1-$T0:.1f}s')"

echo "=== spec/MTP stats ==="
grep -aiE "draft|accept|spec|mtp" "$LOG" | grep -avE "control-looking|EOG" | tail -8
curl -s --max-time 5 http://127.0.0.1:8090/metrics 2>/dev/null | grep -aiE "spec|draft|accept" | grep -v "^#" | head -6
kill $SPID 2>/dev/null
sleep 3
echo "=== load summary ==="
grep -aE "KV self size|offloaded [0-9]+/[0-9]+|CUDA0 model buffer size|n_ctx" "$LOG" | tail -5
