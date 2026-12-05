# Anweisungen — Gemma 4 12B Depth-Loop-Adapter

## 1. Lokal (CPU, nur Tests)

```bash
cd ~/projects/gemma4-loop
.venv/bin/python -m tests.test_adapter        # 15 Invarianten, ~2 s
.venv/bin/python -m gemma4_loop.train --smoke  # Tiny-Modell, 12 Steps, ~1 s
```

Der Smoke-Run schreibt nach `runs/loop/` und zeigt: Bridge-Kalibrierung,
Loss-Verlauf pro `T`, Gate- und LoRA-Gate-Werte.

## 2. Auf VM 502 (RTX 4070, QLoRA 4-bit)

Voraussetzung: **`:8080` (llama-server Qwen3.5-9B) muss gestoppt sein** — er hält
11,5 von 12,3 GB VRAM, ein zweites Modell passt nicht daneben.

```bash
# 0) GPU freimachen
qm guest exec 502 -- bash -lc "pkill -f 'port 8080'"

# 1) Umgebung
cd ~/projects/gemma4-loop
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv/bin/python transformers peft datasets accelerate bitsandbytes

# 2) Pilot (kurz, ~45 min)
.venv/bin/python -m gemma4_loop.train \
  --model google/gemma-4-12B-it --4bit \
  --steps 150 --seq-len 512 --batch 1 --grad-accum 8 --lr 5e-4 \
  --loop-start 24 --loop-end 36 --max-loops 3 \
  --reasoning 1200 --general 500 \
  --out runs/pilot150

# 3) Evaluation
.venv/bin/python -m gemma4_loop.eval --run runs/pilot150 --limit 40 --gen 2

# 4) Produktion zurück
qm guest exec 502 -- bash -lc "cd /home/administrator/src/llama.cpp && nohup ./build/bin/llama-server \
  --model /home/administrator/models/Qwen3.5-9B-Q5_K_M.gguf --host 0.0.0.0 --port 8080 \
  --alias qwen3.5-9b-fast --ctx-size 262144 --n-gpu-layers 99 --flash-attn on \
  --cache-type-k q8_0 --cache-type-v q8_0 --threads 4 --no-warmup --metrics > /tmp/llama9b.log 2>&1 &"
```

## 3. Wichtige Flags

| Flag | Bedeutung |
|---|---|
| `--loop-start/--loop-end` | Loop-Fenster. **Muss Vielfache von 6 sein** (Gemma-4-Makroblöcke), sonst bricht der Konstruktor ab |
| `--max-loops` | max. Passes `T`. Effektive Tiefe = 48 + (loop_end−loop_start)·(T−1) |
| `--mode random\|sum` | `random`: ein `T` pro Step; `sum`: 0,3·T1 + 0,7·T2 gleichzeitig |
| `--calib-batches` | Anzahl Batches für die Procrustes-Brücke (0 = ohne Brücke) |
| `--4bit` | QLoRA NF4 mit double-quant. Ohne dieses Flag: bf16 (braucht 24 GB VRAM) |

## 4. Erwartete Größen

| Größe | Wert |
|---|---|
| Trainierbar | 1.493.799 Parameter (0,0125 % von 11,96 Mrd.) — Log von `runs/gates300`; die 4,41-Mio.-Zahl aus der Config-Rechnung beschreibt q/k/v/o-LoRA, das der Code **nicht** nutzt |
| VRAM 4-bit | ~8,3 GB Gewichte + ~1–2 GB Aktivierungen bei seq 512 |
| Checkpoint | `adapter.pt` ≈ 25 MB, `bridge.pt` ≈ 59 MB (3840² fp32) |

## 5. Wenn es OOM gibt

In dieser Reihenfolge:

1. `--seq-len 384`
2. `--max-loops 2` (T=3 kostet einen zusätzlichen Kern-Durchlauf)
3. `--loop-start 24 --loop-end 30` (nur ein Makroblock)
4. `--lora-r 8`

## 6. Ergebnis prüfen

`runs/*/history.json` enthält pro Log-Step `loss`, `gate1` und `lora_gate1`.

* `gate1` bleibt nahe 0 → das Modell ignoriert den zweiten Pass. Lernrate für
  `loop_gates`/`step_embeddings` erhöhen (eigene Param-Group).
* `lora_gate1` wandert deutlich weg von 1,0 → die LoRA-Schicht arbeitet.
* `eval.py`: `T=2` muss **niedrigere** Cross-Entropy liefern als `T=1`. Wenn
  nicht, reicht die Kapazität nicht — `lora_r` erhöhen oder das Loop-Fenster
  auf zwei Makroblöcke vergrößern.

## 7. Veröffentlichen (GitHub)

```bash
cd ~/projects/gemma4-loop
git add -A && git commit -m "…"
git push -u origin main      # Remote: github.com/volkergrabbe/gemma4-loop
```

Öffentlich ist nur, was im Commit liegt: Code, Tests, README, DOKUMENTATION, POSTS.md, Grafik.
`runs/` und `.venv/` sind ausgeschlossen. Nach dem Push den Link ohne Login prüfen
(HTTP 200 auf `https://github.com/volkergrabbe/gemma4-loop`) — der Post verlinkt genau darauf.

## 8. Posts planen (Buffer)

1. Bilder öffentlich ablegen: `website/assets/img/` im Repo `mitakuye-project`, Push, Deploy
   abwarten, dann `https://mitakuye.systems/assets/img/<datei>.png` mit 200 + `image/png` prüfen.
2. LinkedIn (Kanal `volker-grabbe`, ID `69c295eaaf47dacb694d2d0d`): Text aus `POSTS.md`,
   Bild `loop_quadrat.png`, 1. Kommentar ins Feld `metadata.linkedin.firstComment`.
3. Bluesky (Kanal `volkergrabbe.bsky.social`, ID `69c29743af47dacb694d3189`): `loop_quer.png`.
4. Facebook hat **keinen Buffer-Kanal** (Plan-Limit: 2 Kanäle) — von Hand posten.
5. Nach dem Planen `list_posts` gegenlesen: Text unverändert, Bild-URL gesetzt, Zeit korrekt.
