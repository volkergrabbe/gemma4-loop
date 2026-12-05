# Gemma 4 12B — Depth-Loop-Adapter (Option A)

Recurrent-Depth-Retrofit für `google/gemma-4-12B-it` (Gemma 4 12B Unified).
Basis-Modell bleibt eingefroren, trainiert wird ein Adapter mit 4.410.223
Parametern (0,037 % von 11.959.730.224). `T=1` ist **bit-identisch** zum unveränderten Modell.

```
gemma4_loop/
  procrustes.py   Orthogonale Brücke Loop-Ausgang -> Loop-Eingang (geschlossene SVD)
  adapter.py      Gemma4LoopAdapter: Loop-Kern, Gates, pass-konditionierte LoRA
  data.py         GSM8K + Alpaca, Chat-Template, Loss-Maske
  train.py        Training (QLoRA 4-bit, Gradient Checkpointing, Multi-Depth-Loss)
  eval.py         T=1 vs T=2/T=3: Cross-Entropy + Greedy-Generierung
tests/test_adapter.py   15 Invarianten-Tests auf CPU mit Tiny-Config
```

## Verifikation von Geminis Plan

Geprüft gegen den echten Code: `transformers 5.26.0`,
`models/gemma4_unified/modeling_gemma4_unified.py`, `configuration_gemma4_unified.py`,
und die reale `config.json` des Checkpoints.

### Was stimmt

| Aussage | Befund |
|---|---|
| Nur den mittleren Block loopen, Ein-/Ausgangslayer einfach | ✅ Korrekt, deckt sich mit den 26B/31B-Referenzprojekten |
| KV-Cache kollidiert, wenn ein Layer zweimal läuft | ✅ Korrekt. `DynamicCache` indiziert nach `layer_idx` |
| Virtuelles Layer-Indexing ist die saubere Lösung | ✅ Korrekt; für Inferenz nötig, für Training irrelevant (`use_cache=False`) |
| Zero-Init + Gate ⇒ `T=1` = Basismodell | ✅ Stimmt, getestet: `max|Δ| = 0.0` |
| Gradient Checkpointing nötig | ✅ Notwendig, bei 12 GB VRAM zwingend |
| 4-Bit-Basis ≈ 8 GB | ✅ Grob richtig: ~6,3 GB Gewichte + ~2,0 GB tied `lm_head` (262144×3840 bf16) |
| Multi-Depth-Loss (0,3/0,7) | ✅ Sinnvoll, als `--mode sum` umgesetzt |
| Erst CE/Gates prüfen, KV-Cache später | ✅ Richtige Priorisierung |

### Was falsch ist — vier fatale Fehler im Script

| # | Code | Warum es bricht |
|---|---|---|
| 1 | `lm._update_causal_mask(...)` | **Existiert in `Gemma4UnifiedTextModel` nicht.** Richtig: `create_causal_mask(...)` und `create_sliding_window_causal_mask(...)` aus `transformers.masking_utils` |
| 2 | ein `position_embeddings`-Tupel für alle Layer | **Falsch.** Es ist ein **Dict pro Layer-Typ**: globale Layer nutzen proportionales RoPE (partial_rotary_factor 0.25, theta 1e6, head_dim 512), lokale Layer Standard-RoPE (theta 1e4, head_dim 256). Ein gemeinsames Tupel verdreht die Hälfte der Layer |
| 3 | `layer(...)[0]` | **Falsch.** `Gemma4UnifiedTextDecoderLayer.forward` gibt einen **Tensor** zurück, kein Tupel — `[0]` würde die erste Zeile des Hidden-States nehmen |
| 4 | `getattr(base, "language_model", base.model)` | **Falsch.** Beim Checkpoint (`Gemma4UnifiedForConditionalGeneration`) liegt das Textmodell unter `base.model.language_model`, `lm_head` auf oberster Ebene |

### Was fehlt — zwei stille Fehler

| # | Fehlt | Folge |
|---|---|---|
| 5 | `shared_kv_states` | Die **letzte Layer jedes Typs ist ein "store"-Produzent** (`kv_sharing_modes`), auch bei `num_kv_shared_layers=0`. Sie schreibt `shared_kv_states[type] = k, v`. Bei `None` → `TypeError` |
| 6 | `final_logit_softcapping = 30.0` | Logits bleiben ungebremst → Loss-Skala und alle Vergleiche falsch. Muss `tanh(logits/30)*30` sein |

### Was inhaltlich fehlt — der wichtigste Punkt

Gemini behandelt Gemma 4 wie Qwen. Das ist der Kernfehler. Für Gemma 4 ist
gemessen (xmattwest, *Rotating the Bottleneck*, 31B):

* Loop-Austritt `H_out` und Loop-Eintritt `H_in` liegen **fast orthogonal**
  (cos = +0,0514, ≈ 87,1°) — naives `h + g·(core(h) − h)` schiebt den Zustand
  seitwärts ein (KL 0,3626 nats).
* Jeder Block skaliert seinen Ausgang mit `layer_scalar < 1` (Median 0,824) —
  nicht verankerte Skip-Zustände zerfallen über die Pässe.

Ohne Gegenmaßnahme lernt das Gate gegen eine orthogonale Rückkopplung. Lösung
im Code: **geschlossene orthogonale Procrustes-Brücke** (`procrustes.py`,
`R = U Vᵀ` aus `SVD(X_outᵀ X_in)`, 0 Gradientenschritte) plus Ankerung am
Pre-Loop-Zustand. Getestet: cos −0,05 → 0,999, Orthogonalitätsfehler 8·10⁻⁷.

Zusätzlich: Loop-Grenzen müssen auf **Makroblock-Grenzen** liegen. Gemma 4
wiederholt `5× sliding_attention + 1× full_attention`, also 6 Layer pro Block.
Geminis Default `12..32` schneidet mitten in einen Block (32 ist kein Vielfaches
von 6). Default hier: `24..36` = zwei vollständige Makroblöcke.

## Architektur

```
Layer  0..23   Prelude      (24 Layer, einmal)
Layer 24..35   Loop-Kern    (12 Layer = 2 Makroblöcke, T-mal)
Layer 36..47   Coda         (12 Layer, einmal)
```

Effektive Tiefe: 48 Layer bei `T=1`, **60** bei `T=2`, **72** bei `T=3`.

Trainierbar:

| Modul | Zweck |
|---|---|
| `step_embeddings[max_loops, 3840]` | sagt dem Kern, in welchem Pass er läuft (zero-init) |
| `loop_gates[max_loops]` | Stärke des gated residual, startet 0 → `T>1` ohne Effekt |
| `input_norm`, `loop_norm` | RMSNorm vor/nach dem Pass |
| LoRA `r=16, α=32` auf `q/k/v/o` der 12 Kern-Layer | pass-konditioniert (`pass_gate` startet 1,0; `lora_B` zero-init) |
| Procrustes-Buffer `R` | nicht-trainierbar, aus Kalibrierdaten |

`v_proj` fehlt bei globalen Layern (`attention_k_eq_v=True`) — der Wrapper
überspringt sie automatisch.

## Test-Stand

```
$ .venv/bin/python -m tests.test_adapter
PASS  T=1 bit-identical to base            [max|d|=0.000e+00]
PASS  T=3 == T=1 at init (gates 0)         [max|d|=4.172e-07]
PASS  T=3 != T=1 with open gates           [max|d|=6.583e-01]
PASS  logits respect softcap 30
PASS  gradients on all adapter params
PASS  LoRA_B receives gradient             [sum=3.614e+02]
PASS  bridge is orthogonal                 [err=8.34e-07]
PASS  bridge aligns frames                 [cos -0.054 -> 0.999]
PASS  right padding does not leak
... 15/15
```

## Was noch fehlt (bewusst)

1. **Virtueller KV-Cache.** Generierung läuft aktuell per Full-Re-Forward pro
   Token (`eval.py`, korrekt aber langsam). Für schnelle Inferenz braucht es
   einen `Cache`-Wrapper, der `(pass, layer_idx)` auf einen Cache-Slot abbildet.
2. **Ein Inferenz-Backend für den Alltag.** Der Adapter lebt in PyTorch. Für
   llama.cpp/Radiance bräuchte es einen eigenen Arch-Pfad — dieselbe Arbeit wie
   `arch/qwen35loop`, nur für Gemma.
3. **Ablation.** Nur ein Loop-Fenster/`T`-Set ist konfiguriert, nicht gemessen.
