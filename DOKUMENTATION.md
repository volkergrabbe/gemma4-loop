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
| `CoreLayer` pro Kern-Layer: `down[16,3840]`, `up[3840,16]`, `gate[max_loops]` | checkpoint-sicherer Low-Rank-Adapter (`up` zero-init, `gate` startet 1,0) |
| Procrustes-Buffer `R` | nicht-trainierbar, aus Kalibrierdaten |

**Warum kein LoRA auf `q/k/v/o`?** Ein erster Versuch wrap­pte die Projektionen und
steuerte den Pass über ein `_pass_idx`-Attribut. Gradient-Checkpointing rechnet den
Forward im Backward aber erneut aus — und das Attribut ist dann zurückgesetzt. Der
recomputed Graph ist ein anderer als der originale
(`CheckpointError: 68 vs. 50 gespeicherte Tensoren`). `CoreLayer` übergibt den
Pass-Index als **explizites Argument** der gecheckpointeten Funktion; damit ist er
im Graph gespeichert und beim Replay korrekt. Der Layer selbst bleibt unangetastet,
`v_proj`-Sonderfälle (`attention_k_eq_v`) entfallen.

## Fünf Blocker, die erst auf der echten Hardware auftraten

| # | Symptom | Ursache | Fix |
|---|---|---|---|
| 1 | Server nach 10 s wieder da, OOM beim Laden | `llama-fast.service` ist eine systemd-Unit; `pkill` wird sofort ersetzt | `systemctl stop/start` + Trap auf EXIT/INT/TERM |
| 2 | 11,16 GiB statt ~0,5 GiB Aktivierungen | `adapter.base.eval()` — `GradientCheckpointingLayer` überspringt Checkpointing außerhalb des Trainingsmodus | `base.eval()` entfernt (Dropout ist ohnehin 0) |
| 3 | OOM beim ersten Step | Vokabel-Head: 512 × 262.144 Logits in float32 ≈ 1,6 GiB | Loss nur auf den überwachten Positionen (`_loss_from_hidden`), per Test `\|Δ\| = 0.0` gegen den vollen Pfad |
| 4 | `CheckpointError` im Backward | `_pass_idx` als Python-Zustand | siehe oben, `CoreLayer` |
| 5 | `RuntimeError: Only Tensors of floating point ... can require gradients` | `next(param).dtype` ist bei bitsandbytes-4-Bit **uint8** (gepackte Gewichte) | Dtype aus `embed_tokens.weight` |

## Der zweite Fallstrick: das Generierungs-Prompt ist nicht das Trainingsformat

Nach dem Template-Fix trainierte `gates300` sauber durch (300 Steps, 35 min) und
die Evaluation meldete ein scheinbar gewaltiges Loop-Ergebnis:

```
T=1: 4.2913    T=2: 2.2277 (−2.06)    T=3: 2.1773 (−2.11)
```

Zu schön, um wahr zu sein — und es war nicht wahr. Drei Messungen brachten die
Auflösung:

1. **Kontrolllauf** (`tools/base_ce_check.py`): Basis-Modell pur 3,7120 vs.
   Adapter T=1 3,7131 (Δ +0,0012). Der T=1-Pfad ist nachweislich bit-identisch —
   die hohe CE ist eine **Eigenschaft des Basismodells auf diesen Daten**.
2. **Template-Autopsie** (`tools/render_target.py`): Das native
   Assistenten-Target des Modells ist
   `<|turn>model\n + Antwort + <turn|>\n` — **ohne** Thought-Kanal.
   `add_generation_prompt=True` injiziert dagegen einen leeren, geschlossenen
   Thought-Kanal (`<|channel>thought\n<channel|>`) in den Prompt.
3. Das SFT-Ziel war „Prompt mit leerem Thought + nackte Antwort ohne
   `<turn|>`" — eine Sequenz, die es im Trainingsformat des Modells nie gab.
   Das eingefrorene T=1 kann sie nur mit ~2,5 CE Aufschlag vorhersagen; der
   Adapter (T≥2) lernt in 300 Steps, die Format-Lücke zu kompensieren. Der
   „Loop-Gewinn" von −2,06 war überwiegend **Format-Kompensation**, kein
   Reasoning-Gewinn.

**Fix:** `render_pair()` in `data.py` baut Prefix und Ziel jetzt aus der
vollständigen Konversation über das Template selbst — Prefix endet am
Generierungspunkt `<|turn>model\n`, das überwachte Segment schließt den Turn mit
`<turn|>\n` ab. Greedy-Generierung und CE-Messung benutzen denselben Prefix und
stoppen auf `<turn|>` + EOS. Trainiert wird damit auf genau dem Format, das das
Modell aus seinem eigenen Pretraining kennt — erst damit ist T=1 ein faires
Baseline und ein T=2-Vorteil als Loop-Effekt interpretierbar.

## Der teuerste Fehler: fehlendes Chat-Template

Der erste Pilot über 300 Steps lief fehlerfrei durch und hat **nichts gelernt**. Die
Loss-Kurve blieb über alle 300 Steps flach zwischen 1,3 und 8,2 (Mittel ~4,4), `gate1`
bewegte sich von −0,0005 auf −0,0012.

Ursache: `tokenizer.chat_template` war `None`, weil `chat_template.jinja` beim
Modelldownload nicht mitgeholt wurde. Der Datensatz fiel still auf
`"User: …\n\nAssistant: "` zurück — ein Format, das das Modell nie gesehen hat.
Ein 12B-Instruct-Modell kann auf fremdem Prompt-Format nicht besser als raten, also
steht die CE bei ~4,4 und kein Adapter kann daran etwas ändern.

Mit korrektem Template (`<|turn>user … <turn|><|turn>model …`) startete der zweite
Lauf sofort bei **1,58** und fiel innerhalb von 30 Steps auf **1,28**.

Zwei Konsequenzen, beide dauerhaft im Code:

- `load_base` lädt `chat_template.jinja` aus dem Modellverzeichnis, wenn der Tokenizer
  keins mitbringt, und wirft sonst `RuntimeError`.
- `ChatSFTDataset._render` **rät nicht mehr**. Fehlt das Template, bricht das Training
  mit einer klaren Meldung ab, statt 40 Minuten GPU-Zeit zu verbrennen.

Lehre: bei jedem neuen Checkpoint zuerst das gerenderte Prompt ausgeben und ansehen,
bevor ein Fenster gestartet wird.

## Gemessene Brücke am echten 12B

Kalibrierung über 1.590 Token-Positionen aus GSM8K/Alpaca:

```
bridge: cos 0.0785 -> 0.7637   (1590 rows)
```

Das bestätigt die 31B-Studie am 12B: Loop-Eintritt und -Austritt stehen mit
cos ≈ 0,08 nahezu orthogonal (≈ 85°). Ohne Brücke würde das Gate gegen eine
orthogonale Rückkopplung lernen.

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
