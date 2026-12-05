1|# Gemma 4 12B — Depth-Loop-Adapter (Option A)
2|
3|Recurrent-Depth-Retrofit für `google/gemma-4-12B-it` (Gemma 4 12B Unified).
4|Basis-Modell bleibt eingefroren, trainiert wird ein Adapter mit 4.410.223
5|Parametern (0,037 % von 11.959.730.224). `T=1` ist **bit-identisch** zum unveränderten Modell.
6|
7|```
8|gemma4_loop/
9|  procrustes.py   Orthogonale Brücke Loop-Ausgang -> Loop-Eingang (geschlossene SVD)
10|  adapter.py      Gemma4LoopAdapter: Loop-Kern, Gates, pass-konditionierte LoRA
11|  data.py         GSM8K + Alpaca, Chat-Template, Loss-Maske
12|  train.py        Training (QLoRA 4-bit, Gradient Checkpointing, Multi-Depth-Loss)
13|  eval.py         T=1 vs T=2/T=3: Cross-Entropy + Greedy-Generierung
14|tests/test_adapter.py   15 Invarianten-Tests auf CPU mit Tiny-Config
15|```
16|
17|## Verifikation von Geminis Plan
18|
19|Geprüft gegen den echten Code: `transformers 5.26.0`,
20|`models/gemma4_unified/modeling_gemma4_unified.py`, `configuration_gemma4_unified.py`,
21|und die reale `config.json` des Checkpoints.
22|
23|### Was stimmt
24|
25|| Aussage | Befund |
26||---|---|
27|| Nur den mittleren Block loopen, Ein-/Ausgangslayer einfach | ✅ Korrekt, deckt sich mit den 26B/31B-Referenzprojekten |
28|| KV-Cache kollidiert, wenn ein Layer zweimal läuft | ✅ Korrekt. `DynamicCache` indiziert nach `layer_idx` |
29|| Virtuelles Layer-Indexing ist die saubere Lösung | ✅ Korrekt; für Inferenz nötig, für Training irrelevant (`use_cache=False`) |
30|| Zero-Init + Gate ⇒ `T=1` = Basismodell | ✅ Stimmt, getestet: `max|Δ| = 0.0` |
31|| Gradient Checkpointing nötig | ✅ Notwendig, bei 12 GB VRAM zwingend |
32|| 4-Bit-Basis ≈ 8 GB | ✅ Grob richtig: ~6,3 GB Gewichte + ~2,0 GB tied `lm_head` (262144×3840 bf16) |
33|| Multi-Depth-Loss (0,3/0,7) | ✅ Sinnvoll, als `--mode sum` umgesetzt |
34|| Erst CE/Gates prüfen, KV-Cache später | ✅ Richtige Priorisierung |
35|
36|### Was falsch ist — vier fatale Fehler im Script
37|
38|| # | Code | Warum es bricht |
39||---|---|---|
40|| 1 | `lm._update_causal_mask(...)` | **Existiert in `Gemma4UnifiedTextModel` nicht.** Richtig: `create_causal_mask(...)` und `create_sliding_window_causal_mask(...)` aus `transformers.masking_utils` |
41|| 2 | ein `position_embeddings`-Tupel für alle Layer | **Falsch.** Es ist ein **Dict pro Layer-Typ**: globale Layer nutzen proportionales RoPE (partial_rotary_factor 0.25, theta 1e6, head_dim 512), lokale Layer Standard-RoPE (theta 1e4, head_dim 256). Ein gemeinsames Tupel verdreht die Hälfte der Layer |
42|| 3 | `layer(...)[0]` | **Falsch.** `Gemma4UnifiedTextDecoderLayer.forward` gibt einen **Tensor** zurück, kein Tupel — `[0]` würde die erste Zeile des Hidden-States nehmen |
43|| 4 | `getattr(base, "language_model", base.model)` | **Falsch.** Beim Checkpoint (`Gemma4UnifiedForConditionalGeneration`) liegt das Textmodell unter `base.model.language_model`, `lm_head` auf oberster Ebene |
44|
45|### Was fehlt — zwei stille Fehler
46|
47|| # | Fehlt | Folge |
48||---|---|---|
49|| 5 | `shared_kv_states` | Die **letzte Layer jedes Typs ist ein "store"-Produzent** (`kv_sharing_modes`), auch bei `num_kv_shared_layers=0`. Sie schreibt `shared_kv_states[type] = k, v`. Bei `None` → `TypeError` |
50|| 6 | `final_logit_softcapping = 30.0` | Logits bleiben ungebremst → Loss-Skala und alle Vergleiche falsch. Muss `tanh(logits/30)*30` sein |
51|
52|### Was inhaltlich fehlt — der wichtigste Punkt
53|
54|Gemini behandelt Gemma 4 wie Qwen. Das ist der Kernfehler. Für Gemma 4 ist
55|gemessen (xmattwest, *Rotating the Bottleneck*, 31B):
56|
57|* Loop-Austritt `H_out` und Loop-Eintritt `H_in` liegen **fast orthogonal**
58|  (cos = +0,0514, ≈ 87,1°) — naives `h + g·(core(h) − h)` schiebt den Zustand
59|  seitwärts ein (KL 0,3626 nats).
60|* Jeder Block skaliert seinen Ausgang mit `layer_scalar < 1` (Median 0,824) —
61|  nicht verankerte Skip-Zustände zerfallen über die Pässe.
62|
63|Ohne Gegenmaßnahme lernt das Gate gegen eine orthogonale Rückkopplung. Lösung
64|im Code: **geschlossene orthogonale Procrustes-Brücke** (`procrustes.py`,
65|`R = U Vᵀ` aus `SVD(X_outᵀ X_in)`, 0 Gradientenschritte) plus Ankerung am
66|Pre-Loop-Zustand. Getestet: cos −0,05 → 0,999, Orthogonalitätsfehler 8·10⁻⁷.
67|
68|Zusätzlich: Loop-Grenzen müssen auf **Makroblock-Grenzen** liegen. Gemma 4
69|wiederholt `5× sliding_attention + 1× full_attention`, also 6 Layer pro Block.
70|Geminis Default `12..32` schneidet mitten in einen Block (32 ist kein Vielfaches
71|von 6). Default hier: `24..36` = zwei vollständige Makroblöcke.
72|
73|## Architektur
74|
75|```
76|Layer  0..23   Prelude      (24 Layer, einmal)
77|Layer 24..35   Loop-Kern    (12 Layer = 2 Makroblöcke, T-mal)
78|Layer 36..47   Coda         (12 Layer, einmal)
79|```
80|
81|Effektive Tiefe: 48 Layer bei `T=1`, **60** bei `T=2`, **72** bei `T=3`.
82|
83|Trainierbar:
84|
85|| Modul | Zweck |
86||---|---|
87|| `step_embeddings[max_loops, 3840]` | sagt dem Kern, in welchem Pass er läuft (zero-init) |
88|| `loop_gates[max_loops]` | Stärke des gated residual, startet 0 → `T>1` ohne Effekt |
89|| `input_norm`, `loop_norm` | RMSNorm vor/nach dem Pass |
90|| `CoreLayer` pro Kern-Layer: `down[16,3840]`, `up[3840,16]`, `gate[max_loops]` | checkpoint-sicherer Low-Rank-Adapter (`up` zero-init, `gate` startet 1,0) |
91|| Procrustes-Buffer `R` | nicht-trainierbar, aus Kalibrierdaten |
92|
93|**Warum kein LoRA auf `q/k/v/o`?** Ein erster Versuch wrap­pte die Projektionen und
94|steuerte den Pass über ein `_pass_idx`-Attribut. Gradient-Checkpointing rechnet den
95|Forward im Backward aber erneut aus — und das Attribut ist dann zurückgesetzt. Der
96|recomputed Graph ist ein anderer als der originale
97|(`CheckpointError: 68 vs. 50 gespeicherte Tensoren`). `CoreLayer` übergibt den
98|Pass-Index als **explizites Argument** der gecheckpointeten Funktion; damit ist er
99|im Graph gespeichert und beim Replay korrekt. Der Layer selbst bleibt unangetastet,
100|`v_proj`-Sonderfälle (`attention_k_eq_v`) entfallen.
101|
102|## Fünf Blocker, die erst auf der echten Hardware auftraten
103|
104|| # | Symptom | Ursache | Fix |
105||---|---|---|---|
106|| 1 | Server nach 10 s wieder da, OOM beim Laden | `llama-fast.service` ist eine systemd-Unit; `pkill` wird sofort ersetzt | `systemctl stop/start` + Trap auf EXIT/INT/TERM |
107|| 2 | 11,16 GiB statt ~0,5 GiB Aktivierungen | `adapter.base.eval()` — `GradientCheckpointingLayer` überspringt Checkpointing außerhalb des Trainingsmodus | `base.eval()` entfernt (Dropout ist ohnehin 0) |
108|| 3 | OOM beim ersten Step | Vokabel-Head: 512 × 262.144 Logits in float32 ≈ 1,6 GiB | Loss nur auf den überwachten Positionen (`_loss_from_hidden`), per Test `\|Δ\| = 0.0` gegen den vollen Pfad |
109|| 4 | `CheckpointError` im Backward | `_pass_idx` als Python-Zustand | siehe oben, `CoreLayer` |
110|| 5 | `RuntimeError: Only Tensors of floating point ... can require gradients` | `next(param).dtype` ist bei bitsandbytes-4-Bit **uint8** (gepackte Gewichte) | Dtype aus `embed_tokens.weight` |
111|
112|## Der zweite Fallstrick: das Generierungs-Prompt ist nicht das Trainingsformat
113|
114|Nach dem Template-Fix trainierte `gates300` sauber durch (300 Steps, 35 min) und
115|die Evaluation meldete ein scheinbar gewaltiges Loop-Ergebnis:
116|
117|```
118|T=1: 4.2913    T=2: 2.2277 (−2.06)    T=3: 2.1773 (−2.11)
119|```
120|
121|Zu schön, um wahr zu sein — und es war nicht wahr. Drei Messungen brachten die
122|Auflösung:
123|
124|1. **Kontrolllauf** (`tools/base_ce_check.py`): Basis-Modell pur 3,7120 vs.
125|   Adapter T=1 3,7131 (Δ +0,0012). Der T=1-Pfad ist nachweislich bit-identisch —
126|   die hohe CE ist eine **Eigenschaft des Basismodells auf diesen Daten**.
127|2. **Template-Autopsie** (`tools/render_target.py`): Das native
128|   Assistenten-Target des Modells ist
129|   `<|turn>model\n + Antwort + <turn|>\n` — **ohne** Thought-Kanal.
130|   `add_generation_prompt=True` injiziert dagegen einen leeren, geschlossenen
131|   Thought-Kanal (`<|channel>thought\n<channel|>`) in den Prompt.
132|3. Das SFT-Ziel war „Prompt mit leerem Thought + nackte Antwort ohne
133|   `<turn|>`" — eine Sequenz, die es im Trainingsformat des Modells nie gab.
134|   Das eingefrorene T=1 kann sie nur mit ~2,5 CE Aufschlag vorhersagen; der
135|   Adapter (T≥2) lernt in 300 Steps, die Format-Lücke zu kompensieren. Der
136|   „Loop-Gewinn" von −2,06 war überwiegend **Format-Kompensation**, kein
137|   Reasoning-Gewinn.
138|
139|**Fix:** `render_pair()` in `data.py` baut Prefix und Ziel jetzt aus der
140|vollständigen Konversation über das Template selbst — Prefix endet am
141|Generierungspunkt `<|turn>model\n`, das überwachte Segment schließt den Turn mit
142|`<turn|>\n` ab. Greedy-Generierung und CE-Messung benutzen denselben Prefix und
143|stoppen auf `<turn|>` + EOS. Trainiert wird damit auf genau dem Format, das das
144|Modell aus seinem eigenen Pretraining kennt — erst damit ist T=1 ein faires
145|Baseline und ein T=2-Vorteil als Loop-Effekt interpretierbar.
146|
147|## Der teuerste Fehler: fehlendes Chat-Template
148|
149|Der erste Pilot über 300 Steps lief fehlerfrei durch und hat **nichts gelernt**. Die
150|Loss-Kurve blieb über alle 300 Steps flach zwischen 1,3 und 8,2 (Mittel ~4,4), `gate1`
151|bewegte sich von −0,0005 auf −0,0012.
152|
153|Ursache: `tokenizer.chat_template` war `None`, weil `chat_template.jinja` beim
154|Modelldownload nicht mitgeholt wurde. Der Datensatz fiel still auf
155|`"User: …\n\nAssistant: "` zurück — ein Format, das das Modell nie gesehen hat.
156|Ein 12B-Instruct-Modell kann auf fremdem Prompt-Format nicht besser als raten, also
157|steht die CE bei ~4,4 und kein Adapter kann daran etwas ändern.
158|
159|Mit korrektem Template (`<|turn>user … <turn|><|turn>model …`) startete der zweite
160|Lauf sofort bei **1,58** und fiel innerhalb von 30 Steps auf **1,28**.
161|
162|Zwei Konsequenzen, beide dauerhaft im Code:
163|
164|- `load_base` lädt `chat_template.jinja` aus dem Modellverzeichnis, wenn der Tokenizer
165|  keins mitbringt, und wirft sonst `RuntimeError`.
166|- `ChatSFTDataset._render` **rät nicht mehr**. Fehlt das Template, bricht das Training
167|  mit einer klaren Meldung ab, statt 40 Minuten GPU-Zeit zu verbrennen.
168|
169|Lehre: bei jedem neuen Checkpoint zuerst das gerenderte Prompt ausgeben und ansehen,
170|bevor ein Fenster gestartet wird.
171|
172|## Gemessene Brücke am echten 12B
173|
174|Kalibrierung über 1.590 Token-Positionen aus GSM8K/Alpaca:
175|
176|```
177|bridge: cos 0.0785 -> 0.7637   (1590 rows)
178|```
179|
180|Das bestätigt die 31B-Studie am 12B: Loop-Eintritt und -Austritt stehen mit
181|cos ≈ 0,08 nahezu orthogonal (≈ 85°). Ohne Brücke würde das Gate gegen eine
182|orthogonale Rückkopplung lernen.
183|
184|## Test-Stand
185|
186|```
187|$ .venv/bin/python -m tests.test_adapter
188|PASS  T=1 bit-identical to base            [max|d|=0.000e+00]
189|PASS  T=3 == T=1 at init (gates 0)         [max|d|=4.172e-07]
190|PASS  T=3 != T=1 with open gates           [max|d|=6.583e-01]
191|PASS  logits respect softcap 30
192|PASS  gradients on all adapter params
193|PASS  LoRA_B receives gradient             [sum=3.614e+02]
194|PASS  bridge is orthogonal                 [err=8.34e-07]
195|PASS  bridge aligns frames                 [cos -0.054 -> 0.999]
196|PASS  right padding does not leak
197|... 15/15
198|```
199|
200|## Was noch fehlt (bewusst)
201|
202|1. **Virtueller KV-Cache.** Generierung läuft aktuell per Full-Re-Forward pro
203|   Token (`eval.py`, korrekt aber langsam). Für schnelle Inferenz braucht es
204|   einen `Cache`-Wrapper, der `(pass, layer_idx)` auf einen Cache-Slot abbildet.
205|2. **Ein Inferenz-Backend für den Alltag.** Der Adapter lebt in PyTorch. Für
206|   llama.cpp/Radiance bräuchte es einen eigenen Arch-Pfad — dieselbe Arbeit wie
207|   `arch/qwen35loop`, nur für Gemma.
208|3. **Ablation.** Nur ein Loop-Fenster/`T`-Set ist konfiguriert, nicht gemessen.

## Ergebnis (Stand 05.12.2026, `runs/native300`)

Datengrundlage: 24 GSM8K-**Test**-Beispiele (nie trainiert), natives Chat-Präfix,
identische Batches für alle Tiefen. Skript: `tools/loop_holdout_check.py`.

| Tiefe | Cross-Entropy | Delta zur Basis | tok/s |
|---|---:|---:|---:|
| Basis | 2,3443 | — | 8,3 |
| T=1 | 2,3493 | +0,2 % | 8,3 |
| T=2 | 1,3281 | −43,3 % | 6,4 |
| T=3 | 1,2977 | −44,6 % | 5,1 |

T≥2 war in **allen 24** Beispielen besser (T=2 neunmal, T=3 fünfzehnmal).

**Aber:** die freie Generierung bricht ab T=3 in Wiederholungsschleifen („The total count is 15"
zwanzigmal), T=2 liefert die richtige Antwort und wiederholt danach. Der Loop schärft also die
Antwortverteilung, ohne eine brauchbare Antwort zu erzeugen. Verdikt: interessantes Messergebnis,
noch kein Werkzeug.

Zwei Fehler, die vorher falsche Zahlen produziert haben:

1. `build_examples(reasoning=120)` gibt die ersten 120 GSM8K-**Trainings**zeilen zurück — eine
   Teilmenge der 1200 Trainingszeilen. Die erste CE-Verbesserung war auf Trainingsdaten gemessen.
2. `eval.py` generierte mit `add_generation_prompt=True`, was bei Gemma 4 einen leeren
   Thought-Kanal einsetzt (Format, auf das die Basis nicht getunt ist) — die Generierung sah
   schlechter aus als sie ist.

Nebenbefund: `gate1` blieb über 300 Steps bei ~0,002, trotz 20-facher Lernrate auf der
Gate-Param-Gruppe. Der Effekt kommt aus den Residual-Adaptern und Step-Embeddings, nicht aus dem Gate.
