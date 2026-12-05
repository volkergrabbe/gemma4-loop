# Posts: Gemma 4 12B Depth-Loop-Adapter

Stand 05.12.2026. Faktenquelle: `runs/loop/adapter_config.json`, `tests/test_adapter.py`,
`config.json` von `google/gemma-4-12B-it` (HF-API: 11.959.730.224 Parameter BF16).
Grafik: `bilder/build_bilder.py` (Zahlen als Konstanten im Skript).

## Ton und Regeln

- Deutsch, erste Person, kein Marketing. Sperrliste: revolutionär, nahtlos, Game-Changer, „in einer Ära, in der".
- Keine Zahl ohne Messung. Was noch nicht gemessen ist, steht als „offen" im Text — nicht als Behauptung.
- Ein Post = eine Aussage. LinkedIn trägt die Mechanik, Bluesky den Einzeiler, Facebook die Erzählung.
- Emojis: keine (Ausnahme ⚠️).

---

## Post 1 — LinkedIn (Mechanik + Repo-Link)

![Architektur: Prelude 0-23, Loop-Kern 24-35, Coda 36-47](bilder/loop_quadrat.png)

Ich habe Gemma 4 12B beigebracht, denselben Block zweimal zu laufen.

Looping ist eine alte Idee und scheitert bei Gemma 4 an einer Eigenheit der Geometrie: Loop-Ausgang und Loop-Eingang liegen fast orthogonal zueinander (cos ≈ 0,05, also rund 87 Grad). Wer den Zustand einfach zurückaddiert, schiebt ihn seitwärts wieder ein. Für 31B ist das publiziert, für 12B habe ich es nachgebaut.

Mein Setup:
- Layer 24–35 laufen T-mal, T ≤ 3, geschnitten auf Makroblöcke (5× sliding + 1× full attention)
- orthogonale Procrustes-Brücke aus einer geschlossenen SVD, 0 Gradientenschritte
- 4,41 Mio. trainierbare Parameter, 0,037 % des Modells
- QLoRA 4-bit auf einer RTX 4070 mit 12 GB

Effektive Tiefe: 48 → 60 → 72 Layer. Entscheidend: T=1 ist bit-identisch zum Original (max |Δ| = 0). Der Adapter ist ein No-Op, solange die Gates zu sind — kaputt machen kann er das Modell also nicht.

Offen ist der KV-Cache. Ohne virtuelles Layer-Indexing läuft die Generierung per Full-Re-Forward pro Token: korrekt, aber langsam.

Code, Tests und der ehrliche Stand: github.com/volkergrabbe/gemma4-loop

#Gemma #LocalLLM #OpenSource #LLM #MachineLearning

**1. Kommentar:** Der Teil, der mich am längsten aufgehalten hat: `position_embeddings` ist bei Gemma 4 ein Dict pro Layer-Typ, kein gemeinsames Tupel — globale Layer fahren proportionales RoPE mit head_dim 512, lokale Standard-RoPE mit 256. Ein geteiltes Tupel verdreht die halbe Schleife. Wer loopt, ohne das zu wissen, misst Unsinn. Was mich interessiert: hat jemand von euch Looping auf einer Karte unter 16 GB laufen?

---

## Post 2 — Bluesky (ein Gedanke, ≤ 300 Zeichen)

![Architektur quer](bilder/loop_quer.png)

Gemma 4 12B auf 12 GB: Ich loope Layer 24–35, Basis eingefroren, 4,41 Mio. Parameter trainiert (0,037 %). T=1 bleibt bit-identisch zum Original. Effektive Tiefe 48→72. Offen: KV-Cache. github.com/volkergrabbe/gemma4-loop

---

## Post 3 — Facebook (Erzählung, weniger Technik)

![Architektur](bilder/loop_quadrat.png)

Ich habe in den letzten Tagen versucht, aus einer 12-GB-Grafikkarte mehr Tiefe herauszuholen, ohne ein größeres Modell zu laden.

Die Idee: ein Teil der Layer läuft nicht einmal durch, sondern mehrmals. Bei Gemma 4 12B sind das die Layer 24 bis 35. Der Rest bleibt unangetastet.

Der Haken war nicht das Training, sondern die Geometrie. Der Zustand, der aus dem Block herauskommt, passt nicht zu dem, der hineingeht — beide liegen fast im rechten Winkel. Wer ihn einfach zurückfüttert, schiebt ihn seitwärts ein. Die Lösung ist eine Drehung, die man in einem Schritt ausrechnet, ohne einen einzigen Trainingsschritt.

Ergebnis: 4,41 Millionen trainierbare Parameter, 0,037 Prozent des Modells, Basis eingefroren. Ein Durchlauf ist bit-identisch zum Original, zwei ergeben effektiv 60 statt 48 Layer, drei ergeben 72. In 4 Bit läuft das auf einer RTX 4070.

Offen sind zwei Dinge: ein Cache, damit die Generierung nicht pro Token das ganze Modell neu rechnet, und die Messung, ob die Extrarunden bessere Antworten bringen. Die Vorrichtung dafür liegt im Repo.

Code und Stand zum Mitlesen: github.com/volkergrabbe/gemma4-loop

**Intern,** Buffer hat aktuell nur LinkedIn und Bluesky verbunden. Facebook muss von Hand gepostet werden oder der Kanal wird in Buffer erst hinzugefügt (Limit: 2 Kanäle im Plan).

---

## Planung (Buffer, Europe/Berlin)

| Kanal | Zeit | Bild | Stand |
|---|---|---|---|
| LinkedIn (volker-grabbe) | Di 09.12.2026, 08:15 | `loop_quadrat.png` (1200×1200) | Draft `6b13cc0a7dfe7571aa422547` |
| Bluesky (volkergrabbe.bsky.social) | Di 09.12.2026, 12:10 | `loop_quer.png` (1200×675) | Draft `6b13cc0ceaa13026b653b660` |
| Facebook | manuell, Di 09.12.2026 | `loop_quadrat.png` | kein Buffer-Kanal |

Beide Drafts liegen mit Datum in Buffer und gehen erst raus, wenn sie im Buffer-Dashboard
freigegeben werden (`addPostToQueue` bzw. „Schedule").

Bilder müssen vor dem Planen öffentlich erreichbar sein (Buffer akzeptiert nur URLs):
Upload nach `mitakuye-project` unter `website/assets/img/`, Deploy prüfen, dann
`https://mitakuye.systems/assets/img/<datei>.png` einsetzen.

## Prüfliste vor dem Posten

- [ ] Repo ist öffentlich erreichbar (HTTP 200 ohne Login) und der Link im Text zeigt darauf
- [ ] README im Repo nennt denselben Stand wie der Post (0,037 %, T=1 identisch, KV-Cache offen)
- [ ] Grafik-URLs antworten mit 200 und `image/png`, Bytegröße identisch zur lokalen Datei
- [ ] LinkedIn-Post: 100–199 Wörter, Zeile 1 mit „Ich", ≤ 5 Tags, 1. Kommentar im Buffer-Feld gesetzt
- [ ] Bluesky: ≤ 300 Zeichen (nach jeder Änderung neu zählen)
- [ ] Keine erfundenen Messwerte: solange `eval.py` nicht gelaufen ist, steht im Text „steht noch aus"
- [ ] Wenn die Messung vorliegt: Cross-Entropy T=2/T=3 **und** Grafik nachziehen, nicht nur den Text
