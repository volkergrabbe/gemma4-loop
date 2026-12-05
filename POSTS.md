# Posts: Gemma 4 12B Depth-Loop-Adapter

Stand 05.12.2026, mit Messwerten. Quellen:
- `runs/gates300` → trainierbar 1.493.799 Parameter (Log der VM 502)
- `tools/loop_holdout_check.py`, `runs/native300` → CE auf 24 GSM8K-**Test**-Beispielen
  (Test-Split, nie trainiert), natives Chat-Präfix, identische Batches für alle T
- `bilder/build_bilder.py` → Grafik, Zahlen als Konstanten im Skript

## Ton und Regeln

- Deutsch, erste Person, kein Marketing. Sperrliste: revolutionär, nahtlos, Game-Changer, „in einer Ära, in der".
- Keine Zahl ohne Messung. Wo etwas nicht gemessen ist, steht „offen" — nicht als Behauptung.
- Das Ergebnis ist gemischt und wird als gemischt erzählt. Kein Post behauptet einen Nutzen, den die Generierung nicht zeigt.
- Emojis: keine (Ausnahme ⚠️).

---

## Post 1 — LinkedIn (Messung + Verdikt + Repo-Link)

![Architektur: Prelude 0-23, Loop-Kern 24-35, Coda 36-47](bilder/loop_quadrat.png)

Ich habe Gemma 4 12B beigebracht, denselben Block zweimal zu laufen. Dann habe ich gemessen, ob sich das lohnt — und die Antwort ist unbequem.

Das Setup: Layer 24–35 laufen T-mal (T ≤ 3), Basis eingefroren, 1,49 Mio. trainierbare Parameter, also 0,012 % des Modells. Eine orthogonale Procrustes-Brücke verbiegt den Rücksprung, weil Loop-Ausgang und Loop-Eingang bei Gemma 4 fast im rechten Winkel zueinander liegen (cos 0,10 → 0,73 nach der Brücke, 0 Gradientenschritte). Gelaufen auf einer RTX 4070 mit 12 GB, QLoRA 4-bit.

Gemessen auf 24 GSM8K-Test-Beispielen, die das Modell nie gesehen hat:
- T=1 ist bit-identisch zum Original, Cross-Entropy +0,2 %
- T=2: 2,34 → 1,33 (−43 %)
- T=3: 2,34 → 1,30 (−45 %)
- in allen 24 Beispielen war T≥2 besser als das Original

Klingt nach einem klaren Ja. Ist es nicht. Die freie Generierung bricht ab T=3 in Wiederholungsschleifen, T=2 liefert die richtige Antwort und fängt danach an zu wiederholen. Dazu 8,3 / 6,4 / 5,1 tok/s, weil es noch keinen KV-Cache gibt.

Verdikt: als Messergebnis lohnt es sich, als Werkzeug noch nicht.

Code, Rohdaten und die Stellen, an denen ich mich selbst korrigiert habe: github.com/volkergrabbe/gemma4-loop

#Gemma #LocalLLM #OpenSource #LLM #MachineLearning

**1. Kommentar:** Zwei Dinge, die ich unterwegs korrigieren musste. Erstens: die erste Auswertung lief auf GSM8K-Trainingszeilen, die im Training steckten — die schöne Zahl war kontaminiert, erst der Test-Split zählt. Zweitens: der Loop lief zuerst mit `add_generation_prompt=True`, was bei Gemma 4 einen leeren Thought-Kanal einsetzt; das Modell bekam eine Formatvorgabe, die es nicht kennt, und die Generierung sah schlechter aus als sie ist. Wer loopt: erst das Format prüfen, dann den Loop. Was mich interessiert: hat jemand von euch Looping auf einer Karte unter 16 GB laufen?

---

## Post 2 — Bluesky (ein Gedanke, ≤ 300 Zeichen)

![Architektur quer](bilder/loop_quer.png)

Gemma 4 12B auf 12 GB: mittlerer Block 2–3× laufen. CE auf GSM8K-Test 2,34 → 1,30 (−45 %), 1,49 Mio. Parameter, T=1 bit-identisch. Aber: ab T=3 Wiederholungsschleifen. Lohnt sich als Experiment, noch nicht als Werkzeug. github.com/volkergrabbe/gemma4-loop

---

## Post 3 — Facebook (Erzählung, weniger Technik)

![Architektur](bilder/loop_quadrat.png)

Ich habe Gemma 4 12B beigebracht, denselben Block mehrmals zu laufen: die Layer 24 bis 35, zwei- oder dreimal statt einmal. Die Basis bleibt eingefroren, trainiert werden 1,49 Millionen Parameter — 0,012 Prozent des Modells. Gelaufen ist das in 4 Bit auf einer RTX 4070 mit 12 GB.

Der Haken war nicht das Training, sondern die Geometrie: der Zustand, der aus dem Block herauskommt, passt nicht zu dem, der hineingeht, beide liegen fast im rechten Winkel. Eine Drehung, in einem Schritt ausgerechnet, hebt die Übereinstimmung von 0,10 auf 0,73.

Dann die Frage, ob es sich lohnt. Auf 24 Testaufgaben, die das Modell nie gesehen hat: Cross-Entropy fällt von 2,34 auf 1,30, also 45 Prozent besser, und zwar in allen 24 Aufgaben. Klingt gut, ist es aber nur halb: die freie Generierung fängt ab dem dritten Durchlauf an, sich zu wiederholen. Zwei Durchläufe geben die richtige Antwort und wiederholen danach. Dazu 8,3, 6,4 und 5,1 Tokens pro Sekunde.

Mein Fazit: als Experiment lohnt es sich, als Werkzeug noch nicht. Der nächste Schritt ist ein Cache, damit nicht jedes Token das ganze Modell neu rechnet.

Code und Rohdaten: github.com/volkergrabbe/gemma4-loop

**Intern,** Buffer hat aktuell nur LinkedIn und Bluesky verbunden. Facebook muss von Hand gepostet werden oder der Kanal wird in Buffer erst hinzugefügt (Limit: 2 Kanäle im Plan).

---

## Planung (Buffer, Europe/Berlin)

| Kanal | Zeit | Bild | Stand |
|---|---|---|---|
| LinkedIn (volker-grabbe) | Di 09.12.2026, 08:15 | `loop_quadrat.png` (1200×1200) | Draft `6b13cc0a7dfe7571aa422547`, Text + Bild aktualisiert |
| Bluesky (volkergrabbe.bsky.social) | Di 09.12.2026, 12:10 | `loop_quer.png` (1200×675) | Draft `6b13cc0ceaa13026b653b660`, Text + Bild aktualisiert |
| Facebook | manuell, Di 09.12.2026 | `loop_quadrat.png` | kein Buffer-Kanal |

Beide Drafts liegen mit Datum in Buffer und gehen erst raus, wenn sie im Buffer-Dashboard
freigegeben werden (`addPostToQueue` bzw. „Schedule").

Bilder müssen öffentlich erreichbar sein (Buffer akzeptiert nur URLs): Upload nach
`mitakuye-project` unter `website/assets/img/`, Deploy prüfen, dann
`https://mitakuye.systems/assets/img/<datei>.png` einsetzen.

## Zahlen, die im Post stehen (Nachweis)

| Zahl | Wert | Quelle |
|---|---|---|
| trainierbar | 1.493.799 (0,0125 % von 11.959.730.224) | Trainingslog `runs/gates300` |
| CE Basis / T=1 | 2,3443 / 2,3493 (+0,2 %) | `loop_holdout_check.py`, 24 Test-Beispiele |
| CE T=2 / T=3 | 1,3281 (−43,3 %) / 1,2977 (−44,6 %) | dieselben Batches |
| besser mit T≥2 | 24 von 24 | Best-Depth-Auszählung |
| Brücke | cos 0,097 → 0,731, 0 Gradientenschritte | Kalibrier-Probe auf 1655 Zeilen |
| tok/s T=1/2/3 | 8,3 / 6,4 / 5,1 | Greedy, Full-Re-Forward, natives Präfix |
| Generierung | T=3 → Wiederholungsschleifen, T=2 → Antwort, dann Wiederholung | dieselbe Messung |

## Prüfliste vor dem Posten

- [ ] Repo ist öffentlich erreichbar (HTTP 200 ohne Login) und der Link im Text zeigt darauf
- [ ] README nennt denselben Stand (1,49 Mio., CE-Zahlen, KV-Cache offen)
- [ ] Grafik-URLs antworten mit 200 und `image/png`, Bytegröße identisch zur lokalen Datei
- [ ] LinkedIn: 100–199 Wörter, Zeile 1 mit „Ich", ≤ 5 Tags, 1. Kommentar im Buffer-Feld gesetzt
- [ ] Bluesky: ≤ 300 Zeichen (nach jeder Änderung neu zählen)
- [ ] Jede Zahl im Text steht auch in der Tabelle oben — keine Zahl ohne Quelle
- [ ] Bei einer neuen Messung: Text **und** Grafik nachziehen, nicht nur den Text
