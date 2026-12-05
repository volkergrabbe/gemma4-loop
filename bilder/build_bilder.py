#!/usr/bin/env python3
"""Rendert die Grafik zur Gemma-4-12B-Loop-Serie (1200x1200 + 1200x675).

Alle Zahlen als Konstanten hier -- Grafik, Post und README lesen dieselben Werte.
Quellen:
  trainierbar  Log von runs/gates300 (VM 502)
  CE           tools/loop_holdout_check.py, 24 GSM8K-Test-Beispiele, runs/native300
  Bruecke      Kalibrier-Probe gates300: cos 0.0970 -> 0.7313 ueber 1655 Zeilen
"""
import subprocess
from pathlib import Path

OUT = Path(__file__).parent

# ---- Fakten (eine Quelle fuer Grafik, Post, Doku) ----
BASIS_PARAMS = 11_959_730_224          # google/gemma-4-12B-it, BF16, laut HF-API
TRAIN_PARAMS = 1_493_799               # down/up rank 16 x 12 Kern-Layer + Gates + Step-Emb + Norms
TRAIN_PCT = 100 * TRAIN_PARAMS / BASIS_PARAMS
LAYER_TOTAL = 48
LOOP_START, LOOP_END = 24, 36          # 12 Layer = 2 Makrobloecke (5x sliding + 1x full)
EFF_DEPTH = (48, 60, 72)
CE_BASE, CE_T2, CE_T3 = 2.3443, 1.3281, 1.2977   # GSM8K-test, 24 Beispiele, native Prefix
TPS = (8.3, 6.4, 5.1)                             # tok/s bei T=1/2/3, greedy, Full-Re-Forward
COS_BEFORE, COS_AFTER = 0.097, 0.731               # echte Kalibrierung 12B (nicht 0.999 aus dem Toy-Test)
VRAM_GB = 12
GPU = "RTX 4070"
DATE = "05.12.2026"

BG, CARD, LINE = "#0d1117", "#161b22", "#30363d"
TXT, MUT = "#e6edf3", "#8b949e"
ACC, WARM, OK = "#58a6ff", "#d29922", "#3fb950"

de = lambda v, d: f"{v:.{d}f}".replace(".", ",")


def bar(label, main, right, colour, height, px, dashed=False):
    return (
        f"<div style='display:flex;align-items:center;gap:16px;margin-bottom:14px'>"
        f"<div style='width:{int(132*px)}px;text-align:right;font-size:{int(17*px)}px;"
        f"color:{MUT};white-space:nowrap'>{label}</div>"
        f"<div style='flex:1;height:{height}px;border-radius:6px;background:{colour}1a;"
        f"border:{'2px dashed' if dashed else '2px solid'} {colour};display:flex;"
        f"align-items:center;justify-content:space-between;padding:0 {int(16*px)}px;"
        f"white-space:nowrap'>"
        f"<span style='font-size:{int(19*px)}px;font-weight:700;color:{colour}'>{main}</span>"
        f"<span style='font-size:{int(15*px)}px;color:{MUT}'>{right}</span></div></div>"
    )


def kpi(value, label, colour, px):
    return (
        f"<div style='background:{CARD};border:1px solid {LINE};border-radius:10px;"
        f"padding:{int(14*px)}px {int(18*px)}px;margin-bottom:{int(12*px)}px'>"
        f"<div style='font-size:{int(28*px)}px;font-weight:700;color:{colour};"
        f"line-height:1.1;white-space:nowrap'>{value}</div>"
        f"<div style='font-size:{int(15*px)}px;color:{MUT};margin-top:4px'>{label}</div></div>"
    )


def build(w, h):
    quer = h < 900
    px = (w / 1200.0) if quer else (w / 960.0)

    stack = (
        bar("Layer 0–23", "24 Layer", "einmal (Prelude)", ACC, int(44 * px), px)
        + bar("Layer 24–35", "12 Layer × T", "2 Makroblöcke", WARM, int(60 * px), px, dashed=True)
        + bar("Layer 36–47", "12 Layer", "einmal (Coda)", ACC, int(44 * px), px)
    )

    bottom = "" if quer else (
        f"<div style='display:flex;gap:{int(16*px)}px;margin-top:{int(22*px)}'>"
        f"<div style='flex:1;background:{CARD};border:1px solid {LINE};border-left:3px solid {OK};"
        f"border-radius:8px;padding:{int(14*px)}px {int(18*px)}px;font-size:{int(16*px)}px;color:{MUT}'>"
        f"<span style='color:{TXT};font-weight:700'>Gemessen:</span> 24 von 24 Test-Beispielen "
        f"besser mit T≥2. Ein Pass mehr = 12 Layer mehr Tiefe, 0 neue Gewichte.</div>"
        f"<div style='flex:1;background:{CARD};border:1px solid {LINE};border-left:3px solid {WARM};"
        f"border-radius:8px;padding:{int(14*px)}px {int(18*px)}px;font-size:{int(16*px)}px;color:{MUT}'>"
        f"<span style='color:{TXT};font-weight:700'>Offen:</span> ab T=3 bricht die Generierung in "
        f"Wiederholungen; kein KV-Cache — {de(TPS[0],1)} / {de(TPS[1],1)} / {de(TPS[2],1)} tok/s.</div>"
        f"</div>"
    )

    p = int(64 * px)
    body = f"""
    <div style='font-size:{int(16*px)}px;color:{MUT};letter-spacing:.14em;
                text-transform:uppercase;margin-bottom:{int(10*px)}px;white-space:nowrap'>
      Gemma 4 12B · Depth-Loop-Adapter</div>
    <div style='font-size:{int(44*px)}px;font-weight:800;line-height:1.08;white-space:nowrap;
                margin-bottom:{int(10*px)}'>Mittlerer Block zweimal laufen</div>
    <div style='font-size:{int(23*px)}px;color:{MUT};margin-bottom:{int(30*px)}px'>
      Basis eingefroren · {GPU}, {VRAM_GB} GB · QLoRA 4-bit</div>
    <div style='display:flex;gap:{int(36*px)}px;align-items:flex-start'>
      <div style='flex:1.3'>
        {stack}
        <div style='font-size:{int(18*px)}px;color:{MUT};margin-top:{int(10*px)}px'>
          Effektive Tiefe: <span style='color:{TXT};font-weight:700'>{EFF_DEPTH[0]}</span>
          → <span style='color:{TXT};font-weight:700'>{EFF_DEPTH[1]}</span>
          → <span style='color:{TXT};font-weight:700'>{EFF_DEPTH[2]}</span> Layer bei T=1/2/3</div>
        <div style='font-size:{int(18*px)}px;color:{MUT};margin-top:{int(6*px)}px'>
          Brücke: cos {de(COS_BEFORE,2)} → {de(COS_AFTER,2)}, 0 Gradientenschritte</div>
      </div>
      <div style='flex:1'>
        {kpi(f"{de(TRAIN_PARAMS/1e6, 2)} Mio.", f"trainierbare Parameter = {de(TRAIN_PCT, 3)} %", OK, px)}
        {kpi("T=1 = Original", "bit-identisch, CE +0,2 %", ACC, px)}
        {kpi(f"{de(CE_BASE,2)} → {de(CE_T3,2)}", f"CE auf GSM8K-Test, T=3 (−{de(100*(1-CE_T3/CE_BASE),0)} %)", WARM, px)}
      </div>
    </div>
    {bottom}"""
    return (
        "<!doctype html><html><head><meta charset='utf-8'><style>"
        "*{margin:0;padding:0;box-sizing:border-box}"
        f"html,body{{width:{w}px;height:{h}px;background:{BG};color:{TXT};"
        "font-family:'DejaVu Sans',Inter,Helvetica,Arial,sans-serif;-webkit-font-smoothing:antialiased}"
        f".wrap{{width:{w}px;height:{h}px;position:relative;padding:{p}px {p}px {p+64}px;"
        "display:flex;flex-direction:column}"
        ".main{flex:1;display:flex;flex-direction:column;justify-content:center;min-height:0}"
        f".foot{{position:absolute;left:{p}px;right:{p}px;bottom:{p}px;display:flex;"
        f"justify-content:space-between;gap:{int(24*px)}px;font-size:{int(14*px)}px;color:{MUT};"
        f"border-top:1px solid {LINE};padding-top:12px;white-space:nowrap}}"
        "</style></head><body>"
        f"<div class='wrap'><div class='main'>{body}</div>"
        f"<div class='foot'><span>Messung {DATE} · GSM8K-Test, 24 Beispiele, Base: google/gemma-4-12B-it</span>"
        "<span>github.com/volkergrabbe/gemma4-loop</span></div></div></body></html>"
    )


def render(name, w, h):
    html = OUT / f"{name}.html"
    png = OUT / f"{name}.png"
    html.write_text(build(w, h), encoding="utf-8")
    subprocess.run([
        "google-chrome", "--headless", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
        "--force-device-scale-factor=1", f"--window-size={w},{h}",
        f"--screenshot={png}", f"file://{html.resolve()}",
    ], check=True, capture_output=True)
    print(f"{png}  {png.stat().st_size/1024:.0f} KB")


if __name__ == "__main__":
    render("loop_quadrat", 1200, 1200)
    render("loop_quer", 1200, 675)
