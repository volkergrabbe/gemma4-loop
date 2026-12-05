#!/usr/bin/env python3
"""Rendert die Grafik zur Gemma-4-12B-Loop-Serie (1200x1200 + 1200x675).

Alle Zahlen als Konstanten hier -- Post-Text und Doku lesen dieselben Werte.
Quelle: gemma4_loop/runs + config.json von google/gemma-4-12B-it.
"""
import subprocess
from pathlib import Path

OUT = Path(__file__).parent

# ---- Fakten (eine Quelle fuer Grafik, Post, Doku) ----
BASIS_PARAMS = 11_959_730_224          # google/gemma-4-12B-it, BF16, laut HF-API
TRAIN_PARAMS = 4_410_223               # gemessen: q/k/v/o-LoRA r=16 auf Layer 24..35 + Gates/Norms
TRAIN_PCT = 100 * TRAIN_PARAMS / BASIS_PARAMS
LAYER_TOTAL = 48
LOOP_START, LOOP_END = 24, 36          # 12 Layer = 2 Makrobloecke (5x sliding + 1x full)
EFF_DEPTH = (48, 60, 72)
COS_BEFORE, COS_AFTER = 0.0514, 0.999  # Referenz 31B: 0.0514; eigener Test: -> 0.999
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
    px = (w / 1200.0) if quer else (w / 1000.0)

    stack = (
        bar("Layer 0–23", "24 Layer", "einmal (Prelude)", ACC, int(44 * px), px)
        + bar("Layer 24–35", "12 Layer × T", "T ≤ 3, 2 Makroblöcke", WARM, int(60 * px), px, dashed=True)
        + bar("Layer 36–47", "12 Layer", "einmal (Coda)", ACC, int(44 * px), px)
    )

    statement = "" if quer else (
        f"<div style='margin-top:{int(20*px)}px;font-size:{int(20*px)}px;color:{TXT};"
        f"white-space:nowrap'>Ein Pass mehr = <span style='color:{WARM};font-weight:700'>+12 Layer "
        f"Tiefe</span>, <span style='color:{OK};font-weight:700'>0 neue Gewichte</span>.</div>"
    )

    caveat = "" if quer else (
        f"<div style='margin-top:{int(22*px)}px;background:{CARD};border:1px solid {LINE};"
        f"border-left:3px solid {WARM};border-radius:8px;padding:{int(14*px)}px {int(18*px)}px;"
        f"font-size:{int(16*px)}px;color:{MUT}'>"
        f"<span style='color:{TXT};font-weight:600'>Offen:</span> "
        f"virtueller KV-Cache. Generierung läuft noch per Full-Re-Forward pro Token — "
        f"korrekt, aber langsam.</div>"
    )

    p = int(64 * px)
    body = f"""
    <div style='font-size:{int(16*px)}px;color:{MUT};letter-spacing:.14em;
                text-transform:uppercase;margin-bottom:{int(10*px)}px;white-space:nowrap'>
      Gemma 4 12B · Depth-Loop-Adapter</div>
    <div style='font-size:{int(50*px)}px;font-weight:800;line-height:1.08;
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
        {statement}
        {caveat}
      </div>
      <div style='flex:1'>
        {kpi(f"{de(TRAIN_PARAMS/1e6, 2)} Mio.", f"trainierbare Parameter = {de(TRAIN_PCT, 3)} %", OK, px)}
        {kpi("T=1 = Original", "bit-identisch, max |Δ| = 0", ACC, px)}
        {kpi(f"cos {de(COS_BEFORE,2)} → {de(COS_AFTER,3)}", "Procrustes-Brücke, 0 Gradientenschritte", WARM, px)}
      </div>
    </div>"""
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
        f"<div class='foot'><span>Eigene Messung {DATE} · Base: google/gemma-4-12B-it</span>"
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
