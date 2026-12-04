#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ours.html —— 参考图样式 + 我们自己的工作流内容（全英文，框外无文字）。

样式沿用 ref-replica 的实测值：2px 边框 / 7px 圆角 / 7 组语义色（取自参考图采样）。
侧栏引导线一律**水平短箭头**（参考图的做法），不做长斜线以免交叉。
"""

C = {
    "grey":   ("#F2F1EC", "#53524E", "#3C3B38"),
    "indigo": ("#F0EDFE", "#130A81", "#130A81"),
    "reject": ("#FEECEA", "#9C0A0A", "#9C0A0A"),
    "green":  ("#DFF4ED", "#0D3C2C", "#0D3C2C"),
    "green2": ("#DFF4EF", "#325D4C", "#144736"),
    "green3": ("#E1F4F0", "#305B4A", "#144736"),
    "lblue":  ("#E3EFFD", "#15308B", "#15308B"),
    "lblue2": ("#E6EFFE", "#122986", "#122986"),
    "purple": ("#EDEAFD", "#1F187F", "#1F187F"),
    "red":    ("#FFEDEB", "#8F0F0E", "#8F0F0E"),
    "orange": ("#FEEEDE", "#925330", "#925330"),
}
BG = "#FCFCFC"
W = 1051
CX = 527
BW, BH = 338, 72
GAP, DGAP, DIA = 28, 26, 94
LEFT_X, LEFT_W = 20, 266
RIGHT_X, RIGHT_W = 786, 240

MAIN = [
    ("preflight", "Preflight Environment Check", "card_doctor · rocprof · PMC counters", "grey",   366),
    ("gate",      "Baseline + Correctness Gate", "re-measure base · acc vs contract",    "indigo", 384),
    ("pmc",       "PMC Profiling",               "per-kernel attribution · runs/pmc",    "green",  None),
    ("roofline",  "Roofline Gap Calculation",    "binding · gaps · ceiling",             "green",  None),
    ("classify",  "Bottleneck Classification",   "compute · memory · latency",           "lblue",  None),
    ("method",    "Method Selection",            "P-gate → allowed surfaces",            "lblue2", None),
    ("kbranch",   "K-Branch Generation",         "same method × K hyperparameters",      "purple", None),
    ("explore",   "Branch Explore: Select Winner", "compile · validate · benchmark",     "purple", None),
    ("implement", "Implement + Register",        "language per ladder · VARIANTS",       "lblue",  None),
    ("validate",  "Validate Gain",               "must_beat · acc · 3×MAD noise floor",  "red",    None),
    ("ablate",    "Ablation + SASS Validation",  "attribution · isa_probe",              "red",    None),
    ("record",    "Record Strategy Results",     "effective · ineffective · failed",     "red",    None),
    ("best",      "Select Best Version",         "best_known + base.json",               "green2", 364),
    ("outputs",   "Structured Outputs",          "bench_std · report · receipts",        "green3", 364),
]
DIA_AFTER = {1: "Pass?", 11: "Limit reached?"}

# 计算 y
slots, y = [], 12
for i, (k, t, s, c, w) in enumerate(MAIN):
    slots.append({"kind": "box", "key": k, "t": t, "s": s, "c": c, "w": w or BW, "y": y})
    y += BH
    if i in DIA_AFTER:
        y += DGAP
        slots.append({"kind": "dia", "t": DIA_AFTER[i], "y": y})
        y += DIA + DGAP
    if i < len(MAIN) - 1:
        y += GAP
CANVAS_H = slots[-1]["y"] + BH + 16

def Y(key):
    return next(s["y"] for s in slots if s["kind"] == "box" and s["key"] == key)

# 侧栏：对齐到它影响的步骤，水平入线
LEFT = [
    ("P-Level Escalation",
     ["P0  Swap library", "P1  Fuse / layout", "P2  Exec config", "P3  ISA", "P4  Novel algorithm"],
     "method", 200, "grey"),
    ("Knowledge Base", ["catalog · SASS signatures"], "explore", 96, "orange"),
    ("At Physical Ceiling", ["stop · deliver · sediment"], "validate", 78, "reject"),
]
RIGHT = [
    ("Mark rejected", ["REJECTED_ACCURACY"], "dia1", 78, "reject"),
    ("Language Escalation", ["triton", "tilelang", "hip", "asm"], "implement", 172, "purple"),
    ("Strategy Memory", ["round + global"], "record", 96, "orange"),
]

def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

def center_y(tgt):
    if tgt == "dia1":
        d = [s for s in slots if s["kind"] == "dia"][0]
        return d["y"] + DIA // 2
    return Y(tgt) + BH // 2

svg, blocks = [], []

# 主链竖箭头
prev = None
for sl in slots:
    if prev is not None:
        y1 = prev["y"] + (BH if prev["kind"] == "box" else DIA)
        svg.append(f'<line x1="{CX}" y1="{y1}" x2="{CX}" y2="{sl["y"]}" stroke="#111" '
                   f'stroke-width="2" marker-end="url(#ah)"/>')
    prev = sl

dia1 = [s for s in slots if s["kind"] == "dia"][0]
dia2 = [s for s in slots if s["kind"] == "dia"][1]

# Pass? → Mark rejected
y1 = dia1["y"] + DIA // 2
svg.append(f'<line x1="{CX+56}" y1="{y1}" x2="{RIGHT_X-6}" y2="{y1}" stroke="#111" '
           f'stroke-width="2" marker-end="url(#ah)"/>')
svg.append(f'<text x="{CX+64}" y="{y1-12}" font-size="17" fill="#111" '
           f'font-family="DejaVu Sans,Verdana,Arial">No</text>')
svg.append(f'<text x="{CX+10}" y="{dia1["y"]+DIA+18}" font-size="16" fill="#111" '
           f'font-family="DejaVu Sans,Verdana,Arial">Yes</text>')

# Limit reached? → 回边（左）
y2 = dia2["y"] + DIA // 2
pmy = Y("pmc") + BH // 2
svg.append(f'<path d="M {CX-90} {y2} L 332 {y2} L 332 {pmy} L {CX-BW//2-8} {pmy}" '
           f'fill="none" stroke="#777" stroke-width="2" stroke-dasharray="7,6" '
           f'marker-end="url(#ahg)"/>')
svg.append(f'<text x="326" y="{y2+5}" text-anchor="end" font-size="15" fill="#111" '
           f'font-family="DejaVu Sans,Verdana,Arial">No (continue iterating)</text>')
svg.append(f'<text x="{CX+10}" y="{dia2["y"]+DIA+18}" font-size="16" fill="#111" '
           f'font-family="DejaVu Sans,Verdana,Arial">Yes</text>')

# 侧栏水平虚线
for (t, lines, tgt, h, c) in LEFT:
    cy = center_y(tgt)
    top = cy - h // 2
    fill, bd, tc = C[c]
    inner = "".join(f'<div class="row" style="color:{tc}">{esc(l)}</div>' for l in lines)
    blocks.append(f'<div class="side" style="left:{LEFT_X}px;top:{top}px;width:{LEFT_W}px;'
                  f'height:{h}px;background:{fill};border-color:{bd}">'
                  f'<div class="title" style="color:{tc}">{esc(t)}</div>{inner}</div>')
    svg.append(f'<line x1="{LEFT_X+LEFT_W+2}" y1="{cy}" x2="{CX-BW//2-8}" y2="{cy}" '
               f'stroke="#777" stroke-width="2" stroke-dasharray="7,6" marker-end="url(#ahg)"/>')

for (t, lines, tgt, h, c) in RIGHT:
    cy = center_y(tgt)
    top = cy - h // 2
    fill, bd, tc = C[c]
    inner = "".join(f'<div class="row" style="color:{tc}">{esc(l)}</div>' for l in lines)
    blocks.append(f'<div class="side" style="left:{RIGHT_X}px;top:{top}px;width:{RIGHT_W}px;'
                  f'height:{h}px;background:{fill};border-color:{bd}">'
                  f'<div class="title" style="color:{tc}">{esc(t)}</div>{inner}</div>')
    if tgt != "dia1":
        svg.append(f'<line x1="{RIGHT_X-2}" y1="{cy}" x2="{CX+BW//2+8}" y2="{cy}" '
                   f'stroke="#777" stroke-width="2" stroke-dasharray="7,6" marker-end="url(#ahg)"/>')

# 主链框
for s in slots:
    if s["kind"] == "box":
        fill, bd, tc = C[s["c"]]
        blocks.append(f'<div class="box" style="left:{CX-s["w"]//2}px;top:{s["y"]}px;'
                      f'width:{s["w"]}px;height:{BH}px;background:{fill};border-color:{bd}">'
                      f'<div class="title" style="color:{tc}">{esc(s["t"])}</div>'
                      f'<div class="sub" style="color:{tc}">{esc(s["s"])}</div></div>')

# 菱形（SVG 画，保证有黑描边）
for s in slots:
    if s["kind"] == "dia":
        hw = 58 if s["t"] == "Pass?" else 92
        cy, hh = s["y"] + DIA // 2, DIA // 2
        pts = f"{CX},{cy-hh} {CX+hw},{cy} {CX},{cy+hh} {CX-hw},{cy}"
        svg.append(f'<polygon points="{pts}" fill="#fff" stroke="#000" stroke-width="2"/>')
        svg.append(f'<text x="{CX}" y="{cy+6}" text-anchor="middle" font-size="18" '
                   f'font-weight="bold" fill="#000" font-family="DejaVu Sans,Verdana,Arial">'
                   f'{esc(s["t"])}</text>')

html = f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Operator Optimization Workflow</title>
<style>
  html,body{{margin:0;padding:0;background:#fff;}}
  #canvas{{position:relative;width:{W}px;height:{CANVAS_H}px;background:{BG};
          margin:0 auto;overflow:hidden;
          font-family:"DejaVu Sans",Verdana,"Helvetica Neue",Arial,sans-serif;}}
  .box{{position:absolute;box-sizing:border-box;border:2px solid;border-radius:7px;
       display:flex;flex-direction:column;align-items:center;justify-content:center;
       text-align:center;padding:2px 8px;}}
  .box .title{{font-weight:bold;font-size:19px;line-height:1.15;white-space:nowrap;}}
  .box .sub{{font-weight:normal;font-size:14.5px;line-height:1.2;white-space:nowrap;margin-top:3px;}}
  .side{{position:absolute;box-sizing:border-box;border:2px solid;border-radius:7px;
        display:flex;flex-direction:column;align-items:center;justify-content:center;
        text-align:center;padding:6px 6px;}}
  .side .title{{font-weight:bold;font-size:17.5px;line-height:1.2;margin-bottom:4px;white-space:nowrap;}}
  .side .row{{font-size:14.5px;line-height:1.6;white-space:nowrap;}}
  svg.wires{{position:absolute;left:0;top:0;width:{W}px;height:{CANVAS_H}px;pointer-events:none;}}
</style>
</head>
<body>
<div id="canvas">
  <svg class="wires">
    <defs>
      <marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7"
              orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#111"/></marker>
      <marker id="ahg" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7"
              orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#777"/></marker>
    </defs>
{chr(10).join("    " + s for s in svg)}
  </svg>
{chr(10).join("  " + b for b in blocks)}
</div>
<script>
/* 自适应：任何标题/行超出容器就逐档缩小，保证不换行、不溢出（渲染前同步执行） */
document.querySelectorAll('.box .title,.box .sub,.side .title,.side .row').forEach(function (el) {{
  var p = el.parentElement, maxW = p.clientWidth - 14;
  var fs = parseFloat(getComputedStyle(el).fontSize);
  var guard = 0;
  while (el.scrollWidth > maxW && fs > 10 && guard++ < 40) {{
    fs -= 0.5; el.style.fontSize = fs + 'px';
  }}
}});
</script>
</body>
</html>
'''
open("ours.html", "w", encoding="utf-8").write(html)
print("✓ ours.html  1051x%d  框(主链+侧栏)=%d" % (CANVAS_H, len(blocks)))
