#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""escalation.html —— 两条晋升轴（P 层 / 语言）的决策子流程。

判据全部来自 engine/escalation.py 真实常量。
布局：左右两列各自一条链；终止节点（REJECTED）是死路，
      「通过门」走旁路（dashed）绕过它继续往下。
"""
import sys

C = {
    "grey":   ("#F2F1EC", "#53524E", "#3C3B38"),
    "indigo": ("#F0EDFE", "#130A81", "#130A81"),
    "reject": ("#FEECEA", "#9C0A0A", "#9C0A0A"),
    "green":  ("#DFF4ED", "#0D3C2C", "#0D3C2C"),
    "green2": ("#DFF4EF", "#325D4C", "#144736"),
    "lblue":  ("#E3EFFD", "#15308B", "#15308B"),
    "lblue2": ("#E6EFFE", "#122986", "#122986"),
    "purple": ("#EDEAFD", "#1F187F", "#1F187F"),
    "red":    ("#FFEDEB", "#8F0F0E", "#8F0F0E"),
    "orange": ("#FEEEDE", "#925330", "#925330"),
}
BG = "#FCFCFC"
W = 1051
BH, GAP, DIA_H, DIA_HW = 66, 24, 86, 172
TOP = 24

TRACKS = [
    {"x0": 64,  "w": 440, "cx": 284, "bypass": 42},    # P-LEVEL（旁路在左）
    {"x0": 561, "w": 440, "cx": 781, "bypass": 539},   # LANGUAGE
]

P_NODES = [
    ("box",  "P0 → P4  Escalation", "library · fuse · exec config · ISA · algorithm", "grey"),
    ("box",  "required_level(card)", "first level with candidates and not exhausted", "green"),
    ("dia",  "candidate.level &lt; required ?", None, None),
    ("term", "REJECTED · P gate", "lower levels stay closed once exhausted", "reject"),
    ("rule", "level is exhausted when", "2× NO_GAIN · or 3 variants below 0.5%", "red"),
    ("box",  "required_level moves up", "P0 closed → P1 opens · never back down", "purple"),
    ("box",  "P4 reached", "no higher method level → switch axis", "lblue2"),
]
L_NODES = [
    ("box",  "triton → tilelang → hip → asm", "non-serial · hip terminal · asm only if forced", "grey"),
    ("box",  "required_language(card)", "derived from the surface class being attacked", "green"),
    ("rule", "GEMM / MoE-with-GEMM", "start at hip, skip the DSL rungs", "purple"),
    ("box",  "probe installed runtimes", "an unavailable rung is never demanded", "green"),
    ("dia",  "candidate.language &lt; required ?", None, None),
    ("term", "REJECTED · language gate", "jumping up is always allowed", "reject"),
    ("box",  "compile &amp; run", "same 5-tuple measurement as every other candidate", "lblue2"),
]

svg, blocks = [], []

for ti, tr in enumerate(TRACKS):
    x0, w, cx, bx = tr["x0"], tr["w"], tr["cx"], tr["bypass"]
    nodes = P_NODES if ti == 0 else L_NODES

    # 先算 y
    heights = [DIA_H if k == "dia" else BH for (k, *_r) in nodes]
    ys, y = [], TOP
    for h in heights:
        ys.append(y); y += h + GAP
    total_h = ys[-1] + heights[-1]

    prev_kind, prev_y, prev_h = None, None, None
    last_dia = None            # (dia_y, dia_h) 用于旁路起点

    for i, ((kind, title, sub, color), yy, hh) in enumerate(zip(nodes, ys, heights)):
        # —— 入线 ——
        if prev_kind is not None:
            if prev_kind == "term":
                pass                                   # 终止节点无出边
            else:
                svg.append(f'<line x1="{cx}" y1="{prev_y+prev_h}" x2="{cx}" y2="{yy}" '
                           f'stroke="#111" stroke-width="2" marker-end="url(#ah)"/>')
        # 菱形 → 终止：side 标注 yes
        if prev_kind == "dia" and kind == "term":
            svg.append(f'<text x="{cx+8}" y="{yy-8}" font-size="13" fill="#111" '
                       f'font-family="DejaVu Sans,Verdana,Arial">yes</text>')

        if kind == "dia":
            cy = yy + hh // 2
            pts = f"{cx},{yy} {cx+DIA_HW},{cy} {cx},{yy+DIA_H} {cx-DIA_HW},{cy}"
            svg.append(f'<polygon points="{pts}" fill="#fff" stroke="#000" stroke-width="2"/>')
            svg.append(f'<text x="{cx}" y="{cy+5}" text-anchor="middle" font-size="14.5" '
                       f'font-weight="bold" fill="#000" '
                       f'font-family="DejaVu Sans,Verdana,Arial">{title}</text>')
            last_dia = (yy, hh)
        else:
            fill, bd, tc = C[color]
            cls = "term" if kind == "term" else ("rule" if kind == "rule" else "box")
            blocks.append(
                f'<div class="{cls}" style="left:{x0}px;top:{yy}px;width:{w}px;height:{hh}px;'
                f'background:{fill};border-color:{bd}">'
                f'<div class="title" style="color:{tc}">{title}</div>'
                + (f'<div class="sub" style="color:{tc}">{sub}</div>' if sub else '')
                + '</div>')
            # 终止节点：从菱形旁路绕过
            if kind == "term" and last_dia is not None:
                nxt_y = ys[i + 1] if i + 1 < len(ys) else None
                if nxt_y is not None:
                    y1 = last_dia[0] + last_dia[1]        # 菱形底
                    svg.append(
                        f'<path d="M {cx} {y1} L {cx} {y1+10} L {bx} {y1+10} '
                        f'L {bx} {nxt_y-12} L {cx} {nxt_y-12}" fill="none" stroke="#777" '
                        f'stroke-width="2" stroke-dasharray="7,6"/>')
                    svg.append(f'<line x1="{cx}" y1="{nxt_y-12}" x2="{cx}" y2="{nxt_y}" '
                               f'stroke="#111" stroke-width="2" marker-end="url(#ah)"/>')
                    svg.append(f'<text x="{bx + (12 if ti == 0 else -12)}" y="{(y1+nxt_y)//2}" '
                               f'text-anchor="{"end" if ti == 0 else "start"}" font-size="13" '
                               f'fill="#555" font-family="DejaVu Sans,Verdana,Arial" '
                               f'transform="rotate(0) "'
                               f'{bx + (12 if ti == 0 else -12)} {(y1+nxt_y)//2})">no</text>')
        prev_kind, prev_y, prev_h = kind, yy, hh

    tr["bottom"] = total_h

BY = max(t["bottom"] for t in TRACKS) + 76
fill, bd, tc = C["indigo"]
blocks.append(f'<div class="box" style="left:64px;top:{BY}px;width:937px;height:92px;'
              f'background:{fill};border-color:{bd}">'
              f'<div class="title" style="color:{tc}">Two axes · no consumption</div>'
              f'<div class="sub" style="color:{tc}">'
              f'P4 + triton is legal　·　P2 + hip is legal　·　'
              f'ascending one axis never spends the other</div></div>')
CANVAS_H = BY + 92 + 22

html = f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Escalation Sub-flow · P-Level and Language</title>
<style>
  html,body{{margin:0;padding:0;background:#fff;}}
  #canvas{{position:relative;width:{W}px;height:{CANVAS_H}px;background:{BG};
          margin:0 auto;overflow:hidden;
          font-family:"DejaVu Sans",Verdana,"Helvetica Neue",Arial,sans-serif;}}
  .rule{{border-style:dashed !important;}}
  .box,.term,.rule{{position:absolute;box-sizing:border-box;border:2px solid;border-radius:7px;
       display:flex;flex-direction:column;align-items:center;justify-content:center;
       text-align:center;padding:2px 8px;}}
  .box .title,.term .title,.rule .title{{font-weight:bold;font-size:17px;line-height:1.15;white-space:nowrap;}}
  .box .sub,.term .sub,.rule .sub{{font-weight:normal;font-size:13.5px;line-height:1.2;
                        white-space:nowrap;margin-top:3px;}}
  svg.wires{{position:absolute;left:0;top:0;width:{W}px;height:{CANVAS_H}px;pointer-events:none;}}
</style>
</head>
<body>
<div id="canvas">
  <svg class="wires">
    <defs>
      <marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7"
              orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#111"/></marker>
    </defs>
{chr(10).join("    " + s for s in svg)}
  </svg>
{chr(10).join("  " + b for b in blocks)}
</div>
<script>
document.querySelectorAll('.box .title,.box .sub,.term .title,.term .sub,.rule .title,.rule .sub').forEach(function (el) {{
  var p = el.parentElement, maxW = p.clientWidth - 14, fs = parseFloat(getComputedStyle(el).fontSize), g = 0;
  while (el.scrollWidth > maxW && fs > 9 && g++ < 40) {{ fs -= 0.5; el.style.fontSize = fs + 'px'; }}
}});
</script>
</body>
</html>
'''
open("escalation.html", "w", encoding="utf-8").write(html)
print("✓ escalation.html  1051x%d" % CANVAS_H)
