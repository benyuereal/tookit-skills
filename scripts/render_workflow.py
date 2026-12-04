#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 Pillow 渲染我们自己的 14 步工作流图 —— 配色 1:1 取自参考图。

## 为什么自写渲染器
容器没有 CJK 字体（只有 DejaVu），cairosvg 缺 cairo 库；本机有
`Hiragino Sans GB` / `STHeiti` 但没装 SVG 栅格化器。
Pillow 在本机可用且字体齐全 → 直接画，保证中文与配色都不走样。

## 配色（`ref-workflow.jpg` 像素采样值，**不许改**）
  灰·环境/配置     填充 #F5F5F5  边框/字 #000000
  靛蓝·校验        填充 #F0EDFE  边框/字 #51499F
  绿·测量/分析/输出 填充 #DFF4ED  边框/字 #144736
  浅蓝·分类/选择   填充 #E3EFFD  边框/字 #2A4BAC
  紫·生成/探索     填充 #E6EFFE  边框/字 #2F1D95
  红·验证/记录     填充 #FFEDEB  边框/字 #8F0F0E
  橙·知识/记忆     填充 #FDEDDD  边框/字 #9C5C39
  白·判定菱形      填充 #FFFFFF  边框/字 #000000
  白·拒绝框        填充 #FFFFFF  边框/字 #E03131
  画布 #FCFCFC
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# ── 配色（采样值）──
C = {
    "grey":   ("#F5F5F5", "#000000"),
    "indigo": ("#F0EDFE", "#51499F"),
    "green":  ("#DFF4ED", "#144736"),
    "lblue":  ("#E3EFFD", "#2A4BAC"),
    "purple": ("#E6EFFE", "#2F1D95"),
    "red":    ("#FFEDEB", "#8F0F0E"),
    "orange": ("#FDEDDD", "#9C5C39"),
    "white":  ("#FFFFFF", "#000000"),
    "reject": ("#FFFFFF", "#E03131"),
}
BG = "#FCFCFC"

S = 2                      # 超采样倍数（输出更清晰）
W, H = 1280, 1950
CX = 640
BW, BH = 520, 76
SIDE_W = 306

def _pick_font(*cands):
    for c in cands:
        if Path(c).exists():
            return c
    return None


FONT_B = _pick_font("/System/Library/Fonts/Hiragino Sans GB.ttc",
                    "/System/Library/Fonts/STHeiti Medium.ttc",
                    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
FONT_R = _pick_font("/System/Library/Fonts/STHeiti Medium.ttc",
                    "/System/Library/Fonts/Hiragino Sans GB.ttc",
                    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")


def F(size, bold=True):
    return ImageFont.truetype(FONT_B if bold else FONT_R, size * S)


# 我们的 14 步：(编号, 标题, 副标题, 配色, y)
STEPS = [
    ("01", "环境体检", "card_doctor 14 项机检 · hipprof / rocprof 可用性", "grey", 78),
    ("02", "基线测量 + 正确性", "loop.py run --deliver · base 每轮重测 · acc 对容差", "indigo", 188),
    ("03", "PMC Profiling", "hipprof --pmc · 逐 kernel 归因 · runs/pmc/*.json", "green", 418),
    ("04", "瓶颈归因（Roofline）", "roofline.json：binding / gaps 三轴 / 天花板", "green", 518),
    ("05", "方法选择", "method_options → 按 bound 选 class → analysis.md", "lblue", 618),
    ("06", "分支生成 K", "同一方法 × 不同超参（K-Branch）→ 待测变体", "purple", 718),
    ("07", "分支选优", "编译 · 正确性 · 同口径 benchmark → 选赢家", "purple", 818),
    ("08", "实现 + 变体注册", "写 impl · 注册 VARIANTS · candidates.yaml 登记", "lblue", 918),
    ("09", "验证收益（硬判据）", "must_beat + acc + 3×MAD 噪声门 → ok / no_progress", "red", 1018),
    ("10", "归因 + SASS 验证", "ablate + isa_probe（确认优化真进指令）", "red", 1118),
    ("11", "记录策略结果", "effective / ineffective / failed → 账本 + 策略记忆", "red", 1218),
    ("13", "选最优", "best_known.json + base.json + baseline_history", "green", 1468),
    ("14", "结构化输出", "runs/ · receipts/ · bench_std.json · report.md", "green", 1568),
]

LEFT = [
    ("工具注册表", "13 条：能力型 4 · 缺失 6 · 假 4", "grey", 56, 370, SIDE_W, 150),
    ("知识库", "6 面 × 6 类 · 自检框 · 历史最好成绩", "orange", 56, 600, SIDE_W, 150),
]
RIGHT = [
    ("策略记忆", "本轮 + 全局 · 避免重复试错", "orange", 918, 1185, SIDE_W, 150),
]

img = Image.new("RGB", (W * S, H * S), BG)
d = ImageDraw.Draw(img)


def text(xy, s, size, color, anchor="mm", bold=True):
    d.text((xy[0] * S, xy[1] * S), s, font=F(size, bold), fill=color, anchor=anchor)


def rbox(x, y, w, h, key, title, sub, radius=8):
    f, s = C[key]
    d.rounded_rectangle([x * S, y * S, (x + w) * S, (y + h) * S],
                        radius=radius * S, fill=f, outline=s, width=max(1, int(1.8 * S)))
    ty = y + (h * 0.36 if sub else h * 0.55)
    text((x + w // 2, ty), title, 18, s)
    if sub:
        text((x + w // 2, ty + 27), sub, 12.5, s, bold=False)


def diamond(cx, cy, w, h, label_txt):
    pts = [(cx, cy - h // 2), (cx + w // 2, cy), (cx, cy + h // 2), (cx - w // 2, cy)]
    d.polygon([(p[0] * S, p[1] * S) for p in pts], fill="#FFFFFF", outline="#000000",
              width=max(1, int(1.8 * S)))
    text((cx, cy), label_txt, 15, "#000000")


def arrow(x1, y1, x2, y2, color="#111111", dash=False, head=11):
    if dash:
        # 手绘虚线
        import math
        dx, dy = x2 - x1, y2 - y1
        L = math.hypot(dx, dy) or 1
        ux, uy = dx / L, dy / L
        t = 0.0
        while t < L:
            t2 = min(t + 9, L)
            d.line([((x1 + ux * t) * S, (y1 + uy * t) * S),
                    ((x1 + ux * t2) * S, (y1 + uy * t2) * S)],
                   fill=color, width=int(1.6 * S))
            t += 15
    else:
        d.line([(x1 * S, y1 * S), (x2 * S, y2 * S)], fill=color, width=int(1.6 * S))
    # 箭头
    import math
    ang = math.atan2(y2 - y1, x2 - x1)
    p1 = (x2 - head * math.cos(ang - 0.4), y2 - head * math.sin(ang - 0.4))
    p2 = (x2 - head * math.cos(ang + 0.4), y2 - head * math.sin(ang + 0.4))
    d.polygon([(x2 * S, y2 * S), (p1[0] * S, p1[1] * S), (p2[0] * S, p2[1] * S)], fill=color)


def curve(points, color="#111111", dash=True):
    """折线（用多段直线近似曲线）。"""
    for i in range(len(points) - 1):
        arrow(points[i][0], points[i][1], points[i + 1][0], points[i + 1][1],
              color, dash, head=0 if i < len(points) - 2 else 11)


# ── 标题 ──
text((CX, 22), "算子优化标准工作流 · 我们的实现版", 24, "#111111")
text((CX, 48), "配色严格取自参考图的七类语义色（颜色 = 步骤类别，不表达状态）", 12,
     "#555555", bold=False)

# ── 主链框 ──
bx = CX - BW // 2
for no, title, sub, key, y in STEPS:
    rbox(bx, y, BW, BH, key, "%s  %s" % (no, title), sub)

# ── 02 → 正确性判定菱形 ──
dy = 323
arrow(CX, 188 + BH, CX, dy - 52)
diamond(CX, dy, 200, 104, "正确性通过？")
arrow(CX + 100, dy, 872, dy)
text((820, dy - 14), "否", 13, "#333333")
rbox(876, dy - 40, 372, 80, "reject", "标记拒绝（REJECTED_ACCURACY）", "终止本轮 · 保留证据")
arrow(CX, dy + 52, CX, 418)
text((CX + 14, dy + 66), "是", 13, "#333333", anchor="lm")

# ── 主链竖向箭头 ──
ys = [(s[0], s[4]) for s in STEPS]
for i in range(len(STEPS) - 1):
    cur, nxt = STEPS[i], STEPS[i + 1]
    if cur[0] in ("01", "02"):
        continue
    if nxt[0] == "13":
        continue
    arrow(CX, cur[4] + BH, CX, nxt[4])

# ── 12 迭代上限菱形 ──
d2y = 1368
arrow(CX, 1218 + BH, CX, d2y - 52)
diamond(CX, d2y, 240, 104, "12  迭代上限到达？")
arrow(CX, d2y + 52, CX, 1468)
text((CX + 14, d2y + 66), "是", 13, "#333333", anchor="lm")
# 否 → 回边（左侧）
curve([(CX - 110, d2y), (250, d2y), (176, 448), (bx - 4, 456)])
text((250, d2y - 16), "否（继续迭代）", 13, "#333333")

# ── 侧栏 ──
for (t, s, key, x, y, w, h) in LEFT:
    rbox(x, y, w, h, key, t, s)
    arrow(x + w + 4, y + h // 2, bx - 10, 458, "#888888", dash=True)
for (t, s, key, x, y, w, h) in RIGHT:
    rbox(x, y, w, h, key, t, s)
    arrow(x - 4, y + h // 2, bx + BW + 10, 1256, "#888888", dash=True)

# ── 图例 ──
ly = 1720
text((56, ly), "配色语义（与参考图一致）", 17, "#111111", anchor="lm")
legend = [
    ("grey", "环境 / 配置"), ("indigo", "校验（正确性基准）"),
    ("green", "测量 / 分析 / 输出"), ("lblue", "分类 / 选择 / 实现"),
    ("purple", "生成 / 探索"), ("red", "验证 / 归因 / 记录"),
    ("orange", "知识 / 记忆"),
]
for i, (key, label_txt) in enumerate(legend):
    col, row = i % 4, i // 4
    x = 56 + col * 300
    y = ly + 40 + row * 44
    f, s = C[key]
    d.rounded_rectangle([x * S, (y - 11) * S, (x + 28) * S, (y + 11) * S],
                        radius=4 * S, fill=f, outline=s, width=int(1.5 * S))
    text((x + 38, y), label_txt, 13.5, "#333333", anchor="lm", bold=False)

text((56, ly + 150), "状态图另见 docs/assets/workflow-status-2026-12-04.webp"
                     "（绿=已验证 / 黄=机制未接线 / 红=缺失）", 12, "#666666",
     anchor="lm", bold=False)

out = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/workflow.png")
img = img.resize((W, H), Image.LANCZOS)
img.save(out, "PNG", optimize=True)
print("✓ %s（%dx%d，%d KB）" % (out, W, H, out.stat().st_size // 1024))
