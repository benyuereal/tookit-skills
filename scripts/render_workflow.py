#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""渲染我们的 14 步工作流图 v2 —— 加深配色 + 两条晋升阶梯 + 强制门。

## 相对 v1 的改动（业主反馈 2026-12-04）
1. **着色加深**：填充 = 原采样色与边框色按 30% 混合（色相不变、明度降低），
   边框/文字保持原采样值 —— 参考图配色不变，只是不再「浅得看不清」。
2. **补两条晋升阶梯**（原图漏了）：
   · 左：**P 层晋升** P0→P1→P2→P3→P4（含每层做什么 / 触发条件）
   · 右：**语言晋升** triton→tilelang→hip→asm（标注 HIP 常规终点、asm 仅必要时、非串行）
3. **补强制机制**：三道硬门（层/语言/跳级）+ 七条硬标准 E1–E7 + 物理触顶铁律
4. 内容 14 步 + 旁挂组件与 v1 一致，只增不减。
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# ── 参考图采样色（v1 已核对，不改色相）──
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
S = 2


def _rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def deepen(fill, border, t=0.30):
    """填充向边框色混合 t（色相不变、明度降低）—— 解决「太浅」。"""
    f, b = _rgb(fill), _rgb(border)
    return "#%02X%02X%02X" % tuple(int(f[i] + (b[i] - f[i]) * t) for i in range(3))


#: 加深后的填充（边框/文字用采样值）
CF = {k: (deepen(v[0], v[1]), v[1]) for k, v in C.items()}
CF["white"] = ("#FFFFFF", "#000000")
CF["reject"] = ("#FFFFFF", "#E03131")

W, H = 1560, 2300
CX = 880
BW, BH = 560, 78
MX = CX - BW // 2          # 主链左边界 600

# 我们的 14 步：(编号, 标题, 副标题, 配色, y)
STEPS = [
    ("01", "环境体检", "card_doctor 14 项机检 · hipprof / rocprof 可用性", "grey", 100),
    ("02", "基线测量 + 正确性", "loop.py run --deliver · base 每轮重测 · acc 对容差", "indigo", 212),
    ("03", "PMC Profiling", "hipprof --pmc · 逐 kernel 归因 · runs/pmc/*.json", "green", 452),
    ("04", "瓶颈归因（Roofline）", "roofline.json：binding / gaps 三轴 / 天花板", "green", 562),
    ("05", "方法选择", "method_options → 按 bound 选 class → analysis.md", "lblue", 672),
    ("06", "分支生成 K", "同一方法 × 不同超参（K-Branch）→ 待测变体", "purple", 782),
    ("07", "分支选优", "编译 · 正确性 · 同口径 benchmark → 选赢家", "purple", 892),
    ("08", "实现 + 变体注册", "写 impl（语言按阶梯选）· 注册 VARIANTS · candidates 登记", "lblue", 1002),
    ("09", "验证收益（硬判据）", "must_beat + acc + 3×MAD 噪声门 → ok / no_progress", "red", 1112),
    ("10", "归因 + SASS 验证", "ablate + isa_probe（确认优化真进指令）", "red", 1222),
    ("11", "记录策略结果", "effective / ineffective / failed → 账本 + 策略记忆", "red", 1332),
    ("13", "选最优", "best_known.json + base.json + baseline_history", "green", 1582),
    ("14", "结构化输出", "runs/ · receipts/ · bench_std.json · report.md", "green", 1692),
]
D1Y = 342      # 正确性通过？
D2Y = 1482     # 12 迭代上限到达？

FONT_B = None
FONT_R = None


def pick_font(*cands):
    for c in cands:
        if Path(c).exists():
            return c
    return None


FONT_B = pick_font("/System/Library/Fonts/Hiragino Sans GB.ttc",
                   "/System/Library/Fonts/STHeiti Medium.ttc",
                   "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
FONT_R = pick_font("/System/Library/Fonts/STHeiti Medium.ttc",
                   "/System/Library/Fonts/Hiragino Sans GB.ttc",
                   "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")

img = Image.new("RGB", (W * S, H * S), BG)
d = ImageDraw.Draw(img)


def F(size, bold=True):
    return ImageFont.truetype(FONT_B if bold else FONT_R, int(size * S))


def text(xy, s, size, color, anchor="mm", bold=False, thick=0):
    """`bold` 用粗体字体；`thick>0` 再叠同色描边加厚（标题用）。

    业主口径：「该加粗的地方加粗」—— 标题/关键标签加粗，正文保持常规，
    整页全粗会失去层次。
    """
    d.text((xy[0] * S, xy[1] * S), s, font=F(size, bool(bold)), fill=color,
           anchor=anchor,
           stroke_width=(int(thick * S) if thick else 0), stroke_fill=color)


def rbox(x, y, w, h, key, title, sub, radius=8, tsize=18, ssize=12.5):
    f, bd = CF[key]
    d.rounded_rectangle([x * S, y * S, (x + w) * S, (y + h) * S], radius=radius * S,
                        fill=f, outline=bd, width=max(1, int(1.8 * S)))
    ty = y + (h * 0.36 if sub else h * 0.55)
    text((x + w // 2, ty), title, tsize, bd, bold=True, thick=0.6)
    if sub:
        text((x + w // 2, ty + 26), sub, ssize, bd, bold=False)


def diamond(cx, cy, w, h, label_txt):
    pts = [(cx, cy - h // 2), (cx + w // 2, cy), (cx, cy + h // 2), (cx - w // 2, cy)]
    d.polygon([(p[0] * S, p[1] * S) for p in pts], fill="#FFFFFF", outline="#000000",
              width=max(1, int(1.8 * S)))
    text((cx, cy), label_txt, 15, "#000000", bold=True, thick=0.5)


def arrow(x1, y1, x2, y2, color="#111111", dash=False, head=11, width=1.6):
    import math
    if dash:
        dx, dy = x2 - x1, y2 - y1
        L = math.hypot(dx, dy) or 1
        ux, uy = dx / L, dy / L
        t = 0.0
        while t < L:
            t2 = min(t + 9, L)
            d.line([((x1 + ux * t) * S, (y1 + uy * t) * S),
                    ((x1 + ux * t2) * S, (y1 + uy * t2) * S)],
                   fill=color, width=int(width * S))
            t += 15
    else:
        d.line([(x1 * S, y1 * S), (x2 * S, y2 * S)], fill=color, width=int(width * S))
    if head:
        ang = math.atan2(y2 - y1, x2 - x1)
        p1 = (x2 - head * math.cos(ang - 0.42), y2 - head * math.sin(ang - 0.42))
        p2 = (x2 - head * math.cos(ang + 0.42), y2 - head * math.sin(ang + 0.42))
        d.polygon([(x2 * S, y2 * S), (p1[0] * S, p1[1] * S), (p2[0] * S, p2[1] * S)],
                  fill=color)


def polyline(points, color="#111111", dash=True):
    for i in range(len(points) - 1):
        arrow(points[i][0], points[i][1], points[i + 1][0], points[i + 1][1], color,
              dash, head=0 if i < len(points) - 2 else 11)


def lbox(x, y, w, h, key, lines, tsize=14, lsize=11.5, radius=7):
    """多行文本小面板。lines[0] 作标题（粗），其余正文。"""
    f, bd = CF[key]
    d.rounded_rectangle([x * S, y * S, (x + w) * S, (y + h) * S], radius=radius * S,
                        fill=f, outline=bd, width=max(1, int(1.5 * S)))
    text((x + w // 2, y + 15), lines[0], tsize, bd, bold=True, thick=0.6)
    for i, ln in enumerate(lines[1:]):
        text((x + w // 2, y + 36 + i * 19), ln, lsize, bd, bold=False)


# ══════════════════ 标题 ══════════════════
text((W // 2, 26), "算子优化标准工作流 · 我们的实现版", 25, "#111111", bold=True, thick=0.8)
text((W // 2, 56), "14 步主链 + 两条独立晋升轴（P 层 / 语言）+ 三道强制门"
                   "　·　配色取自参考图七类语义色（加深 30%）", 12.5, "#333333")

# ══════════════════ 主链 ══════════════════
for no, title, sub, key, y in STEPS:
    rbox(MX, y, BW, BH, key, "%s  %s" % (no, title), sub)

arrow(CX, 212 + BH, CX, D1Y - 54)
diamond(CX, D1Y, 210, 106, "正确性通过？")
arrow(CX + 105, D1Y, 1176, D1Y)
text((1140, D1Y - 15), "否", 13, "#333333")
rbox(1180, D1Y - 42, 350, 84, "reject", "标记拒绝（REJECTED_ACCURACY）", "终止本轮 · 保留证据",
     tsize=15)
arrow(CX, D1Y + 54, CX, 452)
text((CX + 14, D1Y + 68), "是", 13, "#333333", anchor="lm")

for i in range(len(STEPS) - 1):
    cur, nxt = STEPS[i], STEPS[i + 1]
    if cur[0] in ("01", "02") or nxt[0] == "13":
        continue
    arrow(CX, cur[4] + BH, CX, nxt[4])

arrow(CX, 1332 + BH, CX, D2Y - 56)
diamond(CX, D2Y, 250, 110, "12  迭代上限到达？")
arrow(CX, D2Y + 56, CX, 1582)
text((CX + 14, D2Y + 72), "是", 13, "#333333", anchor="lm")
polyline([(CX - 125, D2Y), (575, D2Y), (575, 500), (MX - 6, 500)])
text((640, D2Y - 16), "否（继续迭代）", 13, "#333333", anchor="lm")

# ══════════════════ 左：P 层晋升阶梯 ══════════════════
LX, LW = 40, 520
lbox(LX, 120, LW, 96, "grey",
     ["工具注册表（旁挂）", "13 条：能力型 4 · 缺失 6 · 假 4",
      "toolbox.py —— 被测 agent 只被告知其中 2 个"])
text((LX + LW // 2, 246), "P 层晋升阶梯（方法轴 · 低层先做）", 15, "#1F1B6B", bold=True, thick=0.5)
PL = [
    ("P0   换库 / 换后端", "aiter · lightop · hipblaslt · marlin 布局", "lblue"),
    ("P1   融合 / 布局", "fusion-boundary · layout-pack · table-miss", "lblue"),
    ("P2   执行配置", "tile · 常驻 · 调度（海光卡近死路，快速穿越）", "lblue"),
    ("P3   ISA 级", "矢量宽度 · 分支特化 · 指令选择（需 SASS 证据）", "purple"),
    ("P4   创新算法", "重定义物化边界：加载/计算重叠 · 等价变换 · 减少中间落地", "purple"),
]
py = 266
for i, (t, s, key) in enumerate(PL):
    rbox(LX, py, LW, 74, key, t, s, tsize=15, ssize=11.5)
    if i < len(PL) - 1:
        arrow(LX + LW // 2, py + 74, LX + LW // 2, py + 92, "#444444", head=9)
    py += 92
lbox(LX, py + 6, LW, 96, "red",
     ["触发晋升的硬标准（任一命中即强制）",
      "E1 同层连续 ≥2 次 NO_GAIN　E2 流水线问题",
      "E3 无法精细化排布　E4 同层 ≥3 变体无进展"])

# ══════════════════ 左：知识库 ══════════════════
lbox(LX, 1000, LW, 96, "orange",
     ["知识库（旁挂）", "6 面 × 6 类 · 自检框 · 历史最好成绩",
      "knowledge/best_known.json · refuted_methods.json"])
arrow(LX + LW, 1048, MX - 10, 1050, "#888888", dash=True)

# ══════════════════ 右：语言晋升阶梯 ══════════════════
RX, RW = 1200, 330
text((RX + RW // 2, 414), "语言晋升阶梯（实现轴）", 15, "#3A1D7A", bold=True, thick=0.5)
LL = [
    ("triton", "高层 DSL · 编译器全排", "purple"),
    ("tilelang", "显式 layout / pipeline", "purple"),
    ("hip", "常规终点 · 全控 barrier/寄存器/指令", "purple"),
    ("asm", "仅必要时 · 编译器证明做不到才上", "purple"),
]
py = 434
for i, (t, s, key) in enumerate(LL):
    rbox(RX, py, RW, 74, key, t, s, tsize=15, ssize=11)
    if i < len(LL) - 1:
        arrow(RX + RW // 2, py + 74, RX + RW // 2, py + 92, "#444444", head=9)
    py += 92
lbox(RX, py + 4, RW, 112, "indigo",
     ["语言规则（非串行）",
      "· 高性能算子（GEMM/MoE 含 GEMM）",
      "  最低档直接 hip，不必先走 DSL",
      "· 普通 elementwise 不换语言"])
lbox(RX, 1030, RW, 96, "orange",
     ["策略记忆（旁挂）", "本轮 + 全局 · 避免重复试错", "strategy_memory.json（仍空白）"])
arrow(RX, 1078, MX + BW + 10, 1390, "#888888", dash=True)

# ══════════════════ 右下：物理触顶铁律 ══════════════════
lbox(RX, 1180, RW, 156, "red",
     ["物理触顶 → 停止调优",
      "· 带宽 > M 分档阈值",
      "   M=1: 95%　M=32: 85%　M≥160: 70%",
      "· 算力 > 75%",
      "· 库 ≥ 理论 90%",
      "命中 → 交付 / 沉淀 / stop"])

# ══════════════════ 底部：三道强制门 ══════════════════
GY = 1830
text((W // 2, GY - 24), "三道强制门（loop.py run 硬拦，不是建议）", 17, "#111111", bold=True, thick=0.6)
gates = [
    ("【P 轴】层晋升门", ["候选层 < 最低可做层 → 拒绝跑",
                          "已判走完的层不许再调参",
                          "最低可做层 = 第一个有候选且未走完的层"], "red"),
    ("【P 轴·跳级】跳级门", ["候选层 > 最低未走完层且低层未试 → 拒绝",
                             "唯一逃生口：skip_level_reason",
                             "+ skip_level_evidence（卡内持久证据）"], "red"),
    ("【语言轴】语言门", ["候选语言 < required_language → 拒绝",
                          "可直接跳档，不要求逐级",
                          "可用档探测：不可用档不会被要求"], "red"),
]
gw = (W - 120) // 3
for i, (t, lines, key) in enumerate(gates):
    x = 60 + i * (gw + 20)
    lbox(x, GY + 6, gw, 118, key, [t] + lines, tsize=15, lsize=11.5)

# 七条硬标准 + 两条轴说明
lbox(60, GY + 140, W - 120, 150, "lblue",
     ["七条晋升硬标准（E1–E7，任一命中即触发；全部来自机器可核数据）",
      "E1 同层无进展（连续 ≥2 次 REJECTED_NO_GAIN）　　E2 流水线设计问题（pipeline 类无进展 / SASS barrier 密集）",
      "E3 无法精细化排布（layout·residency·isa 类无进展 / LDS 仍 32-bit）　　E4 实现形态到顶（同层 ≥3 变体、最好 <0.5%）",
      "E5 SASS 未验证（声称 isa_expect 但 runs/isa 无证据）　　E6 归因不成立（PMC limiter 与已试 class 不匹配）",
      "E7 分支未优选（SASS 热循环仍有 s_cbranch）",
      "两条独立轴：P 轴（方法） 与 语言轴（实现） 不冲突 —— P4+triton 合法，P2+hip 也合法；任一轴晋升都不消耗另一轴"],
     tsize=15, lsize=11.5)

# 图例
ly = 2150
text((60, ly), "配色语义（加深 30%，色相取自参考图）", 16, "#111111", anchor="lm", bold=True, thick=0.5)
legend = [("grey", "环境 / 配置"), ("indigo", "校验"), ("green", "测量 / 分析 / 输出"),
          ("lblue", "分类 / 选择 / 实现"), ("purple", "生成 / 探索 / 晋升"),
          ("red", "验证 / 归因 / 记录 / 门禁"), ("orange", "知识 / 记忆")]
for i, (key, lab) in enumerate(legend):
    col, row = i % 4, i // 4
    x = 60 + col * 340
    y = ly + 34 + row * 40
    f, bd = CF[key]
    d.rounded_rectangle([x * S, (y - 11) * S, (x + 28) * S, (y + 11) * S], radius=4 * S,
                        fill=f, outline=bd, width=int(1.5 * S))
    text((x + 38, y), lab, 13, "#333333", anchor="lm", bold=False)

text((60, ly + 128), "状态图另见 docs/assets/workflow-status-2026-12-04.webp"
                     "（绿=已验证 / 黄=机制未接线 / 红=缺失）", 12, "#555555",
     anchor="lm")

out = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/workflow-v2.png")
img.resize((W, H), Image.LANCZOS).save(out, "PNG", optimize=True)
print("✓ %s（%dx%d，%d KB）" % (out, W, H, Path(out).stat().st_size // 1024))
