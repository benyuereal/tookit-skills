#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""escalation —— P 层与实现语言的**强制晋升**（硬标准 + 硬门，不是建议）。

## 为什么（2026-12-04 真实臂实测）

真 arm 跑 `moe-layer-l1-opt`：引擎给了 **10 次 P0 换库指令**，Claude 跑了 8 次
`loop.py next`，但 `scaffold_p0_variant` **一次没跑** —— 它自己造了
`impl_i/j/k/l/m/n/o/p`（impl-a + CTA 数 / 去 clone = P2 级），拿到 -3.9% 就收工。

⇒ 引擎的 P 层调度只是「建议」，agent 可以不理。这样永远摸不到 P0 换库，
更摸不到 P4 降精度。

## 晋升硬标准（任一命中 → **强制**升级，不受 agent 自由裁量）

判据全部来自**机器可核的数据**，不来自散文：

| 代号 | 判据 | 数据来源 |
|---|---|---|
| **E1 同层无进展** | 该层连续 ≥2 条 `REJECTED_NO_GAIN` | 账本 `level`+`decision` |
| **E2 流水线设计问题** | class=pipeline 无进展，或 SASS 显示 barrier/等待深度异常 | 账本 + `runs/isa/` |
| **E3 无法精细化排布** | class∈{layout,residency,isa-policy} 无进展，或 SASS 仍是 `ds_read_b32`（未向量化） | 账本 + `runs/isa/` |
| **E4 实现形态到顶** | 同层已试 ≥3 个变体，最好进展 <0.5% | 账本 `delta_pct` |
| **E5 SASS 未验证** | 候选声明 `isa_expect` 但 `runs/isa/` 无对应证据 | 候选 + `runs/isa/` |
| **E6 归因不成立** | `roofline.pmc_crosscheck` 的 limiter 与候选 class 不匹配（攻错方向） | `roofline.json` |
| **E7 分支未优选** | SASS 热循环里仍有 `s_cbranch`（未展开/未特化） | `runs/isa/` |

## 语言晋升（换语言也是硬标准）

Triton 有四个**结构性天花板**，撞上不是调参能解决的：

| 天花板 | 对应 class | 换到 |
|---|---|---|
| barrier / 流水深度不可控 | pipeline | HIP |
| LDS swizzle / 寄存器分配不可控 | layout, residency | HIP |
| 指令选择不可控（矢量宽度/分支特化） | isa-policy | HIP |
| fp8 细粒度缩放不可控 | precision | HIP |

⇒ 这些类上「同层已判走完」= **必须换 HIP/CUDA 原生实现**。
但**普通逐元素算子不换**（Triton 足够，换语言没有收益）——判据见 `ELEMENTWISE_OPS`。

## 强制门

`loop.py run` 在六道门之后加 `gate_problems()`：
· 候选层 < 强制晋升后的最低层 → 拒绝跑
· 候选语言 < 要求语言 → 拒绝跑

宁可拦住，也不许「规则对某个候选不生效」。
"""
from __future__ import annotations

# ══════════════════════════════════════════════════════════════════
# **两条独立轴**（业主 2026-12-04）
#
#   ① **P 轴**（方法层）：P0 换库 → P1 融合/布局 → P2 执行配置 → P3 ISA
#                        → **P4 创新性算法**
#      P4 的核心思想是「**数据加载与计算重叠**」：
#        · FlashAttention —— 流式分块，不物化 N×N，边算边归约
#        · Mega / MegaMoE —— mega-kernel 融合 + 异步拷贝双缓冲 + expert 流水
#        · mHC —— 混合融进相邻算子 epilogue，消掉一次残差往返
#      目录：`skills/op-optimize/references/p4-algorithmic.yaml`
#
#   ② **语言轴**（实现层）：triton → tilelang → hip → asm
#      目录：`skills/op-hip-compile/references/build-recipes.md`
#
# **两轴不冲突**（这条是硬约束，别写成耦合）：
#   · P4 + triton 合法（算法创新不一定要原生语言）
#   · P2 + hip 合法（结构天花板与 P 层无关）
#   · 任一轴晋升都不"消耗"另一轴；各自的判据独立计算
# ══════════════════════════════════════════════════════════════════

import json
from pathlib import Path

#: 优化层级（低层先做）。与 nextstep / loop 共用，**单点定义**。
LEVEL_ORDER = ("P0", "P1", "P2", "P3", "P4")

#: 「同层连续几次 NO_GAIN 判该层走完」。业主定 2。
NOGAIN_STREAK = 2

#: 「同层已试几个变体无实质进展 → 形态到顶」。
FORM_EXHAUSTED_N = 3

#: 「无实质进展」阈值（%）。与 harness 的 MARGIN_MIN_PCT 同口径。
NO_PROGRESS_PCT = 0.5

#: 实现语言序（用于「候选语言 < 要求语言」比较）。
#:
#: ```
#: triton  →  tilelang  →  cuda/hip  →  asm（仅在必要时）
#: ```
#:
#: 业主 2026-12-04 的两句话要一起读：
#:   ① 「triton - tilelang - cuda/hip - asm（仅在必要的时候）」
#:   ② 「个别场景**可以直接 hip**，比如说 gemm 等高性能的场景，必须榨干硬件利用率，
#:      这个晋升**不是串行的**」
#:
#: ⇒ 本阶梯是**可达档位排序**，不是「必须逐级走」的状态机：
#:   · gate 只拒「档位不够」，**不拒跳档**
#:   · 高性能算子（GEMM/attention/MMA）最低档直接是 hip
#: · `cuda` 与 `hip` 同一档（本机 DCU gfx938 无 CUDA 原生路径，HIPIFY 纯搬运）
#: · `asm` 只在编译器被证明做不到时才要求（`asm_needed()`）
LANG_ORDER = ("triton", "tilelang", "hip", "asm")

#: 常规终点语言：到了 HIP 就不再要求换语言，除非 `asm_needed()` 命中。
TERMINAL_LANGUAGE = "hip"

#: 语言别名：在本机等价于 hip 的写法。CUDA 代码经 HIPIFY 后就是 HIP，
#: 既不该被要求「再换一次」，也不该因写 cuda 而受罚。
LANG_ALIAS = {"cuda": "hip", "rocm": "hip", "hipcc": "hip", "dtk": "hip",
              "tile-lang": "tilelang", "tl": "tilelang", "tile_lang": "tilelang",
              "sass": "asm", "isa": "asm", "assembly": "asm", "asm-isa": "asm"}

#: 各类攻击面的**最低语言档**（floor，不是必须逐级走到的点）。
#:
#: | class | 最低档 | 为什么 |
#: |---|---|---|
#: | memory-path / tier | triton | 访存路径 Triton 能表达 |
#: | pipeline / layout / residency | **tilelang** | 需要显式 layout / pipeline / 常驻控制 |
#: | isa-policy / precision | **hip** | 指令选择 / fp8 细粒度缩放，tilelang 表达不了 |
CLASS_MIN_LANG = {
    "pipeline": "tilelang",
    "layout": "tilelang",
    "residency": "tilelang",
    "isa-policy": "hip",
    "precision": "hip",
    "memory-path": "triton",
    "tier": "triton",
}

#: **纯高性能算子**：必须榨干硬件利用率，语言最低档直接是 `hip`。
#:
#: 业主 2026-12-04：「个别场景可以直接 hip，比如说 gemm 等高性能的场景」。
#: 判据只看**算子类别**（卡名/op 字段），不做性能推断。
PURE_HIGH_PERF_TOKENS = ("gemm", "matmul", "mm", "attn", "attention", "mma",
                         "flash", "conv")

#: **含 GEMM 的复合算子**：不是纯 GEMM，但内部有 grouped GEMM 流水线，
#: 其卡点常就在 GEMM 的 launch/tile/驻留/combine 融合上。
#:
#: 业主 2026-12-04：「MoE 里面有 gemm 也可以试试 hip 或者 marlin 布局等……
#: 不是纯 gemm 但是**包含 gemm 相关的流水线可能是卡点**，这些就可以试试 hip。」
#:
#: 对这类算子：**允许直接上 hip**（gate 不拦跳档），且命中流水线/GEMM 类
#: 瓶颈时**推荐 hip**（不是像纯 GEMM 那样强制）。
GEMM_COMPOSITE_TOKENS = ("moe", "fmoe", "expert", "grouped", "gating",
                         "mla", "sparse-mla")

#: 简单逐元素算子：Triton 足够，**不换语言**（换语言没有收益，是纯浪费）。
ELEMENTWISE_OPS = ("silu", "mul", "add", "rmsnorm", "norm", "gated-add",
                   "swiglu", "rope", "elementwise", "softmax")

#: SASS 信号 → 硬标准的映射（`runs/isa/*.json` 的 `patterns` 字段）。
#: 数值阈值都是「>0 即说明该维度没做到」的最低可核口径。
SASS_RULES = (
    # (pattern_key, 代号, 说明, 触发阈值)
    ("branch", "E7", "热循环里仍有条件分支（未展开/未按分支特化）", 0),
    ("lds_scalar", "E3", "LDS 读仍是 32-bit（未向量化）", 0),
    ("barrier", "E2", "同步屏障密集（流水被切碎）", 0),
)


# ------------------------------------------------------------------ 读取

#: 候选的**终态**：不会再产生新的优化机会。归一后比较（小写 + 下划线转连字符）。
TERMINAL_STATUS = (
    "refuted", "dead", "killed", "abandoned", "impl-broken", "implbroken",
    "broken", "rejected", "adopted", "done",
)


def _cand_terminal(cand) -> tuple:
    """候选是否已终结。返回 `(bool, 原因)`。**只认明确记录**，不猜。"""
    c = cand or {}
    st = str(c.get("status") or "").strip().lower().replace("_", "-")
    if st in TERMINAL_STATUS:
        return True, "status=%s" % st
    fails = c.get("fails")
    if isinstance(fails, list) and len(fails) >= FORM_EXHAUSTED_N:
        return True, "连挂 %d 次已达判死阈值" % len(fails)
    return False, ""


def level_pool(card_or_doc, level: str) -> tuple:
    """该层候选池 → `(已终结, 仍可做)`，元素 `(候选, 原因)`。

    `refuted` 段里点名否决的，即使 `candidates` 段 status 没改也算终结
    （`direction-refuted` / `impl-broken` 判死走的就是这条通道）。
    """
    doc = card_or_doc if isinstance(card_or_doc, dict) else _load_candidates(card_or_doc)
    cands = [c for c in (doc.get("candidates") or [])
             if isinstance(c, dict) and level_of(c) == level]
    refuted_ids = {str(r.get("id")) for r in (doc.get("refuted") or [])
                   if isinstance(r, dict)}
    dead, alive = [], []
    for c in cands:
        ok, why = _cand_terminal(c)
        if not ok and str(c.get("id")) in refuted_ids:
            ok, why = True, "在 refuted 段"
        (dead if ok else alive).append((c, why))
    return dead, alive


def _touched_ids(recs, level: str) -> tuple:
    """该层账本里出现过的 `(tags, directions)` —— 用来判断候选跑没跑过。"""
    tags, dirs = set(), set()
    for r in (recs or []):
        if not isinstance(r, dict):
            continue
        if str(r.get("level") or "").strip().upper() != level:
            continue
        t = str(r.get("tag") or "").strip()
        d = str(r.get("direction") or "").strip()
        if t:
            tags.add(t)
        if d:
            dirs.add(d)
    return tags, dirs


def _has_attribution(recs, level: str) -> bool:
    """该层账本里**至少有一条**记录能归属到具体候选（带 tag 或 direction）。

    没有就说明账本太老（早期记录不带 level/direction），
    此时「候选跑没跑过」无从判断 —— 不许用「归不上」当成「没跑过」。
    """
    for r in (recs or []):
        if not isinstance(r, dict):
            continue
        if str(r.get("level") or "").strip().upper() != level:
            continue
        if str(r.get("tag") or "").strip() or str(r.get("direction") or "").strip():
            return True
    return False


def level_untouched(recs, card_or_doc, level: str) -> list:
    """该层**从没被跑过**且未终结的候选（`[]` = 都碰过了，或无从判断）。"""
    if not _has_attribution(recs, level):
        return []                      # 老账本归不上 → 不阻止关闭
    doc = card_or_doc if isinstance(card_or_doc, dict) else _load_candidates(card_or_doc)
    _dead, alive = level_pool(doc, level)
    tags, dirs = _touched_ids(recs, level)
    out = []
    for c, _why in alive:
        cid = str(c.get("id") or "")
        cdir = str(c.get("direction") or "")
        if cid and cid in tags:
            continue
        if cdir and cdir in dirs:
            continue
        out.append(c)
    return out


def level_pool_exhausted(card_or_doc, level: str) -> tuple:
    """该层候选是否**全部终结**。返回 `(bool, 说明)`。

    **没有候选 != 走完** —— 没候选的层返回 False（由 required_level 跳过）。
    """
    dead, alive = level_pool(card_or_doc, level)
    if not dead and not alive:
        return False, "该层没有候选"
    if alive:
        ids = ", ".join(str(c.get("id"))[:26] for c, _ in alive[:3])
        more = "" if len(alive) <= 3 else " 等"
        return False, "还有 %d 条候选可做：%s%s" % (len(alive), ids, more)
    return True, "该层 %d 条候选全部终结（refuted / 连挂判死 / 终态）" % len(dead)


def level_spent(recs, card_or_doc, level: str) -> tuple:
    """层是否已经**没得做**（晋升的地基）。返回 `(bool, 原因)`。

    三条判据**任一**成立即算走完 —— 保留原有两条，新增「候选池耗尽」：

    | 判据 | 原/新 | 覆盖的情形 |
    |---|---|---|
    | 连续 >=2 次 `REJECTED_NO_GAIN` | 原 | 试了、测出来了、没变快 |
    | >=3 个变体且最好进展 <0.5% | 原 | 试了很多形态都不行 |
    | **候选池全部终结** | **新** | **测不出来**（库不支持/编译不过/能力缺失）|

    第三条是真实事故的补丁：attempt-7 的 P0 四条候选一条都没走 `run`，
    只留下私有脚本的判词，于是前两条永远不成立、层永远关不掉、P1-P4 排不到队。
    """
    # ⓪ **没跑过的候选阻止层关闭** —— 不管历史上有多少条 NO_GAIN。
    #    实测：P1 有 4 条候选、账本只覆盖 1 个 direction，却因为 2 条历史
    #    NO_GAIN 被判走完 → 3 条没试过的候选被静默跳过；P2 更狠，9 条全没碰过。
    untouched = level_untouched(recs, card_or_doc, level)
    if untouched:
        ids = ", ".join(str(c.get("id"))[:24] for c in untouched[:3])
        more = "" if len(untouched) <= 3 else " 等"
        return False, "还有 %d 条候选**从没跑过**：%s%s" % (
            len(untouched), ids, more)
    # ① 池全部终结
    ok, why = level_pool_exhausted(card_or_doc, level)
    if ok:
        return True, why
    # ② 都碰过了：再看账本有没有说服力
    if level_exhausted(recs, level):
        return True, "连续 %d 次 REJECTED_NO_GAIN" % nogain_streak(recs, level)
    if form_exhausted(recs, level):
        return True, "实现形态到顶（>=%d 变体且最好进展 <%.1f%%）" % (
            FORM_EXHAUSTED_N, NO_PROGRESS_PCT)
    return False, why


def pool_reasons(card) -> list:
    """给 `next` 的「为什么升不上去」提示（只在该层有候选、却零记录时产）。

    真实事故的核心不是「agent 不想晋升」，而是它**不知道自己卡在哪**：
    P0 四条候选一条没试过、账本零记录，它的判词写在 report.md 散文里，
    引擎看不见，于是永远要求 P0。
    """
    card = Path(card)
    doc = _load_candidates(card)
    recs = _load_records(card)
    out = []
    for lv in LEVEL_ORDER:
        dead, alive = level_pool(doc, lv)
        if not alive:
            continue
        n_rec = sum(1 for r in (recs or []) if isinstance(r, dict)
                    and str(r.get("level") or "").upper() == lv)
        if n_rec > 0:
            continue
        _i = LEVEL_ORDER.index(lv)
        _nxt = LEVEL_ORDER[_i + 1] if _i + 1 < len(LEVEL_ORDER) else "（无更高层）"
        _unt = level_untouched(recs, doc, lv)
        out.append(
            "%s 层 %d 条候选**从没跑过**（池内 %d 条 / 已终结 %d 条）—— "
            "跑不动就用 `loop.py impl-broken <tag> --reason ...` 或 "
            "`direction-refuted` 落账，否则这层永远关不掉，也就升不到 %s"
            % (lv, len(_unt), len(alive) + len(dead), len(dead), _nxt))
    return out


def _load_records(card) -> list:
    """读账本（卡内 runs/loop）。只做读，不做判定。"""
    card = Path(card)
    out = []
    src = card / "runs" / "loop"
    if not src.is_dir():
        return out
    for f in sorted(src.glob("*.jsonl")):
        try:
            for ln in f.read_text(encoding="utf-8", errors="replace").splitlines():
                ln = ln.strip()
                if ln.startswith("{"):
                    out.append(json.loads(ln))
        except (OSError, ValueError):
            continue
    return out


def _load_candidates(card) -> dict:
    p = Path(card) / "candidates.yaml"
    if not p.is_file():
        return {}
    try:
        import yaml
        d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        return d if isinstance(d, dict) else {"candidates": d}
    except Exception:                                        # noqa: BLE001
        return {}


def _cand_of(doc, tag) -> dict:
    for c in (doc.get("candidates") or []):
        if isinstance(c, dict) and str(c.get("id")) == str(tag):
            return c
    return {}


def _load_roofline(card) -> dict:
    p = Path(card) / "roofline.json"
    if not p.is_file():
        return {}
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def load_isa_evidence(card) -> dict:
    """读 `<卡>/runs/isa/*.json` → `{tag: {patterns: {...}, found: bool}}`。

    格式容错：不同版本写 `patterns` / `counts` / 顶层平铺都认。
    **没有证据就返回空 dict** —— 不编造 SASS 结论。
    """
    card = Path(card)
    out = {}
    d = card / "runs" / "isa"
    if not d.is_dir():
        return out
    for f in sorted(d.glob("*.json*")):
        try:
            txt = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for chunk in [txt] if txt.lstrip().startswith("{") else txt.splitlines():
            try:
                o = json.loads(chunk)
            except ValueError:
                continue
            if not isinstance(o, dict):
                continue
            tag = str(o.get("tag") or o.get("variant") or "")
            pats = o.get("patterns") or o.get("counts") or {}
            if not isinstance(pats, dict):
                pats = {k: v for k, v in o.items()
                        if isinstance(v, int) and k not in ("ts",)}
            out[tag] = {"patterns": pats,
                        "found": bool(o.get("found", True)),
                        "expect": o.get("expect") or o.get("isa_expect"),
                        "path": str(f)}
    return out


_SURFACES_CACHE = None


def _surfaces() -> list:
    global _SURFACES_CACHE
    if _SURFACES_CACHE is not None:
        return _SURFACES_CACHE
    p = (Path(__file__).resolve().parents[1] / "skills" / "op-optimize"
         / "references" / "surfaces.yaml")
    try:
        import yaml
        d = yaml.safe_load(p.read_text(encoding="utf-8")) or []
        items = d if isinstance(d, list) else (d.get("surfaces") or [])
        _SURFACES_CACHE = [s for s in items if isinstance(s, dict) and s.get("id")]
    except Exception:                                        # noqa: BLE001
        _SURFACES_CACHE = []
    return _SURFACES_CACHE


def _class_of(cand: dict) -> str:
    """候选的 class。优先显式 `class`，其次按 direction 反查 surfaces。"""
    cls = str((cand or {}).get("class") or "").strip()
    if cls:
        return cls
    d = str((cand or {}).get("direction") or "").strip()
    if not d:
        return ""
    for s in _surfaces():
        if str(s.get("id")) == d:
            return str(s.get("class") or "")
    return ""


# ------------------------------------------------------------------ 层判定

def level_of(cand) -> str:
    """候选的层。**没标返回 ""**，绝不猜（「不许用推断代替记录」）。"""
    lv = str((cand or {}).get("level") or "").strip().upper()
    return lv if lv in LEVEL_ORDER else ""


def level_rank(cand) -> int:
    lv = level_of(cand)
    return LEVEL_ORDER.index(lv) if lv else len(LEVEL_ORDER)


def nogain_streak(recs, level: str) -> int:
    """该层**最近连续**几条 REJECTED_NO_GAIN（从新到旧，遇非 NO_GAIN 停）。

    只数 `REJECTED_NO_GAIN`：`INCONCLUSIVE` 是「没测准」不是「试过没用」，
    `ACCEPTED_*` 说明该层有效。判据写窄是为了不「一层只试了 2 次没测准就被判死」。
    """
    n = 0
    for r in reversed(list(recs or [])):
        if not isinstance(r, dict):
            continue
        if str(r.get("level") or "").strip().upper() != level:
            continue                      # 别的层不影响本层连击
        if str(r.get("decision") or "") == "REJECTED_NO_GAIN":
            n += 1
            if n >= NOGAIN_STREAK:
                return n
        else:
            break
    return n


def level_exhausted(recs, level: str) -> bool:
    return nogain_streak(recs, level) >= NOGAIN_STREAK


def form_exhausted(recs, level: str) -> bool:
    """同层已试 ≥FORM_EXHAUSTED_N 个不同变体、且最好进展 < NO_PROGRESS_PCT。"""
    tags, best = set(), None
    for r in (recs or []):
        if not isinstance(r, dict):
            continue
        if str(r.get("level") or "").strip().upper() != level:
            continue
        t = str(r.get("tag") or "")
        if t:
            tags.add(t)
        d = r.get("delta_pct")
        if isinstance(d, (int, float)):
            best = d if best is None else min(best, d)
    if len(tags) < FORM_EXHAUSTED_N:
        return False
    return best is None or best > -NO_PROGRESS_PCT


def _tried_classes(recs, doc, level: str) -> set:
    out = set()
    for r in (recs or []):
        if str(r.get("level") or "").strip().upper() != level:
            continue
        c = _cand_of(doc, r.get("tag"))
        cls = _class_of(c)
        if cls:
            out.add(cls)
    return out


# ------------------------------------------------------------------ 硬标准

def sass_reasons(card) -> list:
    """从 `runs/isa/` 的 SASS 信号产出的硬标准（E2/E3/E7）。

    **没有证据就不产结论** —— 不编造 SASS 判定。
    """
    recs = _load_records(card)
    doc = _load_candidates(card)
    ev = load_isa_evidence(card)
    out = []
    for tag, info in ev.items():
        pats = info.get("patterns") or {}
        lv = str((_cand_of(doc, tag) or {}).get("level") or "").strip().upper()
        for key, code, desc, thr in SASS_RULES:
            v = pats.get(key)
            if not isinstance(v, int) or v <= thr:
                continue
            out.append("%s %s：%s 的 SASS 里 %s=%d（%s）"
                       % (code, {"E2": "流水线设计问题",
                                 "E3": "无法精细化排布",
                                 "E7": "分支未优选"}[code],
                          tag, key, v, desc))
    return out


def attribution_reasons(card) -> list:
    """E6 归因不成立：roofline 的 PMC limiter 与已试候选 class 不匹配。

    只在**两边都有数据**时判（不猜）。
    """
    card = Path(card)
    roof = _load_roofline(card)
    pmc = roof.get("pmc_crosscheck") or {}
    limiter = str(pmc.get("likely_limiter") or "").strip().lower()
    if not limiter:
        return []
    # limiter 关键词 → 允许的 class（Triton 可达性映射的反向）
    LIMITER_CLASS = {
        "vgpr": {"residency", "isa-policy"},
        "lds": {"residency", "layout"},
        "memory": {"memory-path", "layout"},
        "hbm": {"memory-path", "layout"},
        "mma": {"pipeline", "tier"},
        "valu": {"isa-policy", "pipeline"},
        "branch": {"isa-policy", "pipeline"},
        "barrier": {"pipeline"},
    }
    allow = set()
    for k, v in LIMITER_CLASS.items():
        if k in limiter:
            allow |= v
    if not allow:
        return []
    recs = _load_records(card)
    doc = _load_candidates(card)
    tried = set()
    for lv in LEVEL_ORDER:
        tried |= _tried_classes(recs, doc, lv)
    if not tried:
        return []
    if tried & allow:
        return []
    return ["E6 归因不成立：PMC 判 limiter=%s（该攻 %s），但已试候选都是 %s —— 攻错方向"
            % (limiter, "/".join(sorted(allow)), "/".join(sorted(tried)))]


def sass_unverified_reasons(card) -> list:
    """E5 SASS 未验证：候选声明了 `isa_expect`，但没有对应的 `runs/isa/` 证据。"""
    card = Path(card)
    doc = _load_candidates(card)
    ev = load_isa_evidence(card)
    out = []
    # 只对**跑过**的候选要求证据：没实现的候选没有二进制可反汇编，
    # 对它喊「SASS 未验证」是无效指控（第一版就这么错的）。
    measured = {str(r.get("tag")) for r in _load_records(card)}
    for c in (doc.get("candidates") or []):
        if not isinstance(c, dict):
            continue
        cid = str(c.get("id") or "")
        exp = c.get("isa_expect")
        if not exp:
            continue
        if not (cid in measured or str(c.get("variant") or "") in measured):
            continue                      # 还没跑过 → 不要求 SASS
        if cid in ev or str(c.get("variant") or "") in ev:
            continue
        out.append("E5 SASS 未验证：候选 %s 声称 isa_expect=%r，但 runs/isa/ 没有证据"
                   "（声称的指令必须被反汇编证实）"
                   % (str(c.get("id")), str(exp)[:40]))
    return out


def escalation_reasons(card) -> list:
    """**命中的晋升硬标准**清单（空 = 不需要强制晋升）。"""
    card = Path(card)
    recs = _load_records(card)
    doc = _load_candidates(card)
    out = []
    for lv in LEVEL_ORDER:
        if not any(str(r.get("level") or "").strip().upper() == lv for r in recs):
            continue
        if level_exhausted(recs, lv):
            out.append("E1 同层无进展：%s 连续 %d 次 REJECTED_NO_GAIN"
                       % (lv, nogain_streak(recs, lv)))
            clss = _tried_classes(recs, doc, lv)
            if "pipeline" in clss:
                out.append("E2 流水线设计问题：%s 试过 pipeline 类且无进展"
                           "（Triton 控制不了 barrier/流水深度）" % lv)
            if clss & {"layout", "residency", "isa-policy"}:
                out.append("E3 无法精细化排布：%s 试过 %s 类且无进展"
                           "（Triton 控制不了 LDS/寄存器/指令选择）"
                           % (lv, "/".join(sorted(clss & {"layout", "residency",
                                                          "isa-policy"}))))
        if form_exhausted(recs, lv):
            out.append("E4 实现形态到顶：%s 已试 ≥%d 个变体，最好进展 <%.1f%%"
                       % (lv, FORM_EXHAUSTED_N, NO_PROGRESS_PCT))
    out += sass_reasons(card)
    out += attribution_reasons(card)
    out += sass_unverified_reasons(card)
    # 「为什么升不上去」：该层有候选却一条没跑过 —— 不落账就永远关不掉
    try:
        out += pool_reasons(card)
    except Exception:                                    # noqa: BLE001
        pass
    return out


def _lowest_unfinished_level(card) -> str:
    """最低的、有候选且未走完的层（`""` = 没有）。跳级门用它。"""
    card = Path(card)
    recs = _load_records(card)
    doc = _load_candidates(card)
    lv_c = sorted({level_of(c) for c in (doc.get("candidates") or [])
                   if isinstance(c, dict) and level_of(c)}, key=LEVEL_ORDER.index)
    for lv in lv_c:
        if not level_spent(recs, doc, lv)[0]:
            return lv
    return ""


def required_level(card, cands=None) -> str:
    """**最低可做层** = 第一个「有候选 且 尚未走完」的层。

    ## 语义（不要写成「最高走完层的下一层」—— 实测会错）

    | 场景 | 返回 | 含义 |
    |---|---|---|
    | P0 有候选、未走完 | `""` | 不强制；正常做 P0 |
    | P0 走完、P1 有候选 | `"P1"` | P0 候选被强制门拒，必须上 P1 |
    | P0/P1 走完、P2 未走完 | `"P2"` | 更低层全拒 |
    | 所有有候选的层都走完 | 最高层+1（无则 `""`）| 该造新层候选 / 换语言 |

    ## 第一版踩的坑（真实卡）

    `op-moe-layer-l1` 有 212 条历史记录（含旧 P2 的两连 NO_GAIN）。
    第一版只扫「有记录的层」→ 看到 P2 走完就返回 P3，
    **把从未试过的 P0/P1 静默跳过** —— 正是「不能一直停在 P0」要防的反面。
    现在从 P0 往上找，没候选的层跳过、没走完的层立即停下。
    """
    card = Path(card)
    recs = _load_records(card)
    doc = _load_candidates(card) if cands is None else (
        cands if isinstance(cands, dict) else {"candidates": cands})
    lv_cands = [level_of(c) for c in (doc.get("candidates") or [])
                if isinstance(c, dict) and level_of(c)]
    if not lv_cands:
        return ""
    with_c = sorted(set(lv_cands), key=LEVEL_ORDER.index)
    for lv in with_c:
        if not level_spent(recs, doc, lv)[0]:
            return lv        # 这一层还没走完 → 从它起（更低已走完的会被门拒）
    # 全走完：要求最高层的下一层（没有就空 —— 由换语言/换形态接管）
    i = LEVEL_ORDER.index(with_c[-1])
    return LEVEL_ORDER[i + 1] if i + 1 < len(LEVEL_ORDER) else ""


def _is_elementwise(card) -> bool:
    """普通逐元素算子（Triton 完全够用，换语言没有结构性收益）。"""
    name = Path(card).name.lower()
    return any(op in name for op in ELEMENTWISE_OPS)


def _op_blob(card) -> str:
    """卡名 + `candidates.yaml::op` 的小写拼接（算子类别判据的唯一来源）。"""
    card = Path(card)
    op = ""
    try:
        op = str(_load_candidates(card).get("op") or "").lower()
    except Exception:                                        # noqa: BLE001
        op = ""
    return (card.name.lower() + " " + op).strip()


def _match_tokens(blob: str, tokens) -> str:
    """在 blob 里找 token。短 token（≤4 字符）按**词边界**匹配。"""
    import re as _re
    for tok in tokens:
        if len(tok) <= 4:
            if _re.search(r"(?<![a-z])%s(?![a-z])" % _re.escape(tok), blob):
                return tok
        elif tok in blob:
            return tok
    return ""


def is_pure_high_perf_op(card) -> tuple:
    """是不是**纯**高性能算子（GEMM/attention/MMA 类）→ 语言最低档强制 hip。"""
    blob = _op_blob(card)
    tok = _match_tokens(blob, PURE_HIGH_PERF_TOKENS)
    if tok:
        return True, tok
    roof = _load_roofline(card)
    if str(roof.get("bound") or "").lower() == "compute":
        return True, "bound=compute"
    return False, ""


def contains_gemm(card) -> tuple:
    """是不是**含 GEMM 的复合算子**（MoE / grouped / expert / gating / MLA 类）。

    这类算子的卡点常在 grouped GEMM 的流水线上（launch / tile / 驻留 / combine
    融合），Triton/tilelang 表达力同样到不了顶 → **允许直接上 hip**。

    返回 `(bool, token)`。
    """
    blob = _op_blob(card)
    tok = _match_tokens(blob, GEMM_COMPOSITE_TOKENS)
    return (True, tok) if tok else (False, "")


def is_high_perf_op(card) -> tuple:
    """兼容入口：纯高性能 **或** 含 GEMM 的复合算子都算（供旧调用方用）。"""
    ok, tok = is_pure_high_perf_op(card)
    if ok:
        return True, tok
    return contains_gemm(card)


_LANG_PROBE_CACHE: dict = {}


def probe_language(lang: str) -> tuple:
    """探测某语言档在**当前进程环境下**是否可用。返回 `(ok, reason)`。

    为什么要这个：门禁要求 agent 换到某档，如果那档在本机物理不可用
    （缺库 / 无权限 / 没装），门禁就变成死阻塞。实测：真臂被要求
    `language >= tilelang`，而 `tilelang` 目录不可读 → 直接卡死。

    探测是**只读**的（import / which），结果缓存（同一进程内不变）。
    """
    import shutil as _sh
    lang = normalize_language(lang)
    if lang in _LANG_PROBE_CACHE:
        return _LANG_PROBE_CACHE[lang]

    ok, why = False, ""
    try:
        if lang == "triton":
            import triton                                   # noqa: F401
            ok, why = True, "triton 可导入"
        elif lang == "tilelang":
            import tilelang                                 # noqa: F401
            ok, why = True, "tilelang 可导入"
        elif lang == "hip":
            hipcc = _sh.which("hipcc") or (
                "/opt/dtk/bin/hipcc" if Path("/opt/dtk/bin/hipcc").exists() else "")
            ok, why = (bool(hipcc), "hipcc: %s" % (hipcc or "未找到"))
        elif lang == "asm":
            ok, why = probe_language("hip")     # 汇编走 hipcc 的 .s 输入
            why = "asm 依赖 " + why
        else:
            ok, why = True, "未知档按可用处理"   # triton 默认
    except Exception as e:                                  # noqa: BLE001
        ok, why = False, "%s: %s" % (type(e).__name__, str(e)[:120])
    _LANG_PROBE_CACHE[lang] = (ok, why)
    return ok, why


def available_languages() -> dict:
    """各档可用性 {lang: (ok, reason)}。"""
    return {l: probe_language(l) for l in LANG_ORDER}


def _step_up_available(lang: str) -> tuple:
    """从 lang 起往上找**第一个可用**的档。返回 `(lang, note)`。

    都不可用 → 返回 `("triton", note)`（triton 是底线，理论必装）。
    """
    i = LANG_ORDER.index(normalize_language(lang))
    skipped = []
    for j in range(i, len(LANG_ORDER)):
        cand = LANG_ORDER[j]
        ok, why = probe_language(cand)
        if ok:
            note = ("；已跳过不可用档：%s" % ", ".join(skipped)) if skipped else ""
            return cand, note
        skipped.append("%s(%s)" % (cand, why))
    return "triton", "；所有更高档都不可用：%s" % ", ".join(skipped)


def asm_needed(card) -> tuple:
    """**是否真的需要手写汇编**。返回 `(needed, reason)`。

    「必要」= 编译器被证明做不到，且已经在 ISA 层：
      ① E5：候选声称 `isa_expect`，但 SASS 里没有该指令（编译器没产出）
      ② E7：SASS 热循环里仍有 `s_cbranch`（分支未特化）

    且当前最低可做层已到 **P3**（ISA 层）—— 早于此谈汇编是过早优化。

    **E2/E3 不触发 asm**：barrier/流水、LDS/寄存器在 HIP 里用
    `__builtin_amdgcn_*` / inline asm / 手排流水就能控制，不需要整段汇编。
    """
    card = Path(card)
    reasons = escalation_reasons(card)
    hit = [r for r in reasons if r.startswith(("E5", "E7"))]
    if not hit:
        return False, ""
    lv = _lowest_unfinished_level(card) or required_level(card)
    if not lv or LEVEL_ORDER.index(lv) < LEVEL_ORDER.index("P3"):
        return False, ""
    return True, ("%s ⇒ 编译器在 ISA 层做不到（HIP 已到顶），才考虑手写汇编"
                  % hit[0])


def required_language(card, level: str = "") -> tuple:
    """对外入口：先算**理想档位**，再按本机可用性校正。

    分两层是刻意的：`_required_language_ideal()` 只表达「方法论上该到哪档」，
    这里负责「本机实际能不能到」—— 两者分开，才不会被环境问题掩盖方法判断。
    """
    lang, why = _required_language_ideal(card, level)
    real, note = _step_up_available(lang)
    if real != lang:
        return real, why + note
    if not probe_language(real)[0]:
        return "triton", why + "；该档不可用：%s" % probe_language(real)[1]
    return lang, why


def _required_language_ideal(card, level: str = "") -> tuple:
    """强制晋升后的**最低实现语言**。返回 `(lang, reason)`。

    判据顺序（**顺序错了会误伤**）：
      ① **逐元素算子先豁免** —— 业主明确：普通 elementwise 不必换语言，
         换语言对逐元素没有结构性收益，该换方向/算法。
      ② E2/E3/E7 命中 → hip（Triton 结构性天花板）
      ③ 该层已试 class 映射到 hip → hip
      ④ 全层走完 → 非逐元素强制 hip
    """
    card = Path(card)
    # ① 逐元素豁免（必须在硬标准之前 —— 否则 elementwise 会被误判要换 HIP）
    if _is_elementwise(card):
        return ("triton",
                "普通逐元素算子：Triton 完全够用，换语言没有结构性收益 —— "
                "该换方向/算法（或换 precision 路径），不是换语言")
    # ② 汇编「必要」判定（E5/E7 + 已在 ISA 层）—— 最高优先
    _need_asm, _asm_why = asm_needed(card)
    if _need_asm:
        return "asm", _asm_why

    # ③ **纯高性能算子：最低档直接 hip**
    #    业主：「个别场景可以直接 hip，比如说 gemm 等高性能的场景，
    #    必须榨干硬件利用率」。GEMM 的天花板在 DSL 表达力之外。
    _hp, _hp_tok = is_pure_high_perf_op(card)
    if _hp:
        return "hip", ("高性能算子（%s）：必须榨干硬件利用率 —— "
                       "语言最低档直接是 hip，不必先走 triton/tilelang"
                       % _hp_tok)

    # ③b **含 GEMM 的复合算子**（MoE 等）：允许/推荐直接 hip
    #     业主：「MoE 里面有 gemm 也可以试试 hip 或者 marlin 布局等……
    #     包含 gemm 相关的流水线可能是卡点，这些就可以试试 hip」。
    _cg, _cg_tok = contains_gemm(card)
    if _cg:
        _rev = [r for r in escalation_reasons(card)
                if r.startswith(("E2", "E3"))]
        _gemmish = any(c in ("pipeline", "layout", "tier", "precision")
                       for c in (sorted(_tried_classes(_load_records(card),
                                                       _load_candidates(card),
                                                       level or "")) or []))
        if _rev or _gemmish:
            return "hip", ("含 GEMM 的复合算子（%s）：GEMM 相关流水线是卡点"
                           "（%s）—— 可直接上 HIP；量化/权重布局卡点可配 marlin 布局"
                           % (_cg_tok, (_rev[0] if _rev else "已试 GEMM 相关 class")))

    recs = _load_records(card)
    doc = _load_candidates(card)
    lv = level or required_level(card)
    clss = _tried_classes(recs, doc, lv) if lv else set()

    # ④ 结构性天花板 → 给出**该类的最低档**（floor）。
    #    **不要求串行**：agent 可以直接上更高档，gate 只拒「档位不够」。
    reasons = escalation_reasons(card)
    _hard = [r for r in reasons if r.startswith(("E2", "E3", "E7"))]
    if _hard:
        _min = "triton"
        for cls in (sorted(clss) or ["pipeline"]):
            ml = CLASS_MIN_LANG.get(cls, "triton")
            if LANG_ORDER.index(ml) > LANG_ORDER.index(_min):
                _min = ml
        return _min, ("%s ⇒ Triton 有结构性天花板；这一类的最低语言档是 %s"
                      "（**可以直接上更高档，不要求逐级**）" % (_hard[0], _min))

    for cls in sorted(clss):
        ml = CLASS_MIN_LANG.get(cls)
        if ml and LANG_ORDER.index(ml) > LANG_ORDER.index("triton"):
            return ml, ("%s 层的已试候选属于 class=%s —— Triton 控制不了该维度，"
                        "最低要 %s（可直接上更高档）" % (lv or "当前", cls, ml))

    # 所有有候选的层都走完 → 调参到头，必须换实现形态（语言是其中一种）
    doc2 = _load_candidates(card)
    lv_c = [level_of(c) for c in (doc2.get("candidates") or [])
            if isinstance(c, dict) and level_of(c)]
    if lv_c and all(level_spent(recs, _load_candidates(card), l)[0]
                    for l in set(lv_c)):
        return ("hip",
                "所有有候选的层都已走完（E1/E4）—— 调参与换库到头，"
                "必须换实现形态：HIP/CUDA 原生实现")

    return "triton", "未命中换语言硬标准"


def normalize_language(lang: str) -> str:
    """把语言名归一：`cuda`/`rocm`/`hipcc` → `hip`；未知 → `triton`（默认）。"""
    v = str(lang or "").strip().lower()
    v = LANG_ALIAS.get(v, v)
    return v if v in LANG_ORDER else "triton"


def lang_rank(lang: str) -> int:
    """语言档位。**HIP 之后不再有更高档**（终点语言）。"""
    return LANG_ORDER.index(normalize_language(lang))


# ------------------------------------------------------------------ 强制门

def gate_problems(card, tag: str) -> list:
    """`run` 的强制晋升门：返回问题清单（空 = 放行）。

    · 候选层 < `required_level` → 拒（已判走完的层不许再跑）
    · 候选语言 < `required_language` → 拒（该换语言了）
    """
    card = Path(card)
    doc = _load_candidates(card)
    cand = _cand_of(doc, tag)
    if not cand:
        return []                      # 不在队列 → 由既有的「不在队列」门处理
    probs = []
    req = required_level(card)
    lv = level_of(cand)
    if req and lv and LEVEL_ORDER.index(lv) < LEVEL_ORDER.index(req):
        reasons = [r for r in escalation_reasons(card) if r.startswith(("E1", "E4"))]
        probs.append(
            "【P 轴】强制晋升：候选 %s 是 %s，但已判必须从 %s 起做（%s）。"
            "已走完的层不许再跑 —— 换层或换实现形态，不是再调一遍参数"
            % (tag, lv, req, "；".join(reasons[:2])))
    # ★ 跳级门（2026-12-04）：不许跳过「未走完的低层」直接做高层。
    #
    # 真臂实测：P0 换库候选一条没试，Claude 直接在 P2 调参收工 ——
    # 层晋升门只拦「走完了还回头」，拦不住「跳过没走完的层」。
    # 逃生口：候选显式写 `skip_level_reason`（理由要可核，不是散文）。
    _low = _lowest_unfinished_level(card)
    if _low and lv and LEVEL_ORDER.index(lv) > LEVEL_ORDER.index(_low):
        _why = str(cand.get("skip_level_reason") or "").strip()
        _ev = str(cand.get("skip_level_evidence") or "").strip()
        if not _why:
            probs.append(
                "【P 轴·跳级】未授权：最低未走完层是 %s，候选 %s 是 %s —— "
                "先做 %s（低层更便宜且未被证伪），或写 `skip_level_reason` + "
                "`skip_level_evidence` 证明 %s 不可行"
                % (_low, tag, lv, _low, _low))
        elif not _ev:
            # ★ 2026-12-04 真臂加固：光有理由不够，必须有**卡内持久证据**。
            # 实测 agent 把复现脚本写到 /tmp（会被清掉），理由硬但证据会消失。
            probs.append(
                "【P 轴·跳级】证据缺失：候选 %s 写了 skip_level_reason 但没写 "
                "`skip_level_evidence` —— 证据必须落在卡内（相对路径，如 "
                "`runs/p0-attempt/aiter.md` 或 `runs/loop/20261204.jsonl`），"
                "不许写 /tmp（会被清理，下次没人能复核）"
                % tag)
        elif not (Path(str(card)) / _ev).exists():
            probs.append(
                "【P 轴·跳级】证据不存在：候选 %s 的 skip_level_evidence=%r 在卡里找不到 —— "
                "先把 %s 的失败现场落到这个路径（日志/源码/账本摘录都行），再跑"
                % (tag, _ev, _low))

    lang, why = required_language(card, req or lv)
    cur = normalize_language(cand.get("language"))
    if lang_rank(lang) > lang_rank(cur):
        probs.append(
            "【语言轴】强制换语言：候选 %s 的语言是 %r，最低要求 %r（%s）。"
            "在候选里声明 `language: %s`（或更高档 %s）并交付对应实现 —— "
            "**可以直接跳档，不要求逐级**"
            % (tag, cur or "triton(默认)", lang, why, lang,
               "/".join(LANG_ORDER[LANG_ORDER.index(lang) + 1:]) or lang))
    return probs


def escalation_report(card) -> dict:
    """给 nextstep / 报告用的完整晋升状态（**含物理触顶**）。"""
    card = Path(card)
    req = required_level(card)
    lang, why = required_language(card, req)
    rep = {
        "required_level": req,
        "required_language": lang,
        "language_reason": why,
        "reasons": escalation_reasons(card),
        "physical_ceiling": {"blocked": False, "reason": ""},
    }
    # 物理触顶（传统手段的止损铁律）：触顶后不该再晋级
    try:
        import importlib.util as _ilu
        _p = Path(__file__).resolve().parent / "opt_matrix.py"
        _sp = _ilu.spec_from_file_location("_opt_matrix_for_esc", str(_p))
        _om = _ilu.module_from_spec(_sp)
        _sp.loader.exec_module(_om)
        _b, _w = _om.ceiling_blocks_escalation(card)
        rep["physical_ceiling"] = {"blocked": bool(_b), "reason": _w}
        if _b:
            # 触顶：不该再要求换语言/晋级（再往上也是白费）
            rep["required_level"] = ""
            rep["required_language"] = "triton"
            rep["language_reason"] = "物理触顶，不再要求换语言"
    except Exception:                                        # noqa: BLE001
        pass
    return rep
