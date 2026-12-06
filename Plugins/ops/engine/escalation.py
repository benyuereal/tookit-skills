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
#      目录：`auto-iteration/references/p4-algorithmic.yaml`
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
import os
import sys
from pathlib import Path

#: C 类静默吞错的 fail-closed 开关（P2-C，2026-12-06）。默认关 = 旧行为；
#: `OPS_FAILCLOSED=1/true/yes/on` 时把「静默吞错」变成 stderr 显式告警（必要时拒/记问题）。
FAILCLOSED_ENV = "OPS_FAILCLOSED"


def _purpose_policy():
    """P4-B：purpose 豁免判据（engine/purpose_policy.py，唯一实现）。

    本模块不 import engine 兄弟模块（它是被 loop/plan 按路径加载的底层），
    所以就地按路径加载一次并缓存。缺失返回 None（单文件部署场景）。
    """
    global _PURPOSE_POLICY_MOD
    try:
        if _PURPOSE_POLICY_MOD is not None:
            return _PURPOSE_POLICY_MOD
        import importlib.util as _ilu
        _p = Path(__file__).resolve().parent / "purpose_policy.py"
        if not _p.is_file():
            return None
        _spec = _ilu.spec_from_file_location("_ops_engine_purpose_policy", str(_p))
        _m = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_m)
        _PURPOSE_POLICY_MOD = _m
        return _m
    except Exception:                                    # noqa: BLE001
        return None


#: `_purpose_policy()` 的进程级缓存（escalation 每次 gate 都会被调，不能重复 exec）
_PURPOSE_POLICY_MOD = None


def deadlock_mod():
    """FIX16：死锁出口（三段/诊断/重开）的**唯一实现**（engine/deadlock.py）。

    本模块是「拒绝文案」的产出方，出口判据不能在这里再写一份
    `if all(d.exhausted)` —— 那份判据要同时给 next/status/CLI 用，
    两处实现必然漂移（attempt-68 的死锁就是「规则没有出口」而不是「门错了」）。
    """
    global _DEADLOCK_MOD
    if _DEADLOCK_MOD is not None:
        return _DEADLOCK_MOD
    try:
        import sys as _sys
        from _loader import load_module
        _DEADLOCK_MOD = load_module(
            "_ops_engine_deadlock", Path(__file__).resolve().parent / "deadlock.py")
        return _DEADLOCK_MOD
    except Exception:                                    # noqa: BLE001
        # 单文件部署（无 engine/ 兄弟）时返回一个哑对象：出口判据缺失时
        # **保持旧文案**（行为不退化），但不在没有实现的情况下假装有出口。
        return None


#: `deadlock_mod()` 的进程级缓存（每次 gate 都会调，不能重复 exec）
_DEADLOCK_MOD = None

#: 最近一次 `gate_problems` 算出的语言轴出口（card → dict）。
#:
#: ## 为什么要缓存这一份
#:
#: `run` 拒绝时算一次、`next`/`status` 要展示同一个出口。两处各算一遍必然
#: 漂移（exact-68 的死锁就是「next 说 A、run 说 B」）。这里只存**最后一轮**
#: 的结果（不按卡无限增长），键是 `str(card.resolve())`。
#:
#: 读侧：`language_exit_for(card)` —— 没有缓存就现场算一次（纯读，幂等）。
_LANGUAGE_EXIT_CACHE: dict = {}


def _remember_language_exit(card, exit_info) -> None:
    try:
        _LANGUAGE_EXIT_CACHE[str(Path(str(card)).resolve())] = dict(exit_info or {})
    except Exception:                                    # noqa: BLE001
        pass


def language_exit_for(card) -> dict:
    """`gate.language` 的**结构化出口**（缓冲命中就复用，否则现场算）。

    这是 run / next / status 三处**同一个**出口的取数入口 —— 调用方不要再
    自己判断 `hip_exhausted` / `untried_segments`（那些判据在 deadlock.py）。
    """
    _dl = deadlock_mod()
    if _dl is None:
        return {}
    try:
        key = str(Path(str(card)).resolve())
    except Exception:                                    # noqa: BLE001
        key = str(card)
    hit = _LANGUAGE_EXIT_CACHE.get(key)
    if isinstance(hit, dict) and hit.get("branch"):
        return dict(hit)
    try:
        out = _dl.language_exit(card, "")
    except Exception as e:                               # noqa: BLE001
        _failclosed_warn("escalation.language_exit_for",
                         "deadlock.language_exit 失败（%s: %s）" % (type(e).__name__, e))
        return {}
    if out:
        _remember_language_exit(card, out)
    return dict(out or {})


def _failclosed_warn(where: str, why: str) -> bool:
    """开关开 → stderr 显式告警并返回 True；默认关 → 静默返回 False（旧行为）。

    这里只做可见性：escalation 的输出直接喂晋升/判停判据，改返回值会动判停
    语义（P2-C 明确禁止）—— 所以 C 类 #7/#8 只告警、不改判据。
    """
    if str(os.environ.get(FAILCLOSED_ENV) or "").strip().lower() not in (
            "1", "true", "yes", "on"):
        return False
    print("[FAILCLOSED] %s: %s" % (where, why), file=sys.stderr)
    return True

#: 优化层级（低层先做）。与 nextstep / loop 共用，**单点定义**。
LEVEL_ORDER = ("P0", "P1", "P2", "P3", "P4")

# ══════════════════════════════════════════════════════════════════
# **瓶颈 → 层** 的路由表（2026-12-05，业主口径）
#
#   业主：「从 P0 到 P4 并不一定是线性的……可以根据一些指标去判断转发到
#         哪个层次」。
#
# 所以 P 层**不按 0→4 顺序遍历**，而是由卡片的瓶颈判据（`roofline.bound` /
# `roofline.binding` / 已测 achieved vs 目标 / `bandwidth_utilization` /
# `compute_utilization`）决定先转去哪一层。本表是「**瓶颈相邻性**」的单点定义：
#
#   · memory  —— 带宽到顶：只有「少搬字节 / 抬驻留」有意义
#                → P1（layout / memory-path）→ P2（residency）→ P3/P4 → P0
#   · compute —— 算力到顶：指令选择或换算法才有意义
#                → P3（ISA）→ P4（换算法）→ P2/P1 → P0
#   · mixed   —— 两个地板都没顶到，挡路的是第三样东西（占用率 / 依赖链 /
#                固定开销）⇒ `bound-to-class.yaml` 的 first_try 是
#                occupancy / prefetch-depth / grid-tail（**全在 P2**）
#                → P2 → P1 → P3/P4 → P0
#   · library —— 库能力不足（换库才是出路）→ P0 → 之后按方法层线性
#
# **P0 不在 `surfaces.yaml` 里**（surfaces 只有 P1×4 / P2×9 / P3×3 / P4×1），
# 所以任何「用 surfaces 过滤 class」的实现都会把 P0 全灭。P0 是**兜底层**：
#   · 每条序列的最后一级都是 P0；
#   · P0 候选池非空时，其它层候选池全空/全终结，P0 仍必须可选（换库）。
# 「不被永久排除」= 结构上不排除；不是「无视瓶颈永远先做 P0」。
#
# **回退链**（返回值 `fallback`）：首选层候选池空/走完 → 按本表**相邻性**取
# 下一个（**不是按层号**：compute 的回退顺序是 P3→P4→P2→P1→P0）→ 最后兜底 P0。
ROUTE_ORDERS = {
    "memory": ("P1", "P2", "P3", "P4", "P0"),
    "compute": ("P3", "P4", "P2", "P1", "P0"),
    "mixed": ("P2", "P1", "P3", "P4", "P0"),
    "library": ("P0", "P1", "P2", "P3", "P4"),
}

#: 回退链每层的一句话（自解释：为什么这是「相邻层」而不是「上一层」）。
ROUTE_ADJACENCY = {
    "memory": "内存带宽瓶颈的相邻层：先少搬字节/抬驻留，指令与算法不改字节量",
    "compute": "算力瓶颈的相邻层：先榨指令/矩阵单元，再换算法降计算量",
    "mixed": "混合瓶颈（第三样东西挡路）的相邻层：先抬占用率/流水，再省流量/指令",
    "library": "库能力不足：先换库，再依次回到方法层",
    "unknown": "线性回退（无瓶颈信号，按层号向上）",
}

#: roofline 里表示「库/实现不可用」的 token（**正向**信号，不靠「没有 bound」推断）。
#: 只认机器可读字段：`binding` / `impl_status` / `library_status` / `capability`。
LIBRARY_GAP_TOKENS = (
    "unsupported", "not-implemented", "impl-broken", "no-kernel",
    "missing-kernel", "library-missing", "no-library", "library-gap",
)

#: 物理触顶的阈值/判据**不在这里定义** —— 单点在 `opt_matrix`
#: （`bw_ceiling_for_m` / `at_physical_ceiling` / `ceiling_blocks_escalation`），
#: 本模块只消费它，不另立第二套阈值。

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
        # ★ 2026-12-05：P0 换库**不按 direction 去重** —— 不同库是不同机会
        #   （aiter 失败不代表 lightop 失败）。按 direction 去重会让「同方向试过一个库」
        #   把其余换库候选全判成 touched → P0 层永久关闭（真卡实测）。
        if str(level).upper() != "P0" and cdir and cdir in dirs:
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


#: candidates.yaml 的解析缓存（FIX15，2026-12-06）。
#:
#: 实测：`loop.py next` 一次运行里 `yaml.safe_load(candidates.yaml)` 被调用
#: **187 次**（13.9s / 32.2s = 43%），其中 86 次来自本模块 —— 而文件**没变**。
#: 这张卡的 candidates.yaml 是 34 KB，每次解析 ~0.16s，纯属重复劳动。
#:
#: 失效条件与 `card.py::load_candidates` 同源（**(mtime_ns, size)**）：
#: 卡片是活文档，agent/人在循环中途改它是正常操作；只按路径缓存会让
#: 「改了没生效」变成最难查的一类 bug。
_CANDIDATES_CACHE: dict = {}


def _yaml_stamp(p: Path):
    try:
        st = p.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def _load_candidates(card) -> dict:
    p = Path(card) / "candidates.yaml"
    stamp = _yaml_stamp(p)
    if stamp is None:
        return {}
    try:
        ckey = str(p.resolve())
    except OSError:
        ckey = str(p)
    hit = _CANDIDATES_CACHE.get(ckey)
    if hit is not None and hit[0] == stamp:
        return hit[1]
    try:
        import yaml
        d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        out = d if isinstance(d, dict) else {"candidates": d}
    except Exception:                                        # noqa: BLE001
        out = {}
    _CANDIDATES_CACHE[ckey] = (stamp, out)
    return out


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
    p = (Path(__file__).resolve().parents[1] / "skills" / "auto-iteration"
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


# ------------------------------------------------------------------ 瓶颈判据

_OPT_MATRIX_CACHE = None
_OPT_MATRIX_TRIED = False


def _opt_matrix():
    """懒加载 `opt_matrix`（物理天花板 / 利用率的**单点定义**）。

    原来 `escalation_report` 内联了一份 importlib；路由要复用同一套阈值，
    改成模块级单次加载（失败返回 None，保持原有容错语义）。
    """
    global _OPT_MATRIX_CACHE, _OPT_MATRIX_TRIED
    if _OPT_MATRIX_TRIED:
        return _OPT_MATRIX_CACHE
    _OPT_MATRIX_TRIED = True
    try:
        import importlib.util as _ilu
        _p = Path(__file__).resolve().parent / "opt_matrix.py"
        _sp = _ilu.spec_from_file_location("_opt_matrix_for_esc", str(_p))
        _om = _ilu.module_from_spec(_sp)
        _sp.loader.exec_module(_om)
        _OPT_MATRIX_CACHE = _om
    except Exception:                                    # noqa: BLE001
        _OPT_MATRIX_CACHE = None
    return _OPT_MATRIX_CACHE


_PERF_TARGETS_CACHE = None
_PERF_TARGETS_TRIED = False


def _perf_targets():
    """懒加载 `perf_targets`（冻结口径 `roofline_view` 的唯一入口，ADR-001）。

    和 `_opt_matrix` 一样模块级单次加载、失败返回 None（保持容错语义）。
    """
    global _PERF_TARGETS_CACHE, _PERF_TARGETS_TRIED
    if _PERF_TARGETS_TRIED:
        return _PERF_TARGETS_CACHE
    _PERF_TARGETS_TRIED = True
    try:
        import importlib.util as _ilu
        _p = Path(__file__).resolve().parent / "perf_targets.py"
        _sp = _ilu.spec_from_file_location("_perf_targets_for_esc", str(_p))
        _pt = _ilu.module_from_spec(_sp)
        _sp.loader.exec_module(_pt)
        _PERF_TARGETS_CACHE = _pt
    except Exception:                                    # noqa: BLE001
        _PERF_TARGETS_CACHE = None
    return _PERF_TARGETS_CACHE


def _perf_view(roof: dict, card=None):
    """`roofline_view(card, roof=roof)`；无卡/模块不可用/抛错 → None。"""
    if card is None:
        return None
    pt = _perf_targets()
    if pt is None:
        return None
    try:
        return pt.roofline_view(Path(card), roof=roof)
    except Exception:                                    # noqa: BLE001
        return None


_BOUND_TO_CLASS_CACHE = None


def _bound_to_class() -> dict:
    """读 `bound-to-class.yaml`（bound→class、class→direction 的单一真源）。"""
    global _BOUND_TO_CLASS_CACHE
    if _BOUND_TO_CLASS_CACHE is not None:
        return _BOUND_TO_CLASS_CACHE
    p = (Path(__file__).resolve().parents[1] / "skills" / "auto-iteration"
         / "references" / "bound-to-class.yaml")
    try:
        import yaml
        d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        _BOUND_TO_CLASS_CACHE = d if isinstance(d, dict) else {}
    except Exception:                                    # noqa: BLE001
        _BOUND_TO_CLASS_CACHE = {}
    return _BOUND_TO_CLASS_CACHE


def _class_members() -> dict:
    """`class → [direction]`。**值就是候选的 `direction` 字段**（防拼错）。"""
    m = _bound_to_class().get("class_members") or {}
    out = {}
    for k, v in (m.items() if isinstance(m, dict) else []):
        if isinstance(v, (list, tuple)):
            out[str(k)] = [str(x) for x in v]
    return out


def _bound_classes(bound: str) -> list:
    """某 bound 允许的攻击面 class（`bound_to_class[bound].classes`）。"""
    row = (_bound_to_class().get("bound_to_class") or {}).get(str(bound)) or {}
    return [str(x) for x in (row.get("classes") or [])]


def _bound_first_try(bound: str) -> list:
    """某 bound 的 `first_try`（只用于**排序** allowed_dirs，不删其它方向）。"""
    row = (_bound_to_class().get("bound_to_class") or {}).get(str(bound)) or {}
    return [str(x) for x in (row.get("first_try") or [])]


def _surfaces_by_level() -> dict:
    """`{level: {direction: class}}`（surfaces.yaml 的 level/class 视图）。"""
    out = {}
    for s in _surfaces():
        lv = str(s.get("level") or "").strip().upper()
        sid = str(s.get("id") or "")
        if lv in LEVEL_ORDER and sid:
            out.setdefault(lv, {})[sid] = str(s.get("class") or "")
    return out


def _num(v):
    """字段转有限 float；转不了（None / NaN / inf / 类型错）返回 None —— 不猜。"""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if x != x or x in (float("inf"), float("-inf")):
        return None
    return x


def _shape_key(roof: dict) -> str:
    """roofline 的 shape 名（`bound_by_regime` 的键）。取不到 `""`。"""
    sh = roof.get("shape")
    if isinstance(sh, str):
        return sh.strip()
    if isinstance(sh, dict):
        for k in ("name", "shape", "id"):
            if isinstance(sh.get(k), str) and sh[k].strip():
                return sh[k].strip()
    return ""


def _roofline_bound(roof: dict) -> tuple:
    """取 bound（memory/compute/mixed）→ `(bound, 来源, 证据)`；取不到 `("", "", "")`。

    来源优先级（都是**机器可核字段**，不从散文推断）：
      ① `roofline.bound` —— derive.py 的正式产物
      ② `roofline.bound_by_regime[shape].bound` —— GEMM 类卡的 bound 随 M 变
      ③ `roofline.binding` —— grouped_gemm 的结构性 binding，按引擎同一口径映射
         （binding=compute → compute；occupancy/grid/padding/gather → mixed）
    """
    b = str(roof.get("bound") or "").strip().lower()
    if b in ("memory", "compute", "mixed"):
        return b, "roofline.bound", "roofline.bound=%s" % b
    regimes = roof.get("bound_by_regime")
    if isinstance(regimes, dict) and regimes:
        key = _shape_key(roof)
        row = regimes.get(key) if key else None
        if isinstance(row, dict):
            b2 = str(row.get("bound") or "").strip().lower()
            if b2 in ("memory", "compute", "mixed"):
                return (b2, "roofline.bound_by_regime",
                        "roofline.bound_by_regime[%s].bound=%s" % (key, b2))
    binding = str(roof.get("binding") or "").strip().lower()
    if binding in ("memory", "compute", "mixed"):
        return binding, "roofline.binding=bound", "roofline.binding=%s" % binding
    if binding:
        # 结构性 binding（occupancy / grid_quantization / padding / gather）=
        # 两个地板都没顶到 → 归 mixed（与 grouped_gemm._bound_of 同口径）。
        return ("mixed", "roofline.binding",
                "roofline.binding=%s（结构性瓶颈 → 按引擎口径归 mixed）" % binding)
    return "", "", ""


def _utilization(roof: dict, card=None) -> dict:
    """带宽 / 算力利用率与达成率 → `{bw_util, compute_util, achieved_ratio}`。

    口径**单源**（P1-D，2026-12-06）：
      · `bw_util`       = bw_gbs / peak_bw_gbs（`opt_matrix.utilizations()`）
      · `compute_util`  = `perf_targets.roofline_view().util`（ADR-001 冻结口径；
        view 不可得时才退回 `opt_matrix` 的同名字段）
      · `achieved_ratio` = **只认** `roofline_view().util` —— 旧实现自己挑
        `achieved_tf/achievable_tf` 相除，存量值一漂移就和 summary/brief 打架
        （54.73/102.49 那类），P1-D 删除该计算。
    卡显式写了 `bandwidth_utilization` / `compute_utilization` 时以卡的为准
    （业主点名的字段）。
    """
    out = {"bw_util": None, "compute_util": None, "achieved_ratio": None}
    om = _opt_matrix()
    if om is not None:
        try:
            u = om.utilizations(roof)
            out["bw_util"] = _num(u.get("bw_util"))
            out["compute_util"] = _num(u.get("compute_util"))
        except Exception as e:                           # noqa: BLE001
            # ★ C 类 #7（P2-C）：utilizations() 失败 → 原来静默留空，升级判据
            #   少一维。开关开时显式告警（不改返回值/不改判停语义）。
            _failclosed_warn(
                "escalation._utilization",
                "opt_matrix.utilizations() 失败（%s: %s）—— 利用率字段留空，"
                "升级判据少一维" % (type(e).__name__, e))
    for k in ("bandwidth_utilization", "bandwidth_util"):
        v = _num(roof.get(k))
        if v is not None:
            out["bw_util"] = v
            break
    for k in ("compute_utilization", "compute_util"):
        v = _num(roof.get(k))
        if v is not None:
            out["compute_util"] = v
            break
    # ★ 达成率/算力利用率：只认 `roofline_view`（ADR-001 冻结口径）。
    #   旧实现对 achieved_tf/achievable_tf 自己相除 —— 那是旧口径残留，
    #   同一张卡在 brief/status/escalation 会出现不同比值（P1-D 迁移点）。
    view = _perf_view(roof, card)
    vu = _num(view.get("util")) if isinstance(view, dict) else None
    if vu is not None:
        out["achieved_ratio"] = vu
        out["compute_util"] = vu
    return out


def _library_gap(roof: dict, doc: dict, bound: str, evidence: list) -> tuple:
    """库能力不足 → P0 换库是合法首选。返回 `(bool, 为什么)`。

    **只认正向、机器可核的信号**（「没有 bound」不算库能力不足 —— 那是没数据）：
      ① roofline 的库/实现状态字段出现 `LIBRARY_GAP_TOKENS`；
      ② bound 缺失或 mixed，且**非 P0 层一条可做候选都没有**、只剩 P0 池可做
         （= 其它攻击面没候选/全调不通，换库是唯一出路）。
    """
    blob = " ".join(str(roof.get(k) or "") for k in
                    ("binding", "impl_status", "library_status", "capability",
                     "support", "library")).lower().replace("_", "-")
    for tok in LIBRARY_GAP_TOKENS:
        if tok in blob:
            evidence.append("roofline 声明库/实现状态含 %r" % tok)
            return True, "roofline 声明库能力不足（%r）" % tok
    if str(bound or "") not in ("", "mixed"):
        return False, ""
    _dead, p0_alive = level_pool(doc, "P0")
    if not p0_alive:
        return False, ""
    others = []
    for lv in LEVEL_ORDER[1:]:
        _d, alive = level_pool(doc, lv)
        if alive:
            others.append(lv)
    if others:
        return False, ""
    evidence.append("非 P0 层候选池全空/全终结，只剩 P0 换库可做")
    return True, "非 P0 层候选池全空/全终结，只剩换库"


def _bottleneck(card, doc=None, recs=None) -> dict:
    """读卡上的**瓶颈信号**（不猜：没有字段就是 unknown）。

    返回：
    ```
    {"kind": "memory|compute|mixed|library|unknown",
     "source": "...", "bound": "", "evidence": [...],
     "bw_util": .., "bw_ceiling": .., "compute_util": .., "compute_ceiling": ..,
     "achieved_ratio": .., "m": ..,
     "ceiling": bool, "ceiling_why": "", "hints": [...]}
    ```

    ★ **`roofline.gaps` 只是「先看哪一轴」的提示，不是早停依据**
    （grouped_gemm 模型自己的数据契约：`gaps` 只做 advisory 排序，不宣布
    bound / near_peak，三轴都小也不许据此停）。所以这里只在**完全没有 bound
    信号**时拿 gaps 的最大轴猜一次「先看哪边」，且写进 `hints` 说明 advisory；
    只要卡上有 bound，一律以 bound 为准 —— gaps 不禁止去任何一层。
    """
    card = Path(card)
    doc = _load_candidates(card) if doc is None else doc
    recs = _load_records(card) if recs is None else recs
    roof = _load_roofline(card)
    out = {"kind": "unknown", "source": "", "bound": "", "evidence": [],
           "bw_util": None, "bw_ceiling": None,
           "compute_util": None, "compute_ceiling": None,
           "achieved_ratio": None, "m": None,
           "ceiling": False, "ceiling_why": "", "hints": []}
    ev = out["evidence"]

    # ① 物理天花板（到了就停；阈值只在 opt_matrix 定义）
    om = _opt_matrix()
    if om is not None and roof:
        try:
            m = om.parse_m({}, roof, card)
            out["m"] = m
            out["bw_ceiling"] = om.bw_ceiling_for_m(m)
            out["compute_ceiling"] = getattr(om, "_COMPUTE_CEILING", 0.75)
            hit, why = om.at_physical_ceiling(roof, m=m)
            out["ceiling"], out["ceiling_why"] = bool(hit), str(why or "")
        except Exception as e:                           # noqa: BLE001
            # ★ C 类 #8（P2-C）：物理天花板判定失败 → 原来静默按「未触顶」继续
            #   （该停不停）。开关开时显式告警（不改判据/不改判停语义）。
            _failclosed_warn(
                "escalation._bottleneck",
                "物理天花板判定失败（%s: %s）—— 按「未触顶」继续，升级判据可能漏停"
                % (type(e).__name__, e))

    # ② 利用率（卡的实测 vs 目标）—— 达成率走 roofline_view（P1-D）
    u = _utilization(roof, card)
    out.update({k: u.get(k) for k in ("bw_util", "compute_util",
                                      "achieved_ratio")})

    # ③ bound（roofline 正式产物 > 卡内手工 bottleneck 块）
    bound, src, why = _roofline_bound(roof)
    if bound:
        ev.append(why)
    else:
        bn = doc.get("bottleneck") if isinstance(doc, dict) else None
        b2 = str((bn or {}).get("bound") or "").strip().lower() \
            if isinstance(bn, dict) else ""
        if b2 in ("memory", "compute", "mixed"):
            bound, src = b2, "candidates.bottleneck.bound"
            ev.append("candidates.yaml::bottleneck.bound=%s" % b2)
    out["bound"], out["source"] = bound, src

    # ④ 库能力不足（优先于三分类：它的结论是「先换库」）
    lib, lib_why = _library_gap(roof, doc, bound, ev)
    if lib:
        out["kind"] = "library"
        out["source"] = "library-gap"
        ev.append(lib_why)
        return out

    # ⑤ 三分类：bound 是主判据
    if bound in ("memory", "compute", "mixed"):
        out["kind"] = bound
        if out["bw_ceiling"] is not None and out["bw_util"] is not None:
            ev.append("bw_util=%.1f%%（M=%s 阈值 %.0f%%）"
                      % (out["bw_util"] * 100,
                         out["m"] if out["m"] is not None else "?",
                         out["bw_ceiling"] * 100))
        if out["compute_util"] is not None:
            ev.append("compute_util=%.1f%%（目标 %.0f%%）"
                      % (out["compute_util"] * 100,
                         (out["compute_ceiling"] or 0.75) * 100))
        if out["achieved_ratio"] is not None:
            ev.append("achieved/achievable=%.2f" % out["achieved_ratio"])
        return out

    # ⑥ 没有 bound：用利用率反推（接近各自触顶阈值的那一侧 = 瓶颈）
    bw, cu = out["bw_util"], out["compute_util"]
    bw_lim, cu_lim = out["bw_ceiling"], out["compute_ceiling"]
    bw_hit = (bw is not None and bw_lim is not None and bw >= bw_lim * 0.9)
    cu_hit = (cu is not None and cu_lim is not None and cu >= cu_lim * 0.9)
    if bw_hit or cu_hit:
        out["kind"] = ("mixed" if (bw_hit and cu_hit)
                       else "memory" if bw_hit else "compute")
        out["source"] = "utilization"
        ev.append("无 bound，按利用率反推：bw_util=%s / compute_util=%s"
                  % ("%.1f%%" % (bw * 100) if bw is not None else "?",
                     "%.1f%%" % (cu * 100) if cu is not None else "?"))
        return out

    # ⑦ 仍无判据：gaps **只做排序提示**（不早停、不禁止任何层）
    gaps = roof.get("gaps") if isinstance(roof.get("gaps"), dict) else {}
    gc, gm = _num(gaps.get("compute")), _num(gaps.get("memory"))
    if gc is not None or gm is not None:
        out["hints"].append(
            "roofline.gaps 仅排序提示（compute=%s memory=%s）—— 不宣布 bound、不早停"
            % (gc, gm))
        if gc is not None and gm is not None:
            out["kind"] = "mixed" if abs(gc - gm) < 0.10 else (
                "compute" if gc > gm else "memory")
        elif gc is not None:
            out["kind"] = "compute"
        else:
            out["kind"] = "memory"
        out["source"] = "gaps(advisory)"
        ev.append(out["hints"][-1])
        return out

    out["hints"].append("无 bottleneck 信号（roofline/candidates 都没有 bound 与利用率）")
    return out


def _level_available(recs, doc, level: str) -> bool:
    """该层现在**有活可干**：池里还有非终态候选，且该层未被判走完。

    两个条件缺一不可：
      · 池空 → 没候选可跑（选中它只会让 required_level 指一个空层）；
      · 池非空但已走完（连挂 / 形态到顶）→ 再投它违反晋升铁律。
    """
    _dead, alive = level_pool(doc, level)
    if not alive:
        return False
    return not level_spent(recs, doc, level)[0]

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


#: `direction` → `class`（来自 `bound-to-class.yaml` 的 `class_members`，唯一真源）。
#: 用于「记录 tag 对不上候选」时反推归属，见 `_attr_of`。
_DIRECTION_CLASS_CACHE = None


def _direction_class() -> dict:
    global _DIRECTION_CLASS_CACHE
    if _DIRECTION_CLASS_CACHE is None:
        out = {}
        for cls, dirs in (_class_members() or {}).items():
            for d in dirs:
                out.setdefault(str(d), str(cls))
        _DIRECTION_CLASS_CACHE = out
    return _DIRECTION_CLASS_CACHE


def _attr_of(rec, doc) -> tuple:
    """一条记录的 `(level, class)` 归属。**三层回退，不猜**。

    ## 为什么需要回退（2026-12-05 真臂 attempt-9 实测）

    真臂账本里的 tag 是**变体名**（`auto-p2-occupancy` / `auto-warp16` /
    `auto-noclone`），`candidates.yaml` 里没有同名候选；`level` 字段还被写成
    `"unknown"`。于是 `_tried_classes` 恒返回空集：

      · E1–E7 硬标准全部哑火（没有「试过什么 class」可判）；
      · 语言门永远停在 `triton`：这张卡是 **MoE-with-GEMM 复合算子**，跑了 3 条
        residency 类候选全 `REJECTED_NO_GAIN`，本该按「Triton 结构性天花板 →
        hip」升级，实际却继续在 Triton 参数面上烧预算 ——
        而上一轮 −12% 的收益正是**手写 HIP kernel** 拿到的。

    归属顺序：
      ① 候选 id 命中（`tag == candidates[].id`）→ 用候选的 level/class（最硬）；
      ② 记录自带 `direction` → 查 `bound-to-class.yaml::class_members` 得 class；
      ③ 记录自带 level 有效 → 直接用。
    都推不出来就返回 `("", "")` —— **不回退成「算它试过」**。
    """
    rec = rec or {}
    tag = str(rec.get("tag") or "").strip()
    cand = _cand_of(doc, tag) or {}
    lv = level_of(cand)
    cls = _class_of(cand)
    d = str(rec.get("direction") or "").strip()
    if not cls and d:
        cls = _direction_class().get(d, "")
    if not lv and d:
        # 同一 direction 可能挂在多条候选上；取**最低**的那层（更保守）
        lvs = [level_of(c) for c in (doc.get("candidates") or [])
               if str(c.get("direction") or "").strip() == d and level_of(c)]
        if lvs:
            lv = sorted(lvs, key=LEVEL_ORDER.index)[0]
    if not lv:
        _rl = str(rec.get("level") or "").strip().upper()
        lv = _rl if _rl in LEVEL_ORDER else ""
    return lv, cls


def _tried_classes(recs, doc, level: str) -> set:
    """这些记录在 `level` 层「试过哪些 class」。

    层归属走 `_attr_of` 的三层回退；`level` 为空时统计**全部**层
    （调用方 `required_language` 就是要「不管哪层、试过哪些 class」）。
    """
    out = set()
    for r in (recs or []):
        lv, cls = _attr_of(r, doc)
        if level and lv and lv != level:
            continue
        if level and not lv:
            continue                  # 层不明 → 不计入任何具体层（不猜）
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
    except Exception as e:                               # noqa: BLE001
        print("[warn] escalation_reasons: pool_reasons 失败，升级理由可能不全："
              "%s: %s" % (type(e).__name__, e), file=sys.stderr)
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


def _linear_level(recs, doc) -> str:
    """**旧语义**：第一个「有候选且未走完」的层；全走完 → 最高层的下一层。

    这是 `required_level` 在 2026-12-05 之前的行为。瓶颈路由在**没有瓶颈信号**
    时必须退化成它（兼容性关键：`test_escalation.py` 42 条用例的语义就是
    「层没耗尽就该去那层」）。
    """
    lv_cands = [level_of(c) for c in (doc.get("candidates") or [])
                if isinstance(c, dict) and level_of(c)]
    if not lv_cands:
        return ""
    with_c = sorted(set(lv_cands), key=LEVEL_ORDER.index)
    for lv in with_c:
        if not level_spent(recs, doc, lv)[0]:
            return lv
    i = LEVEL_ORDER.index(with_c[-1])
    return LEVEL_ORDER[i + 1] if i + 1 < len(LEVEL_ORDER) else ""


def _route_surfaces(kind: str, level: str, bound: str = "") -> tuple:
    """该层在该瓶颈下允许的攻击面 → `(allowed_classes, allowed_dirs)`。

    · class 来自 `bound_to_class[kind].classes`；
    · direction 来自 `class_members`（**值就是候选 `direction` 字段**），
      再按 `surfaces.yaml` 的 level 过滤，保证「这个方向真的能在该层做」；
    · `first_try` 只用来**排序**（先试业主点名的方向），不删其它方向；
    · **P0 返回 `([], [])`**：P0 换库不走 surfaces 的 class 过滤
      （surfaces.yaml 里根本没有 P0 条目），空 = 「不按 class 收窄」，不是禁止；
    · 没有可用 bound 的（如 library 回退到方法层）返回空，表示不收窄。
    """
    if level == "P0":
        return [], []
    cls_bound = (kind if kind in ("memory", "compute", "mixed")
                 else (bound if bound in ("memory", "compute", "mixed") else ""))
    if not cls_bound:
        return [], []
    classes = _bound_classes(cls_bound)
    members = _class_members()
    at_level = _surfaces_by_level().get(level) or {}
    dirs = []
    for c in classes:
        for d in members.get(c) or []:
            if d in at_level:
                dirs.append(d)
    first = _bound_first_try(cls_bound)
    ranked = sorted(enumerate(dirs),
                    key=lambda t: (first.index(t[1]) if t[1] in first
                                   else len(first), t[0]))
    dirs = [d for _i, d in ranked]
    cls_out = [c for c in classes
               if any(d in at_level for d in (members.get(c) or []))]
    return cls_out, dirs


def _route_fallback(chain, chosen_i: int, kind: str, recs, doc) -> list:
    """三级回退链：首选层池空/走完 → 相邻层 → **最后兜底 P0**。

    元素 `{"level", "why"}`（自解释：为什么是这个回退顺序）。
    P0 永远在链尾 —— 即使当前没有 P0 候选也标出来，说明「要换库得先造候选」。
    """
    out = []
    base = ROUTE_ADJACENCY.get(kind, "回退")
    for lv in chain[chosen_i + 1:]:
        if lv == "P0":
            continue
        if _level_available(recs, doc, lv):
            out.append({"level": lv,
                        "why": "%s（%s → %s）" % (base, chain[chosen_i], lv)})
    if chain[chosen_i] != "P0":
        _dead, alive = level_pool(doc, "P0")
        if alive:
            out.append({"level": "P0",
                        "why": "兜底：换库（P0 是兜底层，不经 surfaces 类过滤；"
                               "其它层候选池空/走完时都可回 P0）"})
        else:
            out.append({"level": "P0",
                        "why": "兜底：换库（当前卡里没有 P0 候选 —— "
                               "要换库得先登记/造 P0 候选）"})
    return out


def _route_why(kind: str, bn: dict, preferred: str, level: str) -> str:
    """一句话判据（可核：把命中的字段与数值写进 reason）。"""
    ev = "；".join(bn.get("evidence") or [])[:220]
    if kind == "memory":
        why = ("memory bound（%s）→ 首选 %s：带宽到顶时只有「少搬字节 / 抬驻留」"
               "有意义（P3/P4 的指令与算法手段不改字节量）"
               % (ev or "带宽瓶颈", preferred))
    elif kind == "compute":
        why = ("compute bound（%s）→ 首选 %s：算力到顶先榨指令/矩阵单元，"
               "P4 换算法为次选" % (ev or "算力瓶颈", preferred))
    elif kind == "mixed":
        why = ("mixed bound（%s）→ 首选 %s：两个地板都没顶到，挡路的是占用率/"
               "流水/依赖链（bound-to-class 的 first_try 在 P2）"
               % (ev or "混合瓶颈", preferred))
    elif kind == "library":
        why = ("库能力不足（%s）→ 首选 P0 换库：surfaces.yaml 没有 P0 条目，"
               "P0 不参与 class 过滤，是兜底层" % (ev or "库/实现不可用"))
    else:
        why = "无瓶颈信号 → 线性退回最低未走完层"
    if level and level != preferred:
        why += "；%s 池空/已走完 → 回退 %s" % (preferred, level)
    return why


def _rec_level(r, doc) -> str:
    """记录归属层：`record.level` 缺失/unknown 时，经 candidate/variant/direction 反查。

    ## 为什么（2026-12-05 真臂 attempt-16/17 实证）

    forge 生成的 `auto-p2-*` 变体不在 `candidates.yaml` 里，记录 `level` 全写成
    `unknown` → `level_spent`/`nogain_streak` 按层统计恒为 0 → **P2 永远判不走完**
    → 路由永远停在 P2，P0/P1/P3/P4 永远排不到队（实测 9 条 NO_GAIN 全落在 P2，
    却一直重试同一方向）。
    """
    lv = str((r or {}).get("level") or "").strip().upper()
    if lv in LEVEL_ORDER:
        return lv
    cid = str((r or {}).get("candidate") or (r or {}).get("tag") or "")
    if not cid:
        return ""
    cands = [c for c in (doc.get("candidates") or []) if isinstance(c, dict)]
    for c in cands:
        if cid in (str(c.get("id") or ""), str(c.get("variant") or "")):
            return level_of(c)
    if cid.startswith("auto-"):
        d = cid[len("auto-"):]
        for c in cands:
            if str(c.get("direction") or "") == d:
                return level_of(c)
    return ""


def sealed_direction_ids(doc) -> set:
    """已封的方向 id 集合（`status=exhausted` 或 `refutes >= MAX_DIRECTION_REFUTES`）。

    ## 为什么（真臂 attempt-26 实测，2026-12-05 08:21）

    persist 恢复 attempt-25 登记时把 `structure-residency` 带着 **refutes=2 /
    exhausted** 一起写回了；但 `plan_next` 仍点名让 agent「实现 impl-w16」
    （它的 direction 正是这个已封方向）→ `run` 必拒（方向预算门）→
    agent 白写一遍实现、测不了。又一条「next 派必拒指令」的死锁。

    判据与 `loop.budget_problems` 同源：status exhausted / refutes≥2。
    """
    out = set()
    for d in (doc or {}).get("directions") or []:
        if not isinstance(d, dict) or not d.get("id"):
            continue
        try:
            refutes = int(d.get("refutes") or 0)
        except (TypeError, ValueError):
            refutes = 0
        if str(d.get("status") or "open") == "exhausted" or refutes >= 2:
            out.add(str(d["id"]))
    return out


def level_stats(doc, recs) -> dict:
    """每层**数据画像** —— 动态选层的数据源（不读散文，只读账本+候选）。

    字段：`total/alive/attempted/attempts/nogain/accepted/best_delta/no_progress`。
    `attempted` = 该层候选中有记录的数量（按 id 或 variant 匹配）。
    """
    doc = doc if isinstance(doc, dict) else {"candidates": doc}
    recs = [r for r in (recs or []) if isinstance(r, dict)]
    out = {}
    for lv in LEVEL_ORDER:
        dead, alive = level_pool(doc, lv)
        ids, variants = set(), set()
        for c, _w in list(dead) + list(alive):
            ids.add(str(c.get("id") or ""))
            variants.add(str(c.get("variant") or ""))
        st = {"total": len(dead) + len(alive), "alive": len(alive),
              "attempted": 0, "attempts": 0, "nogain": 0, "accepted": 0,
              "best_delta": None}
        touched = set()
        for r in recs:
            if _rec_level(r, doc) != lv:
                continue
            st["attempts"] += 1
            cid = str(r.get("candidate") or r.get("tag") or "?")
            touched.add(cid)
            dec = str(r.get("decision") or "")
            if dec == "REJECTED_NO_GAIN":
                st["nogain"] += 1
            elif dec.startswith("ACCEPTED"):
                st["accepted"] += 1
            d = r.get("delta_pct")
            if isinstance(d, (int, float)):
                st["best_delta"] = d if st["best_delta"] is None else min(st["best_delta"], d)
        st["attempted"] = len({x for x in touched if x in ids or x in variants})
        if st["attempted"] == 0 and touched:
            st["attempted"] = len(touched)          # auto-* 变体名对不上也算碰过
        # 展示上限：attempted 不可能超过该层候选总数（对不上的 auto-* 会让它虚高）
        st["attempted"] = min(st["attempted"], st["total"])
        st["no_progress"] = bool(st["attempts"]) and st["accepted"] == 0
        out[lv] = st
    return out


def _level_coverage(stats) -> str:
    return " · ".join(
        "%s %d/%d(试%d%s)" % (
            lv, stats[lv]["attempted"], stats[lv]["total"], stats[lv]["attempts"],
            ", NO_GAIN %d" % stats[lv]["nogain"] if stats[lv]["nogain"] else "")
        for lv in LEVEL_ORDER)


def _dynamic_level(doc, recs, stats, chain) -> tuple:
    """**按数据**选层：返回 `(level, reason)`；`(None, "")` = 交给既有回退逻辑。

    规则（业主口径「level 要随试过的方向/采集的数据动态变化」）：
      ① 首轮（首选层也从未试过）→ 保持 bottleneck 首选，不跳级；
      ② 已有数据 + 存在**从未试过**且有活候选的层 → 取层号最低的（P0 先，
         「低位先做」；实测 P2 已被证伪 9 次却仍在重试，P0/P1 一条没跑）；
      ③ 都试过 → 按证据选：accepted 优先，NO_GAIN 少优先，再按 bottleneck 相邻性；
      ④ 没有活候选 → `(None, "")`。
    """
    alive = [lv for lv in LEVEL_ORDER
             if stats[lv]["alive"] > 0 and not level_spent(recs, doc, lv)[0]]
    if not alive:
        return None, ""
    untried = [lv for lv in alive if stats[lv]["attempts"] == 0]
    if untried:
        if chain and chain[0] in untried:
            return chain[0], ("瓶颈路由首选 %s 尚未试过 → 先试它（覆盖：%s）"
                              % (chain[0], _level_coverage(stats)))
        lv = min(untried, key=lambda x: LEVEL_ORDER.index(x))
        return lv, ("已试层都没有可采纳进展 → 按**覆盖优先**选最低未试层 %s"
                    "（覆盖：%s）" % (lv, _level_coverage(stats)))
    tried = [lv for lv in alive if stats[lv]["attempts"] > 0]
    if not tried:
        return None, ""

    def key(x):
        st = stats[x]
        return (-st["accepted"], st["nogain"],
                chain.index(x) if chain and x in chain else len(LEVEL_ORDER),
                LEVEL_ORDER.index(x))

    lv = min(tried, key=key)
    return lv, ("按数据选 %s（accepted=%d、NO_GAIN=%d；覆盖：%s）"
                % (lv, stats[lv]["accepted"], stats[lv]["nogain"],
                   _level_coverage(stats)))


def _route_level(card, doc=None, recs=None) -> dict:
    """`route_level` 的实现（可传入已加载的 candidates/records，省一次读盘）。"""
    card = Path(card)
    doc = _load_candidates(card) if doc is None else doc
    if not isinstance(doc, dict):
        doc = {"candidates": doc}
    recs = _load_records(card) if recs is None else recs
    bn = _bottleneck(card, doc=doc, recs=recs)
    kind = str(bn.get("kind") or "unknown")
    linear = _linear_level(recs, doc)
    res = {"level": "", "axis": "p", "reason": "",
           "allowed_classes": [], "allowed_dirs": [], "blocked": False,
           "fallback": [], "preferred": "", "bottleneck": bn}

    # ⓪ 物理触顶：不应再晋级（阈值在 opt_matrix，单点定义）
    if bn.get("ceiling"):
        res["blocked"] = True
        res["reason"] = ("物理触顶：%s —— 到了就停，不再路由到更高层/换语言，"
                         "应收尾（交付 / 沉淀 / stop）" % bn.get("ceiling_why"))
        return res

    # ① 没有瓶颈信号 → **线性退化**（兼容 required_level 旧语义）
    if kind == "unknown":
        res["level"] = linear
        res["preferred"] = linear
        if linear:
            i = LEVEL_ORDER.index(linear)
            res["fallback"] = _route_fallback(tuple(LEVEL_ORDER), i,
                                              "unknown", recs, doc)
            res["reason"] = ("无瓶颈信号（%s）→ 线性退回 %s"
                             "（第一个有候选且未走完的层，兼容旧语义）"
                             % ("；".join(bn.get("hints") or []) or "没有可核判据",
                                linear))
        else:
            res["axis"] = "language"
            res["reason"] = ("无瓶颈信号且 P 层没有可做候选（全走完/全空）→ "
                             "P 轴到顶，转语言/实现形态轴（见 required_language）")
        return res

    # ② 有瓶颈信号 → 按「瓶颈相邻性」序列挑第一个有活可干的层
    chain = ROUTE_ORDERS.get(kind) or tuple(LEVEL_ORDER)
    preferred = chain[0]
    res["preferred"] = preferred

    # ★ 2026-12-05：**数据驱动动态选层**（业主口径）。
    # 有账本数据时不再死守 bottleneck 首选层：按「试过哪些方向/哪些层有没有
    # 进展」重新选层。这修的是实测死锁 —— P2 被证伪 9 次仍一直重试，
    # P0/P1/P3/P4 的 14 条候选一条没跑过。
    stats = level_stats(doc, recs)
    res["level_stats"] = stats
    # ★ 只在**有账本数据**时启用数据驱动选层：没有数据的卡（新卡/纯夹具）
    #   必须退化成原来的「按瓶颈相邻性回退」语义，否则会破坏
    #   `test_level_routing` 的相邻性契约（rexs=[] 时 P2 池空应回 P1，不是硬挑 P0）。
    _dyn, _dyn_why = _dynamic_level(doc, recs, stats, chain) if recs else (None, "")
    if _dyn:
        res["level"] = _dyn
        res["dynamic"] = True
        res["reason"] = (_route_why(kind, bn, preferred, _dyn) + "；" + _dyn_why)
        res["allowed_classes"], res["allowed_dirs"] = _route_surfaces(
            kind, _dyn, str(bn.get("bound") or ""))
        if _dyn in chain:
            res["fallback"] = _route_fallback(chain, chain.index(_dyn), kind,
                                              recs, doc)
        return res

    chosen_i = None
    for i, lv in enumerate(chain):
        if _level_available(recs, doc, lv):
            chosen_i = i
            break

    # ③ 三级回退都空：**不硬编 P0**（没有候选的层跑不了）→ 退回线性/语言轴
    if chosen_i is None:
        res["level"] = linear
        res["reason"] = _route_why(kind, bn, preferred, "") + (
            "；%s 及相邻层都没有可做候选 → 退回线性结论 %r"
            % ("/".join(chain), linear))
        if not linear:
            res["axis"] = "language"
        else:
            res["fallback"] = _route_fallback(
                tuple(LEVEL_ORDER), LEVEL_ORDER.index(linear), "unknown", recs, doc)
        return res

    level = chain[chosen_i]
    res["level"] = level
    res["reason"] = _route_why(kind, bn, preferred, level)
    res["allowed_classes"], res["allowed_dirs"] = _route_surfaces(
        kind, level, str(bn.get("bound") or ""))
    res["fallback"] = _route_fallback(chain, chosen_i, kind, recs, doc)
    return res


def route_level(card) -> dict:
    """**按瓶颈指标**决定该转去哪个 P 层（不是按层号 0→4 线性遍历）。

    ## 判据（全部来自卡片自己的机器可核数据，不读散文）

    | 瓶颈信号 | 首选层 | 为什么 |
    |---|---|---|
    | `roofline.bound=memory`（或 `bandwidth_utilization` 触顶） | **P1** | 带宽到顶只有「少搬字节 / 抬驻留」有意义（layout/memory-path 在 P1、residency 在 P2） |
    | `roofline.bound=compute`（或 `compute_utilization` 触顶） | **P3** | 算力到顶要榨指令/矩阵单元（P3/ISA）；P4 换算法降计算量为次选 |
    | `roofline.bound=mixed` | **P2** | 两个地板都没顶到，挡路的是占用率/流水/依赖链（`bound-to-class` 的 first_try 全在 P2） |
    | 库能力不足（roofline 声明 unsupported / 非 P0 池全空、只剩换库） | **P0** | 换库是唯一出路；P0 不受 surfaces 类过滤 |
    | 没有任何瓶颈信号 | **线性** | 退化到旧语义（第一个未走完的层）—— 兼容性关键 |
    | 物理触顶（`opt_matrix.at_physical_ceiling`） | `""` + `blocked=True` | 到了就停，不再晋级 |

    `bound` 读取顺序：`roofline.bound` → `roofline.bound_by_regime[shape]`
    → `roofline.binding`（结构性口径）→ `candidates.yaml::bottleneck.bound`。
    利用率口径复用 `opt_matrix.utilizations()`（阈值不另立）。
    M 档触顶阈值只用 `opt_matrix.bw_ceiling_for_m(M)`（M=1→95% … M≥160→70%）。

    ## P0 不能被永久排除

    `surfaces.yaml` 有 17 条攻击面但**没有 P0**。任何「用 surfaces 过滤 class」
    的实现都会把 P0 全灭 —— 所以本函数对 **P0 不做 class 过滤**
    （`allowed_classes/allowed_dirs` 为空 =「不按 surfaces 收窄」，不是禁止），
    且每条回退链的最后一级都是 P0；其它层候选池全空/全终结时，只要 P0 池有
    非终态候选，`level` 就会落到 P0（换库）。

    ## 三级回退链

    首选层（候选池非空且未走完）→ 相邻层（按 `ROUTE_ORDERS` 的**瓶颈相邻性**，
    **不是层号**：compute 的回退顺序是 P3→P4→P2→P1→P0）→ 最后兜底 P0。
    链写进返回值 `fallback`（元素 `{"level","why"}`，自解释）。

    ## `roofline.gaps` 的定位（已确认语义）

    `gaps` 只是「**先看哪里**」的提示，**不是早停依据**：它不宣布 bound、
    不禁止去任何一层。本函数只在完全没有任何 bound 信号时拿它猜一次
    「先看哪轴」（写进 `bottleneck.hints` 并注明 advisory）；有 bound 时
    gaps 一律不参与判定。

    返回：
    ```
    {"level": "P1", "axis": "p"|"language", "reason": "...",
     "allowed_classes": [...], "allowed_dirs": [...],
     "blocked": False, "fallback": [{"level","why"}, ...],
     # 附加（诊断用，不参与判定）："preferred": "P1", "bottleneck": {...}}
    ```
    """
    return _route_level(card)


def required_level(card, cands=None) -> str:
    """**最低可做层**（对外签名/返回类型不变，内部委托 `route_level`）。

    2026-12-05 起：P 层由**瓶颈指标**路由（业主口径），不再按 0→4 线性挑层。
    没有瓶颈信号时 `route_level` 退化成旧的线性语义：

    | 场景 | 返回 | 含义 |
    |---|---|---|
    | 有候选的层里第一个未走完的层 | 该层 | 从它起（更低层会被强制门拒） |
    | 所有有候选的层都走完 | 最高层+1（无则 `""`）| 该造新层候选 / 换语言 |
    | 没有任何候选 | `""` | 不强制（由换语言/换形态接管） |

    有瓶颈信号时返回**路由结论**（可能高于线性最低层：例如 compute bound 且
    P3 有候选 → 直接要 P3）。跳级由引擎自己授权，见 `gate_problems`。
    """
    card = Path(card)
    if cands is None:
        return str(route_level(card).get("level") or "")
    doc = cands if isinstance(cands, dict) else {"candidates": cands}
    return str(_route_level(card, doc=doc).get("level") or "")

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
            # ★ FIX15（2026-12-06）：**只解析、不 import**。
            #
            # 实测（node3 容器内，卡 op-moe-layer-l1）：`import tilelang` 要
            # **15.9s**，而 `loop.py next` 的人读首屏只有 47 行 —— 这一条探测
            # 就占掉整条命令 27.8s 里的 57%（`next --json` 13.1s 里也一样）。
            # 而探测的目的只是「这个语言档在当前进程环境里能不能用」：
            # `find_spec` 能解析到模块 = 可 import；真正加载失败（缺 .so /
            # 权限）会在**用到它的时候**炸，那时是臂自己的错误路径，不是门禁
            # 该替它付的 15.9s。
            #
            # 语义不变的证据：`probe_language` 的调用方只把返回值当
            # 「可用/不可用 + 原因」用在 `available_languages` 的展示与
            # `_step_up_available` 的档位选择上；`find_spec` 失败与 import
            # 失败在**同一份缓存 key** 下同值（下面仍写 `_LANG_PROBE_CACHE`）。
            from importlib.util import find_spec
            ok = find_spec("tilelang") is not None
            why = "tilelang 可解析" if ok else "tilelang 未安装（find_spec 找不到）"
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


def _lang_rank_safe(lang) -> int:
    try:
        return lang_rank(normalize_language(lang))
    except Exception:                                    # noqa: BLE001
        return -1


def required_language(card, level: str = "") -> tuple:
    """对外入口：先算**理想档位**，再按本机可用性校正。

    分两层是刻意的：`_required_language_ideal()` 只表达「方法论上该到哪档」，
    这里负责「本机实际能不能到」—— 两者分开，才不会被环境问题掩盖方法判断。

    ★ 2026-12-05：未显式给 `level` 时用**动态路由层**（数据驱动结论），
    这样 `next`/报告看到的是同一层；否则路由说 P0、语言门按全卡最高档要求 hip，
    两边打架（真臂实测）。
    """
    # 注意：**不要**在这里把 level 默认成动态路由层 —— 语言轴看的是
    # 「整卡证据」（E2/E3/E7），不是只看当前路由层；需要层上下文的调用方
    # （gate_problems / escalation_report / next）都会显式传 level。
    lang, why = _required_language_ideal(card, level)
    # ★ 2026-12-05：卡可声明 `defaults.force_language`（业主强制路线）。
    #   一旦声明就**粘性生效**：不因后来某轮 REJECTED_NO_GAIN 把语言要求打回 triton
    #   （attempt-38 后实测：一次朴素 HIP 失败让要求回退 triton，强制门失效）。
    try:
        _doc = _load_candidates(card) or {}
        _forced = str((_doc.get("defaults") or {}).get("force_language") or "").strip()
    except Exception:                                    # noqa: BLE001
        _forced = ""
    if _forced and _lang_rank_safe(_forced) > _lang_rank_safe(lang):
        lang, why = _forced, (why + "；卡声明 force_language=%s（业主强制路线）" % _forced)
    # ★ 2026-12-05：按 baseline 分情况（业主：CUDA/hipBLAS/flash-mla 不重写 HIP）
    try:
        import importlib.util as _ilu
        _sp = _ilu.spec_from_file_location("_esc_strategy",
                                           str(Path(__file__).resolve().parent
                                               / "strategy.py"))
        _st = _ilu.module_from_spec(_sp)
        _sp.loader.exec_module(_st)
        _strat = _st.detect(card)
    except Exception:                                    # noqa: BLE001
        _strat = {"strategy": "auto", "backend": "unknown", "why": ""}
    if _strat.get("strategy") in ("native-tune", "vendor-tune"):
        return ("triton",
                "策略=%s（baseline=%s）：不强制换语言 —— %s"
                % (_strat.get("strategy"), _strat.get("backend"),
                   _strat.get("why") or ""))
    if _strat.get("strategy") == "port-then-optimize" and _lang_rank_safe(lang) < 3:
        lang, why = "hip", (why + "；策略=port-then-optimize：hipify 后按原结构优化")
    if _strat.get("strategy") == "hip-rewrite":
        why = why + "；策略=hip-rewrite（baseline=Triton，结构性天花板）"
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
    # ⓪ **P0 换库阶段：语言轴不适用**（2026-12-05 真臂实测）
    #    P0 是「换实现栈」（aiter / hipblaslt / 库自带 native kernel），
    #    本来就不写 kernel；语言档从 P1+ 结构层开始要求。
    #    实测：动态路由到 P0 后语言门仍要 hip → P0 候选全被拒 →
    #    「先换库（最便宜、天花板最高）」这条路被语言门堵死。
    if str(level or "").strip().upper() == "P0":
        return ("triton",
                "P0 换库阶段：不要求换语言（换实现栈 ≠ 写 kernel；"
                "语言档从 P1+ 结构层开始）")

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

def _language_exempt(card, cand) -> bool:
    """语言轴豁免：**只给「当前冠军复测」与「calibration 认证」**。

    ## 为什么要收窄（业主指示 2026-12-05：「必须强制 hip」）

    原实现：变体名只要在 `_common.py::VARIANTS` 里出现过就豁免语言轴
    （为复测 attempt-22 的 impl-kpack 加的口子）。结果 agent 可以：
    新写一个 Triton 变体 → 注册进 VARIANTS → 自动绕过「强制 hip」门。
    语言门等于不存在。

    现在只豁免两种**不产生新 Triton 依赖**的复测：
      · `purpose: calibration` 的候选（认证用途，不声称优化）；
      · 仓库当前冠军基线（`baselines/base.json::base` 的复测/复核）。
    其余一律按语言轴判 —— 新实现必须是 hip（或更高档）。
    """
    # P4-B：判据收口到 purpose_policy（与 ablation 同一条豁免规则，避免
    # 「calibration 只豁免语言轴、ablation 连层轴也豁免」这种两套口径）。
    _pp = _purpose_policy()
    if _pp is not None and _pp.is_exempt_purpose(cand or {}):
        return True
    purpose = str((cand or {}).get("purpose") or "").strip()
    if purpose == "calibration":
        return True
    name = str((cand or {}).get("variant") or (cand or {}).get("id") or "").strip()
    if not name:
        return False
    try:
        base = json.loads((Path(str(card)) / "baselines" / "base.json")
                          .read_text(encoding="utf-8")).get("base")
    except (OSError, ValueError):
        base = None
    return bool(base) and name == str(base)


_HIP_IMPL_MARKERS = ("hipcc", "#include <hip", "hip/hip_runtime",
                     "hip_runtime.h", "hipmodulelaunchkernel", " hip_",
                     "amdgpu")


def _declared_language_mismatch(card, cand) -> bool:
    """候选声明 hip/asm，但实现体明显还是 Triton → True（骗门要拦）。

    判据：读 `baselines/<变体>.py`（或 `variants/<变体>.json` 的 impl_path）；
    出现 `triton`（import/装饰器/后端）且找不到任何 HIP 标记。
    """
    cur = normalize_language((cand or {}).get("language"))
    if lang_rank(cur) < lang_rank("hip"):
        return False
    name = str((cand or {}).get("variant") or (cand or {}).get("id") or "").strip()
    if not name:
        return False
    card = Path(str(card))
    texts = []
    for p in (card / "baselines" / ("%s.py" % name),
              card / "baselines" / ("%s.py" % name.replace("-", "_"))):
        try:
            if p.is_file():
                texts.append(p.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            pass
    try:
        vj = json.loads((card / "variants" / ("%s.json" % name))
                        .read_text(encoding="utf-8"))
        ip = str(vj.get("impl_path") or "").strip()
        if ip:
            p2 = card / ip
            if p2.is_file():
                texts.append(p2.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        pass
    if not texts:
        return False                 # 判不出不拦（不猜）
    text = "\n".join(texts).lower()
    if "triton" not in text:
        return False
    return not any(m in text for m in _HIP_IMPL_MARKERS)


def _is_p0_swap(cand) -> bool:
    """P0 换库（换实现栈）—— **不受 P 层晋升/跳级门约束**。

    ## 为什么（业主 2026-12-05：「我们也接受其他路线，比如 cuda→hip、lightop」）

    P0 是换实现栈（供应商库），它不按 P1..P4 的「改 kernel」阶梯走：
    `route_level` 文档早就写「P0 不受 class 过滤」，`action_class` 门也已豁免；
    但 P 轴/跳级门仍在拦 —— 真卡 route=P3 时 `p0-swap-lightop-moe-chain`
    （已登记、有 coverage、有脚手架）永远排不到。修：与 action_class 同一判据。
    """
    if not isinstance(cand, dict):
        return False
    if str(cand.get("level") or "").upper() != "P0":
        return False
    return (str(cand.get("direction") or "") == "swap-library"
            or bool(str(cand.get("library") or "").strip()))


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
    # ★ 2026-12-05 / P4-B 2026-12-06：**豁免 purpose 不受层/语言门约束**。
    # `purpose=ablation`（消融对照）与 `purpose=calibration`（认证复测）都不
    # 探索新层/新语言 —— 跑它们是为了算 attribution / 复测冠军，不是「回去做
    # 低层」或「换语言」。用层门拦它们会导致：冠军所在层一旦走完，就永远算
    # 不出归因（实测 op-silu-mul 的 vec4-granularity-8192 被 P1→P2 跳级门挡）。
    # **豁免只发生在这两轴**：claim/promote/冠军/交付面在 purpose_policy 里全关。
    _pp = _purpose_policy()
    if _pp is not None and _pp.is_exempt_purpose(cand):
        return []
    probs = []
    # ★ 2026-12-05：最低可做层由**瓶颈路由**给出（`route_level` 单点定义）。
    _routing = _route_level(card, doc=doc)
    req = str(_routing.get("level") or "")
    _kind = str((_routing.get("bottleneck") or {}).get("kind") or "unknown")
    _blocked = bool(_routing.get("blocked"))
    lv = level_of(cand)
    _p0_swap = _is_p0_swap(cand) or (
        str(cand.get("variant") or cand.get("id") or "") == "impl-hip-native")
    if req and lv and not _p0_swap and LEVEL_ORDER.index(lv) < LEVEL_ORDER.index(req):
        reasons = [r for r in escalation_reasons(card) if r.startswith(("E1", "E4"))]
        _why = "；".join(reasons[:2]) or str(_routing.get("reason") or "")
        probs.append(
            "【P 轴】强制晋升：候选 %s 是 %s，但按瓶颈路由最低应从 %s 起做（%s）。"
            "被路由跳过的层不许再跑 —— 换层或换实现形态，不是再调一遍参数"
            % (tag, lv, req, _why))
    # ★ 跳级门（2026-12-04）：不许跳过「未走完的低层」直接做高层。
    #
    # 真臂实测：P0 换库候选一条没试，Claude 直接在 P2 调参收工 ——
    # 层晋升门只拦「走完了还回头」，拦不住「跳过没走完的层」。
    # 逃生口：候选显式写 `skip_level_reason`（理由要可核，不是散文）。
    # ★ 路由授权（2026-12-05）：有可核瓶颈信号时，**引擎自己**把最低可做层
    #   抬到 req —— 这正是「按指标路由」的定义，跳级不再要求候选自写
    #   `skip_level_reason`（那是 agent 自由裁量时的逃生口，和引擎决策无关）。
    #   没有瓶颈信号（kind=unknown）时 `_low` 保持旧语义 → test_escalation.py
    #   的 5 条跳级门用例语义不变。
    _low = _lowest_unfinished_level(card)
    if _blocked:
        _low = ""             # 物理触顶：不再用跳级门拦，交给收尾分支
    elif _kind and _kind != "unknown" and req:
        _low = req
    if _low and lv and not _p0_swap and LEVEL_ORDER.index(lv) > LEVEL_ORDER.index(_low):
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
    # ★ 2026-12-05（业主：必须强制 hip）：只豁免「当前冠军复测 / calibration」。
    _exempt = _language_exempt(card, cand) or _is_p0_swap(cand)
    # ^ P0 换库 = 换实现栈（vendor 库是 HIP 栈）：与 action_class 门同判据豁免；
    #   否则 route=P3 时 lightop/aiter 换库候选永远过不了语言轴。
    if lang_rank(lang) > lang_rank(cur):
        if not _exempt:
            # ★ FIX16（attempt-68 死锁）：拒绝必须带**可执行出路**，否则
            #   「已经无路可走」的卡只能空转（agent 遵守规范、没绕门，是规则没出口）。
            #   出路判据全部在 engine/deadlock.py（一处实现，next/status/CLI 共用）。
            _probe = ("【语言轴】强制换语言：候选 %s 的语言是 %r，最低要求 %r（%s）。"
                      "在候选里声明 `language: %s`（或更高档 %s）并交付对应实现 —— "
                      "**可以直接跳档，不要求逐级**"
                      % (tag, cur or "triton(默认)", lang, why, lang,
                         "/".join(LANG_ORDER[LANG_ORDER.index(lang) + 1:]) or lang))
            _dl = deadlock_mod()
            _exit = None
            if _dl is not None:
                try:
                    _exit = _dl.language_exit(card, tag)
                except Exception as e:                   # noqa: BLE001
                    _failclosed_warn(
                        "escalation.gate_problems",
                        "deadlock.language_exit 失败（%s: %s）—— 退回旧文案"
                        % (type(e).__name__, e))
                    _exit = None
            if _exit is not None:
                _probe = (_probe + "\n【出路（按卡状态自动选，三选一）】"
                          + str(_exit.get("how_to_satisfy") or "")
                          + "\n出路分支=%s；rule_id=%s"
                          % (_exit.get("branch"), _exit.get("rule_id")))
                # 把结构化出口挂到模块级缓存：loop/plan 通过
                # `escalation.language_exit_for(card)` 取同一份（不重算、不漂移）。
                _remember_language_exit(card, _exit)
            probs.append(_probe)
    elif not _exempt and _declared_language_mismatch(card, cand):
        probs.append(
            "【语言轴·声明与实现不符】候选 %s 声明了 language=%r，但实现体仍是 "
            "Triton（没有 hipcc/hip_runtime 等标记）—— 骗语言门不算换语言；"
            "要么交付真 HIP 实现，要么把声明改回 triton（会被语言轴拒）"
            % (tag, cur))
    return probs


def escalation_report(card) -> dict:
    """给 nextstep / 报告用的完整晋升状态（**含物理触顶**）。"""
    card = Path(card)
    _route = _route_level(card)
    req = str(_route.get("level") or "")
    lang, why = required_language(card, req)
    rep = {
        "required_level": req,
        "required_language": lang,
        "language_reason": why,
        "reasons": escalation_reasons(card),
        "physical_ceiling": {"blocked": False, "reason": ""},
        # 瓶颈路由快照（判据 / 允许方向 / 回退链都在里面；下游想按指标施策直接用）
        "route": _route,
    }
    # 物理触顶（传统手段的止损铁律）：触顶后不该再晋级。
    # 判据/阈值单点在 `opt_matrix`（`_opt_matrix()` 懒加载一次），这里只消费。
    try:
        _om = _opt_matrix()
        _b, _w = (_om.ceiling_blocks_escalation(card)
                  if _om is not None else (False, ""))
        rep["physical_ceiling"] = {"blocked": bool(_b), "reason": _w}
        if _b:
            # 触顶：不该再要求换语言/晋级（再往上也是白费）
            rep["required_level"] = ""
            rep["required_language"] = "triton"
            rep["language_reason"] = "物理触顶，不再要求换语言"
    except Exception as e:                                   # noqa: BLE001
        print("[warn] escalation_report: 物理触顶判定失败，按「未触顶」继续："
              "%s: %s" % (type(e).__name__, e), file=sys.stderr)
    return rep
