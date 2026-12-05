#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""selfdev —— 自研层的共享纪律（吸收纪律 1/2/3/4 + 三状态 + 四角色 + 两证据 + 冠军派生）。

## 为什么单独成模块

7 条吸收纪律里有 4 条落在 `loop.py run` 的**前置校验**上。把它们塞进 4600 行的
loop.py，会让「所有候选的必经之路」长在一个没法单测的文件里。本模块只做一件事：
**把判据写成函数**。loop.py 在 cmd_run 里 import 一次、调两次；diagnose 直接
复用同一份 `layer` 判据。判据只有一份实现（和 scripts/tools/ablate.py 复用
`loop._significant` 是同一条纪律）。

## 与 hygon / V4.1 的对应

| 本模块 | 出处 | 落点 |
|---|---|---|
| `diagnose` | EXECUTION-PLAN §10.3 | layer → tune/structure/换算法/补分析，并翻译成 advance.py 参数 |
| `ROLES` / `guard_role_write` | hygon §3 四种起点 | 冠军只进「当前 best」，绝不碰 oracle/冻结基线 |
| `cost_account_problems` | V4.1 §3.1 | neutral/net_negative → 直接 refuted，**不跑实验** |
| `fusion_check_problems` | V4.1 §3.2 | fusion 五问缺一 → 拒绝跑 |
| `change_scope_problems` | V4.1 §3.4 | 候选声明单个改动名（每次一个变化）|
| `candidate_state` | §10.7 | unconfirmed / not_improved / unverified_methods（+ effective / ineffective）|
| `derive_ablation_evidence` / `derive_paired_verified` | BORROW-R2 §B1 | 断链1 的生产者：从 runs/ablate、runs/paired 派生证据并回填记录 |
| `refutation_evidence_problems` | §10.8.1 | 证否需两条独立证据，或一条 cost_account 流量账 |
| `batch_standings` | REVIEW-3 §3 | 冠军/frontier **从账本派生**，不建第二份真相 |

## 已知硬结论（**不许重复试**；这里是机器判据，不是文档）

1. split-K 三票否决：K=1024 太短；hornetgemm 每 split 需 ≥10 k-pair；
   partial 流量 2sMN4 在 s=2 时 67MB ≫ payload。
2. persistent：本卡实测 **+18.6% 更慢**（359.1 vs 302.3 µs），路线已删。
3. combine 融 gemm2：**持平也输** —— bf16 atomic 20.97MB = 现状 20.97MB（正好持平），
   但 atomic RMW 每字节代价 > 纯 store，还多一次 zeros；fp32 = 54.5MB。
4. A gather 压连续：gemm1 只快 **0.84%**，端到端 **+3.2%**（两条独立证据）。
5. tile/stage/权重转置：6 组全更慢 —— **仅在 grid=40（<1 CTA/CU）前提下**；
   grid<64 时驻留 CTA 数被钉死，换 tile 不改变结构。**先修 grid 再重扫**（§10.1）。
6. opus（aiter.gemm_a16w16_opus）：23.3 TF 且**数值错**。
7. lightop gate-up GEMM：150 µs，比我们慢 **1.57×**。
8. hbird grouped 的 **M_e > 16 不适用**（16 行 tile 会重复读 B）。

前 4/6/7 条机制级否决；第 5 条带边界条件（`guard: grid>=2cta`），所以只有
`cta_per_cu >= 2` 时才允许重扫。
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

_ENGINE_DIR = Path(__file__).resolve().parent
if str(_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(_ENGINE_DIR))     # `-I` 时脚本目录不在 sys.path

from _loader import REPO_ROOT, sibling

def _decisions():
    """判定字符串的唯一解释处（见 engine/decisions.py 的 docstring）。"""
    return sibling("decisions")

# ---------------------------------------------------------------- 决策门

LAYERS = ("implementation", "interface_split", "necessary_work", "measured")

MODE_BY_LAYER = {
    "implementation": "tune",           # 实现多做了工作 → 删掉/调小即可
    "interface_split": "structure",     # 拆分/接口造成 → 改结构（如 grid 形状）
    "necessary_work": None,             # 算法必要工作 → 换算法，explore 帮不上
    "measured": None,                   # 只有实测数 → 先补分析
}

MODE_MEANING = {
    "tune": "同方法、超参不同：批跑并排比，冠军即结论，ablate 拆单项",
    "structure": "不同结构路线：每条路线单独归因，不许混算；候选标 `forge: manual` 由 agent 手写",
}

#: `next_move`：同一 layer 下**下一步该做什么**（§10.3 修正版）。
#: retune=继续调超参（tile/stage/LDS 配比）；restructure=改拆分/接口（如 grid 形状）；
#: change_impl=换实现形态（当前形态的资源配比已被证明上不去，例：降 LDS 抬驻留
#: 但只降 LDS 不够 —— 见 roofline 的 upgrade_path）；change_algorithm=换算法。
NEXT_MOVES = ("retune", "restructure", "change_impl", "change_algorithm")

def json_flag(a) -> bool:
    """loop.py 的 --json 用 dest=json_out；独立 CLI 用 json。两者都认。"""
    return bool(getattr(a, "json_out", False) or getattr(a, "json", False))


def emit_contract(payload) -> None:
    """在 loop.py 的 --json 模式下把契约行写到**真正的 stdout**。

    loop.main() 在 json 模式下把 sys.stdout 重定向到 stderr（日志走 stderr），
    契约行必须经 `__main__._json_line` 写原始 stdout；独立 CLI 运行时直接 print。
    """
    main = sys.modules.get("__main__")
    jl = getattr(main, "_json_line", None)
    if jl is not None:
        jl(json.dumps(payload, ensure_ascii=False, default=str))
    else:
        print(json.dumps(payload, ensure_ascii=False, default=str))


#: diagnose 给出的 advance.py 参数翻译（不自己实现分支调度 —— REVIEW-3 §3）。
def _agent_cmd(rel_script, args=""):
    """给 agent 的命令：脚本路径绝对化（与 loop.py::_agent_cmd 同规则）。

    2026-12-03 真臂实测：裸相对路径在臂里（cwd=attempt-1/）必失败。
    """
    from pathlib import Path as _P
    try:
        root = next((p for p in _P(__file__).resolve().parents if (p / ".git").exists()),
                    _P(__file__).resolve().parents[3])
    except OSError:
        root = _P(".")
    p = root / str(rel_script)
    a = str(args or "").strip()
    return ("python3 -I %s %s" % (p, a)).strip()


ADVANCE_CMD = "python3 -I <skill>/scripts/advance.py --card <卡> --max-rounds 3"  # 模板；真命令用 _agent_cmd()
_DERIVE_CMD = ("python3 -I <skill>/Plugins/ops/skills/op-roofline/derive.py -C <卡> "
               "→ 产出 <卡>/roofline.json（含 binding/layer）")


def roofline_path(card) -> Path:
    return Path(card) / "roofline.json"


def load_roofline(card) -> dict:
    """读 `<卡>/roofline.json`。缺失/坏 JSON → {}（不猜默认值）。"""
    d = sibling("card").read_json(roofline_path(card), {})
    return d if isinstance(d, dict) else {}


def launch_geometry(roof: dict) -> dict:
    """从 roofline.json 取**真实 launch 几何**。

    ⚠️ 2026-12-02 修正：**不要用 `ctas`** —— 它是 block 维口径
    （`nbm1 = cdiv(M*TOPK,BM)+E = 40`），而真实 launch 是
    `launch_ctas = ctas × n_n_tiles = 320`。把 40 当「grid 只用了 62.5% CU」
    会得出「grid_quantization / interface_split」的错误结论；实际 320 CTA / 64 CU
    = 5 waves，机器是满的，瓶颈是 **resident=1 CTA/CU（occupancy）**。
    """
    roof = roof or {}
    ctx = roof.get("context") or {}
    lc = (ctx.get("launch") or {})
    cu = roof.get("cu_count")
    launch_ctas = lc.get("launch_ctas")
    if launch_ctas is None:
        launch_ctas = roof.get("launch_ctas")
    resident = lc.get("resident_cta_per_cu")
    if resident is None:
        resident = roof.get("resident_ctas_per_cu")
    waves = lc.get("waves")
    if waves is None:
        waves = roof.get("waves")
    return {
        "cu_count": cu,
        "launch_ctas": launch_ctas,
        "launch_cta_per_cu": (lc.get("launch_cta_per_cu")
                              if lc.get("launch_cta_per_cu") is not None
                              else roof.get("launch_cta_per_cu")),
        "resident_cta_per_cu": resident,
        "waves": waves,
        "lds_per_cta_kb": lc.get("lds_per_cta_kb"),
        "tile_flat": (ctx.get("tile_flat") if "tile_flat" in ctx
                      else roof.get("tile_flat")),
        "tile_flat_basis": (ctx.get("tile_flat_basis")
                            or roof.get("tile_flat_basis") or ""),
        "block_ctas": roof.get("ctas"),
    }


def derive_layer(roof: dict) -> tuple:
    """按**真实 launch 几何**推 layer（§10.3 修正后的判据）。返回 (layer, why)。

    判据（优先级从上到下）：
      1. measured ≤ compute_floor×1.3          → necessary_work（贴着算力地板）
      2. launch_ctas < cu_count                → interface_split（launch 真的没填满机器）
      3. resident_cta_per_cu < 2 且 waves ≥ 2  → implementation（驻留受限，延迟掩盖不足）
      3b. binding=memory 且 launch 已填满机器   → implementation（纯访存算子的
          固定开销/访存效率问题；前三档是 GEMM 口径，对它永远不成立）
      4. 其它                                   → measured（不归类，先补证据）
    **不读 `ctas`（block 维）判 grid**。
    """
    g = launch_geometry(roof)
    ev = roof.get("binding_evidence") or {}
    measured = roof.get("measured_us") or ev.get("measured_us")
    floor_us = ev.get("compute_floor_us")
    cu = g.get("cu_count")
    if measured is not None and floor_us:
        try:
            if float(measured) <= float(floor_us) * 1.3:
                return "necessary_work", (
                    "measured %.2f µs ≈ compute_floor %.2f µs（≤1.3×）⇒ 剩下的是"
                    "算法必要工作量（换实现/调参到不了更低）" % (float(measured), float(floor_us)))
        except (TypeError, ValueError):
            pass
    if g.get("launch_ctas") is not None and cu:
        try:
            if int(g["launch_ctas"]) < int(cu):
                return "interface_split", (
                    "launch_ctas=%s < CU=%s —— 真实 launch 没填满机器（拆分/网格问题）"
                    % (g["launch_ctas"], cu))
        except (TypeError, ValueError):
            pass
    if g.get("resident_cta_per_cu") is not None:
        try:
            res = float(g["resident_cta_per_cu"])
            waves = float(g.get("waves") or 0)
            if res < 2 and waves >= 2:
                return "implementation", (
                    "launch_ctas=%s ≥ CU=%s（machine 填满，%s waves），但 resident="
                    "%.2f CTA/CU < 2 —— LDS/寄存器把驻留卡住，延迟掩盖不足 ⇒ 当前"
                    "**实现**的资源配比问题（不是拆分/接口）"
                    % (g.get("launch_ctas"), cu, g.get("waves"), res))
        except (TypeError, ValueError):
            pass
    # 4. **纯访存算子**：上面三条是 GEMM 口径（resident<2 = LDS 卡住驻留）。
    #    elementwise/norm 每 CTA 只有几百线程，resident 常有 8-32，那三条永远
    #    不成立 → 落 measured → analyze 永远做不完 → 整条流程断在第二环。
    #    2026-12-04 实测：silu-mul 的 launch_ctas=16384、resident=8、waves=256，
    #    三条全 False，但 binding=memory 已经明确算出来了。
    #    所以补一条：binding 是访存、且机器已填满 ⇒ 问题在**实现**的访存效率
    #    （合并/向量宽度/固定开销），不是拆分、也不是算法必要工作量。
    binding = str(roof.get("binding") or roof.get("bound")
                  or roof.get("cost_bound") or "").strip().lower()
    filled = (g.get("launch_ctas") is not None and cu
              and int(g["launch_ctas"]) >= int(cu))
    if binding == "memory" and filled:
        util = roof.get("util") or (roof.get("result") or {}).get("util")
        fixed_share = (roof.get("fixed_share")
                       or (roof.get("result") or {}).get("fixed_share"))
        detail = "binding=memory"
        if util is not None:
            detail += "、util=%.1f%%" % (float(util) * 100)
        if fixed_share is not None:
            detail += "、固定开销 %.0f%%" % (float(fixed_share) * 100)
        if fixed_share is not None and float(fixed_share) >= 0.25:
            return "implementation", (
                "%s，launch 已填满机器（%s CTA / %s CU）⇒ 时间被**固定开销**"
                "（发射/斜坡）主导，是当前实现的成本结构问题"
                % (detail, g.get("launch_ctas"), cu))
        return "implementation", (
            "%s，launch 已填满机器（%s CTA / %s CU）⇒ 实现层的访存效率问题"
            "（合并/向量宽度/缓存策略）" % (detail, g.get("launch_ctas"), cu))
    return "measured", "没有可判定的 launch 几何（launch_ctas/resident/waves 缺失或矛盾）"


def derive_next_move(layer: str, roof: dict) -> tuple:
    """layer → next_move。返回 (next_move, why)。

    **mode 不在这里定**：lead 2026-12-02 定死「layer=implementation → tune，
    interface_split → structure」，mode 是编排路径；next_move 是**具体下一步**，
    两者分开表达（implementation 下 next_move 可以是 retune 也可以是 change_impl）。

    · implementation + tile/flat 已扫饱和 ⇒ change_impl：继续扫 tile 是把预算花在
      已被证明平的维度上。参照 hygon / registry：让 B 直入 VGPR 不进 LDS、LDS 只装 A，
      把 resident 抬上去 —— **不是**继续调 Triton 的 BK。
    · implementation 未扫饱和 ⇒ retune
    · interface_split ⇒ restructure（改 grid/拆分）
    · necessary_work ⇒ change_algorithm（explore 不适用）
    """
    g = launch_geometry(roof)
    if layer == "necessary_work":
        return "change_algorithm", "贴着算力地板：只能换算法"
    if layer == "interface_split":
        return "restructure", "真实 launch < CU：改 grid 形状/减少拆分交接"
    if layer == "implementation":
        if g.get("tile_flat"):
            return "change_impl", (
                "tile/stage/布局已扫平（%s）⇒ 继续调 tile 不会抬驻留；"
                "换实现形态（降 LDS/换流水）" 
                % (g.get("tile_flat_basis") or "roofline.context.tile_flat=true"))
        return "retune", "实现层还没扫饱和：先调 tile/stage/LDS 配比"
    return None, "layer=measured：先补分析"


#: change_impl 的参照（registry 知识，不是发明）：换形态的方向比「继续降 LDS」更宽。
CHANGE_IMPL_REF = ("参照 registry：hbird 的形态是 **B 直入 VGPR 不进 LDS**、"
                   "LDS 只装 A（16KB）⇒ 可 2-4 CTA/CU；不是把 Triton 的 BK 调小。")


def tried_and_failed(roof: dict) -> list:
    """本卡**已试并失败**的方向（diagnose 最有价值的一段：挡住已死路线）。

    来源全部是 roofline.json 的实测/模型字段，不发明：
      · `context.tile_flat_basis` —— tile/stage/布局扫参全平
      · 文本里出现 BK32 + 2.2% —— 「只降 LDS 抬驻留」的反证
    """
    out = []
    g = launch_geometry(roof)
    if g.get("tile_flat_basis"):
        out.append("tile/stage/布局：" + str(g["tile_flat_basis"]))
    try:
        text = json.dumps(roof, ensure_ascii=False)
    except (TypeError, ValueError):
        text = ""
    if re.search(r"BK\s*=?\s*32|BK32", text) and "2.2" in text:
        out.append("BK32（LDS 32KB，按 LDS 模型**应该**能驻 2 CTA/CU）"
                   "**实测反而慢 2.2%** —— 「只降 LDS 抬驻留」这条已被本卡否定")
    return out


def diagnose(card) -> dict:
    """layer → 编排方式决策门（EXECUTION-PLAN §10.3 修正版 / REVIEW-3 §3）。

    返回 dict：ok / layer / layer_declared / layer_derived / binding /
    next_move / mode / already_tried / why / next_cmd。

    三条硬纪律：
      1. 缺文件、layer 为 null/unknown、layer=measured 一律**不许猜**（hygon：
         「roofline.json 里的 null 代表未知，不是 0，也不是可以默认的值」）。
      2. **真实 launch 几何用 launch.launch_ctas / waves / resident_ctas_per_cu，
         不用 `ctas`**（那是 block 维：40 vs 320，会把结论判反）。
      3. layer 与 launch 几何矛盾时，**以 launch 几何为准**并显式报告矛盾
         （旧版 roofline.json 的 layer 可能是按错误判据写的，不能让它把下游带偏）。
    """
    p = roofline_path(card)
    if not p.is_file():
        # ★ 2026-12-04 修：原来 `"reason"` 在同一个 dict 里写了**两次** ——
        # 前一个是错误码（"missing_file"），后一个是人读说明；后者覆盖前者，
        # 于是 `d["reason"] == "missing_file"` 这个约定**从来没生效过**。
        # 按 DATA-CONTRACT-AUDIT §三① 拆成 `{reason(code), reason_detail}`。
        return {"ok": False, "reason": "missing_file", "layer": None,
                "binding": None, "mode": None, "next_move": None,
                "explore_allowed": False,
                "reason_detail": ("缺 %s —— 分析层没产出，禁止 explore"
                                  "（分母和 layer 都是空的）" % p.name),
                "next_cmd": _DERIVE_CMD}
    d = load_roofline(card)
    if not d:
        return {"ok": False, "reason": "bad_json", "layer": None, "binding": None,
                "mode": None, "next_move": None, "explore_allowed": False,
                "reason_detail": ("%s 读不出 JSON 对象 —— 先修文件再 explore"
                                  % p.name),
                "next_cmd": "cat %s" % p}
    g = launch_geometry(d)
    derived, derived_why = derive_layer(d)
    declared = d.get("layer")
    declared = None if declared in (None, "", "null", "unknown") else str(declared)
    layer_used, mismatch = declared, None
    if declared is None:
        layer_used = derived
    elif derived not in ("measured",) and declared != derived:
        layer_used = derived
        mismatch = ("roofline.json 的 layer=%s 与真实 launch 几何推出的 %s 矛盾"
                    "（%s）—— 以 launch 几何为准" % (declared, derived, derived_why))
    base = {"layer": layer_used, "layer_declared": declared,
            "layer_derived": derived, "layer_why": d.get("layer_why") or derived_why,
            "layer_mismatch": mismatch,
            "binding": d.get("binding") or d.get("bound"),
            "binding_confidence": d.get("binding_confidence"),
            "roofline": str(p),
            "source": d.get("generated_by") or d.get("source") or "roofline.json",
            "measured_us": d.get("measured_us") or
                            (d.get("binding_evidence") or {}).get("measured_us"),
            "launch": g, "cta_per_cu": g.get("launch_cta_per_cu"),
            "already_tried": ([g.get("tile_flat_basis")] if g.get("tile_flat") else [])}
    if layer_used in (None, "", "null", "unknown"):
        base.update(ok=False, reason="layer_unknown", mode=None, next_move=None,
                    explore_allowed=False,
                    reason_detail="roofline.json 的 layer 为空/unknown —— 未知不许猜，先补分析",
                    next_cmd=_DERIVE_CMD)
        return base
    if layer_used not in LAYERS:
        base.update(ok=False, reason="layer_unrecognized", mode=None, next_move=None,
                    explore_allowed=False,
                    reason_detail="layer=%r 不在四值里（%s）—— 先修分析层输出"
                        % (layer_used, "/".join(LAYERS)),
                    next_cmd=_DERIVE_CMD)
        return base
    next_move, nm_why = derive_next_move(layer_used, d)
    # mode 由 layer 定死（lead 2026-12-02）：implementation→tune，
    # interface_split→structure；next_move 是「具体下一步」，与 mode 分开表达。
    mode = MODE_BY_LAYER.get(layer_used)
    base.update(next_move=next_move, next_move_why=nm_why,
                tried_and_failed=tried_and_failed(d),
                binding_confidence=d.get("binding_confidence"),
                withheld_bound=d.get("withheld_bound"))
    if mode is None:
        base.update(ok=False, reason="layer_not_explorable", mode=None,
                    explore_allowed=False, reason_detail=nm_why,
                    next_cmd=_DERIVE_CMD)
        return base
    why = ("layer=%s / next_move=%s ⇒ mode=%s（%s）；%s"
           % (layer_used, next_move, mode, MODE_MEANING[mode], nm_why))
    if d.get("binding_confidence"):
        why += "；binding_confidence=%s" % d["binding_confidence"]
    if d.get("withheld_bound"):
        why += "；not_accounted 非空 ⇒ withheld_bound=true（模型只给方向，不给定量预测）"
    base.update(ok=True, reason="ok", mode=mode, explore_allowed=True,
                reason_detail=why, next_cmd=ADVANCE_CMD)
    if next_move == "change_impl":
        base["next_move_guidance"] = (
            "下一步**不是**继续扫 tile，是换实现形态让 LDS 降下来。" + CHANGE_IMPL_REF)
        base["next_cmd"] = (ADVANCE_CMD + "  （先手写结构路线候选并标 `forge: manual`，"
                            "再让 advance 批跑；不要用 forge 再去扫超参）")
    elif next_move == "retune":
        base["next_move_guidance"] = "调 tile/stage/LDS 配比（一次一个变化，批跑并排比）"
    elif next_move == "restructure":
        base["next_move_guidance"] = "改 grid 形状/减少拆分交接（结构路线单独归因）"
    return base


def mode_mismatch(diag: dict, mode) -> str | None:
    """显式 --mode 与 layer 推导出的模式冲突时返回原因（模式由分析层决定）。"""
    want = diag.get("mode")
    if not mode or want is None:
        return None
    if mode != want:
        return ("--mode %s 与 roofline.json 的 layer=%s 不符（应为 %s）。"
                "模式由分析层决定，不由调用方挑。" % (mode, diag.get("layer"), want))
    return None


# ---------------------------------------------------------------- 四种起点角色

ROLE_ORACLE = "oracle"                     # 数学 oracle：_common.reference()，永不变化
ROLE_BASELINE = "frozen_baseline"          # 冻结测速基线：baselines/impl.py
ROLE_BEST = "confirmed_best"               # 当前已确认 best：账本 ACCEPTED + claim PASS
ROLE_EXPLORING = "exploring_impl"          # 探索中实现：未验证，不进交付

ROLES = {
    ROLE_ORACLE: {
        "what": "数学 oracle（_common.reference()，fp32 逐专家）",
        "mutable": False,
        "rule": "永不变化，正确性唯一锚；候选不许替换它，也不许拿 best 当 oracle 去比正确性",
    },
    ROLE_BASELINE: {
        "what": "冻结测速基线（baselines/impl.py / impl-a）",
        "mutable": False,
        "rule": "冻结；改 benchmark 也要重测基线，不许用候选替换基线后拿新基线算 Δ",
    },
    ROLE_BEST: {
        "what": "当前已确认 best（账本 ACCEPTED + claim PASS 的最好实现）",
        "mutable": True,
        "rule": "可作下一轮起点；只能来自账本，不能由 explore/forge 直接写入",
    },
    ROLE_EXPLORING: {
        "what": "探索中实现（未验证候选）",
        "mutable": True,
        "rule": "不进交付、不进 best；冠军先落这里，跑完 run/claim 才可能升级",
    },
}

_ROLE_FILES = {
    ROLE_ORACLE: ("_common.py",),
    ROLE_BASELINE: ("baselines/impl.py", "baselines/kernels.py"),
}
_ROLE_LABEL = {ROLE_ORACLE: "数学 oracle", ROLE_BASELINE: "冻结测速基线",
               ROLE_BEST: "当前 best", ROLE_EXPLORING: "探索中实现"}


def role_of_path(card, path) -> str:
    try:
        rel = str(Path(path).resolve().relative_to(Path(card).resolve()))
    except (ValueError, OSError):
        return "outside_card"
    rel = rel.replace("\\", "/")
    for role, files in _ROLE_FILES.items():
        for f in files:
            if rel == f or rel.startswith(f.rstrip("/") + "/"):
                return role
    if rel.startswith("best/") or rel.startswith("explore/"):
        return ROLE_EXPLORING
    return "other"


def guard_role_write(card, path) -> list:
    """写路径的角色门。返回问题清单；空 = 可以写。

    hygon §3 的违规示例正是：把当前 best 当 oracle 比正确性、用候选替换 baseline
    后拿新 baseline 算 Δ。这两条在文件层面就是「写了不该写的文件」⇒ 硬门。
    """
    role = role_of_path(card, path)
    if role in (ROLE_ORACLE, ROLE_BASELINE):
        return ["拒绝写 %s：该路径属于「%s」角色（%s）。%s"
                % (path, _ROLE_LABEL[role], role, ROLES[role]["rule"])]
    return []


def role_hashes(card) -> dict:
    """oracle / 冻结基线文件快照。前后比对，证明没被碰过。"""
    out = {}
    for role, files in _ROLE_FILES.items():
        for f in files:
            p = Path(card) / f
            if p.is_file():
                out["%s:%s" % (role, f)] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


# ---------------------------------------------------------------- 已知硬结论

KNOWN_REFUTED = (
    {"keyword": "split-k", "match": r"split[-_]?k",
     "reason": "split-K 三票否决：K=1024 太短；每 split 需 ≥10 k-pair；"
            "partial 流量 2sMN4 在 s=2 时 67MB ≫ payload"},
    {"keyword": "persistent", "match": r"persistent",
     "reason": "persistent 在本卡实测 +18.6% 更慢（359.1 vs 302.3 µs），路线已删"},
    {"keyword": "combine-fusion", "match": r"(combine|gemm2).*(融|fuse|fusion|epilogue)|"
                                          r"(fuse|fusion).*(combine|gemm2)",
     "reason": "combine 融 gemm2 持平也输：bf16 atomic 20.97MB = 现状 20.97MB（正向持平），"
            "但 atomic RMW 每字节代价 > 纯 store，且多一次 zeros；fp32 = 54.5MB"},
    {"keyword": "gather-compact", "match": r"gather.*(compact|连续|contiguous)|"
                                          r"(compact|连续).*gather",
     "reason": "A gather 压连续：gemm1 只快 0.84%、端到端 +3.2%（两条独立证据）"},
    {"keyword": "tile-transpose", "match": r"(tile|stage|transpose|转置).*(tune|扫|sweep)|"
                                           r"(weight|权重).*transpose",
     "reason": "tile/stage/权重转置 6 组全更慢 —— 但只在 grid=40(<1 CTA/CU) 前提下；"
            "先修 grid 再重扫（§10.1）", "guard": "grid>=2cta"},
    {"keyword": "opus", "match": r"\bopus\b",
     "reason": "aiter.gemm_a16w16_opus：23.3 TF 且数值错"},
    {"keyword": "lightop-gate-up", "match": r"lightop.*gate[-_]?up|gate[-_]?up.*lightop",
     "reason": "lightop gate-up GEMM 150 µs，比我们慢 1.57×"},
    {"keyword": "hbird-grouped-large-me", "match": r"hbird.*grouped",
     "reason": "hbird grouped 的 M_e > 16 不适用（16 行 tile 会重复读 B）"},
)


def _cta_per_cu(card):
    """当前**真实 launch** 的 CTA/CU（§10.1 tile 重扫 guard 用）。

    2026-12-02 修正：不能用 roofline 的 `cta_per_cu` —— 那是 block 维口径
    （40/64=0.625），真实 launch 是 320/64=5.0。guard 问的是「grid 是否已 ≥2
    CTA/CU」，必须用 launch 几何；缺失时退回 cta_per_cu 并在 why 里说明。
    """
    if not card:
        return None
    d = load_roofline(card)
    g = launch_geometry(d)
    v = g.get("launch_cta_per_cu")
    if v is None:
        v = d.get("cta_per_cu")
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def known_refuted_problems(cand, card=None) -> list:
    """候选是否撞上已知硬结论。tile 类带 guard：grid 未 ≥2 CTA/CU 时不许重扫。"""
    if not isinstance(cand, dict):
        return []
    text = " ".join(str(cand.get(k) or "") for k in
                    ("id", "direction", "change_scope", "hypothesis", "note",
                     "expected_evidence"))
    out = []
    for k in KNOWN_REFUTED:
        if not re.search(k["match"], text, re.I):
            continue
        if k.get("guard") == "grid>=2cta":
            cta = _cta_per_cu(card) if card else None
            if cta is None:
                out.append("候选撞已知硬结论「%s」：%s；且 roofline.json 没有 cta_per_cu，"
                           "无法证明 grid 已 ≥2 CTA/CU ⇒ 不许重扫" % (k["keyword"], k["reason"]))
            elif cta < 2.0:
                out.append("候选撞已知硬结论「%s」：%s（当前 cta_per_cu=%.2f < 2）"
                           % (k["keyword"], k["reason"], cta))
            continue
        out.append("候选撞已知硬结论「%s」：%s —— 不许重复试" % (k["keyword"], k["reason"]))
    return out


# ---------------------------------------------------------------- 纪律 1/2/4 校验

COST_VERDICTS = ("net_positive", "neutral", "net_negative", "unknown")
COST_KEYS = ("saves", "adds", "fits", "verdict", "basis")
FUSION_QUESTIONS = {
    "saves": "实际能省什么（多个消费者的数据不能全算已消除）",
    "adds": "消费者重算/布局交换/同步/地址计算",
    "fits": "寄存器/LDS/workspace/grid/occupancy 放得下吗",
    "recompute_vs_store": "保存还是重算",
    "concurrency_real": "并发是否真实（双 stream 只测竞争倾向，不算证据）",
}
SKIPPED_REASONS = ("already_selected", "arch_incompatible", "no_trigger",
                   "insufficient_evidence")
STATES = {
    "unconfirmed": "没有新鲜对照（用了历史/账本数）",
    "not_improved": "重复结果落入噪声",
    "unverified_methods": "缺少消融/机制证据",
    # 断链1 接通后新增：ACCEPTED + 可解读的消融/配对证据 ⇒ 方法级结论。
    # 证据不具决定性（缺件 / INCONCLUSIVE）时**仍**回 unverified_methods，
    # 绝不把「没测」升级成「有效」或「无效」。
    "effective": "消融/配对证据判该方法有正贡献",
    "ineffective": "消融/配对证据判该方法无正贡献",
}
# 改动个数的判定：**只认显式列表或分号**（业主 2026-12-02 规格）。
# 句内逗号不拆；`+`/`和` 这类自然语言连接词也不拆 ——
# 实测 `impl-a（Triton 4-kernel + CUDA graph，相对 base 是整条替换）`
# 描述的是**一处**改动，按逗号/加号拆只会把一句正确描述误判成多改动。
_CHANGE_SPLIT = re.compile(r"[;；]")


def _declared(cands) -> dict:
    return {c.get("id"): c for c in (cands.get("candidates") or [])
            if isinstance(c, dict) and c.get("id")}


def _is_baseline(cand) -> bool:
    """基线候选（参照物，不是"改动"）。

    **纪律 1/4/§10.5 对基线不适用**：基线没有"省了什么/改了哪一处"，它就是分母。
    不豁免的话，每张新卡的第一次 `run` 必被拒（实测 2026-12-02 23:00）。
    """
    c = cand or {}
    return (str(c.get("direction") or "") == "baseline"
            or str(c.get("action_class") or "") == "baseline")


def _is_calibration(cand) -> bool:
    return str((cand or {}).get("purpose") or "") == "calibration"


def _change_scope_parts(raw_scope) -> list:
    """按业主规格数 `change_scope` 声明的改动个数（唯一实现处）。

    规格（2026-12-02，业主原话）：**只认显式列表（`[a, b]`）或分号；句内逗号不拆。**

    | 形态 | 改动数 |
    |---|---|
    | `change_scope: [a, b]`（YAML list）| 2 |
    | `change_scope: "a; b"` / `"a；b"`（含分号）| 2 |
    | `change_scope: "改 epilogue store，顺手把 tile 提到 128"`（只有逗号）| 1 |
    | `change_scope: "tile BM=128"`（无分隔符）| 1 |

    列表优先：是 list 就直接按元素数算，**不再对元素做字符串拆分**
    （`["a; b"]` 是 1 个改动，不是 2 个 —— 元素里写的是这一处改动自己的描述）。
    """
    if isinstance(raw_scope, (list, tuple)):
        return [str(p).strip() for p in raw_scope if str(p).strip()]
    text = str(raw_scope or "").strip()
    if not text:
        return []
    return [p.strip() for p in _CHANGE_SPLIT.split(text) if p.strip()]


def _is_forge(cand) -> bool:
    """机器生成的 sweep 变体（advance.forge_next 的产物）。"""
    return bool((cand or {}).get("forge") or (cand or {}).get("forge_evidence"))


def _is_fusion(cand) -> bool:
    kind = " ".join(str((cand or {}).get(k) or "") for k in
                    ("class", "kind", "action_class", "change_scope", "id"))
    return bool(re.search(r"fusion|融", kind, re.I))


def derive_forge_disciplines(cand) -> dict:
    """为 forge 生成的**同方法超参变体**派生纪律字段（lead 批准的 (i)，带三条约束）。

    约束（缺一不可）：
      1. 派生结果一律 `_auto: true`，且 `verdict` **只能是 unknown**
         —— 机器派生的判断不许有「直接判 refuted」的权力。
      2. `_auto` 条目不许进 knowledge/、不许在 report 里当「已验算过成本账」引用
         （消费方按 `cost_account._auto` 识别）。
      3. `expected_evidence` 写实话：「K 组并排、expect=0%（未实测）」，不许伪装预测。
    另外：**fusion 类不许派生** —— 超参扫描不可能产生融合类候选，
    真出现了说明 forge 有问题，直接拒绝（返回 error）而不是自动补。
    """
    if not _is_forge(cand):
        # ★ 2026-12-04 扩：**手工候选也能派生**（业主：新卡不该靠人补四个字段）。
        #
        # 原来只给 forge 候选补，于是人写的候选（vec4-single-pass、lds-tile…）
        # 每一条都要手填 —— 而其中三项本来就能从候选自身的登记信息推出来。
        # 保持同样的三条约束（`_auto: true` + `verdict` 只能是 unknown +
        # 不进 knowledge），只是把覆盖面放大：**派生的是形态，不是判断**。
        #
        # fusion 仍然不派生：它的成本账依赖「融了哪几个 kernel、省几趟 HBM」，
        # 那必须人算，机器编一个不核算的账比缺账更坏。
        if _is_fusion(cand):
            return {}
        # **声称要拿收益的候选不许派生**：`purpose` 不是 calibration 时，这条
        # 候选就是在说「我能更快」—— 那就必须有人算过账（saves/adds/fits）
        # 才准跑。机器编一份不核算的账，比缺账更坏（`test_discipline_gates`
        # 的反面对照正是在守这条：删掉 direction 后三门必须开火）。
        #
        # 只有「没声称收益」的候选才派生：calibration / 无 purpose 的登记占位。
        purpose = str(cand.get("purpose") or "").strip().lower()
        if purpose and purpose not in ("calibration",):
            return {}
        return _derive_generic_disciplines(cand)
    if _is_fusion(cand):
        return {"error": "forge 生成了 fusion 类候选 %r —— 超参扫描不可能产生融合类，"
                         "forge 有问题；拒绝自动派生纪律字段" % cand.get("id")}
    spec = cand.get("forge") or {}
    patch = spec.get("patch") if isinstance(spec, dict) else None
    patch_txt = json.dumps(patch, ensure_ascii=False, sort_keys=True) if patch else "未声明 patch"
    patch_keys = ",".join(sorted(patch)) if isinstance(patch, dict) else ""
    return {
        "cost_account": {
            "saves": {"bytes_saved": None, "kernels_removed": 0, "traffic_pct": 0.0},
            "adds": {"bytes_added": None, "kernels_added": 0,
                     "notes": "同方法超参变体，不改数据流量与 kernel 数"},
            "fits": {"lds_kb": None, "vgpr_est": None, "cta_per_cu": None},
            "verdict": "unknown",
            "basis": "forge 派生（_auto）：仅改超参 %s，不改字节量/kernel 数；"
                     "LDS/VGPR 由 forge 体检给出，不是人工核算" % patch_txt,
            "_auto": True,
        },
        "change_scope": "forge:%s" % (patch_keys or str(cand.get("id"))),
        "expected_evidence": "K 组并排、expect=0%（未实测）",
        "precise_target_evidence": "同一批 runs/loop 记录里各变体的 cand_ms 并排列"
                                   "（base 只测一次，同口径可比）",
        "_derived": ["cost_account", "change_scope", "expected_evidence",
                     "precise_target_evidence"],
    }


def _derive_generic_disciplines(cand) -> dict:
    """手工候选的纪律字段派生：**只写形态，不下判断**。

    能派生的三样，全部来自候选自己已登记的字段：
      · `change_scope` ← 候选的 means / hypothesis / direction；
      · `expected_evidence` / `precise_target_evidence` ← 指向 runs/loop 的可核字段；
      · `cost_account` 的 saves/adds/fits ← 只照抄候选声明的改动形态。

    `verdict` **恒为 unknown**：机器不知道这个改动划不划算，那要人/agent
    实测或推算后才能改成 net_positive / neutral / net_negative。
    这是 `selfdev` 的 `_auto` 规矩（见 `derive_forge_disciplines` 的三条约束）。
    """
    cid = str(cand.get("id") or "")
    # `change_scope` 的判据是「**只认分号/显式列表**为多改动」——那是给
    # 人写的短句定的规格。而 `means` / `hypothesis` 是散文，里面出现分号
    # 只是标点（实测 vec4-single-pass 的 means 有「…减半；尾部…」被判 2 个改动）。
    #
    # 所以派生时**不抄散文**：自己合成一句「只改 <id> 这一处」，
    # 把散文放进 cost_account.saves 供人阅读。人真要拆多改动，就显式写
    # `change_scope: [a, b]` 或 `"a; b"` —— 那时不做派生（字段已存在）。
    existing = str(cand.get("change_scope") or "").strip()
    if existing:
        scope = existing
    else:
        # **绝不带散文片段**：散文里任何一个分号都会被判成分隔符（判据是业主定的
        # 「只认分号/显式列表」）。派生只声明「这是单方向改动」，具体改什么
        # 在 cost_account.saves 里给人读 —— 两个字段的读者不同，不该互相污染。
        scope = "单方向改动：候选 %s（实施时收窄到一处）" % (cid or "?")
    expect = str(cand.get("expect") or "").strip()
    return {
        "cost_account": {
            "saves": "（未核算）本方向的收益形态：%s" % scope,
            "adds": "（未核算）预期新增开销：见 change_scope",
            "fits": "（未核算）资源是否放得下：未验",
            "verdict": "unknown",
            "basis": ("派生（_auto）：只描述候选登记里写明的改动形态，"
                      "未做任何流量/资源核算"),
            "_auto": True,
        },
        "change_scope": scope,
        "expected_evidence": (
            "（未实测）runs/loop 里 tag=%s 的 cand_ms%s" %
            (cid, ("（候选声明 expect=%s）" % expect) if expect else "")),
        "precise_target_evidence": (
            "runs/loop/*.jsonl 里 tag=%s 的 cand_ms 与 base_ms 两列，"
            "且同一行 sig=true / acc_ok=true" % cid),
        "_derived": ["cost_account", "change_scope", "expected_evidence",
                     "precise_target_evidence"],
    }


def _effective_cand(cand) -> tuple:
    """(候选对象, 派生说明)。forge 变体在缺失处补派生字段；fusion 派生直接报错。"""
    derived = derive_forge_disciplines(cand)
    if derived.get("error"):
        return cand, derived
    if not derived:
        return cand, {}
    merged = dict(cand)
    for k, v in derived.items():
        if k.startswith("_"):
            merged.setdefault(k, v)
            continue
        merged.setdefault(k, v)          # 人工已写的字段优先，派生只补缺
    return merged, derived


def cost_account_problems(cands, tags) -> tuple:
    """纪律 1：`cost_account` 必填；neutral/net_negative → 直接 refuted，**不跑实验**。

    返回 (problems, refutations)。refutations 由 loop.py 写进 refuted 段
    （依据 = cost_account.basis），不消耗实验轮次。
    """
    declared = _declared(cands)
    problems, refutations = [], []
    for tag in tags:
        cand, drv = _effective_cand(declared.get(tag) or {})
        if drv.get("error"):
            problems.append(drv["error"])
            continue
        if _is_calibration(cand) or _is_baseline(cand):
            # 校准不声称收益；基线是参照物（不是改动）—— 都不需要成本账
            continue
        ca = cand.get("cost_account")
        if not isinstance(ca, dict):
            problems.append("候选 %s 缺 `cost_account`（纪律 1：先算成本账再试；"
                            "verdict=neutral/net_negative 的候选不消耗实验轮次）" % tag)
            continue
        miss = [k for k in COST_KEYS if k not in ca]
        if miss:
            problems.append("候选 %s 的 cost_account 缺字段 %s（必须有 %s）"
                            % (tag, ", ".join(miss), ", ".join(COST_KEYS)))
            continue
        verdict = str(ca.get("verdict") or "")
        if verdict not in COST_VERDICTS:
            problems.append("候选 %s 的 cost_account.verdict=%r 不合法（只允许 %s）"
                            % (tag, verdict, "/".join(COST_VERDICTS)))
            continue
        if ca.get("_auto") and verdict != "unknown":
            problems.append("候选 %s 的 cost_account 是机器派生（_auto），"
                            "verdict 只能是 unknown —— 派生判断不许有判 refuted 的权力"
                            % tag)
            continue
        basis = str(ca.get("basis") or "").strip()
        if not basis:
            problems.append("候选 %s 的 cost_account.basis 为空 —— 账不能只有结论没有依据"
                            % tag)
            continue
        if verdict in ("neutral", "net_negative"):
            refutations.append({"tag": tag, "verdict": verdict, "reason": basis,
                                "direction": cand.get("direction"),
                                "cost_account": ca})
    return problems, refutations


def fusion_check_problems(cands, tags) -> list:
    """纪律 2：`class: fusion` 的候选，五问缺任一 → 拒绝跑。"""
    declared = _declared(cands)
    problems = []
    for tag in tags:
        cand, drv = _effective_cand(declared.get(tag) or {})
        if drv.get("error"):
            problems.append(drv["error"])
            continue
        if not _is_fusion(cand):
            continue
        fc = cand.get("fusion_check")
        if not isinstance(fc, dict):
            problems.append("候选 %s 是融合类，但缺 `fusion_check` 五问：%s"
                            % (tag, " / ".join(FUSION_QUESTIONS)))
            continue
        miss = [k for k in FUSION_QUESTIONS if not str(fc.get(k) or "").strip()]
        if miss:
            problems.append("候选 %s 的融合五问缺 %s（每一问都必须写实，不许留空）"
                            % (tag, ", ".join(miss)))
    return problems


def change_scope_problems(cands, tags) -> list:
    """纪律 4：候选必须声明**单个**改动名（「每次一个变化」）。

    改动个数由 `_change_scope_parts` 按业主规格判：**只认显式列表或分号**，
    句内逗号不拆（自然语言描述不会被拆分符误伤）。
    """
    declared = _declared(cands)
    problems = []
    for tag in tags:
        cand, drv = _effective_cand(declared.get(tag) or {})
        if drv.get("error"):
            problems.append(drv["error"])
            continue
        if _is_calibration(cand) or _is_baseline(cand):
            continue                          # 基线/校准没有"改了哪一处"
        raw_scope = cand.get("change_scope")
        parts = _change_scope_parts(raw_scope)
        scope = " / ".join(parts)
        if not scope:
            problems.append(
                "候选 %s 缺 `change_scope`（纪律 4：一次只改一个）。\n"
                "  照抄这个形状（写**一处**改动，路径 + 改的是什么）：\n"
                "    - id: %s\n"
                "      change_scope: \"kernels/moe_gemm1.hip：gemm1 的 HIP 原生实现"
                "（BM128/BN128/BK32 双缓冲）\"\n"
                "  写「改了 kernel」这种没有路径的描述会被判缺失 —— "
                "必须能让人定位到具体文件与那一段。"
                % (tag, tag))
            continue
        if len(parts) > 1:
            # ── P6（2026-12-05）：拒绝信息必须给「怎么填」，不只是「不行」──
            #
            # 实测 attempt-52：四道门各拒一次，agent 每次补一个字段再试，
            # 约 10 分钟耗在猜字段上。门本身都是对的（防散弹枪式改动），
            # 但「拒了 + 让你去读文档」对单模型 agent 等于死路。
            #
            # 这里直接给出可照抄的 YAML 片段：拆成几个候选、每个候选的
            # change_scope 写成什么形状。
            problems.append(
                "候选 %s 的 change_scope=%r 声明了 %d 个改动 —— 一次只许一个变化。\n"
                "  怎么改：拆成 %d 个独立候选，各写一行（ablate 会逐个归因）：\n"
                "    - id: %s-a\n"
                "      change_scope: \"kernels/moe_gemm1.hip：gemm1 的 HIP 原生实现\"\n"
                "    - id: %s-b\n"
                "      change_scope: \"baselines/impl-hip-gemm1.py：ctypes 接入冠军链\"\n"
                "  判据：`_change_scope_parts` 只认**显式列表或分号**（句内逗号不拆）。\n"
                "  想保留「一起改」的效果 → 先各自跑通，再用 ablate 归因，"
                "不要在一个候选里写两处。"
                % (tag, scope, len(parts), len(parts), tag, tag))
    return problems


def field_problems(cands, tags) -> list:
    """§10.5 四字段：expected_evidence / precise_target_evidence 必填；
    skipped_reason（跳过更高优先项）与 retry_reason（重试失败方法）条件必填。"""
    declared = _declared(cands)
    problems = []
    for tag in tags:
        cand, drv = _effective_cand(declared.get(tag) or {})
        if drv.get("error"):
            problems.append(drv["error"])
            continue
        if _is_calibration(cand) or _is_baseline(cand):
            # 基线不声称收益，也就没有"预期看到什么证据"
            continue
        for key in ("expected_evidence", "precise_target_evidence"):
            if not str(cand.get(key) or "").strip():
                # P6：这两个字段最容易写错 —— agent 常写成「预期快 20%」，
                # 而那是**预期**不是**证据**。这里直接给两者的区别与可照抄样例。
                if key == "expected_evidence":
                    _eg = ("      expected_evidence: \"PMC 的 SQ_WAIT_INST_LDS 下降、"
                           "geometry.ctas 从 320 提到 >=640（每 CU 驻留 >=2 CTA）\"")
                    _why = ("  `expected_evidence` = **预期看到什么现象**（机制层面，"
                            "可证伪）。不要写「快 20%」——那是结果不是现象。")
                else:
                    _eg = ("      precise_target_evidence: \"runs/loop/*.jsonl 里 "
                           "tag=impl-hip-gemm1 的 cand_ms 对比 base_ms；"
                           "验收线 gemm1 <=0.75x 或整层 <0.15696 ms\"")
                    _why = ("  `precise_target_evidence` = **精确到哪个指标哪一行**"
                            "（可核对的坐标）。不要写「变快」——那是形容词。")
                problems.append(
                    "候选 %s 缺 `%s`（§10.5）。\n%s\n  照抄这个形状：\n"
                    "    - id: %s\n%s"
                    % (tag, key, _why, tag, _eg))
        skipped = cand.get("skipped") or cand.get("skipped_id") or cand.get("skipped_priority")
        if skipped and not str(cand.get("skipped_reason") or "").strip():
            problems.append("候选 %s 跳过了更高优先项 %r，但没写 `skipped_reason`"
                            "（枚举：%s）" % (tag, skipped, "/".join(SKIPPED_REASONS)))
        sr = cand.get("skipped_reason")
        if sr and str(sr) not in SKIPPED_REASONS:
            problems.append("候选 %s 的 skipped_reason=%r 不在枚举里（%s）"
                            % (tag, sr, "/".join(SKIPPED_REASONS)))
        if (cand.get("retry") or cand.get("retry_of")) and \
                not str(cand.get("retry_reason") or "").strip():
            problems.append("候选 %s 是重试（retry_of=%r），但没写 `retry_reason` —— "
                            "重试之前失败的方法必须说清这次为什么不一样"
                            % (tag, cand.get("retry") or cand.get("retry_of")))
    return problems


def precheck_run(card, cands, tags, forced=()) -> dict:
    """`loop.py run` 的纪律前置校验。返回 {problems, refutations, derived}。

    两个 problems/refutations 都空才允许进 bench；refutations 非空时**不跑实验**、
    直接判 refuted（依据写进 refuted 段）。

    副作用（刻意）：记下本进程正在判定的卡目录。`candidate_state` 要在记账那一刻
    生产消融/配对证据（断链1），而它的签名里只有 record 没有 card；loop.py 的
    cmd_run 在进 bench 前**一定**先调本函数（loop.py:3235），所以这里是同一条
    判定链上唯一能拿到 card 的入口。见 `_card_of_record` 的防串卡校验。
    """
    global _EVIDENCE_CARD
    try:
        _EVIDENCE_CARD = Path(card)
    except (TypeError, ValueError):
        _EVIDENCE_CARD = None
    tags = [t for t in tags if t not in set(forced or ())]
    problems, refutations, derived = [], [], {}
    p, r = cost_account_problems(cands, tags)
    problems += p
    refutations += r
    problems += fusion_check_problems(cands, tags)
    problems += change_scope_problems(cands, tags)
    problems += field_problems(cands, tags)
    declared = _declared(cands)
    for tag in tags:
        cand = declared.get(tag) or {}
        problems += known_refuted_problems(cand, card)
        d = derive_forge_disciplines(cand)
        if d and not d.get("error"):
            derived[tag] = sorted(k for k in d if not k.startswith("_") and k not in cand)
    return {"problems": problems, "refutations": refutations, "derived": derived}


# ---------------------------------------------------------------- 证据生产（断链1）

# 背景（2026-12-02 盘点的断链）：`candidate_state` 读 `ablation_evidence` /
# `paired_verified`，但全仓没有生产者 —— 三状态永远停在 `unverified_methods`。
#
# 为什么生产者放在本模块、且由 `candidate_state` 就地调用：
#   · 账本是 loop.py 一次 `append_record(card, _rec)` 落盘的，证据必须**在判定
#     发生的那一点**生产并回填到同一个 dict 里，否则「生产者」又会是另一个
#     没人调的函数（修断链的最容易踩的坑）。
#   · 卡目录只有两个来源：调用方显式传（测试 / advance / CLI 重判），或同一条
#     判定链上 `precheck_run(card, ...)` 记下的上下文（loop.py cmd_run 进 bench
#     前必调）。两者都用 `rec["card"]` 校验同一张卡，防止跨卡串证据。
#   · 判据不在本模块复制：ablate 的 delta/significant/claimable 来自
#     `engine/ablate.py`（其判据又是 `scripts/tools/ablate.py` 的 3×MAD 唯一实现）；
#     paired 的四轮 AB/BA 判定来自 `engine/paired.py::assess`。本模块只做
#     「读产物 → 归纳成 effective/ineffective → 回填字段」，不重算显著性。
_EVIDENCE_CARD = None


def _jsonl_evidence(card, sub):
    """读 `<卡>/runs/<sub>/` 下的 append-only 证据流，返回 [(path, rec), ...]。

    支持 `.jsonl`（ablate/paired 的真实落盘格式）与 `.json`（单条/列表），
    坏行跳过 —— 证据流被人工改坏不该让判定崩掉。
    """
    d = Path(card) / "runs" / sub
    if not d.is_dir():
        return []
    out = []
    for f in sorted(d.glob("*.jsonl")) + sorted(d.glob("*.json")):
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        rows = []
        if f.suffix == ".json":
            try:
                doc = json.loads(text)
            except ValueError:
                continue
            rows = doc if isinstance(doc, list) else [doc]
        else:
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
        for r in rows:
            if isinstance(r, dict):
                out.append((f, r))
    return out


def _rel_to_card(path, card) -> str:
    try:
        return str(Path(path).relative_to(Path(card)))
    except ValueError:
        return str(path)


def derive_ablation_evidence(card, tag) -> dict | None:
    """生产者①：从 `<卡>/runs/ablate/*.jsonl` 派生 `ablation_evidence`。

    取**该 tag（冠军）最新一条**消融记录，归纳成方法级证据：
      · `contributed is True` 的可测项 ⇒ `verdict: effective`（去掉它变慢 = 有正贡献）
      · 只有 `contributed is False` 的可测项 ⇒ `verdict: ineffective`
      · 全部缺件（`attribution_ms: None`）⇒ 返回 None：**「没测」不许当「无效」**，
        调用方保持 `unverified_methods`。
    字段形状（对齐 hygon state.py 的 method 证据，见 BORROW-R2 §B1）：
      {method_id, attribution_ms, noise_floor_ms, verdict, source, ts, changes...}
    `noise_floor_ms` 恒为 None：3×MAD 阈值在 scripts/tools/ablate.py 里用完就丢了，
    记录里没有回存 —— 不编造；显著性以记录的 `significant`/`claimable` 为准。
    """
    tag = str(tag or "")
    if not tag:
        return None
    hits = [(p, r) for p, r in _jsonl_evidence(card, "ablate")
            if str(r.get("champion") or r.get("tag") or "") == tag]
    if not hits:
        return None
    path, rec = hits[-1]                     # 文件序 = append-only，后者更新
    changes = [c for c in (rec.get("changes") or []) if isinstance(c, dict)]
    measured = [c for c in changes
                if c.get("attribution_ms") is not None
                and c.get("claimable") is True and c.get("significant") is True]
    contributed = [c for c in measured if c.get("contributed") is True]
    not_contributed = [c for c in measured if c.get("contributed") is False]
    if contributed:
        best = max(contributed, key=lambda c: float(c.get("attribution_ms") or 0.0))
        verdict = "effective"
    elif not_contributed:
        best = not_contributed[0]
        verdict = "ineffective"
    else:
        return None
    return {
        "method_id": str(best.get("id") or best.get("tag") or ""),
        "attribution_ms": float(best.get("attribution_ms") or 0.0),
        "noise_floor_ms": None,
        "verdict": verdict,
        "significant": bool(best.get("significant")),
        "claimable": bool(best.get("claimable")),
        "champion_tag": tag,
        "champion_ms": rec.get("champion_ms"),
        "script_status": rec.get("status"),
        "measured_n": len(measured),
        "missing_n": rec.get("missing_n"),
        "changes": [{"id": c.get("id"), "attribution_ms": c.get("attribution_ms"),
                     "contributed": c.get("contributed")} for c in changes],
        "source": _rel_to_card(path, card),
        "ts": rec.get("ts"),
        "note": "" if verdict == "effective"
                else "消融可测但无正贡献（contributed=False）",
    }


def derive_paired_verified(card, tag) -> dict | None:
    """生产者②：从 `<卡>/runs/paired/*.jsonl` 派生 `paired_verified`。

    四轮 AB/BA 配对门（`engine/paired.py`）的下游：只有 `assessment.status`
    是 `improved`/`harmful`、且跑满 ≥4 轮才算证据；`inconclusive`/轮次不足
    ⇒ 返回 None（仍 `unverified_methods`）。
    字段形状：{variants, rounds, all_passed, status, verdict, source, ts}。
    """
    tag = str(tag or "")
    if not tag:
        return None
    hits = [(p, r) for p, r in _jsonl_evidence(card, "paired")
            if tag in (str(r.get("candidate") or ""),
                       str(r.get("candidate_variant") or ""))]
    if not hits:
        return None
    path, rec = hits[-1]
    ass = rec.get("assessment") if isinstance(rec.get("assessment"), dict) else {}
    rounds = int(ass.get("rounds_run") or len(rec.get("rounds") or []) or 0)
    status = str(ass.get("status") or "")
    if rounds < 4:
        return None                          # paired.py 自己也拒绝 <4 轮
    if status not in ("improved", "harmful"):
        return None                          # 未过配对门 ≠ 验证过
    all_passed = bool(ass.get("improved"))
    return {
        "variants": [rec.get("control_variant"), rec.get("candidate_variant")],
        "rounds": rounds,
        "all_passed": all_passed,
        "status": status,
        "verdict": "effective" if all_passed else "ineffective",
        "round_speedups": ass.get("round_speedups"),
        "noise_gate_speedup": ass.get("noise_gate_speedup"),
        "control": rec.get("control"),
        "candidate": rec.get("candidate"),
        "source": _rel_to_card(path, card),
        "ts": rec.get("ts"),
    }


def collect_evidence(card, rec) -> dict:
    """把两个证据生产者合起来：返回要回填的字段（没证据就不出现，不写空值）。"""
    if card is None or not isinstance(rec, dict):
        return {}
    tag = str(rec.get("tag") or "")
    out = {}
    if not rec.get("ablation_evidence"):
        ev = derive_ablation_evidence(card, tag)
        if ev:
            out["ablation_evidence"] = ev
    if not rec.get("paired_verified"):
        pv = derive_paired_verified(card, tag)
        if pv:
            out["paired_verified"] = pv
    return out


def evidence_state(rec) -> str | None:
    """消费端：把回填的证据映射成方法级状态（effective / ineffective）。

    优先级：四轮配对（更强的 A/B 口径）> 消融归因。两者矛盾时配对赢。
    证据不 decisive ⇒ None（调用方回 `unverified_methods`）。
    """
    pv = rec.get("paired_verified")
    if isinstance(pv, dict) and pv.get("verdict") in ("effective", "ineffective"):
        return str(pv["verdict"])
    av = rec.get("ablation_evidence")
    if isinstance(av, dict) and av.get("verdict") in ("effective", "ineffective"):
        return str(av["verdict"])
    return None


def _card_of_record(rec, card=None) -> Path | None:
    """为一条记录定位卡目录；定位不到返回 None（不猜、不扫全盘）。

    `rec["card"]` 只有卡名（loop.py 记录就是这么写的），所以只接受两种来源：
    显式入参，或 `precheck_run` 在同一条判定链上记下的上下文 —— 且卡名必须
    与记录一致，否则宁可不生产证据，也不把别的卡的消融记录贴上来。
    """
    if card is not None:
        return Path(card)
    ctx = _EVIDENCE_CARD
    if ctx is None:
        return None
    want = str((rec or {}).get("card") or "")
    if want and Path(ctx).name != want:
        return None
    return Path(ctx)


# ---------------------------------------------------------------- 三状态

def candidate_state(rec, card=None) -> str | None:
    """§10.7 三个正式状态（不只 INCONCLUSIVE）+ 断链1接通后的方法级两态。

    · unconfirmed        没有新鲜对照（base_source=ledger，用了历史/账本数）
    · not_improved       重复结果落入噪声（INCONCLUSIVE / NO_GAIN）
    · unverified_methods 有 ACCEPTED 但缺消融/机制证据
    · effective          ACCEPTED 且消融/四轮配对证据判方法有正贡献
    · ineffective        ACCEPTED 但证据判方法无正贡献
    返回 None = 不落在三状态里（ERROR / 不可测）。

    **副作用（刻意的，断链1）**：能定位到卡目录时，把 `collect_evidence` 派生的
    `ablation_evidence` / `paired_verified` **就地回填进 rec**。loop.py 在
    `run` 的记录路径上调用本函数，回填的字段随同一条 `_rec` 落进账本 —— 这就是
    「生产者接进判定链」而不是「又一个没人调的函数」。没证据时不写任何字段。
    """
    if not isinstance(rec, dict):
        return None
    _card = _card_of_record(rec, card)
    if _card is not None:
        rec.update(collect_evidence(_card, rec))
    if str(rec.get("base_source") or "") == "ledger":
        return "unconfirmed"
    dec = str(rec.get("decision") or "")
    if dec in ("INCONCLUSIVE", "REJECTED_NO_GAIN"):
        return "not_improved"
    if _decisions().is_accepted(dec):
        return evidence_state(rec) or "unverified_methods"
    return None


def state_note(state) -> str:
    return STATES.get(str(state or ""), "")


# ---------------------------------------------------------------- 两证据门

EVIDENCE_TYPES = ("kernel", "e2e", "cost_account", "pmc", "isa", "profile", "source")


def parse_evidence(items) -> list:
    out = []
    for it in items or []:
        s = str(it)
        if ":" not in s:
            out.append(("invalid", s.strip()))
            continue
        typ, _, text = s.partition(":")
        out.append((typ.strip().lower(), text.strip()))
    return out


def refutation_evidence_problems(evidence) -> list:
    """§10.8.1：证否要两条**独立**证据；单一口径的「更慢」不足以 direction-refuted。

    opt 的实际用法：
      · A gather：「单 kernel −0.84%」+「端到端 +3.2%」= 两条独立口径
      · combine 融 gemm2：流量账（cost_account，0 次实验）= 结构性证据，单条即可
    """
    ev = parse_evidence(evidence)
    bad = [x for t, x in ev if t == "invalid"]
    if bad:
        return ["--evidence 格式必须是 `type:text`，收到：%s（合法 type：%s）"
                % ("; ".join(bad), "/".join(EVIDENCE_TYPES))]
    unknown = [t for t, _ in ev if t not in EVIDENCE_TYPES]
    if unknown:
        return ["--evidence 的 type 不合法：%s（合法 type：%s）"
                % (", ".join(unknown), "/".join(EVIDENCE_TYPES))]
    empty = [t for t, x in ev if not x]
    if empty:
        return ["--evidence 的 %s 条内容为空 —— 证据必须能指到具体数/行" % ", ".join(empty)]
    types = {t for t, _ in ev}
    if "cost_account" in types:
        return []
    if len(types) >= 2:
        return []
    if not ev:
        return ["证否必须带 `--evidence`（≥2 条独立证据，或 1 条 cost_account 流量账）。"
                "单一口径的「更慢」不足以否掉一个方向（今天三条无效负结论的直接防护）"]
    # 注意：这段文字里含字面百分号（「单 kernel −0.84%」），
    # 与 `%`-格式化冲突 ⇒ 原先直接 % 会 TypeError，
    # 导致 `direction-refuted` 这条命令**永远抛异常**（2026-12-05 实测）。
    # 改用 f-string，字面 % 不再参与格式化。
    return ["证否只有 %d 条证据（type=%s）—— 需要 ≥2 条**不同口径**的独立证据"
            "（如 kernel:单 kernel −0.84%% + e2e:端到端 +3.2%%），或一条 cost_account"
            " 流量账；单一口径的「更慢」不足以 direction-refuted"
            % (len(ev), "/".join(sorted(types)))]


# ---------------------------------------------------------------- 冠军 / frontier 派生

def _sig(base, cand) -> tuple:
    """(significant, why)。复用 loop._significant（3×max(MAD) 的唯一实现）。

    ⚠️ `loop._significant` 返回 **(significant, ratio, why) 三元组**（它是对
    `loop.judge` 的旧签名适配，见 loop.py:1480）。这里只取第 1/3 项：
    原先直接 return 三元组、调用方按二元组解包 —— `batch_standings` 一旦遇到
    「有冠军 + 有第二名」就 ValueError（2026-12-02 接通 frontier 时实测）。
    之前没暴露是因为 `batch_standings` 全仓 0 调用方。
    """
    fn = _significant_fn()
    if fn is None:
        return False, "加载不到 loop._significant —— 判据缺失时不出结论"
    res = fn({"median_ms": base.get("cand_ms"), "mad_ms": base.get("mad") or 0.0},
             {"median_ms": cand.get("cand_ms"), "mad_ms": cand.get("mad") or 0.0})
    if isinstance(res, tuple) and len(res) >= 2:
        return bool(res[0]), (res[2] if len(res) > 2 else "")
    return bool(res), ""


def _significant_fn():
    """取 3×MAD 判据的唯一实现。

    正常路径：loop.py 是 `__main__`，直接拿它的 `_significant`。
    CLI 路径：`python3 -I engine/selfdev.py` 时 `__main__` 不是 loop，按路径加载
    `engine/loop.py`（模块级只有定义 + `if __name__ == "__main__"` 保护，安全）。
    """
    main = sys.modules.get("__main__")
    fn = getattr(main, "_significant", None)
    if fn is not None:
        return fn
    try:
        return sibling("loop")._significant
    except Exception:                              # noqa: BLE001
        return None


def batch_standings(records, tags) -> dict:
    """从账本派生「本批冠军 + frontier」（REVIEW-3 §3）。

    本函数**只派生不落盘**：`scripts/advance.py::write_frontier` 把「非冠军但
    ACCEPTED」的条目追加进 `<卡>/runs/frontier.jsonl`（索引；账本仍是唯一权威）。

    入参：`records`（runs/loop 的全部记录）、`tags`（本批候选 id / 变体名）。

    返回 **明确状态**，不用 None 含糊：
      · `champion`        有 ACCEPTED，且最小 ms 与第二名**显著**不同
      · `noise_tie`       有多条 ACCEPTED 但差异在噪声内 ⇒ 该用 paired.py 复测
                          （返回 control/candidate 供直接拼命令）
      · `no_accepted`     本批一条 ACCEPTED 都没有
      · `no_records`      本批没有任何带 cand_ms 的记录
    """
    tags = [str(t) for t in (tags or [])]
    latest = {}
    for r in records or []:
        if not isinstance(r, dict) or str(r.get("tag")) not in tags:
            continue
        if r.get("cand_ms") is None:
            continue
        latest[str(r["tag"])] = r                # 记录按文件顺序，后者覆盖前者 = 最新
    if not latest:
        return {"status": "no_records", "tags": tags, "champion": None,
                "frontier": [], "reason": "本批没有任何带 cand_ms 的记录"}
    accepted = {t: r for t, r in latest.items()
                if _decisions().is_accepted(r.get("decision"))}
    frontier = []
    if not accepted:
        for t, r in sorted(latest.items(), key=lambda kv: kv[1]["cand_ms"]):
            frontier.append({"tag": t, "ms": r.get("cand_ms"),
                             "decision": r.get("decision"),
                             "state": r.get("candidate_state"),
                             "delta_vs_champion_ms": None})
        return {"status": "no_accepted", "champion": None, "frontier": frontier,
                "reason": "本批 %d 条记录里没有 ACCEPTED（判定：%s）"
                       % (len(latest),
                          ", ".join("%s=%s" % (t, r.get("decision"))
                                    for t, r in sorted(latest.items())))}
    ranked = sorted(accepted.items(), key=lambda kv: kv[1]["cand_ms"])
    champ_tag, champ = ranked[0]
    tied = []
    for t, r in ranked[1:]:
        sig, why = _sig(champ, r)
        if not sig:
            tied.append({"tag": t, "ms": r.get("cand_ms"), "reason": why})
    for t, r in sorted(latest.items(), key=lambda kv: kv[1]["cand_ms"]):
        if t == champ_tag:
            continue
        frontier.append({"tag": t, "ms": r.get("cand_ms"),
                         "decision": r.get("decision"),
                         "state": r.get("candidate_state"),
                         "delta_vs_champion_ms":
                             (r["cand_ms"] - champ["cand_ms"])
                             if r.get("cand_ms") is not None else None})
    out = {"status": "champion", "champion": {
               "tag": champ_tag, "ms": champ.get("cand_ms"),
               "mad": champ.get("mad"), "decision": champ.get("decision"),
               "base_source": champ.get("base_source"),
               "candidate_state": champ.get("candidate_state")},
           "frontier": frontier, "tags": tags,
           "note": "冠军=本批 ACCEPTED 且 cand_ms 最小；frontier=同批其余记录（都已入账）"}
    if tied:
        # 差异在噪声内 ≠ 冠军确定。要求用 paired.py 复测，而不是挑一个数报出去。
        out["status"] = "noise_tie"
        out["tied"] = tied
        out["paired_cmd"] = (
            "python3 -I Plugins/ops/engine/loop.py -C <卡> paired "
            "--control %s --candidate %s" % (champ_tag, tied[0]["tag"]))
        out["reason"] = ("前两名 %s=%.5fms 与 %s=%.5fms 的差异未过 3×MAD 噪声门 ⇒ 冠军未定；"
                      "用 paired.py 做 4 轮 AB/BA 复测"
                      % (champ_tag, champ["cand_ms"], tied[0]["tag"], tied[0]["ms"]))
    return out


# ---------------------------------------------------------------- 记录发现（CLI 用）

def discover_records(card) -> list:
    """为 CLI 发现账本记录：`--records` 优先 → 卡内 runs/loop → .artifacts 下的运行账本。

    只做**发现**，不做判定。引擎内部消费方（loop.report/next）本来就有 records，
    应直接把列表传进 `batch_standings`，不走这里。
    """
    card = Path(card)
    out = []
    for p in sorted((card / "runs" / "loop").glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    if out:
        return out
    root = REPO_ROOT / ".artifacts"
    for p in sorted(root.glob("*/%s_*/runs/loop/*.jsonl" % card.name)):
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


# ---------------------------------------------------------------- 模板校验

ANALYSIS_SECTIONS = ("当前输入与 kernel", "观察及原件", "候选修改", "预期变化",
                     "推翻假设的结果")
REPORT_ITEMS = ("问题与环境", "热点与瓶颈证据", "为什么这样改", "文件/符号与调用链",
                "最小差异", "正确性矩阵", "未采集性能", "同口径 profile/ISA",
                "失败条件/回退", "三分类交付")


def template_problems(path, kind) -> list:
    """模板结构校验（analysis 五段式 / report 10 项）。缺段 = 结构不完整。"""
    p = Path(path)
    if not p.is_file():
        return ["模板文件不存在：%s" % p]
    text = p.read_text(encoding="utf-8", errors="replace")
    if kind == "report":
        probs = []
        for i, item in enumerate(REPORT_ITEMS, 1):
            if not re.search(r"(?m)^\s*(?:#+\s*)?%d[.、) ]" % i, text) and item not in text:
                probs.append("report 模板缺第 %d 项「%s」" % (i, item))
        return probs
    return [("analysis 模板缺「%s」段" % s) for s in ANALYSIS_SECTIONS if s not in text]


# ---------------------------------------------------------------- 命令实现

def cmd_diagnose(a) -> int:
    """`loop.py -C <卡> diagnose` —— explore/advance 之前的决策门。"""
    card = Path(a.card)
    diag = diagnose(card)
    if json_flag(a):
        emit_contract({"ok": bool(diag.get("ok")), "action": "diagnose",
                       "diagnose": diag})
        return 0 if diag.get("ok") else 2
    print("卡片 %s" % card)
    print("  binding   %s%s" % (diag.get("binding") or "unknown",
                                ("（confidence=%s）" % diag["binding_confidence"])
                                if diag.get("binding_confidence") else ""))
    print("  layer     %s" % (diag.get("layer") or "unknown"))
    if diag.get("layer_why"):
        print("  layer_why %s" % diag["layer_why"])
    if diag.get("layer_mismatch"):
        print("  ⚠ %s" % diag["layer_mismatch"])
    g = diag.get("launch") or {}
    if g:
        print("  launch    launch_ctas=%s / CU=%s（%.2f CTA/CU）/ resident=%s / waves=%s"
              % (g.get("launch_ctas"), g.get("cu_count"),
                 g.get("launch_cta_per_cu") or 0, g.get("resident_cta_per_cu"),
                 g.get("waves")))
        if g.get("block_ctas") is not None:
            print("            （block 维 ctas=%s 只作对账，不是 launch 事实）"
                  % g["block_ctas"])
    if diag.get("measured_us") is not None:
        print("  measured  %.2f µs" % diag["measured_us"])
    print("  source    %s" % diag.get("source"))
    if diag.get("withheld_bound"):
        print("  withheld_bound=true（not_accounted 非空：模型只给方向，不给定量预测）")
    _tried = diag.get("tried_and_failed") or diag.get("already_tried") or []
    if _tried:
        print("  已试并失败（**别再走一遍**）")
        for t in _tried:
            print("    · %s" % t)
    print()
    if diag.get("ok"):
        print("决策：layer=%s → mode=%s（%s）" % (
            diag.get("layer"), diag["mode"], MODE_MEANING[diag["mode"]]))
        print("      next_move=%s" % diag.get("next_move"))
        print("理由：%s" % diag.get("next_move_why", ""))
        if diag.get("next_move_guidance"):
            print("下一步：%s" % diag["next_move_guidance"])
        print("命令：%s" % diag.get("next_cmd"))
        return 0
    print("拒绝跑：%s" % diag.get("reason"))
    print("下一步：%s" % diag.get("next_cmd"))
    return 2


# 本模块是库，**不自带 CLI**（分层约定：engine/ 里唯一允许自带 CLI 的是 loop.py）。
# 人读入口是 `loop.py -C <卡> diagnose`，见 loop.py 的 handler 表。


# 本模块是库，**不自带 CLI**（分层约定：engine/ 里唯一允许自带 CLI 的是 loop.py）。
# 入口是 `loop.py -C <卡> diagnose`，见 loop.py 的 handler 表。

__all__ = [
    "LAYERS", "MODE_BY_LAYER", "MODE_MEANING", "ROLES", "ROLE_ORACLE",
    "ROLE_BASELINE", "ROLE_BEST", "ROLE_EXPLORING", "KNOWN_REFUTED",
    "COST_VERDICTS", "FUSION_QUESTIONS", "SKIPPED_REASONS", "STATES",
    "load_roofline", "diagnose", "launch_geometry", "derive_layer",
    "derive_next_move", "tried_and_failed", "CHANGE_IMPL_REF",
    "NEXT_MOVES", "mode_mismatch", "role_of_path",
    "guard_role_write", "role_hashes", "known_refuted_problems",
    "cost_account_problems", "fusion_check_problems", "change_scope_problems",
    "field_problems", "derive_forge_disciplines", "precheck_run",
    "candidate_state", "state_note", "parse_evidence",
    "derive_ablation_evidence", "derive_paired_verified", "collect_evidence",
    "evidence_state",
    "refutation_evidence_problems", "batch_standings", "discover_records",
    "template_problems", "ANALYSIS_SECTIONS", "REPORT_ITEMS", "cmd_diagnose",
]
