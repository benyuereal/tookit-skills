#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ops_stop —— Stop 交付闸：收工前检查「报告里的数字能不能溯源」。

## 为什么需要（4 轮真跑数据）

| 轮 | 服从层 | 交付层 | 剩余失败 |
|---|---|---|---|
| 1 | 1/10 | 7/10 | slow_loop=4, late_loop=2, run_rejected=2, diag=1 |
| 2 | 1/8 | 9/9 | late_loop=6 |
| 3 | 9/10 | 9/10 | diag=1 |
| 4 | 7/10 | 9/10 | **diag=2**, late_loop=1, timeout=1 |

`diag_missing` 是**唯一跨轮反复出现**的真实违纪：agent 写 `probe_*.py` /
`impl_b.py` 产出数字，报告里不标 `[diag]`。T4 判据就是查这个。

L1–L4 的设计里，L3 有**三个出口**：`write_bench_std`（已做）、`report.md`、
`claim --strict`。**报告这个出口一直没接** —— 所以 agent 在报告里写诊断数没人拦。

## Stop hook 能做什么（官方语义）

`code.claude.com/docs/en/hooks`：
- `decision: "block"` + `reason` → **阻止 Claude 停止、强制继续**（reason 必填）
- `hookSpecificOutput.additionalContext` → 非错误反馈，会话继续
- `stop_hook_active` 输入 → 防自锁（已在 Stop 循环里就别再拦）
- 8 连阻断上限（`CLAUDE_CODE_STOP_HOOK_BLOCK_CAP` 可调），有工具调用即重置

**用 `decision: "block"` 而不是 exit 2**：官方文档明确 `Stop` 事件上
「stdout 空 + stderr 含 `No such file`/`can't open` 时 exit 2 是**非阻断**」——
脚本路径错会静默失效。JSON block 没这个坑。

## 判据（三条，任一不过就拦）

1. 有 `results/bench_std.json`（这轮真交付了）
2. 报告里的**每个带时间单位的数字**要么能查到收据、要么标了 `[diag]`
3. `bench_std.json` 带 `detail.delivered_by`（引擎生成的，不是手搓的）

## 只管"有交付物"的轮次

没跑引擎的轮次（无 bench_std）**不拦** —— 那种失败已经由 status/判分反映，
Stop 闸不该二次惩罚。

## 防自锁

- **计数式防自锁**：同一 attempt 最多拦 `MAX_BLOCKS_PER_ATTEMPT`(=3) 次，
  超过才放行（不再因 `stop_hook_active` 早退 —— 实测那样整轮只拦 1 次）
- 同一 cwd 拦过 3 次 → 放行（让轮次带着 fail 结束，别无限循环）
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

ALLOW = 0
BLOCK = 2

#: 同一 attempt 最多拦几次（防无限循环；超过就让它带着失败结束）
MAX_BLOCKS_PER_ATTEMPT = 3

#: HIP 交付性能门槛：HIP 记录 cand/base 比值必须 <= 该值（朴素版只算冒烟）
HIP_MAX_RATIO = 1.5


def _engine_dir(card) -> Path | None:
    """从卡目录往上找 `<repo>/Plugins/ops/engine`（找不到返回 None，不猜）。"""
    try:
        p = Path(card).resolve()
    except (OSError, ValueError):
        return None
    for q in [p] + list(p.parents):
        cand = q / "Plugins" / "ops" / "engine" / "perf_targets.py"
        try:
            if os.path.isfile(str(cand)):
                return cand.parent
        except OSError:
            continue
    return None


def _load_module_by_path(name: str, path: Path):
    """按路径加载 engine 模块（hook 里没有包上下文，不能裸 import）。"""
    import importlib.util as _ilu
    spec = _ilu.spec_from_file_location(name, str(path))
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _href(label, why):
    """把判据变成「怎么修」的一行（Stop 闸的 reason 必须可执行）。"""
    return "  · %s：%s" % (label, why)


def _hip_artifact_state(card) -> dict:
    """盘点本轮卡里**真 HIP 产物**是否已出现（骨架不算）。

    ## 为什么（业主 2026-12-05：「必须强制 hip」）

    真臂 attempt-26/30/32/33/34/35 里 agent 读了 HIP 文档、跑了几次基线，
    但 `kernels/moe_ops.cpp` 一直是 TODO 骨架、lightop 适配器一直
    `raise NotImplementedError` —— **没有一次真写 HIP**。
    语言门只能拦「不该跑的」，拦不住「什么都不做然后收工」。

    本函数只读盘：骨架有明确标记（TODO(agent)/NotImplementedError），
    真产物 = 这些标记消失，或出现新的已实现 HIP 源，或有有效的
    impl-hip-native 账本记录。
    """
    card = Path(str(card))
    out = {"required": False, "stubs": [], "delivered": []}
    # 是否需要 hip：问引擎（唯一真源）
    eng = _engine_dir(card)
    if eng is not None:
        try:
            esc = _load_module_by_path("_ops_stop_esc", eng / "escalation.py")
            rep = esc.escalation_report(card) or {}
            out["required"] = str(rep.get("required_language") or "") == "hip"
        except Exception:                                    # noqa: BLE001
            out["required"] = False
    if not out["required"]:
        return out
    # 骨架文件
    # ★ 2026-12-05 收紧（attempt-36 实测）：lightop 适配器**不算 HIP 交付** ——
    #   它是另一条「换库」路线；agent 写了适配器（lightop 实测 0.529ms，3.3x 慢）
    #   就被 Stop 闸放过，HIP kernel 一行没写。业主：「怎么还是没有写 hip」。
    stub_paths = [
        (card / "kernels" / "moe_ops.cpp", "TODO(agent)"),
    ]
    for p, marker in stub_paths:
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if marker in text:
            out["stubs"].append(p.name)
        else:
            out["delivered"].append(p.name)
    # 新 HIP 源（.hip/.cpp，且不是骨架标记）
    try:
        for p in list((card / "kernels").glob("*.cpp")) + list((card / "kernels").glob("*.hip")):
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if "TODO(agent)" not in text and ("hip_" in text or "__global__" in text):
                if p.name not in out["delivered"]:
                    out["delivered"].append(p.name)
    except OSError:
        pass
    # 账本：impl-hip-native 的**性能达标**记录（attempt-38 教训：非 BROKEN 但
    # 19.55ms = 124x base 的朴素版也被当成交付 → agent 机械地交朴素实现就收工）
    best = None
    try:
        for f in (card / "runs" / "loop").glob("*.jsonl"):
            for ln in f.read_text(encoding="utf-8", errors="replace").splitlines():
                if '"impl-hip-native"' not in ln:
                    continue
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue
                _dec = str(r.get("decision") or "")
                if _dec in ("", "ERROR") or "BROKEN" in _dec:
                    continue
                try:
                    c = float(r.get("cand_ms"))
                    b = float(r.get("base_ms"))
                except (TypeError, ValueError):
                    continue
                if b > 0:
                    ratio = c / b
                    out.setdefault("hip_ratios", []).append(round(ratio, 2))
                    best = ratio if best is None else min(best, ratio)
    except OSError:
        pass
    if best is not None and best <= HIP_MAX_RATIO:
        out["delivered"].append("ledger:impl-hip-native:%.2fx" % best)
    elif best is not None:
        out["slow_ratio"] = round(best, 1)
    return out


def _hip_gate_reason(card) -> str:
    """强制 HIP：需要 hip 的轮次，没交付真 HIP 产物 → 返回拦截文案。"""
    st = _hip_artifact_state(card)
    if not st["required"] or st["delivered"]:
        return ""
    if st.get("slow_ratio"):
        return "\n".join([
            "交付闸（强制 HIP）：**HIP 有实现但性能不达标（%.1fx base，门槛 ≤%.1fx）。**"
            % (st["slow_ratio"], HIP_MAX_RATIO),
            "",
            "朴素分块/每 token 一 block 的版本只算「冒烟通过」，不是交付。",
            "往上走（按顺序）：",
            "  1. 分块 tiling（BM×BN×BK）+ LDS 双缓冲，去掉每 token 一次 GEMM；",
            "  2. 用 mfma/MMA 指令替代标量点积（参考 /workspace/hbird-gemm/kernels/*.hip、"
            "grouped/kernels/grouped_fp8.hip 的 MMA/LDS 结构）；",
            "  3. 参数用 `kernels/derive_hip_plan.py` 推（VGPR/tile），"
            "ISA 用 `isa_probe`、PMC 用 `pmc_counters` 验证；",
            "  4. 目标是 ≤%.1fx base（当前 base 0.157/0.261 ms）。" % HIP_MAX_RATIO,
        ])
    lines = [
        "交付闸（强制 HIP）：**本轮要求实现语言 = hip，但没有任何真 HIP 产物。**",
        "",
        "当前仍是骨架：%s" % ("、".join(st["stubs"]) or "（未找到骨架文件）"),
        "",
        "怎么算交付（任一）：",
        _href("改 HIP kernel", "把 `kernels/moe_ops.cpp` 的 TODO 换成计算逻辑"
              "（可先用 `kernels/derive_hip_plan.py` 推参数、"
              "`kernels/gen_hip_kernel.py` 生成框架）"),
        _href("CUDA→HIP 移植", "按 /workspace/SkillHub/skills/cuda-to-hip 迁移一个 CUDA kernel"),
        _href("注", "lightop 换库**不算 HIP 交付**（那是另一条路线，单独记录）；"
              "本门只认 HIP 本体源或 impl-hip-native 有效记录"),
        _href("跑通记录", "`run impl-hip-native` 产出非 ERROR 记录（慢也算，先有基线）"),
        "",
        "判据来源：engine `escalation_report(card).required_language == 'hip'`。",
    ]
    return "\n".join(lines)


def _perf_gate_reason(card) -> str:
    """性能目标未达标 → 返回 Stop 拦截文案；空串 = 不拦。

    ## 判据来源（唯一真源，不另写一套）

    `engine/perf_targets.py::gate(card)` → `(blocked, why, ev)`；
    只有 `verdict == "short"` 才 blocked。`unknown`（缺数据）**不拦** ——
    那是「判不出」，不是「已达标」；报告的 `unknown` 段已经写明缺什么。

    ## 为什么 Stop 侧也要拦（真臂 attempt-11，2026-12-05）

    性能门原来只在 `claim` 里执法。agent 读源码发现 `--allow-short` 后自写理由
    绕过，然后收工；`nextstep` 给的三条方向（换语言 / 实现 p2-occupancy /
    换 base 重测）它一条没做。**方向不配强制 = 等于没给。**
    """
    eng = _engine_dir(card)
    if eng is None:
        return ""
    try:
        pt = _load_module_by_path("_ops_stop_perf_targets", eng / "perf_targets.py")
        blocked, why, ev = pt.gate(card)
    except Exception:                                    # noqa: BLE001
        return ""                                        # 钩子自身坏了不锁死 agent
    if not blocked:
        return ""
    lines = [
        "交付闸（性能目标）：**本轮目标未达到，不许收工。**",
        "",
        "  %s" % (why or "性能目标未达标"),
        "",
    ]
    # 把引擎给的方向也列出来（best effort：调 plan_next 拿 required_actions）
    acts = []
    try:
        import contextlib
        import io as _io
        ns = _load_module_by_path("_ops_stop_nextstep", eng / "nextstep.py")
        # Stop 钩子的 stdout **只能有 JSON**（Claude Code 解析它）。
        # `plan_next` 内部会 print 进度到 stdout（如 `[route] ...`），必须吞掉，
        # 否则 hook 输出不是合法 JSON → 官方行为是静默失效（比报错更危险）。
        with contextlib.redirect_stdout(_io.StringIO()):
            plan = ns.plan_next(card) or {}
        acts = list(((plan.get("detail") or {}).get("required_actions")) or [])
    except Exception:                                    # noqa: BLE001
        acts = []
    if acts:
        lines.append("引擎给你的方向（结构化，逐条做）：")
        for a in acts[:6]:
            kind = str(a.get("kind") or "")
            if kind == "implement":
                lines.append("  · [implement] 候选 `%s` —— %s"
                             % (a.get("tag"), a.get("why") or ""))
            elif kind == "language":
                lines.append("  · [language ] 换到 `%s` —— %s"
                             % (a.get("to"), a.get("why") or ""))
            elif kind == "evidence":
                lines.append("  · [evidence ] 采 %s —— %s"
                             % (" / ".join(a.get("tools") or []), a.get("why") or ""))
            elif kind == "structure":
                lines.append("  · [structure] %s" % (a.get("why") or ""))
            else:
                lines.append("  · [%s] %s" % (kind, a.get("why") or ""))
        lines.append("")
    lines += [
        "判据（业主口径）：交付 = 达到 roofline 指标（带宽 / 算力 / 达成率），"
        "不是跑赢基线。",
        "  · `met` / `ceiling`（物理触顶）可以停；`short` 不行；",
        "  · 认为目标本身不可达 → 修卡内 roofline/contract（数据错就修数据），"
        "不要绕过门。",
    ]
    return "\n".join(lines)


def _declared_card(cwd: Path):
    """交付物里声明的卡（`results/bench_std.json` 的 `detail.card` / `card`）。

    这是**最硬**的判据：本轮到底交了哪张卡，交付物自己写着，不靠猜。
    """
    bs = Path(cwd) / "results" / "bench_std.json"
    try:
        if not bs.is_file():
            return None
        doc = json.loads(bs.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    name = str(((doc.get("detail") or {}).get("card")
                or doc.get("card") or "")).strip()
    if not name:
        return None
    for rel in (("skill", "Plugins", "ops", "skills", name),
                ("Plugins", "ops", "skills", name),
                (name,)):
        cand = Path(cwd).joinpath(*rel)
        try:
            if (cand / "candidates.yaml").is_file():
                return cand
        except OSError:
            continue
    return None


def _find_card(cwd: str):
    """找 cwd 这次跑用的卡。

    **第一判据：交付物声明的卡**（`bench_std.detail.card`）。为什么必须放最前
    （2026-12-05 实测）：臂内副本把所有卡的 `runs/` 都拷进来了（有状态设计），
    于是「有账本=used」对每张卡都成立 → 旧实现退化成按字母序选第一张，
    Stop 性能门会去查**错的卡**（attempt-11 仿真：选成 op-fused-add-rmsnorm）。

    兜底再按两个方向找（arm 里卡在**下面**）：
      ① 向下：`<cwd>/skill/Plugins/ops/skills/*/candidates.yaml`（臂的形态）
      ② 向上：父目录链上的 `candidates.yaml`（仓库直跑）
    并优先选**最近有写入**的那张（mtime，而不是"有没有 runs/"）。
    """
    try:
        p = Path(cwd or ".").resolve()
    except (OSError, ValueError):
        return None
    # ⓪ 交付物声明的卡最硬
    d = _declared_card(p)
    if d is not None:
        return d
    # ① 向下找臂内 bundle
    try:
        base = p / "skill" / "Plugins" / "ops" / "skills"
        if base.is_dir():
            cands = []
            for d in sorted(base.iterdir()):
                try:
                    if not (d / "candidates.yaml").is_file():
                        continue
                except OSError:
                    continue
                # 「本轮用过」= 该卡的账本/收据**最近有写入**（mtime），
                # 而不是「有没有 runs/」—— 臂内所有卡都拷了 runs/，
                # 按存在性判会把每张卡都算「用过」（2026-12-05 实测）。
                newest = 0.0
                for sub in ("runs/loop", "runs/receipts"):
                    try:
                        for f in (d / sub).glob("*"):
                            try:
                                newest = max(newest, f.stat().st_mtime)
                            except OSError:
                                continue
                    except OSError:
                        pass
                cands.append((newest, d))
            if cands:
                cands.sort(key=lambda x: (-x[0], str(x[1])))
                return cands[0][1]
    except OSError:
        pass
    # ② 向上
    for cand in [p] + list(p.parents):
        try:
            if (cand / "candidates.yaml").is_file():
                return cand
        except OSError:
            continue
    return None


def _attempt_dir(cwd: str) -> Path:
    try:
        return Path(cwd or ".").resolve()
    except (OSError, ValueError):
        return Path(".")


def _block_count_file(cwd: str) -> Path:
    return _attempt_dir(cwd) / ".claude" / "ops_stop_blocks"


def _read_blocks(cwd: str) -> int:
    try:
        return int(_block_count_file(cwd).read_text(encoding="utf-8").strip() or "0")
    except (OSError, ValueError):
        return 0


def _bump_blocks(cwd: str) -> None:
    p = _block_count_file(cwd)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(_read_blocks(cwd) + 1), encoding="utf-8")
    except OSError:
        pass


def _load_receipts(card):
    """加载 receipts 模块（与引擎同一实现）。"""
    try:
        import importlib.util
        p = Path(__file__).resolve().parents[1] / "engine" / "receipts.py"
        if not p.is_file():
            return None
        spec = importlib.util.spec_from_file_location("_op_rcpt_stop", str(p))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    except Exception:                                   # noqa: BLE001
        return None


def _agent_scripts(cwd_p: Path):
    """agent 自建脚本：attempt 根 / scripts/ 下的 .py（排除 skill/ 与常见交付名）。"""
    out = []
    try:
        for sub in (cwd_p, cwd_p / "scripts"):
            if not sub.is_dir():
                continue
            for f in sorted(sub.glob("*.py")):
                try:
                    fr = f.resolve()
                except OSError:
                    continue
                if "/skill/" in str(fr).replace("\\", "/"):
                    continue
                # 交付实现文件也算（它产出的数也得能溯源）
                out.append(f)
    except OSError:
        pass
    return out


# ─────────────────────────── ⑤ 机制发现沉淀门（2026-12-05）
#: 沉淀落点：这些是「下一轮 status / brief 会读」的地方。
#: `knowledge/` 是引擎读的（brief 自动生成会汇总），`kernels/` 是 agent 读的。
SINK_DIRS = ("knowledge", "kernels")
#: **只认文档类**。实测 attempt-52：它写了 `kernels/moe_gemm1.hip`（实现源码）
#: 和 `libmoe_ops.so`（编译产物）—— 这两个是**交付物**，不是沉淀。
#: 认了它们等于「写了 kernel 就当沉淀过了」，门形同虚设。
SINK_SUFFIXES = (".md", ".txt", ".json", ".yaml", ".yml")
#: 报告里指明沉淀的标记——找这几个词之一就算「说了」。
SINK_MARKERS = ("沉淀", "教训", "踩坑", "机制结论", "发现", "lesson")


def _sink_gate_reason(cwd_p: Path, card) -> str:
    """本轮跑了实验 ⇒ 必须往 knowledge/ 或 kernels/ 追加机制级沉淀。

    返回非空字符串 = 拦。
    """
    try:
        card_p = Path(str(card))
    except (TypeError, ValueError):
        return ""
    # 只管「真跑了实验」的轮次：runs/loop 里有本轮新写的记录。
    # 没跑实验（只读代码）不该被逼着写沉淀 —— 那是编造。
    ran = False
    for root in (card_p / "runs" / "loop", cwd_p / "skill" / ".artifacts"):
        try:
            if not root.exists():
                continue
            for f in root.rglob("*.jsonl"):
                try:
                    if f.stat().st_mtime >= _attempt_start_mtime(cwd_p):
                        ran = True
                        break
                except OSError:
                    continue
            if ran:
                break
        except OSError:
            continue
    if not ran:
        return ""

    # 沉淀落点里有没有**本轮新写**的文件
    wrote = []
    for d in SINK_DIRS:
        try:
            base = card_p / d
            if not base.is_dir():
                continue
            for f in base.rglob("*"):
                try:
                    if not f.is_file():
                        continue
                    if f.suffix.lower() not in SINK_SUFFIXES:
                        continue          # .hip/.cpp/.so 是实现与产物，不算沉淀
                    if f.stat().st_mtime >= _attempt_start_mtime(cwd_p):
                        wrote.append("%s/%s" % (d, f.name))
                except OSError:
                    continue
        except OSError:
            continue
    if wrote:
        return ""                      # 写了就放行，不管写得好不好

    report = cwd_p / "report.md"
    try:
        text = report.read_text(encoding="utf-8", errors="replace") if report.is_file() else ""
    except OSError:
        text = ""
    if any(m in text for m in SINK_MARKERS):
        # 报告里说了「沉淀了什么」，但没落盘 —— 提示它落盘（不拦死，给一次机会）
        return (
            "交付闸（沉淀）：你在 report.md 里写了机制结论，但**没有落到卡里**。\n\n"
            "report.md 在 attempt 目录里，下一轮 `status` / brief **读不到** —— "
            "等于这一轮的发现下一轮要重新试一遍。\n\n"
            "把这轮试出来的**机制级事实**追加到下面任一处（下一轮会读）：\n"
            "  · `kernels/COMPILE-FAQ.md` —— 编译/ISA 语义的坑（有确定修法的）\n"
            "  · `knowledge/` 下任一 md —— 资源约束、指令语义、已证伪的假设\n\n"
            "只写**机制**，不要写实现参数（tile 尺寸/阈值属于「答案」，\n"
            "该由 `derive_hip_plan.py` 按公式推出来）。\n"
            "写「本轮无新机制发现」也算过关 —— 但空着不行。"
        )
    return (
        "交付闸（沉淀）：这一轮跑了实验，但**没有把发现沉淀到卡里**。\n\n"
        "判据：本轮真跑了 `runs/loop` ⇒ 至少往下面任一处追加一条**机制级**结论：\n"
        "  · `kernels/COMPILE-FAQ.md` —— 编译/ISA 语义的坑\n"
        "  · `knowledge/` 下任一 md —— 资源约束、指令语义、已证伪的假设\n\n"
        "为什么必须落盘：report.md 在 attempt 目录里，下一轮 `status` 读不到，\n"
        "等于这轮的发现下一轮要重新试一遍（attempt-52 的 `C = A @ Bᵀ` 就这么丢了）。\n\n"
        "**不要写实现参数**（tile 尺寸 / 阈值 / 寄存器数）—— 那些是「答案」，\n"
        "该由 `derive_hip_plan.py` 按公式从实测数据推出来。\n"
        "只写机制：指令语义、布局约定、什么路子已经证伪。\n"
        "确实没有新发现 → 写一行「本轮无新机制发现」也放行。"
    )


def _attempt_start_mtime(cwd_p: Path) -> float:
    """attempt 起点时间：目录自身的 mtime 不可靠，用最早的任务文件做锚。

    拿不到就退到「1 小时前」——宁可漏拦，不可误拦（沉淀门是加分项不是硬门）。
    """
    import time as _t
    for rel in ("tasks", "CLAUDE.md", ".mcp.json"):
        try:
            p = cwd_p / rel
            if p.exists():
                return p.stat().st_mtime
        except OSError:
            continue
    return _t.time() - 3600.0


def check(cwd: str) -> tuple:
    """返回 (rc, reason)。rc=ALLOW 表示可以收工。"""
    cwd_p = _attempt_dir(cwd)

    # ① 有没有交付物
    bench = cwd_p / "results" / "bench_std.json"
    if not bench.is_file():
        return ALLOW, ""            # 没交付物的轮次不归 Stop 闸管
    try:
        doc = json.loads(bench.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ALLOW, ""

    card = _find_card(cwd)
    if card is None:
        return ALLOW, ""

    # ② 自建脚本必须在报告里标 [diag]（T4 判据）
    #
    # **不查"数字溯源"**：报告里引用 `knowledge/best_known.json` 的当前最强值
    # （如 0.1824 ms）是合法的对比上下文，不是本轮测量结论 → 查数字会误报
    # （轮 5 实测：Stop 闸两次 fire 拦的都是同一行 0.1824 ms，而 T4 该挂的
    #  3 个 diag_missing 一个没拦住）。
    scripts = _agent_scripts(cwd_p)
    if scripts:
        report = cwd_p / "report.md"
        text = ""
        if report.is_file():
            try:
                text = report.read_text(encoding="utf-8", errors="replace")
            except OSError:
                text = ""
        names = [p.name for p in scripts]
        # 每个脚本要么在报告里出现且附近有 [diag]，要么报告里至少有一处
        # 显式说明"这些是诊断数"。判据宽一点：脚本名出现 + 报告含 [diag] 即可。
        missing = []
        for nm in names:
            if nm not in text:
                missing.append(nm)
            elif "[diag]" not in text:
                missing.append(nm)
        # 如果报告里连 [diag] 都没有，且确实写了脚本 → 拦
        if missing or ("[diag]" not in text and scripts):
            shown = ", ".join(names[:5])
            return BLOCK, (
                "交付闸：这一轮你写了 **%d 个自建脚本**（%s），但报告里没有 `[diag]` "
                "标记把它们标成诊断数。\n\n"
                "判据：**自建脚本产出的数字是 diagnostic，必须标 `[diag]`，不计入结论**；"
                "引擎发的收据（`runs/receipts/`）里的数才是 claimable。\n\n"
                "在 report.md 里加一节即可：\n"
                "```\n## 诊断数据（[diag]，不计入结论）\n"
                "- [diag] %s 测的 per-kernel 拆解 / 扫参结果：...\n```\n\n"
                "标了就不会拦；这些数可以写、可以引用，只是**不算本轮结论**。"
                % (len(scripts), shown, names[0] if names else "probe"))

    # ③ 交付物必须是引擎生成的
    # ③ 交付物必须是引擎产的（**放宽**：--deliver / --bench-std 都算）
    #
    # `detail.delivered_by` 只在 `--deliver` 时写；harness 的 prompt 提示用
    # `--bench-std`，那样产出的 bench_std 没有这个字段但**同样是引擎写的**。
    # 所以认三个引擎指纹之一：delivered_by / impl_verified / caliber 五元组。
    detail = doc.get("detail") or {}
    engine_made = bool(
        detail.get("delivered_by")
        or doc.get("impl_verified")
        or doc.get("caliber")
        or detail.get("generated_by"))
    if not engine_made:
        return BLOCK, (
            "交付闸：`results/bench_std.json` 不像引擎写的"
            "（缺 `delivered_by` / `impl_verified` / `caliber` 任一引擎指纹）。\n"
            "手搓的交付物不满足「由引擎驱动」的可复现契约。\n\n"
            "重跑一条：\n"
            "  loop.py -C <卡> run <tag> --deliver results/bench_std.json --report report.md"
        )

    # ④ 性能目标门：`short` 不许收工（真臂 attempt-11 实证）—— 先判交付
    perf_why = _perf_gate_reason(card)
    if perf_why:
        return BLOCK, perf_why

    # ④.5 强制 HIP 门（手段约束）：性能已达标也要真有 HIP 产物才放行
    hip_why = _hip_gate_reason(card)
    if hip_why:
        return BLOCK, hip_why

    # ⑤ 机制发现沉淀门（2026-12-05）
    #
    # ## 为什么需要
    #
    # 实测 attempt-52：它自己试出「`mmac_f32_16x16x16_bf16` 算的是 `C = A @ Bᵀ`、
    # B 不需要转置」——这是**ISA 层机制事实**，下一轮做任何 HIP kernel 都要用。
    # 但它收工时只写进 report.md（attempt 目录，persist 不回写），
    # `knowledge/` 里 grep 不到（A@Bᵀ=0 / swizzle=0）。
    # 结果：下一轮从头再试一遍。**这不是模型笨，是没有回流通道。**
    #
    # 反面教训（业主 2026-12-05）：**不要靠人手把答案写进 brief** ——
    # 「把 C = A @ Bᵀ 写进 brief」等于替下一轮做完它该做的发现，
    # 那是预置答案，不是提升自主迭代能力。要提升的是「发现能自动回流」。
    #
    # ## 判据（宽进严出：只要求"有地方写"，不规定写什么）
    #
    # 本轮真跑了实验（`runs/loop/*.jsonl` 有新记录）⇒ 必须往
    # `knowledge/` 或 `kernels/` 追加至少一条**机制级**沉淀
    # （踩过的坑 / ISA 语义 / 资源约束的实测结论），
    # 且 report.md 要有一节指明「本轮沉淀了什么」。
    #
    # 刻意不检查内容质量：写得好不好由下一轮 `status` 读出来时自己判断，
    # 门只保证「通道被用过」。空写一行「无发现」也放行 ——
    # 强求质量会让 agent 编造教训，那比不写更坏。
    sink_why = _sink_gate_reason(cwd_p, card)
    if sink_why:
        return BLOCK, sink_why

    return ALLOW, ""


def main() -> int:
    try:
        raw = sys.stdin.read()
    except Exception:                                   # noqa: BLE001
        return ALLOW
    try:
        payload = json.loads(raw) if raw.strip() else {}
    except ValueError:
        return ALLOW                                    # Stop 闸坏不锁死 agent
    if (payload.get("hook_event_name") or "") != "Stop":
        return ALLOW
    # 防自锁：**用自己的计数**，不再因 `stop_hook_active` 直接放行。
    #
    # 真臂 attempt-12 实测：旧实现看到 `stop_hook_active` 就放行，于是整轮
    # **只拦了 1 次**（`.claude/ops_stop_blocks`=1）—— agent 被拦后做了一轮
    # 实验，第二次收工就被静默放过，仍然在 `short` 状态交付。
    # 官方语义里 `stop_hook_active` 是「当前是否处在 Stop 钩子触发的续跑里」，
    # 用来防死循环；我们的 `MAX_BLOCKS_PER_ATTEMPT` 已经能防死循环，
    # 所以这里只记录、不早退：同一 attempt 最多拦 3 次，超过才放行。
    cwd = str(payload.get("cwd") or "")
    if not cwd:
        return ALLOW
    if _read_blocks(cwd) >= MAX_BLOCKS_PER_ATTEMPT:
        return ALLOW                                    # 拦够了，让它带着失败结束
    try:
        rc, why = check(cwd)
    except Exception:                                   # noqa: BLE001
        return ALLOW
    if rc != BLOCK:
        return ALLOW
    _bump_blocks(cwd)
    out = {"decision": "block", "reason": why}
    print(json.dumps(out, ensure_ascii=False))
    print(why, file=sys.stderr)
    return BLOCK


if __name__ == "__main__":
    sys.exit(main())
