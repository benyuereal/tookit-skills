#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

ALLOW = 0
BLOCK = 2

MAX_BLOCKS_PER_ATTEMPT = 3

HIP_MAX_RATIO = 1.5

def _engine_dir(card) -> Path | None:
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
    import importlib.util as _ilu
    spec = _ilu.spec_from_file_location(name, str(path))
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def _href(label, why):
    return "  · %s：%s" % (label, why)

def _hip_artifact_state(card) -> dict:
    card = Path(str(card))
    out = {"required": False, "stubs": [], "delivered": []}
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
    acts = []
    try:
        import contextlib
        import io as _io
        ns = _load_module_by_path("_ops_stop_nextstep", eng / "nextstep.py")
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
    try:
        p = Path(cwd or ".").resolve()
    except (OSError, ValueError):
        return None
    d = _declared_card(p)
    if d is not None:
        return d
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
                out.append(f)
    except OSError:
        pass
    return out

SINK_DIRS = ("knowledge", "kernels")
SINK_SUFFIXES = (".md", ".txt", ".json", ".yaml", ".yml")
SINK_MARKERS = ("沉淀", "教训", "踩坑", "机制结论", "发现", "lesson")

def _sink_gate_reason(cwd_p: Path, card) -> str:
    try:
        card_p = Path(str(card))
    except (TypeError, ValueError):
        return ""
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
    cwd_p = _attempt_dir(cwd)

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
        missing = []
        for nm in names:
            if nm not in text:
                missing.append(nm)
            elif "[diag]" not in text:
                missing.append(nm)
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

    perf_why = _perf_gate_reason(card)
    if perf_why:
        return BLOCK, perf_why

    hip_why = _hip_gate_reason(card)
    if hip_why:
        return BLOCK, hip_why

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
