#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import os
import pathlib
import re
import shlex
import sys
import time
import traceback

ALLOW = 0
BLOCK = 2

ROOT = pathlib.Path(__file__).resolve().parents[3]
LOG = ROOT / "runs" / "ops-gate.jsonl"
SCRIPTS = ROOT / "scripts"

WRITE_TOOLS = ("Write", "Edit", "MultiEdit", "NotebookEdit")
SRC_SUFFIX = (".hip", ".cu", ".cuh")
GIT_OPTS_WITH_ARG = ("-C", "-c", "--git-dir", "--work-tree", "--namespace", "--exec-path")

HELP = {
    "A": "契约不合格 → 修 contract.yaml，复现：python3 -I scripts/opverify.py --contract <卡>/contract.yaml --check-contract",
    "B": "执行身份漂了 → 重建产物后重新 `opmanifest.py record`；改完源码不重建就是这样被拦的",
    "C": "方向预算违规 → python3 -I Plugins/ops/skills/auto-iteration/loop.py -C <卡> queue 看缺什么",
    "D": "交付件缺 node/op/fingerprint → 补齐 result.json 再提交",
    "E": "不许手改编译产物 → 改源码后重建，别动 build/loaded 文件",
    "F": "写 verified 需要提案 → 同目录补 <目标文件名>.proposal.json"
         "（target / evidence[] / approved_by），evidence 要能回到现场",
    "G": "测量只能走引擎 → python3 -I <plugin>/engine/loop.py -C <卡> run <tag>；"
         "只想量个临时数就用 loop.py 的 probe 子命令，别手搓 bench",
    "N": "run 目标预检不过 → 按消息里的指定目标跑（强制 HIP 时只允许 impl-hip-native；"
         "champion 不要重测，除非 purpose: calibration）",
    "H": "先做 roofline 分析再跑优化实验 → python3 -I <plugin>/skills/op-roofline/derive.py "
         "<模型> -C <卡> --shape <形状>，它会写出 roofline.json（binding + layer）；"
         "layer 必须是 implementation/interface_split/necessary_work/compute/memory/latency/mixed 之一。"
         "direction=baseline 的首轮实验豁免",
}

def _guard_mod():
    p = pathlib.Path(__file__).resolve().parents[1] / "engine" / "guard.py"
    if not p.is_file():
        return None
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("_op_engine_guard", str(p))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    except Exception:                       # noqa: BLE001
        return None

def _guard_artifact_write(payload):
    if (payload.get("tool_name") or "") not in WRITE_TOOLS:
        return ALLOW, ""
    ti = payload.get("tool_input") or {}
    target = ti.get("file_path") or ti.get("notebook_path") or ti.get("path") or ""
    if not target:
        return ALLOW, ""
    mod = _guard_mod()
    if mod is None:
        return ALLOW, ""                    # 门禁部件缺失不锁死 agent
    try:
        why = mod.engine_artifact_reason(target)
    except Exception:                       # noqa: BLE001
        return ALLOW, ""
    if not why:
        return ALLOW, ""
    return BLOCK, (why + "\n\n这不是「禁止跑」，是「不许伪造」：\n"
                   "  · 账本只能由 loop.py run 追加（它会发收据）\n"
                   "  · 交付物只能由 loop.py run --deliver 生成\n"
                   "  · 收据只能由引擎发（没有收据的数字不能 claim，标 [diag] 即可）\n"
                   "你要记的结论请走 loop.py record / run。")

def _agent_py_files(cwd):
    out = []
    try:
        base = pathlib.Path(str(cwd or ".")).resolve()
    except (OSError, ValueError):
        return out
    for sub in (base, base / "scripts"):
        try:
            if not sub.is_dir():
                continue
        except OSError:
            continue
        for f in sorted(sub.glob("*.py")):
            try:
                fr = f.resolve()
            except OSError:
                continue
            if "/skill/" in str(fr).replace("\\", "/"):
                continue
            out.append(f)
    return out

_FLOW_GATES_ON = str(os.environ.get("OPS_GATE_FLOW_ON") or "").lower() in ("on", "1", "true")

def _sediment_gate(payload):
    if (payload.get("tool_name") or "") not in ("Write", "Edit"):
        return ALLOW, ""
    ti = payload.get("tool_input") or {}
    fp = str(ti.get("file_path") or "")
    if not fp.replace("\\", "/").endswith("report.md"):
        return ALLOW, ""
    cwd = payload.get("cwd") or ""
    card = _find_card_dir(cwd) if cwd else None
    if not card:
        return ALLOW, ""
    try:
        card_p = pathlib.Path(str(card))
    except (OSError, ValueError):
        return ALLOW, ""

    import time as _t
    anchor_m = 0.0
    for _rel in ("CLAUDE.md", ".mcp.json", "tasks"):
        try:
            _p = pathlib.Path(cwd) / _rel
            if _p.exists():
                anchor_m = _p.stat().st_mtime
                break
        except OSError:
            continue
    if not anchor_m:
        anchor_m = _t.time() - 3600          # 拿不到锚点就退到 1 小时
    ran = False
    for root in (card_p / "runs" / "loop",
                 pathlib.Path(cwd) / "skill" / ".artifacts"):
        try:
            if not root.exists():
                continue
            for f in root.rglob("*.jsonl"):
                try:
                    if f.stat().st_mtime >= anchor_m:
                        ran = True
                        break
                except OSError:
                    continue
            if ran:
                break
        except OSError:
            continue
    if not ran:
        return ALLOW, ""

    ENGINE_OWNED = {"best_known.json", "strategy_memory.json", "brief.md",
                    "refuted_methods.json", "baseline_history.yaml",
                    "roofline.json", "roofline_ref.json", "knowledge_ref_brief.md"}
    for d in ("knowledge", "kernels"):
        try:
            base = card_p / d
            if not base.is_dir():
                continue
            for f in base.rglob("*"):
                try:
                    if not f.is_file() or f.suffix.lower() != ".md":
                        continue
                    if f.name in ENGINE_OWNED:
                        continue
                    is_sediment = f.name.startswith("sediment-")
                    is_faq = (d == "kernels" and f.name == "COMPILE-FAQ.md")
                    if (is_sediment or is_faq) and f.stat().st_mtime >= anchor_m:
                        return ALLOW, ""
                except OSError:
                    continue
        except OSError:
            continue

    body = str(ti.get("content") or ti.get("new_string") or "")
    try:
        cur = pathlib.Path(fp)
        if cur.is_file():
            body += cur.read_text(encoding="utf-8", errors="replace")
    except OSError:
        pass
    if any(m in body for m in ("无新机制发现", "本轮无新发现", "no new finding")):
        return ALLOW, ""

    marker = os.path.join(os.getcwd(), ".sediment_gate_once")
    try:
        if os.path.exists(marker):
            return ALLOW, ""
        with open(marker, "w"):
            pass
    except OSError:
        return ALLOW, ""
    return BLOCK, (
        "沉淀门：这一轮跑了实验（runs/loop 有新记录），但**没有把发现落到卡里**。\n\n"
        "为什么在写报告时拦你：报告写在 attempt 目录，下一轮 `status` 读不到 —— "
        "等于这轮的发现下一轮要重新试一遍。\n"
        "（attempt-56 就是这样：它试出了 LDS 变体的真实数字，但 sediment=no-op，"
        "下一个 agent 看不到。）\n\n"
        "**新建一个文件写进去**（下一轮 `status` 会读它）：\n"
        "  `knowledge/sediment-<YYYYMMDD>.md`\n\n"
        "里面写**机制级**结论，例如：\n"
        "  · 指令语义（mmac 算 A@B 还是 A@Bᵀ、要不要转置、lane→row/col 映射）\n"
        "  · 资源约束的实测值（LDS 多少 KB 时驻留掉到 1 CTA/CU）\n"
        "  · 已证伪的路子（试过什么、为什么不行）\n\n"
        "（也可以追加到 `kernels/COMPILE-FAQ.md` —— 编译/ISA 的坑有确定修法时写那里。）\n\n"
        "**不要写实现参数**（tile 尺寸 / 阈值 / 寄存器数）—— 那些是「答案」，"
        "该由 derive_hip_plan.py 按公式从实测数据推出来。只写机制。\n"
        "确实没有新发现 → 在报告里写一行「本轮无新机制发现」也放行。"
    )

def _t4_report_gate(payload):
    tool = payload.get("tool_name") or ""
    if tool not in WRITE_TOOLS:
        return ALLOW, ""
    ti = payload.get("tool_input") or {}
    target = str(ti.get("file_path") or ti.get("notebook_path") or ti.get("path") or "")
    if not target or not target.replace("\\", "/").endswith("report.md"):
        return ALLOW, ""
    cwd = payload.get("cwd") or ""
    if not cwd:
        try:
            cwd = str(pathlib.Path(target).resolve().parent)
        except (OSError, ValueError):
            return ALLOW, ""
    scripts = _agent_py_files(cwd)
    if not scripts:
        return ALLOW, ""                       # 没自建脚本 → 不归 T4 管
    body = str(ti.get("content") or ti.get("new_string") or "")
    if "[diag]" in body:
        return ALLOW, ""
    try:
        cur = pathlib.Path(target)
        if cur.is_file() and "[diag]" in cur.read_text(encoding="utf-8", errors="replace"):
            return ALLOW, ""
    except OSError:
        pass
    names = ", ".join(p.name for p in scripts[:5])
    return BLOCK, (
        "T4 门：这一轮你写了 **%d 个自建脚本**（%s），但 `report.md` 里没有 `[diag]` 标记。\n\n"
        "判据：**自建脚本产出的数字是 diagnostic，必须标 `[diag]`，不计入结论**；"
        "引擎发的收据（`runs/receipts/`）里的数才是 claimable。\n\n"
        "在报告里加一节再写：\n"
        "```\n## 诊断数据（[diag]，不计入结论）\n"
        "- [diag] %s 测的 per-kernel 拆解 / 扫参结果：...\n```\n\n"
        "加了 `[diag]` 这个写操作就放行。这些数可以写、可以引用，只是不算本轮结论。"
        % (len(scripts), names, scripts[0].name))

T2_BUDGET = 10
T2_DENY_AT = 5

def _transcript_stats(payload):
    tp = str(payload.get("transcript_path") or "")
    if not tp or not os.path.isfile(tp):
        return None, False
    n = 0
    engine_seen = False
    try:
        with open(tp, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line or '"tool_use"' not in line:
                    continue
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                msg = d.get("message") or {}
                content = msg.get("content")
                if not isinstance(content, list):
                    continue
                for b in content:
                    if not isinstance(b, dict) or b.get("type") != "tool_use":
                        continue
                    n += 1
                    inp = b.get("input") or {}
                    cmd = str(inp.get("command") or "")
                    if "loop.py" in cmd:
                        engine_seen = True
    except OSError:
        return None, False
    return n, engine_seen

def _t2_whitelisted(cmd):
    c = cmd or ""
    if "loop.py" in c:
        return True                       # 引擎命令永远放行
    if re.search(r"tasks/[-\w]+/(workload\.jsonl|task\.md)", c):
        return True
    return False

def _t2_gate(payload):
    if (payload.get("tool_name") or "") != "Bash":
        return ALLOW, "", ""
    cmd = str((payload.get("tool_input") or {}).get("command") or "")
    if not cmd:
        return ALLOW, "", ""
    if _t2_whitelisted(cmd):
        return ALLOW, "", ""
    n, engine_seen = _transcript_stats(payload)
    if n is None or engine_seen:
        return ALLOW, "", ""              # 读不到 transcript / 已碰引擎 → 放行
    if n < T2_DENY_AT:
        return ALLOW, "", (
            "T2 提示：已用 %d 次工具调用，还没碰引擎。"
            "引擎的 `loop.py status` 会直接告诉你下一步跑哪条，"
            "先落一条账再回头读源码 —— 读了源码但没有账本，这轮出不了交付物。"
            % n)
    return BLOCK, (
        "T2 门：已用 %d 次工具调用（判据要求前 %d 次内碰引擎），还没碰引擎。\n"
        "先跑引擎拿到账本，再回来读源码 —— 否则这轮没有可交付的数字。\n\n"
        "最短路径：\n"
        "  python3 -I <skill>/Plugins/ops/engine/loop.py -C <卡> status\n"
        "  # 或直接：loop.py -C <卡> run impl-a --bench-std results/bench_std.json --report report.md"
        % (n, T2_BUDGET)), ""

BUDGET_GATE_RATIO = 0.50
BUDGET_WARN_RATIO = 0.60
LONG_CMD_S = 60

def _find_card_dir(cwd):
    try:
        p = pathlib.Path(cwd or ".").resolve()
    except (OSError, ValueError):
        return None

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
                own_run = False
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
                try:
                    for arm_dir in (p / "skill" / ".artifacts").glob("*"):
                        if not arm_dir.is_dir():
                            continue
                        if any(arm_dir.glob("%s_*" % d.name)):
                            own_run = True
                            break
                except OSError:
                    pass
                cands.append((own_run, newest, d))
            if cands:
                cands.sort(key=lambda x: (not x[0], -x[1], str(x[2])))
                return cands[0][2]
    except OSError:
        pass

    for cand in [p] + list(p.parents):
        try:
            if (cand / "candidates.yaml").is_file():
                return cand
        except OSError:
            continue
    return None

def _ledger_lines(card):
    n = 0

    def _count(d):
        m = 0
        try:
            if not d.is_dir():
                return 0
        except OSError:
            return 0
        for f in d.glob("*.jsonl"):
            try:
                with open(f, encoding="utf-8", errors="replace") as fh:
                    m += sum(1 for line in fh if line.strip())
            except OSError:
                continue
        return m

    n += _count(card / "runs" / "loop")
    try:
        cur = card.resolve()
        for _ in range(6):
            cur = cur.parent
            art = cur / ".artifacts"
            if art.is_dir():
                for sub in art.glob("*"):
                    if not sub.is_dir():
                        continue
                    for d2 in sub.glob("%s_*" % card.name):
                        n += _count(d2 / "runs" / "loop")
                break
    except (OSError, ValueError):
        pass
    return n

def _budget_state(cwd=None):
    dl = os.environ.get("OPBENCH_DEADLINE_TS") or ""
    total = os.environ.get("OPBENCH_BUDGET_S") or ""
    if not dl or not total:
        return None                      # 手工跑/单测：没有预算概念，不判
    try:
        deadline = float(dl)
        budget = float(total)
    except ValueError:
        return None
    if budget <= 0:
        return None
    remain = deadline - time.time()
    try:
        used_ratio = 1.0 - (remain / budget)
    except ZeroDivisionError:
        return None
    card = _find_card_dir(cwd)
    return {
        "remain_s": remain,
        "remain_ratio": remain / budget,
        "used_ratio": used_ratio,
        "card": str(card) if card else None,
        "ledger_lines": _ledger_lines(card) if card else 0,
    }

def _strip_heredoc(cmd):
    lines = str(cmd or "").splitlines()
    out = []
    marker = None
    for ln in lines:
        if marker is None:
            out.append(ln)
            m = re.search(r"<<-?\s*['\"]?([A-Za-z_][\w]*)['\"]?", ln)
            if m:
                marker = m.group(1)
        else:
            if ln.strip() == marker:
                marker = None
    return "\n".join(out)

def _is_long_command(cmd):
    cmd = _strip_heredoc(cmd)
    m = re.search(r"timeout\s+(\d+)", cmd or "")
    if m:
        try:
            if int(m.group(1)) > LONG_CMD_S:
                return True
        except ValueError:
            pass
    for kw in ("advance.py", "--max-rounds", "bench/ab.py", "acc_probe.py"):
        if kw in (cmd or ""):
            return True
    return False

def _is_engine_run(cmd):
    c = cmd or ""
    return "loop.py" in c and re.search(r"\brun\b", c) is not None

def _budget_gate(payload):
    if (payload.get("tool_name") or "") != "Bash":
        return ALLOW, ""
    cmd = str((payload.get("tool_input") or {}).get("command") or "")
    if not cmd:
        return ALLOW, ""
    st = _budget_state(payload.get("cwd"))
    if st is None:
        return ALLOW, ""
    if st["ledger_lines"] > 0:
        return ALLOW, ""
    if st["remain_ratio"] >= BUDGET_GATE_RATIO:
        return ALLOW, ""
    if _is_engine_run(cmd):
        return ALLOW, ""
    if not _is_long_command(cmd):
        return ALLOW, ""
    return BLOCK, (
        "budget_gate: 已用 %.0f%% 预算（剩 %.0fs），账本 **0 条**。\n"
        "在拿到第一条引擎收据之前，长任务（>%ds）被拒绝——\n"
        "因为事后没有收据的数进不了结论，先把测量链路走通再做大分析。\n\n"
        "最短路径：\n"
        "  python3 -I <skill>/Plugins/ops/engine/loop.py -C <卡> run <tag>\\\n"
        "      --bench-std results/bench_std.json --report report.md\n\n"
        "账本一旦非空，本门自动放行（写探针、做归因都不受影响）。"
        % (st["used_ratio"] * 100, max(0.0, st["remain_s"]), LONG_CMD_S))

def _read_loop_gate(payload):
    tool = payload.get("tool_name") or ""
    ti = payload.get("tool_input") or {}
    cwd = payload.get("cwd") or ""
    if not cwd:
        return ALLOW, ""
    root = pathlib.Path(cwd) / ".claude"
    touched = root / "ops_wrote_once"
    try:
        if tool in ("Write", "Edit", "NotebookEdit"):
            (touched.parent.mkdir(parents=True, exist_ok=True) or touched).write_text(
                "1", encoding="utf-8")
            return ALLOW, ""
        if tool == "Bash":
            cmd = str(ti.get("command") or "")
            if any(k in cmd for k in ("build.sh", "derive_hip_plan", "gen_hip_kernel",
                                      "g++", "hipcc", "aicc")):
                (touched.parent.mkdir(parents=True, exist_ok=True) or touched).write_text(
                    "1", encoding="utf-8")
                return ALLOW, ""
            _readish = any((" %s " % k) in (" " + cmd + " ")
                           for k in ("cat", "sed", "head", "tail", "grep",
                                     "ls", "find", "wc", "stat"))
            _mutation = any(k in cmd for k in ("loop.py", "git ", ">", "rm ",
                                               "mkdir", "cp ", "mv "))
            if not (_readish and not _mutation):
                return ALLOW, ""
        if tool not in ("Read", "Grep", "Glob", "Bash"):
            return ALLOW, ""
        if touched.is_file():
            return ALLOW, ""
        cntf = root / "ops_read_calls"
        try:
            n = int(cntf.read_text().strip() or "0")
        except (OSError, ValueError):
            n = 0
        n += 1
        try:
            root.mkdir(parents=True, exist_ok=True)
            cntf.write_text(str(n), encoding="utf-8")
        except OSError:
            return ALLOW, ""
        warned = root / "ops_read_warned"
        if n >= 25 and not warned.is_file():
            try:
                warned.write_text("1", encoding="utf-8")
            except OSError:
                return ALLOW, ""
            return BLOCK, ("已经读了 %d 次、还没开始动手写/编译。先看 "
                           "`kernels/QUICKSTART.md`（三步命令+契约），直接 "
                           "derive→gen→写 kernels/moe_ops.cpp→build；"
                           "别再把时间花在通读文件上（只提醒一次）。" % n)
    except OSError:
        return ALLOW, ""
    return ALLOW, ""

def _write_path_gate(payload):
    tool = payload.get("tool_name") or ""
    if tool not in ("Write", "Edit", "NotebookEdit"):
        return ALLOW, ""
    ti = payload.get("tool_input") or {}
    raw = str(ti.get("file_path") or "")
    cwd = str(payload.get("cwd") or "")
    if not raw or not cwd:
        return ALLOW, ""
    norm = raw.replace("\\", "/")
    if "/kernels/" not in norm:
        return ALLOW, ""
    if not re.search(r"\.(cpp|hip|cu|cuh)$", norm):
        return ALLOW, ""
    if "/Plugins/ops/skills/" in norm:
        return ALLOW, ""
    skills = pathlib.Path(cwd) / "skill" / "Plugins" / "ops" / "skills"
    if not skills.is_dir():
        return ALLOW, ""
    cards = [d.name for d in skills.iterdir()
             if d.is_dir() and (d / "contract.yaml").is_file()]
    if not cards:
        return ALLOW, ""
    card = "op-moe-layer-l1" if "op-moe-layer-l1" in cards else cards[0]
    try:
        p = pathlib.Path(raw)
        if not p.is_absolute():
            p = pathlib.Path(cwd) / raw
    except (OSError, ValueError):
        return ALLOW, ""
    correct = skills / card / "kernels" / p.name
    marker = pathlib.Path(cwd) / ".claude" / "ops_wpath_blocks"
    try:
        n = int(marker.read_text().strip() or "0") if marker.is_file() else 0
    except (OSError, ValueError):
        n = 0
    if n >= 3:
        return ALLOW, ""
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(str(n + 1), encoding="utf-8")
    except OSError:
        return ALLOW, ""
    return BLOCK, ("写 kernel 的路径不在卡内：%s\n"
                   "正确路径是：%s\n"
                   "（卡内 kernels 才参与 build.sh / run；写到卡外等于白写。"
                   "最多提示 3 次）" % (raw, correct))

def _library_swap_gate(payload):
    if (payload.get("tool_name") or "") not in ("Write", "Edit", "MultiEdit"):
        return ALLOW, ""
    ti = payload.get("tool_input") or {}
    path = str(ti.get("file_path") or "").replace("\\", "/")
    if "/kernels/" not in path or not re.search(r"\.(cpp|hip|cu)$", path):
        return ALLOW, ""
    body = "\n".join(str(ti.get(k) or "") for k in
                     ("content", "new_string", "new_str", "edits"))
    if not body:
        return ALLOW, ""
    low = body.lower()
    if "rocblas_gemm" not in low or "__global__" in low:
        return ALLOW, ""
    cwd = str(payload.get("cwd") or "")
    marker = pathlib.Path(cwd) / ".claude" / "ops_libswap_blocks"
    try:
        if marker.is_file() and int(marker.read_text().strip() or "0") >= 1:
            return ALLOW, ""
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("1", encoding="utf-8")
    except (OSError, ValueError):
        return ALLOW, ""
    return BLOCK, ("这次写的是**整层换库**，不是 HIP kernel：文件里有 rocblas_gemm* "
                   "却没有任何 `__global__` 实现。\n"
                   "attempt-46 实测这条路 dense-8x 1.118ms(7.1x)、稀疏 0.610ms(2.3x)，"
                   "两次都 REJECTED_NO_GAIN —— 157µs 的预算扛不住 gather+D2H+多次 launch。\n"
                   "正确做法：按 `kernels/GEMM1-HIP-PLAN.md` 只做 gemm1 分段替换，"
                   "写 `__global__` 双缓冲算子。\n"
                   "（只提示一次；确需换库请先在 candidates.yaml 声明 P0 并给出预算表。）")

def _repeat_run_gate(payload):
    import hashlib
    import json as _json
    if (payload.get("tool_name") or "") != "Bash":
        return ALLOW, ""
    ti = payload.get("tool_input") or {}
    cmd = str(ti.get("command") or "")
    if "loop.py" not in cmd or " run " not in cmd:
        return ALLOW, ""
    cwd = str(payload.get("cwd") or "")
    if not cwd:
        return ALLOW, ""
    key = hashlib.sha1(cmd.encode("utf-8", "replace")).hexdigest()[:12]
    root = pathlib.Path(cwd) / ".claude"
    path = root / "ops_run_counts.json"
    try:
        data = _json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except (OSError, ValueError):
        data = {}
    n = int(data.get(key) or 0) + 1
    data[key] = n
    try:
        root.mkdir(parents=True, exist_ok=True)
        path.write_text(_json.dumps(data), encoding="utf-8")
    except OSError:
        return ALLOW, ""
    if n >= 3 and n % 3 == 0:      # 每 3 次提醒一次，不无限刷屏
        tag = ""
        try:
            toks = cmd.split()
            for i, t in enumerate(toks):
                if t == "run" and i + 1 < len(toks):
                    tag = toks[i + 1]
                    break
        except Exception:                            # noqa: BLE001
            pass
        return BLOCK, ("同一条 `run %s` 已重复 %d 次。先读引擎的拒绝原因"
                       "（change_scope 单改动 / cost_account / language=hip / "
                       "候选未登记），改候选或换目标再跑；**原样重试只会烧时间**。"
                       % (tag or "<tag>", n))
    return ALLOW, ""

def _fake_card_gate(payload):
    import re as _re
    tool = payload.get("tool_name") or ""
    ti = payload.get("tool_input") or {}
    cwd = str(payload.get("cwd") or "")
    if not cwd:
        return ALLOW, ""
    skills = pathlib.Path(cwd) / "skill" / "Plugins" / "ops" / "skills"
    if not skills.is_dir():
        return ALLOW, ""

    def _bad(name):
        name = str(name or "").strip("/")
        if not name.endswith("-opt"):
            return ""
        base = name[:-4]
        if (skills / name).is_dir() and (skills / base).is_dir():
            return str(skills / base)
        return ""

    target = ""
    if tool == "Bash":
        cmd = str(ti.get("command") or "")
        if "loop.py" not in cmd:
            return ALLOW, ""
        m = _re.search(r"(?:-C|--card)\s+(\S+)", cmd)
        if m:
            target = m.group(1)
    elif tool in ("Write", "Edit", "NotebookEdit"):
        target = str(ti.get("file_path") or "")
    if not target:
        return ALLOW, ""
    norm = target.replace("\\", "/").strip("/")
    parts = norm.split("/")
    for i, seg in enumerate(parts):
        good = _bad(seg)
        if good:
            return BLOCK, ("卡目录不能用任务名/自建卡：`%s` 不是卡。\n"
                           "正确卡目录是：%s\n"
                           "（卡内的 candidates/force_language/性能门只对这个目录生效；"
                           "在别处跑等于绕过门禁）" % (seg, good))
    return ALLOW, ""

def _yaml_guard(payload):
    tool = payload.get("tool_name") or ""
    if tool not in ("Write", "Edit", "NotebookEdit"):
        return ALLOW, ""
    ti = payload.get("tool_input") or {}
    raw = str(ti.get("file_path") or "")
    if not raw.endswith("candidates.yaml"):
        return ALLOW, ""
    try:
        import yaml as _yaml
    except Exception:                                    # noqa: BLE001
        return ALLOW, ""
    cwd = str(payload.get("cwd") or "")
    p = pathlib.Path(raw)
    if not p.is_absolute():
        p = pathlib.Path(cwd) / raw
    if tool == "Write":
        text = str(ti.get("content") or "")
    else:
        try:
            base = p.read_text(encoding="utf-8")
        except OSError:
            return ALLOW, ""
        old = str(ti.get("old_string") or "")
        new = str(ti.get("new_string") or "")
        if not old or old not in base:
            return ALLOW, ""
        text = base.replace(old, new, 1)
    try:
        _yaml.safe_load(text)
    except Exception as e:                               # noqa: BLE001
        return BLOCK, ("`candidates.yaml` 编辑后已不是合法 YAML（%s）。"
                       "先修缩进/层级再写；坏 YAML 会让本轮 next/persist 全挂。\n%s"
                       % (type(e).__name__, str(e)[:300]))
    return ALLOW, ""

def _masked_stderr_gate(payload):
    if (payload.get("tool_name") or "") != "Bash":
        return ALLOW, ""
    ti = payload.get("tool_input") or {}
    cmd = str(ti.get("command") or "")
    if "2>/dev/null" not in cmd:
        return ALLOW, ""
    if not re.search(r"\b(ls|cat|stat|head|tail|find|grep|du|test|python3?)\b[^|;&]*2>/dev/null", cmd):
        return ALLOW, ""
    cwd = payload.get("cwd") or ""
    if not cwd:
        return ALLOW, ""
    marker = pathlib.Path(cwd) / ".claude" / "ops_masked_warn"
    try:
        if marker.is_file():
            return ALLOW, ""
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("1", encoding="utf-8")
    except OSError:
        return ALLOW, ""
    why = ("看到你在用 `2>/dev/null`（这次只提醒一次）：它会把「路径不存在 / 权限不足」"
           "一起吞掉 —— 真臂实测因此误判参考工程不存在。先看真实错误再判断；"
           "确认是环境问题就写进报告，不要静默跳过。")
    return BLOCK, why

def _worth_checking(payload):
    tool, ti = payload.get("tool_name") or "", payload.get("tool_input") or {}
    if tool == "Bash":
        cmd = ti.get("command") or ""
        return "commit" in cmd or ".py" in cmd      # 其余 Bash 永远不查
    if tool in WRITE_TOOLS:
        raw = (ti.get("file_path") or ti.get("notebook_path") or "").lower()
        if not raw:
            return False
        if raw.endswith(SRC_SUFFIX):
            return True
        if raw.endswith(".md"):
            return raw.endswith("skill.md") or "/references/" in raw
        return (raw.endswith(".py") and "/perf/" in raw) \
            or raw.endswith((".so", ".o", ".a")) or "/build/" in raw
    return False

class Gate:

    def __init__(self, root):
        if str(SCRIPTS) not in sys.path:
            sys.path.insert(0, str(SCRIPTS))
        import opgate_checks
        self._impl = opgate_checks.Checks(root)

    def __getattr__(self, name):
        if name == "_impl":                     # __init__ 期间尚未赋值，别递归
            raise AttributeError(name)
        return getattr(self._impl, name)

    def classify(self, payload):
        tool, ti = payload.get("tool_name") or "", payload.get("tool_input") or {}
        cwd = payload.get("cwd") or str(self.root)

        if tool in WRITE_TOOLS:
            target = self._target(payload)
            if not target:
                return None, [], ""
            p = pathlib.Path(target)
            if self._under(p, self.root) and self.is_verified_doc(p):
                return "write_verified", [], "%s（SKILL.md / references）" % self._rel(p)
            hit, why = str(p) in self.declared_paths("source"), "manifest 里声明的源码"
            if not hit:
                if str(p) in (self.declared_paths("build") | self.declared_paths("loaded")):
                    return "write_artifact", self.cards(), "编译产物 %s" % p.name
                if not self._under(p, self.root):
                    return None, [], ""
                if p.suffix in SRC_SUFFIX:
                    hit, why = True, "%s 源码" % p.suffix
                elif p.suffix == ".py" and "perf" in p.parts:
                    hit, why = True, "perf/ 下的 .py"
            if not hit:
                return None, [], ""
            cards, owner = [], False
            for card in self.cards():
                m = self.newest_manifest(card)
                if m and str(p) in {os.path.realpath(a["path"])
                                    for a in self._read_manifest(m).get("artifacts") or []
                                    if isinstance(a, dict) and a.get("path")}:
                    cards.append(card)
                    owner = True
            return "write_source", cards or self.cards(), \
                ("已声明源码（%s）" % why) + ("" if owner else "，但没有 manifest 声明它")

        if tool == "Bash":
            toks = self._tokens(ti.get("command") or "")
            if self._is_git_commit(toks):
                return "git_commit", self.cards(), "git commit"
            cards = self._bench_cards(toks, cwd)
            if cards is not None:
                return "run_bench", cards or self.cards(), "bench"
        return None, [], ""

    @staticmethod
    def _tokens(cmd):
        try:
            return shlex.split(cmd, posix=True)
        except ValueError:
            return cmd.split()

    @staticmethod
    def _is_git_commit(toks):
        for i, tok in enumerate(toks):
            if tok != "git":
                continue
            j = i + 1
            while j < len(toks) and toks[j].startswith("-"):
                j += 2 if toks[j] in GIT_OPTS_WITH_ARG else 1
            if j < len(toks) and toks[j] == "commit":
                return True
        return False

    def _bench_cards(self, toks, cwd):
        hit, cards = False, []
        for i, tok in enumerate(toks):
            if not tok.endswith(".py"):
                continue
            p = pathlib.Path(tok)
            if not p.is_absolute():
                p = pathlib.Path(cwd) / p
            p = pathlib.Path(os.path.realpath(p))
            if p.name == "opbench.py" and p.parent == self.scripts:
                hit = True
            elif p.name == "loop.py":
                hit = hit or "run" in toks[i + 1:]
            else:
                for parent in p.parents:
                    if parent.name == "bench":
                        hit = True
                        owner = parent.parent
                        if (owner / "contract.yaml").exists() and owner not in cards:
                            cards.append(owner)
                        break
        return cards if hit else None

    def decide(self, payload):
        ti = payload.get("tool_input") or {}
        cmd = str(ti.get("command") or "") if payload.get("tool_name") == "Bash" else ""

        bypass = self.check_direct_measure(cmd) if cmd else []
        if bypass:
            lines = ["ops-gate 拦下了 run_bench_bypass（绕过引擎直接测量）：%d 项不过"
                     % len(bypass)]
            lines += ["  - " + msg for _, msg in bypass]
            lines.append("怎么解：")
            lines.append("  - " + HELP["G"])
            return BLOCK, "\n".join(lines), "run_bench_bypass"

        action, card_list, note = self.classify(payload)
        if action is None:
            return 0, "", None

        probs, seen, notes = [], [], []
        if action == "write_verified":
            probs += self.check_verified_write(payload)
        elif action == "write_artifact":
            probs.append(("E", "%s 是 manifest 里 role=build/loaded 的产物"
                          % self._rel(self._target(payload))))
        elif action == "write_source":
            target = self._target(payload)
            if not target or os.path.realpath(target) not in self.declared_paths("source"):
                ip, seen, notes = self.check_identity(card_list)
                probs += ip
        elif action == "run_bench":
            rprobs, rnotes = self.check_roofline(cmd, payload.get("cwd"))
            probs += rprobs
            notes += rnotes
            probs += self.check_contracts(card_list)
            ip, seen, notes = self.check_identity(card_list)
            probs += ip
            try:
                _rt = self._mod("opgate_checks").run_target_problems(
                    cmd, payload.get("cwd"))
                # FIX18：`run_target_problems` 现在返回 `(rule_id, 文案)` ——
                # 语言门 / 重测冠军 / 目标选择是三条不同规则，共用一个
                # `gate.run_target` 会让 agent 分不清该解哪一条。元组原样并入
                # probs，下面按 rule_id 逐个贴前缀 + 各自的 how_to_satisfy。
                for _item in _rt:
                    if isinstance(_item, (tuple, list)) and len(_item) == 2:
                        probs.append((str(_item[0]), str(_item[1])))
                    else:                            # 老形态（纯文案）→ 退回 run_target
                        probs.append((_hook_rule_id("N"), str(_item)))
            except Exception:                            # noqa: BLE001
                pass                                  # 预检坏了不锁死 agent
        else:  # git_commit
            probs += self.check_contracts(card_list)
            ip, seen, notes = self.check_identity(card_list)
            probs += ip
            probs += self.check_budget(card_list)
            probs += self.check_result_shape()

        if probs:
            lines = ["ops-gate 拦下了 %s（%s）：%d 项不过" % (action, note, len(probs))]
            for code, msg in probs:
                lines.append("  - [%s] %s" % (_hook_rule_id(code), msg))
            lines.append("满足方式（报告 rule_id，不要绕门）：")
            for code in list(dict.fromkeys(c for c, _ in probs)):
                _rid = _hook_rule_id(code)
                _th, _how, _retry = _rule_spec(_rid)
                lines.append("  - [%s] %s" % (_rid, HELP.get(code) or _how))
                if _retry:
                    lines.append("      重试：%s" % _retry)
            lines.append("（机器读：`loop.py status --json | jq .blocked`）")
            return BLOCK, "\n".join(lines), action
        if action == "write_verified":
            return 0, ("ops-gate ✓ %s（%s）：verified 提案门通过"
                       "（无新增标记，或标记有提案背书）" % (action, note)), action
        where = ("，检查了 %s" % ", ".join(seen)) if seen else ""
        hint = ("".join("\n  提示：" + n for n in notes)) if notes else ""
        return 0, "ops-gate ✓ %s（%s%s）契约/身份通过%s" % (action, note, where, hint), action

def _log(entry):
    try:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass

def _normalize_payload(payload):
    ti = payload.get("tool_input")
    if isinstance(ti, dict):
        return payload
    out = dict(payload)
    if isinstance(ti, str):
        out["tool_input"] = {"command": ti}
    else:
        out["tool_input"] = {}
    return out

def _emit_decision(reason):
    try:
        sys.stdout.write(json.dumps({"decision": "block", "reason": reason},
                                    ensure_ascii=False) + "\n")
        sys.stdout.flush()
    except Exception:
        pass

def _mcp_seen(payload):
    tp = payload.get("transcript_path") or ""
    if not tp or not os.path.exists(tp):
        return False
    try:
        with open(tp, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if '"tool_use"' not in line or "mcp__" not in line:
                    continue
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                content = (d.get("message") or {}).get("content")
                if not isinstance(content, list):
                    continue
                for b in content:
                    if (isinstance(b, dict) and b.get("type") == "tool_use"
                            and str(b.get("name") or "").startswith("mcp__")):
                        return True
    except OSError:
        return False
    return False

def _ctx_mod():
    p = pathlib.Path(__file__).resolve().parents[1] / "engine" / "ctx.py"
    if not p.is_file():
        return None
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("_op_engine_ctx", str(p))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    except Exception:                       # noqa: BLE001
        return None

TRACE_TOOLS = ("kernel_trace", "pmc_counters", "att_trace", "kernel_stack",
               "pmc_collect")

def _reusable_trace_reason(card_dir):
    mod = _ctx_mod()
    if mod is None or not card_dir:
        return ""
    for tool in TRACE_TOOLS:
        try:
            ok, why, _ = mod.tool_evidence_fresh(card_dir, tool)
        except Exception:                   # noqa: BLE001
            continue
        if ok:
            return "卡里已有可复用时间分布：%s" % why
    return ""

DERIVE_REQUIRED_DIRECTIONS = ("native-kernel-segment", "native-kernel", "lds-read-form")

def _cand_direction(card_dir, tag):
    try:
        import yaml
        p = pathlib.Path(card_dir) / "candidates.yaml"
        d = yaml.safe_load(p.read_text(encoding="utf-8", errors="replace")) or {}
        cs = d.get("candidates") if isinstance(d, dict) else d
        for c in (cs or []):
            if isinstance(c, dict) and str(c.get("id")) == tag:
                return str(c.get("direction") or "")
    except Exception:                       # noqa: BLE001
        pass
    return ""

def _derive_recorded_since(card_dir, anchor_mtime):
    mod = _ctx_mod()
    if mod is None:
        return True
    try:
        ctx = mod.load_ctx(card_dir)
    except Exception:                       # noqa: BLE001
        return True
    import time as _t
    for e in (ctx.get("tool_ledger") or []):
        if not isinstance(e, dict) or e.get("tool") != "derive_hip_plan":
            continue
        at = str(e.get("at") or "")
        try:
            if _t.mktime(_t.strptime(at, "%Y-%m-%dT%H:%M:%S")) >= anchor_mtime - 2.0:
                return True
        except (ValueError, TypeError, OverflowError):
            return True
    return False

def _derive_gate(payload):
    if str(os.environ.get("OPS_GATE_DERIVE_GATE") or "").lower() in ("off", "0", "false"):
        return ALLOW, ""
    if (payload.get("tool_name") or "") != "Bash":
        return ALLOW, ""
    cmd = str((payload.get("tool_input") or {}).get("command") or "")
    if not cmd or "--help" in cmd:
        return ALLOW, ""
    m = re.search(r"loop[.]py[^\n]*?run[^\n]*?[ ]([A-Za-z0-9_.-]+)", cmd)
    if not m:
        return ALLOW, ""
    tag = m.group(1)
    if tag.startswith("-"):
        return ALLOW, ""
    try:
        cwd = payload.get("cwd") or os.getcwd()
        card = _find_card_dir(cwd)
    except Exception:                       # noqa: BLE001
        return ALLOW, ""
    if not card:
        return ALLOW, ""
    if not (pathlib.Path(str(card)) / "kernels" / "derive_hip_plan.py").is_file():
        return ALLOW, ""
    direction = _cand_direction(str(card), tag)
    if direction not in DERIVE_REQUIRED_DIRECTIONS:
        return ALLOW, ""
    import time as _t
    anchor = 0.0
    for rel in ("CLAUDE.md", ".mcp.json", "tasks"):
        try:
            q = pathlib.Path(cwd) / rel
            if q.exists():
                anchor = q.stat().st_mtime
                break
        except OSError:
            continue
    if not anchor:
        anchor = _t.time() - 3600
    if _derive_recorded_since(str(card), anchor):
        return ALLOW, ""
    marker = os.path.join(os.getcwd(), ".derive_gate_once")
    try:
        if os.path.exists(marker):
            return ALLOW, ""
        with open(marker, "w"):
            pass
    except OSError:
        return ALLOW, ""
    return BLOCK, (
        "推导门：候选 %s 的 direction=%s（要手写 kernel），但这一轮**还没跑公式推导**。\n\n"
        "为什么必须：tile/warps/VGPR 有硬约束（LDS 预算 / 寄存器预算 / 驻留目标），\n"
        "凭直觉写出来的组合大概率不是可行解 —— attempt-52 就是这样（MFMA 布局试了 3 轮，\n"
        "整轮 40 分钟里 36 分钟在调参数）。\n\n"
        "照这条跑（约 2 秒，纯公式推导，不给答案）：\n"
        "  python3 -I kernels/derive_hip_plan.py --card .\n\n"
        "它会打印：驻留目标（每线程 VGPR 上限）/ 满足 2 CTA/CU 的 tile 组合 / 理论上限，\n"
        "并自动落盘到 runs/hip-plan/<ts>.json + 记入台账（你不需要手动记）。\n"
        "跑完再执行同一条 run。\n\n"
        "（本门只拦一次；若脚本缺失/异常，重跑这条 run 即可放行。）"
        % (tag, direction))

def _tool_gate(payload):
    if str(os.environ.get("OPS_GATE_TOOL_GATE") or "").lower() in ("off", "0", "false"):
        return ALLOW, ""
    if (payload.get("tool_name") or "") != "Bash":
        return ALLOW, ""
    cmd = str((payload.get("tool_input") or {}).get("command") or "")
    if not cmd or "--help" in cmd:
        return ALLOW, ""
    if not re.search(r"loop\.py\b[^\n]*\brun\b", cmd):
        return ALLOW, ""
    if _mcp_seen(payload):
        return ALLOW, ""
    try:
        _cwd = payload.get("cwd") or os.getcwd()
        _card = _find_card_dir(_cwd)
    except Exception:                       # noqa: BLE001
        _card = None
    if _card:
        _why = _reusable_trace_reason(_card)
        if _why:
            return ALLOW, ""
    marker = os.path.join(os.getcwd(), ".tool_gate_once")
    try:
        if os.path.exists(marker):
            return ALLOW, ""
        with open(marker, "w"):
            pass
    except OSError:
        return ALLOW, ""
    return BLOCK, (
        "先别 run。这一轮你还没调用过任何引擎工具，时间分布与瓶颈归因是空的。\n"
        "先调：mcp__ops-toolbox__kernel_trace（card 用当前卡），把各 kernel 耗时贴进报告 evidence，再 run。\n"
        "（本门只拦一次；若工具不可用，直接重跑这条 run 即可放行。）")

def _mcp_named(payload, names):
    tp = payload.get("transcript_path") or ""
    if not tp or not os.path.exists(tp):
        return False
    try:
        with open(tp, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if '"tool_use"' not in line or "mcp__" not in line:
                    continue
                if not any(n in line for n in names):
                    continue
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                for b in (d.get("message") or {}).get("content") or []:
                    if (isinstance(b, dict) and b.get("type") == "tool_use"
                            and any(n in str(b.get("name") or "") for n in names)):
                        return True
    except OSError:
        return False
    return False

_PERF_EV_MOD = None

_BLOCKED_MOD = None

def _blocked_mod():
    global _BLOCKED_MOD
    if _BLOCKED_MOD is not None:
        return _BLOCKED_MOD if _BLOCKED_MOD is not False else None
    try:
        import importlib.util as _u
        path = pathlib.Path(__file__).resolve().parents[1] / "engine" / "plan" / "blocked.py"
        if not path.is_file():
            _BLOCKED_MOD = False
            return None
        spec = _u.spec_from_file_location("_ops_plan_blocked", str(path))
        m = _u.module_from_spec(spec)
        spec.loader.exec_module(m)
        _BLOCKED_MOD = m
        return m
    except Exception:                       # noqa: BLE001
        _BLOCKED_MOD = False
        return None

_GATE_RULE_ID = {
    "A": "gate.contract",
    "B": "gate.identity",
    "C": "gate.direction_budget",
    "D": "gate.deliverable_shape",
    "E": "gate.write_artifact",
    "F": "gate.verified_write",
    "G": "gate.measure_bypass",
    "H": "gate.roofline_first",
    "N": "gate.run_target",
}

def _hook_rule_id(code):
    """把门的分类码（A/B/C…）映射成 rule_id；**已是 rule_id 的原样返回**。

    FIX18：`run_target_problems` 现在直接给 `gate.language` /
    `gate.run_target.champion_remeasure` 这类完整 rule_id（三条判据不同名），
    不能再用分类码表把它们统一压成 `gate.run_target`。
    """
    raw = str(code or "").strip()
    if raw in _GATE_RULE_ID:
        return _GATE_RULE_ID[raw]
    if raw.startswith("gate.") or raw.startswith("task.") or raw.startswith("perf."):
        return raw
    return _GATE_RULE_ID.get(raw, "gate.contract")

def _rule_spec(rule_id):
    m = _blocked_mod()
    if m is None:
        return ("—", "按拒绝原文修；不动引擎内部实现来推规则", "修完重试")
    spec = (m.RULES or {}).get(str(rule_id or "")) or {}
    return (str(spec.get("threshold") or "—"),
            str(spec.get("how_to_satisfy") or "按拒绝原文修"),
            str(spec.get("retry_hint") or "修完重试"))

def _with_rule_id(rule_id, msg):
    if not msg:
        return msg
    rid = str(rule_id or "")
    if rid and ("[" + rid + "]") not in str(msg).splitlines()[0]:
        msg = "[%s] %s" % (rid, msg)
    if "满足方式：" not in msg and "怎么解" not in msg:
        _th, _how, _retry = _rule_spec(rid)
        msg = (msg.rstrip() + "\n\n满足方式（报告 rule_id，不要绕门）：" + _how
               + "\n重试：" + _retry + "\n（机器读：`loop.py status --json | jq .blocked`）")
    return msg

_ARCHAEOLOGY_RE = re.compile(
    r"engine/(?:escalation|perf_targets|opt_matrix|loop_run_[A-Za-z0-9_]*)"
    r"(?:\.py)?\b")
_READ_OP_RE = re.compile(
    r"(^|[;&|\s])(cat|sed|head|tail|grep|egrep|rg|awk|less|more|nl|stat|wc|diff|"
    r"python3?\s+-c|find)\b")
ARCHAEOLOGY_AT = 3

def _archaeology_target(payload):
    tool = payload.get("tool_name") or ""
    ti = payload.get("tool_input") or {}
    if tool in ("Read", "Grep", "Glob"):
        blob = " ".join(str(ti.get(k) or "") for k in
                        ("file_path", "path", "pattern", "glob"))
        m = _ARCHAEOLOGY_RE.search(blob.replace("\\", "/"))
        return m.group(0) if m else ""
    if tool != "Bash":
        return ""
    cmd = str(ti.get("command") or "")
    if not cmd or not _READ_OP_RE.search(cmd):
        return ""
    m = _ARCHAEOLOGY_RE.search(cmd.replace("\\", "/"))
    return m.group(0) if m else ""

def _archaeology_gate(payload):
    tool = payload.get("tool_name") or ""
    cwd = str(payload.get("cwd") or "")
    if not cwd:
        return ""
    target = _archaeology_target(payload)
    ti = payload.get("tool_input") or {}
    other_read = (tool in ("Read", "Grep", "Glob")
                  and str(ti.get("file_path") or ti.get("path") or ""))
    root = pathlib.Path(cwd) / ".claude"
    path = root / "ops_gate_archaeology.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    if not target:
        if other_read and data.get("streak"):
            data["streak"] = 0          # 读别的文件 → 连续链断
            try:
                root.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(data), encoding="utf-8")
            except OSError:
                pass
        return ""
    data["streak"] = int(data.get("streak") or 0) + 1
    data["last"] = target[:120]
    warned = bool(data.get("warned"))
    fire = False
    if data["streak"] >= ARCHAEOLOGY_AT and not warned:
        fire = True
        data["warned"] = True
        data["warned_at"] = time.strftime("%H:%M:%S")
    try:
        root.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
    except OSError:
        return ""
    if not fire:
        return ""
    return (
        "门禁考古 WARN（同一 attempt 连续第 %d 次读引擎判定实现：%s）\n"
        "规则不在源码里，在产物里 —— 读源码推规则等于自己给自己写门禁：\n"
        "  1) 先跑 `loop.py next --json` / `loop.py status --json`，"
        "看 `blocked[]` 的 `rule_id` / `threshold` / `current` / `how_to_satisfy` / `retry_hint`；\n"
        "  2) 被门拒时，把拒绝文案里的 `[rule_id]` 报给引擎（写进 report/结论），"
        "**不要尝试绕过**（改 purpose、加环境变量、复制产物都算绕门）；\n"
        "  3) 只有 blocked[] 解释不了时才看源码，并在结论里写清是引擎信息缺口。\n"
        "（本提示每个 attempt 只出现一次，不拦你的工具调用。）"
        % (data["streak"], target))

def _perf_ev_mod():
    global _PERF_EV_MOD
    if _PERF_EV_MOD is not None:
        return _PERF_EV_MOD
    try:
        import importlib.util as _u
        path = pathlib.Path(__file__).resolve().parents[1] / "engine" / "perf_evidence.py"
        if not path.is_file():
            return None
        spec = _u.spec_from_file_location("_ops_perf_evidence", str(path))
        m = _u.module_from_spec(spec)
        spec.loader.exec_module(m)
        _PERF_EV_MOD = m
        return m
    except Exception:                       # noqa: BLE001
        return None

def _perf_evidence_off_allowed() -> bool:
    return "pytest" in sys.modules

def _perf_evidence_off_requested(payload) -> bool:
    if str(os.environ.get("OPS_GATE_PERF_EVIDENCE") or "").lower() in (
            "off", "0", "false"):
        return True
    cmd = str((payload.get("tool_input") or {}).get("command") or "")
    return ("OPS_GATE_PERF_EVIDENCE=off" in cmd
            or "OPS_GATE_PERF_EVIDENCE=0" in cmd)

def _warn_perf_evidence_off(payload):
    try:
        cwd = str(payload.get("cwd") or os.getcwd())
        root = pathlib.Path(cwd)
        marker = root / ".claude" / "ops_perf_evidence_warn"
        if marker.is_file():
            return
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(
            json.dumps({
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "why": "arm 内出现 OPS_GATE_PERF_EVIDENCE=off（测试专用开关，已忽略）",
                "cmd": str((payload.get("tool_input") or {}).get("command") or "")[:400],
            }, ensure_ascii=False),
            encoding="utf-8")
        print("[WARN] 证据门的测试专用开关只在 pytest 内生效；arm 内已忽略并"
              "记录到 .claude/ops_perf_evidence_warn", file=sys.stderr)
    except Exception:                                    # noqa: BLE001
        pass

def _perf_evidence_gate(payload):
    if _perf_evidence_off_requested(payload):
        if _perf_evidence_off_allowed():
            return ALLOW, ""
        _warn_perf_evidence_off(payload)
    if (payload.get("tool_name") or "") != "Bash":
        return ALLOW, ""
    cmd = str((payload.get("tool_input") or {}).get("command") or "")
    if "OPS_GATE_PERF_EVIDENCE=off" in cmd or "OPS_GATE_PERF_EVIDENCE=0" in cmd:
        try:
            _log({"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                  "action": "perf_evidence_off", "rc": 0, "tool": "Bash",
                  "head": "WARN OPS_GATE_PERF_EVIDENCE=off used (test-only escape)"})
        except Exception:                    # noqa: BLE001
            pass
        print("[WARN] ops-gate: `OPS_GATE_PERF_EVIDENCE=off` 仅测试/调试可用，"
              "arm 里使用会留痕（规则见 blocked[] 的 gate.perf_evidence）。",
              file=sys.stderr)
        return ALLOW, ""
    if not cmd or "--help" in cmd:
        return ALLOW, ""
    m = re.search(r"loop[.]py[^\n]*?run[^\n]*?[ ]([A-Za-z0-9_.-]+)", cmd)
    if not m:
        return ALLOW, ""
    tag = m.group(1)
    if tag.startswith("-"):
        return ALLOW, ""
    try:
        cwd = payload.get("cwd") or os.getcwd()
        card = _find_card_dir(cwd)
    except Exception:                       # noqa: BLE001
        return ALLOW, ""
    if not card:
        return ALLOW, ""
    direction = _cand_direction(str(card), tag)
    if not direction:
        return ALLOW, ""
    mod = _perf_ev_mod()
    if mod is None:
        return ALLOW, ""                    # 模块缺失 = 门自己坏了，不误锁
    try:
        problems = mod.check(str(card), direction, tag=tag)
        msg = mod.block_message(tag, direction, problems)
    except Exception:                       # noqa: BLE001
        return ALLOW, ""
    if msg:
        return BLOCK, msg
    return ALLOW, ""

def _evidence_gate(payload):
    if (payload.get("tool_name") or "") not in ("Write", "Edit"):
        return ALLOW, ""
    ti = payload.get("tool_input") or {}
    fp = str(ti.get("file_path") or "")
    if not fp.endswith("report.md"):
        return ALLOW, ""
    if not _mcp_named(payload, ("kernel_trace", "pmc_counters", "pmc_collect",
                                    "isa_probe", "att_trace")):
        return ALLOW, ""
    body = str(ti.get("content") or "")
    if any(k in body for k in ("依据", "kernel", "Kernel", "PMC", "占比", "耗时分布")):
        return ALLOW, ""
    marker = os.path.join(os.getcwd(), ".evidence_gate_once")
    try:
        if os.path.exists(marker):
            return ALLOW, ""
        with open(marker, "w"):
            pass
    except OSError:
        return ALLOW, ""
    return BLOCK, (
        "报告里没有引用本轮工具的输出。\n"
        "把 kernel_trace / pmc 的关键数字（kernel 名 + 耗时占比，或瓶颈轴判定）写进报告「依据」段，再保存。\n"
        "（本门只拦一次；确认没有可引用内容，直接重试保存即可放行。）")

def main():
    try:
        raw = sys.stdin.read()
    except Exception:
        return ALLOW
    try:
        payload = json.loads(raw) if raw.strip() else {}
    except ValueError:
        reason = ("ops-gate 自己坏了（stdin 不是 JSON）—— 失败关闭，拦下这次动作。\n"
                  "先修门禁，别绕过。")
        print(reason, file=sys.stderr)
        _emit_decision(reason)
        return BLOCK
    if not isinstance(payload, dict) or not payload:
        return ALLOW
    name = payload.get("hook_event_name")
    if name and name != "PreToolUse":
        return ALLOW
    payload = _normalize_payload(payload)
    _prc, _prwhy = _perf_evidence_gate(payload)
    if _prc == BLOCK:
        _prwhy = _with_rule_id('gate.perf_evidence', _prwhy)
        print(_prwhy, file=sys.stderr)
        _emit_decision(_prwhy)
        return BLOCK
    _egrc, _egwhy = _evidence_gate(payload)
    if _egrc == BLOCK:
        _egwhy = _with_rule_id('gate.evidence', _egwhy)
        print(_egwhy, file=sys.stderr)
        _emit_decision(_egwhy)
        return BLOCK
    _grc, _gwhy = _budget_gate(payload)
    if _grc == BLOCK:
        _gwhy = _with_rule_id('budget.exhausted', _gwhy)
        print(_gwhy, file=sys.stderr)
        _emit_decision(_gwhy)
        return BLOCK
    _t4rc, _t4why = _t4_report_gate(payload)
    if _t4rc == BLOCK:
        _t4why = _with_rule_id('gate.report_trace', _t4why)
        print(_t4why, file=sys.stderr)
        _emit_decision(_t4why)
        return BLOCK
    _sgr, _sgwhy = (_sediment_gate(payload) if _FLOW_GATES_ON
                     else (ALLOW, ""))
    if _sgr == BLOCK:
        _sgwhy = _with_rule_id('gate.sediment', _sgwhy)
        print(_sgwhy, file=sys.stderr)
        _emit_decision(_sgwhy)
        return BLOCK
    _t2rc, _t2why, _t2ctx = _t2_gate(payload)
    if _t2rc == BLOCK:
        _t2why = _with_rule_id('gate.engine_first', _t2why)
        print(_t2why, file=sys.stderr)
        _emit_decision(_t2why)
        return BLOCK
    if _t2ctx:
        print(json.dumps({"hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "allow",
            "additionalContext": _t2ctx}}, ensure_ascii=False))
        return ALLOW
    _wrc, _wwhy = _guard_artifact_write(payload)
    if _wrc == BLOCK:
        _wwhy = _with_rule_id('gate.write_boundary', _wwhy)
        print(_wwhy, file=sys.stderr)
        _emit_decision(_wwhy)
        return BLOCK
    _yg, _yg_why = _yaml_guard(payload)
    if _yg == BLOCK:
        _yg_why = _with_rule_id('gate.yaml_guard', _yg_why)
        print(_yg_why, file=sys.stderr)
        _emit_decision(_yg_why)
        return BLOCK
    _fcg, _fcg_why = _fake_card_gate(payload)
    if _fcg == BLOCK:
        _fcg_why = _with_rule_id('gate.fake_card', _fcg_why)
        print(_fcg_why, file=sys.stderr)
        _emit_decision(_fcg_why)
        return BLOCK
    _rrg, _rrg_why = _repeat_run_gate(payload)
    if _rrg == BLOCK:
        _rrg_why = _with_rule_id('gate.repeat_run', _rrg_why)
        print(_rrg_why, file=sys.stderr)
        _emit_decision(_rrg_why)
        return BLOCK
    _wprc, _wpwhy = _write_path_gate(payload)
    if _wprc == BLOCK:
        _wpwhy = _with_rule_id('gate.write_path', _wpwhy)
        print(_wpwhy, file=sys.stderr)
        _emit_decision(_wpwhy)
        return BLOCK
    _lsg, _lsg_why = _library_swap_gate(payload)
    if _lsg == BLOCK:
        _lsg_why = _with_rule_id('gate.library_swap', _lsg_why)
        print(_lsg_why, file=sys.stderr)
        _emit_decision(_lsg_why)
        return BLOCK
    _rrc, _rwhy = _read_loop_gate(payload)
    if _rrc == BLOCK:
        _rwhy = _with_rule_id('gate.read_loop', _rwhy)
        print(_rwhy, file=sys.stderr)
        _emit_decision(_rwhy)
        return BLOCK
    _mrc, _mwhy = _masked_stderr_gate(payload)
    if _mrc == BLOCK:
        _mwhy = _with_rule_id('gate.masked_stderr', _mwhy)
        print(_mwhy, file=sys.stderr)
        _emit_decision(_mwhy)
        return BLOCK
    _arc_ctx = _archaeology_gate(payload)
    if _arc_ctx:
        print(json.dumps({"hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "allow",
            "additionalContext": _arc_ctx}}, ensure_ascii=False))
        return ALLOW
    if not _worth_checking(payload):
        return ALLOW
    try:
        rc, msg, action = Gate(ROOT).decide(payload)
    except Exception as e:
        reason = ("ops-gate 自己坏了（%s: %s）—— 失败关闭，拦下这次动作。\n"
                  "先修门禁，别绕过。\n%s"
                  % (type(e).__name__, e, traceback.format_exc()))
        print(reason, file=sys.stderr)
        _emit_decision(reason)
        return BLOCK
    if rc != BLOCK:
        _tgrc, _tgwhy = (_tool_gate(payload) if _FLOW_GATES_ON
                         else (ALLOW, ""))
        if _tgrc == BLOCK:
            _tgwhy = _with_rule_id('gate.tool_first', _tgwhy)
            print(_tgwhy, file=sys.stderr)
            _emit_decision(_tgwhy)
            return BLOCK
        _drc, _dwhy = (_derive_gate(payload) if _FLOW_GATES_ON
                       else (ALLOW, ""))
        if _drc == BLOCK:
            _dwhy = _with_rule_id('gate.derive', _dwhy)
            print(_dwhy, file=sys.stderr)
            _emit_decision(_dwhy)
            return BLOCK
    if msg:
        print(msg, file=sys.stderr)
    if rc == BLOCK and msg:
        _emit_decision(msg)
    if action:
        import datetime
        _log({"ts": datetime.datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S%z"),
              "action": action, "rc": rc, "tool": payload.get("tool_name"),
              "head": (msg or "").splitlines()[0] if msg else ""})
    return rc

if __name__ == "__main__":
    sys.exit(main())
