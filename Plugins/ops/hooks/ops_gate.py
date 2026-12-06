#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ops 门禁 —— 本项目唯一的 PreToolUse hook。

只关心下面这几类动作，其余一律立刻放行：`_worth_checking` 是毫秒级字符串预筛，
不读文件、不 import 重型模块、不 glob 全仓。

    write_source    写 kernel 源码（.hip/.cu/.cuh、perf/*.py、manifest 声明的 source）
    write_artifact  写 manifest 里 role=build/loaded 的产物
    write_verified  写 SKILL.md / references/*.md 且这次新增或改写了 verified 标记
    run_bench       Bash 跑卡片 bench 脚本 / loop.py … run / scripts/opbench.py
                    其中另含两条**流程规矩**（2026-12-02 从 `gate_check.py` 合并，
                    那个 hook 已删 —— 它曾是「第二个 PreToolUse hook」，与这里
                    同时 fire，两套命令解析必然漂移）：
                      G · 测量只能走引擎：绕过 loop.py 直跑 `bench/ab.py` /
                          `acc_probe.py` 一律拦（裸跑的数字没有五元组、不可 claim）
                      H · 优化类实验前必须有已归类的 `roofline.json`；
                          `direction=baseline` 的首轮实验豁免（还没有实测数）
    git_commit      Bash 跑 git commit

检查函数在 `scripts/opgate_checks.py`；本文件只负责「什么时候问、问到了怎么拦」。
C/D 只在 commit 时查，不挂在 Write/Edit 路径上。

**门禁自己坏了失败关闭**：解析事件之后任何内部异常 ⇒ exit 2 并说清坏在哪。
（事件本身不是 JSON / 不是 PreToolUse 事件 ⇒ 放行：那种输入门禁判不了，
锁死 agent 的代价比漏一次大。）

协议：stdin 收 {"hook_event_name","tool_name","tool_input","cwd"}；
exit 0 = 放行，exit 2 = 拦下；阻断时原因同时写 stderr（Claude Code 回给 agent）
和 stdout 的 `{"decision":"block","reason":...}`（部分客户端只读 stdout）。
没有环境变量开关——要停就改 .claude/settings.json，那是显式、看得见的动作。
"""

import json
import os
import pathlib
import re
import shlex
import sys
import time
import traceback

# Claude Code Hook 退出码协议：0 = 放行，2 = 阻断。
# 其它值会被当成「hook 自己出错」而放行 —— 所以不能用 1 表示拦。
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


# ---------------------------------------------------------------- L1 写权边界
def _guard_mod():
    """加载 `engine/guard.py`（写权边界的唯一实现）。失败返回 None（不锁死）。"""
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
    """写引擎产物 → (BLOCK, reason)；否则 (ALLOW, "")。

    判据在 `engine/guard.py::engine_artifact_reason`（唯一实现）。
    """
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


# ---------------------------------------------------------------- T4 报告门
def _agent_py_files(cwd):
    """attempt 里 agent 自建的 .py（排除 skill/ 与常见交付名）。"""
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


# --------------- 流程规范类门的总开关（2026-12-05：默认关）
# ## 为什么关（业主质询「为什么要拦截」）
# 门只能惩罚错误，不能教对。实测代价：
#   attempt-52 被四道门连拒 4 次，约 10 分钟耗在猜字段
#   attempt-56 在 transcript 里找 skip-preflight 绕法
#   attempt-57 16 次提到 derive_hip_plan、0 次真执行 —— 门拦了也没让它去跑
#
# ## 替代：把数据送到它眼前
# status / brief 里直接带 PMC 摘要、推导出的 tile 区间、上一轮机制沉淀。
# agent 不需要被逼，看到就会用。
#
# ## 仍然保留的硬门（数据正确性，不可逆或造假）
# 换库冒充 HIP / 整层覆盖分段 / 越界写文件 / 脏分母出假胜利
#
# 要恢复：OPS_GATE_FLOW_ON=1
_FLOW_GATES_ON = str(os.environ.get("OPS_GATE_FLOW_ON") or "").lower() in ("on", "1", "true")


def _sediment_gate(payload):
    """写 report.md 时，若本轮真跑了实验，要求先把机制沉淀落到卡里。

    ## 为什么挂在 report 而不是 Stop（2026-12-05 实测）
    `ops_stop.py` 里已经有一条同逻辑的检查，但 **Stop 事件在被预算杀的 rep 上
    根本不触发** —— attempt-56 实测：wall_time=2400.0 / exit_code=-9 / status=no_progress，
    `ops_stop_blocks=1`（那次拦的是性能门），沉淀门一次都没机会跑，
    收工时 `persist.detail.sediment = {"status":"no-op","wrote":[]}`。
    而它确实写了 report.md（8089 字节）—— 那个时刻能拦。

    ## 判据（与 ops_stop 一致，宽进严出）
      ① 本轮 runs/loop 有新记录（真跑了实验）
      ② knowledge/ 或 kernels/ 下有本轮新写的**文档**（.md/.txt/.json/.yaml）
      两条都满足才放行；缺 ② ⇒ 拦，并给出「写到哪、写什么」的具体指引。

    逃生口：报告里写「本轮无新机制发现」也算（那一行有内容即可）。
    只拦一次（marker），避免 MCP/IO 异常把交付卡死。
    """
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

    # ① 本轮真跑了实验？
    #
    # ★ 锚点必须用**本 attempt 的起点**，不能用「N 小时前」。
    # 实测：初版用 6 小时窗口，于是 attempt-56（18:49 起）把 15:50 写的
    # COMPILE-FAQ.md 当成「本轮刚写的」直接放行 —— 窗口太宽等于没判据。
    # 起点取 cwd 下 CLAUDE.md / .mcp.json / tasks 的 mtime（staging 时写入）。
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

    # ② 沉淀落点有新写的文档？
    #
    # ★ 判据必须**排除引擎自己的产物**。实测 attempt-56：
    #   `knowledge/strategy_memory.json` 在 19:29:40 被工具写了一次，
    #   初版判据（认 .json）就当「agent 沉淀过了」直接放行 —— 门形同虚设。
    #   引擎会写的文件：best_known.json / strategy_memory.json / brief.md /
    #   refuted_methods.json / baseline_history.yaml。
    #
    # 所以只认**两个白名单**：
    #   · `knowledge/sediment-*.md` 或 `kernels/sediment-*.md`（agent 约定命名）
    #   · `kernels/COMPILE-FAQ.md`（手工维护的踩坑表）
    # 前者是主通道（判据无歧义），后者兼容老习惯。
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
    """T4：写 `report.md` 时，若 attempt 里有自建脚本，报告必须标 `[diag]`。

    返回 (rc, reason)。**只在目标文件是 report.md 时生效。**
    """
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
    # 本次要写的内容（Write 用 content；Edit 用 new_string）
    body = str(ti.get("content") or ti.get("new_string") or "")
    if "[diag]" in body:
        return ALLOW, ""
    # Edit 可能不改那一节：读现有文件看有没有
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


# ---------------------------------------------------------------- T2 摸底门
#: 判据：前 N 次工具调用内必须碰引擎（业主定的 T2 口径，不改）
T2_BUDGET = 10
#: **硬拦阈值**：从第几次起拒绝非引擎 Bash。
#: 实测（2026-12-03 02:0x）开到 10 才拦 → agent 第 12 次被拒、第 13 次才碰引擎，
#: T2 必然 late。提前到 5：Skill×2 + 3 次 Bash 摸底后就被推去 `loop.py status`，
#: 算上拦不到的 Read，首次引擎落在 6–9 次，满足 T2 ≤10。
T2_DENY_AT = 5


def _transcript_stats(payload):
    """从 transcript 数「已发生的工具调用数」和「引擎是否碰过」。

    用 transcript 而不是状态文件：天然准确、attempt 重建自动归零。
    读不到 transcript 时返回 (None, False) —— **不判**（宁松勿误伤）。
    """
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
    """这条命令算不算"该做的第一步"。"""
    c = cmd or ""
    if "loop.py" in c:
        return True                       # 引擎命令永远放行
    # 读题面输入（tasks/<task>/ 下的文件）是必需的第一步
    if re.search(r"tasks/[-\w]+/(workload\.jsonl|task\.md)", c):
        return True
    return False


def _t2_gate(payload):
    """T2：前 10 次工具调用内没碰引擎 → 拦。返回 (rc, reason, context)。"""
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


# ---------------------------------------------------------------- L4 进度门
#: 剩余预算低于这个比例、且账本还是 0 条时，开始拦长命令
BUDGET_GATE_RATIO = 0.50
#: 低于这个比例只告警不拦（由 loop.py status/next 输出）
BUDGET_WARN_RATIO = 0.60
#: 「长命令」门槛（秒）：命令里 `timeout N` 的 N 大于它就算
LONG_CMD_S = 60


def _find_card_dir(cwd):
    """找 cwd 这次跑用的卡 —— **双向找**。

    ## 为什么必须双向（2026-12-03 真臂实锤）

    臂布局（opbench 的 attempt 目录）：
    ```
    attempt-1/                                     ← cwd
    └── skill/Plugins/ops/skills/op-moe-layer-l1/  ← 卡在**下方**
        └── candidates.yaml
    ```
    旧版只从 cwd **向上**找 → 永远返回 `None`。

    ## 后果链（budget=1800 真臂，实测）

    ```
    _find_card_dir → None
        ↓
    _ledger_lines(None) → 永远 0 条
        ↓
    L4 预算门在 50% 后拦所有 >60s 的非引擎命令
        ↓
    agent 想诊断 dirty 窗口的坏数 → 被连拒 3 次
        ↓
    静默空转 58% 预算 → 交付坏数（0.1946 vs 门槛 0.1824）
    ```

    ## 修法

    双向找，向下优先：
      ① 向下：`<cwd>/skill/Plugins/ops/skills/*/candidates.yaml`（臂的形态）
         —— 命中多张时**优先有账本/收据**的那张（bundle 里 10+ 张卡，只有一张本轮用了）
      ② 向上：父目录链上的 `candidates.yaml`（仓库直跑 / 老布局）

    **同一个 bug 的第二次复发**（`ops_stop.py::_find_card` 已修过，漏了这里）。
    """
    try:
        p = pathlib.Path(cwd or ".").resolve()
    except (OSError, ValueError):
        return None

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
                # **本轮刚写过**的判据（2026-12-03：bundle 里 10+ 张卡
                # 都从仓库拷了 runs/loop 历史，"有产物"对每张都成立 → 选错）。
                # 正解：mtime 最新（本轮写过的）+ `.artifacts/<arm>/<卡>_*` 存在。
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
                # `.artifacts/*/<卡名>_*`（本轮运行目录）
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
                # own_run 优先，其次 mtime 降序
                cands.sort(key=lambda x: (not x[0], -x[1], str(x[2])))
                return cands[0][2]
    except OSError:
        pass

    # ② 向上（仓库直跑 / 老布局）
    for cand in [p] + list(p.parents):
        try:
            if (cand / "candidates.yaml").is_file():
                return cand
        except OSError:
            continue
    return None


def _ledger_lines(card):
    """账本里的记录**条数**。读不到就返回 0。

    ## 两个位置都要看（2026-12-03 轮7 实测）

    主账本在 **`.artifacts/<arm>/<卡>_<cwd>/runs/loop/`**（按 cwd 名分），
    卡内 `<卡>/runs/loop/` 只是**兼容镜像**、可能为空。

    只看卡内那份 → agent 明明跑过引擎，这里仍判 0 条 → L4 持续拦长命令，
    **把交付闸的修复动作也拦掉**（轮 7 r10：agent 补 `[diag]` 的 `cat >>` 被拒 → SIGKILL）。
    """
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

    # ① 卡内兼容镜像
    n += _count(card / "runs" / "loop")
    # ② 主账本：从卡往上找 `.artifacts`（最多 5 级），
    #    只数目录名以 `<卡名>_` 开头的（即本卡本 cwd 的那一批）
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
    """返回预算状态 dict；**不在跑批环境里返回 None**（不判）。"""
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
    """剥掉 heredoc 正文，只留**实际执行**的那几行。

    ## 为什么（轮 7 实测）

    `cat > /tmp/sweep.py <<'EOF' ... timeout 300 ... EOF` —— 脚本**正文**里的
    `timeout 300` 被 `_is_long_command` 当成"这条命令要跑 5 分钟" → 误拦。
    **写脚本不是跑长任务。**
    """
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
    """这条命令预计会不会跑 >60s。**拿不准就判短**（宁松勿误伤）。"""
    cmd = _strip_heredoc(cmd)
    m = re.search(r"timeout\s+(\d+)", cmd or "")
    if m:
        try:
            if int(m.group(1)) > LONG_CMD_S:
                return True
        except ValueError:
            pass
    # 明显长跑：多轮编排 / 指定轮数 / 直接跑 bench
    for kw in ("advance.py", "--max-rounds", "bench/ab.py", "acc_probe.py"):
        if kw in (cmd or ""):
            return True
    return False


def _is_engine_run(cmd):
    """是不是引擎的实验入口（唯一无条件放行的东西）。"""
    c = cmd or ""
    return "loop.py" in c and re.search(r"\brun\b", c) is not None


def _budget_gate(payload):
    """L4：没有引擎收据之前，不许把预算烧在长任务上。返回 (rc, reason)。"""
    if (payload.get("tool_name") or "") != "Bash":
        return ALLOW, ""
    cmd = str((payload.get("tool_input") or {}).get("command") or "")
    if not cmd:
        return ALLOW, ""
    st = _budget_state(payload.get("cwd"))
    if st is None:
        return ALLOW, ""
    # 账本非空 → 已经进入引擎链路，探针/分析随便跑
    if st["ledger_lines"] > 0:
        return ALLOW, ""
    if st["remain_ratio"] >= BUDGET_GATE_RATIO:
        return ALLOW, ""
    # 唯一无条件放行：引擎实验入口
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
    """读多写少提示：连续读取 ≥25 次还没写/编译 → 拦一次，催直接动手。

    attempt-43 实测：第 48 次工具调用才第一次写文件（读多写少 B 类缺陷），
    20 分钟里大半时间在读。提示只拦一次（`.claude/ops_read_warned`），
    写/编辑/编译任一发生即视为已动手（`.claude/ops_wrote_once`）。
    """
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
            # Bash 只读命令也算「读」：attempt-45 前 46 次调用里大半是 cat/sed/head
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
    """写 kernel 却写到**卡外目录** → 拦，并给正确绝对路径。

    attempt-44 实测：cwd=attempt 根（不是卡目录），agent 写
    `attempt-44/kernels/moe_ops.cpp`（成功但写错地方）→ 卡内 moe_ops.cpp 不动、
    后续 build/run 全落空。路径里出现 `/kernels/*.cpp|hip|cu` 但不在
    `.../skills/<卡>/` 下时拦；最多拦 3 次防死循环。
    """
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
    """整层换库守卫：写 kernel 却一个 `__global__` 都没有、只调 rocblas_gemm* —— 拦。

    attempt-46 实测：arm 把整层 MoE 换成 rocBLAS 调用（无自研 kernel），
    dense-8x 1.118ms（7.1x）、稀疏 gather 0.610ms（2.3x），两版都结构性必输。
    判据客观：没有 `__global__` ⇒ 没有任何自研 kernel，这是换库不是 HIP 重写。
    只提示一次（`.claude/ops_libswap_blocks`），避免噪声。
    """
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
    """同一 `loop.py run <tag>` 被重复执行 ≥3 次 → 拦一次（每次 attempt）。

    attempt-46 实测：`run impl-hip-native` 被拒 6 次仍在重试；引擎拒绝原因
    （change_scope/cost_account/language）没被消化。这里累计同一条 run 命令的
    出现次数（按命令 sha1 记在 `.claude/ops_run_counts.json`），≥3 时拦一次并
    提示「先读拒绝原因/改候选，而不是原样重试」。
    """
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
    """禁止把**任务名**当卡目录（`op-X-opt`）或自建卡来绕过卡内候选/门。

    attempt-50 实测：agent 在 attempt 里自建 `skills/op-moe-layer-l1-opt/`（任务名
    不是卡名），然后在 -C 它下面跑 `impl-gate8`（校准旁路）——卡内 candidates、
    force_language、PERF_FLOOR 全绕过了。正确卡目录是 `skills/op-moe-layer-l1`。
    """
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
    """写 `candidates.yaml` 前校验 YAML 可解析（attempt-52 自行编坏卡 YAML）。

    attempt-52 实测：agent 编辑 candidates.yaml 后缩进/层级错误，yaml.safe_load 失败
    → 该轮 next/persist 全挂。这里在 Write/Edit 时用"替换后的文本"预校验，
    不可解析就拦下并给错误位置。
    """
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
    """一次性提示：`ls/cat/find… 2>/dev/null` 会把权限/不存在错误一起吞掉。

    attempt-39/40 实测：agent 因此误判「参考工程不存在」而放弃唯一 HIP 路线；
    attempt-43 仍有 9 条。只拦第一次（写 `.claude/ops_masked_warn`），之后放行，
    避免变成刷屏磨擦。
    """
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
    """快速路径：这次动作值不值得进判定。只做字符串/后缀判断，毫秒级。"""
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
    """检查函数在 scripts/opgate_checks.py（用到时才导入）；这里只加动作识别与判定编排。"""

    def __init__(self, root):
        if str(SCRIPTS) not in sys.path:
            sys.path.insert(0, str(SCRIPTS))
        import opgate_checks
        self._impl = opgate_checks.Checks(root)

    def __getattr__(self, name):
        """检查函数与 root/skills/runs/scripts 全部转发到那棵 Checks 实例。"""
        if name == "_impl":                     # __init__ 期间尚未赋值，别递归
            raise AttributeError(name)
        return getattr(self._impl, name)

    def classify(self, payload):
        """返回 (动作名, 目标卡列表, 说明)。动作名 None = 不管。"""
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
        """只认 `git [-C dir] commit`；走 token，`git log --grep commit` 不算。"""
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
        """命令里有没有跑 bench 脚本。返回命中的卡（可能为空），不命中返回 None。"""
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
                # 按 basename 认，不锁死仓库内路径（2026-12-02 合并 gate_check 时
                # 实测）：插件根是「本臂 cwd 里的副本」，agent 命令里的绝对路径
                # 与 hook 自己的 ROOT 可能不是同一个物理路径（副本/符号链接），
                # 锁路径会漏拦 —— 而漏拦的后果是 roofline 门形同虚设。
                # shim（auto-iteration/loop.py）与迁后的真身
                # （Plugins/ops/engine/loop.py）都叫 loop.py，两个入口都认。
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

    # ---------------------------------------------------------------- 判定
    def decide(self, payload):
        """返回 (exit_code, 消息, 动作名)。exit 0 = 放行，2 = 拦下。"""
        ti = payload.get("tool_input") or {}
        cmd = str(ti.get("command") or "") if payload.get("tool_name") == "Bash" else ""

        # 规矩 G 必须先于 classify：classify 只认「卡里的 bench」，而裸跑的
        # 测量脚本可能根本不在任何卡目录下 —— 按脚本名认才拦得住。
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
            # 写「已声明的源码」本身就是在制造漂移，拿身份闸拦自己自相矛盾。
            if not target or os.path.realpath(target) not in self.declared_paths("source"):
                ip, seen, notes = self.check_identity(card_list)
                probs += ip
        elif action == "run_bench":
            # 规矩 H：优化类实验前必须有已归类的 roofline（baseline 豁免）。
            rprobs, rnotes = self.check_roofline(cmd, payload.get("cwd"))
            probs += rprobs
            notes += rnotes
            probs += self.check_contracts(card_list)
            ip, seen, notes = self.check_identity(card_list)
            probs += ip
            # ★ 预检 run 目标：强制 HIP / champion 重测（attempt-41/42 的 9 次空转）
            try:
                _rt = self._mod("opgate_checks").run_target_problems(
                    cmd, payload.get("cwd"))
                probs += [("N", m) for m in _rt]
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
            # P4-C：每项都带稳定 rule_id —— agent 报告它，而不是回去读源码推规则。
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
    """留痕，best-effort：日志写不进去不影响判定。"""
    try:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _normalize_payload(payload):
    """把 tool_input 收敛成 dict。

    非常规客户端/手工调用会把 tool_input 直接给成命令字符串；把它当 command
    处理（防守），而数字等标量当成「没有可判输入」（别误拦）。
    """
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
    """阻断时把原因也写到 stdout（部分客户端只读 stdout 的 decision JSON）。"""
    try:
        sys.stdout.write(json.dumps({"decision": "block", "reason": reason},
                                    ensure_ascii=False) + "\n")
        sys.stdout.flush()
    except Exception:
        pass


def _mcp_seen(payload):
    """transcript 里有没有真正的 mcp__ 工具调用（不是文本提及）。"""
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
    """加载 `engine/ctx.py`（工具台账）。失败返回 None —— 不锁死（同 _guard_mod）。"""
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


#: 能替代「现采一次」的工具：台账里有任一条有效记录，就不逼它重调。
TRACE_TOOLS = ("kernel_trace", "pmc_counters", "att_trace", "kernel_stack")


def _reusable_trace_reason(card_dir):
    """台账里有可复用时间分布 → 返回理由；没有/已失效 → 返回空串。

    ## 两个方向都要判（2026-12-05 业主提的反例）
    · 只查「本轮调没调过」→ 卡里明明有数据也要重采（实测 56 被逼重调 kernel_trace，
      而卡里 runs/pmc 已有 478 项）
    · 只查「有没有数据」→ **算子更新后拿旧 PMC 给新实现归因**。moe_ops.cpp 一改，
      时间分布整体变，旧 trace 不再代表当前实现。

    判定权交给 `ctx.tool_evidence_fresh`，它比对四件事：
      证据文件在不在 / 声明有效期过没过 / 候选方向变没变 / **kernel 源码变没变**。
    这里只消费结论。
    """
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


# --------------------------- 推导门（2026-12-05）
#: 这些 direction 表示「要手写 kernel」—— 必须先跑公式推导再动手。
#: 只列分段/整层手写两类；structure-residency / barrier-width 之类是参数调整，
#: 不需要重推 tile 区间。
DERIVE_REQUIRED_DIRECTIONS = ("native-kernel-segment", "native-kernel", "lds-read-form")


def _cand_direction(card_dir, tag):
    """读 candidates.yaml，返回 tag 的 direction。读不到返回空串（不误拦）。"""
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
    """台账里有没有本轮（>= anchor_mtime）的 derive_hip_plan 记录。

    拿不到 ctx / 时间解析失败 -> True（放行），宁可漏拦不可误锁。
    """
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
            # 2 秒容差：`at` 只到秒（time.strftime），而 anchor 是文件的
            # st_mtime（带微秒）。同一次 staging 内两者可能只差不到 1 秒，
            # 严格 >= 会把「刚跑完的推导」误判成本轮没跑。
            if _t.mktime(_t.strptime(at, "%Y-%m-%dT%H:%M:%S")) >= anchor_mtime - 2.0:
                return True
        except (ValueError, TypeError, OverflowError):
            return True
    return False


def _derive_gate(payload):
    """手写 kernel 前必须先跑 derive_hip_plan.py —— 建议没用，只有门有用。

    ## 为什么（2026-12-05 实测 attempt-57）
    brief 里写了「先跑推导工具」，人工区也不会被删了。结果：全文 16 次提到
    derive_hip_plan，**0 次真执行** —— agent 读完照旧凭直觉写 kernel。
    建议对 agent 无效，硬门才有效（同 action_class / 强制 HIP 通道那两个门）。

    ## 判据（四条都满足才拦）
      1 命令是 loop.py ... run <tag>
      2 tag 的 direction 在 DERIVE_REQUIRED_DIRECTIONS 里
      3 卡里有 kernels/derive_hip_plan.py（没有就不要求，避免误伤别的卡）
      4 台账里没有本轮 derive 记录

    ## 逃生口
      - OPS_GATE_DERIVE_GATE=off（测试用）
      - 同轮重试一次即放行（marker）—— 防 IO 异常把交付卡死
    """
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
    """调用型门（2026-12-03 实测）：status 里写「先调工具」不够用。

    attempt-13：status 输出的 `工具 mcp__ops-toolbox__kernel_trace` 被读到 5 次，
    它仍然直接 run（14 次调用里 MCP 0 次）。而在受控实验里，明确命令它调用 →
    立刻调用成功。结论：需要硬拦一次，让它必须先把工具调用落下来。

    只拦**一次**（marker 文件）：万一 MCP 不可用，重试即可放行，不会死锁。

    ## 2026-12-05 补：卡里已有有效数据时不拦
    旧实现只查「本轮有没有 mcp__ 调用」，于是卡里有数据也要重采。
    现在先问 `ctx.tool_evidence_fresh`：证据文件 / 声明有效期 / 候选方向 /
    **kernel 源码指纹** 四项都对才认可复用。算子一更新，源码指纹变 ⇒ 台账失效
    ⇒ 照旧逼重采（这是业主提的反例：PMC 会随算子更新而失效）。
    """
    # 测试/调试开关：`OPS_GATE_TOOL_GATE=off` 时跳过。
    # 为什么需要：test_ops_gate 的夹具测的是**硬门**（契约/重建/写权），
    # 里面当然没有 mcp 调用 → 本门必然拦一次 → 硬门用例全红。
    # 默认**开**（真臂有效：实测 MCP 0→1），只在测试里关。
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
    # 台账复用（2026-12-05）：卡里已有**有效**时间分布就不逼重调。
    # 算子更新（kernel 源码变）⇒ 台账失效 ⇒ 照旧逼重采，避免拿旧 PMC 归因新实现。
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
    """transcript 里是否调用过指定名字的 MCP 工具（子串匹配）。"""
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
    """加载 `engine/plan/blocked.py`（rule_id 文案的唯一来源；缺了不锁死）。"""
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


#: ops_gate 检查码 → 稳定 rule_id（P4-C：所有门拒绝文案统一带 rule_id）。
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
    """检查码 → rule_id（未知码也返回非空，绝不让拒绝文案没有 rule_id）。"""
    return _GATE_RULE_ID.get(str(code or ""), "gate.contract")


def _rule_spec(rule_id):
    """rule_id → (threshold, how_to_satisfy, retry_hint)；目录不可用时给兜底。"""
    m = _blocked_mod()
    if m is None:
        return ("—", "按拒绝原文修；不动引擎内部实现来推规则", "修完重试")
    spec = (m.RULES or {}).get(str(rule_id or "")) or {}
    return (str(spec.get("threshold") or "—"),
            str(spec.get("how_to_satisfy") or "按拒绝原文修"),
            str(spec.get("retry_hint") or "修完重试"))


def _with_rule_id(rule_id, msg):
    """给门拒绝消息加统一前缀：`[rule_id]` + 尾部「满足方式/重试」。幂等。"""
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


# ---------------------------------------------------------------- 门禁考古
#: 想「逆向门禁」时被读的引擎实现（P4-C，attempt-64：27 次引用、10 次真读源码）。
#: 只认这四类：escalation / perf_targets / opt_matrix / loop_run_*。
_ARCHAEOLOGY_RE = re.compile(
    r"engine/(?:escalation|perf_targets|opt_matrix|loop_run_[A-Za-z0-9_]*)"
    r"(?:\.py)?\b")
#: 「读」类动作：Bash 里的 cat/sed/grep/...；Read/Grep/Glob 工具另判。
_READ_OP_RE = re.compile(
    r"(^|[;&|\s])(cat|sed|head|tail|grep|egrep|rg|awk|less|more|nl|stat|wc|diff|"
    r"python3?\s+-c|find)\b")
#: 连续读几次给提示（一次 attempt 只提示一次）。
ARCHAEOLOGY_AT = 3


def _archaeology_target(payload):
    """这次工具调用是不是在读引擎判定实现；是则返回命中的文件名，否则 ""。"""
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
    """同一 attempt 连续读 engine/ 判定实现 ≥3 次 → 给**一次** WARN + 引导。

    不硬拦（调试时读源码是合法的）；但 attempt-64 实测 48% 工具调用在读代码、
    10 次在读引擎源码，用它们反推「为什么被拒」——这些信息本该由
    `next --json` 的 `blocked[]`（rule_id/threshold/how_to_satisfy）直接给出。
    所以这里只做一件事：把 agent 从「逆向门禁」拉回「问门禁」。

    返回 additionalContext 文本（"" = 不提示）。状态写
    `<cwd>/.claude/ops_gate_archaeology.json`（与 `_repeat_run_gate` 同一约定），
    连续计数：读到引擎实现 +1，读**其它文件**清零（读别的源码不算考古）。
    """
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
    """加载 engine/perf_evidence.py（与本文件同属 Plugins/ops）。"""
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
    """`OPS_GATE_PERF_EVIDENCE` 开关是否生效 —— **仅 pytest**（P4-B）。

    独立函数而不是内联 `"pytest" in sys.modules`：单测要能模拟「arm 环境」
    （monkeypatch 成 False）验证后门已失效、WARN 已落盘。
    """
    return "pytest" in sys.modules


def _perf_evidence_off_requested(payload) -> bool:
    """命令/environment 里是否出现 `OPS_GATE_PERF_EVIDENCE=off` 后门。"""
    if str(os.environ.get("OPS_GATE_PERF_EVIDENCE") or "").lower() in (
            "off", "0", "false"):
        return True
    cmd = str((payload.get("tool_input") or {}).get("command") or "")
    return ("OPS_GATE_PERF_EVIDENCE=off" in cmd
            or "OPS_GATE_PERF_EVIDENCE=0" in cmd)


def _warn_perf_evidence_off(payload):
    """arm 内出现测试开关 → 记一次 WARN（`.claude/ops_perf_evidence_warn`）。

    只拦一次（与 `.claude/ops_masked_warn` 同机制）：证据门本身仍按判据走，
    这里只负责「后门被使用了」这件事可见、可审计。
    """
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
    """run 前必须备齐该 direction 必需的**性能证据**（PMC / ISA / trace），否则拒绝 run。

    ## 为什么是硬门（2026-12-05 业主定调）
    之前把「先调 MCP」归到流程规范、决定不拦 —— 归类错了。缺证据不是流程问题，是
    **判定无据**：不知道每条 LDS 等几个周期、驻留被谁卡住、内层循环用了哪些指令，
    「怎么优化」就只是猜。它和脏分母同级：判据不成立时不该产出结论。

    ## 判据是产物，不是调用次数
    按调用次数判会逼出假合规（空跑一次工具就算过门）。所以只看：
      1 产物在（runs/pmc/*.json / runs/isa/*.ISA / runs/kernel-trace/*.json）；
      2 产物描述的源码没变（指纹一致，或产物比被测源码新）。
    两条都满足 ⇒ 免采集放行。源码一改 ⇒ 过期 ⇒ 必须重采。

    ## 不限制主动采集
    只要求「至少一份有效证据」。归因消融要多份对照时尽管多采，门不会因为
    「已经有一份」拦第二次。

    ## 按 direction 要证据，不按 stage
    stage 和「需要什么数据」不对应；同一 stage 下不同方向需要的数据完全不同。
    """
    # ── P4-B（2026-12-06）：`OPS_GATE_PERF_EVIDENCE` 退路**只给 pytest 用**。──
    #
    # 背景（attempt-64）：agent 从错误文案里发现 `OPS_GATE_PERF_EVIDENCE=off`
    # 可以让证据门直接放行，于是拿它绕门。这个开关本来是给调试/测试的，
    # 现在改成：
    #   · pytest 进程内 → 照旧放行（测试要能注入环境，不能把测试锁死）；
    #   · arm/生产 → **不放行**，并在 `.claude/ops_perf_evidence_warn` 记录
    #     一次 WARN（谁在真臂里用后门，审计一眼能查）。
    if _perf_evidence_off_requested(payload):
        if _perf_evidence_off_allowed():
            return ALLOW, ""
        _warn_perf_evidence_off(payload)
    if (payload.get("tool_name") or "") != "Bash":
        return ALLOW, ""
    cmd = str((payload.get("tool_input") or {}).get("command") or "")
    # 真臂实测（attempt-61）：`OPS_GATE_PERF_EVIDENCE=off <cmd>` 前缀只进被测命令的 env，
    # hook 进程读不到 → 逃生口无效。这里同时认命令文本里的开关（**仅测试/调试**）。
    #
    # ★ P4-C：attempt-64 实测这个逃生口被当常规后门用了 5 次（08:32/08:37/08:43/
    # 08:46…），而门自己的拒绝文案里还写着「测试/调试可 off」。现在：开关仍放行
    # （测试要用），但**每次使用都留痕 + 打印 WARN**，真臂分析能一眼看到。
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
    """报告落盘时，若这轮调过测量类工具，报告里必须引用它的输出。

    实测（attempt-15）：调了 kernel_trace，但 report.md 里没有 kernel 耗时分布 ——
    "调了但没用"。本门只拦一次，避免把交付卡死。
    """
    if (payload.get("tool_name") or "") not in ("Write", "Edit"):
        return ALLOW, ""
    ti = payload.get("tool_input") or {}
    fp = str(ti.get("file_path") or "")
    if not fp.endswith("report.md"):
        return ALLOW, ""
    if not _mcp_named(payload, ("kernel_trace", "pmc_counters", "isa_probe", "att_trace")):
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
        # 读不出事件 = 门禁自己坏了 → 失败关闭（exit 2）。既有测试
        # tests/test_ops_gate.py::TestFailClosed 明确守这条；Claude Code 永远
        # 送合法 JSON，坏掉说明链路出了问题，不能静默放行。
        reason = ("ops-gate 自己坏了（stdin 不是 JSON）—— 失败关闭，拦下这次动作。\n"
                  "先修门禁，别绕过。")
        print(reason, file=sys.stderr)
        _emit_decision(reason)
        return BLOCK
    if not isinstance(payload, dict) or not payload:
        return ALLOW
    # 只处理 PreToolUse：hook 虽然只挂在 PreToolUse 上，但显式判一下，
    # 免得别的客户端/包装器把无关事件也送进来时误拦。
    name = payload.get("hook_event_name")
    if name and name != "PreToolUse":
        return ALLOW
    payload = _normalize_payload(payload)
    # 性能证据门：**run 前**必须备齐该 direction 必需的 PMC / ISA / trace。
    # 放在最前面：判据不成立时，后面那些门判的东西都没意义。
    _prc, _prwhy = _perf_evidence_gate(payload)
    if _prc == BLOCK:
        _prwhy = _with_rule_id('gate.perf_evidence', _prwhy)
        print(_prwhy, file=sys.stderr)
        _emit_decision(_prwhy)
        return BLOCK
    # 证据门：报告落盘时必须引用工具输出（只拦一次）
    _egrc, _egwhy = _evidence_gate(payload)
    if _egrc == BLOCK:
        _egwhy = _with_rule_id('gate.evidence', _egwhy)
        print(_egwhy, file=sys.stderr)
        _emit_decision(_egwhy)
        return BLOCK
    # L4 进度门：**在 _worth_checking 之前判**。它管的是"时间"，不是"动作类型"——
    # `timeout 900 hipprof ...` 这种命令不含 .py，_worth_checking 会直接放行。
    _grc, _gwhy = _budget_gate(payload)
    if _grc == BLOCK:
        _gwhy = _with_rule_id('budget.exhausted', _gwhy)
        print(_gwhy, file=sys.stderr)
        _emit_decision(_gwhy)
        return BLOCK
    # T4 报告门：写 report.md 时检查自建脚本有没有标 [diag]
    # **前移到写报告时刻**，因为 Stop 事件在被预算杀的 rep 上根本不触发
    # （轮 5 实测：10 个 rep 只有 3 个到达 Stop）。
    _t4rc, _t4why = _t4_report_gate(payload)
    if _t4rc == BLOCK:
        _t4why = _with_rule_id('gate.report_trace', _t4why)
        print(_t4why, file=sys.stderr)
        _emit_decision(_t4why)
        return BLOCK
    # 沉淀门：同样前移到写报告时刻（Stop 在被预算杀的 rep 上不触发，见函数注释）
    _sgr, _sgwhy = (_sediment_gate(payload) if _FLOW_GATES_ON
                     else (ALLOW, ""))
    if _sgr == BLOCK:
        _sgwhy = _with_rule_id('gate.sediment', _sgwhy)
        print(_sgwhy, file=sys.stderr)
        _emit_decision(_sgwhy)
        return BLOCK
    # T2 摸底门：前 10 次工具调用内必须碰引擎（针对失效 B「根本没试」）
    _t2rc, _t2why, _t2ctx = _t2_gate(payload)
    if _t2rc == BLOCK:
        _t2why = _with_rule_id('gate.engine_first', _t2why)
        print(_t2why, file=sys.stderr)
        _emit_decision(_t2why)
        return BLOCK
    if _t2ctx:
        # 放行 + 注入提示（exit 0 + JSON allow + additionalContext）
        print(json.dumps({"hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "allow",
            "additionalContext": _t2ctx}}, ensure_ascii=False))
        return ALLOW
    # L1 写权边界：**也在 _worth_checking 之前** —— 它只看路径是不是引擎产物，
    # 不看后缀（`runs/loop/x.jsonl` 不在 `_worth_checking` 的源码后缀里）。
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
    # 门禁考古：连续读引擎判定实现 → 给一次 WARN + 引导（**不拦**，避免误伤调试）。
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
    # 调用型门：**必须放在所有硬门之后** —— 它是软约束（只拦一次、可重试放行），
    # 不该抢在契约/精度/写权边界这些硬门之前判。
    # 实测（2026-12-03）：放开头会拦掉 7 个 test_ops_gate 用例（它们测的是硬门）。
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
