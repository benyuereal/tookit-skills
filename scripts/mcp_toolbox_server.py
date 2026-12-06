#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 `Plugins/ops/tools/registry.py` 的工具**注册成真正的 MCP tools**。

> 2026-12-06 P0-B：注册集合/注册名不再在本文件手写，而是**由 registry 单源校验**：
> 每个 `@_tool()` 装饰的 handler 名字必须能在 registry 里查到（`mcp_name` 或
> 兼容 alias），模块 import 时断言「已注册集合 == registry.mcp_names()」，
> 漂一条就起不来（fail-closed）。真源与 5 个消费点的清单见
> `docs/design/2026-12-06-pipeline-blackboard-design.md` §7。

## 为什么必须这样做（2026-12-03 真臂实测）

上一轮臂 agent 调了 36 次工具，**引擎工具 0 次使用**：
  · 它想「逐 kernel 耗时分解」→ 自己写 `/tmp/probe.py`
  · 我们有 `kernel_trace` / `pmc_counters` / `att_trace` / `kernel_stack` → 全没调

复盘时业主指出根因（**这是最关键的一句**）：
> 「next 输出里面提示工具就一定执行吗？我记得 pydantic ai 我开发 agent 的时候
>   会给当前 agent 一些**工具属性**，他可以通过这些工具属性拿到相关的工具去使用」

**完全正确。** 我们之前只有三层里的「第 0 层：文字描述」：

| 层 | Pydantic AI | 我们（改前） | 我们（改后） |
|---|---|---|---|
| 0 文字 | — | `status`/`next` 输出一段 markdown | 保留（辅助） |
| **1 Tool Schema** | `@agent.tool` 自动生成 JSON Schema | ❌ 无（`TOOLS` 是 dict） | ✅ **FastMCP `@mcp.tool()`** |
| **2 注册** | `agent.tools` | ❌ `settings.json = {}` | ✅ **`--mcp-config`** |
| **3 执行回传** | 框架执行 + 结果回模型 | ❌ agent 得自己 Bash | ✅ **MCP 协议** |

**Skill 机制是通的（agent 调了 2 次），恰恰证明「注册」才是关键** ——
同样的 agent，注册了的（Skill）会用，没注册的（工具）不会。

## 设计约束

1. **不复制业务逻辑**：每个 tool 只是「调现有脚本 + 返回输出」，真源仍在 `toolbox.py`
2. **超时保护**：profiler 类工具可能跑几十秒，必须设上限（默认 180s）
3. **路径安全**：card 参数必须解析成绝对路径且存在，否则 fail-closed
4. **输出截断**：MCP 返回给模型的文本不能无限长（默认 8KB）
5. **失败可读**：rc≠0 时把 stderr 尾部带回去，让 agent 知道为什么失败
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from mcp.server.fastmcp import FastMCP

REPO = Path(__file__).resolve().parents[1]
ENGINE = REPO / "Plugins" / "ops" / "engine"
SCRIPTS = REPO / "scripts"

#: 单次工具调用的默认超时（profiler 可能慢，但不能无限）
DEFAULT_TIMEOUT = 180

#: 返回给模型的文本上限（MCP 会把整段塞进 context，太长就污染）
MAX_BYTES = 8000

mcp = FastMCP("ops-toolbox")

#: 已注册的 MCP 工具名（import 时由 `@_tool()` 收集，末尾与 registry 对账）
_REGISTERED: list[str] = []
_REGISTRY = None


def _registry():
    """按路径加载 `Plugins/ops/tools/registry.py`（工具单一真源）。"""
    global _REGISTRY
    if _REGISTRY is not None:
        return _REGISTRY
    import importlib.util as _ilu
    p = REPO / "Plugins" / "ops" / "tools" / "registry.py"
    if not p.is_file():
        raise RuntimeError("工具单一真源缺失：%s" % p)
    spec = _ilu.spec_from_file_location("_ops_tool_registry_mcp", str(p))
    m = _ilu.module_from_spec(spec)
    sys.modules["_ops_tool_registry_mcp"] = m
    spec.loader.exec_module(m)
    _REGISTRY = m
    return m


def _tool():
    """注册装饰器：**名字必须先登记在 registry 里**，否则 import 即报错。

    为什么不用裸 `@mcp.tool()`：那样注册名与 registry 是两套手写事实，
    加工具忘登记 / 改名不同步都不会被发现（2026-12-05 的三套清单就是这么漂的）。
    """
    def _deco(fn):
        spec = _registry().by_mcp_name(fn.__name__)
        if spec is None:
            raise RuntimeError(
                "MCP 工具 %r 不在 tools/registry.py（mcp_name/mcp_aliases）—— "
                "先登记再注册；不许在服务端手写清单" % fn.__name__)
        _REGISTERED.append(fn.__name__)
        return mcp.tool()(fn)
    return _deco


# ─────────────────────────────────────────── 基础设施


def _isa_text_from_tool_out(out: str):
    """`isa_probe --json` 的输出是 JSON；真正的汇编在 `isa_path` 指向的文件里。

    2026-12-06 attempt-62 实测：直接把工具 JSON 当 text 落成 `.ISA` →
    门的 isa_histogram 数到的是 JSON 里的字段/字符串，不是本轮 kernel 汇编，
    轻则读旧证据、重则 SIMT 假放行。这里解析 JSON 取 `isa_path` 的真实文本。
    返回 (text, isa_path or None)。
    """
    try:
        import json as _json
        if not out or not out.lstrip().startswith("{"):
            return out, None
        payload = _json.loads(out)
        ip = payload.get("isa_path") if isinstance(payload, dict) else None
        if ip:
            fp = Path(str(ip)).expanduser()
            if fp.is_file():
                return fp.read_text(encoding="utf-8", errors="ignore"), str(fp)
    except Exception as e:                               # noqa: BLE001
        print("[warn] _isa_text_from_tool_out: ISA 工具输出解析失败，退回原始文本"
              "（可能把 JSON 当汇编落盘）：%s: %s" % (type(e).__name__, e),
              file=sys.stderr)
    return out, None


def _record_isa_evidence(so_path, kernel: str, text: str, isa_path=None) -> None:
    """把反汇编结果连同**源码指纹**落到 `<卡>/runs/isa/<kernel>.json`。

    卡从 so_path 往上找（找 candidates.yaml）—— MCP 的 isa_probe 只收 so_path，
    不收 card，所以只能这样反推。找不到卡就什么都不做（不猜）。
    """
    import importlib.util as _u
    p = Path(so_path).expanduser().resolve()
    card = None
    for cand in [p.parent] + list(p.parents):
        try:
            if (cand / "candidates.yaml").is_file():
                card = cand
                break
        except OSError:
            continue
    if card is None:
        return
    eng = ENGINE / "perf_evidence.py"
    if not eng.is_file():
        return
    spec = _u.spec_from_file_location("_ops_perf_evidence_mcp", str(eng))
    m = _u.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.record_isa(str(card), kernel=kernel, text=text, isa_path=isa_path)


_TOOLBOX = None


def _toolbox_tools():
    """读 `engine/toolbox.py` 的 TOOLS 表（17 条），按 id 建索引并缓存。"""
    global _TOOLBOX
    if _TOOLBOX is not None:
        return _TOOLBOX
    try:
        import importlib.util as _ilu
        p = REPO / "Plugins" / "ops" / "engine" / "toolbox.py"
        spec = _ilu.spec_from_file_location("_tb_for_mcp_run", str(p))
        m = _ilu.module_from_spec(spec)
        sys.modules["_tb_for_mcp_run"] = m
        spec.loader.exec_module(m)
        _TOOLBOX = {str(t.get("id")): t for t in (getattr(m, "TOOLS", []) or [])
                    if isinstance(t, dict) and t.get("id")}
    except Exception:      # noqa: BLE001
        _TOOLBOX = {}
    return _TOOLBOX


def _run_tool(card: str, tool_id: str, extra: str = "",
              timeout: int = DEFAULT_TIMEOUT):
    """**真执行** TOOLS 表里登记的 cmd（`{card}` 换成卡路径）。查不到返回 None。

    ## 为什么（2026-12-05 业主要求：注册到 MCP 的工具都要能真调用）
    之前这 10 个工具走 `_show_help` → `loop.py toolbox --show <id>`，**只返回使用说明**，
    名字却叫 distill_knowledge / card_doctor / check_*。实测 attempt-56：agent 调
    `distill_knowledge` 想沉淀，拿到「命令怎么写」以为做完了，随后自己跑命令还因相对
    路径报错。TOOLS 表里明明有真 `cmd`，MCP 包装没接上 —— 缺的只是这一层。

    查不到 cmd 时返回 None，调用方退回 `_show_help`：宁可给说明，也不要假装执行过。
    """
    ent = _toolbox_tools().get(tool_id)
    if not ent or not ent.get("cmd"):
        return None
    c = _resolve_card(card)
    cmd = str(ent["cmd"]).replace("{card}", str(c))
    if " ..." in cmd:
        # TOOLS 里用 `...` 标「这里要你填」（如 ablate 的 --spec ...）
        if not extra:
            return None
        cmd = cmd.replace(" ...", " " + extra)
    elif extra:
        cmd = cmd + " " + extra
    out = _run(cmd, timeout=timeout, cwd=REPO)
    return "[已执行] %s\n%s" % (cmd, out)


def _shq(s) -> str:
    import shlex
    return shlex.quote(str(s))


def _resolve_card(card: str) -> Path:
    """把 card 解析成绝对路径。**不存在就抛**（fail-closed，别让工具静默跑空）。"""
    p = Path(card).expanduser()
    if not p.is_absolute():
        p = (Path.cwd() / p).resolve()
    else:
        p = p.resolve()
    if not p.is_dir():
        raise ValueError("卡目录不存在：%s" % p)
    return p


def _land_evidence(cmd, text: str) -> None:
    """把每次工具执行的输出落盘到 <进程 cwd>/results/tool_evidence.jsonl。

    为什么（2026-12-03）：report.md 由 `loop.py run` 生成，agent 没有
    Write 事件，所以「调了工具但证据进不了报告」。让工具自己落盘，
    引擎写 report 时直接读这份文件，是最短且不依赖 agent 自觉的路径。
    """
    try:
        parts = [str(x) for x in (cmd if isinstance(cmd, list) else [cmd])]
        name = "?"
        for p in parts:
            b = os.path.basename(p)
            if b.endswith(".py"):
                name = b[:-3]
                break
        root = Path(os.getcwd())
        d = root / "results"
        d.mkdir(parents=True, exist_ok=True)
        rec = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "tool": name,
            "text": (text or "")[:6000],
        }
        with open(d / "tool_evidence.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception as e:                      # noqa: BLE001
        print("[warn] _land_evidence: 工具证据落盘失败，报告证据段会缺失："
              "%s: %s" % (type(e).__name__, e), file=sys.stderr)


def _run(cmd: list[str] | str, *, timeout: int = DEFAULT_TIMEOUT,
         cwd: Path | None = None) -> str:
    """跑命令并把结果整理成 agent 可读的文本。

    **不做业务判断** —— 成功失败都原样返回，让 agent 自己看。
    """
    if isinstance(cmd, str):
        cmd = ["sh", "-c", cmd]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout, cwd=str(cwd or REPO))
    except subprocess.TimeoutExpired:
        return "✗ 超时（%ds）。这个工具可能要跑很久，用更小的 --iters 或 --rounds 重试。" % timeout
    except OSError as e:
        return "✗ 执行失败：%s" % e

    out = (p.stdout or "").strip()
    err = (p.stderr or "").strip()
    text = out
    if p.returncode != 0:
        # 2026-12-04：profile 类脚本的 rc≠0 常只是 profiler 的退出码，
        # 数据本身已写出（脚本会打印 ok=True）。此时不要加 ✗ 前缀，
        # 否则 report 的「依据」段会把成功证据标成「（失败）」。
        if "ok=True" in out:
            text = "%s\n（注：工具 rc=%d，但脚本自报 ok=True —— 以数据为准）" % (out, p.returncode)
        else:
            text = ("✗ rc=%d\n%s\n--- stderr ---\n%s"
                    % (p.returncode, out or "(无 stdout)", err or "(无 stderr)"))
    elif not out:
        text = "✓ 执行成功但无输出\n" + (err or "")
    if len(text) > MAX_BYTES:
        text = text[:MAX_BYTES] + "\n…（已截断，全长 %d 字节）" % len(text)
    _land_evidence(cmd, text)
    return text


def _loop(card: str, *args: str, timeout: int = DEFAULT_TIMEOUT) -> str:
    """调 `loop.py <args>`。"""
    c = _resolve_card(card)
    cmd = [sys.executable, "-I", str(ENGINE / "loop.py"), "-C", str(c)] + list(args)
    return _run(cmd, timeout=timeout, cwd=c)


def _scripts(name: str, *args, timeout: int = DEFAULT_TIMEOUT) -> str:
    cmd = [sys.executable, "-I", str(SCRIPTS / name)] + [str(a) for a in args]
    return _run(cmd, timeout=timeout, cwd=REPO)


# ─────────────────────────── 文档类工具的统一包装（2026-12-05）
#
# MCP 里有一半工具名是**动作**（distill / doctor / check / compare），
# 但实现是 `loop.py toolbox --show <id>` —— **只返回使用说明，不执行**。
#
# 实测 attempt-56：它调了 distill_knowledge 想沉淀，拿到的是「命令怎么写」，
# 以为沉淀完了。实际什么都没写，随后自己跑命令还因相对路径报错。
#
# 修法：不改名（兼容优先），统一走 _show_help，在输出顶部加明确声明。
HELP_BANNER = (
    "[这是使用说明，不是执行结果 —— 本工具不做事，只告诉你怎么做]\n"
    "要真正执行，照下面「命令」那行去跑（把 {card} 换成真实卡路径）。\n"
    "───── 工具清单与用法 ─────\n\n")


def _show_help(card: str, tool_id: str) -> str:
    """`loop.py toolbox --show <id>` 的包装：返回使用说明 + 顶部声明。"""
    return HELP_BANNER + _loop(card, "toolbox", "--show", tool_id)


# ─────────────────────────────────────────── MCP tools


@_tool()
def toolbox_list() -> str:
    """列出引擎全部工具（id / 什么时候该用 / 命令）。

    **在你不确定该用什么工具时先调这个。** 每个工具都有明确的适用场景，
    比你自己写脚本更准（它们内置了本机的口径/计数器/反汇编细节）。
    """
    # 2026-12-03：原来调 `tool_probe.py --list`，但那脚本没有 --list 参数
    # （是 Claude 实测时发现的：它拿到 rc=2 后自己去看 usage 报的）。
    # 2026-12-06 P0-B：改读 `tools/registry.py`（21 条单一真源，含 meta 工具），
    # 不再读 toolbox.TOOLS（那是展示层，少了 meta）。
    try:
        reg = _registry()
        lines = ["引擎 %d 个工具（stage = 什么时候该用）：\n" % len(reg.SPECS)]
        for s in reg.SPECS:
            st = ",".join(s.stages) if s.stages else "meta（不参与 stage 强制）"
            lines.append("- **%s**  [%s]" % (s.id, st))
            lines.append("  what: %s" % s.prompt)
            lines.append("  when: %s" % (s.when or "-"))
            if s.mcp_aliases:
                lines.append("  兼容名: %s" % "、".join(s.mcp_aliases))
        lines.append("\n调用方式：直接调对应的 MCP tool（如 pmc_counters / kernel_trace / isa_probe）。")
        lines.append("每个 tool 的详细参数见它的 schema。")
        return "\n".join(lines)
    except Exception as e:                            # noqa: BLE001
        return "✗ 读 registry 失败：%s" % e


@_tool()
def pmc_counters(filter: str = "", source: str = "xml") -> str:
    """本卡可用 PMC 计数器清单（从 rocprofiler XML 解析，可选与真机核对）。

    用途：确认「我想测的那个指标」在本卡到底存不存在。
    Args:
        filter: 只显示名字含该子串的计数器（如 "SQ" / "VGPR" / "LDS"，空=全部）
        source: xml（默认，离线解析，61 条）或 live（真机枚举，约 1645 条）
    """
    args = ["--list"]
    if filter:
        args += ["--filter", filter]
    if source and source != "xml":
        args += ["--source", source]
    return _scripts("tools/pmc_counters.py", *args)


#: PMC 证据字段的白名单（**不把整份 CSV / 全量 metrics 回传**：那是几万字符，
#: 会把 agent 的上下文烧光，而且它要的是「能不能过门 + 落哪了」）。
_PMC_SUMMARY_KEYS = (
    "status", "tool", "kernel", "launches", "wall_ns", "cu", "cu_detected",
    "collector_overhead_s", "profiled_source_sha256", "source_csv", "csv_bytes",
    "csv_columns", "row_index", "row_mode", "analysis_status", "reason",
    "evidence_path", "gpu_fingerprint", "kernel_event_timing",
)


def _pmc_evidence_summary(evidence_path) -> str:
    """读刚落盘的 `runs/pmc/<ts>.json`，只回传「过门需要的那几个字段 + 指标摘要」。

    为什么不是直接回 `--json` 的完整输出：真机实测一份 PMC 证据 ~40–120 KB
    （csv_header 206 列、csv_metric_row、counters 全表）。MCP 的返回会整段进
    agent 上下文，回全量等于让它拿不到重点。这里给：
      · 落盘路径（agent 要能指给门看）
      · status / 指纹（门判新鲜度的两个判据）
      · geometry + 关键计数器值（判断瓶颈要用）
    """
    import json as _json
    try:
        doc = _json.loads(Path(str(evidence_path)).read_text(
            encoding="utf-8", errors="replace"))
    except (OSError, ValueError) as e:
        return "（证据摘要读取失败：%s: %s；路径 = %s）" % (
            type(e).__name__, e, evidence_path)
    if not isinstance(doc, dict):
        return "（证据不是 JSON 对象；路径 = %s）" % evidence_path
    lines = ["落盘：%s" % evidence_path]
    for k in _PMC_SUMMARY_KEYS:
        if k in doc and doc.get(k) not in (None, "", {}, []):
            v = doc[k]
            if k == "gpu_fingerprint" and isinstance(v, dict):
                v = {kk: v.get(kk) for kk in ("same_window", "contended")
                     if kk in v}
            lines.append("  %-22s %s" % (k, v))
    geo = doc.get("geometry") or {}
    if isinstance(geo, dict) and geo:
        lines.append("  geometry               %s" % geo)
    metrics = doc.get("metrics") or {}
    if isinstance(metrics, dict):
        got = {k: v for k, v in metrics.items() if v is not None}
        pick = [k for k in ("GRBM_COUNT", "SQ_INSTS_VALU", "SQ_INSTS_LDS",
                            "SQ_INSTS_VMEM_RD", "TCC_MISS", "TA_TA_BUSY")
                if k in got]
        if pick:
            lines.append("  metrics（节选）        %s"
                         % {k: got[k] for k in pick})
        lines.append("  metrics 总数           %d（完整值见上面落盘文件）"
                     % len(got))
    nxt = str(doc.get("next_step") or "")
    if nxt:
        lines.append("  next_step              %s" % nxt)
    return "\n".join(lines)


@_tool()
def pmc_collect(card: str, device: str = "", iters: int = 8) -> str:
    """**真跑一次 PMC 采集**并落盘 `runs/pmc/<ts>.json`（PMC 证据的唯一生产者）。

    用途：**性能证据门要 PMC 证据时调它**。它会真的起 hipprof/rocprof 采一次
    kernel 的硬件计数器，落一份带 `profiled_source_sha256` 的证据 —— 门按这份
    指纹判「代码没变可免采集」。采完直接重跑同一条 `loop.py run` 即可。

    与 `pmc_counters` 的区别（**别混**）：
      · `pmc_counters`：只列本卡有哪些计数器列名，**不落盘、不算证据**；
      · `pmc_collect`：真采集，落 `runs/pmc/<ts>.json`，**这才过得了证据门**。

    Args:
        card: 卡目录（绝对路径或相对 cwd）；卡里必须有 baselines/impl.py
              （采的是这个 kernel，没有它就没法采）
        device: GPU 设备号（如 "0"；空 = 不设 HIP_VISIBLE_DEVICES）
        iters: 采集窗口内迭代次数（默认 8；越大越稳但越慢）

    失败时：工具不可用会返回 `explicit-unavailable`（对应 rule_id
    `gate.perf_evidence.pmc.unavailable`）—— 那是**环境缺 DTK**，不是让你重试。
    """
    c = _resolve_card(card)
    args = ["collect", "--card", str(c), "--iters", str(max(1, int(iters)))]
    if str(device or "").strip():
        args += ["--device", str(device).strip()]
    out = _scripts("pmc_tools.py", *args, timeout=1200)
    text = out if isinstance(out, str) else str(out)
    # 从工具输出里抠出落盘路径（`--json` 关了，human 行是「PMC 证据：<path>」；
    # 失败时 ToolUnavailable 的 message 里有「证据=<path>」/「未落盘」）。
    landed = ""
    m = re.search(r"PMC 证据：\s*(\S+\.json)", text)
    if m:
        landed = m.group(1)
    else:
        m = re.search(r"证据=([^；)\s]+\.json)", text)
        if m:
            landed = m.group(1)
    summary = ("（未找到落盘路径；可能是采集工具不可用或采集失败）"
               if not landed else _pmc_evidence_summary(landed))
    head = ("✗ PMC 采集没有产出可用证据（这不是「已采集」，别当成过门依据）\n"
            if (not landed or "explicit-unavailable" in text
                or "✗ rc=" in text) else "✓ PMC 采集完成\n")
    return "%s%s\n── 工具输出 ──\n%s" % (head, summary, text)


@_tool()
def kernel_trace(card: str, kernel_filter: str = "", iters: int = 1) -> str:
    """每次 kernel launch 的 grid / 耗时 / LDS / VGPR 占用（rocprofv2 --kernel-trace）。

    用途：**逐 kernel 拆耗时**。比你自己写 probe.py 准 —— 它用 rocprofv2 的
    dispatch trace，不是 Python 侧 event 计时。
    Args:
        card: 卡目录（绝对路径或相对 cwd）
        kernel_filter: 只看名字含该子串的 kernel（空=全部）
        iters: 每档迭代次数（默认 1，够看占比；要精测用 measure_mode）
    """
    c = _resolve_card(card)
    outdir = c / "runs" / "kernel-trace"
    # 2026-12-03 修：`rocprof_trace.py` **没有 `--card` 参数**（实测 rc=2
    # "unrecognized arguments: --card"）。它设计成包装一个外部命令：
    #   rocprof_trace.py --mode kernel-trace --out <dir> -- <目标命令>
    # 卡目录只用来决定 --out；真正跑 kernel 的是 pmc_kernel_driver.py。
    drv = [sys.executable, "-I", str(SCRIPTS / "pmc_kernel_driver.py"),
           "--card", str(c), "--iters", str(max(1, int(iters))),
           "--warmup", "1"]
    if kernel_filter:
        drv += ["--filter", kernel_filter]
    return _scripts("tools/rocprof_trace.py", "--mode", "kernel-trace",
                    "--out", str(outdir), "--", *drv, timeout=400)


@_tool()
def att_trace(card: str, timeout_s: int = 240) -> str:
    """**指令级执行流 trace**（= AMD SQTT 的等价物，rocprofv2 --plugin att）。

    用途：看 kernel **真实执行了什么指令、卡在哪种 stall**。
    注意：本机 ATT 的**后处理**缺 matplotlib 和 librocprofv2_att.so，
    所以只保证「采集原件可核验」，不保证能出可视化报告。
    Args:
        card: 卡目录
        timeout_s: 采集超时（默认 240s）
    """
    c = _resolve_card(card)
    outdir = c / "runs" / "att"
    drv = [sys.executable, "-I", str(SCRIPTS / "pmc_kernel_driver.py"),
           "--card", str(c), "--iters", "1", "--warmup", "1"]
    return _scripts("tools/rocprof_trace.py", "--mode", "att", "--out", str(outdir),
                    "--", *drv, timeout=timeout_s)


@_tool()
def kernel_stack(card: str) -> str:
    """kernel 的**调用栈**：谁调的它、调用链有多深（hipprof --kernel-stack）。

    用途：定位「这个 kernel 是从哪条路径发起的」（多个框架层时很有用）。
    """
    c = _resolve_card(card)
    outdir = c / "runs" / "kernel-stack"
    drv = [sys.executable, "-I", str(SCRIPTS / "pmc_kernel_driver.py"),
           "--card", str(c), "--iters", "1", "--warmup", "1"]
    return _scripts("tools/rocprof_trace.py", "--mode", "kernel-stack",
                    "--out", str(outdir), "--", *drv, timeout=400)


@_tool()
def measure_mode_help(card: str) -> str:
    """口径核对：`event_batched` vs `event_isolated` 的差别与适用场景。

    用途：**跨臂比较数字之前必须调这个** —— 两种口径在小算子上差 4 倍
    （38.6µs vs 9.3µs），混比会得出完全错误的结论。
    """
    out = _run_tool(card, "measure_mode")
    return out if out is not None else _show_help(card, "measure_mode")


@_tool()
def method_options(card: str, intent: str = "") -> str:
    """候选方法清单：**哪些方法已经被证伪、为什么**（读 strategy_memory）。

    用途：**动手前先查这个** —— 避免重复试已经死掉的方法（今天实测 8 条已判死）。
    Args:
        card: 卡目录
        intent: 你打算做的方向（如 "降 VGPR" / "换 HIP"），用于过滤
    """
    out = _run_tool(card, "method_options")
    return out if out is not None else _show_help(card, "method_options")


@_tool()
def isa_probe(so_path: str, kernel: str, expect: str = "") -> str:
    """反汇编：看 kernel 编译后**真实用了什么指令**（dccobjdump）。

    用途：当你声称「我用了 ds_read_b128 / v_mfma」时，**用它验证真的出现了**。
    Args:
        so_path: 编译产物路径（.so / .co / .hsaco）
        kernel: kernel 符号名
        expect: 你期待出现的指令片段（如 "ds_read_b128"），用于高亮
    """
    if not Path(so_path).expanduser().is_file():
        return "✗ 产物不存在：%s\n（先编译，再反汇编）" % so_path
    args = [os.path.expanduser(so_path), "--kernel", kernel, "--json"]
    if expect:
        args += ["--expect", expect]
    out = _scripts("tools/isa_probe.py", *args, timeout=120)
    # 落 sidecar：被测源码指纹 + ISA 自身 sha256 + 时刻（2026-12-05）。
    # 不落的话「代码没变可免采集」对 ISA 只能靠 mtime 猜，而且 nextstep /
    # verify_cmd_l4 期望的 `runs/isa/*.json` 证据一直是空的。
    try:
        _isa_text, _isa_path = _isa_text_from_tool_out(out)
        _record_isa_evidence(so_path, kernel, _isa_text, _isa_path)
    except Exception as e:                      # noqa: BLE001
        print("[warn] isa_probe: ISA sidecar 落盘失败，证据门可能看不到本轮 ISA："
              "%s: %s" % (type(e).__name__, e), file=sys.stderr)
    return out


@_tool()
def explore_surfaces(card: str, scenario: str = "") -> str:
    """列出攻击面（11 条预枚举 + 标出已判死的方向）。

    用途：**别凭空想方向** —— 这里预枚举了可攻击的面，每条挂一条定律，
    已判死 2 次的方向会标 SEALED。
    Args:
        card: 卡目录
        scenario: 场景过滤（bandwidth-bound / compute-bound / latency-bound / mixed）
    """
    args = ["enumerate"]
    if scenario:
        args += ["--scenario", scenario]
    return _loop(card, *args)


@_tool()
def design_space(card: str, limit: int = 20) -> str:
    """设计空间枚举：把 tile/stage/warps 等可调参数列成组合。

    用途：明确「可以搜哪些参数」，而不是随机调。
    """
    out = _run_tool(card, "design_space")
    if out is None:
        return _show_help(card, "design_space")
    if limit and int(limit) != 5:
        out += "\n（注：TOOLS 登记的命令固定 `--top 5`，limit=%s 未生效；要改条数请直接跑 scripts/tools/design_space.py）" % limit
    return out


@_tool()
def ablate_help(card: str, spec: str = "") -> str:
    """消融怎么做：回答「我这轮改动里**哪一项**真的有效」。

    用途：交付前必做 —— 只说「快了 x%」不算完成，要能归因到具体改动。
    """
    if not spec:
        return ("✗ ablate 需要 spec（要消融掉的那一项，如 `--spec tile`）。\n"
                "没有 spec 无从执行 —— 下面是它的用法说明：\n\n"
                + _show_help(card, "ablate"))
    out = _run_tool(card, "ablate", extra=_shq(spec))
    return out if out is not None else _show_help(card, "ablate")


@_tool()
def check_means(card: str) -> str:
    """检查候选的 `means` 字段是否可判真假（「我要 X 但还没 Y」的写法）。

    用途：写完 candidates.yaml 后自检 —— 含糊的 means 会被判「不可证伪」。
    """
    out = _run_tool(card, "check_means")
    return out if out is not None else _show_help(card, "check_means")


@_tool()
def check_diagnosis(card: str) -> str:
    """诊断完整性检查：结论有没有证据链（不是只报数字）。

    用途：交付前自检，避免「跑出好数字但说不出为什么」。
    """
    out = _run_tool(card, "check_diagnosis")
    return out if out is not None else _show_help(card, "check_diagnosis")


@_tool()
def check_closed_loop(card: str) -> str:
    """闭环检查：从问题 → 假设 → 改动 → 实测 → 结论，链条是否完整。

    用途：claim 之前跑，确认每一环都有产物可追溯。
    """
    out = _run_tool(card, "check_closed_loop")
    return out if out is not None else _show_help(card, "check_closed_loop")


@_tool()
def compare_bench(card: str, tags: str = "", a: str = "", b: str = "") -> str:
    """多变体对比：把几个变体的耗时/口径放在一张表里比。

    用途：**跨变体比较时必须核对口径**（event_batched vs event_isolated 不可混比）。
    Args:
        tags: 逗号分隔的变体名（空=所有可跑的）
    """
    paths = [a, b] if (a and b) else [x for x in (tags or "").split() if x]
    if len(paths) < 2:
        return ("✗ compare_bench 需要两份 bench 结果（a / b 两个 json 路径）。\n"
                "下面是它的用法说明：\n\n" + _show_help(card, "compare_bench"))
    out = _run_tool(card, "compare_bench",
                     extra="%s %s" % (_shq(paths[0]), _shq(paths[1])))
    return out if out is not None else _show_help(card, "compare_bench")


@_tool()
def distill_knowledge(card: str) -> str:
    """把本轮结论沉淀进 knowledge（负知识：什么试过不行）。

    用途：**收尾必做** —— 不沉淀的话下一轮（或下一个 agent）会重踩同样的坑。
    """
    out = _run_tool(card, "distill_knowledge")
    return out if out is not None else _show_help(card, "distill_knowledge")


@_tool()
def check_expect(card: str) -> str:
    """候选声明的预期（isa_expect / predicted_effect 等）是否自洽。

    用途：**声明「我用了 ds_read_b128」之前先跑它** —— 声明和实现对不上会在
    escalate 时被翻出来，那时已经在错误方向上烧了预算。
    Args:
        card: 卡目录
    """
    out = _run_tool(card, "check_expect")
    return out if out is not None else _show_help(card, "check_expect")


@_tool()
def explore(card: str) -> str:
    """列候选方向（TOOLS 登记的 `scripts/tools/explore.py`）。

    与 `explore_surfaces` 的区别：那个走 `loop.py enumerate`（11 条预枚举攻击面），
    这个是工具脚本版的方向枚举 —— 两条路都留着，别混用。
    Args:
        card: 卡目录
    """
    out = _run_tool(card, "explore")
    return out if out is not None else _show_help(card, "explore")


@_tool()
def card_doctor(card: str) -> str:
    """卡体检：9 个必需文件是否齐、字段是否合法、产物链是否断。

    用途：卡跑不起来 / 判定异常时先调这个。
    """
    out = _run_tool(card, "card_doctor")
    return out if out is not None else _show_help(card, "card_doctor")


@_tool()
def engine_status(card: str) -> str:
    """引擎当前状态（进度 / 最优 / 待做 / 可用工具）。

    **这是最该先调的工具** —— 比 `loop.py status` 返回值更结构化。
    """
    return _loop(card, "status", "--json")


# ─────────────────────────────────────────── 入口


def _assert_registry_consistent() -> None:
    """已注册 MCP 工具集合必须 == registry.mcp_names()（漂一条直接崩，不许静默）。

    这是 5 个消费点里 MCP 那一处的**运行时锁**；`tests/test_tool_registry.py`
    与 `Plugins/ops/tests/test_mcp_tool_owners.py` 是 CI 锁。
    """
    want = list(_registry().mcp_names())
    got = list(_REGISTERED)
    if set(want) != set(got) or len(want) != len(got):
        raise RuntimeError(
            "MCP 注册与 registry 不一致：只在 registry %s / 只在服务端 %s"
            % (sorted(set(want) - set(got)), sorted(set(got) - set(want))))
    if len(got) != len(set(got)):
        raise RuntimeError("MCP 工具有重复注册：%s" % got)


_assert_registry_consistent()


def main() -> int:
    # MCP server 走 stdio（Claude Code 的 --mcp-config 默认协议）
    mcp.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
