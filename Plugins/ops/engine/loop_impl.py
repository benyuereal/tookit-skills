#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""loop 的 impl 契约 / 报告渲染（P3.3 附加层 = 计划 §3.2 的 loop_impl.py）。

报告模板片段、MCP 调用证据、证据门、base 健康检查、write_report。
**纯搬运**，函数体未改。"""

import json
import os
import re
import subprocess
import sys
import traceback
import tempfile
import time
from pathlib import Path

# ---- P3.3：兄弟模块加载（复用 engine/_loader.py 的唯一实现）----
_ENGINE_DIR = Path(__file__).resolve().parent
if str(_ENGINE_DIR) not in sys.path:
    # `python3 -I` 下脚本目录不进 sys.path（同 deliverable.py / yaml_edit.py）
    sys.path.insert(0, str(_ENGINE_DIR))
from _loader import sibling as _loader_sibling  # noqa: E402


def _sibling(name):
    """加载 engine/ 下的兄弟模块；**文件不存在时返回 None**。

    与 loop.py::_engine 同一语义、同一个 sys.modules key（`_ops_engine_<name>`）；
    真正的加载实现只有 `engine/_loader.py::sibling` 一份。
    """
    if not (_ENGINE_DIR / (name + ".py")).is_file():
        return None
    return _loader_sibling(name)


_OUTPUT = _sibling("loop_output")
_engine = _sibling  # loop.py::_engine 的同实现（按路径加载）

# ---- 跨模块名字（纯搬运：定义仍在原模块，这里只做名字引用）----
_agent_cmd = _OUTPUT._agent_cmd
artifact_dir = _OUTPUT.artifact_dir



















#: `action` 字段的取值词表 —— 与 `JUDGMENT-TABLE.md` 的 action 名一致。
#: 只登记**账本会写到的**（不是全部 12 类）：`run` 写 ab_test，其余子命令
#: 各写自己的名字。新增子命令时只改这里一处。
_ACTION_OF_CMD = {
    "run": "ab_test",
    "claim": "claim",
    "promote": "promote",
    "report": "deliver",
    "record": "ab_test",
    "ablate": "ablate",
    "paired": "paired",
    "verify": "claim",
}


#: 变体名/实现路径 → 技术栈。**按前缀匹配，判不出就是 unknown**。
#: 为什么不从源码 import 判断：那要跑代码（有毒风险）；名字前缀是本仓的约定。
















# ---------------------------------------------------------------- impl 契约
#: 交付物 `impl` 的合法形态：`<路径>.py:<入口>`，可带 `— <一句话说明>`
#: （与 opbench harness 的 `.split("—")[0]` 同口径）。入口允许点分（类属性）。
















# 报告模板：文本（标题 / 表格 / 说明）全在 `instrument/prompts/report.md`，
# 本文件只把实测数字和行数据填进去。按 `<!-- name -->` 分片段；非最后一段去掉
# 与下一标记之间的分隔换行，最后一段（wr_main）原样读到文件末尾。
_REPORT_TPL = (Path(__file__).resolve().parents[1]
               / "instrument" / "prompts" / "report.md")

_REPORT_MARK = re.compile(r"^<!-- (\w+) -->\n", re.M)

_REPORT_PH = re.compile(r"\{\{(\w+)\}\}")



def _report_fragments():
    """`report.md` 的命名片段（`<!-- name -->` 分隔）。"""
    text = _REPORT_TPL.read_text(encoding="utf-8")
    marks = list(_REPORT_MARK.finditer(text))
    frags = {}
    for i, m in enumerate(marks):
        start = m.end()
        if i + 1 < len(marks):
            body = text[start:marks[i + 1].start()]
            if body.endswith("\n"):          # 片段之间的分隔换行
                body = body[:-1]
        else:
            body = text[start:]              # 最后一段：保留文件末尾的原样
        frags[m.group(1)] = body
    return frags



def _report_fill(tpl, **ctx):
    return _REPORT_PH.sub(lambda m: str(ctx.get(m.group(1), "")), tpl)



#: 本轮 transcript 里有没有真的调用 MCP 工具（不是文本提及）。
#:
#: 2026-12-03 B 方案：证据门从 Write/Edit 挪到「引擎生成 report 时检查」——
#: report.md 是 write_report 写的，agent 没有 Write 事件，原来的门永远不触发。
_TOOL_EVIDENCE_NAMES = ("kernel_trace", "pmc_counters", "isa_probe", "att_trace",
                        "kernel_stack", "where_time_goes", "why_slow")



def _mcp_calls_this_round():
    """扫当前会话 transcript，返回本轮调过的 MCP 工具名集合。

    找 transcript 的路径：claude 把会话写在 `~/.claude/projects/<cwd slug>/*.jsonl`。
    拿不到就返回空集（fail-open：不因为是新环境就把所有 run 判 invalid）。
    """
    import glob as _glob
    import os as _os
    try:
        cwd = _os.getcwd()
        slug = cwd.replace("/", "-")
        cands = _glob.glob(_os.path.expanduser(
            "~/.claude/projects/%s/*.jsonl" % slug))
        if not cands:
            return set()
        newest = max(cands, key=_os.path.getmtime)
        names = set()
        with open(newest, encoding="utf-8", errors="replace") as fh:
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
                        names.add(str(b.get("name")).replace("mcp__ops-toolbox__", ""))
        return names
    except Exception:                                 # noqa: BLE001
        return set()



#: evidence 段算「填了」的判据（业主：一个数字 + 一个名字即可，不卡格式）
_EVIDENCE_WORDS = ("kernel", "pmc", "占比", "ms", "%", "us", "µs", "vgpr", "lds")



def _evidence_filled(text):
    """evidence 段填了吗。只看非注释、非空的实质行。"""
    if not text:
        return False
    body = []
    in_comment = False
    for line in str(text).splitlines():
        st = line.strip()
        if st.startswith("<!--"):
            in_comment = True
            continue
        if in_comment:
            if "-->" in st:
                in_comment = False
            continue
        if st:
            body.append(st)
    if not body:
        return False
    joined = "\n".join(body)
    if "未调用工具" in joined:                        # 明确声明没调，算合规
        return True
    # ★ 模板占位本身也算「没填」——它是引擎写的提示，不是 agent 的依据。
    # 实测（2026-12-03）：占位文本「（本轮已调用：kernel_trace —— 把关键数字贴这里）」
    # 含 kernel 和 %，会被关键词判据误判成已填 → 门形同虚设。
    if "把关键数字贴在这里" in joined or "本轮已调用：" in joined:
        return False
    return any(w.lower() in joined.lower() for w in _EVIDENCE_WORDS)



def _shape_section(rec, card):
    """B4：逐档耗时表（base vs cand），**每档独立一行，禁止跨档对比**。

    实测踩过：pub-4096 的 0.2886 与 pub-2048 的 0.17 被写成一句
    「0.2886 vs 0.17」—— 那是 §2 shape 混标的同类错误。
    """
    rows = []
    # ① 记录自带逐档数据（shapes）
    shp = (rec or {}).get("shapes")
    if isinstance(shp, list) and shp:
        for s in shp:
            if not isinstance(s, dict):
                continue
            rows.append((str(s.get("uuid") or s.get("shape") or "?"),
                         s.get("base_ms"), s.get("median_ms") or s.get("cand_ms")))
    # ② 单档记录
    if not rows:
        rows.append((str((rec or {}).get("shape") or "?"),
                     (rec or {}).get("base_ms"), (rec or {}).get("cand_ms")))
    out = ["## 3. 逐档耗时（**每档独立，禁止跨档对比**）", "",
           "| 档位 | base (ms) | 本实现 (ms) | Δ |", "|---|---|---|---|"]
    for name, b, c in rows:
        try:
            bf, cf = float(b), float(c)
            d = "%.2f%%" % ((cf / bf - 1.0) * 100.0) if bf else "?"
            out.append("| `%s` | %.4f | %.4f | %s |" % (name, bf, cf, d))
        except (TypeError, ValueError):
            out.append("| `%s` | %s | %s | ? |" % (name, b or "未测", c or "未测"))
    out += ["", "> ⚠️ 各档 base 不同，**只能同档内比 Δ**；不许拿 4096 的数比 2048。", ""]
    return "\n".join(out)



def _check_evidence_gate(report_path, mcp_names):
    """B3：report 的「依据」段填了吗。返回 (ok, why)。

    判据（业主：一个数字 + 一个名字即可）：
      · 本轮没调分析类工具 → 通过（evidence 段会是「未调用工具」）
      · 调了但 evidence 段仍是模板注释/空 → 不过
      · 段里出现 kernel/pmc/占比/ms/% 等 → 通过
    """
    try:
        txt = Path(str(report_path)).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return True, ""                    # 读不到就 fail-open，不误伤
    # 抠出「## 7. 依据（工具输出）」到下一个 ## 之间
    m = re.search(r"##\s*依据（工具输出）\s*(.*?)(?=\n##\s|\Z)", txt, re.S)
    seg = m.group(1) if m else ""
    hits = [n for n in (mcp_names or ()) if n in _TOOL_EVIDENCE_NAMES]
    if not hits:
        return True, ""                    # 没调分析类工具，不要求
    if _evidence_filled(seg):
        return True, ""
    return False, ("本轮调过 %s，但 report 的「依据」段没有数字。"
                   "把工具返回的关键数字（kernel 名 + 耗时/占比）贴进 `## 7. 依据（工具输出）` 段"
                   % ", ".join(sorted(hits)))



def _base_health(card, shape, base_ms):
    """本次 retested 分母健康吗。返回 {ok, deviation_pct, history_ms, why}。

    2026-12-04：attempt-24 的 pub-4096 base 重测成 0.30432，
    历史最好 0.2894（上臂）/ 任务线 0.2880 —— 慢 5%，是坏分母。
    对坏分母算 delta 会把「其实只慢 0.5%」放大成「慢 4.89%」。
    """
    out = {"ok": True, "deviation_pct": None, "history_ms": None, "reason": ""}
    try:
        _b = float(base_ms)
    except (TypeError, ValueError):
        return out
    if not _b:
        return out
    # 历史最好：账本里同 shape 的最快 base_ms。
    # **必须多根查**：真臂的账本在 .artifacts/<arm>/<op>_<attempt>/runs/loop，
    # 卡内 runs/loop 只是拷进去的旧数据（实测 read_records(card) 拿不到本轮）。
    try:
        best = None
        _roots = [Path(str(card)) / "runs" / "loop"]
        try:
            _roots.append(artifact_dir(Path(str(card))) / "runs" / "loop")
        except Exception:                             # noqa: BLE001
            pass
        _roots.append(Path.cwd() / "runs" / "loop")
        for _rd in _roots:
            if not _rd.is_dir():
                continue
            for _f in sorted(_rd.glob("*.jsonl")):
                for _ln in _f.read_text(encoding="utf-8", errors="replace").splitlines():
                    _ln = _ln.strip()
                    if not _ln:
                        continue
                    try:
                        r = json.loads(_ln)
                    except ValueError:
                        continue
                    if str(r.get("shape") or "") != str(shape or ""):
                        continue
                    rb = r.get("base_ms")
                    if isinstance(rb, (int, float)) and not isinstance(rb, bool) and rb > 0:
                        if best is None or rb < best:
                            best = float(rb)
        # ★ 优先用**任务线 must_beat** 作为水位参照（最可靠）：
        # attempt-24 实测：pub-4096 全轮 base 在 0.303–0.306，而任务线 0.2880
        # → 整轮窗口偏慢 5%+，不是单条脏。用账本最快 base（本臂 0.3030）比不出来。
        _must = {}
        try:
            _defn = Path(str(card)).parent.parent.parent / ".." / "tasks"
            for _dp in (Path.cwd() / "tasks", Path(str(card)).parents[3] / "tasks"):
                _f = _dp / str(Path(str(card)).name) / "definition.json"
                if _f.is_file():
                    _must = json.loads(_f.read_text(encoding="utf-8")).get("must_beat") or {}
                    break
        except Exception as e:                        # noqa: BLE001
            print("[warn] _base_health: 读 tasks/definition.json 的 must_beat 失败，"
                  "基准水位只能退回账本最快值：%s: %s" % (type(e).__name__, e),
                  file=sys.stderr)
        _limit = None
        for _k, _v in (_must or {}).items():
            if str(_k) == str(shape or ""):
                try:
                    _limit = float(_v)
                except (TypeError, ValueError):
                    pass
        if _limit:
            out["must_beat"] = _limit
            dev2 = (_b / _limit - 1.0) * 100.0
            out["deviation_vs_must_pct"] = round(dev2, 3)
            if dev2 > 3.0:
                out["ok"] = False
                out["reason"] = ("本次重测分母 %.5f 比任务线 %.4f 慢 %.2f%% —— "
                              "整轮窗口偏慢，Δ 不可信（对任务线算只有 %+.2f%%）"
                              % (_b, _limit, dev2, (_limit / _b - 1.0) * 100.0))
        if best and out["ok"]:
            out["history_ms"] = best
            dev = (_b / best - 1.0) * 100.0
            out["deviation_pct"] = round(dev, 3)
            if dev > 3.0:
                out["ok"] = False
                out["reason"] = ("本次重测分母 %.5f 比历史最好 %.5f 慢 %.2f%% —— "
                              "疑似脏窗口，Δ 不可信" % (_b, best, dev))
    except Exception as e:                            # noqa: BLE001
        print("[warn] _base_health: 分母健康度检查失败，本次按「健康」放行"
              "（fail-open，Δ 可能不可信）：%s: %s" % (type(e).__name__, e),
              file=sys.stderr)
    return out



def write_report(out_path, card, rec, plan=None, floor=None, cmdline=""):
    """按 opbench 题面的六问，用**实测数据**填一份 report.md 骨架。

    为什么要引擎来写：题面要报告，`next` 驱动实验 —— 形状不同，agent 就会
    判定"跑实验答不了题"而去做调研（实测 mla 会话 24 条 Bash 里 0 条执行 run）。
    把报告和实测一起产出，走引擎才不比直接干活贵。

    **文本在 `instrument/prompts/report.md`**（本条注释以上）：这里只负责把
    记录里的数字格式化成模板占位符的值，以及把逐条数据拼成 block。
    """
    d = rec or {}
    nxt = (plan or {}).get("action")
    frags = _report_fragments()
    # 口径可不可 claim 必须走 `measure_mode.claimable()`（唯一真源）。
    # 原实现是**字符串全等** `== "event_isolated"`，而 ab.py 写的是
    # `"event_isolated, per-iter sync"` ⇒ 永远判「不可 claim」，
    # 哪怕数字本身完全可 claim（实测 op-flash-mla 的 report.md）。
    try:
        import sys as _sys_r
        _sys_r.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
        from tools import measure_mode as _mm_r
        _claimable = _mm_r.claimable(str(d.get("measure_mode") or ""))
    except Exception:                                  # noqa: BLE001
        _claimable = str(d.get("measure_mode") or "") == "event_isolated"
    claim_note = _report_fill(
        frags["wr_claimable"] if _claimable else frags["wr_unclaimable"])
    sig_note = _report_fill(
        frags["wr_significant"] if d.get("significant")
        else frags["wr_insignificant"])
    # ★ 2026-12-04 attempt-23：**§4 必须永远渲染**。
    # 原来 floor 为空时 floor_section="" → 整个 `## 4` 标题消失 →
    # 节号跳成 1,2,5,6,3,7,8,9（实测）。
    floor_section = "## 4. 有效流量与达成率\n\n（本轮未采集地板：没跑 judge/atlas 分母，或 floor.ok=False）\n"
    if floor is not None and getattr(floor, "ok", False):
        floor_section = _report_fill(
            frags["wr_floor"],
            floor_us="%.1f" % (getattr(floor, "t_floor_us", 0) or 0),
            floor_source=getattr(floor, "source", "?"),
            actual_us="%.1f" % (getattr(floor, "t_actual_us", 0) or 0),
            eff_pct="%.1f" % ((getattr(floor, "efficiency", 0) or 0) * 100),
            gate=getattr(floor, "gate", "?"),
            basis=(getattr(floor, "basis", "") or "（见 atlas 卡）"))
    acc = d.get("acc") or {}
    if acc:
        lines = []
        for qs, row in acc.items():
            lines.append(_report_fill(
                frags["wr_acc_item"], qscale=qs,
                max_abs="%.3e" % row.get("max_abs", 0),
                max_ulp="%.2f" % row.get("max_ulp", 0),
                cosine="%.7f" % row.get("cosine", 0),
                nonfinite=row.get("nonfinite", 0)))
        acc_block = "\n".join(lines) + "\n" + _report_fill(
            frags["wr_acc_footer"], tolerance=d.get("tolerance"),
            acc_ok=d.get("acc_ok"))
    else:
        acc_block = _report_fill(frags["wr_acc_missing"])
    next_section = ""
    if nxt:
        next_section = _report_fill(
            frags["wr_next"], next_action=nxt,
            next_why=(plan or {}).get("reason", ""),
            next_cmd=(plan or {}).get("cmd", ""))
    # ══ 2026-12-03 B 方案：evidence 段 + 逐档表 ══
    # 证据门从 Write/Edit 挪到这里：report 由引擎写，agent 没有 Write 事件，
    # 原来的 hook 永远不触发。现在引擎自己在生成时报「本轮调过什么工具」。
    _mcp = _mcp_calls_this_round()
    # ★ WB（2026-12-03）：MCP 工具执行时已把输出落盘到 <attempt>/results/tool_evidence.jsonl。
    # 优先用它填「依据」段 —— 否则 agent 没有 Write 事件，占位语会被判「未填」，
    # 每轮必然 invalid:no_evidence 且不可补救。
    _ev_real = ""
    try:
        _te = _engine("tool_evidence")
        if _te is not None:
            _ev_real = _te.format_evidence(Path.cwd())
    except Exception:                       # noqa: BLE001
        _ev_real = ""
    if _ev_real:
        _ev = _ev_real
    elif _mcp:
        _hits = [n for n in _mcp if n in _TOOL_EVIDENCE_NAMES]
        if _hits:
            _ev = ("（本轮已调用：%s —— 把关键数字贴在这里，如 kernel 名 + 占比%%）"
                   % ", ".join(sorted(_hits)))
        else:
            _ev = ("（本轮已调用 MCP：%s，但都不是分析类；"
                   "如无分析数据，写「未调用工具」）" % ", ".join(sorted(_mcp)))
    else:
        _ev = "未调用工具"
    # ★ 2026-12-03 接 tool_evidence（业主补的通道）：
    # 占位语会被 _evidence_filled 判成「没填」→ 有 mcp 调用就必然 invalid 且不可补救。
    # 所以这里用 MCP server 落盘的 `results/tool_evidence.jsonl` 填真数字。
    try:
        import importlib.util as _ilu
        _te_p = Path(__file__).resolve().parent / "tool_evidence.py"
        if _te_p.is_file():
            _spec = _ilu.spec_from_file_location("_te_for_report", str(_te_p))
            _te = _ilu.module_from_spec(_spec)
            sys.modules["_te_for_report"] = _te
            _spec.loader.exec_module(_te)
            _ev_real = _te.format_evidence(Path.cwd())
            if _ev_real:
                _ev = _ev_real
    except Exception as e:                            # noqa: BLE001
        print("[warn] write_report: tool_evidence 证据段填充失败，报告将退回占位语："
              "%s: %s" % (type(e).__name__, e), file=sys.stderr)
    _shape_sec = _shape_section(rec, card)

    text = _report_fill(
        frags["wr_main"],
        card_name=card.name,
        evidence=_ev,
        shape_section=_shape_sec,
        tag=d.get("tag"),
        measure_mode=d.get("measure_mode"),
        claim_note=claim_note,
        base_ms="%.4f" % (d.get("base_ms") or 0),
        base_mad="%.4f" % (d.get("base_mad") or 0),
        cand_ms="%.4f" % (d.get("cand_ms") or 0),
        mad="%.4f" % (d.get("mad") or 0),
        # 纪律 3：base_source=ledger 表示用了账本旧分母 —— Δ 只作参考，
        # **不许写进报告结论**（报告是交付物，跨窗口的 Δ 会被读成收益）。
        delta=("%+.2f%%" % (d.get("delta_pct") or 0)
               if str(d.get("base_source") or "retested") == "retested"
               else "不写（base_source=ledger：账本旧分母，Δ 不进报告结论）"),
        sig_note=sig_note,
        floor_section=floor_section,
        acc_block=acc_block,
        decision=d.get("decision"),
        why=d.get("reason"),
        cmdline=(cmdline or _agent_cmd(
            "Plugins/ops/engine/loop.py",
            "-C %s run %s" % (card, d.get("tag")))),
        next_section=next_section)
    p = Path(out_path)
    if not p.is_absolute():
        p = Path.cwd() / p
    p.parent.mkdir(parents=True, exist_ok=True)
    # ★ 2026-12-04 attempt-22：**合并 agent 已有的依据段**，不许出现两段。
    #
    # 实测：agent 在 report 末尾自己写了一段「## 7. 依据（工具输出）」（内容更好：
    # 带解读 + 改动说明），引擎又在 §5 后写了一段 → 报告里两个同名段。
    # 这里读旧文件，把 agent 段里**引擎段没有的行**并进来，再覆盖写。
    try:
        if p.is_file():
            _old = p.read_text(encoding="utf-8", errors="replace")
            _m = re.search(r"##\s*依据（工具输出）\s*\n(.*?)(?=\n##\s|\Z)", _old, re.S)
            if _m:
                _agent_seg = _m.group(1).strip()
                _eng_m = re.search(r"##\s*依据（工具输出）\s*\n(.*?)(?=\n##\s|\Z)", text, re.S)
                _eng_seg = _eng_m.group(1).strip() if _eng_m else ""
                # 只并入引擎段里没有的行（避免重复）
                _novel = [ln for ln in _agent_seg.splitlines()
                          if ln.strip() and ln.strip() not in _eng_seg]
                if _novel:
                    text = text.replace(
                        _eng_seg,
                        _eng_seg + "\n\n**agent 补充**：\n" + "\n".join(_novel), 1)
                    print("[report] 已并入 agent 手写的依据段（%d 行）" % len(_novel))
    except OSError:
        pass
    p.write_text(text, encoding="utf-8")
    return p
