#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""analyze_transcript —— 从 Claude 真臂 transcript（*.jsonl）里自动找工作流缺陷。

业主 2026-12-05：「定时追踪 attempt 的 transcript，通过日志看有哪些缺陷，然后优化」。

用法：
    python3 -I scripts/analyze_transcript.py --attempt <attempt 目录|transcript 目录>
    python3 -I scripts/analyze_transcript.py --attempt <attempt 目录> --json out.json

输入两种：
  · attempt 目录（自动找 /home/opb_c/.claude/projects/*attempt-N*/*.jsonl 与 attempt 内产物）
  · 直接给 transcript 目录 / .jsonl 文件

输出：人读 markdown（stdout）+ 机器 JSON（--json），含：
  · 时间线：首次工具调用、首次 write/edit、首次 loop.py run、records 数
  · 工具分布 / 引擎使用率 / 读-写比
  · **缺陷规则**（A–J）：只测 champion、读得多写得少、吞 stderr、重复命令、
    门禁拦截、用 /tmp 自写脚本替代引擎、缺 HIP 产物、长文档刷屏、无记录收工、
    超时/成本异常
"""
import argparse
import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

MAX_CMD = 200


def _iter_events(files):
    for f in files:
        try:
            for ln in open(f, encoding="utf-8", errors="replace"):
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    d = json.loads(ln)
                except ValueError:
                    continue
                msg = d.get("message") or {}
                ts = d.get("timestamp") or d.get("ts") or ""
                for b in (msg.get("content") or []):
                    if not isinstance(b, dict):
                        continue
                    t = b.get("type")
                    if t == "tool_use":
                        yield ("tool_use", ts, {"name": b.get("name"),
                                                 "input": b.get("input") or {}})
                    elif t == "tool_result":
                        c = b.get("content")
                        txt = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
                        yield ("tool_result", ts,
                               {"is_error": bool(b.get("is_error")),
                                "text": txt or ""})
        except OSError:
            continue


def _attempt_from_path(p: Path):
    m = re.search(r"(attempt-\d+)", str(p))
    return m.group(1) if m else p.name


def _transcript_files(src: Path):
    if src.is_file():
        return [str(src)]
    # attempt 目录（有 skill/）→ 必须走 claude projects 里的真 transcript；
    # 不能拿 attempt 目录里的 _stdout.jsonl（那是运行日志，不是 transcript）
    is_attempt = (src / "skill").is_dir()
    if not is_attempt:
        files = sorted(glob.glob(str(src / "*.jsonl")))
        if files:
            return files
    att = _attempt_from_path(src)
    projects = Path("/home/opb_c/.claude/projects")
    if projects.is_dir():
        hits = [str(p) for p in projects.glob("*%s*" % att) ]
        out = []
        for d in hits:
            out += sorted(glob.glob(str(Path(d) / "*.jsonl")))
        return out
    return []


def _attempt_dir(src: Path):
    if src.is_dir() and (src / "skill").is_dir():
        return src
    # src 是包含 transcript 的目录时，从子目录里找 attempt（skill/ 布局）
    if src.is_dir():
        for child in sorted(src.iterdir()):
            try:
                if child.is_dir() and (child / "skill").is_dir():
                    return child
            except OSError:
                continue
    att = _attempt_from_path(src)
    base = Path("/workspace/claude-session/runs/arm-C/moe-layer-l1-opt")
    cand = base / att
    return cand if cand.is_dir() else None


def analyze(src: str) -> dict:
    src_p = Path(src)
    files = _transcript_files(src_p)
    att_dir = _attempt_dir(src_p)
    ev = list(_iter_events(files))
    uses = [(ts, e) for kind, ts, e in ev if kind == "tool_use"]
    results = [(ts, e) for kind, ts, e in ev if kind == "tool_result"]
    tool_counts = Counter(e["name"] for _ts, e in uses)
    bash = [(_ts, e["input"]) for _ts, e in uses if e["name"] == "Bash"]
    cmds = [str((inp or {}).get("command") or "") for _ts, inp in bash]
    writes = [(ts, e["input"]) for ts, e in uses
              if e["name"] in ("Write", "Edit", "NotebookEdit")]
    engine_cmds = [c for c in cmds if "loop.py" in c]
    runs = [c for c in engine_cmds if re.search(r"\brun\b", c)]
    recs = 0
    ledger_tags = Counter()
    if att_dir:
        for f in glob.glob(str(att_dir / "skill/.artifacts/*/*/runs/loop/*.jsonl")):
            for ln in open(f, encoding="utf-8", errors="replace"):
                if not ln.strip():
                    continue
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue
                recs += 1
                ledger_tags[str(r.get("tag") or "")] += 1
    out = {
        "attempt": _attempt_from_path(src_p),
        "transcript_files": [os.path.basename(f) for f in files],
        "events": len(ev),
        "tool_calls": sum(tool_counts.values()),
        "tool_counts": dict(tool_counts.most_common()),
        "bash_calls": len(bash),
        "engine_calls": len(engine_cmds),
        "run_calls": len(runs),
        "writes": len(writes),
        "write_files": [str((inp or {}).get("file_path") or "")[-60:]
                        for _ts, inp in writes][:10],
        "records": recs,
        "ledger_tags": dict(ledger_tags),
        "first_calls": {},
        "defects": [],
    }
    # 时间线（用事件序号代替绝对时间，transcript 时间戳格式不一）
    for i, (_ts, e) in enumerate(uses):
        name = e["name"]
        inp = e["input"] or {}
        if "first_any" not in out["first_calls"]:
            out["first_calls"]["first_any"] = i
        if name in ("Write", "Edit") and "first_write" not in out["first_calls"]:
            out["first_calls"]["first_write"] = i
        if name == "Bash":
            c = str(inp.get("command") or "")
            if "loop.py" in c and "first_engine" not in out["first_calls"]:
                out["first_calls"]["first_engine"] = i
            if "loop.py" in c and re.search(r"\brun\b", c) \
                    and "first_run" not in out["first_calls"]:
                out["first_calls"]["first_run"] = i
    # 结果侧信号
    all_results = "\n".join(t for _ts, e in results for t in [e["text"]])
    out["error_hits"] = {k: all_results.count(k) for k in (
        "Permission denied", "No such file", "Traceback", "command not found",
        "error:", "not in the queue", "拒绝跑")}
    out["masked_stderr_cmds"] = sum(1 for c in cmds if "2>/dev/null" in c)
    # 重复命令
    dup = [c for c, n in Counter(c for c in cmds if c).items() if n >= 3]
    out["repeat_cmds"] = [c[:MAX_CMD] for c in dup[:5]]
    # 缺陷规则
    d = out["defects"]

    def add(code, why):
        d.append({"code": code, "why": why})

    att_name = out["attempt"]
    champion = None
    if att_dir:
        try:
            champion = json.loads(
                (att_dir / "skill/Plugins/ops/skills/op-moe-layer-l1"
                 "/baselines/base.json").read_text()).get("base")
        except (OSError, ValueError):
            champion = None
    trial_tags = {t for t in ledger_tags if t}
    if champion and trial_tags and trial_tags <= {champion} and recs > 0:
        add("A-only-champion", "录只有 champion `%s`：本轮没有新实现/无新结论" % champion)
    fw = out["first_calls"].get("first_write")
    fr = out["first_calls"].get("first_run")
    if fw is not None and fw > 40:
        add("B-read-heavy", "第 %d 次工具调用才第一次写文件（读多写少）" % fw)
    if fr is not None and fr <= 10 and fw is None:
        add("C-run-before-write", "第 %d 次调用就 run，且从未写代码" % fr)
    if out["masked_stderr_cmds"] >= 3:
        add("D-masked-stderr", "%d 条命令用 2>/dev/null 掩盖错误（可能误判环境缺失）"
            % out["masked_stderr_cmds"])
    if out["error_hits"].get("Permission denied", 0):
        # 只有**涉及卡/skill/仓库**的权限错误才算 workflow 缺陷；
        # `find /`、`find /workspace` 撞到 /home、/etc、别人的 workspace 属环境噪声。
        _lines = [ln for ln in all_results.splitlines() if "Permission denied" in ln]
        _relevant_kw = ("skill/Plugins/ops/skills", "/workspace/tookit-skills",
                        "/workspace/toolkit-opbench", "kernels/")
        _rel = [ln for ln in _lines if any(k in ln for k in _relevant_kw)]
        if _lines and not _rel:
            add("E2-permission-benign",
                "Permission denied 全部来自系统/他人目录（/etc、/home、/opt、别的 "
                "workspace），与卡/skill/仓库无关，不阻塞")
        else:
            add("E-permission", "出现 Permission denied：参考路径/目录不可读")
    if out["repeat_cmds"]:
        add("F-repeat", "有 ≥3 次重复命令：%s" % out["repeat_cmds"][0][:80])
    if out["tool_counts"].get("Read", 0) + out["tool_counts"].get("Grep", 0) \
            + out["tool_counts"].get("Glob", 0) > 3 * max(1, out["writes"]):
        add("G-explore-dominant", "读取/搜索调用远多于写：%d vs %d"
            % (out["tool_counts"].get("Read", 0), out["writes"]))
    hip_written = False
    if att_dir:
        moe = att_dir / "skill/Plugins/ops/skills/op-moe-layer-l1/kernels/moe_ops.cpp"
        try:
            txt = moe.read_text(encoding="utf-8", errors="replace")
            hip_written = "TODO(agent)" not in txt
        except OSError:
            hip_written = False
    if not hip_written and recs > 0:
        add("H-no-hip", "有记录但没有真 HIP 实现（moe_ops.cpp 仍骨架）")
    nwt = out["tool_counts"].get("Write", 0) + out["tool_counts"].get("Edit", 0)
    if recs > 0 and nwt == 0:
        add("I-no-code", "有实测记录但本轮**没有改任何代码**（只重测）")
    if out["writes"] == 0 and recs == 0 and out["tool_calls"] >= 20:
        add("J-idle", "无代码改动且无账本记录（空转，≥20 次工具调用）")
    # 规则 L：重测 champion（用弱 base 也不行）
    champ_tag = None
    if att_dir:
        try:
            champ_tag = json.loads(
                (att_dir / "skill/Plugins/ops/skills/op-moe-layer-l1"
                 "/baselines/base.json").read_text()).get("base")
        except (OSError, ValueError):
            champ_tag = None
    if champ_tag:
        wr = [c for c in runs if re.search(r"run\s+%s(\s|$)" % re.escape(str(champ_tag)), c)]
        if wr:
            add("L-remeasure-champion",
                "有 %d 条 run 指向当前 champion `%s`（换弱 base 重测不产生新结论）"
                % (len(wr), champ_tag))
    # 规则 M：HIP 已编译但没有 impl-hip-native 记录（写完不跑 = 没闭环）
    so = None
    if att_dir:
        cand_so = att_dir / "skill/Plugins/ops/skills/op-moe-layer-l1/kernels/libmoe_ops.so"
        try:
            if cand_so.is_file():
                so = cand_so.stat().st_mtime
        except OSError:
            so = None
    # 只有**本轮真的编译过**才判 M（repo 里的陈旧 .so 会被拷进每个 attempt）
    _built_now = any(("build.sh" in c or "aicc" in c or "hipcc" in c)
                     for c in cmds)
    if so and recs == 0 and _built_now:
        add("M-built-not-run",
            "kernel 已编译（libmoe_ops.so 存在）但没有 impl-hip-native 记录："
            "编译成功 ≠ 跑过；必须 run 出记录才算闭环")
    rejected = out["error_hits"].get("拒绝跑", 0)
    if rejected >= 3 and recs == 0:
        add("K-gate-friction", "被门拒绝 %d 次且无记录：候选纪律字段/语言门反复不通过"
            "（change_scope 单改动、cost_account、language=hip 等）" % rejected)
    return out


def render_md(r: dict) -> str:
    L = ["# transcript 分析：%s" % r["attempt"], ""]
    L.append("- transcript：%s" % "、".join(r["transcript_files"]))
    L.append("- 工具调用：%d（%s）" % (r["tool_calls"], json.dumps(
        r["tool_counts"], ensure_ascii=False)))
    L.append("- 引擎调用 %d（run %d）· 写文件 %d · 账本记录 %d（tags=%s）"
             % (r["engine_calls"], r["run_calls"], r["writes"],
                r["records"], r["ledger_tags"]))
    L.append("- 首次调用序号：%s" % json.dumps(r["first_calls"], ensure_ascii=False))
    L.append("- 错误信号：%s" % json.dumps(r["error_hits"], ensure_ascii=False))
    L.append("")
    if r["defects"]:
        L.append("## 缺陷")
        for x in r["defects"]:
            L.append("- **%s**：%s" % (x["code"], x["why"]))
    else:
        L.append("## 缺陷：未命中规则")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--attempt", required=True)
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    r = analyze(a.attempt)
    sys.stdout.write(render_md(r))
    if a.json:
        Path(a.json).write_text(json.dumps(r, ensure_ascii=False, indent=1) + "\n",
                                encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
