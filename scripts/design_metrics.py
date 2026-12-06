#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""design_metrics —— v2 设计验收指标（attempt 级 telemetry，只读）。

用途：把「任务提示词 / 任务卡 / 门分层」这些设计改动是否真的让优化变清晰，
压成可比较的数字，而不是只看感觉。正式验收对象是 **attempt-66（v2）vs 基线
（attempt-64 或 65）**，见 `docs/design/DESIGN-METRICS.md`。

用法：
    # 单个 attempt（attempt 目录 / attempt 名 / transcript jsonl 均可）
    python3 -I scripts/design_metrics.py --attempt attempt-64
    python3 -I scripts/design_metrics.py --attempt attempt-65 --json /tmp/m65.json

    # 与基线对比（输出对比表；JSON 里是 baseline/candidate/comparison）
    python3 -I scripts/design_metrics.py --attempt attempt-66 \
        --compare baseline attempt-64 --json /tmp/cmp.json --markdown /tmp/cmp.md

    # 只读 mount 下跑（live transcript 被 guard 归档时用）
    python3 -I scripts/design_metrics.py --attempt /tmp/opbench-archive/.../attempt-64

指标（JSON 顶层同名键）：
    engine_read_ratio     Read/Grep/Bash 文件读取命中 engine/ 的调用数 / 总工具调用数
    time_to_first_run_s   首个 loop.py run（无则首个真实代码写）耗时，秒
    tool_usage_by_task    按当前 TaskType/phase（engine 输出里的「任务类型/下一步」）
                          或按命令归类；两者都给（by_phase / by_command）
    blocked_resolution    门拒绝次数、rule 归类、显式 rule_id 覆盖率、被拒到下次 run 的轮数
    records_claimable     账本 records 数、decisions 分布、bench_std 可 claim 形状数、accuracy.ok
    archaeology_thoughts  thinking 命中 escalation/perf_targets/opt_matrix/loop_run 的次数

约束（写进实现，不靠自觉）：
  · 只读：transcript / attempt 目录一律以只读方式打开，绝不回写；
  · 不跑 GPU / 真臂，不 import engine 运行时；
  · 口径与 `scripts/analyze_transcript.py` 同风格（同样的 transcript 解析方式、
    同样的「attempt 目录 → claude projects 真 transcript」路径约定）；
  · 无数据时输出 null（不是 0、不是 NaN、不崩）：`json.dumps(..., allow_nan=False)`
    必须永远可序列化。
"""
import argparse
import datetime
import glob
import json
import os
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

SCHEMA = 1

# ---------------------------------------------------------------------------
# 路径约定
# ---------------------------------------------------------------------------

#: 真臂输出根（attempt-N 目录在这里）。env 可覆盖，便于测试/迁移。
ATTEMPT_BASES = (
    "/workspace/claude-session/runs/*/*",
)
#: Claude live transcript 根（每个臂用户一个 home）。env 可覆盖。
PROJECTS_ROOTS = (
    "/home/*/.claude/projects",
    "~/.claude/projects",
)
#: guard_transcripts_clean 的归档根（transcript 会被搬走，attempt-64 就在这）。
ARCHIVE_ROOTS = ("/tmp/opbench-archive/*-transcripts/opb_*",)

_ENV_BASES = "OPS_DESIGN_ATTEMPT_BASES"
_ENV_PROJECTS = "OPS_DESIGN_PROJECTS_ROOTS"
_ENV_ARCHIVES = "OPS_DESIGN_ARCHIVE_ROOTS"

#: 引擎源码路径（命中即算「读 engine」，但 CLI 执行 loop.py 不算读）。
ENGINE_PATH_RE = re.compile(r"(?:^|[/\s\"'=:(])engine(?:/|$)")
#: P3 拆分后的引擎子模块：loop_run_*.py 与 engine/plan/、engine/persist/ 下的源码。
#: 这些路径可能以相对形式出现（先 cd 进 engine/ 再 sed/grep 文件），不能只看 engine/。
ENGINE_MODULE_RE = re.compile(
    r"(?:^|[/\s\"'=:(])loop_run_[A-Za-z0-9_.-]*\.py\b"
    r"|(?:^|[/\s\"'=:(])(?:plan|persist)/[A-Za-z0-9_./-]+\.py\b")
#: 门/检查器脚本：不在 engine/ 下，但同样是「读实现推规则」的考古对象
#: （attempt-66 大量 sed/grep `scripts/opcheck.py` / `scripts/opverify.py`）。
GATE_SCRIPT_RE = re.compile(
    r"(?:^|[/\s\"'=:(])(?:opcheck|opverify|acceptance_gate)\.py\b")
#: 真实代码写的扩展名（写 report.md / candidates.yaml 不算「真实代码写」）。
CODE_EXTS = (".py", ".cpp", ".hip", ".cc", ".h", ".hpp", ".cu", ".cl", ".s", ".asm")
#: 文件类命令里属于「读」的
READ_CMDS = {"cat", "head", "tail", "sed", "awk", "grep", "egrep", "fgrep", "rg",
             "ripgrep", "less", "more", "wc", "nl", "od", "xxd", "strings"}
#: loop.py 子命令（用于区分 run / next / status / ...）
SUBCMDS = {"run", "next", "status", "queue", "toolbox", "claim", "advance",
           "brief", "record", "promote", "deliver", "ablate", "persist",
           "distill", "knowledge", "calibrate", "verify", "eval", "report",
           "score", "seed", "init", "lint", "doctor", "selftest", "stop"}
#: 门拒绝标记（v1 engine + v2 门分层；显式 rule_id 另由正则抓）
REJECTION_MARKERS = ("拒绝跑", "被门拒绝", "PreToolUse:Bash hook error", "OPS_GATE_BLOCK")
#: rule_id 的三种写法：v2 hook 文本 `[gate.xxx]`、status/next --json 的
#: `"rule_id": "..."`、旧文案 `rule_id=...` / `rule_id: ...`。
RULE_ID_JSON_RE = re.compile(r'"rule_id"\s*:\s*"([^"]+)"')
RULE_ID_ASSIGN_RE = re.compile(
    r"\brule_id\s*[=:]\s*[\"'`]?([A-Za-z0-9][\w.:/-]*)")
RULE_ID_BRACKET_RE = re.compile(
    r"\[((?:gate|v2|ops|engine|hook)\.[A-Za-z0-9_][\w.-]*)\]")
#: thinking 里的「逆向量规」关键词（attempt-66 验收：命中应显著下降）
ARCHAEOLOGY_KEYWORDS = {
    "escalation": r"escalation",
    "perf_targets": r"perf_targets",
    "opt_matrix": r"opt_matrix",
    "loop_run": r"loop[_ ]?run|loop\.py\s+run",
}
#: attempt-66 验收阈值（供 --compare 判 PASS/FAIL；定义见 DESIGN-METRICS.md）
ACCEPTANCE_THRESHOLDS = [
    ("engine_read_ratio", "drop_pct", 30.0, "engine 源码读取占比相对基线下降 ≥30%"),
    ("archaeology_thoughts.total_hits", "drop_pct", 50.0,
     "thinking 逆向量规命中次数相对基线下降 ≥50%"),
    ("time_to_first_run_s", "max_rise_pct", 20.0,
     "首个 run 耗时相对基线不恶化超过 20%"),
    ("blocked_resolution.rule_id_coverage", "min", 0.9,
     "门拒绝带显式 rule_id 的比例 ≥90%（v2 门分层）"),
    ("records_claimable.claimable_all", "must_true", None,
     "records 可 claim + bench_std 可 claim + accuracy.ok 同时成立"),
    ("records_claimable.records", "min", 1.0,
     "账本 records ≥1（有闭环记录；数量随轮次策略变，只查是否空转）"),
    ("extras.run_calls", "min", 1.0, "至少跑过 1 次 loop.py run（闭环没有空转）"),
]

_ENGINE_CLI_RE = re.compile(r"loop\.py\b")
_TS_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2}):(\d{2})"
    r"(?:\.(\d{1,6}))?(Z|[+-]\d{2}:?\d{2})?$")


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------

def _env_list(name, default):
    raw = os.environ.get(name, "")
    if raw.strip():
        return [p for p in raw.split(os.pathsep) if p.strip()]
    return list(default)


def _expand_roots(patterns):
    """允许 glob / ~ / env 覆盖；返回去重后的目录列表。"""
    out = []
    for pat in patterns:
        pat = os.path.expanduser(pat)
        if any(ch in pat for ch in "*?["):
            out.extend(sorted(glob.glob(pat)))
        elif os.path.isdir(pat):
            out.append(pat)
    seen, uniq = set(), []
    for p in out:
        rp = os.path.realpath(p)
        if rp not in seen:
            seen.add(rp)
            uniq.append(p)
    return uniq


def _parse_ts(s):
    """ISO8601 → epoch 秒；无法解析返回 None（绝不抛）。"""
    if not s or not isinstance(s, str):
        return None
    m = _TS_RE.match(s.strip())
    if not m:
        return None
    y, mo, d, hh, mm, ss = (int(m.group(i)) for i in range(1, 7))
    frac = m.group(7) or "0"
    micro = int((frac + "000000")[:6])
    tz = m.group(8)
    if tz and tz != "Z":
        sign = 1 if tz[0] == "+" else -1
        z = tz[1:].replace(":", "")
        off = datetime.timedelta(hours=int(z[:2]), minutes=int(z[2:4] or 0))
        tzinfo = datetime.timezone(sign * off)
    else:
        tzinfo = datetime.timezone.utc
    try:
        return datetime.datetime(y, mo, d, hh, mm, ss, micro,
                                 tzinfo=tzinfo).timestamp()
    except ValueError:
        return None


def _iso(epoch):
    if epoch is None:
        return None
    return datetime.datetime.fromtimestamp(
        epoch, tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _round(v, nd=4):
    return None if v is None else round(float(v), nd)


def _pct(a, b):
    """b 相对 a 的变化百分比（a 为 0/None → None，不做 0 除）。"""
    if a is None or b is None or float(a) == 0.0:
        return None
    return round((float(b) - float(a)) / abs(float(a)) * 100.0, 2)


def _ratio(num, den):
    if den is None or den <= 0:
        return None
    return round(float(num) / float(den), 4)


def _shlex_tokens(text):
    try:
        import shlex
        return shlex.split(text, comments=False, posix=True)
    except ValueError:
        return text.split()


def _attempt_number(name):
    m = re.search(r"attempt-(\d+)", str(name or ""))
    return int(m.group(1)) if m else None


def _attempt_in_path(path, att):
    """attempt 名在路径里精确命中（attempt-1 不能命中 attempt-10）。"""
    for part in Path(path).parts:
        if part == att or part.endswith("-" + att):
            return True
    return False


# ---------------------------------------------------------------------------
# attempt / transcript 定位（只读）
# ---------------------------------------------------------------------------

def _attempt_bases():
    return _expand_roots(_env_list(_ENV_BASES, ATTEMPT_BASES))


def _attempt_dir_names(ref):
    """attempt 引用 → 候选目录名列表（纯数字自动补 `attempt-` 前缀）。

    FIX14（attempt-67 实测）：`--attempt 67` 解析不出目录 → `attempt_dir_present=false`
    → own_records=0 / bench_std missing / accuracy null → **claimable_all 假 FAIL、
    records 假 0**。根因是这里只按字面名找，而真臂目录名恒为 `attempt-<N>`。
    两种写法（`67` / `attempt-67`）必须等价，不能让用户靠猜命令行格式。
    """
    name = str(ref).strip()
    if not name:
        return []
    names = [name]
    m = re.fullmatch(r"(\d+)", name)
    if m is not None:
        prefixed = "attempt-%s" % m.group(1)
        if prefixed not in names:
            names.append(prefixed)
    return names


def _resolve_attempt_dir(ref, tried=None):
    """把 attempt 引用（路径 / attempt 名 / 纯数字）解析成 attempt 目录；解析不了返回 None。

    `tried` 非 None 时追加所有尝试过的候选路径（解析失败时给 WARN 用：**不许
    静默把「找不到」当成「没有 attempt 目录」**，那是把用户输入错误算成被测
    对象空转）。
    """
    p = Path(os.path.expanduser(str(ref)))
    if p.is_dir():
        return p
    if p.is_file():
        return None
    names = _attempt_dir_names(ref)
    if not names:
        return None
    # attempt-N → 在已知 base 下找同名目录（纯数字还试 attempt-N）
    for base in _attempt_bases():
        for name in names:
            cand = Path(base) / name
            if tried is not None:
                tried.append(str(cand))
            if cand.is_dir():
                return cand
            for hit in sorted(glob.glob(str(Path(base) / "*" / name))):
                if tried is not None:
                    tried.append(hit)
                if os.path.isdir(hit):
                    return Path(hit)
    return None


def _project_key_from_meta(meta):
    """meta.cwd（相对 /workspace 或绝对）→ claude projects 目录名。"""
    cwd = str((meta or {}).get("cwd") or "")
    if not cwd:
        return None
    if cwd.startswith("../"):
        cwd = "/workspace/" + cwd[3:]
    if not cwd.startswith("/"):
        return None
    return cwd.replace(os.sep, "-").replace("/", "-").lstrip("-")


def _transcript_candidates(att, project_key=None):
    """返回 [(优先级, 目录, [jsonl...])]，优先级小者优先。"""
    out = []
    projects = _expand_roots(_env_list(_ENV_PROJECTS, PROJECTS_ROOTS))
    for root in projects:
        for d in glob.glob(os.path.join(root, "*")):
            if not os.path.isdir(d):
                continue
            base = os.path.basename(d)
            if project_key and base == project_key:
                pri = 0
            elif _attempt_in_path(d, att):
                pri = 2
            else:
                continue
            files = sorted(glob.glob(os.path.join(d, "*.jsonl")))
            if files:
                out.append((pri, d, files))
    archives = _expand_roots(_env_list(_ENV_ARCHIVES, ARCHIVE_ROOTS))
    for root in archives:
        for d in glob.glob(os.path.join(root, "*")):
            if not os.path.isdir(d):
                continue
            if project_key and os.path.basename(d) == project_key:
                pri = 1
            elif _attempt_in_path(d, att):
                pri = 3
            else:
                continue
            files = sorted(glob.glob(os.path.join(d, "*.jsonl")))
            if files:
                out.append((pri, d, files))
    out.sort(key=lambda x: (x[0], -sum(os.path.getsize(f) for f in x[2])))
    return out


def _resolve_transcripts(ref, attempt_dir=None, explicit=None):
    """解析 transcript 文件列表。

    返回 (files, source)；files 为空表示找不到（指标里相应项为 null）。
    source ∈ {explicit, dir, live, archive, missing}。
    """
    if explicit:
        p = Path(os.path.expanduser(str(explicit)))
        return ([str(p)] if p.is_file() else []), "explicit"
    p = Path(os.path.expanduser(str(ref)))
    if p.is_file() and p.suffix == ".jsonl":
        return [str(p)], "explicit"
    if p.is_dir() and not (p / "skill").is_dir() and not (p / "meta.json").is_file():
        files = [f for f in sorted(glob.glob(str(p / "*.jsonl")))
                 if os.path.basename(f) != "_stdout.jsonl"]
        return files, ("dir" if files else "missing")
    att = attempt_dir.name if attempt_dir else p.name
    meta = _load_meta(attempt_dir) if attempt_dir else {}
    project_key = _project_key_from_meta(meta)
    cands = _transcript_candidates(att, project_key)
    if not cands:
        return [], "missing"
    pri, _d, files = cands[0]
    return files, ("live" if pri <= 1 else "archive")


def _load_meta(attempt_dir):
    if not attempt_dir:
        return {}
    fp = Path(attempt_dir) / "meta.json"
    try:
        with open(fp, encoding="utf-8", errors="replace") as fh:
            obj = json.load(fh)
        return obj if isinstance(obj, dict) else {}
    except (OSError, ValueError):
        return {}


# ---------------------------------------------------------------------------
# transcript 解析
# ---------------------------------------------------------------------------

def _block_text(content):
    """tool_result 的 content 可能是 str / [{'type':'text','text':...}]。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif "content" in item:
                    parts.append(_block_text(item["content"]))
        return "\n".join(parts)
    if isinstance(content, dict):
        return _block_text(content.get("text") or content.get("content"))
    return ""


def _iter_transcript(files):
    """按文件顺序产出事件 dict。

    kind: tool_use / tool_result / thinking / text
    """
    seq = 0
    seen_uuid = set()
    for fp in files:
        try:
            fh = open(fp, encoding="utf-8", errors="replace")
        except OSError:
            continue
        with fh:
            for ln in fh:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    d = json.loads(ln)
                except ValueError:
                    continue
                if not isinstance(d, dict):
                    continue
                uuid = d.get("uuid")
                if uuid:
                    if uuid in seen_uuid:
                        continue
                    seen_uuid.add(uuid)
                ts_raw = d.get("timestamp") or ""
                ts = _parse_ts(ts_raw)
                msg = d.get("message") or {}
                content = msg.get("content") if isinstance(msg, dict) else None
                if isinstance(content, str):
                    continue        # 初始 prompt 等，不算事件
                blocks = content if isinstance(content, list) else []
                for b in blocks:
                    if not isinstance(b, dict):
                        continue
                    typ = b.get("type")
                    ev = {"seq": seq, "ts": ts, "ts_raw": ts_raw,
                          "kind": None, "tool": None, "input": {}, "id": None,
                          "text": "", "is_error": False, "dur_ms": None}
                    if typ == "tool_use":
                        ev.update(kind="tool_use", tool=b.get("name") or "",
                                  input=b.get("input") or {},
                                  id=b.get("id"))
                    elif typ == "tool_result":
                        ev.update(kind="tool_result",
                                  id=b.get("tool_use_id"),
                                  is_error=bool(b.get("is_error")),
                                  text=_block_text(b.get("content")))
                    elif typ == "thinking":
                        ev.update(kind="thinking",
                                  text=str(b.get("thinking") or ""),
                                  dur_ms=d.get("thinkingDurationMs"))
                    elif typ == "text":
                        ev.update(kind="text", text=str(b.get("text") or ""))
                    else:
                        continue
                    seq += 1
                    yield ev


# ---------------------------------------------------------------------------
# 命令 / 工具分类
# ---------------------------------------------------------------------------

def _engine_path_kind(path):
    """engine 源码 / 门脚本路径判定 → "engine" / "gate" / None。"""
    p = str(path or "")
    if not p:
        return None
    if ENGINE_PATH_RE.search(p) or ENGINE_MODULE_RE.search(p):
        return "engine"
    if GATE_SCRIPT_RE.search(p):
        return "gate"
    return None


def _is_engine_path(path):
    return _engine_path_kind(path) is not None


def _engine_subcommand(cmd):
    """从 Bash 命令里取 loop.py 的子命令（取不到返回 None）。"""
    if not cmd or "loop.py" not in cmd:
        return None
    for m in _ENGINE_CLI_RE.finditer(cmd):
        rest = cmd[m.end():]
        rest = re.split(r"[;\n|&]", rest, maxsplit=1)[0]
        toks = _shlex_tokens(rest)
        for tok in toks:
            if tok in SUBCMDS:
                return tok
    return None


def _segments(cmd):
    """按 shell 语句分隔（; && || 换行）切段；不切管道 ——
    grep 模式里的 `\\|` 会被误当成管道（attempt-64 实测踩到）。"""
    return [s.strip() for s in re.split(r"[;\n]|&&|\|\|", cmd or "") if s.strip()]


def _first_word(seg):
    toks = _shlex_tokens(seg)
    skip = {"timeout", "nohup", "sudo", "env", "command", "nice"}
    i = 0
    while i < len(toks):
        t = toks[i]
        if "=" in t and not t.startswith("-"):     # VAR=... 前缀
            i += 1
            continue
        if t in skip:
            i += 2 if t == "timeout" else 1
            continue
        if t.startswith("./") or t.startswith("/"):
            return os.path.basename(t)
        return t
    return ""


def _bash_read_kinds(cmd):
    """Bash 里「读 engine/门实现源码」的命令 → {"engine": bool, "gate": bool}。

    覆盖 cat/sed/head/tail/grep/rg/... 直接读文件；也覆盖先 cd 进 engine/ 再用
    相对路径读 `loop_run_*.py` / `plan/` / `persist/`；同一命令可同时含两类（多标签）。
    """
    out = {"engine": False, "gate": False}
    if not cmd:
        return out
    for seg in _segments(cmd):
        if "loop.py" in seg and _engine_subcommand(seg):
            continue                                  # 执行 CLI，不是读源码
        kinds = []
        if ENGINE_PATH_RE.search(seg) or ENGINE_MODULE_RE.search(seg):
            kinds.append("engine")
        if GATE_SCRIPT_RE.search(seg):
            kinds.append("gate")
        if not kinds:
            continue
        word = _first_word(seg)
        if word in READ_CMDS:
            for kind in kinds:
                out[kind] = True
        elif word in ("python", "python3") and re.search(r"\s-[cI-]\b|<<", seg):
            # python -c 打开 engine 文件（含 heredoc 片段的保守判定）
            if re.search(r"(open|read_text|Path)\(", seg):
                for kind in kinds:
                    out[kind] = True
    return out


def _bash_reads_engine(cmd):
    """Bash 里是否读了 engine/门实现源码（任一类别命中即可）。"""
    kinds = _bash_read_kinds(cmd)
    return kinds["engine"] or kinds["gate"]


def _bash_card_read(cmd):
    return bool(cmd) and "Plugins/ops/skills/" in cmd and not _bash_reads_engine(cmd)


def analyze_tool(name, inp):
    """单次工具调用 → 结构化分类（多标签：一次 compound Bash 可同时读+跑）。

    返回 dict：
      category     主分类（用于分布表：engine_run / engine_read / engine_cli /
                   write_code / write_other / card_read / file_read /
                   probe_tool / skill_load / shell_other / other）
      engine_read  这次调用是否读了 engine/ 源码（Read/Grep 或 Bash 文件读）
      engine_run   是否执行了 loop.py run
      engine_cli   是否执行了 loop.py 其它子命令
      read_grep    engine_read 是否来自 Read/Grep 工具（vs Bash 文件读）
      code_write   是否写了卡内真实代码（.py/.hip/...，非 report/yaml）
    """
    info = {"category": "other", "engine_read": False, "engine_run": False,
            "engine_cli": False, "read_grep": False, "code_write": False,
            "read_kind": None, "bash_engine": False, "bash_gate": False}
    inp = inp or {}
    if name == "Skill":
        info["category"] = "skill_load"
        return info
    if name.startswith("mcp__"):
        info["category"] = "probe_tool"
        return info
    if name in ("Write", "Edit", "NotebookEdit"):
        fp = str(inp.get("file_path") or "")
        info["code_write"] = _is_code_write_path(fp)
        info["category"] = "write_code" if info["code_write"] else "write_other"
        return info
    if name in ("Read", "Grep", "Glob"):
        fp = str(inp.get("file_path") or inp.get("path") or "")
        kind = _engine_path_kind(fp)
        if kind:
            info.update(category="engine_read", engine_read=True,
                        read_grep=True, read_kind=kind)
        elif "Plugins/ops/skills/" in fp or "candidates" in fp:
            info["category"] = "card_read"
        else:
            info["category"] = "file_read"
        return info
    if name == "Bash":
        cmd = str(inp.get("command") or "")
        sub = _engine_subcommand(cmd)
        is_py = bool(re.search(r"python3?\b", cmd))
        if sub and _ENGINE_CLI_RE.search(cmd) and is_py:
            if sub == "run":
                info["engine_run"] = True
            else:
                info["engine_cli"] = True
        kinds = _bash_read_kinds(cmd)
        info["bash_engine"] = kinds["engine"]
        info["bash_gate"] = kinds["gate"]
        info["engine_read"] = kinds["engine"] or kinds["gate"]
        if info["engine_read"]:
            info["read_kind"] = "engine" if kinds["engine"] else "gate"
        if info["engine_run"]:
            info["category"] = "engine_run"
        elif info["engine_read"]:
            info["category"] = "engine_read"
        elif info["engine_cli"]:
            info["category"] = "engine_cli"
        elif _bash_card_read(cmd):
            info["category"] = "card_read"
        else:
            info["category"] = "shell_other"
        return info
    return info


def _is_code_write_path(fp):
    """卡内真实代码写的路径判定。

    注意：attempt 目录本身在 `.../runs/arm-C/...` 下，不能用裸 `/runs/` 判负
    （attempt-64 实测踩到：impl-kpack4.py 被误判成 write_other）。
    """
    if not fp or "skills/" not in fp:
        return False
    tail = fp.split("skills/", 1)[1]
    if "/runs/" in tail or "/.artifacts/" in tail:
        return False
    return os.path.splitext(fp)[1].lower() in CODE_EXTS


# ---------------------------------------------------------------------------
# 各指标计算
# ---------------------------------------------------------------------------

def _compute_timeline(uses, evs, t0):
    """首个 engine 调用 / 首个 run / 首个真实代码写（秒，相对 t0）。"""
    first_engine = first_run = first_write = None
    for ev in evs:
        if ev["kind"] != "tool_use":
            continue
        info = analyze_tool(ev["tool"], ev["input"])
        dt = None if (t0 is None or ev["ts"] is None) else round(ev["ts"] - t0, 1)
        if (info["engine_cli"] or info["engine_run"]) and first_engine is None:
            first_engine = dt
        if info["engine_run"] and first_run is None:
            first_run = dt
        if info["code_write"] and first_write is None:
            first_write = dt
    return {
        "first_engine_call_s": first_engine,
        "first_run_s": first_run,
        "first_code_write_s": first_write,
        "time_to_first_run_s": first_run if first_run is not None else first_write,
        "basis": ("loop_run" if first_run is not None
                  else ("code_write" if first_write is not None else None)),
    }


def _compute_blocked(evs, use_by_id):
    """门拒绝事件 + 被拒到下一次 run 的轮数。"""
    rej = []
    for ev in evs:
        if ev["kind"] != "tool_result":
            continue
        text = ev["text"] or ""
        marker = next((m for m in REJECTION_MARKERS if m in text), None)
        if not marker:
            continue
        use = use_by_id.get(ev["id"])
        if use is not None:
            info = analyze_tool(use["tool"], use["input"])
            if info["engine_read"]:
                continue                   # 读 engine 源码回显的字符串不是门拒绝
            if not (info["engine_run"] or info["engine_cli"]
                    or marker.startswith("PreToolUse")):
                # 普通文档/报告里出现的「拒绝跑」字样不算门拒绝
                continue
        rule_ids = _rule_id_candidates(text)
        rule_id = _explicit_rule_id(text)
        rej.append({
            "seq": ev["seq"],
            "ts": _iso(ev["ts"]),
            "marker": marker,
            "kind": ("hook_gate" if "hook" in marker.lower() else "engine_gate"),
            "rule": _classify_rejection(text, marker),
            "rule_id": rule_id,
            "rule_ids": rule_ids,
            "reason": _first_reason_line(text, marker),
            "origin_tool": (use or {}).get("tool"),
            "next_run_rounds": None,
            "next_run_s": None,
            "resolved": False,
        })
    # 每条拒绝 → 下一次 loop.py run
    run_evs = [ev for ev in evs if ev["kind"] == "tool_use"
               and _engine_subcommand(str((ev["input"] or {}).get("command") or "")) == "run"]
    use_evs = [ev for ev in evs if ev["kind"] == "tool_use"]
    for r in rej:
        nxt = next((u for u in run_evs if u["seq"] > r["seq"]), None)
        if nxt is None:
            continue
        rounds = sum(1 for u in use_evs if r["seq"] < u["seq"] < nxt["seq"])
        t_rej = _parse_ts(r["ts"]) if r["ts"] else None
        r["next_run_rounds"] = rounds
        r["next_run_s"] = (round(nxt["ts"] - t_rej, 1)
                           if (t_rej is not None and nxt["ts"] is not None) else None)
        r["resolved"] = True
    resolved_rounds = [r["next_run_rounds"] for r in rej if r["resolved"]]
    resolved_s = [r["next_run_s"] for r in rej if r["next_run_s"] is not None]
    by_rule = Counter(r["rule"] for r in rej)
    by_rule_id = Counter(r["rule_id"] for r in rej if r["rule_id"])
    with_id = sum(1 for r in rej if r["rule_id"])
    return {
        "count": len(rej),
        "by_rule": dict(by_rule.most_common()),
        "by_rule_id": dict(by_rule_id.most_common()),
        "by_kind": dict(Counter(r["kind"] for r in rej).most_common()),
        # 覆盖率按「拒绝条数」算；同一条消息里重复出现/父子 rule 已去重，
        # 一条拒绝带 ≥1 个显式 rule_id 即算覆盖（不再按出现次数虚增）。
        "rule_id_coverage": _ratio(with_id, len(rej)),
        "distinct_rule_ids": len(set(r["rule_id"] for r in rej if r["rule_id"])),
        "resolved": sum(1 for r in rej if r["resolved"]),
        "unresolved": sum(1 for r in rej if not r["resolved"]),
        "median_rounds_to_next_run": (round(statistics.median(resolved_rounds), 1)
                                      if resolved_rounds else None),
        "median_s_to_next_run": (round(statistics.median(resolved_s), 1)
                                 if resolved_s else None),
        "rejections": rej,
    }


def _rule_id_candidates(text):
    """从一段文本里抽所有可能的 rule_id（三种写法），去重保序。

    支持：
      · `[gate.masked_stderr]`（v2 PreToolUse hook 文本）
      · `"rule_id": "gate.purpose_exempt"`（status/next --json 的 blocked[]）
      · `rule_id=perf_evidence.missing_isa` / `rule_id: ...`（旧文案）
    同一门可能同时出现父/子 rule（`[gate.perf_evidence]` + `.isa`），这里都收，
    `_explicit_rule_id` 再取最具体的一个。
    """
    t = text or ""
    ids = []
    for rx in (RULE_ID_JSON_RE, RULE_ID_ASSIGN_RE, RULE_ID_BRACKET_RE):
        for m in rx.finditer(t):
            ids.append(m.group(1).strip().strip("\"'`"))
    seen, uniq = set(), []
    for i in ids:
        if i and i not in seen:
            seen.add(i)
            uniq.append(i)
    return uniq


def _explicit_rule_id(text):
    """门文本里的显式 rule_id（去重后取最具体的一条；没有返回 None）。"""
    ids = _rule_id_candidates(text)
    if not ids:
        return None
    return max(ids, key=len)


def _classify_rejection(text, marker):
    """门拒绝 → 稳定 rule 名（v1 没有 rule_id，只能按文案归类）。"""
    if "hook" in marker.lower():
        if "2>/dev/null" in (text or "") or "masked" in (text or "").lower():
            return "hook:masked-stderr"
        if "性能证据门" in (text or "") or "perf" in (text or "").lower():
            return "hook:perf-evidence"
        return "hook:other"
    t = text or ""
    if "就是**当前基线**" in t or "就是当前基线" in t:
        return "engine:base_is_baseline"
    if "当前**冠军**" in t or "重测冠军" in t:
        return "engine:champion-remeasure"
    if "语言轴" in t or "强制换语言" in t:
        return "engine:language-axis"
    if "cost_account" in t:
        return "engine:cost-account-missing"
    if "correctness_only" in t:
        return "engine:base-correctness-only"
    if "ISA" in t and ("对账" in t or "expect" in t.lower()):
        return "engine:isa-expect"
    if "方向预算" in t or "已封方向" in t:
        return "engine:direction-budget"
    return "engine:other"


def _first_reason_line(text, marker):
    for ln in (text or "").splitlines():
        if marker in ln:
            return ln.strip()[:300]
    return (text or "").strip().splitlines()[0][:300] if text.strip() else ""


def _compute_phases(evs):
    """从 engine 输出里抽「任务类型 / 下一步（task）」并回填到每次工具调用。"""
    phase_re = re.compile(r"下一步[：:]\s*[^\n（(]{1,40}?[（(]([a-z_]+)[）)]")
    brief_re = re.compile(r"任务类型[：:]\s*`([a-z_]+)`")
    by_phase = Counter()
    cur = None
    for ev in evs:
        if ev["kind"] == "tool_result":
            m = phase_re.search(ev["text"] or "") or brief_re.search(ev["text"] or "")
            if m:
                cur = m.group(1)
        elif ev["kind"] == "tool_use" and cur:
            by_phase[cur] += 1
    return dict(by_phase.most_common())


def _compute_tool_usage(evs):
    by_cmd = Counter()
    for ev in evs:
        if ev["kind"] != "tool_use":
            continue
        by_cmd[analyze_tool(ev["tool"], ev["input"])["category"]] += 1
    by_phase = _compute_phases(evs)
    total = sum(by_cmd.values())
    share = ({k: _ratio(v, total) for k, v in by_cmd.most_common()}
             if total else {})
    return {
        "source": ("phase_marker+command_fallback" if by_phase
                   else "command_fallback"),
        "by_phase": by_phase,
        "by_command": dict(by_cmd.most_common()),
        "share": share,
        "total": total,
    }


def _read_ledger(paths):
    """读账本 jsonl（只读）→ records list；坏行/坏文件跳过不抛。"""
    records = []
    for fp in paths:
        try:
            fh = open(fp, encoding="utf-8", errors="replace")
        except OSError:
            continue
        with fh:
            for ln in fh:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    rec = json.loads(ln)
                except ValueError:
                    continue
                if isinstance(rec, dict):
                    records.append(rec)
    return records


def _decisions_of(records):
    return dict(Counter(str(r.get("decision") or "UNKNOWN")
                        for r in records).most_common())


def _is_claimable_decision(rec):
    dec = str((rec or {}).get("decision") or "")
    return dec.startswith("ACCEPTED") or dec == "CALIBRATION_ONLY"


def _compute_records(attempt_dir, meta):
    """本轮账本（own）vs 卡历史账本（history）分开统计。

    own：`attempt/skill/.artifacts/**/runs/loop/*.jsonl`（引擎本轮真的写了记录）。
    history：`attempt/skill/Plugins/ops/skills/*/runs/loop/*.jsonl`（卡共享历史，
    臂拷贝/回填带进来的旧记录，**不是本轮证据**，不能计入 claimable）。
    attempt-66 实测：own=0 但 history=514 —— 混在一起会把空转轮算成有记录。
    """
    own_paths, history_paths = [], []
    if attempt_dir:
        root = Path(attempt_dir)
        own_paths = sorted(glob.glob(str(
            root / "skill/.artifacts/*/*/runs/loop/*.jsonl")))
        history_paths = sorted(glob.glob(str(
            root / "skill/Plugins/ops/skills/*/runs/loop/*.jsonl")))
    own = _read_ledger(own_paths)
    history = _read_ledger(history_paths)
    claimable = sum(1 for r in own if _is_claimable_decision(r))
    bench = _bench_std_info(attempt_dir)
    acc = (meta or {}).get("accuracy") or {}
    accuracy_ok = acc.get("ok") if isinstance(acc, dict) else None
    if accuracy_ok is not None:
        accuracy_ok = bool(accuracy_ok)
    claimable_all = bool(
        (accuracy_ok is not False)
        and bench.get("claimable") is True
        and bench.get("shapes", 0) > 0
        and bench.get("claimable_shapes") == bench.get("shapes")
        and claimable > 0)
    # 空 attempt：本轮 0 条自己的记录 + 无 bench_std + accuracy 缺失。
    # 有 attempt 目录才判（只给 transcript 时是「没数据」不是「空 attempt」）。
    empty_reasons = []
    if not own:
        empty_reasons.append("own_records=0")
    if bench.get("present") is not True:
        empty_reasons.append("bench_std_missing")
    if accuracy_ok is None:
        empty_reasons.append("accuracy_null")
    empty_attempt = bool(attempt_dir) and len(empty_reasons) == 3
    return {
        # 向后兼容：records = 本轮自己的账本（不含卡历史）
        "records": len(own),
        "own_records": len(own),
        "history_records": len(history),
        "decisions": _decisions_of(own),
        "history_decisions": _decisions_of(history),
        "records_claimable": claimable,
        "bench_std": bench,
        "accuracy_ok": accuracy_ok,
        "claimable_all": claimable_all,
        "empty_attempt": empty_attempt,
        "empty_attempt_reasons": empty_reasons if empty_attempt else [],
        "attempt_dir_present": bool(attempt_dir),
        "own_ledger_files": len(own_paths),
        "history_ledger_files": len(history_paths),
        "own_source": ("attempt_artifacts" if own_paths else "missing"),
        "history_source": ("card_runs_loop" if history_paths else "missing"),
        "note": ("own_records 只算本轮引擎账本（skill/.artifacts/**/runs/loop）；"
                 "history_records 是卡共享历史账本（旧记录，不计入本轮 claimable）"),
        "meta_status": (meta or {}).get("status"),
    }


def _bench_std_info(attempt_dir):
    info = {"present": False, "claimable": None, "shapes": 0,
            "claimable_shapes": 0, "verdicts": {}, "file": None}
    if not attempt_dir:
        return info
    for name in ("bench_std.json", "bench_std.rejected.json"):
        fp = Path(attempt_dir) / "results" / name
        if not fp.is_file():
            continue
        try:
            with open(fp, encoding="utf-8", errors="replace") as fh:
                doc = json.load(fh)
        except (OSError, ValueError):
            continue
        if not isinstance(doc, dict):
            continue
        shapes = doc.get("shapes") or []
        verdicts = (doc.get("detail") or {}).get("verdicts") or {}
        info.update(present=True, claimable=doc.get("claimable"),
                    shapes=len(shapes), verdicts=verdicts,
                    file="results/" + name)
        ck = 0
        for sh in shapes:
            uuid = str(sh.get("uuid") or "")
            v = verdicts.get(uuid) or {}
            ok = v.get("claimable") if isinstance(v, dict) else None
            if ok is None:
                ok = doc.get("claimable")
            ck += 1 if ok is True else 0
        info["claimable_shapes"] = ck
        break
    return info


def _compute_archaeology(evs):
    thinker = [ev for ev in evs if ev["kind"] == "thinking"]
    hits = Counter()
    blocks_with = 0
    dur_total = dur_hit = 0.0
    has_dur = False
    for ev in thinker:
        text = ev["text"] or ""
        one = False
        for key, pat in ARCHAEOLOGY_KEYWORDS.items():
            n = len(re.findall(pat, text, flags=re.IGNORECASE))
            if n:
                hits[key] += n
                one = True
        blocks_with += 1 if one else 0
        d = ev.get("dur_ms")
        if isinstance(d, (int, float)) and d >= 0:
            has_dur = True
            dur_total += float(d)
            if one:
                dur_hit += float(d)
    return {
        "thinking_blocks": len(thinker),
        "thinking_chars": sum(len(ev["text"] or "") for ev in thinker),
        "keywords": dict(hits.most_common()),
        "total_hits": sum(hits.values()),
        "blocks_with_hits": blocks_with,
        # 时间口径（transcript 自带 thinkingDurationMs；没有就 null）
        "thinking_time_s": round(dur_total / 1000.0, 1) if has_dur else None,
        "hit_time_s": round(dur_hit / 1000.0, 1) if has_dur else None,
        "hit_time_share": _ratio(dur_hit, dur_total) if has_dur else None,
        "definition": "thinking 文本命中 escalation/perf_targets/opt_matrix/loop_run 的次数；"
                      "hit_time_share = 命中块的 thinking 时长占比",
    }


# ---------------------------------------------------------------------------
# 主计算
# ---------------------------------------------------------------------------

def compute_metrics(ref, transcript=None, attempt_dir=None):
    _tried = []
    attempt_dir = (Path(attempt_dir) if attempt_dir
                   else _resolve_attempt_dir(ref, tried=_tried))
    _resolve = {"ref": str(ref), "found": bool(attempt_dir), "tried": _tried[:20]}
    if attempt_dir is None and _tried:
        # 明确 WARN，不静默：下游（own_records/bench_std/accuracy）全都会变成
        # 「缺数据」，那是**解析失败**的后果，不是被测对象真的空转。
        _resolve["warn"] = ("WARN attempt 目录解析失败：ref=%r 在 %d 个候选路径里都没找到"
                            "（尝试过：%s）；自己的账本/bench_std/accuracy 会全部缺失，"
                            "结论不可当作空 attempt。"
                            % (ref, len(_tried), "；".join(_tried[:8])))
    files, source = _resolve_transcripts(ref, attempt_dir, explicit=transcript)
    meta = _load_meta(attempt_dir)
    evs = list(_iter_transcript(files))

    uses = [ev for ev in evs if ev["kind"] == "tool_use"]
    results = [ev for ev in evs if ev["kind"] == "tool_result"]
    thinks = [ev for ev in evs if ev["kind"] == "thinking"]
    tool_counts = Counter(ev["tool"] for ev in uses)
    use_by_id = {ev["id"]: ev for ev in uses if ev["id"]}

    t_stamps = [ev["ts"] for ev in evs if ev["ts"] is not None]
    t0 = min(t_stamps) if t_stamps else _parse_ts(meta.get("started_at"))
    t0_source = ("transcript_first_event" if t_stamps
                 else ("meta.started_at" if t0 is not None else None))

    timeline = _compute_timeline(uses, evs, t0)
    tool_usage = _compute_tool_usage(evs)
    blocked = _compute_blocked(evs, use_by_id)
    records = _compute_records(attempt_dir, meta)
    archaeology = _compute_archaeology(evs)

    # engine_read 是多标签计数：一次 compound Bash 只要含读 engine/门实现的语句就算
    infos = [analyze_tool(ev["tool"], ev["input"]) for ev in uses]
    read_grep = sum(1 for i in infos if i["read_grep"])
    bash_reads = sum(1 for i in infos if i["engine_read"] and not i["read_grep"])
    read_grep_engine = sum(1 for i in infos
                           if i["read_grep"] and i.get("read_kind") == "engine")
    read_grep_gate = sum(1 for i in infos
                         if i["read_grep"] and i.get("read_kind") == "gate")
    bash_engine = sum(1 for i in infos if i.get("bash_engine"))
    bash_gate = sum(1 for i in infos if i.get("bash_gate"))
    engine_module_reads = read_grep_engine + bash_engine
    gate_script_reads = read_grep_gate + bash_gate
    engine_read_calls = read_grep + bash_reads
    total = len(uses)
    engine_read_ratio = _ratio(engine_read_calls, total)
    run_calls = sum(1 for i in infos if i["engine_run"])
    engine_calls = sum(1 for i in infos if i["engine_run"] or i["engine_cli"])

    att_name = attempt_dir.name if attempt_dir else str(ref)
    att_no = _attempt_number(att_name)
    if att_no is not None and "attempt-" not in att_name:
        att_name = "attempt-%d" % att_no
    return {
        "schema": SCHEMA,
        "attempt": att_name,
        "attempt_number": _attempt_number(attempt_dir.name if attempt_dir else ref),
        "attempt_dir": str(attempt_dir) if attempt_dir else None,
        "attempt_dir_resolve": _resolve,
        "transcript": {
            "source": source,
            "files": [os.path.basename(f) for f in files],
            "events": len(evs),
            "tool_calls": total,
            "tool_counts": dict(tool_counts.most_common()),
            "thinking_blocks": len(thinks),
            "tool_errors": sum(1 for ev in results if ev["is_error"]),
            "first_ts": _iso(min(t_stamps)) if t_stamps else None,
            "last_ts": _iso(max(t_stamps)) if t_stamps else None,
        },
        "t0": _iso(t0),
        "t0_source": t0_source,
        "wall_time_s": (meta or {}).get("wall_time_s"),
        "num_turns": (meta or {}).get("num_turns"),
        "engine_read_ratio": engine_read_ratio,
        "engine_read": {
            "definition": "engine_read_ratio = (Read/Grep 命中 engine/ 及 P3 子模块 + "
                          "Bash 文件读取命中 engine/loop_run_*/plan/persist/门脚本) / "
                          "总工具调用；执行 loop.py CLI 不算读源码",
            "read_grep": read_grep,
            "bash_reads": bash_reads,
            "total": total,
            "ratio_strict": _ratio(read_grep, total),
            # 拆分：engine 核心（engine/、loop_run_*.py、plan/、persist/）
            #      vs 门脚本（scripts/opcheck.py / opverify.py / acceptance_gate.py）
            "bash_engine": bash_engine,
            "bash_gate_scripts": bash_gate,
            "read_grep_engine": read_grep_engine,
            "read_grep_gate_scripts": read_grep_gate,
            "engine_module_reads": engine_module_reads,
            "gate_script_reads": gate_script_reads,
            "ratio_engine_module": _ratio(engine_module_reads, total),
            "ratio_gate_scripts": _ratio(gate_script_reads, total),
            "path_patterns": ["engine/", "loop_run_*.py", "plan/", "persist/",
                              "scripts/{opcheck,opverify,acceptance_gate}.py"],
        },
        "time_to_first_run_s": timeline["time_to_first_run_s"],
        "time_to_first": timeline,
        "tool_usage_by_task": tool_usage,
        "blocked_resolution": blocked,
        "records_claimable": records,
        "empty_attempt": records["empty_attempt"],
        "empty_attempt_reasons": records["empty_attempt_reasons"],
        "archaeology_thoughts": archaeology,
        "extras": {
            "run_calls": run_calls,
            "engine_calls": engine_calls,
            "writes": (tool_usage["by_command"].get("write_code", 0)
                       + tool_usage["by_command"].get("write_other", 0)),
            "code_writes": tool_usage["by_command"].get("write_code", 0),
            "stop_gate": (meta or {}).get("stop_gate"),
            "meta_note": (meta or {}).get("note"),
        },
    }


# ---------------------------------------------------------------------------
# 对比
# ---------------------------------------------------------------------------

def _get_path(d, dotted):
    cur = d
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _eval_threshold(kind, target, base_val, cand_val):
    if kind == "must_true":
        if cand_val is None:
            return "N/A"
        return "PASS" if cand_val is True else "FAIL"
    if kind == "min":                     # 绝对阈值，不依赖基线
        if cand_val is None:
            return "N/A"
        try:
            return "PASS" if float(cand_val) >= float(target) else "FAIL"
        except (TypeError, ValueError):
            return "N/A"
    if base_val is None or cand_val is None:
        return "N/A"
    try:
        b, c = float(base_val), float(cand_val)
    except (TypeError, ValueError):
        return "N/A"
    if kind == "drop_pct":
        if b <= 0:
            return "N/A"
        return "PASS" if c <= b * (1.0 - target / 100.0) else "FAIL"
    if kind == "max_rise_pct":
        if b < 0:
            return "N/A"
        return "PASS" if c <= b * (1.0 + target / 100.0) else "FAIL"
    return "N/A"


def compare_metrics(base, cand):
    entries = []
    fails = 0
    considered = 0
    for path, kind, target, desc in ACCEPTANCE_THRESHOLDS:
        bv, cv = _get_path(base, path), _get_path(cand, path)
        status = _eval_threshold(kind, target, bv, cv)
        if status in ("PASS", "FAIL"):
            considered += 1
            if status == "FAIL":
                fails += 1
        entries.append({
            "metric": path,
            "baseline": bv,
            "candidate": cv,
            "abs_delta": (round(float(cv) - float(bv), 4)
                          if isinstance(bv, (int, float)) and isinstance(cv, (int, float))
                          else None),
            "rel_pct": _pct(bv, cv),
            "target": desc,
            "threshold": {"kind": kind, "value": target},
            "status": status,
        })
    cand_no = cand.get("attempt_number")
    # FIX14 B：标签写死过 "attempt-66-vs-baseline"，attempt-67 的报告也印 66，
    # 谁基线段也看不出来。改成按实际 attempt 动态生成（有编号用 attempt-N，
    # 没有编号退回 attempt 名，两者都缺才写 unknown）。
    def _label(doc):
        no = doc.get("attempt_number")
        if isinstance(no, int):
            return "attempt-%d" % no
        name = str(doc.get("attempt") or "").strip()
        return name or "unknown"

    scope = "%s-vs-%s" % (_label(cand), _label(base))
    na = sum(1 for e in entries if e["status"] == "N/A")
    cand_empty = bool(cand.get("empty_attempt"))
    base_empty = bool(base.get("empty_attempt"))
    notes = []
    if cand_empty:
        notes.append("候选是空 attempt（empty_attempt=true：own_records=0、无 bench_std、"
                     "accuracy=null）；records/claimable 按实际空数据判，"
                     "卡历史账本不充数")
    if base_empty:
        notes.append("基线是空 attempt（empty_attempt=true），其缺失指标一律 N/A")
    suffix = ("；" + "；".join(notes)) if notes else ""
    if cand_no is not None and cand_no < 66:
        verdict = {"result": "BASELINE-INFO",
                   "reason": "候选 %s 早于 v2（attempt-66）：rule_id/records 阈值不适用，"
                             "结果仅作基线参考%s" % (cand.get("attempt"), suffix)}
    elif fails:
        verdict = {"result": "FAIL",
                   "reason": "%d/%d 条硬阈值未通过（另有 %d 条 N/A）%s"
                             % (fails, considered, na, suffix)}
    elif na:
        verdict = {"result": "INCOMPLETE",
                   "reason": "%d 条硬阈值通过，但 %d 条因基线数据缺失/N-A 未判定%s"
                             % (considered, na, suffix)}
    else:
        verdict = {"result": "PASS",
                   "reason": "%d 条硬阈值全部通过%s" % (considered, suffix)}
    # 防 NaN 防线：含 NaN 的指标不允许产出（--json 会直接抛错而不是写坏文件）
    json.dumps({"baseline": base, "candidate": cand}, allow_nan=False)
    return {
        "schema": SCHEMA,
        "compare": "baseline",
        "acceptance_scope": scope,
        "baseline_attempt": base.get("attempt"),
        "candidate_attempt": cand.get("attempt"),
        "empty_attempt": {"baseline": base_empty, "candidate": cand_empty},
        "baseline": base,
        "candidate": cand,
        "metrics": entries,
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# markdown 渲染
# ---------------------------------------------------------------------------

def _fmt(v):
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return ("%.4f" % v).rstrip("0").rstrip(".")
    return str(v)


def _fmt_cmp(v):
    """--compare 表里的缺失值显示 n/a（不是 0、不是 —，避免被读成 0）。"""
    return "n/a" if v is None else _fmt(v)


def render_md(m):
    tr = m["transcript"]
    L = ["# 设计验收指标：%s" % m["attempt"], ""]
    _res = m.get("attempt_dir_resolve") or {}
    if _res.get("warn"):
        L.append("- **%s**" % _res["warn"])
    elif _res.get("found") is False and _res.get("tried"):
        L.append("- attempt 目录：未找到（解析过 %d 个候选路径）" % len(_res["tried"]))
    L.append("- transcript：%s（source=%s）" %
             ("、".join(tr["files"]) or "未找到", tr["source"]))
    L.append("- 工具调用 %d · thinking %d 块 · tool_errors %d · wall %ss · turns %s"
             % (tr["tool_calls"], tr["thinking_blocks"], tr["tool_errors"],
                _fmt(m.get("wall_time_s")), _fmt(m.get("num_turns"))))
    L.append("")
    L.append("## 指标总览")
    L.append("")
    L.append("| 指标 | 值 | 说明 |")
    L.append("|---|---|---|")
    L.append("| engine_read_ratio | %s | %s/%s 次工具调用命中 engine/门实现（Read/Grep %s + Bash %s；engine 核心 %s + 门脚本 %s） |"
             % (_fmt(m["engine_read_ratio"]),
                m["engine_read"].get("read_grep", 0) + m["engine_read"].get("bash_reads", 0),
                tr["tool_calls"],
                _fmt(m["engine_read"].get("read_grep")),
                _fmt(m["engine_read"].get("bash_reads")),
                _fmt(m["engine_read"].get("engine_module_reads")),
                _fmt(m["engine_read"].get("gate_script_reads"))))
    L.append("| time_to_first_run_s | %s | basis=%s（首次 engine %s / 首次 run %s / 首次代码写 %s） |"
             % (_fmt(m["time_to_first_run_s"]), _fmt(m["time_to_first"].get("basis")),
                _fmt(m["time_to_first"].get("first_engine_call_s")),
                _fmt(m["time_to_first"].get("first_run_s")),
                _fmt(m["time_to_first"].get("first_code_write_s"))))
    L.append("| blocked_resolution.count | %s | by_rule=%s |"
             % (m["blocked_resolution"]["count"],
                json.dumps(m["blocked_resolution"]["by_rule"], ensure_ascii=False)))
    L.append("| records_claimable | %s/%s own（history %s） | own decisions=%s · bench_std claimable=%s · accuracy.ok=%s |"
             % (m["records_claimable"]["records_claimable"],
                m["records_claimable"]["own_records"],
                _fmt(m["records_claimable"]["history_records"]),
                json.dumps(m["records_claimable"]["decisions"], ensure_ascii=False),
                _fmt(m["records_claimable"]["bench_std"].get("claimable")),
                _fmt(m["records_claimable"].get("accuracy_ok"))))
    L.append("| empty_attempt | %s | %s |"
             % (_fmt(m.get("empty_attempt")),
                "、".join(m.get("empty_attempt_reasons") or []) or "—"))
    L.append("| archaeology_thoughts.total_hits | %s | %s · thinking 命中时长占比 %s |"
             % (m["archaeology_thoughts"]["total_hits"],
                json.dumps(m["archaeology_thoughts"]["keywords"], ensure_ascii=False),
                _fmt(m["archaeology_thoughts"].get("hit_time_share"))))
    if m.get("empty_attempt"):
        L.append("")
        L.append("> **empty_attempt=true**：本轮自己的账本 0 条、无 bench_std、accuracy 缺失"
                 "（%s）。卡历史 %s 条旧记录不计入 claimable —— 本 attempt 不能当成功。"
                 % ("、".join(m.get("empty_attempt_reasons") or []),
                    _fmt(m["records_claimable"].get("history_records"))))
    L.append("")
    L.append("## tool_usage_by_task")
    L.append("")
    L.append("- source：`%s`" % m["tool_usage_by_task"]["source"])
    L.append("- by_phase：`%s`"
             % json.dumps(m["tool_usage_by_task"]["by_phase"], ensure_ascii=False))
    L.append("- by_command：`%s`"
             % json.dumps(m["tool_usage_by_task"]["by_command"], ensure_ascii=False))
    L.append("")
    L.append("## blocked_resolution 明细")
    L.append("")
    if m["blocked_resolution"]["rejections"]:
        L.append("| ts | kind | rule | rule_id | 到下次 run 轮数 | 已解决 |")
        L.append("|---|---|---|---|---|---|")
        for r in m["blocked_resolution"]["rejections"]:
            L.append("| %s | %s | %s | %s | %s | %s |"
                     % (_fmt(r["ts"]), r["kind"], r["rule"], _fmt(r["rule_id"]),
                        _fmt(r["next_run_rounds"]), _fmt(r["resolved"])))
        L += ["", "- 显式 rule_id 覆盖率：%s（被拒 %d 次 / 已解决 %d 次；去重后 %s 个 rule_id：%s）"
              % (_fmt(m["blocked_resolution"]["rule_id_coverage"]),
                 m["blocked_resolution"]["count"],
                 m["blocked_resolution"]["resolved"],
                 _fmt(m["blocked_resolution"].get("distinct_rule_ids")),
                 json.dumps(m["blocked_resolution"].get("by_rule_id") or {},
                            ensure_ascii=False))]
    else:
        L.append("- 未检测到门拒绝")
    L.append("")
    L.append("## records_claimable 明细")
    L.append("")
    b = m["records_claimable"]["bench_std"]
    rc = m["records_claimable"]
    L.append("- own records=%s（本轮账本 %s 个文件，source=%s）· history records=%s"
             "（卡历史 %s 个文件，source=%s）"
             % (_fmt(rc["own_records"]), _fmt(rc.get("own_ledger_files")),
                _fmt(rc.get("own_source")), _fmt(rc["history_records"]),
                _fmt(rc.get("history_ledger_files")), _fmt(rc.get("history_source"))))
    L.append("- empty_attempt=%s（reasons=%s）"
             % (_fmt(m.get("empty_attempt")),
                json.dumps(m.get("empty_attempt_reasons") or [], ensure_ascii=False)))
    L.append("- own decisions=%s · claimable=%s · history decisions=%s"
             % (json.dumps(rc["decisions"], ensure_ascii=False),
                _fmt(rc["records_claimable"]),
                json.dumps(rc.get("history_decisions") or {}, ensure_ascii=False)))
    L.append("- bench_std：present=%s · claimable=%s · shapes=%s/%s · file=%s"
             % (_fmt(b.get("present")), _fmt(b.get("claimable")),
                _fmt(b.get("claimable_shapes")), _fmt(b.get("shapes")),
                _fmt(b.get("file"))))
    L.append("- accuracy.ok=%s · claimable_all=%s"
             % (_fmt(m["records_claimable"].get("accuracy_ok")),
                _fmt(m["records_claimable"].get("claimable_all"))))
    L.append("- run 调用 %s 次 · 真实代码写 %s 次 · 写文件 %s 次"
             % (_fmt(m.get("extras", {}).get("run_calls")),
                _fmt(m.get("extras", {}).get("code_writes")),
                _fmt(m.get("extras", {}).get("writes"))))
    return "\n".join(L) + "\n"


def render_compare_md(cmp):
    L = ["# 设计验收指标对比：%s vs %s" % (cmp["baseline_attempt"],
                                          cmp["candidate_attempt"]), ""]
    L.append("- 对比口径：baseline=`%s`（基线）→ candidate=`%s`（待验收）"
             % (cmp["baseline_attempt"], cmp["candidate_attempt"]))
    L.append("- 验收范围：`%s`；**结论：%s**（%s）"
             % (cmp["acceptance_scope"], cmp["verdict"]["result"],
                cmp["verdict"]["reason"]))
    ea = cmp.get("empty_attempt") or {}
    if ea.get("baseline") or ea.get("candidate"):
        L.append("- 空 attempt：基线=%s · 候选=%s（口径：own_records=0 + 无 bench_std + "
                 "accuracy=null；卡历史 records 不计入 claimable）"
                 % (_fmt(ea.get("baseline")), _fmt(ea.get("candidate"))))
    L.append("")
    L.append("| 指标 | 基线 | 候选 | 变化 | 目标 | 结论 |")
    L.append("|---|---|---|---|---|---|")
    for e in cmp["metrics"]:
        rel = ("n/a" if (e["rel_pct"] is None or e["baseline"] is None
                         or e["candidate"] is None) else "%+.1f%%" % e["rel_pct"])
        L.append("| %s | %s | %s | %s | %s | %s |"
                 % (e["metric"], _fmt_cmp(e["baseline"]), _fmt_cmp(e["candidate"]),
                    rel, e["target"], e["status"]))
    L += ["", "> 注：attempt-64 是 v2 前动机基线（任务背景称约 48% 时间在读 engine 源码，"
          "该口径未留档；本脚本按**调用数**口径复算是 10%）；attempt-65 是 P3 拆分后的回归轮"
          "（只重测 champion，策略不同）。**正式验收请用 attempt-66（v2）vs 基线**；"
          "阈值定义见 `docs/design/DESIGN-METRICS.md`。"]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _write_text(path, text):
    if not path:
        return
    out = Path(os.path.expanduser(path))
    if out.parent and not out.parent.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="v2 设计验收指标（只读 transcript/attempt，不跑 GPU）")
    ap.add_argument("--attempt", required=True,
                    help="attempt 目录 / attempt 名（如 attempt-64） / transcript jsonl")
    ap.add_argument("--transcript", default="",
                    help="显式 transcript 文件/目录（覆盖自动定位）")
    ap.add_argument("--attempt-dir", default="",
                    help="显式 attempt 目录（读 meta/bench_std/账本用）")
    ap.add_argument("--compare", nargs=2, default=None,
                    metavar=("baseline", "REF"),
                    help="与基线对比：--compare baseline <attempt 目录|名字|jsonl>")
    ap.add_argument("--baseline-transcript", default="",
                    help="基线显式 transcript（对比模式下覆盖基线自动定位）")
    ap.add_argument("--baseline-attempt-dir", default="",
                    help="基线显式 attempt 目录（读 meta/bench_std/账本用）")
    ap.add_argument("--json", default="", help="把机器可读 JSON 写到这里")
    ap.add_argument("--markdown", default="", help="把 markdown 报告写到这里")
    ap.add_argument("--quiet", action="store_true", help="不打印 markdown")
    a = ap.parse_args(argv)

    if a.compare and str(a.compare[0]).lower() != "baseline":
        sys.stderr.write("--compare 只支持 `--compare baseline <REF>`\n")
        return 2
    try:
        cand = compute_metrics(a.attempt, transcript=a.transcript or None,
                               attempt_dir=a.attempt_dir or None)
        if a.compare:
            base = compute_metrics(a.compare[1],
                                   transcript=a.baseline_transcript or None,
                                   attempt_dir=a.baseline_attempt_dir or None)
            # FIX14 C：解析失败必须**显式 WARN**（stderr，--quiet 也不吞）——
            # 静默会让人把「路径写错」读成「本轮空转」。
            for _d in (cand, base):
                _w = ((_d.get("attempt_dir_resolve") or {}).get("warn") or "").strip()
                if _w:
                    sys.stderr.write("design_metrics: %s\n" % _w)
            doc = compare_metrics(base, cand)
            md = render_compare_md(doc)
        else:
            _w = ((cand.get("attempt_dir_resolve") or {}).get("warn") or "").strip()
            if _w:
                sys.stderr.write("design_metrics: %s\n" % _w)
            doc = cand
            md = render_md(doc)
        payload = json.dumps(doc, ensure_ascii=False, indent=1, allow_nan=False) + "\n"
    except (OSError, ValueError) as exc:      # 只读输入损坏/路径不可读：说明原因，别吞
        sys.stderr.write("design_metrics: %s\n" % exc)
        return 1
    if not a.quiet:
        sys.stdout.write(md)
    _write_text(a.markdown, md)
    _write_text(a.json, payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
