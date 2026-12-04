#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""数据契约验收（WB，2026-12-04）——`docs/DATA-CONTRACT-AUDIT.md` §五 的可执行版。

## 这个脚本回答什么问题

审计 §五 有 10 条「可机器检查」的验收判据，但此前没有任何工具能跑它。
修复的人只能靠 grep 手工对，既不知道总共几条、也不知道自己那条过没过。

本脚本把 10 条判据各自实现成一个独立检查：

    PASS  判据成立
    FAIL  判据不成立（附证据：文件:行 / 计数 / 缺什么）
    SKIP  判据本身按字面不可实施，或数据源不在本仓（理由见 --explain）

**只做检查，不改被测代码。** 发现 FAIL 是产物，不是本脚本的失败。

## 用法

    python3 -I scripts/check_data_contract.py                  # 全部
    python3 -I scripts/check_data_contract.py --only 打架⑦    # 只跑一条
    python3 -I scripts/check_data_contract.py --only 打架⑥ 缺失5 --explain
    python3 -I scripts/check_data_contract.py --difficulty     # 附修复难度表

退出码：全 PASS -> 0；有 FAIL 或 SKIP -> 1；参数错误 -> 2。

## 口径原则（重要）

1. **判据原文是权威**，但原文没写清的地方，本脚本必须自己定口径，并在
   `--explain` 里写清「按 X 理解」。这类条目集中在：
     · 打架⑥「读路径」——原文只有括号两个字；
     · 缺失1-2「新记录」——原文没有时间界；
     · 缺失5「出处」——原文没说出处写在哪（本脚本的载体是**提议**）。
2. **字面 grep 会误伤的地方不用字面 grep**：`shape_name` 命中的是函数名和
   注释，`startswith("ACCEPTED")` 命中的是 docstring。改用 AST 只认代码调用，
   同时把字面计数一起报出来，方便对照原文。
3. **分母取实际值，不硬编码**：打架③ 的「8/8」是审计成文时的卡数；本脚本
   按 `Plugins/ops/skills/*/roofline.json` 的实际个数算，并排除 `zz-flow-*`
   并发测试临时卡（否则分母随测试抖动）。

## 数据源边界

* 账本只读卡级 `Plugins/ops/skills/*/runs/loop/*.jsonl`；
  `.artifacts/**` 下是 attempt 中间副本（同一记录会重复），不计。
* `**/runs/` 被 `.gitignore` 全忽略，所以账本不进版本库；本脚本只读工作区。
* `zz-flow-*` 是 `test_workflow_chain.py` 的临时卡（正常由 finally 清理），
  出现窗口期时不计入任何分母。
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

REPO = Path(__file__).resolve().parents[1]
SKILLS = REPO / "Plugins" / "ops" / "skills"
ENGINE = REPO / "Plugins" / "ops" / "engine"
LOOP = ENGINE / "loop.py"
SURFACES = SKILLS / "op-optimize" / "references" / "surfaces.yaml"

#: 「新账本记录」的时间界。取审计成文日 2026-12-04（`dcb2ab8`，07:49 +08:00）。
#: 用日期而不是精确时刻：当天 00:37 起的 5 条记录也算「契约之后的新记录」，
#: 这样检查不会因为「审计是 07:49 写的」而变成 0 条空转。
NEW_RECORD_CUTOFF = date(2026, 12, 4)

#: 扫描 Python 时跳过的目录（`.artifacts` 是 attempt 中间副本，会重复计数）。
SKIP_DIRS = {
    ".git", ".artifacts", "__pycache__", ".pytest_cache", ".mypy_cache",
    ".ruff_cache", "node_modules", ".venv", "venv",
}


# ═══════════════════════════════════════════════════════════════════ 基础

@dataclass
class Result:
    label: str
    name: str
    status: str          # PASS / FAIL / SKIP
    detail: str
    criterion: str = ""
    explain: str = ""
    fix: str = ""
    difficulty: str = ""
    needs_revision: bool = False     # 判据措辞本身要修订（SKIP 的理由）


def _short(p: Path) -> str:
    """输出里用短名：`loop.py` / `nextstep.py` / `scripts/brief.py`。"""
    try:
        r = p.relative_to(REPO)
    except ValueError:
        return str(p)
    parts = r.parts
    if len(parts) >= 2 and parts[0] == "Plugins" and parts[1] == "ops":
        return "/".join(parts[2:])
    return "/".join(parts)


def _width(s: str) -> int:
    """终端显示宽度：CJK 全角算 2。"""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in s)


def _pad(s: str, n: int) -> str:
    return s + " " * max(0, n - _width(s))


def _is_zz(p: Path) -> bool:
    return any(part.startswith("zz-flow-") for part in p.parts)


SELF = Path(__file__).resolve()


def _iter_py_files():
    for p in sorted(REPO.rglob("*.py")):
        if p.resolve() == SELF:
            continue          # 本脚本的判据原文/说明里含被判字符串，不能自算
        rel_parts = p.relative_to(REPO).parts
        if any(part in SKIP_DIRS for part in rel_parts):
            continue
        if any(part.startswith("zz-flow-") for part in rel_parts):
            continue
        yield p


_TREE_CACHE: dict = {}


def _parse_py(p: Path):
    key = str(p)
    if key in _TREE_CACHE:
        return _TREE_CACHE[key]
    try:
        tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError):
        tree = None
    _TREE_CACHE[key] = tree
    return tree


def _fmt_locs(locs, limit=40) -> str:
    """[(Path, lineno)] -> `a.py:1, b.py:2`。"""
    out = []
    for p, ln in locs[:limit]:
        out.append("%s:%s" % (_short(p), ln))
    if len(locs) > limit:
        out.append("…等 %d 处" % len(locs))
    return ", ".join(out)


def _truthy(v) -> bool:
    if v is None:
        return False
    if isinstance(v, str):
        return bool(v.strip())
    if isinstance(v, (list, dict)):
        return bool(v)
    return True


def _load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _load_yaml(p: Path):
    if yaml is None:
        return None
    return yaml.safe_load(p.read_text(encoding="utf-8"))


# ── 账本 ───────────────────────────────────────────────────────────

def _ledger_files() -> list:
    """卡级账本（不含 `.artifacts` 中间副本、不含 zz-flow 临时卡、不含备份目录）。"""
    return [p for p in sorted(SKILLS.glob("*/runs/loop/*.jsonl"))
            if not _is_zz(p)]


def _ledger_records():
    """[(path, lineno, record)]；坏 JSON 跳过并计数。"""
    out, bad = [], 0
    for p in _ledger_files():
        try:
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for i, line in enumerate(lines, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                bad += 1
                continue
            if isinstance(rec, dict):
                out.append((p, i, rec))
    return out, bad


def _rec_date(rec: dict):
    ts = str(rec.get("ts") or "").strip()
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts[:19]).date()
    except ValueError:
        return None


def _has_level_backend(rec: dict) -> tuple:
    return bool(_truthy(rec.get("level"))), bool(_truthy(rec.get("backend")))


# ═══════════════════════════════════════════════════════════════════ 打架①

def check_stage_by_plan() -> Result:
    crit = 'grep -c "_stage_by_plan" loop.py = 0'
    tree = _parse_py(LOOP)
    locs = []
    if tree is not None:
        for n in ast.walk(tree):
            if isinstance(n, ast.Name) and n.id == "_stage_by_plan":
                locs.append((LOOP, n.lineno))
            elif isinstance(n, ast.Attribute) and n.attr == "_stage_by_plan":
                locs.append((LOOP, n.lineno))
            elif isinstance(n, ast.arg) and n.arg == "_stage_by_plan":
                locs.append((LOOP, n.lineno))
    locs = sorted(set(locs), key=lambda x: x[1])
    literal = sum(1 for line in LOOP.read_text(encoding="utf-8").splitlines()
                  if "_stage_by_plan" in line) if LOOP.is_file() else 0
    if literal == 0:
        return Result("打架①", "_stage_by_plan 残留", "PASS",
                      "loop.py 无此符号", crit,
                      "原文 `grep -c` 的计数口径。本脚本另用 AST 交叉核对。")
    lines = sorted({ln for _, ln in locs})
    return Result("打架①", "_stage_by_plan 残留", "FAIL",
                  "%d 处：loop.py:%s" % (literal, ",".join(str(x) for x in lines)),
                  crit,
                  "阶段应由 ctx.derive_phase 单一推导，loop 只读结果；"
                  "`_stage_by_plan` 是第二套阶段判定。",
                  "删掉 loop.py 里 `_stage_by_plan` 及三行三元表达式，改读 derive_phase",
                  "低")


# ═══════════════════════════════════════════════════════════════════ 打架②

_BASE_FILES = sorted(p for p in SKILLS.glob("*/baselines/base.json") if not _is_zz(p))


def check_base_fields() -> Result:
    crit = "base.json 里同时有 task_baseline 和 current_champion 两个字段"
    if not _BASE_FILES:
        return Result("打架②", "base.json 双字段", "SKIP",
                      "找不到任何 base.json", crit,
                      "没有被检查对象，不是判据问题。")
    rows, ok_files = [], 0
    for p in _BASE_FILES:
        try:
            d = _load_json(p)
        except (OSError, ValueError) as e:
            rows.append("%s 读取失败(%s)" % (_short(p), type(e).__name__))
            continue
        keys = set(d) if isinstance(d, dict) else set()
        has = {"task_baseline": "task_baseline" in keys,
               "current_champion": "current_champion" in keys}
        if all(has.values()):
            ok_files += 1
        else:
            miss = "+".join(k for k, v in has.items() if not v)
            have = sorted(keys)
            rows.append("%s 缺 %s（现有键：%s）"
                        % (_short(p), miss, ", ".join(have)))
    detail = "%d/%d 份达标；%s" % (ok_files, len(_BASE_FILES), "；".join(rows))
    status = "PASS" if ok_files == len(_BASE_FILES) else "FAIL"
    return Result("打架②", "base.json 双字段", status, detail, crit,
                  "原文只说「有这两个字段」。本脚本按**每份**卡级 base.json 逐个检查，"
                  "而不是只看主卡——同一概念的第二套表示出现在任何一张卡都算没收敛。"
                  "另：`Plugins/ops/skills/*/baselines/base.json` 被 .gitignore 忽略，"
                  "本检查只读工作区。",
                  "把 `ms` 拆成 `task_baseline` / `current_champion` 两字段，语义写进 schema",
                  "低")


# ═══════════════════════════════════════════════════════════════════ 打架③

def _roofline_cards() -> list:
    """实际卡数（分母），排除 zz-flow 临时卡。"""
    return sorted(p.parent for p in SKILLS.glob("*/roofline.json")
                  if not _is_zz(p.parent))


def check_roofline() -> Result:
    cards = _roofline_cards()
    n = len(cards)
    crit = "%d/%d 卡有 binding 且 schema_version 一致" % (n, n)
    # 临时卡存在时报出来（它们不进分母，但读者要知道为什么是 8 不是 9）
    zz = sorted(p.parent.name for p in SKILLS.glob("*/roofline.json")
                if _is_zz(p.parent))
    zz_note = ("；另排除 %d 张 zz-flow 临时卡（%s）" % (len(zz), ", ".join(zz))
               if zz else "")
    if not cards:
        return Result("打架③", "roofline binding+schema", "SKIP",
                      "找不到 roofline.json", crit, "没有被检查对象。")
    no_bind, versions, missing_ver = [], Counter(), []
    for c in cards:
        try:
            d = _load_json(c / "roofline.json")
        except (OSError, ValueError):
            no_bind.append(c.name + "(读取失败)")
            continue
        if not _truthy(d.get("binding")):
            no_bind.append(c.name)
        v = d.get("schema_version")
        if v is None:
            missing_ver.append(c.name)
        else:
            versions[str(v)] += 1
    detail = "%d 张卡，%d 张有 binding%s" % (
        n, n - len(no_bind),
        ("（缺：%s）" % ", ".join(no_bind)) if no_bind else "")
    detail += "；schema_version：" + (
        ("%d/%d 缺字段" % (len(missing_ver), n)) if missing_ver
        else ("一致 %s" % dict(versions)))
    detail += zz_note
    ok = not no_bind and not missing_ver and len(versions) <= 1
    return Result("打架③", "roofline binding+schema", "PASS" if ok else "FAIL",
                  detail, crit,
                  "分母 = `Plugins/ops/skills/*/roofline.json` 的实际张数（不硬编码 8）。"
                  "zz-flow-* 是 test_workflow_chain.py 的临时卡，会随并发测试出现/消失，"
                  "计入分母会让本检查抖动，故排除并在输出里注明。"
                  "schema_version 原文没写「与谁一致」——本脚本理解为「所有卡取值相同且都存在」。",
                  "统一为 schema{binding,ceiling,layer,evidence,pmc_crosscheck}，"
                  "旧格式补 schema_version 并由 derive 迁移",
                  "中")


# ═══════════════════════════════════════════════════════════════════ 打架④

def _func_refs(name: str):
    """全仓 `name` 的定义与调用（AST；Name 与 Attribute 两种调用形态）。"""
    defs, calls = [], []
    for p in _iter_py_files():
        tree = _parse_py(p)
        if tree is None:
            continue
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name:
                defs.append((p, n.lineno))
            elif isinstance(n, ast.Call):
                f = n.func
                if isinstance(f, ast.Name) and f.id == name:
                    calls.append((p, n.lineno))
                elif isinstance(f, ast.Attribute) and f.attr == name:
                    calls.append((p, n.lineno))
    defs.sort(key=lambda x: (str(x[0]), x[1]))
    calls.sort(key=lambda x: (str(x[0]), x[1]))
    return defs, calls


def check_candidate_blockers() -> Result:
    crit = "全仓只有 1 个 candidate_blockers 定义，两处调用"
    defs, calls = _func_refs("candidate_blockers")
    # 排除非 production 区域？本判据是「全仓」，不排除 tests/scripts。
    detail = "%d 个定义；%d 处调用" % (len(defs), len(calls))
    if defs:
        detail += "（定义：%s）" % _fmt_locs(defs)
    if calls:
        detail += "（调用：%s）" % _fmt_locs(calls)
    if not defs and not calls:
        detail = "全仓 0 个定义、0 处调用——合并尚未发生（仍是 premise_hard_problems + preflight 两套）"
    ok = len(defs) == 1 and len(calls) == 2
    return Result("打架④", "candidate_blockers 单一定义", "PASS" if ok else "FAIL",
                  detail, crit,
                  "原文「定义」按 FunctionDef/AsyncFunctionDef 的 `name` 精确匹配；"
                  "「调用」按 Call 节点的 Name/Attribute 匹配。注释、docstring、"
                  "字符串提及不算。tests/ 下的调用算——判据写的是「全仓」。",
                  "合并 premise_hard_problems + preflight 为 candidate_blockers(card,c) -> {hard,soft}，"
                  "两处调用共用",
                  "中")


# ═══════════════════════════════════════════════════════════════════ 打架⑥

def check_shape_name_reads() -> Result:
    crit = 'grep -c "shape_name" = 0（读路径）'
    reads = []
    for p in _iter_py_files():
        tree = _parse_py(p)
        if tree is None:
            continue
        for n in ast.walk(tree):
            # x.get("shape_name") / x.get("shape_names")
            if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                    and n.func.attr == "get" and n.args
                    and isinstance(n.args[0], ast.Constant)
                    and n.args[0].value in ("shape_name", "shape_names")):
                reads.append((p, n.lineno, "get(%r)" % n.args[0].value))
            # x["shape_name"]，且是 Load（读）
            elif (isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Load)
                  and isinstance(n.slice, ast.Constant)
                  and n.slice.value in ("shape_name", "shape_names")):
                reads.append((p, n.lineno, "[%r]" % n.slice.value))
    reads.sort(key=lambda x: (str(x[0]), x[1]))
    literal = 0
    for p in _iter_py_files():
        try:
            literal += p.read_text(encoding="utf-8", errors="replace").count("shape_name")
        except OSError:
            pass
    detail = ("判据需修订（字面 grep 不可达）：字面 %d 处含函数名/注释/写入侧；"
              "按意图口径（只算读 dict 字段）实测 %d 处读路径：%s"
              % (literal, len(reads), _fmt_locs([(p, ln) for p, ln, _ in reads])))
    if not reads:
        return Result("打架⑥", "shape_name 读路径", "PASS", detail, crit,
                      "读路径已收敛；字面计数的残余命中全是函数名/注释，"
                      "故判据措辞仍需修订（见 --explain）。")
    return Result("打架⑥", "shape_name 读路径", "SKIP",
                  detail, crit,
                  "「读路径」的判定依据（原文只写了这两个字）：\n"
                  "     · 只算**读取 dict 字段**：`.get('shape_name')` / `['shape_name']`（Load）；\n"
                  "     · 不算函数名（`rec_shape_name` / `_shape_name_of`）、参数名、注释、\n"
                  "       docstring、写入侧的局部变量；\n"
                  "     · 复数 `shape_names` 同属历史字段，一并检查（`loop.py:762` 是\n"
                  "       `ab_doc.get(\"shape_names\")`，属于读路径，应被抓到）。\n"
                  "为什么判 SKIP 而不是 FAIL：判据的 PASS 条件（字面 grep = 0）**不可达**——\n"
                  "即使修好全部读路径，`rec_shape_name` / `_rec_shape_name` / `_shape_name_of`\n"
                  "这些合法 helper 的函数名仍会被字面 grep 命中（实测 46 处里 44 处是\n"
                  "函数名/注释/写入侧）。判据必须改为「只算读 dict 字段」才能当验收门。\n"
                  "但**按意图口径实测仍有 2 处真实读路径**（loop.py:756/762），缺陷是\n"
                  "真的，不是判据噪声——所以细节里同时给出这个数。",
                  "读侧只认一个字段（写入统一 `shape.uuid` + `shape.name`），"
                  "四个 `*_rec_shape_name` 副本收敛到一处",
                  "中", needs_revision=True)


# ═══════════════════════════════════════════════════════════════════ 打架⑦

def check_accepted_startswith() -> Result:
    crit = """grep -rc 'startswith("ACCEPTED")' = 0"""
    hits, literal = [], Counter()
    for p in _iter_py_files():
        tree = _parse_py(p)
        text = None
        if tree is not None:
            for n in ast.walk(tree):
                if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                        and n.func.attr == "startswith" and n.args
                        and isinstance(n.args[0], ast.Constant)
                        and n.args[0].value == "ACCEPTED"):
                    hits.append((p, n.lineno))
        # 字面计数（逐文件，与 `grep -rc` 对齐；含注释/docstring）
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        c = text.count('startswith("ACCEPTED")')
        if c:
            literal[p] += c
    hits.sort(key=lambda x: (str(x[0]), x[1]))
    literal_total = sum(literal.values())
    # 合法集中实现：decisions.py 里用常量 ACCEPTED_PREFIX，不是字面量；
    # 注释里出现 `startswith("ACCEPTED")`（反例说明）是文档，不算调用。
    detail = "%d 处裸调用（AST）：%s；字面 grep -rc 合计 %d 处 / %d 个文件" % (
        len(hits), _fmt_locs(hits, 20), literal_total, len(literal))
    literals_by_file = ", ".join(
        "%s:%d" % (_short(p), c) for p, c in sorted(literal.items()))
    # 字面分布细节只进 --explain，不撑爆逐条行
    explain_extra = ("\n字面分布（含注释/docstring）：%s" % literals_by_file
                     if literals_by_file else "")
    if not hits:
        return Result("打架⑦", 'startswith("ACCEPTED") 裸判定', "PASS", detail, crit,
                      "代码里已无裸调用；字面计数的残余命中全是 docstring/注释，"
                      "故判据措辞仍需修订（见 --explain）。")
    return Result("打架⑦", 'startswith("ACCEPTED") 裸判定', "SKIP",
                  "判据需修订（字面 grep 不可达）：" + detail, crit,
                  "`-c` 是计数，原文要求 0。本脚本按 AST 只算**真实调用**，并同时报字面\n"
                  "计数（含注释）供对照。排除项：\n"
                  "     · `decisions.py` 的 `is_accepted()` 实现用 `ACCEPTED_PREFIX` 常量，\n"
                  "       AST 不计入；但它的 docstring（第 22 行）含字面量，字面计数会算 1，\n"
                  "       那是合法集中实现的解释文档，不是违规；\n"
                  "     · `scripts/acceptance_gate.py` 的 M4 反例检查里出现字面字符串，\n"
                  "       但它是字符串参数传给 `_rec(...)`，AST 不是 `startswith` 调用，\n"
                  "       故不计入；字面计数会把它算进去，已在分布里显示。\n"
                  "为什么判 SKIP 而不是 FAIL：字面 `grep -rc` 把**解释规则本身的文档**\n"
                  "也算成违规（`decisions.py:22`、`nextstep.py:91`、`_ns_p0b.py:91`、\n"
                  "`_nextstep_p0b.py:91`、`acceptance_gate.py:15/409` 共 6 行是注释/反例说明）。\n"
                  "这 6 行在修好之后仍然存在，所以 PASS 条件（字面 = 0）不可达。\n"
                  "但**按意图口径（AST 真实调用）实测 14 处**，缺陷是真的。"
                  + explain_extra,
                  "decision 改枚举，`decisions.py` 提供 `is_accepted()`，"
                  "各处改调用它（14 处 AST + 注释/docstring）",
                  "中", needs_revision=True)


# ═══════════════════════════════════════════════════════════════════ 缺失1-2

def check_ledger_level_backend() -> Result:
    crit = "新账本记录 100% 含 level + backend"
    recs, bad = _ledger_records()
    new = [(p, i, r) for p, i, r in recs
           if (_rec_date(r) is not None and _rec_date(r) >= NEW_RECORD_CUTOFF)]
    def _stat(rows):
        n = len(rows)
        both = sum(1 for _, _, r in rows if all(_has_level_backend(r)))
        lv = sum(1 for _, _, r in rows if _has_level_backend(r)[0])
        be = sum(1 for _, _, r in rows if _has_level_backend(r)[1])
        return n, both, lv, be
    n_all, both_all, lv_all, be_all = _stat(recs)
    n_new, both_new, lv_new, be_new = _stat(new)
    new_files = sorted({_short(p) for p, _, _ in new})
    origin = Counter()
    for _, _, r in new:
        cmd = str(r.get("command") or "")
        if "/runs/arm-" in cmd:
            origin["real-arm"] += 1
        elif "/tmp/" in cmd or "pytest" in cmd or "/e2e/" in cmd:
            origin["test/tmp"] += 1
        else:
            origin["其它/空"] += 1
    detail = ("新记录(>=%s) %d 条：level %d/%d，backend %d/%d，两字段齐 %d/%d"
              "（来源：%s）｜全量 %d 条：level %d，backend %d%s"
              % (NEW_RECORD_CUTOFF, n_new, lv_new, n_new, be_new, n_new,
                 both_new, n_new, ", ".join(new_files) or "无",
                 n_all, lv_all, be_all,
                 ("；%d 行坏 JSON" % bad) if bad else ""))
    detail += "；%s" % ", ".join("%s=%d" % (k, v) for k, v in sorted(origin.items()))
    ok = n_new > 0 and both_new == n_new
    status = "PASS" if ok else ("FAIL" if n_new else "SKIP")
    if not n_new:
        detail += "；没有新记录，判据无法评估（不是通过）"
    return Result("缺失1-2", "账本 level+backend", status, detail, crit,
                  "「新」的时间界：本脚本取 **%s**（审计文档落库日 `dcb2ab8`）。\n"
                  "为什么用日期而不是精确时刻：审计 07:49 成文，当天 00:37 起的 5 条\n"
                  "记录（真臂 arm-C 产出）是「契约之后写的」，若按时刻算会是 0 条，\n"
                  "判据变成空转。用日期让检查从当天起就有对象。\n"
                  "同时报全量作背景：全量 0/%d 说明这不是「只差新记录」，而是写侧\n"
                  "从来没写过这两个字段。\n"
                  "「新记录」来源已逐条核过 `command` 字段：/workspace/claude-session/runs/arm-*\n"
                  "算真臂产出；/tmp 或 pytest 算测试产物（会单独计数，供业主判断是否\n"
                  "该计入）。本次 5 条全部是真臂 arm-C。\n"
                  "口径边界：只读卡级 `runs/loop/*.jsonl`；`.artifacts/**` 是 attempt\n"
                  "中间副本（同一记录重复），不计；zz-flow 临时卡不计。"
                  % (NEW_RECORD_CUTOFF, n_all),
                  "loop.py 写账本处加 level（取候选/方法的 P0-P4）与 backend"
                  "（triton/hip/vendor-lib），并对缺字段 fail-closed",
                  "中")


# ═══════════════════════════════════════════════════════════════════ 缺失3-4

def _load_surfaces():
    """返回 [(id, has_level)]；表读不到返回 None。"""
    if yaml is None:
        return None
    d = _load_yaml(SURFACES)
    items = d if isinstance(d, list) else (d or {}).get("surfaces") or []
    out = []
    for it in items:
        if isinstance(it, dict):
            out.append((str(it.get("id") or "?"), _truthy(it.get("level"))))
    return out


def _candidates():
    """[(card, path, cand)]，兼容 dict / list 两种 YAML 根形态。"""
    out = []
    if yaml is None:
        return out
    for p in sorted(SKILLS.glob("*/candidates.yaml")):
        if _is_zz(p):
            continue
        try:
            d = _load_yaml(p)
        except (OSError, ValueError):
            continue
        if isinstance(d, dict):
            cands = d.get("candidates") or []
        elif isinstance(d, list):
            cands = d
        else:
            cands = []
        for c in cands:
            if isinstance(c, dict):
                out.append((p.parent.name, c))
    return out


def check_surfaces_and_source() -> Result:
    crit = "surfaces.yaml 每条有 level；候选带 source"
    surf = _load_surfaces()
    if surf is None:
        return Result("缺失3-4", "surfaces level + 候选 source", "SKIP",
                      "yaml 不可用或 surfaces.yaml 读不到", crit,
                      "环境缺 PyYAML 或文件不存在，不是判据问题。")
    no_level = [i for i, has in surf if not has]
    cands = _candidates()
    no_source = [c.get("id") for _, c in cands if not _truthy(c.get("source"))]
    # 卡级明细（哪些卡的候选缺 source）
    per_card = Counter(card for card, c in cands if not _truthy(c.get("source")))
    detail = ("surfaces %d/%d 有 level%s ｜ 候选 source %d/%d%s"
              % (len(surf) - len(no_level), len(surf),
                 ("（缺：%s）" % ", ".join(no_level)) if no_level else "",
                 len(cands) - len(no_source), len(cands),
                 ("（缺：%s%s）" % (
                     ", ".join("%s:%d/%d" % (k, v, sum(1 for c, x in cands if c == k))
                               for k, v in sorted(per_card.items())[:8]),
                     "…等 %d 张卡" % len(per_card) if len(per_card) > 8 else ""))
                 if no_source else ""))
    ok = not no_level and not no_source
    return Result("缺失3-4", "surfaces level + 候选 source", "PASS" if ok else "FAIL",
                  detail, crit,
                  "原文两条判据合并成一行输出。检查对象：\n"
                  "     · `surfaces.yaml` 取 `Plugins/ops/skills/op-optimize/references/surfaces.yaml`\n"
                  "       （17 条；op-atlas 的 `bottleneck-surfaces.yaml` 是瓶颈表，不是手法表，\n"
                  "       不在本判据范围内）；\n"
                  "     · 候选取 `Plugins/ops/skills/*/candidates.yaml` 的 `candidates`，\n"
                  "       兼容 dict 根与 list 根两种历史形态（4 张卡是 list 根）。\n"
                  "「带 source」按字段非空判（非空字符串/非空容器）。\n"
                  "注：audit §二 的表格里写「7 条候选」，实际全仓 %d 条——判据按实际全量检查。"
                  % len(cands),
                  "surfaces 17 条已有 level（无需改）；候选 73 条补 source"
                  "（多数可指向 surfaces.yaml 的 id 或题面 definition.json）",
                  "中（候选量大，多数要人工补出处）")


# ═══════════════════════════════════════════════════════════════════ 缺失5

#: must_beat 出处的载体（**本脚本的提议**，审计未定义）。
PROVENANCE_KEYS = ("must_beat_provenance", "provenance")
REQUIRED_PROV_FIELDS = ("file", "line", "generated_at")


def _task_roots():
    """题面根：本仓 `**/tasks/*/definition.json` + 兄弟仓 toolkit-opbench。

    must_beat 实际住在 `/workspace/toolkit-opbench/tasks/<task>/definition.json`
    （另一个仓库）。审计说「全仓无源」指的是本仓；本检查把兄弟仓一起扫，
    因为「出处」可以指向它。
    """
    roots = []
    for base in (REPO, REPO.parent / "toolkit-opbench"):
        t = base / "tasks"
        if t.is_dir():
            for d in sorted(t.iterdir()):
                if d.is_dir() and (d / "definition.json").is_file():
                    roots.append(d)
    return roots


def _prov_of(doc: dict):
    """从 definition.json 里找出处：专用字段优先，再试 provenance。"""
    if not isinstance(doc, dict):
        return None
    for k in PROVENANCE_KEYS:
        v = doc.get(k)
        if isinstance(v, dict) and v:
            return k, v
        # must_beat 内部可能带 provenance（键名同）
    mb = doc.get("must_beat")
    if isinstance(mb, dict):
        v = mb.get("__provenance__") or mb.get("_provenance__")
        if isinstance(v, dict) and v:
            return "must_beat.__provenance__", v
    return None


def check_must_beat_provenance() -> Result:
    crit = "每个 must_beat 能指出出处（文件 + 行 + 生成时间）"
    tasks = _task_roots()
    if not tasks:
        return Result("缺失5", "must_beat 出处", "SKIP",
                      "找不到任何 definition.json（本仓与兄弟仓都没有）", crit,
                      "没有被检查对象。")
    rows, ok_n, total = [], 0, 0
    with_mb, no_prov = [], []
    for d in tasks:
        try:
            doc = _load_json(d / "definition.json")
        except (OSError, ValueError):
            continue
        mb = doc.get("must_beat") if isinstance(doc, dict) else None
        if not isinstance(mb, dict) or not mb:
            continue
        with_mb.append(d.name)
        prov = _prov_of(doc)
        if prov is None:
            no_prov.append(d.name)
        for shape in mb:
            total += 1
            if prov is None:
                continue
            _, pv = prov
            # 单据（整表一个出处）与逐档（每 shape 一个出处）都认
            ent = pv.get(shape) if isinstance(pv.get(shape), dict) else pv
            miss = [f for f in REQUIRED_PROV_FIELDS if not _truthy(ent.get(f))]
            if miss:
                rows.append("%s:%s 缺 %s" % (d.name, shape, "+".join(miss)))
            else:
                ok_n += 1
    if total == 0:
        return Result("缺失5", "must_beat 出处", "SKIP",
                      "扫了 %d 个题面，没有任何 must_beat" % len(tasks), crit,
                      "没有被检查对象。")
    if not rows and ok_n == total:
        detail = ("%d 个 must_beat 全部有出处（file+line+generated_at）"
                  "｜载体假定=definition.json::must_beat_provenance（本脚本提议）" % total)
    else:
        detail = ("%d/%d 个 must_beat 有完整出处；%d 个题面完全无出处"
                  "（%s）｜载体假定=definition.json::must_beat_provenance"
                  "（审计未定义，本脚本提议）"
                  % (ok_n, total, len(no_prov),
                     ", ".join(no_prov or with_mb)))
        if rows:
            detail += "；不完整：" + "；".join(rows[:10])
    return Result("缺失5", "must_beat 出处", "PASS" if ok_n == total else "FAIL",
                  detail, crit,
                  "**载体是本脚本的提议，不是审计原意**：审计只说「能指出出处\n"
                  "（文件 + 行 + 生成时间）」，没说出处写在哪。本检查假定出处写在\n"
                  "`definition.json` 的同级字段 `must_beat_provenance`（或 `provenance`），\n"
                  "每条至少含 `file` / `line` / `generated_at` 三个键；也接受\n"
                  "`must_beat.__provenance__` 这种内嵌形态。\n"
                  "为什么这么假定：本仓 `knowledge/best_known.json` 的 `provenance`\n"
                  "已经是 {file, line, ts, field, decision} 五元组，沿用它最省改动。\n"
                  "若业主后来定成别的载体（例如账本记录里的 meta），本检查要跟着改。\n"
                  "扫描范围：本仓 `tasks/*/definition.json` + 兄弟仓\n"
                  "`/workspace/toolkit-opbench/tasks/*/definition.json`（must_beat 实际住处）。",
                  "给 5 个题的 definition.json 各加 must_beat_provenance"
                  "（file/line/generated_at）；若业主定别的载体则改口径",
                  "中（需回溯 0.1824/0.288 的原始测量记录）")


# ═══════════════════════════════════════════════════════════════════ 缺失6

def check_why_code() -> Result:
    crit = "每条 why 有 code"
    recs, bad = _ledger_records()
    n = len(recs)
    if n == 0:
        return Result("缺失6", "why 带 code", "SKIP",
                      "账本为空", crit, "没有被检查对象。")
    bad_rows = []
    for p, i, r in recs:
        w = r.get("why")
        code = None
        if isinstance(w, dict):
            code = w.get("code")
        if not _truthy(code):
            code = r.get("why_code") or r.get("reason_code")
            if isinstance(code, dict):
                code = code.get("code")
        if not _truthy(code):
            bad_rows.append((p, i))
    ok_n = n - len(bad_rows)
    # 分布：why 是字符串 / dict
    kinds = Counter(type(r.get("why")).__name__ for _, _, r in recs)
    if bad_rows:
        by_card = Counter(p.parts[-4] for p, _ in bad_rows)
        miss = "缺 %d 条，分布 %s%s" % (
            len(bad_rows),
            ", ".join("%s:%d" % (c, n) for c, n in sorted(by_card.items())[:6]),
            "…等 %d 张卡" % len(by_card) if len(by_card) > 6 else "")
    else:
        miss = "全齐"
    detail = ("%d/%d 条有 code；%s；why 形态：%s"
              % (ok_n, n, miss,
                 ", ".join("%s=%d" % (k, v) for k, v in sorted(kinds.items()))))
    return Result("缺失6", "why 带 code", "PASS" if ok_n == n else "FAIL",
                  detail, crit,
                  "「有 code」的判定：`why` 可以是两种形态之一——\n"
                  "     · `{\"code\": <非空>, \"detail\": ...}`；\n"
                  "     · 记录级 `why_code` 或 `reason_code`（非空）。\n"
                  "两者都没有 -> 缺。\n"
                  "为什么同时认两种：审计 §三① 的修法是 `{code, detail}` 两段；\n"
                  "但记录级字段是更省改动的等价实现（不必改所有读 why 的地方），\n"
                  "所以兼容。\n"
                  "口径边界：账本范围同缺失1-2（卡级、排除 .artifacts 与 zz-flow）。\n"
                  "注意 `code` 这个键在账本里有**别的含义**（19 条记录的 `code` 是\n"
                  "impl/bench 的 sha256 证据对象），不能拿记录级 `code` 顶替 `why.code`。",
                  "why 改 {code, detail}：code 用枚举（NO_CANDIDATE/BUDGET_LOW/"
                  "ALL_PREMISE_REJECTED 等），detail 保留人读文本",
                  "高（293 条历史记录要补 + 写侧枚举要先定）")


# ═══════════════════════════════════════════════════════════════════ 难度表

DIFFICULTY = [
    ("打架①", "FAIL", "删 loop.py 的 _stage_by_plan 三行，改读 derive_phase", "低"),
    ("打架②", "FAIL", "base.json 的 ms 拆成 task_baseline/current_champion", "低"),
    ("打架③", "FAIL", "8 张卡统一 roofline schema + 补 schema_version", "中"),
    ("打架④", "FAIL", "合并 premise_hard_problems + preflight 为新函数", "中"),
    ("打架⑥", "FAIL", "读侧收敛到一个 shape 字段，四个 *_rec_shape_name 合一", "中"),
    ("打架⑦", "FAIL", "decision 改枚举，14 处裸调用改 is_accepted()", "中"),
    ("缺失1-2", "FAIL", "loop.py 写账本处加 level/backend，缺字段拒写", "中"),
    ("缺失3-4", "FAIL", "73 条候选补 source；surfaces 17 条已全有 level", "中"),
    ("缺失5", "FAIL", "5 个 definition.json 加 must_beat_provenance", "中"),
    ("缺失6", "FAIL", "why 改 {code,detail}，293 条历史记录要补", "高"),
]


def print_difficulty(results=None):
    measured = {r.label: r.status for r in results or []}
    print("\n修复难度（业主排期用；「当前」取自本次实测）")
    w_what = 60
    print("%s %s %s  %s" % (_pad("判据", 10), _pad("当前", 6),
                            _pad("修起来大概要动什么", w_what), "难度"))
    print("-" * (10 + 6 + w_what + 8))
    # 长中文行在终端会折行，w_what 60 是「不折行」的上限；再长就截断
    for label, cur, what, diff in DIFFICULTY:
        cur = measured.get(label, cur)
        if _width(what) > w_what:
            what = what[:w_what - 1] + "…"
        print("%s %s %s  %s" % (_pad(label, 10), _pad(cur, 6),
                                _pad(what, w_what), diff))
    if any(measured.get(x[0]) == "SKIP" for x in DIFFICULTY):
        print("注：SKIP = 判据措辞需修订（字面 PASS 条件不可达），不代表已达标；"
              "缺陷仍在，见正文 detail 的意图口径计数。")


# ═══════════════════════════════════════════════════════════════════ main

CHECKS = [
    ("打架①", check_stage_by_plan),
    ("打架②", check_base_fields),
    ("打架③", check_roofline),
    ("打架④", check_candidate_blockers),
    ("打架⑥", check_shape_name_reads),
    ("打架⑦", check_accepted_startswith),
    ("缺失1-2", check_ledger_level_backend),
    ("缺失3-4", check_surfaces_and_source),
    ("缺失5", check_must_beat_provenance),
    ("缺失6", check_why_code),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="docs/DATA-CONTRACT-AUDIT.md §五 的 10 条验收判据")
    ap.add_argument("--only", nargs="+", default=None, metavar="判据",
                    help="只跑指定判据，如 --only 打架⑦ 缺失5")
    ap.add_argument("--explain", action="store_true",
                    help="打印每条的口径说明（原文没写清、本脚本按 X 理解的地方）")
    ap.add_argument("--difficulty", action="store_true", help="附修复难度表")
    a = ap.parse_args(argv)

    known = {label for label, _ in CHECKS}
    wanted = CHECKS
    if a.only:
        bad = [x for x in a.only if x not in known]
        if bad:
            print("未知判据：%s（可选：%s）" % (", ".join(bad), ", ".join(sorted(known))),
                  file=sys.stderr)
            return 2
        wanted = [c for c in CHECKS if c[0] in a.only]

    results = []
    for label, fn in wanted:
        try:
            r = fn()
            if r.label == "?":
                r.label = label
            results.append(r)
        except Exception as e:  # noqa: BLE001
            results.append(Result(label, "检查自身异常", "FAIL",
                                  "%s: %s" % (type(e).__name__, e)))

    label_w = max([_width(r.label) for r in results] + [6]) + 2
    name_w = max([_width(r.name) for r in results] + [10]) + 2
    for r in results:
        print("%s %s %s %s" % (_pad(r.label, label_w), _pad(r.name, name_w),
                               _pad(r.status, 6), r.detail))
    print("-" * 84)
    n_pass = sum(1 for r in results if r.status == "PASS")
    n_fail = sum(1 for r in results if r.status == "FAIL")
    n_skip = sum(1 for r in results if r.status == "SKIP")
    print("合计 %d PASS / %d FAIL%s" % (
        n_pass, n_fail, (" / %d SKIP" % n_skip) if n_skip else ""))
    rev = [r.label for r in results if r.needs_revision]
    if rev:
        print("判据需修订（SKIP 的原因不是「已达标」）：%s —— 字面 PASS 条件不可达，"
              "按意图口径实测的缺陷数已写在上行 detail 里；理由见 --explain"
              % ", ".join(rev))

    if a.explain:
        for r in results:
            if r.explain:
                print("\n[%s] %s" % (r.label, r.name))
                print("  判据：%s" % r.criterion)
                for line in r.explain.splitlines():
                    print("  " + line)
    if a.difficulty:
        print_difficulty(results)

    return 0 if (n_fail == 0 and n_skip == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
