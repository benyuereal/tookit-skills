#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""提示词模板渲染器（**严格模式**）：静态骨架进 `prompts/`，代码只负责填值。

## 为什么还要一个渲染器（`instrument/__init__.py::render` 不是已经有了吗）

老的 `{{key}}` 渲染器是**宽松**的：缺键 → 空串。它对「模板与代码漂移」是瞎的 ——
把 `{{whne}}` 拼错、或者代码把字段改名，输出只是**少一行**，没有任何东西会红。
而这些文本是喂给被测 agent 的提示词，**少一行就是改 benchmark**。

本渲染器的铁律与宽松版相反：

    · 模板不存在              → 抛 `TemplateError`
    · 占位符没有对应的键      → 抛 `TemplateError`（**绝不静默变空串**）
    · 占位符的值是 `None`     → 抛 `TemplateError`（可选字段请写进 `{{if:key}}`）
    · 语法错 / 标签不闭合     → 抛 `TemplateError`
    · 模板没在 `CONTRACT` 登记 → `--check` 失败（防止「模板加了没人用」）

## 心智模型：模板 = **逐行**的行模板，输出 = 渲染后的行用 `\\n` 连接

这一条决定了所有细节，先说清楚：

    · 模板里一行 = 输出里一行；**行序、空行、缩进都照抄**；
    · `{{loop:key}}` 段展开成 N 份行（每份的行插到同一层）；
    · `{{if:key}}` 段保留 / 丢掉若干行；
    · 结构性标签（`{{loop:}}`/`{{if:}}`/`{{endloop}}`/`{{endif}}`）独占整行时
      **整行消失**，不占输出行、也不产生空行。

所以 `"\\n".join(lines)` 那种写法可以一比一搬过来，空行就是模板里的空行，
**不需要在模板里写 `\\n`，也不会多出尾换行**（原来的 `"\\n".join` 也没有）。
这是刻意选的：这些函数 100% 是「拼一串行再 join」，行模型让「逐字节不变」
变成**可以目视核对**的事。

## 语法

    {{name}}                      变量；支持点号取嵌套：{{sig.card}}
    {{if:key}}                    条件段：假 → 整段行的行消失
      …
    {{endif}}
    {{if:key}}整行正文{{endif}}     独占整行的条件段 = **可选行**
                                  （`if t.get("x"): lines.append` 的直译）
    {{loop:key}}                  循环段：每个元素把段内的行展开一遍
      …
    {{endloop}}

循环体内 `{{name}}` 先查当前元素，再查外层上下文；元素必须带齐 `CONTRACT` 里
声明的全部字段（少一个 = 模板与代码漂移，直接抛）。

**只支持行级条件**：半个句子按条件拼（`"前" if c else "后" + "尾"`）不支持 ——
那正是「拼接」本身，硬套模板只会把 if 搬进模板文件。

## 占位符为什么用双花括号

单花括号要留给正文：提示词里有 `{card}`、有 JSON 字面量、有 `%s`。用单花括号
做占位符，这些正文全要转义 —— 一转义就不再是「把原文抄进模板」，
「输出逐字节不变」也没法目视核对了。双花括号同时与本仓既有的 `{{key}}`
约定一致（`instrument/prompts/*.md`、`scripts/templates/`）。

## 用法

    # 体检（语法 + 占位符 × 调用方双向对账 + 干跑）
    python3 -I Plugins/ops/instrument/render.py --check
    python3 -I Plugins/ops/instrument/render.py --list

    # 引擎侧按路径加载（**不要** `from instrument.render import …`，见下）
    text = _tpl_render("toolbox/detail", count=3, max_tools=5, tools=[...])

## 为什么引擎侧按路径加载，而不是 `from instrument.render import render`

`instrument/__init__.py` 里的**老** `render()` 是全仓 5 个模块在用的
`from instrument import render`。Python 一旦 `import instrument.render`（子模块），
就会把包属性 `instrument.render` 覆盖成**模块对象** —— 那 5 个模块的
`from instrument import render` 会静默拿到模块而不是函数，调用即 TypeError。
所以本文件只作为**脚本**运行、或经 `spec_from_file_location` 按路径加载，
模块名另起（`_ops_prompt_render`）。`tests/test_prompt_templates.py` 里有一条
守卫用例钉住这件事。
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

__all__ = [
    "TemplateError", "Contract", "CONTRACT", "PROMPT_DIR",
    "render", "render_all", "check", "template_names",
]

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"

#: 模板后缀。只收 `.txt`：`prompts/*.md` 是老宽松渲染器的地盘，互不干扰。
SUFFIX = ".txt"


class TemplateError(Exception):
    """模板缺失 / 语法错 / 占位符没有值。**一律不吞**。"""


class Contract:
    """一个模板的对外契约：谁在用、用哪些键。

    `vars` 是顶层键；`loops` 是 {循环键: 元素字段名}。声明即契约：
    `--check` 会拿它和模板正文、和调用方源码里的关键字实参做**双向**对账。
    """

    __slots__ = ("caller", "vars", "loops", "note")

    def __init__(self, caller, vars=(), loops=None, note=""):
        self.caller = caller                  # ("Plugins/ops/engine/x.py", "func")
        self.vars = tuple(vars)
        self.loops = dict(loops or {})
        self.note = note

    def keys(self):
        """顶层可用键（变量 + 循环）。"""
        return tuple(self.vars) + tuple(self.loops)

    def __repr__(self):                                    # pragma: no cover
        return "Contract(%r, vars=%r, loops=%r)" % (
            self.caller, self.vars, tuple(self.loops))


# ────────────────────────────────────────────────────────── 模板契约登记表
#
# 加模板 = 加一条登记 + 写文件 + 在 `tests/test_prompt_templates.py` 里加一个
# 快照用例。三件事缺一，`--check` 或快照会红。
CONTRACT = {
    "toolbox/detail": Contract(
        caller=("Plugins/ops/engine/toolbox.py", "detail"),
        vars=("count", "max_tools"),
        loops={"tools": ("id", "what", "when", "stages", "paths",
                         "tool", "maps_to", "known_issue", "cmd")},
        note="`loop.py -C <卡> toolbox --all` 的全量明细"),

    "toolbox/list": Contract(
        caller=("Plugins/ops/engine/toolbox.py", "render"),
        vars=("stage_label", "stage_when", "hidden", "loop_py"),
        loops={"tools": ("id", "what", "cmd")},
        note="`status` 里的「可用工具」段（按 stage 只露 3–5 条）"),

    "evidence/list": Contract(
        caller=("Plugins/ops/engine/tool_evidence.py", "format_evidence"),
        loops={"rows": ("tool", "mark", "ts", "text")},
        note="report 的「## 依据（工具输出）」逐条证据"),

    "task/register": Contract(
        caller=("Plugins/ops/engine/task_split.py", "_body"),
        vars=("variant",),
        note="D2 任务块：只注册，不测性能"),

    "task/implement": Contract(
        caller=("Plugins/ops/engine/task_split.py", "_body"),
        vars=("variant", "means"),
        note="D2 任务块：只实现这一条候选"),

    "task/tune": Contract(
        caller=("Plugins/ops/engine/task_split.py", "_body"),
        vars=("variant",),
        note="D2 任务块：只调一个旋钮"),

    "task/ablate": Contract(
        caller=("Plugins/ops/engine/task_split.py", "_body"),
        vars=("champion",),
        note="D2 任务块：没有可派候选时用消融找方向"),

    "task/attribution": Contract(
        caller=("Plugins/ops/engine/task_split.py", "_body"),
        vars=("champion", "family"),
        note="D2 任务块：按运行阶段消融（族由 op-atlas family 决定）"),

    "attribution": Contract(
        caller=("Plugins/ops/engine/attribution.py", "attribution_prompt"),
        vars=("family", "card_suffix", "menu"),
        note="按阶段消融的完整 prompt：菜单由 select_axes 裁剪后渲染"),
}


# ─────────────────────────────────────────────────────────────── 词法/语法
_VAR = re.compile(r"\{\{\s*([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*\}\}")
_TAG = re.compile(r"\{\{(.*?)\}\}", re.S)
_LOOP_OPEN = re.compile(r"\{\{\s*loop:([A-Za-z_]\w*)\s*\}\}")
_IF_OPEN = re.compile(r"\{\{\s*if:([A-Za-z_]\w*)\s*\}\}")
#: 独占整行的可选行：`{{if:k}}正文{{endif}}`（正文里不允许再套 if）
_IF_LINE = re.compile(r"\{\{if:([A-Za-z_]\w*)\}\}(.*)\{\{endif\}\}", re.S)
_ENDLOOP = "{{endloop}}"
_ENDIF = "{{endif}}"


def _segments(line, name, lineno):
    """把一行切成 [("text", s) | ("var", key)]；认不出的 `{{…}}` 直接抛。"""
    out, pos = [], 0
    for m in _TAG.finditer(line):
        if m.start() > pos:
            out.append(("text", line[pos:m.start()]))
        if not _VAR.fullmatch(m.group(0)):
            raise TemplateError(
                "%s:%d 不认识的标签 %r（只支持 {{name}} / {{loop:key}} / "
                "{{if:key}} / {{endloop}} / {{endif}}）"
                % (name, lineno, m.group(0)))
        out.append(("var", m.group(1).strip()))
        pos = m.end()
    if pos < len(line):
        out.append(("text", line[pos:]))
    return out


def _parse_body(lines, i, name, stack):
    """把 lines[i:] 解析成节点表；遇到本层的闭合标签就返回（游标停在它后面）。

    节点：("line", [seg…]) / ("loop", key, [node…]) / ("if", key, [node…]) /
          ("optline", key, [seg…])
    """
    nodes = []
    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()
        lineno = i + 1

        if not stripped:                        # 空行 = 输出里一个空行
            nodes.append(("line", []))
            i += 1
            continue

        m = _LOOP_OPEN.fullmatch(stripped)
        if m:
            body, i = _parse_body(lines, i + 1, name, stack + ["loop"])
            nodes.append(("loop", m.group(1), body))
            continue
        if stripped == _ENDLOOP:
            if not stack or stack[-1] != "loop":
                raise TemplateError("%s:%d 多出来的 %s" % (name, lineno, _ENDLOOP))
            return nodes, i + 1

        m = _IF_OPEN.fullmatch(stripped)
        if m:
            body, i = _parse_body(lines, i + 1, name, stack + ["if"])
            nodes.append(("if", m.group(1), body))
            continue
        if stripped == _ENDIF:
            if not stack or stack[-1] != "if":
                raise TemplateError("%s:%d 多出来的 %s" % (name, lineno, _ENDIF))
            return nodes, i + 1

        m = _IF_LINE.fullmatch(stripped)
        if m:
            inner = m.group(2)
            if "{{if:" in inner or "{{endif}}" in inner:
                raise TemplateError(
                    "%s:%d 可选行里不允许嵌套条件段（拆成多行条件段）"
                    % (name, lineno))
            nodes.append(("optline", m.group(1),
                          _segments(inner, name, lineno) if inner else []))
            i += 1
            continue

        if "{{loop:" in stripped or "{{if:" in stripped or stripped in (
                _ENDLOOP, _ENDIF):
            raise TemplateError(
                "%s:%d 条件/循环标签必须独占整行或包住整行：%r"
                % (name, lineno, stripped))

        if raw != raw.rstrip():
            raise TemplateError("%s:%d 行尾有多余空白（会被逐字节带进输出）"
                                % (name, lineno))
        nodes.append(("line", _segments(raw, name, lineno)))
        i += 1

    if stack:
        raise TemplateError("%s 里有未闭合的 %s（缺 %s）"
                            % (name, stack[-1],
                               _ENDLOOP if stack[-1] == "loop" else _ENDIF))
    return nodes, i


def _parse(text, name):
    return _parse_body(text.splitlines(), 0, name, [])[0]


# ─────────────────────────────────────────────────────────────────── 渲染
def _lookup(key, scope, path):
    """先查最内层（循环元素），再逐层往外。**查不到就抛**，不返回 None。"""
    head, _, rest = key.partition(".")
    found, val = False, None
    for layer in scope:
        if head in layer:
            found, val = True, layer[head]
            break
    if not found:
        raise TemplateError("%s：模板要的键 %r 没有任何一层提供（模板与代码漂移）"
                            % (path, key))
    for part in [p for p in rest.split(".") if p]:
        if isinstance(val, dict) and part in val:
            val = val[part]
        else:
            raise TemplateError("%s：%r 取不到子键 %r" % (path, key, part))
    return val


def _as_text(key, val, path):
    if val is None:
        raise TemplateError(
            "%s：%r 的值是 None —— 可选字段请写进 {{if:%s}} 段" % (path, key, key))
    return val if isinstance(val, str) else str(val)


def _render_segs(segs, scope, path):
    out = []
    for seg in segs:
        if seg[0] == "text":
            out.append(seg[1])
        else:
            out.append(_as_text(seg[1], _lookup(seg[1], scope, path), path))
    return "".join(out)


def _render_lines(nodes, scope, path):
    """渲染成**输出行**的列表（调用方用 "\\n".join）。"""
    out = []
    for node in nodes:
        kind = node[0]
        if kind == "line":
            out.append(_render_segs(node[1], scope, path))
        elif kind == "optline":
            if _lookup(node[1], scope, path):
                out.append(_render_segs(node[2], scope, path))
        elif kind == "if":
            if _lookup(node[1], scope, path):
                out.extend(_render_lines(node[2], scope, path))
        elif kind == "loop":
            items = _lookup(node[1], scope, path)
            if not isinstance(items, (list, tuple)):
                raise TemplateError("%s：{{loop:%s}} 要 list/tuple，给的是 %s"
                                    % (path, node[1], type(items).__name__))
            for it in items:
                if not isinstance(it, dict):
                    raise TemplateError("%s：{{loop:%s}} 的元素要是 dict，给的是 %s"
                                        % (path, node[1], type(it).__name__))
                out.extend(_render_lines(node[2], [it] + list(scope), path))
        else:                                              # pragma: no cover
            raise TemplateError("内部错误：未知节点 %r" % (kind,))
    return out


_CACHE: dict = {}


def _load(name):
    """按名字读模板（不带后缀就补 `.txt`）→ (源码, 行表, 节点树)。"""
    hit = _CACHE.get(name)
    if hit is not None:
        return hit
    if not isinstance(name, str) or not name:
        raise TemplateError("模板名必须是非空字符串，给的是 %r" % (name,))
    fname = name if name.endswith(SUFFIX) else name + SUFFIX
    path = PROMPT_DIR / fname
    try:
        source = path.read_text(encoding="utf-8")
    except OSError as e:
        raise TemplateError("没有模板 %r（找的是 %s）：%s" % (name, path, e)) from None
    if not source.endswith("\n"):
        raise TemplateError("%s：模板文件必须以一个换行结尾" % fname)
    lines = source.splitlines()
    if lines and not lines[-1].strip():
        raise TemplateError("%s：模板文件末尾多了空行（会多出一个输出行）" % fname)
    hit = _CACHE[name] = (source, lines, _parse_body(lines, 0, fname, [])[0])
    return hit


def template_names():
    """`prompts/` 下所有 `.txt` 模板（相对路径、去后缀、正斜杠）。"""
    if not PROMPT_DIR.is_dir():
        return []
    return sorted(
        p.relative_to(PROMPT_DIR).as_posix()[: -len(SUFFIX)]
        for p in PROMPT_DIR.rglob("*" + SUFFIX))


def render(name, /, **ctx):
    """按模板名渲染。缺模板/缺键/语法错 → `TemplateError`（**不静默**）。"""
    return "\n".join(_render_lines(_load(name)[2], [ctx], name))


# ─────────────────────────────────────────────────────────────── 体检
def _dummy(contract):
    """按契约造一份「全真」上下文，用于干跑（条件段两条分支都要走）。"""
    ctx = {k: "<%s>" % k for k in contract.vars}
    for key, fields in contract.loops.items():
        ctx[key] = [{f: "<%s.%s>" % (key, f) for f in fields}]
    return ctx


def _falsy(contract):
    """按契约造一份「全假」上下文：所有可选行 / 条件段都走假分支。"""
    ctx = {k: "" for k in contract.vars}
    for key, fields in contract.loops.items():
        ctx[key] = []                                  # 0 个元素也要能渲染
    return ctx


def _used(nodes, acc):
    """模板正文用到的键 → {"top": set, "loop": {key: {"var": set, "cond": set}}}。"""
    for node in nodes:
        kind = node[0]
        if kind == "line":
            acc["top"] |= {s[1].split(".")[0] for s in node[1] if s[0] == "var"}
        elif kind == "optline":
            acc["top"] |= {node[1]}
            acc["top"] |= {s[1].split(".")[0] for s in node[2] if s[0] == "var"}
        elif kind == "if":
            acc["top"].add(node[1])
            _used(node[2], acc)
        elif kind == "loop":
            inner = {"top": set(), "loop": {}}
            _used(node[2], inner)
            acc["loop"][node[1]] = inner
            acc["top"] |= {node[1]}
    return acc


def _call_kwargs(relpath, func, root):
    """从调用方源码抠出 `render("名字", 关键字实参…)` 的实参集合。

    `--check` 的反向对账：模板要的键，调用方必须真的传；调用方传的键，
    模板必须真的用。任何一边多出来都是漂移。
    """
    path = Path(root) / relpath
    if not path.is_file():
        raise TemplateError("契约里登记的调用方不存在：%s" % relpath)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.name != func:
            continue
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Call):
                continue
            f = sub.func
            fname = f.id if isinstance(f, ast.Name) else getattr(f, "attr", "")
            if fname not in ("render", "_tpl_render", "render_strict"):
                continue
            if not sub.args or not isinstance(sub.args[0], ast.Constant):
                raise TemplateError(
                    "%s::%s 里有个 render() 的模板名不是字面量（--check 没法对账）"
                    % (relpath, func))
            name = sub.args[0].value
            if any(k.arg is None for k in sub.keywords):
                raise TemplateError(
                    "%s::%s 里 render(%r) 用了 **kwargs（--check 没法对账）"
                    % (relpath, func, name))
            if name in found:
                raise TemplateError("%s::%s 里 render(%r) 出现了两次"
                                    % (relpath, func, name))
            found[name] = {k.arg for k in sub.keywords}
    if not found:
        raise TemplateError("%s 的 %s() 里找不到任何 render(...) 调用"
                            % (relpath, func))
    return found


def check(root=None):
    """全量体检，返回问题清单（空 list = 通过）。

    ① `prompts/**/*.txt` 与 `CONTRACT` 一一对应（不多不少）
    ② 每个模板都能解析（语法 + 标签闭合 + 文件尾格式）
    ③ 模板用到的占位符 ⊆ 契约声明的键；声明的键都被用到（无死契约）
    ④ 全真 / 全假两份上下文都能干跑（条件段两条分支都走得通）
    ⑤ 调用方源码里 `render(...)` 的关键字实参 == 契约（双向）
    """
    # prompts/ → instrument/ → ops/ → Plugins/ → 仓库根
    root = Path(root) if root is not None else PROMPT_DIR.parents[3]
    problems = []

    files, registered = set(template_names()), set(CONTRACT)
    for name in sorted(files - registered):
        problems.append("%s：模板没在 render.CONTRACT 里登记" % name)
    for name in sorted(registered - files):
        problems.append("%s：CONTRACT 登记了但模板文件不存在" % name)

    for name in sorted(registered & files):
        contract = CONTRACT[name]
        try:
            _load(name)
        except TemplateError as e:
            problems.append(str(e))
            continue
        try:
            render(name, **_dummy(contract))
            render(name, **_falsy(contract))
        except TemplateError as e:
            problems.append("%s 干跑失败：%s" % (name, e))
            continue

        used = _used(_load(name)[2], {"top": set(), "loop": {}})
        for key in sorted(used["loop"]):
            if key not in contract.loops:
                problems.append("%s：模板里的 {{loop:%s}} 没在契约里声明"
                                % (name, key))
        for key in sorted(used["top"]):
            if key in contract.vars or key in contract.loops:
                continue
            problems.append("%s：模板用了 %r，但契约没声明" % (name, key))
        for key in contract.vars:
            if key not in used["top"]:
                problems.append("%s：契约声明了变量 %r 但模板没用到（死契约）"
                                % (name, key))
        for loop, inner in sorted(used["loop"].items()):
            fields = set(contract.loops.get(loop) or ())
            for key in sorted(inner["top"] | set(inner["loop"])):
                if key in contract.keys():
                    continue                       # 允许引外层变量
                if key not in fields:
                    problems.append(
                        "%s：{{loop:%s}} 体内用了 %r，但契约没声明这个字段"
                        % (name, loop, key))
            for key in sorted(fields):
                if key not in inner["top"]:
                    problems.append("%s：契约声明了 %s.%s 但模板没用到（死契约）"
                                    % (name, loop, key))

    for name in sorted(registered):
        contract = CONTRACT[name]
        relpath, func = contract.caller
        try:
            calls = _call_kwargs(relpath, func, root)
        except TemplateError as e:
            problems.append(str(e))
            continue
        if name not in calls:
            problems.append("%s：%s::%s 里没有 render(%r) 调用"
                            % (name, relpath, func, name))
            continue
        got, want = calls[name], set(contract.keys())
        for key in sorted(want - got):
            problems.append("%s：契约声明了 %r，但 %s::%s 没传（渲染时会抛）"
                            % (name, key, relpath, func))
        for key in sorted(got - want):
            problems.append("%s：%s::%s 传了 %r，但契约没声明"
                            % (name, relpath, func, key))
    return problems


def render_all():
    """所有已登记模板 × 全真上下文干跑。返回 {模板名: 文本}。

    测试用：一条断言就能守住「任何模板单独坏掉都会红」。
    """
    return {name: render(name, **_dummy(CONTRACT[name]))
            for name in sorted(CONTRACT)}


# ─────────────────────────────────────────────────────────────────── CLI
def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="render.py", description="提示词模板渲染器（严格模式）")
    ap.add_argument("--check", action="store_true",
                    help="体检所有模板：语法 / 占位符 / 调用方对账 / 干跑")
    ap.add_argument("--list", action="store_true", help="列出模板与契约")
    ap.add_argument("--show", metavar="NAME", help="打印一个模板的渲染结果")
    ap.add_argument("--root", default=None, help="仓库根（默认由本文件位置推出）")
    a = ap.parse_args(argv)

    if a.list:
        for name in sorted(CONTRACT):
            c = CONTRACT[name]
            print("%-16s %-50s %s" % (name, "%s::%s()" % c.caller, c.note))
        print("\n共 %d 个模板，目录 %s" % (len(CONTRACT), PROMPT_DIR))
        return 0

    if a.show:
        if a.show not in CONTRACT:
            print("没有模板 %r" % a.show, file=sys.stderr)
            return 2
        sys.stdout.write(render(a.show, **_dummy(CONTRACT[a.show])))
        return 0

    problems = check(a.root)
    if problems:
        print("✗ 模板体检失败 %d 条：" % len(problems), file=sys.stderr)
        for p in problems:
            print("  - %s" % p, file=sys.stderr)
        return 1
    print("✓ 模板体检通过：%d 个模板，语法/占位符/调用方对账/干跑 全过"
          % len(CONTRACT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
