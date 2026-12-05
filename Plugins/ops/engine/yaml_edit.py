#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""candidates.yaml 的**文本级**改写 —— 唯一一处知道「条目怎么写」的代码。

为什么文本级而不是 yaml.safe_dump：safe_dump 会重排注释、引号、多行折叠，
把人工维护的卡文件洗成机器格式。卡是给人读的，所以改写必须**只动目标区域**。

缩进规则（本模块存在的理由）：卡片的列表缩进不统一 —— moe 是 `  - id:`（两格），
flash-mla / silu-mul 是顶格 `- id:`。任何往条目里写字段的地方都必须按
**该段现有条目的实际缩进**推，写死缩进会在顶格卡上生成坏 YAML。
这条规矩出过 5 次 bug，所以集中到 `section_item_indent` 一个真源。
"""
from __future__ import annotations

import json
import re
import time

import yaml

def yaml_scalar(s):
    return json.dumps(str(s), ensure_ascii=False)


def section_span(text, key):
    """顶格段 `key:` 的 [start, end)。段尾 = 下一个顶格**键**行（`xxx:`）或顶格非列表行。

    ★ 2026-12-05 修：原实现把「任何顶格非空行」都当段尾，于是**顶格列表段落**
    （`candidates:` 后面直接是 `- id: ...`，flash-mla / silu-mul 就是这种写法）
    一进来就被截成空段 ⇒ `_item_block` 恒 None ⇒ `adopted_text` 走「新建条目」，
    把重复项插进段首，生成坏 YAML。顶格 `- foo` 是列表项，不是新段。
    """
    m = re.search(r"(?m)^%s:" % re.escape(key), text)
    if m is None:
        return None
    # 段尾：顶格的 `key:` 形式，或顶格但不是列表项（`- `）的行
    nxt = re.search(r"(?m)^(?![ \t-])\S", text[m.end():])
    return m.start(), (m.end() + nxt.start()) if nxt else len(text)


def section_item_indent(text, section):
    """该段里列表项 id 行的实际缩进（0 或 2）。段里还没有条目时按 0。

    种子用 `candidates` 段的风格：同一张卡的列表缩进通常一致；
    两段都空时退回 0（顶格，最宽松）。
    """
    for sec in (section, "candidates"):
        sp = section_span(text, sec)
        if sp is None:
            continue
        m = re.search(r"(?m)^( *)- id: ", text[sp[0]:sp[1]])
        if m:
            return len(m.group(1))
    return 0


def entry_indent(text, section, item_id):
    """条目字段的缩进量：id 行缩进 + 2。找不到返回 4（历史默认）。

    卡片有两种列表缩进（`  - id:` 两格 / 顶格 `- id:`）。凡是往条目里
    改写字段的地方都必须按实际缩进推，写死 4 格在顶格卡上会让
    `_field_span` 匹配不到，于是**追加**一行错缩进的字段 ⇒ YAML 坏
    （2026-12-05 实测：adopted_text 与 refutes 计数两处）。
    """
    sp = section_span(text, section)
    if sp is None:
        return 4
    seg = text[sp[0]:sp[1]]
    m = re.search(r'(?m)^( *)- id: [\'"]?%s[\'"]?[ \t]*$' % re.escape(str(item_id)), seg)
    return len(m.group(1)) + 2 if m else 4


def item_block(text, section, item_id):
    """段内 `- id: <item_id>` 那一块的绝对 [start, end)。

    **两种缩进都认**（2026-12-05 修）：本仓卡片的列表缩进不统一 ——
    moe 卡是 `  - id:`（两格），flash-mla / silu-mul 是顶格 `- id:`。
    原实现只认两格，于是对顶格卡 `_item_block` 恒返回 None ⇒
    `adopted_text` 走「新建条目」分支，把重复条目插进段首，
    生成 `candidates:` 下混着两种缩进的坏 YAML（verify 整条不可用，
    实测 flash-mla 的 maxn32）。缩进量按实际匹配到的那个来。

    边界：同一缩进的下一个 `- id: ` 或**顶格非空行**（顶格条目的边界）。
    只在指定段里找，避免 directions / candidates / refuted 三处同名 id 互相误伤。
    """
    sp = section_span(text, section)
    if sp is None:
        return None
    seg = text[sp[0]:sp[1]]
    # id 可能带引号（`- id: "impl-hip"`，moe 卡就是这样写的），两种都认。
    m = re.search(r'(?m)^( *)- id: [\'"]?%s[\'"]?[ \t]*$' % re.escape(item_id), seg)
    if m is None:
        return None
    ind = len(m.group(1))
    rest = seg[m.end():]
    # 段尾：同缩进的下一项，或比它更浅的非空行（顶格条目遇到任何顶格行即止）
    boundary = r"(?m)^(?:%s- id: |\S)" % (" " * ind,) if ind else r"(?m)^(?:- id: |\S)"
    nxt = re.search(boundary, rest)
    end = m.end() + (nxt.start() if nxt else len(rest))
    return sp[0] + m.start(), sp[0] + end


def cand_block(text, tag):
    return item_block(text, "candidates", tag)


def write_candidates(p, text):
    """先校验再落盘：写坏了立刻炸，且不覆盖原文件。"""
    import yaml
    try:
        yaml.safe_load(text)
    except Exception as e:
        raise SystemExit("拒绝写入：生成的 YAML 无法解析（%s）。原文件未改动。" % e)
    p.write_text(text)


def drop_refuted(text, tag):
    """删掉 refuted 段里同 id 的旧条目（保证判死是幂等的）。"""
    blk = item_block(text, "refuted", tag)
    if blk is None:
        return text
    return text[:blk[0]] + text[blk[1]:]


def scalar(v):
    """简单标识符不加引号（和手写风格一致），其余走 JSON 字符串。"""
    if isinstance(v, bool) or isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, str) and re.match(r"^[A-Za-z_][\w.-]*$", v):
        return v
    return yaml_scalar(v)


def render_field(indent, key, value):
    pad = " " * indent
    if isinstance(value, (list, tuple)):
        out = "%s%s:\n" % (pad, key)
        for v in value:
            out += "%s  - %s\n" % (pad, scalar(v))
        return out
    return "%s%s: %s\n" % (pad, key, scalar(value))


def field_span(seg, indent, key):
    """seg 内 `    key:` 这一段的 [start, end)；多行列表值（更深缩进的 `- ...`）一并算进来。"""
    lines = seg.splitlines(keepends=True)
    off = 0
    for i, ln in enumerate(lines):
        if re.match(r"^%s%s:" % (" " * indent, re.escape(key)), ln):
            j = i + 1
            while j < len(lines) and re.match(r"^ {%d,}\S" % (indent + 2), lines[j]):
                j += 1
            return off, off + sum(len(x) for x in lines[i:j])
        off += len(ln)
    return None


def set_field(text, block, indent, key, value):
    """在 block 指向的条目里设置字段：有就整段替换（含多行值），没有就追加到最后。"""
    if block is None:
        return text
    s, e = block
    seg = text[s:e]
    if not seg.endswith("\n"):
        seg += "\n"
    rendered = render_field(indent, key, value)
    span = field_span(seg, indent, key)
    if span:
        seg = seg[:span[0]] + rendered + seg[span[1]:]
    else:
        seg = seg.rstrip("\n") + "\n" + rendered
    return text[:s] + seg + text[e:]


def to_refuted(text, tag, why, kind, direction=None):
    """把一个条目从 candidates/directions 挪进 refuted —— **已判死只有这一个落点**。"""
    blk = cand_block(text, tag)
    if blk:
        text = text[:blk[0]] + text[blk[1]:]
    text = drop_refuted(text, tag)
    # 同一 id 只能在一个落点：从 stalled 转 refuted 时要把 stalled 的残影清掉，
    # 否则两处各说各话（一处说「结构变了值得留」，一处说「机制不成立」）。
    text = drop_item(text, "stalled", tag)
    # 缩进按 refuted 段现有条目的实际写法推（顶格 `- id:` 或两格 `  - id:`），
    # 写死两格会在顶格卡上生成半缩进条目 ⇒ 后续每条都是坏 YAML。
    _ri = section_item_indent(text, "refuted")
    _p, _q = " " * _ri, " " * (_ri + 2)
    body = "%s- id: %s\n%skind: %s\n" % (_p, scalar(tag), _q, scalar(kind))
    if direction:
        body += "%sdirection: %s\n" % (_q, scalar(direction))
    body += "%sreason: %s\n%son: %s\n" % (
        _q, yaml_scalar(why), _q, time.strftime("%Y-%m-%d"))
    m = re.search(r"(?m)^refuted:[ \t]*$\n?", text)
    if not m:
        text = text.rstrip("\n") + "\nrefuted:\n" + body
    else:
        text = text[:m.end()] + body + text[m.end():]
    return text.replace("refuted: []\n", "refuted:\n")


def to_stalled(text, tag, why, what_changed, direction=None, ratio=None):
    """把条目挪进 stalled —— **变慢但结构变了，留作父代**。

    与 _to_refuted 的区别只有一条：stalled **不计方向预算**，所以方向不会被封。
    结构上必须记 `what_changed`（结构上变了什么），否则「变慢」就退化成
    「试过，慢」——那是本仓库明令禁止的写法，也没法当父代复用。
    """
    blk = cand_block(text, tag)
    if blk:
        text = text[:blk[0]] + text[blk[1]:]
    text = drop_item(text, "stalled", tag)
    text = drop_item(text, "refuted", tag)
    # 缩进按 stalled 段现有条目的实际写法推（与 `_to_refuted` 同一条规矩）。
    # 写死两格在顶格卡上会生成半缩进条目 ⇒ YAML 直接坏
    # （实测 op-flash-mla：`loop.py stalled <tag>` 写出的文件解析失败）。
    _si = section_item_indent(text, "stalled")
    _sp_, _sq = " " * _si, " " * (_si + 2)
    body = "%s- id: %s\n%skind: stalled\n" % (_sp_, scalar(tag), _sq)
    if direction:
        body += "%sdirection: %s\n" % (_sq, scalar(direction))
    if ratio is not None:
        body += "%sratio_vs_parent: %s\n" % (_sq, yaml_scalar(str(ratio)))
    body += "%swhat_changed: %s\n" % (_sq, yaml_scalar(what_changed))
    body += "%sreason: %s\n%son: %s\n" % (
        _sq, yaml_scalar(why), _sq, time.strftime("%Y-%m-%d"))
    m = re.search(r"(?m)^stalled:[ \t]*$\n?", text)
    if not m:
        # stalled 段放在 refuted 之前（保持「越靠上越可用」的阅读顺序）
        anchor = re.search(r"(?m)^refuted:[ \t]*$", text)
        if anchor:
            text = text[:anchor.start()] + "stalled:\n" + body + text[anchor.start():]
        else:
            text = text.rstrip("\n") + "\nstalled:\n" + body
    else:
        text = text[:m.end()] + body + text[m.end():]
    return text.replace("stalled: []\n", "stalled:\n")


def drop_item(text, section, tag):
    """删掉某段里同 id 的旧条目（保证落点切换是幂等的）。"""
    blk = item_block(text, section, tag)
    if blk is None:
        return text
    return text[:blk[0]] + text[blk[1]:]


def add_direction(text, dir_id, statement=""):
    """direction-refuted --direction X 遇到未声明的方向：建条目（证伪事件本身就是事实）。

    ★ 2026-12-05：**必须带 statement**。原实现写 `statement: ''`，于是
    `test_directions_have_statement` 会红 —— 那不是测试挑剔，是真的缺：
    一个没有任何说明的方向条目，下一个读卡的人不知道它指什么。
    调用方应把证伪理由的前段传进来。
    """
    # 缩进按该段现有条目的实际写法推（顶格 `- id:` / 两格 `  - id:`），
    # 写死两格在顶格卡上会生成坏 YAML（实测 flash-mla 的 grid-tail 证伪）。
    _di = section_item_indent(text, "directions")
    _dp, _dq = " " * _di, " " * (_di + 2)
    _st = " ".join(str(statement or "").split())[:160] or ("待补：由 %s 的证伪理由反推" % dir_id)
    entry = ("%s- id: %s\n%sstatement: %s\n%sstatus: open\n%srefutes: 0\n"
             % (_dp, scalar(dir_id), _dq, yaml_scalar(_st), _dq, _dq))
    sp = section_span(text, "directions")
    if sp is not None:
        m = re.search(r"(?m)^directions:[ \t]*$", text)
        return text[:m.end() + 1] + entry + text[m.end() + 1:]
    anchor = section_span(text, "candidates") or section_span(text, "refuted")
    if anchor is None:
        return text.rstrip("\n") + "\ndirections:\n" + entry
    return text[:anchor[0]] + "directions:\n" + entry + "\n" + text[anchor[0]:]

def adopted_text(text, tag):
    """把候选条目的 status 改成 adopted（纯文本改写，落盘前由 _write_candidates 校验）。

    ★ 2026-12-05：字段缩进**按条目实际缩进推**，不再写死 4 格。
    本仓卡片有两种列表缩进（`  - id:` 两格 / 顶格 `- id:`），写死 4 格时
    顶格条目的 `status:`（真实缩进 2）匹配不上，于是在条目末尾**追加**一行
    4 格缩进的 `status: adopted` —— YAML 直接坏（实测 moe 卡 impl-hip）。
    """
    blk = cand_block(text, tag)
    if blk:
        seg = text[blk[0]:blk[1]]
        # 条目 id 行的缩进 + 2 = 该条目字段的缩进
        _ind = re.match(r"^( *)- id:", seg)
        pad = " " * (len(_ind.group(1)) + 2 if _ind else 4)
        if re.search(r"^%sstatus: .*$" % re.escape(pad), seg, re.M):
            seg = re.sub(r"^%sstatus: .*$" % re.escape(pad),
                         "%sstatus: adopted" % pad, seg, count=1, flags=re.M)
        else:
            seg = seg.rstrip("\n") + "\n%sstatus: adopted" % pad
        seg = re.sub(r"^%sadopted_on: .*\n" % re.escape(pad), "", seg, flags=re.M)
        seg = seg.rstrip("\n") + "\n%sadopted_on: %s\n" % (pad, time.strftime("%Y-%m-%d"))
        return text[:blk[0]] + seg + text[blk[1]:]
    m = re.search(r"^candidates:[ \t]*$\n?", text, re.M)
    # 缩进按该段现有条目的实际写法推 —— 写死两格在顶格卡上会生成坏 YAML
    # （flash-mla / silu-mul 的 candidates 是顶格 `- id:`）。
    # 这是「缩进 bug 族」的最后一处：`_to_refuted` / `_to_stalled` / `_add_direction`
    # / `adopted_text` 的改写分支都已按实际缩进推，只剩这里的新建分支漏了。
    _ai = section_item_indent(text, "candidates")
    entry = ("%s- id: %s\n%sstatus: adopted\n%sadopted_on: %s\n"
             % (" " * _ai, scalar(tag), " " * (_ai + 2), " " * (_ai + 2),
                time.strftime("%Y-%m-%d")))
    if not m:
        return text.rstrip("\n") + "\ncandidates:\n" + entry
    return text[:m.end()] + entry + text[m.end():]
