#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""task_split —— 把「下一个候选」拆成一件 20 分钟能做完的事。

## 为什么要有它（PLAN-THIN-AND-DEEP §3 D2）

原先一轮 prompt 说「实现候选 X」，而 X 可能同时包含：写 kernel、注册变体、
编译、验证、写 report。agent 于是先把整条链路读一遍再做 —— 一轮下来
只有 ~13% 的动作是写（D/A/C 三臂的实测）。薄的做法不是砍纪律，而是
**每轮只装一件事**：这一轮要么只注册、要么只实现、要么只调一个旋钮。

## 判定顺序（先解锁，再做深）

1. 有候选的变体**没登记** → `register`：先让它可跑。没登记就测不了，
   这一件不做完，后面全是空转。
2. 已登记且候选带 `means`/`hypothesis` → `implement`：这一条候选的实现。
3. 已登记但没有新假设 → `tune`：只动一个旋钮。
4. 队列空 → `ablate`：用消融找方向（PLAN §3 D3 的入口）。

## 边界

- 读卡只走 `engine/card.py::load_candidates`（归一化 + overlay 只在那里）。
- `_common.py` 的 `VARIANTS`/`HIP_VARIANTS` **AST 读、不执行**（与
  `scripts/tools/check_closed_loop.py::_registered` 同口径）：执行卡片模块会把
  torch/hip 拖进来，而这里只需要名字。
- 只产出文本与一条判据，**不测量、不判定、不写卡**。
- prompt 文本在 `instrument/prompts/task.md`，本文件只填上下文。
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

_ENGINE = Path(__file__).resolve().parent
_OPS = _ENGINE.parent
_REPO = _ENGINE.parents[2]
for _p in (str(_OPS), str(_ENGINE)):          # engine 在前，ops 在后
    if _p not in sys.path:
        sys.path.insert(0, _p)

from card import load_candidates   # noqa: E402
from instrument import render, render_strict  # noqa: E402

#: 候选的终态：这些不再派活（否则 agent 会反复做已完成的事）。
_CLOSED = {"done", "implemented", "adopted", "accepted", "refuted",
           "dropped", "rejected", "obsolete"}

#: prompt_block 的硬上限（PLAN D2 的验收：≤25 行）。
MAX_BLOCK_LINES = 25

_KIND_LABEL = {
    "register": "注册",
    "implement": "实现",
    "tune": "调参",
    "ablate": "消融",
}


# ------------------------------------------------------------------ 读卡
def registered_variants(card) -> set[str]:
    """`_common.py` 里已登记的变体名（VARIANTS / HIP_VARIANTS，AST 读）。

    只认这两个名字：`runs/forged/*.py` 算不算"已登记"是 nextstep 的口径，
    本模块只回答「候选声明的 variant 能不能被 loop.py 解析」——那是这两个
    容器决定的事。
    """
    p = Path(card) / "_common.py"
    if not p.is_file():
        return set()
    try:
        tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError):
        return set()
    got: set[str] = set()
    for node in ast.walk(tree):
        target = None
        value = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            target, value = node.target, node.value
        key = getattr(target, "id", "") if target is not None else ""
        if key not in ("VARIANTS", "HIP_VARIANTS"):
            continue
        try:
            val = ast.literal_eval(value)
        except (ValueError, SyntaxError, TypeError):
            continue
        if isinstance(val, (tuple, list, set)):
            got |= {str(x) for x in val}
        elif isinstance(val, dict):
            got |= {str(k) for k in val}
    return got


def _priority(c: dict) -> tuple[bool, float]:
    """排序键：没写 priority 的排后面；写坏了也不许让排序抛异常。"""
    p = c.get("priority")
    if isinstance(p, (int, float)) and not isinstance(p, bool):
        return (False, float(p))
    return (True, 0.0)


def _open_candidates(cands) -> list[dict]:
    """未终结的候选，按 priority 稳定排序（没写 priority 的排后面）。"""
    out = [c for c in (cands.get("candidates") or [])
           if isinstance(c, dict)
           and str(c.get("status") or "pending").strip().lower() not in _CLOSED]
    return sorted(out, key=_priority)


def _classify(c: dict | None, registered: set[str]) -> str:
    """候选 → kind。`c is None` 表示队列空。"""
    if c is None:
        return "ablate"
    variant = str(c.get("variant") or "")
    if variant and variant not in registered:
        return "register"
    if c.get("means") or c.get("hypothesis"):
        return "implement"
    return "tune"


def _pick(cands, registered, candidate=None):
    """返回 (kind, candidate)。给了 candidate 就只按它分类。"""
    if candidate is not None:
        return _classify(candidate, registered), candidate
    opens = _open_candidates(cands)
    for c in opens:                       # 规则 1：先解锁未登记的变体
        if _classify(c, registered) == "register":
            return "register", c
    for c in opens:                       # 规则 2：实现带假设的候选
        if _classify(c, registered) == "implement":
            return "implement", c
    if opens:                             # 规则 3：已登记、只调一个旋钮
        return "tune", opens[0]
    return "ablate", None                 # 规则 4：消融找方向


def _one_line(s, limit: int = 160) -> str:
    return " ".join(str(s or "").split())[:limit]


def _champion(records) -> str:
    """最近一次 KEEP 的候选 id；没有就留占位符（不猜）。"""
    for r in reversed(list(records or [])):
        get = r.get if isinstance(r, dict) else (lambda k, d=None: getattr(r, k, d))
        if str(get("verdict") or "") == "KEEP" and get("candidate"):
            return str(get("candidate"))
    return "<champion>"


# ------------------------------------------------------------------ 文案
def _family_of(card) -> str:
    """卡的 op-atlas family（取不到返回空串 —— 不猜）。"""
    try:
        import yaml
        atlas = Path(card).resolve().parent.parent / "op-atlas" / "cards"
        for f in atlas.glob("*.yaml"):
            d = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
            if Path(str(d.get("op_card") or "")).name == Path(card).name:
                return str(d.get("family") or "")
    except Exception:                                          # noqa: BLE001
        pass
    return ""


def _body(kind: str, c: dict | None, variant: str, champion: str,
          family: str = "") -> str:
    """这一件事的正文。**只讲这一件**，其余一律列为禁止项。

    四段骨架在 `instrument/prompts/task/*.txt`：这里只**挑模板 + 填值**。
    `kind` 的 if/elif 是「选哪个模板」，不是拼文本 —— 正文一行都不在这里。
    """
    means = _one_line((c or {}).get("means") or (c or {}).get("hypothesis")
                      or (c or {}).get("note") or "（见 candidates.yaml）")
    if kind == "register":
        return render_strict("task/register", variant=variant)
    if kind == "implement":
        return render_strict("task/implement", variant=variant, means=means)
    if kind == "tune":
        return render_strict("task/tune", variant=variant)
    # 消融：本族有阶段定义就按阶段做（引擎筛轴），否则退回逐个删方法。
    if family and _attribution_family(family) is not None:
        return render_strict("task/attribution", champion=champion,
                             family=family)
    return render_strict("task/ablate", champion=champion)


def _attribution_family(name):
    """按族名取阶段定义；模块不可用返回 None（退回老路径，不炸）。"""
    try:
        sys.path.insert(0, str(_ENGINE))
        import attribution
        return attribution.family(name)
    except Exception:                                          # noqa: BLE001
        return None


def _success_check(kind: str, card: str, variant: str, tag: str) -> str:
    """一句机器可读的判据（跑完它返回 0 = 这一件真的做完了）。"""
    card = Path(card)
    split = _ENGINE / "task_split.py"
    loop = _ENGINE / "loop.py"
    if kind == "register":
        # 精确到这一个变体：别的候选还等着注册时，粗判 kind 会假失败。
        return ("%s -I -c \"import sys;sys.path.insert(0,%r);"
                "import task_split as t;assert %r in t.registered_variants(%r)\""
                % (sys.executable, str(_ENGINE), variant, str(card)))
    if kind == "ablate":
        # 无候选 → 只要下一次拆分不再判 ablate，就说明队列里已有东西。
        return ("%s -I %s --card %s --json | %s -c "
                "'import json,sys; assert json.load(sys.stdin)[\"kind\"] != \"ablate\"'"
                % (sys.executable, split, card, sys.executable))
    # implement / tune：引擎能把它跑起来（也不许 agent 自己跑）。
    return ("%s -I %s -C %s run %s"
            % (sys.executable, loop, card, tag or variant or "<tag>"))


def next_task(card, round_no: int, records: list, candidate: dict | None = None) -> dict:
    """把「下一个候选」拆成一件可 20 分钟做完的事。

    参数：
      card      卡目录（str/Path）
      round_no  第几轮（只用于 prompt 里的轮次标注）
      records   已发生的轮次记录（dict 或 IterationRecord；只用来找冠军）
      candidate 可选：orchestrator 已选定的候选。给了就只拆它，不再自己挑。

    返回 `{"kind", "prompt_block", "success_check"}`。`prompt_block` ≤25 行。
    """
    card = Path(card)
    cands = load_candidates(card)
    registered = registered_variants(card)
    kind, c = _pick(cands, registered, candidate)
    tag = str((c or {}).get("id") or "")
    variant = str((c or {}).get("variant") or tag or "<待命名>")
    block = render(
        "task",
        round_no=round_no,
        kind_label=_KIND_LABEL.get(kind, kind),
        scope_line=(" · 候选 `%s`" % tag) if tag else "",
        body=_body(kind, c, variant, _champion(records), _family_of(card)),
        success_check=_success_check(kind, card, variant, tag),
    ).strip("\n") + "\n"
    lines = block.splitlines()
    if len(lines) > MAX_BLOCK_LINES:          # 模板写胖了是 bug，不是文案问题
        raise ValueError("task.md 渲染出 %d 行 > %d：%s"
                         % (len(lines), MAX_BLOCK_LINES, card))
    return {"kind": kind, "prompt_block": block,
            "success_check": _success_check(kind, card, variant, tag)}


# ------------------------------------------------------------------ CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="把卡片的「下一个候选」拆成一件 20 分钟能做完的事。")
    ap.add_argument("--card", required=True, help="算子卡目录")
    ap.add_argument("--round", type=int, default=1, help="轮次（只用于 prompt 标注）")
    ap.add_argument("--json", action="store_true", help="机器可读输出")
    a = ap.parse_args(argv)
    t = next_task(a.card, a.round, [])
    if a.json:
        print(json.dumps(t, ensure_ascii=False))
    else:
        print(t["prompt_block"])
        print("判据：%s" % t["success_check"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
