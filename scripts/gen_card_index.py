#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gen_card_index —— 每张卡根目录的 `INDEX.md`（agent 只读这一页）。

## 为什么需要

三臂实测（`updates/handoff/PLAN-THIN-AND-DEEP-2026-11-30.md` §0.1）：C 臂读了
**55 次**，其中绝大多数是通读 2452 行 SKILL.md 与卡内杂项；固定预算下读得越多，
能迭代的轮数越少。`INDEX.md` 把「进卡先看什么」压到 ≤20 行：三个入口文件、
三条判据、明确写出不要读什么。

## 数据来源（只读文件，不执行卡代码）

- `shapes.yaml`       —— 形状档位名（顶层键）
- `candidates.yaml`   —— `defaults` 段的 `measure_mode`（兼容裸 list / 无 defaults）
- `roofline.json`     => `t_floor_us`（没有就当「未标定」）

口径取不到时写 `event_isolated`：这是**唯一可 claim** 的口径，写成别的会把
探索数字伪装成结论（见 `scripts/tools/measure_mode.py`）。

## 用法

    python3 -I scripts/gen_card_index.py --write            # 全部卡写入/更新
    python3 -I scripts/gen_card_index.py --check            # 只比对；过期/缺失 rc=2
    python3 -I scripts/gen_card_index.py --write --card Plugins/ops/skills/op-xxx
    python3 -I scripts/gen_card_index.py --check --card op-xxx

模板在 `scripts/templates/card_index.md`，用 `scripts/template_render.py::render`
渲染 —— 文本进模板，本脚本只拼动态块。

## 边角

- 目录没有 `_common.py` / `bench/ab.py` / `shapes.yaml`（方法学 skill，如
  `auto-iteration`）时，三个入口换成该目录里真实存在的入口，避免写出死链。
- 只写内容变化的文件（幂等，保留未变文件的 mtime）。
- `--check` 同时判 ≤20 行：超限也算不同步。
"""
from __future__ import annotations

import argparse
import difflib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SKILLS = REPO / "Plugins" / "ops" / "skills"
MAX_LINES = 20
TEMPLATE = "card_index"

_CARD_FILES = (
    ("_common.py", "变体注册 + get_runner"),
    ("bench/ab.py", "测量适配器"),
)
# 方法学 skill 没有卡文件：用真实存在的入口顶替，别在「必读页」上写死链。
_FALLBACK_FILES = (
    ("SKILL.md", "本 skill 的入口说明"),
    ("loop.py", "测量循环入口"),
    ("derive.py", "roofline 推导"),
    ("inspect_so.py", "编译产物检查"),
    ("derive_flags.py", "编译参数推导"),
    ("constants.yaml", "常量与分母来源"),
    ("tools/", "本 skill 的工具"),
    ("references/", "按需查阅的参考"),
    ("evals/", "评测样例"),
)
_CARD_DONT_READ = ("`ledger.md` / `runs/` / 其它卡 / `references/` "
                   "—— 引擎会处理，读了浪费时间。")
_SKILL_DONT_READ = "其它 skill 的产物 —— 引擎会处理，读了浪费时间。"


# ---------------------------------------------------------------- 读文件

def _read_yaml(path: Path):
    """读 YAML；解析失败视为空（坏文件不该让「生成索引」变成硬失败）。"""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return {}
    try:
        import yaml
        data = yaml.safe_load(text)
    except ImportError:                      # 极小环境：退回仓内迷你解析器
        try:
            if str(HERE) not in sys.path:
                sys.path.insert(0, str(HERE))
            from opverify import parse_yaml
            data = parse_yaml(text)
        except Exception:
            return {}
    except Exception:
        return {}
    return data if data is not None else {}


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _shape_names(card_dir: Path):
    data = _read_yaml(card_dir / "shapes.yaml")
    if isinstance(data, dict):
        return [str(k) for k in data]
    if isinstance(data, list):
        names = []
        for item in data:
            if isinstance(item, dict):
                name = item.get("name") or item.get("id")
                if name:
                    names.append(str(name))
            elif isinstance(item, str):
                names.append(item)
        return names
    return []


def _candidates_defaults(card_dir: Path) -> dict:
    """`candidates.yaml` 的 defaults；裸 list = 没有 defaults（与 engine 同义）。"""
    data = _read_yaml(card_dir / "candidates.yaml")
    if isinstance(data, list):
        return {}
    if not isinstance(data, dict):
        return {}
    defaults = data.get("defaults")
    return defaults if isinstance(defaults, dict) else {}


def _measure_mode(card_dir: Path) -> str:
    defaults = _candidates_defaults(card_dir)
    mode = defaults.get("measure_mode")
    if isinstance(mode, str) and mode.strip():
        return mode.strip()
    bench_args = defaults.get("bench_args") or []
    if isinstance(bench_args, (list, tuple)):
        args = [str(x) for x in bench_args]
        if "--measure-mode" in args:
            i = args.index("--measure-mode")
            if i + 1 < len(args) and args[i + 1].strip():
                return args[i + 1].strip()
    # 取不到不是「没有口径」，而是「按唯一可 claim 的口径」。
    # 2026-12-02：口径不是只有 event_isolated —— event_batched 同样可 claim
    # （与 opbench/harness 同协议）。这里返回**当前卡的**口径，取不到再回落。
    return "event_isolated"


def _floor(card_dir: Path) -> str:
    data = _read_json(card_dir / "roofline.json")
    if isinstance(data, dict):
        for key in ("t_floor_us", "floor_us"):
            value = data.get(key)
            if isinstance(value, (int, float)):
                return "%g µs（来源 floor.py）" % float(value)
    return "未标定"


# ---------------------------------------------------------------- 拼块

def _entry_bullets(card_dir: Path, shapes: str):
    """返回 (markdown 列表行, 是否卡形态)。只列真实存在的入口。"""
    bullets = []
    for rel, desc in _CARD_FILES:
        if (card_dir / rel).is_file():
            bullets.append("- `%s` — %s" % (rel, desc))
    if (card_dir / "shapes.yaml").is_file():
        bullets.append("- `shapes.yaml` — 形状档位（%s）" % shapes)
    if bullets:
        return bullets, True
    for rel, desc in _FALLBACK_FILES:
        if (card_dir / rel).exists():
            bullets.append("- `%s` — %s" % (rel, desc))
        if len(bullets) == 3:
            break
    if not bullets:                          # 理论上不会：至少还有 SKILL.md
        bullets.append("- `SKILL.md` — 本 skill 的入口说明")
    return bullets, False


def build_index(card_dir) -> str:
    """渲染一张卡的 INDEX.md 文本（不写盘）。"""
    card_dir = Path(card_dir)
    shape_names = _shape_names(card_dir)
    shapes = " / ".join(shape_names) if shape_names else "未声明"
    bullets, is_card = _entry_bullets(card_dir, shapes)

    # 延迟导入：脚本以 `python3 -I scripts/gen_card_index.py` 运行时 scripts/
    # 就在 sys.path[0]；被 importlib 按路径加载时则手动补。
    try:
        from template_render import render
    except ImportError:
        sys.path.insert(0, str(HERE))
        from template_render import render

    text = render(TEMPLATE,
                  card=card_dir.name,
                  files="\n".join(bullets),
                  measure_mode=_measure_mode(card_dir),
                  floor=_floor(card_dir),
                  dont_read=_CARD_DONT_READ if is_card else _SKILL_DONT_READ)
    if not text.endswith("\n"):
        text += "\n"
    lines = text.splitlines()
    if len(lines) > MAX_LINES:
        raise ValueError("%s 渲染出 %d 行，超过上限 %d"
                         % (card_dir, len(lines), MAX_LINES))
    return text


# ---------------------------------------------------------------- 遍历/动作

def card_dirs():
    """所有「算子卡」目录 = 带 `contract.yaml` 的 `Plugins/ops/skills/op-*`。

    2026-12-06（C3b 文档收敛）：只给**卡**生成根目录 INDEX.md。方法学 skill
    也带 `op-` 前缀但没有 contract.yaml（如 op-gate / op-roofline），它们的入口
    是 SKILL.md，不该再生成「卡索引」——生成的「3 条判据」对它们本来就不成立。
    见 `docs/design/CLEANUP-SKILLS-DOCS.md`。
    """
    if not SKILLS.is_dir():
        return []
    return sorted(p for p in SKILLS.iterdir()
                  if p.is_dir() and p.name.startswith("op-")
                  and (p / "contract.yaml").is_file())


def resolve_card(arg):
    """`--card` 接受路径、目录名或裸算子名；找不到返回 None。"""
    p = Path(arg)
    if p.is_dir():
        return p.resolve()
    for cand in (SKILLS / str(arg), SKILLS / ("op-" + str(arg))):
        if cand.is_dir():
            return cand
    return None


def generate_index(card_dir, write=False) -> dict:
    """生成一张卡的索引；write=False 只算不写。幂等：内容未变不落盘。"""
    card_dir = Path(card_dir)
    path = card_dir / "INDEX.md"
    text = build_index(card_dir)
    old = path.read_text(encoding="utf-8") if path.is_file() else None
    changed = old != text
    if write and changed:
        path.write_text(text, encoding="utf-8")
    return {"card": card_dir.name, "path": path, "text": text,
            "old": old, "changed": changed}


def check_card(card_dir) -> list:
    """返回问题列表；空 = 同步。"""
    card_dir = Path(card_dir)
    path = card_dir / "INDEX.md"
    text = build_index(card_dir)
    if not path.is_file():
        return ["%s: 缺失（期望 %d 行）" % (path, len(text.splitlines()))]
    old = path.read_text(encoding="utf-8")
    problems = []
    n = len(old.splitlines())
    if n > MAX_LINES:
        problems.append("%s: %d 行 > 上限 %d" % (path, n, MAX_LINES))
    if old != text:
        diff = "".join(difflib.unified_diff(
            text.splitlines(keepends=True), old.splitlines(keepends=True),
            fromfile="%s（期望）" % path, tofile="%s（实际）" % path))
        problems.append("%s: 已过期\n%s" % (path, diff.rstrip("\n")))
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="生成/校验每张卡的 INDEX.md（≤%d 行）" % MAX_LINES)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true", help="写入/更新全部卡")
    g.add_argument("--check", action="store_true",
                   help="只比对；缺失/过期 rc=2，全部同步 rc=0")
    ap.add_argument("--card", metavar="PATH",
                    help="只处理一张卡（目录、目录名或算子名）")
    a = ap.parse_args(argv)

    if a.card:
        one = resolve_card(a.card)
        if one is None:
            print("找不到卡：%s" % a.card, file=sys.stderr)
            return 1
        targets = [one]
    else:
        targets = card_dirs()

    if a.write:
        written = unchanged = 0
        for card_dir in targets:
            r = generate_index(card_dir, write=True)
            if r["changed"]:
                written += 1
                print("更新 %s" % r["path"].relative_to(REPO)
                      if r["path"].is_relative_to(REPO) else "更新 %s" % r["path"])
            else:
                unchanged += 1
        print("INDEX.md：写入 %d 张，未变 %d 张（共 %d 张）"
              % (written, unchanged, len(targets)))
        return 0

    problems = []
    for card_dir in targets:
        for problem in check_card(card_dir):
            problems.append(problem)
    if problems:
        for problem in problems:
            print(problem)
        print("不同步：%d 处（跑 --write 修复）" % len(problems), file=sys.stderr)
        return 2
    print("全部同步：%d 张卡的 INDEX.md 与卡数据一致" % len(targets))
    return 0


if __name__ == "__main__":
    sys.exit(main())
