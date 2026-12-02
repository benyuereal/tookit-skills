#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_skill_names —— SKILL.md 的 frontmatter `name` 必须与目录名一致。

## 为什么（2026-12-02 实测）

Claude Code 会**静默丢弃** `name` 与目录名不一致的 skill：不报错、不警告，
只是不出现在 agent 的可用 skill 列表里。

实测：25 个 op-* 目录里 4 个 name 不一致 → agent 只收到 21 个。
其中 `op-moe-layer-l1`（本题的卡，name 写成 `moe-layer-l1`）**从来没被
agent 看见过** —— 这比"不调用 Skill"更根本：没有可调的那个。

## 用法

    python3 -I scripts/check_skill_names.py            # 检查全仓
    python3 -I scripts/check_skill_names.py --json     # 机器读

退出码：0 全部一致；1 有不一致（打印清单）。
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_NAME = re.compile(r"^name:\s*(.+)$", re.M)


def scan(root: Path = None) -> list:
    """返回 [(skill_md_path, dirname, declared_name)]，只含不一致的。"""
    root = root or ROOT
    bad = []
    for p in sorted(root.rglob("SKILL.md")):
        if "/.artifacts/" in str(p) or "/node_modules/" in str(p):
            continue
        # 仓库根的 SKILL.md 是**包级入口**（不是某个 skill），name 本来就不等于目录名
        if p.parent == root:
            continue
        d = p.parent.name
        try:
            txt = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        m = _NAME.search(txt)
        nm = m.group(1).strip().strip("\"'") if m else ""
        if nm != d:
            bad.append((str(p.relative_to(root)), d, nm))
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true", dest="json_out")
    ap.add_argument("--root", default=None)
    a = ap.parse_args(argv)
    bad = scan(Path(a.root) if a.root else None)
    if a.json_out:
        print(json.dumps({"ok": not bad, "mismatched": [
            {"file": f, "dir": d, "name": n} for f, d, n in bad]},
            ensure_ascii=False))
    else:
        if not bad:
            print("[ok] 所有 SKILL.md 的 name 都与目录名一致")
        else:
            print("!! %d 个 SKILL.md 的 name 与目录名不一致（Claude Code 会静默丢弃它们）："
                  % len(bad))
            for f, d, n in bad:
                print("   %-58s dir=%-24s name=%r" % (f, d, n))
            print()
            print("   修法：把 frontmatter 的 name 改成目录名。")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
