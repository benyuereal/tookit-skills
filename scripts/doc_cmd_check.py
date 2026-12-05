#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""文档里写的 `python3 -I <path>`，那条路径到底存不存在。

## 为什么要有它（2026-12-01 实测）

三臂 MoE 里 C 臂判 `invalid:deliverable_schema`。往下挖，根因之一是**死链**：

    C 臂 CLAUDE.md 写着：python3 -I skill/Plugins/ops/../scripts/op_bootstrap.py
    实际解析成：        skill/Plugins/scripts/op_bootstrap.py   ← 不存在
    真实位置：          skill/scripts/op_bootstrap.py            ← 52 KB，一直在那

`advance.py` 同样死链。也就是说「遇到没有现成卡怎么办」的两条出口**全断**。

这不是笔误问题：`grep` 能证明函数存在，却没人验证过**文档里那条命令能不能跑**。
和「grep 到函数存在就算完成」是同一个病。所以这里把「路径存在」变成可执行检查。

## 规则（避免误报）

- 只认 `python3 -I <path>` 这一种形式
- path 必须匹配 `^[A-Za-z0-9_./-]+$`（带 `<` `$` `*` `{` 的是占位符，跳过）
- 相对路径按**仓库根**解析（文档里的命令都是在仓库根执行的）
- 扫描范围是仓内 `*.md`，跳过 `.git` / `.artifacts` / 临时目录

## 用法

    python3 -I scripts/doc_cmd_check.py                      # 全量，列出所有 DEAD
    python3 -I scripts/doc_cmd_check.py --baseline docs/deadlink-baseline.json
    python3 -I scripts/doc_cmd_check.py --selftest           # 4 条 mutation 自检

`--baseline` 记已知死链（**按路径**记，不按行号，行漂移不算新增），
只对新增返回非零。第一次跑必然一堆 DEAD —— 全部塞进基线，
只保证「从今天起不再新增」，不要为了清零去改历史文档。
"""
import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

#: 历史文档冻结区：写在里面的命令是**当时**的命令，不参与门禁。
#: 为什么：基线只保证「从今天起不再新增」，不是「把历史改写成今天能跑」；
#: 把归档/路线图历史纳入扫描，门禁会常年红 → 被整体忽略（被忽略的门禁=没有门禁）。
#: `archive` 覆盖 docs/archive、updates/archive、updates/handoff/archive；
#: `roadmap-history` 是 updates/engineering-iteration/ 下的历史路线图。
SKIP_DIRS = {".git", ".artifacts", "node_modules", "__pycache__", ".pytest_cache",
             "archive", "roadmap-history"}
SAFE_PATH = re.compile(r"^[A-Za-z0-9_./-]+$")
CMD = re.compile(r"python3\s+-I\s+([^\s`'\"()\[\],;]+)")


def _md_files(root: Path):
    for p in sorted(root.rglob("*.md")):
        if SKIP_DIRS & set(p.parts):
            continue
        yield p


def scan(root=None):
    """返回 (dead, skipped)。dead: [(相对文件, 行号, 路径)]，按文件排序。"""
    root = Path(root or REPO)
    dead, skipped = [], []
    for md in _md_files(root):
        try:
            text = md.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for raw in CMD.findall(line):
                path = raw.rstrip(".:")
                # `-m` / `-c` 是 flag 不是路径（python3 -I -m pytest）
                if not SAFE_PATH.match(path) or path.startswith("-"):
                    skipped.append((str(md.relative_to(root)), lineno, raw))
                    continue
                if path.startswith("/"):
                    candidates = [Path(path)]
                else:
                    # 相对路径先按仓库根解析；再按文档自身所在目录向上逐层
                    # ——卡里的 SKILL.md 写 `bench/ab.py`，那是相对卡目录的。
                    candidates = [root / path]
                    d = md.parent
                    while True:
                        candidates.append(d / path)
                        if d == root or d.parent == d:
                            break
                        d = d.parent
                if not any(c.exists() for c in candidates):
                    dead.append((str(md.relative_to(root)), lineno, path))
    return dead, skipped


def load_baseline(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(data, dict):
        data = data.get("dead") or []
    return set(data or [])


def run(root=None, baseline=None):
    """返回新增死链列表（baseline 为 None 时返回全部死链）。"""
    dead, _ = scan(root)
    if baseline is None:
        return dead
    known = load_baseline(baseline)
    if known is None:
        # 基线缺失不能静默跳过：那等于门禁不存在
        raise SystemExit("基线读不了：%s" % baseline)
    return [d for d in dead if d[2] not in known]


def _report(rows, tag="DEAD"):
    for rel, lineno, path in rows:
        print("%s %s:%d  %s" % (tag, rel, lineno, path))
    return 0 if not rows else 1


# ------------------------------------------------------------------ selftest
def _selftest():
    """四条 mutation：会红的检查器才有意义（ABBA 的静默失效教训）。"""
    ok = True

    def _case(name, fn, want_rc):
        nonlocal ok
        rc, out = fn()
        good = (rc == want_rc) if want_rc is not None else True
        print("%-42s rc=%s %s" % (name, rc, "OK" if good else "FAIL"))
        if not good:
            ok = False
            print("   output:", out.strip()[:300])
        return out

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "scripts").mkdir()
        (root / "scripts" / "real.py").write_text("print(1)\n", encoding="utf-8")
        md = root / "doc.md"

        # 1) 存在的路径 → 0
        md.write_text("跑 `python3 -I scripts/real.py`。\n", encoding="utf-8")
        _case("存在的路径 → 0", lambda: (_report(run(root)), ""), 0)

        # 2) 不存在的路径 → 非 0，且输出里含那条路径
        md.write_text("跑 `python3 -I scripts/nope.py`。\n", encoding="utf-8")
        out = _case("不存在的路径 → 非 0", lambda: (_report(run(root)), ""), 1)
        rows = run(root)
        if not any(r[2] == "scripts/nope.py" for r in rows):
            print("不存在的路径未被识别                  rc=- FAIL")
            ok = False

        # 3) 占位符 → 跳过（不能报死链）
        md.write_text("跑 `python3 -I <skill根>/scripts/x.py`。\n", encoding="utf-8")
        _case("占位符 → 跳过", lambda: (_report(run(root)), ""), 0)

        # 4) 基线里已有的死链 → 0
        md.write_text("跑 `python3 -I scripts/nope.py`。\n", encoding="utf-8")
        base = root / "base.json"
        base.write_text(json.dumps({"dead": ["scripts/nope.py"]}), encoding="utf-8")
        _case("基线内死链 → 0", lambda: (_report(run(root, str(base))), ""), 0)

        # 5) 历史归档目录不参与门禁（冻结文档；基线不是「把历史改成今天能跑」）
        md.write_text("跑 `python3 -I scripts/real.py`。\n", encoding="utf-8")
        arch = root / "updates" / "handoff" / "archive" / "2026-11"
        arch.mkdir(parents=True)
        (arch / "old.md").write_text(
            "跑 `python3 -I scripts/gone.py`。\n", encoding="utf-8")
        roadmap = root / "updates" / "engineering-iteration" / "roadmap-history"
        roadmap.mkdir(parents=True)
        (roadmap / "r.md").write_text(
            "跑 `python3 -I scripts/gone2.py`。\n", encoding="utf-8")
        _case("历史归档目录 → 跳过", lambda: (_report(run(root)), ""), 0)

    print("SELFTEST", "OK" if ok else "FAIL")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description="文档命令死链检查")
    ap.add_argument("--root", default=None, help="扫描根（默认仓库根）")
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--list-skipped", action="store_true")
    a = ap.parse_args(argv)

    if a.selftest:
        return _selftest()

    dead, skipped = scan(a.root)
    print("扫描 %d 个 md；死链 %d 条；跳过占位符 %d 条"
          % (len(list(_md_files(Path(a.root or REPO)))), len(dead), len(skipped)))
    if a.list_skipped:
        for rel, lineno, raw in skipped:
            print("SKIP %s:%d  %s" % (rel, lineno, raw))

    if a.baseline:
        known = load_baseline(a.baseline) or set()
        new = [d for d in dead if d[2] not in known]
        print("基线内 %d 条，新增 %d 条" % (len(known), len(new)))
        return _report(new, "NEW-DEAD")

    return _report(dead)


if __name__ == "__main__":
    sys.exit(main())
