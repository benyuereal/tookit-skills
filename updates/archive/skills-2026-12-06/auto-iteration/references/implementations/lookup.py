from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REGISTRY = HERE / "registry.yaml"
def _repo_root() -> Path:
    p = HERE.resolve()
    for cand in [p] + list(p.parents):
        if (cand / ".git").exists():
            return cand
    return p

_ROOT = _repo_root()
def _load_entries() -> dict:
    """读 registry.yaml（不依赖 PyYAML：按 `- id:` 分段 + 正则取 pipeline_doc）。"""
    text = REGISTRY.read_text(encoding="utf-8")
    entries = {}
    blocks = re.split(r"(?m)^\s*-\s+id:\s*", text)
    for b in blocks[1:]:
        lines = b.splitlines()
        if not lines:
            continue
        eid = lines[0].strip().strip("\"'")
        m = re.search(r"(?m)^\s+pipeline_doc:\s*(\S+)", b)
        entries[eid] = {"id": eid, "pipeline_doc": m.group(1) if m else None}
    return entries
def pipeline_doc(entry: str) -> dict:
    """查某个参照实现的整篇深读文档。**不可用时显式返回，不许静默 None。**"""
    entries = _load_entries()
    if entry not in entries:
        return {"status": "entry_not_found", "entry": entry,
                "reason": "registry 里没有条目 %r（可用：%s）"
                          % (entry, ", ".join(sorted(entries)[:8]))}
    declared = entries[entry].get("pipeline_doc")
    if not declared:
        return {"status": "pipeline_doc_unavailable", "entry": entry,
                "declared": None,
                "reason": "条目 %r 没有声明 pipeline_doc（不知道该读哪份深读文档）"
                          % entry}
    rel = str(declared).split("#", 1)[0].strip()
    path = _ROOT / rel
    if not path.is_file():
        return {"status": "pipeline_doc_unavailable", "entry": entry,
                "declared": rel,
                "reason": "条目 %r 的 pipeline_doc 指向的文件不存在：%s（根=%s）"
                          % (entry, rel, _ROOT)}
    return {"status": "ok", "entry": entry, "path": str(path),
            "bytes": path.stat().st_size, "declared": rel}
def available_entries() -> list:
    return sorted(_load_entries())
def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("entry", nargs="?", help="条目 id；省略则列出全部")
    ap.add_argument("--json", action="store_true", dest="json_out")
    a = ap.parse_args(argv)
    if not a.entry:
        if a.json_out:
            print(json.dumps({"entries": available_entries()}, ensure_ascii=False))
        else:
            for e in available_entries():
                print("  %s" % e)
        return 0
    r = pipeline_doc(a.entry)
    if a.json_out:
        print(json.dumps(r, ensure_ascii=False))
    else:
        print("  status = %s" % r["status"])
        if r["status"] == "ok":
            print("  path   = %s (%d bytes)" % (r["path"], r["bytes"]))
        else:
            print("  reason = %s" % r["reason"])
    return 0 if r["status"] == "ok" else 1
if __name__ == "__main__":
    import sys
    sys.exit(main())
