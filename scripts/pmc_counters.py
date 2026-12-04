#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""pmc_counters —— **本卡可用 PMC 计数器清单**（从 XML 定义解析 + 可选与真机核对）。

## 为什么需要这个文件

写 PMC 采集配置（`rocprof -i pmc.txt`）时，第一件事是「这卡到底有哪些计数器」。
以前只能靠人翻 `/opt/dtk/rocprofiler/lib/rocprofiler/metrics.xml` 或跑
`rocprof --list-basic`（输出 176 KB，人看不完）。本脚本把它变成一条命令：

    python3 -I scripts/pmc_counters.py --list
    python3 -I scripts/pmc_counters.py --list --filter SQ_INSTS
    python3 -I scripts/pmc_counters.py --list --json

## 数据来源（每条都带 `source_file`，不猜）

| 文件 | 内容 | 角色 |
|---|---|---|
| `lib/rocprofiler/gfx_metrics.xml` | 基础计数器（按 gfx 家族分段，`base=` 继承） | 权威定义 |
| `lib/rocprofiler/metrics.xml` | 派生指标（`expr=` 公式，`gfx*_expr` 段） | 权威定义 |
| `libexec/rocprofiler/counters/basic_counters.xml` | rocprofv2 侧（`ROCPROFILER_METRICS_PATH`） | 旁证 |
| `libexec/rocprofiler/counters/derived_counters.xml` | rocprofv2 侧派生 | 旁证 |
| `rocprof --list-basic` / `--list-derived` | **本卡真机枚举** | 实测核对 |

## 本机实测的两个硬事实（2026-12-03，gfx938）

1. **四个 XML 里都没有 `gfx938` 段**（`grep -c gfx938` 全为 0）。所以「gfx938 的
   官方定义段」不存在，只能按家族回退：`gfx938 → gfx9`（`gfx9` 段真实存在）。
   回退事实写进输出的 `notes` 与每条的 `section`，**不当成 gfx938 原生定义**。
2. 真机权威是 `rocprof --list-basic`：gfx938 上有 **1645 个唯一基础计数器名**
   （含 `[0-31]` 之类分块实例），远多于 XML 家族段的 28 条。所以本脚本默认
   `--source xml`（快、离线、可读），需要「本卡到底有没有」时用 `--source live`
   或 `--verify`（后者逐条核对 XML 名是否出现在真机枚举里）。

## 用法

    python3 -I scripts/pmc_counters.py --list                 # XML 家族回退清单
    python3 -I scripts/pmc_counters.py --list --filter LDS
    python3 -I scripts/pmc_counters.py --list --source live   # 真机枚举（~3 s，需 GPU 工具）
    python3 -I scripts/pmc_counters.py --list --verify        # XML ∩ 真机
    python3 -I scripts/pmc_counters.py --json --filter SQ

退出码：0 成功；2 用法错误；3 找不到任何计数器定义；4 XML 与真机核对不上（`--verify` 时）。
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

#: 计数器定义文件（顺序 = 优先级）。路径来自本机实测（2026-12-03）。
XML_FILES = (
    ("/opt/dtk/rocprofiler/lib/rocprofiler/gfx_metrics.xml", "basic", "rocprof v1 基础定义"),
    ("/opt/dtk/rocprofiler/lib/rocprofiler/metrics.xml", "derived", "rocprof v1 派生指标"),
    ("/opt/dtk/rocprofiler/libexec/rocprofiler/counters/basic_counters.xml",
     "basic", "rocprofv2 侧基础定义"),
    ("/opt/dtk/rocprofiler/libexec/rocprofiler/counters/derived_counters.xml",
     "derived", "rocprofv2 侧派生指标"),
)
#: 真机枚举**参数**（`--source live` / `--verify` 才调，~3 s/条；返回码是 1，只看输出）。
#: 只放参数 —— 可执行文件由 `ROCPROF_CANDIDATES` 解析，别重复拼工具名。
LIVE_CMDS = {
    "basic": ("--list-basic",),
    "derived": ("--list-derived",),
}
ROCPROF_CANDIDATES = ("/opt/dtk/rocprofiler/bin/rocprof", "rocprof")
ROCMINFO_CANDIDATES = ("/opt/dtk/bin/rocminfo", "rocminfo")

#: 分段与指标的容错解析（XML 里有**未加引号的属性值**，ElementTree 会直接报错，
#: 例如 `<metric name="GRBM_COUNT" block=GRBM event=0 descr="...">`）。
_SECTION_RE = re.compile(r"<(gfx[0-9a-z_]+)((?:\s+[^>]*)?)>(.*?)</\1>", re.S)
_METRIC_RE = re.compile(r"<metric\s+([^>]*)>")
_ATTR_RE = re.compile(r'([\w:-]+)\s*=\s*("([^"]*)"|([^\s>]+))')
_ARCH_RE = re.compile(r"gfx([0-9]+)([a-z]*)")


# --------------------------------------------------------------------------- #
# 解析
# --------------------------------------------------------------------------- #
def attrs(blob):
    """把 `<metric ...>` 里的属性串解析成 dict（同时支持带引号/不带引号的写法）。"""
    out = {}
    for m in _ATTR_RE.finditer(blob):
        key = m.group(1)
        out[key] = m.group(3) if m.group(3) is not None else m.group(4)
    return out


def read_text(path):
    """读文件；二进制/编码异常时用 replace 兜底（只用于解析名称与描述）。"""
    with open(path, "rb") as f:
        return f.read().decode("utf-8", errors="replace")


def parse_xml_file(path, kind):
    """解析一个定义文件 → `{section: {"base": str|None, "metrics": [{...}]}}`。

    `metrics.xml` 顶部有 `#include "gfx_metrics.xml"` 这种**非 XML 行**，
    所以这里不交给 ElementTree，直接用正则扫段（容错优先，名称/描述就够了）。
    """
    text = read_text(path)
    sections = {}
    for m in _SECTION_RE.finditer(text):
        name, attr_blob, body = m.group(1), m.group(2), m.group(3)
        a = attrs(attr_blob or "")
        metrics = []
        for mm in _METRIC_RE.finditer(body):
            ma = attrs(mm.group(1))
            cname = ma.get("name")
            if not cname:
                continue
            metrics.append({
                "name": cname,
                "kind": kind,
                "expr": ma.get("expr"),          # 派生指标才有
                "block": ma.get("block"),        # 基础计数器才有
                "event": ma.get("event"),
                "description": ma.get("descr") or ma.get("description"),
            })
        sections[name] = {"base": a.get("base"), "metrics": metrics}
    return sections


def load_definitions(files=XML_FILES):
    """加载全部定义文件 → `[{path, kind, role, sections, exists, error}]`。"""
    out = []
    for path, kind, role in files:
        item = {"path": path, "kind": kind, "role": role, "sections": {},
                "exists": os.path.isfile(path), "error": None}
        if item["exists"]:
            try:
                item["sections"] = parse_xml_file(path, kind)
            except (OSError, ValueError) as exc:         # pragma: no cover - 极端
                item["error"] = "%s: %s" % (type(exc).__name__, exc)
        out.append(item)
    return out


# --------------------------------------------------------------------------- #
# 架构解析（gfx938 无原生段 → 家族回退）
# --------------------------------------------------------------------------- #
def detect_arch():
    """从 rocminfo 读本卡 gfx 架构；读不到返回 None（不猜）。"""
    exe = which(ROCMINFO_CANDIDATES)
    if not exe:
        return None, "rocminfo 不可用"
    try:
        r = subprocess.run([exe], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, "rocminfo 执行失败：%s" % exc
    m = _ARCH_RE.search(r.stdout or "")
    if not m:
        return None, "rocminfo 输出里没有 gfx 架构名"
    return "gfx%s%s" % (m.group(1), m.group(2)), "rocminfo"


def which(candidates):
    for c in candidates:
        if os.path.isabs(c):
            if os.path.isfile(c) and os.access(c, os.X_OK):
                return c
        else:
            found = shutil.which(c)
            if found:
                return found
    return None


def family_chain(arch):
    """`gfx938` → `["gfx938", "gfx93", "gfx9"]`（由具体到家族，只保留长度 ≥4）。

    XML 里只有 `gfx9` 这种家族段（`gfx938` 段不存在），所以回退链是必须的。
    """
    m = _ARCH_RE.fullmatch(arch or "")
    if not m:
        return []
    digits, suffix = m.group(1), m.group(2)
    out = []
    for keep in range(len(digits), 0, -1):
        name = "gfx" + digits[:keep] + suffix
        if len(name) >= 4 and name not in out:
            out.append(name)
    return out


def resolve_section(arch, available):
    """在**已存在的段名**里找最具体的那个；返回 `(section, is_fallback)`。

    `gfx938` 的本机实况：`gfx938`/`gfx93` 都不存在，`gfx9` 存在
    ⇒ 返回 `("gfx9", True)` —— 用家族段但**必须标记 fallback**，不能冒充原生。
    """
    chain = family_chain(arch)
    for i, name in enumerate(chain):
        if name in available:
            return name, i > 0
    return None, False


def expand_section(section, sections):
    """沿 `base=` 链累积指标（子段覆盖父段同名指标）。返回 `(metrics, used_sections)`。"""
    order, seen = [], set()
    cur = section
    while cur and cur in sections and cur not in seen:
        order.append(cur)
        seen.add(cur)
        cur = sections[cur].get("base")
    merged = {}
    for name in reversed(order):                     # 父段先，子段覆盖
        for met in sections[name]["metrics"]:
            merged[met["name"]] = dict(met, section=name)
    return list(merged.values()), order


def collect(arch, sources):
    """汇总计数器清单（去重后按名称排序）。`sources` 是 `load_definitions()` 的结果。"""
    notes, counters = [], []
    for src in sources:
        if not src["exists"]:
            notes.append("缺定义文件：%s" % src["path"])
            continue
        sections = src["sections"]
        if not sections:
            notes.append("解析不出任何段：%s" % src["path"])
            continue
        section, fallback = resolve_section(arch, set(sections))
        if section is None:
            notes.append("%s 里没有 %s 的家族段（试过 %s）"
                         % (os.path.basename(src["path"]), arch,
                            "/".join(family_chain(arch)) or "-"))
            continue
        if fallback:
            notes.append("%s 无 %s 原生段 → 回退家族段 %s（不是 gfx938 原生定义）"
                         % (os.path.basename(src["path"]), arch, section))
        metrics, used = expand_section(section, sections)
        for met in metrics:
            met = dict(met)
            met["source_file"] = src["path"]
            met["section"] = "%s@%s" % (met.get("section") or section,
                                        os.path.basename(src["path"]))
            met["family_fallback"] = fallback
            counters.append(met)
    # 同名去重：基础定义优先于派生（同一个名字不该出现两次）
    uniq, order = {}, {"basic": 0, "derived": 1}
    for c in counters:
        key = c["name"]
        if key not in uniq or order.get(c["kind"], 9) < order.get(uniq[key]["kind"], 9):
            uniq[key] = c
    return sorted(uniq.values(), key=lambda c: (c["name"], c["kind"])), notes


# --------------------------------------------------------------------------- #
# 真机枚举 / 核对
# --------------------------------------------------------------------------- #
def live_counters(kind):
    """跑 `rocprof --list-basic/--list-derived`，解析出本卡计数器名。"""
    exe = which(ROCPROF_CANDIDATES)
    if not exe:
        return {"available": False, "error": "rocprof 不在 PATH 也不在 /opt/dtk/rocprofiler/bin",
                "names": [], "unique": [], "cmd": None}
    cmd = [exe] + list(LIVE_CMDS[kind])
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "error": "%s: %s" % (type(exc).__name__, exc),
                "names": [], "unique": [], "cmd": " ".join(cmd)}
    names = []
    for line in (r.stdout or "").splitlines():
        m = re.match(r"\s*gpu-agent\d+\s*:\s*(\S+)\s*:", line)
        if m:
            names.append(m.group(1))
    # 去掉实例后缀。**实测有两种形态**（2026-12-03）：
    #   `TCC_MISS[0-31]`（范围，最常见：2200+2088 条）与 `SQ_..._VALU[3]`（单值）。
    # 只去掉 `[\\d+]` 会把 `[0-31]` 留下 → `TCC_MISS[0-31]` 与 XML 的 `TCC_MISS`
    # 对不上，`--verify` 会把这 13 条**误报成「本卡没有」**（假阴性）。
    base = [re.sub(r"\[[\d\-]+\]$", "", n) for n in names]
    return {"available": bool(names), "error": None, "cmd": " ".join(cmd),
            "returncode": r.returncode, "names": names,
            "unique": sorted(set(base))}


def verify_against_live(counter_list):
    """逐条核对：XML 名字是否出现在本卡真机枚举里。返回核对摘要。"""
    live = live_counters("basic")
    live_derived = live_counters("derived")
    known = set(live["unique"]) | set(live_derived["unique"])
    if not known:
        return {"checked": False,
                "reason": "真机枚举不可用（%s）" % (live.get("error") or live_derived.get("error")),
                "live_basic": live, "live_derived": live_derived}
    hit = [c["name"] for c in counter_list if c["name"] in known]
    miss = [c["name"] for c in counter_list if c["name"] not in known]
    return {"checked": True, "matched": len(hit), "unmatched": len(miss),
            "matched_names": hit, "unmatched_names": miss,
            "live_basic": live, "live_derived": live_derived}


# --------------------------------------------------------------------------- #
# 输出
# --------------------------------------------------------------------------- #
def _label(c):
    kind = "基础" if c["kind"] == "basic" else "派生"
    extra = c.get("expr") or (("block=%s event=%s" % (c.get("block"), c.get("event")))
                              if c.get("block") else "")
    return "  %-34s %-4s %-46s %s" % (c["name"], kind, (extra or "-")[:46],
                                     os.path.basename(c["source_file"]))


def print_list(counters, arch, notes, verify=None, limit=None):
    print("PMC 计数器清单：arch=%s  共 %d 条（基础 %d / 派生 %d）"
          % (arch, len(counters),
             sum(1 for c in counters if c["kind"] == "basic"),
             sum(1 for c in counters if c["kind"] == "derived")))
    for n in notes:
        print("  ! %s" % n)
    if verify is not None:
        if verify.get("checked"):
            print("  与真机核对：命中 %d / 未命中 %d（%s）"
                  % (verify["matched"], verify["unmatched"], verify["live_basic"]["cmd"]))
        else:
            print("  与真机核对：跳过 —— %s" % verify.get("reason"))
    print("")
    print("  %-34s %-4s %-46s %s" % ("name", "kind", "expr/block", "source_file"))
    print("  " + "-" * 100)
    shown = counters[:limit] if limit else counters
    for c in shown:
        print(_label(c))
    if limit and len(counters) > limit:
        print("  ... 还有 %d 条（--limit 0 看全部）" % (len(counters) - limit))


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="本卡可用 PMC 计数器清单（从 rocprofiler XML 定义解析；"
                    "gfx938 无原生段时按家族回退并标记）")
    ap.add_argument("--list", action="store_true", help="列出计数器（默认动作）")
    ap.add_argument("--filter", default=None,
                    help="按关键字过滤（name/description/expr 子串，忽略大小写）")
    ap.add_argument("--json", action="store_true", help="机器可读输出")
    ap.add_argument("--arch", default=None,
                    help="gfx 架构（默认从 rocminfo 探测；探测不到退回 gfx9）")
    ap.add_argument("--source", default="xml", choices=("xml", "live", "both"),
                    help="xml=解析定义文件（默认，快）；live=真机枚举（~3 s）；both=两者")
    ap.add_argument("--verify", action="store_true",
                    help="XML 清单逐条与本卡真机枚举核对（需 rocprof）")
    ap.add_argument("--limit", type=int, default=0, help="只显示前 N 条（0=全部）")
    a = ap.parse_args(argv)

    arch, arch_src = (a.arch, "--arch") if a.arch else detect_arch()
    if not arch:
        arch, arch_src = "gfx9", "fallback（探测失败：%s）" % arch_src

    payload = {"arch": arch, "arch_source": arch_src, "source": a.source,
               "counters": [], "notes": [], "verify": None, "live": {}}

    if a.source in ("xml", "both"):
        defs = load_definitions()
        counters, notes = collect(arch, defs)
        payload["counters"] = counters
        payload["notes"].extend(notes)
        payload["definitions"] = [{"path": d["path"], "kind": d["kind"],
                                   "exists": d["exists"], "n_sections": len(d["sections"]),
                                   "error": d["error"]} for d in defs]
    if a.source in ("live", "both"):
        payload["live"] = {k: live_counters(k) for k in ("basic", "derived")}
        if a.source == "live":
            payload["counters"] = [
                {"name": n, "kind": "basic", "expr": None, "block": None,
                 "description": None, "source_file": payload["live"]["basic"]["cmd"],
                 "section": "live", "family_fallback": False}
                for n in payload["live"]["basic"]["unique"]]

    if a.verify:
        payload["verify"] = verify_against_live(payload["counters"])

    counters = payload["counters"]
    if a.filter:
        kw = a.filter.lower()
        counters = [c for c in counters
                    if kw in (c["name"] or "").lower()
                    or kw in (c.get("description") or "").lower()
                    or kw in (c.get("expr") or "").lower()]
        payload["counters"] = counters

    if a.json:
        # live 的 names 列表可能有 1600+ 条，JSON 里只留 unique + 计数，避免爆屏
        if payload.get("live"):
            payload["live"] = {
                k: {kk: vv for kk, vv in v.items() if kk not in ("names",)}
                for k, v in payload["live"].items()}
        if payload.get("verify"):
            v = payload["verify"]
            payload["verify"] = {k: vv for kk, vv in v.items()
                                 if kk not in ("matched_names", "unmatched_names",
                                               "live_basic", "live_derived")}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if counters else 3

    if not counters:
        print("没有解析出任何计数器（arch=%s）：检查 %s"
              % (arch, ", ".join(p for p, _, _ in XML_FILES)), file=sys.stderr)
        return 3
    print_list(counters, arch, payload["notes"], payload.get("verify"), a.limit)
    if a.verify and payload["verify"].get("checked"):
        print("")
        print("结论：XML 家族段 %d 条里 %d 条在本卡真机枚举中命中 —— "
              "未命中的是**定义文件里有但本卡没有**，写采集配置时别用。"
              % (len(payload["verify"].get("matched_names", []))
                 + payload["verify"].get("unmatched", 0),
                 payload["verify"].get("matched", 0)))
        return 0
    if a.verify and not payload["verify"].get("checked"):
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
