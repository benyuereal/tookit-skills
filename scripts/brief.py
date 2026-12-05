#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""brief —— 一张卡的 `knowledge/brief.md`：**沉淀，不是每次生成。**

## 为什么要有它（2026-12-03 真臂实测）

wave3（budget 900s）的时间线：`04:59 起步 → 09:53 第一次 run（10 分钟）→ 13:55 预算耗尽`。
**67% 的时间在读文件**，必读合计 1410 行（CLAUDE.md 167 / task.md 98 / auto-iteration 235 /
impl.py 195 / kernels.py 215 / _common.py 315 / bench/ab.py 236 / candidates.yaml 124 /
roofline.json 178 / contract+best_known 100）。

读的量不降，就永远只够跑一轮。但**不能靠每轮现生成一份摘要** —— 那又是一次生成，
会漂、会漏、会把上一轮的结论丢掉。业主的裁定是：

> 「可以先写好一个 brief.md。另外**怎么从我们的工作中沉淀**一下 brief.md，**不能每次都生成吧**」

所以 `brief.md` 是**长期积累、逐轮精炼**的资产，与 `knowledge/best_known.json` 同类：

* **人工区**（这张卡是什么 / 怎么改）—— 人写，脚本一个字都不动；
* **auto 区**（summary / tried / rounds）—— 脚本从**已有数据**机械汇总，同状态两次逐字节相同。

`knowledge/best_known.json` 已验证这条路可行（`scripts/tools/distill_knowledge.py` 从账本
**可复现地**蒸馏，人工核定字段原样保留）。本脚本是同一思路的第二份：蒸馏的是
「这张卡该怎么看」，不是「最好多少 ms」。

## 分区约定（唯一契约）

```markdown
<!-- auto:begin summary -->   ... 机器可改 ...
<!-- auto:end summary -->
## 这张卡是什么（**人工维护**）   ... 人写，机器不碰 ...
<!-- auto:begin reusable -->   ... 机器可改（上一轮成果 + 怎么用 + must_beat）...
<!-- auto:end reusable -->
<!-- auto:begin tried -->     ... 机器可改 ...
<!-- auto:end tried -->
<!-- auto:begin rounds -->    ... 机器可改 ...
<!-- auto:end rounds -->
## 怎么改（**人工维护**）     ... 人写，机器不碰 ...
```

**区间外一个字都不许动**：本脚本只替换 `begin`/`end` 之间那几行；渲染前后对人工区
取 sha256，不一致就**拒绝写入**（那是 bug，不是数据问题）。四对标记必须各出现一次
且成对 —— 缺了直接报错退出，**不猜、不重建**（重建等于把人的修改冲掉）。

**向后兼容**：老 brief.md 只有三对标记（没有 `reusable`）时，`--update` 会自动
**插入**一段空的 reusable（`insert_missing_sections`），其余一个字不动；这样
「加一个 auto 区」不需要人工改所有历史简报。

## 数据源（全部只读，不跑 bench、不连 GPU）

| 数据源 | 用来填 |
|---|---|
| `knowledge/best_known.json` | summary 的「已知最强」 |
| `runs/loop/*.jsonl` | summary 的「账本/轮次/最近一次/本账本最速」、rounds |
| `knowledge/strategy_memory.json` | tried（ineffective / failed） |
| `roofline.json` | summary 的瓶颈与地板 |
| `candidates.yaml` | summary 的候选数 / 默认 base / 口径；reusable 的「候选 id ↔ 变体」映射 |
| `_common.py::VARIANTS` | summary 的变体清单；reusable 的「实现是否存在」判定 |
| `variants/*.json` | reusable 的「上一轮成果」表（tag / ms / impl_path / entry）|
| `tasks/<task>/definition.json::must_beat` | reusable 的「起点不是终点」阈值（需 `--tasks-root` 指向题面根；见「用法」）|

每条结论都带**证据指针**（`文件:行号` 或 `runs/loop/xxx.jsonl:N`），否则就是无据的话。

## 幂等

同状态跑两次 → 输出逐字节相同：不取 `now()`、所有集合排序、轮次去重规则与
`engine/loop.py::round_stats` **完全一致**（`(card, shape, direction, tag)` 首次出现算一轮）。
不一致的话 brief 说「9 轮」而 `status` 说「10 轮」—— 两个数打架比没有数更糟。

## 用法

    python3 -I scripts/brief.py --card op-moe-layer-l1            # 没有就建（人工区写骨架），有就只刷 auto
    python3 -I scripts/brief.py --card op-moe-layer-l1 --update   # 只刷 auto；文件不存在则报错（不新建）
    python3 -I scripts/brief.py --card <卡> --dry-run             # 只打印，不落盘
    python3 -I scripts/brief.py --card <卡> --json                # 机器可读摘要

    # `must_beat`（harness 硬阈值）在**另一个仓库**的题面里，自动搜索链到不了：
    python3 -I scripts/brief.py --card <卡> --update \
        --tasks-root /workspace/toolkit-opbench/tasks

`--tasks-root` 可重复（多个题面根），也可给 `<仓库>` 或 `<仓库>/tasks`（自动补一级），
还可直接指到某一道题（`.../tasks/<task>`）。**显式给的优先于自动搜索链**；
多道题都写 `must_beat` 时按「卡名互含 → 卡自己的证据 → mtime」排序取第一，
并把选中哪道、依据是什么打到 stderr（阈值是硬判据，选错比不选糟）。
与卡**无关**的题一律不采纳（`runs/persist` 里的 attempt 路径不能证明卡属于那道题）。
读不到时保持原行为：从 best_known 推算并显式标注「非任务硬阈值」，同时列出
扫过的搜索链（便于排查）。

`engine/persist.py` 每轮写回后调的就是 `--update`：**只刷 auto，永不新建**。
新建只发生在人第一次为这张卡立简报时 —— 这是「沉淀 > 生成」的字面含义。

## 退出码

0 = 已是最新（或已写入）；2 = 参数/数据/标记错误；3 = 渲染结果超过 80 行
（拒绝写入，先删重复表述 —— 超过 80 行就没人读，也就失去了意义）。
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SKILLS_REL = Path("Plugins") / "ops" / "skills"

#: 工具单一真源（`Plugins/ops/tools/registry.py`，2026-12-06 P0-B）。
#: 简报里的「工具读数行」不再手写工具名 —— 读数→工具的映射只在这份 registry 里。
_REGISTRY = None


def _tool_registry():
    """按路径加载工具注册表（缺了返回 None：简报宁可不露工具名，也不编）。"""
    global _REGISTRY
    if _REGISTRY is not None:
        return _REGISTRY
    try:
        import importlib.util
        p = REPO / "Plugins" / "ops" / "tools" / "registry.py"
        if not p.is_file():
            return None
        spec = importlib.util.spec_from_file_location("_ops_tool_registry_brief", str(p))
        m = importlib.util.module_from_spec(spec)
        sys.modules["_ops_tool_registry_brief"] = m
        spec.loader.exec_module(m)
        _REGISTRY = m
        return m
    except (OSError, ImportError, SyntaxError, AttributeError):
        return None


def _registry_reading_line() -> str:
    """「读数 → 工具 id」一行（数据来自 registry.brief_readings，单一来源）。

    为什么需要：简报把 PMC / ISA / trace / 推导的**原始读数**摆出来，但 agent 看到
    「PMC 读数」不知道对应哪个 MCP 工具。工具名以前只散在各段注释里；registry 化后
    在读数块末尾统一露出，且与 MCP 注册/`toolbox --show` 同源，不会三处对不上。
    """
    reg = _tool_registry()
    readings = getattr(reg, "brief_readings", lambda: ())() if reg is not None else ()
    if not readings:
        return ""
    by_tool = {}
    for tid, label in readings:
        by_tool.setdefault(str(tid), []).append(str(label))
    return " · ".join("%s ← `%s`" % ("/".join(labels), tid)
                      for tid, labels in by_tool.items())

#: 硬上限。超过就没人读 —— 与 SKILL.md 的 240 行护栏同性质，只是更紧。
LINE_LIMIT = 80
#: 给**人工区**预留的余量：auto 区渲染完如果总行数超过 `LINE_LIMIT - MANUAL_HEADROOM`，
#: `--update` 报 warning（仍写盘）。不引这条的话，auto 区会把上限吃满 ——
#: 人想补一句话就顶到 81 行、update 直接失败（本脚本第一版正是这样）。
MANUAL_HEADROOM = 6
#: rounds / tried 的展示条数上限：简报是「一屏」，不是账本全文。
MAX_ROUNDS = 3
MAX_TRIED = 6
#: reusable 表最多列几个变体（一段一屏；不是变体清单，清单在 summary）
MAX_REUSABLE = 3

#: PMC 快照的过期判据（2026-12-05 业主反例：算子改了，PMC 数据还印在简报里）
#:
#: 简报的人工段会把「真实驻留 2 CTA/CU、等 LDS 4.63 周期」这类 PMC 读数**抄进正文**。
#: 一旦 `kernels/` 下的实现换了 tile 或 LDS 布局，这些数字就作废，但抄写文本不会自己变
#: —— agent 读到的是旧结论，还当现状用。
#:
#: 台账那条链（`ctx.tool_evidence_fresh` + `profiled_source_sha256`）管不到这里：
#: 它判的是「上一轮记的证据还能不能复用」，简报是**另一条投递通道**。
#: 所以在这一层再判一次，判据刻意用**文件 mtime 对比记录时刻**，不重算 sha ——
#: PMC 记录的指纹口径（driver + impl.py + kernels.py 合并）与单文件 hash 本来就不是
#: 一回事，2026-12-05 我自己按单文件比过一次，比错了。
PMC_SNAPSHOT_DIR = "runs/pmc"
PMC_SOURCE_GLOBS = ("kernels/*.hip", "kernels/*.cpp", "kernels/*.cu", "kernels/*.cc",
                    "kernels/*.c", "kernels/*.h", "kernels/*.hpp",
                    "baselines/impl*.py", "baselines/kernels*.py",
                    "scripts/pmc_kernel_driver.py")

_PERF_EV = None


def _perf_ev():
    """加载 `Plugins/ops/engine/perf_evidence.py`（证据新鲜度 + ISA 直方图）。

    简报和门禁**必须共用同一套判据**，否则会出现「简报说新鲜、门禁说过期」这种
    两个数打架的情况 —— 那比没有数更糟。
    """
    global _PERF_EV
    if _PERF_EV is not None:
        return _PERF_EV
    try:
        import importlib.util as _u
        path = REPO / "Plugins" / "ops" / "engine" / "perf_evidence.py"
        if not path.is_file():
            return None
        spec = _u.spec_from_file_location("_ops_perf_evidence_brief", str(path))
        m = _u.module_from_spec(spec)
        spec.loader.exec_module(m)
        _PERF_EV = m
        return m
    except Exception:                       # noqa: BLE001
        return None


_PERF_TARGETS = None


def _perf_targets():
    """加载 `Plugins/ops/engine/perf_targets.py`（roofline 口径唯一入口）。

    简报**不许自己再除** achieved/achievable：那正是 89.67→102.49→54.73
    三个数打架的来源（ADR-001）。读数统一从 `roofline_view()` 拿。
    """
    global _PERF_TARGETS
    if _PERF_TARGETS is not None:
        return _PERF_TARGETS
    try:
        import importlib.util as _u
        path = REPO / "Plugins" / "ops" / "engine" / "perf_targets.py"
        if not path.is_file():
            return None
        spec = _u.spec_from_file_location("_ops_perf_targets_brief", str(path))
        m = _u.module_from_spec(spec)
        spec.loader.exec_module(m)
        _PERF_TARGETS = m
        return m
    except Exception:                       # noqa: BLE001
        return None


def _roofline_view(card: Path):
    """`perf_targets.roofline_view(card)` 的只读包装（缺模块/异常 → None，不编）。"""
    pt = _perf_targets()
    if pt is None:
        return None
    try:
        return pt.roofline_view(card)
    except Exception:                       # noqa: BLE001
        return None


def _view_json(v) -> dict:
    """`--json` 用的紧凑口径快照（机器可核；不含 rejected/warnings 全文）。"""
    if not isinstance(v, dict):
        return {}
    den = v.get("denominator") or {}
    ceil = v.get("ceiling") or {}

    def _r4(x):
        return round(float(x), 4) if isinstance(x, (int, float)) and not isinstance(x, bool) else x

    return {
        "achieved_tf": _r4(v.get("achieved_tf")),
        "achievable_tf": _r4(v.get("achievable_tf")),
        "ceiling_tf": _r4(v.get("ceiling_tf")),
        "util": _r4(v.get("util")), "gap": _r4(v.get("gap")),
        "binding": v.get("binding"), "status": v.get("status"),
        "consistent": v.get("consistent"),
        "achieved_source": (v.get("achieved") or {}).get("source"),
        "denominator": {k: den.get(k) for k in
                        ("source", "path", "quality", "policy_rank")},
        "ceiling_source": ceil.get("source"),
        "unknown": list(v.get("unknown") or []),
        "warnings": list(v.get("warnings") or []),
    }


def _latest_isa(card: Path):
    d = card / "runs" / "isa"
    if not d.is_dir():
        return None
    fs = [p for p in d.glob("*.ISA") if p.is_file()]
    if not fs:
        return None
    try:
        return max(fs, key=lambda p: p.stat().st_mtime)
    except OSError:
        return None


SECTIONS = ("summary", "reusable", "tried", "rounds")
BEGIN = "<!-- auto:begin %s -->"
END = "<!-- auto:end %s -->"

#: 首次创建时写进人工区的骨架。**故意留空位让人填** —— 脚本不替人下结论。
TEMPLATE = """# {card} 工作简报

<!-- auto:begin summary -->
<!-- auto:end summary -->

## 这张卡是什么（**人工维护**）

（一句话：算什么、输入输出、形状档位。）
（瓶颈在哪、量级多少 —— 要能指到 `roofline.json:行` 或 `task.md:行`。）
（起点是哪个实现、多少 ms —— 别让人从零建基线。）

<!-- auto:begin reusable -->
<!-- auto:end reusable -->

<!-- auto:begin tried -->
<!-- auto:end tried -->

<!-- auto:begin rounds -->
<!-- auto:end rounds -->

## 怎么改（**人工维护**）

（一屏能读完的行动规则：先改哪里、什么已经死了、验收口径。）
（每条都带证据指针；没证据的写「待测」，别写成结论。）
"""


# ════════════════════════════════════════════════════════ 读（全部只读）


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _load_json(path: Path):
    if not path.is_file():
        return None
    try:
        return json.loads(_read_text(path))
    except ValueError:
        return None




def _load_yaml(path):
    """读 YAML（没有 PyYAML 时退回极简解析）。失败返回 None。"""
    try:
        import yaml
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f)
    except Exception:                                 # noqa: BLE001
        pass
    try:
        # 极简：处理 `candidates:` 段里的 `- id:` 与同条目的 `variant:`。
        # `variant` 必须一起扫 —— `loop.py run` 要的是候选 id，brief 反查
        # 「变体 → 候选 id」全靠这个字段；只扫 id 的话，id≠variant 的候选
        # 会被误判成「队列里没有」（假阴性，正好是真臂踩的那个坑）。
        out = {"candidates": []}
        cur = None
        with open(path, encoding="utf-8") as f:
            for line in f:
                st = line.strip()
                if st.startswith("- id:"):
                    cur = {"id": st.split(":", 1)[1].strip().strip(chr(34) + chr(39))}
                    out["candidates"].append(cur)
                elif st.startswith("variant:") and cur is not None:
                    cur["variant"] = st.split(":", 1)[1].strip().strip(
                        chr(34) + chr(39))
                elif st.startswith("refuted:"):
                    cur = None          # refuted 段的条目不是候选
        return out
    except OSError:
        return None


def _lines(path: Path):
    return _read_text(path).splitlines() if path.is_file() else []


def _line_of(lines, needle: str):
    """第一个包含 needle 的 1-based 行号（找不到 None）—— 证据指针用。"""
    for i, s in enumerate(lines, 1):
        if needle in s:
            return i
    return None


def _read_records(card: Path):
    """读 `runs/loop/*.jsonl` → [(rec, 文件名, 行号)]，坏行跳过不炸。"""
    out = []
    d = card / "runs" / "loop"
    if not d.is_dir():
        return out
    for p in sorted(d.glob("*.jsonl")):
        for i, raw in enumerate(_lines(p), 1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
            except ValueError:
                continue
            if isinstance(rec, dict):
                out.append((rec, p.name, i))
    return out


def _rounds(records):
    """与 `engine/loop.py::round_stats` **同一规则**：同 key 首次出现算一轮。

    TODO（2026-12-04，已知问题，**故意不改**）：去重键里的 `shape` 是**原始值**
    `json.dumps(rec.get("shape") or {})`，不是归一后的档位名。所以**混合格式**
    的卡（旧记录 dict + 新记录 str，实测 `op-moe-layer-l1-opt-nofeed`
    10 dict + 43 str）里同一档位会产生两个键 → 轮次多算 1（26 → 27）。

    **为什么不能单边修**：`engine/loop.py::round_stats`（2289-2309）用的是
    同款原始键，brief 与 `status` 目前**两边一致**（都多算）；只改 brief
    就会出现「简报 26 轮 / status 27 轮」，违反本文件开头「与 round_stats
    完全一致」的契约。要修必须两处同时改成 `_rec_shape_name` 归一——
    `loop.py` 现在被另一个 agent 占用（A2/A3 promote 硬门），故这里**只记录、
    不半修**（半修比不修更糟，见 §「失败必须显式」）。
    """
    seen, rounds, reruns = {}, [], []
    for item in records:
        rec = item[0]
        key = (rec.get("card"), json.dumps(rec.get("shape") or {}, sort_keys=True),
               rec.get("direction"), rec.get("tag"))
        if key in seen:
            reruns.append(item)
        else:
            seen[key] = item
            rounds.append(item)
    return rounds, reruns


def _variants(card: Path):
    """`_common.py::VARIANTS` 的字面量（AST 读，不 import —— 那会拖起 torch）。"""
    p = card / "_common.py"
    if not p.is_file():
        return []
    try:
        tree = ast.parse(_read_text(p))
    except SyntaxError:
        return []
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            tgt = node.targets[0]
            if isinstance(tgt, ast.Name) and tgt.id == "VARIANTS":
                try:
                    val = ast.literal_eval(node.value)
                except ValueError:
                    return []
                if isinstance(val, (tuple, list)):
                    return [str(x) for x in val]
    return []


def _parse_yaml(path: Path):
    """优先 PyYAML；没有就返回 None（由调用方退回行扫描）。"""
    if not path.is_file():
        return None
    try:
        import yaml
        return yaml.safe_load(_read_text(path)) or {}
    except Exception:                                   # noqa: BLE001
        return None


def _candidates(card: Path):
    """候选队列三元组：(候选数, 默认 base, 口径)。YAML 不可用时退回行扫描。"""
    p = card / "candidates.yaml"
    doc = _parse_yaml(p)
    if isinstance(doc, dict):
        cands = doc.get("candidates") or []
        defaults = doc.get("defaults") or {}
        args = defaults.get("bench_args") or []
        mode = None
        for i, a in enumerate(args):
            if str(a) == "--measure-mode" and i + 1 < len(args):
                mode = str(args[i + 1])
        return (len([c for c in cands if isinstance(c, dict)]),
                defaults.get("base"), mode)
    text = "\n".join(_lines(p))
    n = len(re.findall(r"(?m)^-\s+id:\s*", text))
    m = re.search(r"(?m)^\s{2}base:\s*(\S+)", text)
    m2 = re.search(r"--measure-mode\s*\n\s*-\s*([\w]+)", text)
    return n, (m.group(1) if m else None), (m2.group(1) if m2 else None)


def _strategy_entries(card: Path):
    """strategy_memory 的 ineffective/failed 条目 + 各自行号（证据指针）。"""
    p = card / "knowledge" / "strategy_memory.json"
    doc = _load_json(p)
    lines = _lines(p)
    out = []
    if not isinstance(doc, dict):
        return out
    for e in doc.get("entries") or []:
        if not isinstance(e, dict):
            continue
        if str(e.get("verdict")) not in ("ineffective", "failed"):
            continue
        mid = str(e.get("method_id") or "?")
        out.append({
            "method_id": mid,
            "verdict": e.get("verdict"),
            "evidence": str(e.get("evidence") or "").replace("|", "｜"),
            "line": _line_of(lines, '"%s"' % mid),
        })
    return out


def _fastest_accepted(records, only=None):
    """本账本最快的一条**真接受**记录 → (rec, 文件名, 行号) 或 None。

    `ACCEPTED_VS_TASK_BASELINE` 必须排除：它只赢了题目基线、没赢当前最强
    （`engine/decisions.py` 是这条判断的唯一实现，这里按同一字符串判，
    因为 brief 不 import engine —— 那会拖起整套引擎依赖）。
    """
    best = None
    for item in records or []:
        rec = item[0]
        if only is not None and str(rec.get("tag")) not in only:
            continue
        d = str(rec.get("decision") or "")
        if not d.startswith("ACCEPTED") or d == "ACCEPTED_VS_TASK_BASELINE":
            continue
        ms = rec.get("cand_ms")
        if isinstance(ms, bool) or not isinstance(ms, (int, float)):
            continue
        if best is None or float(ms) < float(best[0]["cand_ms"]):
            best = item
    return best


def _candidate_ids_by_variant(card: Path):
    """`candidates.yaml` → `{变体名: 候选 id}`（以及 `{id: id}` 兜底映射）。

    **为什么需要**：`loop.py run <X>` 里的 `X` 是**候选 id**，不是变体名。
    核实位置 `engine/loop.py:4716`：

        declared = {c.get("id"): c for c in cands["candidates"] ...}
        ...
        elif tag not in declared:
            print("拒绝跑 %s：不在 candidates.yaml 的队列里 …")

    `tag`（即命令行参数）只拿 `id` 去比对。而 `variants/*.json` 里的 `tag` 是
    **变体名**（`impl-d`、`ref-heavy`）—— 两者不是一回事：本卡就有 5 条
    lightop 候选的 `id != variant`（如 `baseline-ref` vs `ref-heavy`），
    直接拿变体名去 run 会被拒（真臂实测的 4 连败）。

    反查规则与 `loop.py::_cid_of` 同向：先按 `variant == 变体名`，再按
    `id == 变体名`（有些卡两者同名）。同一个变体被多个候选指向时取**文件顺序
    第一个**（与 `loop.py` 的 vmap 后写覆盖不同，但这里只影响"推荐哪一条"，
    两条都能跑；顺序稳定才能保证 brief 幂等）。
    """
    by_variant, by_id = {}, {}
    try:
        doc = _load_yaml(card / "candidates.yaml") or {}
    except Exception:                                 # noqa: BLE001
        doc = {}
    for c in (doc.get("candidates") or []):
        if not isinstance(c, dict):
            continue
        cid = str(c.get("id") or "").strip()
        if not cid:
            continue
        by_id.setdefault(cid, cid)
        v = str(c.get("variant") or "").strip()
        if v:
            by_variant.setdefault(v, cid)
    return by_variant, by_id


def read_persisted_variants(card: Path) -> list:
    """`variants/*.json` → 已持久化的冠军变体（persist 写的，不是人手抄的）。

    每条：`{tag, ms, impl_path, entry, candidate_id, state, registered, ts}`。

    `state` **三态**（决定 brief 里给不给可复制命令）：

    * `"runnable"`     —— `tag` 在 `_common.py::VARIANTS` **且** `candidates.yaml`
                          里有 `variant == tag`（或 `id == tag`）的候选。
                          两个条件缺一不可：`loop.py run` 只看候选 id
                          （`engine/loop.py:4716`），变体注册了但队列没登记照样被拒。
    * `"no_candidate"` —— 实现能跑（在 VARIANTS），但队列里没有对应候选
                          → `run` 必被拒，**不能给命令**，要提示先补候选。
    * `"no_variant"`   —— `tag` 根本不在 VARIANTS → `run` 前先要写实现并注册。

    `registered` **保留**（早先的调用方/读者依赖它），由 `state` 推出：
    `registered = (state == "runnable")`。注意它比旧语义（`tag in VARIANTS`）
    **更严** —— 旧值把「注册了但不在队列」也算 registered，那正是命令必败的
    来源（2026-12-03 A4 的半修）。
    """
    d = card / "variants"
    if not d.is_dir():
        return []
    registered = set(_variants(card))
    by_variant, by_id = _candidate_ids_by_variant(card)
    out = []
    for p in sorted(d.glob("*.json")):
        doc = _load_json(p)
        if not isinstance(doc, dict):
            continue
        tag = str(doc.get("tag") or p.stem)
        ms = doc.get("ms")
        candidate_id = by_variant.get(tag) or by_id.get(tag) or None
        if tag not in registered:
            state = "no_variant"
        elif candidate_id is None:
            state = "no_candidate"
        else:
            state = "runnable"
        out.append({
            "tag": tag,
            "ms": float(ms) if isinstance(ms, (int, float))
            and not isinstance(ms, bool) else None,
            "impl_path": str(doc.get("impl_path") or ""),
            "entry": str(doc.get("entry") or ""),
            "candidate_id": candidate_id,
            "state": state,
            "registered": state == "runnable",
            "ts": str(doc.get("ts") or ""),
        })
    # 最快的排前面；ms 缺失的排最后（稳定排序，保证幂等）
    out.sort(key=lambda e: (e["ms"] is None, e["ms"] if e["ms"] is not None else 0.0,
                            e["tag"]))
    return out


def _norm_tasks_roots(extra_roots) -> list:
    """`--tasks-root` 归一：接受 `<仓库>/tasks` 也接受 `<仓库>`（自动补一层 `tasks`）。

    为什么容错：用户/文档里两种写法都会出现（`--tasks-root /workspace/toolkit-opbench`
    与 `.../toolkit-opbench/tasks`）。少写一级就静默读不到 —— 那是最难查的一类失败，
    所以这里主动补；**补出来的目录不存在就原样保留**（由调用方报"没找到"）。
    """
    out = []
    for raw in (extra_roots or []):
        if raw is None or str(raw).strip() == "":
            continue
        p = Path(str(raw)).expanduser()
        try:
            p = p.resolve()
        except OSError:
            pass
        # `<X>/tasks` 存在 → 它本身就是任务根；否则若 `<X>/tasks` 下有内容也认；
        # 再否则把 `<X>` 当任务根（用户直接给了含 tasks/* 的父目录）
        if p.name == "tasks":
            out.append(p)
        elif (p / "tasks").is_dir():
            out.append(p / "tasks")
        else:
            out.append(p)
    return out


def _task_dirs_auto(card: Path) -> list:
    """**自动**搜索链（原 `_task_dirs`，一字未改）：卡根 → cwd → tasks/* → 祖先 tasks/*。

    与 `engine/nextstep.py::task_definition_dir` 同一优先级（brief 是给人看的，
    但不能和引擎指向**不同的题面** —— 那又是一处「说的和跑的不是同一份」）。
    """
    seen, dirs = set(), []

    def _add(p: Path):
        try:
            rp = p.resolve()
        except OSError:
            return
        if rp in seen:
            return
        seen.add(rp)
        dirs.append(rp)

    _add(card)
    try:
        _add(Path.cwd())
    except OSError:
        pass
    for root in [Path.cwd()] + list(card.resolve().parents[:4]):
        t = root / "tasks"
        try:
            subs = sorted(t.iterdir())
        except OSError:
            continue
        for sub in subs:
            try:
                if sub.is_dir() and any((sub / f).is_file()
                                        for f in ("definition.json", "workload.jsonl")):
                    _add(sub)
            except OSError:
                continue
    return dirs


def _task_dirs(card: Path, extra_roots=None) -> list:
    """候选题面目录：**`--tasks-root` 显式给的优先**，再退自动搜索链。

    ## 为什么要 extra_roots 排最前

    `must_beat` 在 `toolkit-opbench/tasks/<task>/definition.json` —— 那是**另一个
    仓库**，完全不在自动搜索链上（`<卡>/tasks/*`、`<cwd>/tasks/*`、卡祖先 `tasks/*`）。
    自动链读不到时只能从 best_known 推算，而推算值≠ harness 硬判据。
    显式传 `--tasks-root` 时它比任何自动猜测都可信，所以**顺序反转**：先 extra。
    """
    extra = _norm_tasks_roots(extra_roots)
    if not extra:
        return _task_dirs_auto(card)          # 不传 → 逐字节等价旧行为

    seen, dirs = set(), []

    def _add(p: Path):
        try:
            rp = p.resolve()
        except OSError:
            return
        if rp in seen:
            return
        seen.add(rp)
        dirs.append(rp)

    # ① 显式根里的 tasks/*（带 definition.json 的才认；`workload.jsonl` 单独不算，
    #    理由同 nextstep._task_dirs_under：只给 workload 建的卡必然崩在 definition 上）。
    #    多道题都带 must_beat 时不能按字典序瞎挑 —— 排序见 `_pick_task_dir_with_extra`。
    ordered, _info = _extra_task_dirs(card, extra_roots)
    for sub in ordered:
        _add(sub)
    # ② 再走自动链（保持老的兜底能力；不传 extra 时根本到不了这里）
    for d in _task_dirs_auto(card):
        _add(d)
    return dirs


#: 卡自己账本/写回证据里的「这次真跑的是哪道题」：
#: `/tmp/opbench-run/arm-C/moe-layer-l1-opt-nofeed/attempt-1`。
_ATTEMPT_TASK_RE = re.compile(r"[\\/]arm-[A-Za-z0-9]+[\\/]([A-Za-z0-9._-]+)"
                              r"[\\/]attempt-\d+")


def _norm_task_name(name) -> str:
    """题名归一：小写、`_`→`-`、去掉 `op-` 前缀（与 nextstep 同一口径）。"""
    s = str(name or "").strip().lower().replace("_", "-")
    return s[3:] if s.startswith("op-") else s


def _name_hits(name_a, name_b) -> bool:
    """两个题名是否**互含**（容忍 `op-` 前缀 / 档位后缀差异）。"""
    a, b = _norm_task_name(name_a), _norm_task_name(name_b)
    return bool(a and b and (a in b or b in a))


def _task_hint_from_card(card: Path):
    """从卡**自己的证据**读「最近真跑的是哪道题」→ (task, 依据) 或 (None, None)。

    只读，不跑任何东西。优先级：
      ① `runs/persist/*.json::attempt`（最新 mtime）—— persist 只在「一轮真跑
         写回」时产生，比账本更接近"当前这道题"；
      ② `runs/loop/*.jsonl` 里**最后一条**含 `/arm-X/<task>/attempt-N` 的记录。

    为什么不用"出现次数最多的题"：那会把历史调试轮当成当前题。
    """
    best = None
    pdir = card / "runs" / "persist"
    if pdir.is_dir():
        for f in sorted(pdir.glob("*.json")):
            try:
                text = f.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            m = _ATTEMPT_TASK_RE.search(text)
            if not m:
                continue
            try:
                mt = f.stat().st_mtime
            except OSError:
                mt = 0.0
            if best is None or mt > best[0]:
                best = (mt, m.group(1), "runs/persist/%s" % f.name)
    if best:
        return best[1], best[2]
    last = None
    ldir = card / "runs" / "loop"
    if ldir.is_dir():
        for f in sorted(ldir.glob("*.jsonl")):
            try:
                lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            for line in lines:
                for m in _ATTEMPT_TASK_RE.finditer(line):
                    last = (m.group(1), "runs/loop/%s" % f.name)
    return (last[0], last[1]) if last else (None, None)


def _mtime_of(d: Path) -> float:
    ts = []
    for f in ("definition.json", "workload.jsonl"):
        try:
            ts.append((d / f).stat().st_mtime)
        except OSError:
            pass
    return max(ts) if ts else 0.0


def _task_names(d: Path) -> list:
    """一道题的**所有**可比较名字：目录名 + `definition.json::id`。

    两者不总相同（`tasks/l5-asm-fmoe-a8` 的 id 是 `moe-asm-fmoe-l5`），
    只比目录名会漏判相关/不相关。
    """
    names = [d.name]
    doc = _load_json(d / "definition.json")
    if isinstance(doc, dict) and doc.get("id"):
        names.append(str(doc["id"]))
    return names


def _is_relevant(d: Path, card: Path) -> bool:
    """这道题是否**与这张卡相关**（不相关就不许采纳它的 must_beat）。

    ## 判据只有名字（**hint 不算**，2026-12-03 实测）

    `runs/persist/readback_*.json` 的 `attempt` 只能证明「某个臂在某道题里
    跑过这张卡的副本」，**不证明这张卡属于那道题**：仓库里 `op-gemm-fp8` /
    `op-fused-add-rmsnorm` 的 readback 都指向 `moe-layer-l1-opt-*`（历史测试
    残留）。若拿它当相关性判据，这两张无关卡会采纳 moe 的 0.1824 阈值 ——
    错误阈值比没有阈值更糟。

    所以：只有**题名与卡名互含**才算相关；hint 只在「已经相关的多道题」里
    做排序（`_pick_task_dir_with_extra`）。
    """
    return any(_name_hits(n, card.name) for n in _task_names(d))


def _pick_task_dir_with_extra(dirs, card: Path, allow_single=False):
    """多道候选题面里选一道 → (有序列表, 选择信息 dict)。排序即选择。

    第一项就是 `read_must_beat` 会取的那个，所以顺序就是判据。

    ## 相关性门（2026-12-03 实测的错阈值风险）

    `--tasks-root` 可能指向一个**大盘子**（40 道题），其中与这张卡无关的题
    也写着 `must_beat`。若不判相关就按 mtime 挑，会把别人的阈值当成自己的
    硬判据 —— 错误阈值比没有阈值更糟（agent 会以错误目标收工/继续）。
    所以：不相关的题一律**不进候选池**；一池空 = 等价「读不到」。
    """
    cand = list(dirs)
    if not cand:
        return [], {"picked": None, "reason": None, "hint": None, "hint_src": None,
                    "with_must_beat": [], "n_candidates": 0, "n_relevant": 0,
                    "n_ignored": 0}
    hint, hint_src = _task_hint_from_card(card)
    # 用户只给了一道题的目录 = 显式指名，信任它（不要求名字对得上）
    if allow_single and len(cand) == 1:
        d = cand[0]
        doc = _load_json(d / "definition.json")
        mb = doc.get("must_beat") if isinstance(doc, dict) else None
        return [d], {"picked": str(d),
                     "reason": "--tasks-root 只给了这一道题（显式指名，不判相关性）",
                     "hint": hint, "hint_src": hint_src,
                     "with_must_beat": ([str(d)]
                                        if isinstance(mb, dict) and mb else []),
                     "n_candidates": 1, "n_relevant": 1, "n_ignored": 0}

    relevant = [d for d in cand if _is_relevant(d, card)]
    with_mb, without = [], []
    for d in relevant:
        doc = _load_json(d / "definition.json")
        mb = doc.get("must_beat") if isinstance(doc, dict) else None
        (with_mb if isinstance(mb, dict) and mb else without).append(d)

    info_common = {"hint": hint, "hint_src": hint_src,
                   "n_candidates": len(cand), "n_relevant": len(relevant),
                   "n_ignored": len(cand) - len(relevant),
                   "with_must_beat": [str(d) for d in sorted(with_mb)]}
    if not with_mb:
        return sorted(relevant), dict(info_common, picked=None, why=None)

    pool = sorted(with_mb)
    named = [d for d in pool if any(_name_hits(n, card.name) for n in _task_names(d))]
    if named:
        named.sort(key=lambda d: (-max(len(_norm_task_name(n)) for n in _task_names(d)),
                                  d.name))
        picked, why = named[0], "题名与卡名互含（取最具体）"
    else:
        hit = [d for d in pool
               if any(hint and _name_hits(n, hint) for n in _task_names(d))]
        hit.sort(key=lambda d: (-max(len(_norm_task_name(n)) for n in _task_names(d)),
                                d.name))
        if hit:
            picked, why = hit[0], "卡自己的证据指向 %s" % hint
        else:
            picked, why = max(pool, key=lambda d: (_mtime_of(d), d.name)), \
                "题面文件 mtime 最新（没有更强的依据）"
    # **不相关的题不进返回列表**（`read_must_beat` 是「第一个命中的胜」，
    # 把它们排在尾部等于仍然采纳 —— 实测漏过一次）。
    ordered = [picked] + [d for d in pool if d != picked] + \
        sorted(d for d in relevant if d not in pool)
    return ordered, dict(info_common, picked=str(picked), why=why)


def _extra_task_dirs(card: Path, extra_roots):
    """`--tasks-root` 的题面目录（已排好序）+ 选择信息 → (dirs, info)。

    `allow_single=True`：用户直接指到**某一道题**（`--tasks-root .../tasks/<task>`）
    时信任它 —— 那是显式指名，不必再要求名字与卡名互含。
    """
    cand, explicit_one = [], False
    for root in _norm_tasks_roots(extra_roots):
        if (root / "definition.json").is_file():
            cand.append(root)          # 用户直接指到某道题
            explicit_one = True
            continue
        try:
            subs = sorted(root.iterdir())
        except OSError:
            continue
        for sub in subs:
            try:
                if sub.is_dir() and (sub / "definition.json").is_file():
                    cand.append(sub)
            except OSError:
                continue
    return _pick_task_dir_with_extra(cand, card, allow_single=explicit_one)


def read_must_beat(card: Path, extra_roots=None):
    """`tasks/<task>/definition.json` 的 `must_beat` → (dict, 来源路径) 或 (None, None)。

    这是 harness 的**硬判据**（`toolkit-opbench/harness/launch.py::enforce_progress`：
    交付每个 shape 的 median_ms 必须严格小于阈值，否则 `status=no_progress`）。
    所以它必须来自题面，不能由 brief 编 —— 编的阈值会与判分不一致。

    `--tasks-root` 下可能有多道题都写 `must_beat`：选择规则见
    `_pick_task_dir_with_extra`（先卡自己的证据，再名字/mtime；排序即选择）。
    """
    for d in _task_dirs(card, extra_roots):
        p = d / "definition.json"
        doc = _load_json(p)
        if not isinstance(doc, dict):
            continue
        mb = doc.get("must_beat")
        if isinstance(mb, dict) and mb:
            return ({str(k): v for k, v in mb.items() if v is not None}, p)
    return None, None


def must_beat_miss(card: Path, extra_roots=None) -> dict:
    """读不到 `must_beat` 时的**排查信息**：扫了哪几条链、各自为什么没命中。

    为什么单独一个函数：`read_must_beat` 的返回签名 `(dict|None, Path|None)` 被
    persist/测试依赖，不能改；排查信息另走一路，由 `main` 打到 stderr。
    """
    dirs = _task_dirs(card, extra_roots)
    rows = []
    _pick = None
    if _norm_tasks_roots(extra_roots):
        _pick = _extra_task_dirs(card, extra_roots)[1]
        if _pick.get("n_ignored"):
            rows.append(("（--tasks-root 下 %d 道题）" % _pick["n_candidates"],
                         "%d 道与这张卡无关，已排除%s"
                         % (_pick["n_ignored"],
                            "；其中有 %d 道写了 must_beat，但不属于这张卡，"
                            "**不采纳**" % len(_pick["with_must_beat"])
                            if _pick["with_must_beat"] else "")))
    for d in dirs:
        p = d / "definition.json"
        if not p.is_file():
            rows.append((str(p), "无此文件"))
            continue
        doc = _load_json(p)
        if not isinstance(doc, dict):
            rows.append((str(p), "不是合法 JSON 对象"))
            continue
        mb = doc.get("must_beat")
        if not isinstance(mb, dict) or not mb:
            rows.append((str(p), "有 definition.json 但没写 must_beat"))
    return {"n_dirs": len(dirs), "n_extra_roots": len(_norm_tasks_roots(extra_roots)),
            "tried": rows,
            "extra_roots": [str(p) for p in _norm_tasks_roots(extra_roots)]}


def _src_label(src) -> str:
    """`must_beat` 来源的**可核对路径**：`tasks/<task>/definition.json`。

    为什么不能只写 `definition.json`：40 道题里 5 道都有这个文件，
    只写文件名等于没说来源。从 `tasks` 那一段开始截，人能直接 cd 过去核对。
    """
    if src is None:
        return "definition.json"
    parts = list(Path(src).parts)
    if "tasks" in parts:
        i = len(parts) - 1 - parts[::-1].index("tasks")
        return "/".join(parts[i:])
    return "%s/definition.json" % Path(src).parent.name


def read_pmc_crosscheck(card: Path):
    """`roofline.json::pmc_crosscheck` → 真实 limiter（PMC 实测，优先于叙述）。"""
    ro = _load_json(card / "roofline.json")
    if not isinstance(ro, dict):
        return None
    pc = ro.get("pmc_crosscheck")
    if not isinstance(pc, dict) or not pc:
        return None
    return pc


def _latest_json(d: Path):
    """目录下 mtime 最新的 .json（没有就 None）。"""
    if not d.is_dir():
        return None
    try:
        fs = [p for p in d.glob("*.json") if p.is_file()]
        return max(fs, key=lambda p: p.stat().st_mtime) if fs else None
    except OSError:
        return None


#: kernel-trace 里候选的耗时字段名（不同版本叫法不一，按顺序试）。
#: 真卡实测（2026-12-05）：`trace.json` 的 dispatches 用的是 **`dur_ns`**（纳秒），
#: 只认 `duration_us` 会让 kernel_trace 这一行永远渲染不出来 —— 而「没渲染出来」
#: 在简报上看起来跟「没有这份数据」一模一样，最容易被忽略。
_TRACE_US_KEYS = ("duration_us", "dur_us", "gpu_us", "duration")
_TRACE_NS_KEYS = ("dur_ns", "duration_ns", "gpu_ns")


def _num(v):
    """转成 float；转不了就 None。

    真卡实测（2026-12-05）：PMC 记录的 `geometry.lds` 是**字符串** `"32768"`
    （CSV 里读出来就是字符串），按数值用会炸 `TypeError: str / float`，
    而简报渲染是在 persist 里被捕获静默降级的 —— 一炸就等于简报再也不更新。
    """
    try:
        if isinstance(v, bool) or v in (None, ""):
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


def artifact_digest(card: Path):
    """把「agent 需要却不会去调工具拿」的三份产物预先摘出来。

    ## 为什么放在简报里
    实测 49-58 十轮：MCP 工具调用率长期 1-3%（57 是 1/75，58 是 2/121），
    agent 全靠 Bash 自己 cat/grep 摸。加门没用 —— 57 加了推导门仍是 0 次执行，
    58 把流程门全关之后反而自己调了 2 次。**缺的是供给，不是惩罚**：
    数就在 `runs/` 里，只要摆到 agent 必经的摘要里，它不需要调工具也能用上。

    所以这里把 `pmc_counters` / `kernel_trace` / `derive_hip_plan` 的产物各摘一行。
    只摘**原始读数**，不给判定 —— 「哪条是瓶颈」仍归 agent 自己推（业主纪律）。

    返回 `{"pmc": {...}|None, "trace": {...}|None, "plan": {...}|None}`。
    """
    out = {"pmc": None, "trace": None, "plan": None}

    # ① PMC：最新一份记录里的原始计数器 + 算出来的两个比值（比值是读数，不是结论）
    p = _latest_json(card / PMC_SNAPSHOT_DIR)
    if p is not None:
        d = _load_json(p)
        if isinstance(d, dict):
            m = d.get("metrics") if isinstance(d.get("metrics"), dict) else {}
            geo = d.get("geometry") if isinstance(d.get("geometry"), dict) else {}
            lds, wait, bank = (_num(m.get("SQ_INSTS_LDS")), _num(m.get("SQ_WAIT_INST_LDS")),
                               _num(m.get("SQ_LDS_BANK_CONFLICT")))
            out["pmc"] = {
                "file": str(p.relative_to(card)),
                "ts": str(d.get("ts") or ""),
                "kernel": str(d.get("kernel") or "?"),
                "launches": d.get("launches"),
                "lds": _num(geo.get("lds")), "vgpr": _num(geo.get("arch_vgpr")),
                "grd": geo.get("grd"), "wgr": geo.get("wgr"),
                "insts_lds": lds, "wait_lds": wait, "bank": bank,
                "wait_per_lds": (wait / lds) if (lds and wait) else None,
                "bank_pct": (bank / lds * 100.0) if (lds and bank) else None,
                "grbm": _num(m.get("GRBM_COUNT")),
            }

    # ② kernel_trace：各 kernel 的耗时占比（只取前三，简报是一屏不是报表）
    t = _latest_json(card / "runs" / "kernel-trace")
    if t is not None:
        d = _load_json(t)
        if isinstance(d, dict):
            arts = d.get("artifacts") if isinstance(d.get("artifacts"), dict) else {}
            disp = arts.get("dispatches") if isinstance(arts.get("dispatches"), list) else []
            agg, total = {}, 0.0
            for it in disp:
                if not isinstance(it, dict):
                    continue
                us = None
                for k in _TRACE_US_KEYS:
                    v = _num(it.get(k))
                    if v is not None:
                        us = v
                        break
                if us is None:
                    for k in _TRACE_NS_KEYS:
                        v = _num(it.get(k))
                        if v is not None:
                            us = v / 1000.0
                            break
                if us is None:
                    continue
                name = str(it.get("kernel") or it.get("name") or "?")
                # 归一：去掉命名空间前缀、void、以及参数表 —— 否则同一个 kernel 会因为
                # 「void a::b(x)」和「a::b」两种写法被拆成两条，占比自然算错。
                name = name.split("::")[-1].replace("void ", "").split("(")[0].strip()[:40]
                agg[name] = agg.get(name, 0.0) + us
                total += us
            if total > 0:
                top = sorted(agg.items(), key=lambda kv: kv[1], reverse=True)[:3]
                out["trace"] = {
                    "file": str(t.relative_to(card)), "ts": str(d.get("ts") or ""),
                    "total_us": total,
                    "top": [{"kernel": k, "us": v, "pct": v / total * 100.0}
                            for k, v in top],
                    "n_kernels": len(agg),
                }

    # ③ derive_hip_plan：公式推出的 tile 区间与 expected（**不是实测**，别混比）
    hp = _latest_json(card / "runs" / "hip-plan")
    if hp is not None:
        d = _load_json(hp)
        if isinstance(d, dict):
            exp = d.get("expected") if isinstance(d.get("expected"), dict) else {}
            r2 = exp.get("residency_2") if isinstance(exp.get("residency_2"), dict) else {}
            tiles = d.get("tile_candidates") or []
            out["plan"] = {
                "file": str(hp.relative_to(card)), "ts": str(d.get("ts") or ""),
                "n_tiles": len(tiles),
                "ideal_us": _num(r2.get("ideal_us")),
                "ideal_speedup": _num(r2.get("ideal_speedup")),
                "t0": (tiles[0] if isinstance(tiles, list) and tiles
                       and isinstance(tiles[0], dict) else None),
            }
    # ④ 多份 PMC 对照（归因消融要的是几份对照，不是只有最新那份）+ ISA 直方图
    ev = _perf_ev()
    if ev is not None:
        try:
            out["pmc_list"] = ev.pmc_records(card, n=3)
        except Exception:                   # noqa: BLE001
            out["pmc_list"] = None
        try:
            ip = _latest_isa(card)
            if ip is not None:
                st = ev.isa_status(card)
                out["isa"] = {"file": str(ip.relative_to(card)),
                              "ok": bool(st.get("ok")), "why": str(st.get("why") or ""),
                              "hist": ev.isa_histogram(ip)}
        except Exception:                   # noqa: BLE001
            out["isa"] = None

    return out


def pmc_snapshot_status(card: Path):
    """最新一份 `runs/pmc/*.json` 相对当前源码是否已过期。

    没有 PMC 记录 ⇒ None（此时简报里的人话 PMC 结论无从谈起，不必标）。
    否则 `{"record", "ts", "checked", "changed": [...], "stale": bool}`。

    判据是 mtime：被测源码在记录落盘之后又改过，就说明记录里的驻留/LDS 描述的是**上一版**
    实现。1 秒容差用于放过同一批写盘的文件（记录与源码同秒落盘不算改过）。
    """
    d = card / PMC_SNAPSHOT_DIR
    if not d.is_dir():
        return None
    recs = [p for p in d.glob("*.json") if p.is_file()]
    if not recs:
        return None
    try:
        rec = max(recs, key=lambda p: p.stat().st_mtime)
        rec_m = rec.stat().st_mtime
    except OSError:
        return None

    files, seen = [], set()
    for pat in PMC_SOURCE_GLOBS:
        for p in card.glob(pat):           # 刻意非递归：kernels/reference/ 是参考资料，不参与编译
            try:
                if not p.is_file():
                    continue
                key = p.resolve()
            except OSError:
                continue
            if key in seen:
                continue
            seen.add(key)
            files.append(p)

    changed = []
    for p in files:
        try:
            if p.stat().st_mtime > rec_m + 1.0:
                changed.append(str(p.relative_to(card)))
        except OSError:
            continue
    return {"record": str(rec.relative_to(card)),
            "ts": time.strftime("%Y-%m-%d %H:%M", time.localtime(rec_m)),
            "checked": len(files),
            "changed": sorted(changed),
            "stale": bool(changed)}



def _fmt_ms(v):
    return "%.4f" % v if isinstance(v, (int, float)) else "-"


def _rec_shape_name(rec):
    """账本记录的 `shape` → 形状档位名（与 `engine/nextstep.py::rec_shape_name` 同语义）。

    账本里 `shape` 有**两种历史形态**：

    * 旧 dict：`{"_name": "pub-2048", "shape": "pub-2048"}`（ab.py 原始输出）；
    * 2026-12-03 之后的字符串：`"pub-2048"`（`loop.py` 写侧已改成 `_run_shape`，
      见 `engine/loop.py:5213`）。

    只认 dict 就会 `AttributeError: 'str' object has no attribute 'get'` —— 而
    `persist._step_brief` 捕 `Exception` 静默降级 ⇒ 简报永远不再更新、还不报错
    （真卡实测 2026-12-04）。brief 不 import nextstep（那会拖起 torch），
    所以这份实现必须与 `nextstep.rec_shape_name` 同步维护，改一处必须改两处。
    """
    s = (rec or {}).get("shape")
    if isinstance(s, dict):
        return str(s.get("_name") or s.get("shape") or "")
    return str(s or "")


def _run_cmd_hint(card: Path, candidate_id) -> str:
    """「怎么用」的完整命令（真臂里 agent 就是不知道这个才花 14 分钟）。

    **参数是候选 id，不是变体名** —— `loop.py run` 用 `declared = {c["id"]: ...}`
    判队列（`engine/loop.py:4716`），传变体名会被拒「不在 candidates.yaml 的队列里」。
    函数名/参数名原先叫 `tag`，把「候选 id ≠ 变体名」这个错配藏了起来
    （真臂 C 臂连续 4 轮照抄必败命令的直接原因）。

    `candidate_id` 为空（None/""）时**返回空串**：没有合法 id 就绝不给命令 ——
    给一条必败的命令比不给更糟（agent 会照抄，然后卡在拒绝信息上）。
    """
    if not candidate_id:
        return ""
    return ("loop.py run %s --bench-std results/bench_std.json"
            % str(candidate_id))

# ════════════════════════════════════════════════════════ 渲染（四个 auto 区）


def render_summary(ctx: dict) -> list:
    out = []
    bk = ctx["best_known"] or {}
    bk_lines = ctx["best_known_lines"]
    best = bk.get("best") if isinstance(bk.get("best"), dict) else {}

    # ① 古代「知识层最强」与「本账本最速」可能口径不同（旧 event_isolated vs
    #    新 event_batched），并排写会出现两个"最强"、agent 无法判断哪个是准的
    #    （2026-12-03 业主审阅实锤）。所以**只有一个"当前最强"**（本账本 ACCEPTED，
    #    因为它是本卡现在实际在用的口径），知识层的数降级成"参考（旧口径）"。
    row = best.get("pub-2048") or {}
    ms, var = row.get("ms"), row.get("variant")
    cite = _line_of(bk_lines, '"ms": %s' % _fmt_ms(ms)) if ms is not None else None
    cite = cite or _line_of(bk_lines, '"pub-2048"') or "?"
    _run = set(ctx["variants"])
    _fastest = _fastest_accepted(ctx["records"], only=_run)
    _fastest_any = _fastest_accepted(ctx["records"])
    if _fastest:
        rec, ff, fi = _fastest
        base = rec.get("base_ms")
        rel = ""
        if isinstance(base, (int, float)) and base:
            rel = "，比 base 快 %.1f%%" % ((1.0 - float(rec["cand_ms"]) / float(base)) * 100.0)
        out.append("- **当前最强（%s 口径）**：%s **%s ms**（`%s`%s）— runs/loop/%s:%d"
                   % (rec.get("measure_mode") or "口径未记",
                      _rec_shape_name(rec) or "?", _fmt_ms(
                          rec.get("cand_ms")), rec.get("tag"), rel, ff, fi))
        if ms is not None:
            out.append("- 参考（旧口径 event_isolated，**不可混比**）：%s ms（%s）"
                       "— knowledge/best_known.json:%s" % (_fmt_ms(ms), var or "?", cite))
        # 账本里更快但**不可运行**的冠军：必须说出来。否则 agent 会去追一个
        # 跑不了的数（真臂踩过：impl-b 0.1755 不在 VARIANTS → ablate 必失败）。
        if _fastest_any and str(_fastest_any[0].get("tag")) not in _run:
            _r, _f, _i = _fastest_any
            out.append("- ⚠️ 账本最快 `%s` **%s ms** 但**当前不可运行**（不在 "
                       "`_common.py::VARIANTS`）—— 别追它，先把源码恢复到 "
                       "`baselines/%s.py` 并注册 — runs/loop/%s:%d"
                       % (_r.get("tag"), _fmt_ms(_r.get("cand_ms")),
                          _r.get("tag"), _f, _i))
    elif _fastest_any:
        _r, _f, _i = _fastest_any
        out.append("- ⚠️ 账本有 ACCEPTED（`%s` %s ms）但**没有一个能运行** —— "
                   "先恢复/注册变体 — runs/loop/%s:%d"
                   % (_r.get("tag"), _fmt_ms(_r.get("cand_ms")), _f, _i))
        if ms is not None:
            out.append("- 参考（旧口径 event_isolated，**不可混比**）：%s ms（%s）"
                       "— knowledge/best_known.json:%s" % (_fmt_ms(ms), var or "?", cite))
    elif ms is not None:
        out.append("- **当前最强（旧口径 event_isolated）**：%s ms（%s）"
                   "— knowledge/best_known.json:%s" % (_fmt_ms(ms), var or "?", cite))
    else:
        out.append("- 当前最强：暂无（账本无 ACCEPTED、knowledge/best_known.json 也没给数）")
    row4 = best.get("pub-4096") or {}
    ms4 = row4.get("ms")
    out.append("- pub-4096 %s%s"
               % (("**%s ms**" % _fmt_ms(ms4)) if ms4 else "未测",
                  (" — knowledge/best_known.json:%s"
                   % ((_line_of(bk_lines, '"ms": %s' % _fmt_ms(ms4)) if ms4
                       else _line_of(bk_lines, '"pub-4096"')) or "?"))
                  if ms4 else "（账本里没有 pub-4096 的可采纳记录）"))

    # ② 账本规模 + 最近一次（「本轮」与「知识层」是两个数，并排放才看得出区别）
    recs, rounds, reruns = ctx["records"], ctx["rounds"], ctx["reruns"]
    if recs:
        last, lf, li = recs[-1]
        out.append("- 账本 %d 条 / %d 轮（重跑 %d）· 最近 %s %s %s — runs/loop/%s:%d"
                   % (len(recs), len(rounds), len(reruns), last.get("ts"),
                      last.get("tag"), last.get("decision"), lf, li))
    else:
        out.append("- 账本 0 条（`runs/loop/` 空）—— 还没有任何实测记录")

    # ③ 瓶颈与地板：agent 决定「改什么」靠这个，而它不会主动 cat roofline.json
    ro = ctx["roofline"] or {}
    if isinstance(ro, dict) and ro:
        be = ro.get("binding_evidence") or {}
        meas, floor = be.get("measured_us"), be.get("occupancy_floor_us") \
            or be.get("grid_floor_us")
        cites = [str(n) for n in (_line_of(ctx["roofline_lines"], '"binding"'),
                                  _line_of(ctx["roofline_lines"], '"measured_us"'),
                                  _line_of(ctx["roofline_lines"], '"occupancy_floor_us"'))
                 if n]
        out.append("- 分析层记录 binding=%s bound=%s layer=%s；实测 %s µs vs 地板 %s µs"
                   "（**分析输出，非定论**）— roofline.json:%s"
                   % (ro.get("binding") or "?", ro.get("bound") or "?",
                      ro.get("layer") or "?",
                      ("%.2f" % meas) if isinstance(meas, (int, float)) else "?",
                      ("%.2f" % floor) if isinstance(floor, (int, float)) else "?",
                      ",".join(cites) or "?"))
        # ③b **只报矛盾，不给结论**（业主 2026-12-03 明确要求，这是纪律）：
        #     业主原话「照抄 task.md 的错话…但是我们也不要泄题，告诉 skills 是哪里
        #     的问题，让他自己摸索」。所以这里**只指出"两份数据不一致"和去哪查**，
        #     绝不写"真实 limiter 是 X"——那就是把正解直接给了 agent。
        #     价值在于：它不会主动去读 roofline.json 的 pmc_crosscheck 段，
        #     不指出来它连"有矛盾"都不知道；指出来之后判断仍由它自己做。
        pc = ctx.get("pmc")
        if isinstance(pc, dict) and pc and pc.get("lds_match") is False:
            _lds_m = pc.get("lds_bytes_model")
            _lds_p = pc.get("lds_bytes_pmc")
            _bits = []
            if isinstance(_lds_m, (int, float)):
                _bits.append("模型 %d KB" % round(_lds_m / 1024.0))
            if isinstance(_lds_p, (int, float)):
                _bits.append("PMC 实测 %d KB" % round(_lds_p / 1024.0))
            out.append("- ⚠️ **分析数据可能不准（自己核对，别直接采信）**："
                       "① `layer_why`/`task.md` 的 LDS 叙述与 `roofline.json` 的 "
                       "`pmc_crosscheck` **不一致**%s；② 里面还有 "
                       "`residency_by_lds` / `residency_by_vgpr` / `likely_limiter` "
                       "几个实测数。**先把两边对一遍再定方向** — roofline.json:pmc_crosscheck"
                       % (("（" + " vs ".join(_bits) + "）") if _bits else ""))

    # ③c PMC 快照过期：人工段里的绝对值（驻留 / LDS 周期）是**抄进来的**，源码一改就作废
    #     —— 而抄写文本不会自己变。台账那条失效链管不到简报，所以在这里单独标出来
    #     （2026-12-05 业主反例：算子更新了，PMC 数据还在用）。
    #     刻意**不放在 roofline 分支里**：有没有 roofline 与 PMC 是否过期无关，
    #     老卡缺 roofline 时过期同样要喊（这正是最容易漏的一类卡）。
    ps = ctx.get("pmc_snapshot")
    if isinstance(ps, dict) and ps.get("stale"):
        names = "、".join(ps["changed"][:3])
        more = (" 等 %d 个文件" % len(ps["changed"])) if len(ps["changed"]) > 3 else ""
        out.append("- ⚠️ **PMC 快照已过期**：`%s` 记于 %s，之后 `%s`%s 又改过 —— "
                   "人工段里抄的驻留 / LDS / 等 LDS 周期**描述的是上一版实现**，"
                   "别当现状用：要么重测 PMC，要么按推导的 `expected` 走"
                   % (ps["record"], ps["ts"], names, more))

    # ③d 工具产物摘要：pmc_counters / kernel_trace / derive_hip_plan 的输出直接摆出来。
    #     实测 49-58 十轮 MCP 调用率 1-3%（57 是 1/75、58 是 2/121），agent 全靠 Bash 自己摸。
    #     它不调不是因为不想看，是不愿意为一行数跑一次 MCP —— 摆在摘要里零调用也能用上。
    #     只给**原始读数**，不给「谁是瓶颈」的结论（那样等于泄题）。
    dg = ctx.get("digest") or {}
    pm = dg.get("pmc")
    if isinstance(pm, dict):
        bits = []
        if pm.get("lds") is not None:
            bits.append("LDS %dKB" % round(pm["lds"] / 1024.0))
        if pm.get("vgpr") is not None:
            bits.append("VGPR %g" % pm["vgpr"])
        if pm.get("grd") and pm.get("wgr"):
            bits.append("grd %s / wgr %s" % (pm["grd"], pm["wgr"]))
        if pm.get("wait_per_lds") is not None:
            bits.append("每条 LDS 均等 %.2f 周期" % pm["wait_per_lds"])
        if pm.get("bank_pct") is not None:
            bits.append("bank conflict %.0f%%" % pm["bank_pct"])
        out.append("- **PMC 读数**（`%s` @ %s，kernel `%s`×%s）：%s —— 原值，判定自己做"
                   % (pm["file"], pm["ts"], pm["kernel"], pm.get("launches") or "?",
                      " · ".join(bits) or "（记录里没有 geometry/metrics）"))
    pl_list = dg.get("pmc_list")
    if isinstance(pl_list, list) and pl_list:
        bits = ["%s `%s` %s" % (r.get("ts") or "?", r.get("kernel") or "?",
                               "✓" if r.get("ok") else "✗（%s）" % str(r.get("why") or "")[:22])
                for r in pl_list]
        out.append("- **PMC 对照**（最近 %d 份，归因消融用；✗=已过期需重采）：%s"
                   % (len(pl_list), " ｜ ".join(bits)))
    isa = dg.get("isa")
    if isinstance(isa, dict) and isinstance(isa.get("hist"), dict):
        h = isa["hist"]
        out.append("- **ISA 直方图**（`%s`%s）：mfma %d · lds_read %d · lds_write %d · "
                   "global_load %d · valu %d —— 原文 %d 行不进上下文，按需自己读"
                   % (isa["file"],
                      "" if isa.get("ok") else "，⚠️ 已过期：%s" % str(isa.get("why"))[:40],
                      h.get("mfma", 0), h.get("lds_read", 0), h.get("lds_write", 0),
                      h.get("global_load", 0), h.get("valu", 0), h.get("lines", 0)))
    tr = dg.get("trace")
    if isinstance(tr, dict) and tr.get("top"):
        out.append("- **kernel_trace 读数**（`%s` @ %s）：总 %.1f µs，%s —— 占比是读数"
                   % (tr["file"], tr["ts"], tr["total_us"],
                      " / ".join("%s %.1f%%" % (x["kernel"], x["pct"]) for x in tr["top"])))
    pl = dg.get("plan")
    if isinstance(pl, dict) and pl.get("ideal_us") is not None:
        t0 = pl.get("t0") or {}
        out.append("- **推导区间**（`%s`，公式推导**非实测**）：可行 tile %d 组，首组 "
                   "BM%s/BN%s/warps%s；residency×2 理想 %.1f µs（%.1fx）"
                   % (pl["file"], pl["n_tiles"], t0.get("BM"), t0.get("BN"),
                      t0.get("warps"), pl["ideal_us"], pl.get("ideal_speedup") or 0))

    # ③e 工具读数行：读数 → 工具 id（`tools/registry.py` 单一来源，2026-12-06 P0-B）。
    #     只在真有读数时露（没有产物就不该多一行空话，见 test_no_artifacts_no_bullets）。
    _reading_line = _registry_reading_line()
    _has_reading = any(dg.get(_k) for _k in ("pmc", "pmc_list", "isa", "trace", "plan"))
    if _has_reading and _reading_line:
        out.append("- **工具读数来源**（`Plugins/ops/tools/registry.py`）：%s"
                   % _reading_line)


    # ③f 可及率/差距：**唯一口径 = perf_targets.roofline_view**（ADR-001）。
    #     以前 brief 里没有这行，agent 只能从 roofline.json 自己挑 achieved_tf /
    #     achievable_tf 相除，于是同一张卡在 brief/status/roofline 出现三个数
    #     （89.67→102.49→54.73）。这里只渲染 roofline_view 的结果：
    #     · 有 util → 印可及率/差距/分母来源/结构上限；
    #     · 无 util → 显式「未知」，绝不回落到历史值。
    pv = ctx.get("perf")
    _has_roof_metric = isinstance(pv, dict) and (
        pv.get("achieved_tf") is not None or pv.get("achievable_tf") is not None)
    if isinstance(pv, dict) and _has_roof_metric:
        _den = pv.get("denominator") or {}
        _cen = pv.get("ceiling") or {}
        if pv.get("util") is not None:
            _extra = ""
            if _cen.get("max_tf") is not None:
                _extra = "，结构上限 %.1f TF" % float(_cen["max_tf"])
            out.append(
                "- **可及率 %.1f%%**（achieved %.1f TF / achievable %.1f TF，"
                "差距 %s×；分母 `%s`%s）— perf_targets.roofline_view（口径冻结）"
                % (float(pv["util"]) * 100.0, float(pv["achieved_tf"]),
                   float(pv["achievable_tf"]),
                   ("%.2f" % float(pv["gap"])) if pv.get("gap") is not None else "?",
                   _den.get("source") or "?", _extra))
        else:
            _why = "；".join((pv.get("unknown") or [])[:2]) or "缺 achievable/achieved"
            out.append("- **可及率 未知**（%s；不回落历史值）"
                       "— perf_targets.roofline_view（口径冻结）" % _why)
        # 口径告警（例如 roofline.json 里存量 achieved_tf 是历史漂移值）
        if pv.get("warnings"):
            out.append("- ⚠️ roofline 口径：%s" % str(pv["warnings"][0])[:150])

    # ④ 候选与口径
    n_cand, base, mode = ctx["candidates"]
    cl = ctx["candidates_lines"]
    cites = [str(n) for n in (_line_of(cl, "base:"), _line_of(cl, "candidates:")) if n]
    out.append("- 候选 %d 条 / 默认 base %s / 口径 %s — candidates.yaml:%s"
               % (n_cand, base or "?", mode or "?", ",".join(cites) or "?"))

    # ⑤ 变体清单：告诉 agent「已经有什么」，它就不用去翻 _common.py 的 300+ 行
    vs = ctx["variants"]
    if vs:
        out.append("- 变体 %d 个：%s — _common.py:%s"
                   % (len(vs), " ".join(vs),
                      _line_of(ctx["common_lines"], "VARIANTS = (") or "?"))
    return out


def render_tried(ctx: dict) -> list:
    entries = ctx["strategy_entries"]
    if not entries:
        return ["- （strategy_memory 里没有 ineffective/failed 条目）"]
    # **免责声明（2026-12-03 业主纪律）**：这一区是「试过不行」的**负知识**，
    # 不是「瓶颈在哪」的判断。个别条目（如 `backend.triton_vgpr_limit`）会顺带
    # 提到某个资源名，读的人容易把"某条改法没用"误读成"某个资源就是瓶颈"——
    # 那是把负知识当正解用。加这一行是为了**堵住这个误读**，而不是给答案。
    out = ["- （以下只是「试过不行」的记录：**每条只否定它自己那种改法**，"
           "不构成「瓶颈是什么」的结论）"]
    for e in entries[:MAX_TRIED]:
        cite = ("knowledge/strategy_memory.json:%d" % e["line"]) if e["line"] \
            else "knowledge/strategy_memory.json"
        out.append("- `%s` **%s**：%s — %s"
                   % (e["method_id"], e["verdict"], e["evidence"] or "（无 evidence）", cite))
    if len(entries) > MAX_TRIED:
        out.append("- …另有 %d 条，见 knowledge/strategy_memory.json"
                   % (len(entries) - MAX_TRIED))
    return out


def render_rounds(ctx: dict) -> list:
    rounds = ctx["rounds"]
    if not rounds:
        return ["- 还没有独立实验（`runs/loop/` 空或全是重跑）"]
    out = []
    for rec, f, i in rounds[-MAX_ROUNDS:]:
        delta = rec.get("delta_pct")
        rel = ""
        if isinstance(delta, (int, float)):
            rel = "，%+.1f%% vs base %s ms" % (delta, _fmt_ms(rec.get("base_ms")))
        out.append("- %s `%s` %s → **%s**，cand %s ms%s（%s）— runs/loop/%s:%d"
                   % (rec.get("ts"), rec.get("tag"),
                      _rec_shape_name(rec) or "?",
                      rec.get("decision"), _fmt_ms(rec.get("cand_ms")), rel,
                      rec.get("measure_mode") or "口径未记", f, i))
    return out


def render_reusable(ctx: dict) -> list:
    """上一轮成果：**可直接用、不用自己查**（这一段的唯一目的）。

    ## 为什么必须有（2026-12-03 真臂实测，这是本轮最贵的一课）

    budget **900s 的臂拿了 0.1772**（自己写的 `scripts/moe_impl.py`），
    budget **1800s 的臂反而交了 0.1946**（比基线还慢）。因果链：

        staged 里多了 impl-d（上轮冠军 0.1772）
            ↓
        agent 花 14 分钟搞清楚「impl-d 是谁、能不能用、怎么注册」
        （transcript 里 impl-d 被提及 33 次，读了 _common.py 315 行 + impl-d.py 23KB）
            ↓
        +848s 才第一次 run，最后 2 分钟才开始改 ⇒ 交默认 impl-a

    **结论：把文件丢进 staged 但不说清它是什么，反而拖慢 agent。**
    所以这一段必须回答四个问题，一个都不能少：

      1. 上一轮成果是哪个变体、多少 ms、相对基线快多少；
      2. **怎么用**（完整可复制命令 —— 只说"已注册"等于没说）；
      3. 有没有注册（不用去改 `_common.py`，真臂里它就在这一步卡了 14 分钟）；
      4. **起点不是终点**：must_beat 阈值是多少（否则 agent 交这个数就收工）。

    ## 硬约束

    * **≤12 行**：太长又变成"要读的文件"；
    * 阈值取 `tasks/<task>/definition.json::must_beat`（**harness 硬判据**），
      读不到才退回 best_known 推算，且**必须标注**是推算的 ——
      编一个和判分不一致的阈值比不给更糟；
    * 没有持久化变体时输出「（无，本轮从基线开始）」，**不留空**。
    """
    pv = ctx["persisted_variants"]
    if not pv:
        return ["- （无，本轮从基线开始：`variants/` 里还没有持久化的冠军实现）"]

    fastest = _fastest_accepted(ctx["records"])
    base_ms = None
    base_tag = None
    if fastest:
        rec = fastest[0]
        if isinstance(rec.get("base_ms"), (int, float)):
            base_ms = float(rec["base_ms"])
    n_cand, cbase, _mode = ctx["candidates"]
    base_tag = str(cbase) if cbase else None

    # 表格的「怎么用」列**只给能跑的命令**。三种状态的文案：
    #   runnable     → `loop.py run <候选 id> …`（候选 id，不是变体名 —— 见
    #                  `_run_cmd_hint` 的注释；传变体名会被引擎拒）
    #   no_candidate → 短标记 `❌无候选`，表格下方一行说明怎么补
    #   no_variant   → 短标记 `❌未实现`，表格下方一行说明怎么注册
    # 为什么不全塞进表格：BRIEF 总行数上限 80（`LINE_LIMIT`），一行说明比
    # 每行重复长文案省得多；短标记 + 逐状态说明仍是"一行能读懂"。
    shown = pv[:MAX_REUSABLE]
    out = ["| 变体 | 耗时（当前口径） | 相对基线 | 怎么用 |",
           "|---|---|---|---|"]
    for e in shown:
        ms = e["ms"]
        rel = "-"
        if ms is not None and base_ms:
            rel = "%+.1f%%" % ((ms / base_ms - 1.0) * 100.0)
        if e["state"] == "runnable":
            cmd_cell = "`%s`" % _run_cmd_hint(ctx["card"], e["candidate_id"])
        elif e["state"] == "no_candidate":
            cmd_cell = "❌无候选"
        else:                                          # no_variant
            cmd_cell = "❌未实现"
        out.append("| `%s` | %s ms | %s | %s |"
                   % (e["tag"], _fmt_ms(ms), rel, cmd_cell))

    out.append("")
    top = pv[0]
    if top["state"] == "runnable":
        out.append("- **已注册**：`_common.py::VARIANTS` 里有、队列里也有候选"
                   "（`%s`），**不用改 `_common.py`**" % top["candidate_id"])
    elif top["state"] == "no_candidate":
        out.append("- ⚠️ **队列里没有对应候选**：`%s` 在 `_common.py::VARIANTS` 里，"
                   "但 `candidates.yaml` 没有 `variant: %s` 的候选 —— 先补一条"
                   "（带 direction + expect）再 run" % (top["tag"], top["tag"]))
    else:                                              # no_variant
        out.append("- ⚠️ **未实现**：`%s` 不在 `_common.py::VARIANTS` —— "
                   "先写实现并注册（`get_runner` 加一个分支）才能 run" % top["tag"])
    # 非首行还有 ❌ 的，用一行汇总（避免每行重复长文案撑破 80 行上限）
    _bad = [e for e in shown[1:] if e["state"] != "runnable"]
    if _bad:
        _why = "、".join("`%s` %s" % (e["tag"], "无候选" if e["state"] == "no_candidate"
                                     else "未实现") for e in _bad)
        out.append("- ⚠️ 上表另有 %s：**这些不能直接 run**（原因见上）" % _why)
    if top.get("impl_path"):
        out.append("- 源码：`%s`%s" % (top["impl_path"],
                                       ("（入口 `%s`）" % top["entry"])
                                       if top.get("entry") else ""))

    # ── 起点不是终点：阈值必须来自 task 的 must_beat（harness 硬判），不能编
    must, src = ctx["must_beat"], ctx["must_beat_src"]
    if must:
        parts = ["%s < %s" % (k, ("%g" % v) if isinstance(v, (int, float)) else v)
                 for k, v in sorted(must.items())]
        out.append("- ⚠️ **`%s` 是起点，不是终点**：你的任务是**超越它** —— %s"
                   "（`must_beat` 硬判，见 `%s`）。直接交它的数字 = `no_progress`，"
                   "不算完成。" % (top["tag"], "、".join(parts),
                                  _src_label(src)))
    else:
        # 读不到 must_beat：从 best_known / 本账本最速推算，**显式标注**
        guess = []
        bk = (ctx["best_known"] or {}).get("best") or {}
        for shape, row in (bk.items() if isinstance(bk, dict) else []):
            if isinstance(row, dict) and isinstance(row.get("ms"), (int, float)):
                guess.append((str(shape), float(row["ms"])))
        if not guess and top["ms"] is not None:
            guess = [("pub-2048", top["ms"])]
        if guess:
            parts = ["%s < %g" % (k, v) for k, v in guess]
            out.append("- ⚠️ **`%s` 是起点，不是终点**：目标是**超越它** —— %s"
                       "（**从 best_known 推算，非任务硬阈值**；"
                       "task 里没写 `must_beat`）。直接交它的数字不算完成。"
                       % (top["tag"], "、".join(parts)))
        else:
            out.append("- ⚠️ **`%s` 是起点，不是终点**：任务是超越它。"
                       "（没有 must_beat，也没有可推算的历史最好成绩）" % top["tag"])

    # ── 上一轮做了什么 / 卡在哪（≤2 行，从账本与策略记忆里挑）
    if ctx["rounds"]:
        rec, f, i = ctx["rounds"][-1]
        out.append("- 上一轮：`%s` %s → **%s**，cand %s ms — runs/loop/%s:%d"
                   % (rec.get("tag"), _rec_shape_name(rec) or "?",
                      rec.get("decision"), _fmt_ms(rec.get("cand_ms")), f, i))
    # 去掉开头的空行（表格与列表之间的分隔在中间，不在首尾）
    while out and not out[0].strip():
        out.pop(0)
    return out


RENDERERS = {"summary": render_summary, "reusable": render_reusable,
             "tried": render_tried, "rounds": render_rounds}


_RUN_CMD_RE = re.compile(r"loop\.py\s+run\s+([^\s`|]+)")


def validate_reusable(ctx: dict) -> list:
    """reusable auto 区里每条 `loop.py run X` 的 `X` 必须是**合法候选 id**。

    返回违规列表（空 = 合规），每条一句中文 + 证据位置。**不解析磁盘上的
    brief.md**，而是重新渲染本 ctx 的 reusable 区再扫 —— 这样它验证的是
    「渲染器会写出什么」，与真正落盘的规则同源（同一个 `render_reusable`）。

    判据（与 `engine/loop.py::cmd_run` 一致，核实于 `loop.py:4716`）：
    `X` 命中 `candidates.yaml` 的候选 `id` 才可能被 `run` 接受；变体名、
    不存在的名字都会被拒「不在 candidates.yaml 的队列里」。

    另外守一条：`X` 不能是变体名（哪怕该变体名恰好等于某个候选 id 也不行？
    —— 那种情况是合法 id，放行）。三态里只有 `runnable` 行会带命令，所以
    `no_candidate` / `no_variant` 的卡自然返回 `[]`（零命令零违规）。
    """
    card = ctx["card"]
    by_variant, by_id = _candidate_ids_by_variant(card)
    legal = set(by_id) | set(by_variant.values())
    probs = []
    for line in render_reusable(ctx):
        for m in _RUN_CMD_RE.finditer(line):
            x = m.group(1).rstrip(".,;:)")
            if x not in legal:
                probs.append(
                    "reusable 区给了 `loop.py run %s`，但 %s 不是 candidates.yaml "
                    "的候选 id（合法：%s）" % (x, x, ", ".join(sorted(legal)) or "无"))
    return probs


# ════════════════════════════════════════════════════════ 拼接（只动 auto 区）


def build_ctx(card: Path, extra_roots=None) -> dict:
    """把一张卡现有的所有数据读成一次性的 ctx（只读，不跑 bench）。"""
    records = _read_records(card)
    rounds, reruns = _rounds(records)
    bk, ro = card / "knowledge" / "best_known.json", card / "roofline.json"
    cand, common = card / "candidates.yaml", card / "_common.py"
    must_beat, must_src = read_must_beat(card, extra_roots)
    return {
        "card": card,
        "records": records, "rounds": rounds, "reruns": reruns,
        "best_known": _load_json(bk), "best_known_lines": _lines(bk),
        "roofline": _load_json(ro), "roofline_lines": _lines(ro),
        "candidates": _candidates(card), "candidates_lines": _lines(cand),
        "variants": _variants(card), "common_lines": _lines(common),
        "strategy_entries": _strategy_entries(card),
        # reusable 段（2026-12-03：真臂为搞清 impl-d 花了 14 分钟）
        "persisted_variants": read_persisted_variants(card),
        "must_beat": must_beat, "must_beat_src": must_src,
        # 多候选题面时挑了哪道、依据是什么（阈值是硬判据，选错比不选糟）
        "must_beat_pick": (_extra_task_dirs(card, extra_roots)[1]
                           if _norm_tasks_roots(extra_roots) else None),
        # 读不到时的排查信息（扫了几条链、各自为什么没命中）；读到了就是 None。
        "must_beat_miss": (None if must_beat
                           else must_beat_miss(card, extra_roots)),
        "pmc": read_pmc_crosscheck(card),
        # 简报里抄进来的 PMC 数字还作不作数（源码改过就过期，见 PMC_SNAPSHOT_DIR 注释）
        "pmc_snapshot": pmc_snapshot_status(card),
        # 工具产物摘要：agent 不会去调 pmc_counters / kernel_trace / derive，
        # 就把它们的输出摆到简报里（见 artifact_digest 的注释）
        "digest": artifact_digest(card),
        # 可及率/差距/结构上限：唯一口径 roofline_view（ADR-001），brief 不自己除。
        "perf": _roofline_view(card),
    }


def _section_span(lines, name: str):
    """返回 (begin_idx, end_idx)（0-based，标记行本身）；缺失或不成对返回 None。"""
    b, e = BEGIN % name, END % name
    bi = [i for i, s in enumerate(lines) if s.strip() == b]
    ei = [i for i, s in enumerate(lines) if s.strip() == e]
    if len(bi) != 1 or len(ei) != 1 or ei[0] <= bi[0]:
        return None
    return bi[0], ei[0]


def insert_missing_sections(text: str) -> str:
    """老 brief 缺 `reusable` 段时**插入**一段空的（其余内容一字不动）。

    为什么需要：`brief2` 立的历史 brief 只有三对标记。加第四个 auto 区若不兼容，
    所有历史简报的 `--update` 都会报"缺标记"直接失败 —— 那就等于逼着人去手改
    每一张卡的简报，「沉淀」变成负担。

    插入位置：`summary` 的 end 之后（紧跟最强成绩，agent 读完数就看怎么用）。
    """
    lines = text.splitlines()
    if _section_span(lines, "reusable") is not None:
        return text
    span = _section_span(lines, "summary")
    if span is None:
        return text                        # summary 都没有：交给 render 报错
    bi, ei = span
    ins = ["", BEGIN % "reusable", END % "reusable"]
    out = lines[:ei + 1] + ins + lines[ei + 1:]
    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


def render(text: str, ctx: dict) -> str:
    """把 text 的四个 auto 区替换成新渲染结果。**人工区一个字节都不动。**"""
    text = insert_missing_sections(text)
    lines = text.splitlines()
    for name in SECTIONS:
        span = _section_span(lines, name)
        if span is None:
            raise ValueError("缺 auto 区标记或标记不成对：%s（%s / %s）"
                             % (name, BEGIN % name, END % name))
        bi, ei = span
        body = list(RENDERERS[name](ctx))
        # 区块前后各留一个空行：markdown 里表格后紧跟 `<!-- ... -->` 会被
        # 看成延续段落（渲染虽合法，人读起来是黏在一起的）。
        while body and not body[0].strip():
            body.pop(0)
        while body and not body[-1].strip():
            body.pop()
        lines = lines[:bi + 1] + body + lines[ei:]
    out = "\n".join(lines)
    return out + "\n" if text.endswith("\n") else out


def auto_line_count(text: str) -> int:
    """**auto 区**的行数（四对标记之间，含标记行）。

    行数上限只管这一段。人工区是人写的，机器不该因为人写得多就拒绝刷新自己那段 ——
    真卡实测（2026-12-05）：`op-moe-layer-l1` 的 brief 168 行里 150+ 行是人工区，
    `--update` 一直判 `over_limit` 拒写，简报**冻结在最后一次成功渲染的状态**。
    冻结之后往里加什么都不会到达 agent，所谓「工具产物没人用」就永远治不好。
    """
    lines = text.splitlines()
    n = 0
    for name in SECTIONS:
        span = _section_span(lines, name)
        if span is None:
            continue
        n += span[1] - span[0] + 1
    return n


def manual_sha(text: str) -> str:
    """人工区（四对 auto 标记之外）的 sha256 —— 「人工区一字不动」的机器判据。"""
    lines = text.splitlines()
    skip = set()
    for name in SECTIONS:
        span = _section_span(lines, name)
        if span is None:
            raise ValueError("缺 auto 区标记：%s" % name)
        skip.update(range(span[0], span[1] + 1))
    keep = "\n".join(s for i, s in enumerate(lines) if i not in skip)
    return hashlib.sha256(keep.encode("utf-8")).hexdigest()


def _write_atomic(path: Path, data: str) -> None:
    """原子写：同目录临时文件 + fsync + os.replace（与 persist.py 同风格）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".brief-", dir=str(path.parent))
    tmp_path = Path(tmp)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data.encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


# ════════════════════════════════════════════════════════ 入口


def resolve_card(arg: str, repo: Path) -> Path:
    raw = str(arg or "").strip()
    if not raw:
        raise ValueError("--card 不能为空")
    p = Path(raw)
    if p.is_absolute():
        cand = p
    elif "/" in raw or (os.sep and os.sep in raw):
        cand = (Path.cwd() / p).resolve()
    else:
        cand = repo / SKILLS_REL / raw
    if not cand.is_dir():
        raise ValueError("卡目录不存在：%s" % cand)
    return cand


def update_card(card_dir, repo_root=None, extra_roots=None) -> dict:
    """给 `engine/persist.py` 用的库入口：**只刷已有 brief.md 的 auto 区**。

    返回 `{"ok", "status", "path", "lines", "errors"}`，**不抛异常** —— 写回
    通道不该因为一份简报把整轮判 invalid（简报是辅助材料，不是证据）。
    `status` ∈ {"written", "no-op"}；文件不存在时 `ok=False` + `status="absent"`。
    """
    out = {"ok": True, "status": "no-op", "path": None, "lines": None, "errors": []}
    try:
        repo = Path(repo_root).resolve() if repo_root else REPO
        card = Path(card_dir)
        if not card.is_absolute():
            card = repo / card
        target = card / "knowledge" / "brief.md"
        out["path"] = str(target)
        if not target.is_file():
            out["status"] = "absent"
            out["ok"] = False
            out["errors"].append({"what": "brief", "reason": "卡里没有 knowledge/brief.md"})
            return out
        ctx = build_ctx(card, extra_roots)
        before = insert_missing_sections(_read_text(target))
        before_manual = manual_sha(before)
        after = render(before, ctx)
        out["lines"] = len(after.splitlines())
        out["auto_lines"] = auto_line_count(after)
        if manual_sha(after) != before_manual:
            out["ok"] = False
            out["status"] = "manual_changed"
            out["errors"].append({"what": "brief",
                                  "reason": "渲染改动了人工区（拒绝写入）"})
            return out
        if out["auto_lines"] > LINE_LIMIT:
            out["ok"] = False
            # **失败必须显式**：status 不能停在默认的 "no-op"（那会被读成
            # "已经是最新"）。这里如实报 "over_limit"，调用方才能区分
            # 「没变化」与「想写但写不了」。
            out["status"] = "over_limit"
            out["errors"].append({"what": "brief",
                                  "reason": "auto 区渲染出 %d 行 > 上限 %d"
                                            "（人工区 %d 行不计入上限）"
                                         % (out["auto_lines"], LINE_LIMIT,
                                            out["lines"] - out["auto_lines"])})
            return out
        if out["auto_lines"] > LINE_LIMIT - MANUAL_HEADROOM:
            out.setdefault("warnings", []).append(
                "auto 区 %d 行，距上限 %d 只剩 %d 行："
                "往 auto 区加内容前先删掉等量的旧表述"
                % (out["auto_lines"], LINE_LIMIT, LINE_LIMIT - out["auto_lines"]))
        if after != before:
            _write_atomic(target, after)
            out["status"] = "written"
    except (OSError, ValueError) as e:
        out["ok"] = False
        out["status"] = "error"
        out["errors"].append({"what": "brief", "reason": "%s: %s" % (type(e).__name__, e)})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="卡的工作简报：只刷 auto 区，人工区一字不动（沉淀 > 生成）")
    ap.add_argument("--card", required=True, help="卡名（op-xxx）或卡目录路径")
    ap.add_argument("--update", action="store_true",
                    help="只更新已有 brief.md 的 auto 区；文件不存在则报错（不新建）")
    ap.add_argument("--dry-run", action="store_true", help="只打印，不落盘")
    ap.add_argument("--json", action="store_true", help="输出机器可读摘要")
    ap.add_argument("--repo", default=None, help="仓库根（默认按本文件位置向上找）")
    ap.add_argument("--tasks-root", action="append", default=None, metavar="DIR",
                    help="题面根（可多个，可重复）。给 `<仓库>/tasks` 或它的父目录；"
                         "显式指定的优先于自动搜索链。"
                         "例：--tasks-root /workspace/toolkit-opbench/tasks")
    a = ap.parse_args(argv)

    repo = Path(a.repo).resolve() if a.repo else REPO
    try:
        card = resolve_card(a.card, repo)
    except ValueError as e:
        print("ERROR %s" % e, file=sys.stderr)
        return 2

    target = card / "knowledge" / "brief.md"
    existed = target.is_file()
    if a.update and not existed:
        print("ERROR %s 不存在：--update 只刷 auto 区，不新建。"
              "首次请不带 --update 跑一次（人工区写骨架，再由人补）。" % target,
              file=sys.stderr)
        return 2

    ctx = build_ctx(card, a.tasks_root)
    before = (insert_missing_sections(_read_text(target)) if existed
              else TEMPLATE.format(card=card.name))
    try:
        before_manual = manual_sha(before)
        after = render(before, ctx)
        after_manual = manual_sha(after)
    except ValueError as e:
        print("ERROR %s：%s" % (target, e), file=sys.stderr)
        return 2

    n_lines = len(after.splitlines())
    n_auto = auto_line_count(after)
    changed = after != before
    if after_manual != before_manual:
        print("ERROR 人工区被改动了（sha256 %s → %s）—— 这是 bug，拒绝写入"
              % (before_manual[:12], after_manual[:12]), file=sys.stderr)
        return 2
    over = n_auto > LINE_LIMIT
    if over and not a.dry_run:
        print("ERROR auto 区渲染出 %d 行 > 上限 %d 行（人工区 %d 行不计）："
              "先删 auto 区的重复表述，或把细节挪进 references/。拒绝写入。"
              % (n_auto, LINE_LIMIT, n_lines - n_auto),
              file=sys.stderr)
        return 3

    pick = ctx.get("must_beat_pick")
    if pick and pick.get("picked"):
        print("INFO must_beat 选题目录：%s（依据：%s）"
              % (pick["picked"], pick["reason"]), file=sys.stderr)
        if pick.get("hint"):
            print("      卡自己的证据指向 %s（%s）" % (pick["hint"], pick["hint_src"]),
                  file=sys.stderr)
        if len(pick.get("with_must_beat") or []) > 1:
            print("      带 must_beat 的候选 %d 道：%s"
                  % (len(pick["with_must_beat"]), pick["with_must_beat"]),
                  file=sys.stderr)

    _rp = validate_reusable(ctx)
    if _rp:
        # 渲染出了必败命令 = P0（agent 会照抄，然后卡在引擎的拒绝信息上）。
        # dry-run 也照样打，方便人工核对；**不拦写盘**（简报是辅助材料，
        # 而且修复入口在渲染器本身，不是让人手改 brief.md）。
        for _p in _rp:
            print("WARN reusable 命令门禁：%s" % _p, file=sys.stderr)

    miss = ctx.get("must_beat_miss")
    if miss:
        # **显式说清**读了几条搜索链、都没找到（便于排查；不崩、不静默）。
        print("INFO must_beat 没读到：扫了 %d 条搜索链（其中 --tasks-root %d 条）"
              "都没命中，阈值将从 best_known 推算并标注为非硬阈值。"
              % (miss["n_dirs"], miss["n_extra_roots"]), file=sys.stderr)
        for p, why in miss["tried"]:
            print("      - %s：%s" % (p, why), file=sys.stderr)
        if miss["extra_roots"]:
            print("      --tasks-root = %s" % (miss["extra_roots"],), file=sys.stderr)

    if a.json:
        print(json.dumps({
            "card": card.name, "path": str(target), "existed": existed,
            "dry_run": bool(a.dry_run), "changed": bool(changed),
            "lines": n_lines, "auto_lines": n_auto,
            "line_limit": LINE_LIMIT, "over_limit": over,
            "manual_sha256": after_manual,
            # 阈值从哪来：真硬阈值（must_beat）或推算（推算时 must_beat=null）
            "must_beat": ctx.get("must_beat"),
            "must_beat_src": (str(ctx["must_beat_src"])
                              if ctx.get("must_beat_src") else None),
            "must_beat_miss": ctx.get("must_beat_miss"),
            "counts": {"records": len(ctx["records"]), "rounds": len(ctx["rounds"]),
                       "reruns": len(ctx["reruns"]),
                       "tried": len(ctx["strategy_entries"]),
                       "variants": len(ctx["variants"])},
            # 命令门禁：reusable 区里每条 `loop.py run X` 的 X 都必须是候选 id。
            # 空列表 = 合规；非空 = 渲染出了必败命令（P0，agent 会照抄）。
            "reusable_problems": validate_reusable(ctx),
            "roofline_view": _view_json(ctx.get("perf")),
            "persisted_variants": [
                {"tag": e["tag"], "state": e["state"],
                 "candidate_id": e["candidate_id"]}
                for e in ctx["persisted_variants"]],
        }, ensure_ascii=False))
    elif a.dry_run:
        sys.stdout.write(after)
        print("--- dry-run：%d 行（上限 %d），%s"
              % (n_lines, LINE_LIMIT, "会变" if changed else "无变化"), file=sys.stderr)
    elif n_auto > LINE_LIMIT - MANUAL_HEADROOM:
        print("%s %s（%d 行：auto %d + 人工 %d；账本 %d 条 / %d 轮 / 失效路线 %d 条）"
              "\nWARN auto 区距上限 %d 只剩 %d 行：加 auto 内容前先删等量旧表述"
              % ("更新" if existed else "新建", target, n_lines, n_auto,
                 n_lines - n_auto, len(ctx["records"]), len(ctx["rounds"]),
                 len(ctx["strategy_entries"]), LINE_LIMIT,
                 LINE_LIMIT - n_auto))
    else:
        print("%s %s（%d 行：账本 %d 条 / %d 轮 / 失效路线 %d 条）"
              % ("更新" if existed else "新建", target, n_lines,
                 len(ctx["records"]), len(ctx["rounds"]), len(ctx["strategy_entries"])))

    if a.dry_run:
        return 0
    if changed or not existed:
        _write_atomic(target, after)
    return 0


if __name__ == "__main__":
    sys.exit(main())
