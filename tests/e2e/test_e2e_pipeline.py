# -*- coding: utf-8 -*-
"""E2E-1 · 临时卡上的全链路冒烟（无 GPU）。

## 守什么

agent 起手第一屏就是这几条命令（`status` / `next` / `queue` / `toolbox`）；
任何一条在这张干净临时卡上 rc≠0，agent 会先去修引擎而不是干活。

1. `status --json` / `next --json` / `queue` / `toolbox --all` **rc=0**；
2. 三条 `--json` 的末行是合法 JSON，且调用方实际消费的字段/类型存在
   （AUDIT-STRUCTURE S2/S3 的机器契约）；
3. `toolbox --all` 里每条工具的 `文件` 路径**真实存在** ——
   2026-12-03 路径基准事故的回归（工具清单给了 agent 一条跑不通的命令）。

## 不守什么

- 数字对不对（E2E-3 交付物链管）；
- 真跑 `loop.py run`（`test_e2e_gpu.py`，`gpu` marker，默认不跑）。

## 纪律

- 卡在 `tmp_path` 里现造（`make_card("runnable")`），**不碰仓库真实卡/账本**；
- 全程无 GPU、无网络、不进付费链。
"""
from __future__ import annotations

from pathlib import Path

#: 仓库根：tests/e2e/test_e2e_pipeline.py -> parents[0]=tests/e2e, [2]=仓库根
REPO = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# ① 四条命令 rc=0
# ---------------------------------------------------------------------------

def test_four_commands_rc_zero(card_factory, loop_cli):
    """干净临时卡（分析齐 + 一条可跑候选）上四条命令全部 rc=0。"""
    card = card_factory("runnable")
    commands = [
        ("status", "--json"),
        ("next", "--json"),
        ("queue",),
        ("toolbox", "--all"),
    ]
    for args in commands:
        proc = loop_cli.run(card, *args)
        assert proc.returncode == 0, (
            "`loop.py %s` rc=%r（应为 0）\nstdout=%r\nstderr=%r"
            % (" ".join(args), proc.returncode,
               proc.stdout[-1500:], proc.stderr[-1500:]))


# ---------------------------------------------------------------------------
# ② status --json 契约
# ---------------------------------------------------------------------------

def test_status_json_schema(card_factory, loop_cli, schema):
    card = card_factory("runnable")
    rc, doc = loop_cli.json(card, "status", "--json")
    assert rc == 0
    schema.keys(doc, ["card", "next", "candidates", "records", "knowledge",
                      "brief", "directions", "best"], "status --json")
    schema.type(doc, "card", str, "status --json")
    assert doc["card"] == "op-e2e"

    # next：status 第一屏的「下一步」（人读摘要，不含完整 plan）
    schema.keys(doc["next"], ["action", "reason", "cmd"], "status --json.next")
    schema.type(doc["next"], "action", str, "status --json.next")
    schema.type(doc["next"], "reason", str, "status --json.next")
    schema.type(doc["next"], "cmd", str, "status --json.next")

    # candidates / records：四个计数器都是 int（负数 = 引擎 bug）
    for sect, keys in (("candidates", ["pending", "proposed", "refuted", "stalled"]),
                       ("records", ["total", "rounds", "reruns"])):
        schema.keys(doc[sect], keys, "status --json.%s" % sect)
        for k in keys:
            schema.type(doc[sect], k, int, "status --json.%s" % sect)
            assert doc[sect][k] >= 0, "status --json.%s.%s 不能为负" % (sect, k)
    assert doc["candidates"]["pending"] == 1
    assert doc["records"]["total"] == 0

    # directions：方向预算表（每个方向有状态与证伪次数）
    assert isinstance(doc["directions"], dict) and doc["directions"], \
        "directions 不能为空（夹具声明了 2 个方向）"
    for name, info in doc["directions"].items():
        assert isinstance(name, str) and name
        schema.keys(info, ["refutes", "exhausted"], "status --json.directions[%s]" % name)
        schema.type(info, "refutes", int, "status --json.directions[%s]" % name)
        schema.type(info, "exhausted", bool, "status --json.directions[%s]" % name)

    # knowledge / best：无历史时为空 dict，有历史时必须是「形状 → 明细」
    for key in ("knowledge", "best"):
        assert isinstance(doc[key], dict), "status --json.%s 应为 dict" % key
        for shape, item in doc[key].items():
            assert isinstance(shape, str)
            assert isinstance(item, dict), "status --json.%s[%s] 应为 dict" % (key, shape)
    # brief 是字符串或 null（没有简报时 loop 渲染「无」）
    assert doc["brief"] is None or isinstance(doc["brief"], str)


# ---------------------------------------------------------------------------
# ③ next --json 契约（本轮必做动作的机器字段）
# ---------------------------------------------------------------------------

#: 调用方实际消费的顶层字段（`plan/decisions.py` 文档串列出的老+新字段）
_NEXT_REQUIRED = [
    "card", "action", "task_type", "reason", "why", "cmd",
    "upstream", "downstream", "blocked_by", "detail",
    "n_records", "n_claimable", "n_pending", "n_proposed", "n_refuted",
]

#: 老字段 action 是 task_type 的兼容别名（见 plan/decisions.py 文档串）
_ACTION_ALIAS = {"ab_test": "run", "direction": "explore", "deliver": "report"}


def test_next_json_schema(card_factory, loop_cli, schema):
    card = card_factory("runnable")
    rc, doc = loop_cli.json(card, "next", "--json")
    assert rc == 0
    schema.keys(doc, _NEXT_REQUIRED, "next --json")
    schema.type(doc, "card", str, "next --json")
    assert doc["card"] == "op-e2e"
    schema.type(doc, "task_type", str, "next --json")
    assert doc["task_type"] in (
        "card", "analyze", "direction", "implement", "ab_test", "ablate", "isa",
        "paired", "claim", "promote", "deliver", "sediment", "stop", "fix"), \
        "task_type 不在 12 类 + 异常分支里：%r" % doc["task_type"]
    # 兼容别名：老调用方只认 action
    assert doc["action"] == _ACTION_ALIAS.get(doc["task_type"], doc["task_type"]), (
        "action 与 task_type 的别名契约不符：%r vs %r"
        % (doc["action"], doc["task_type"]))
    for key in ("reason", "why"):
        schema.type(doc, key, str, "next --json")
        assert doc[key].strip(), "next --json.%s 不能为空（必须可解释）" % key
    schema.type(doc, "cmd", str, "next --json")
    for key in ("upstream", "downstream", "blocked_by"):
        schema.list_of(doc, key, str, "next --json")
    for key in ("n_records", "n_claimable", "n_pending", "n_proposed", "n_refuted"):
        schema.type(doc, key, int, "next --json")
        assert doc[key] >= 0
    # 夹具状态：一条可跑候选 → ab_test（变体已实现）且 action=run
    assert doc["task_type"] == "ab_test"
    assert doc["action"] == "run"
    assert "run" in doc["cmd"], "ab_test 的 cmd 必须是一条真能跑的 run 命令：%r" % doc["cmd"]

    # detail：机器清单位于 detail.required_actions（Stop 钩子对账用）
    schema.type(doc, "detail", dict, "next --json")
    detail = doc["detail"]
    assert isinstance(detail.get("required_actions"), list), \
        "detail.required_actions 必须存在且为 list（plan._attach_required_actions 契约）"
    for item in detail["required_actions"]:
        assert isinstance(item, dict) and isinstance(item.get("kind"), str), \
            "required_actions 每条必须有字符串 kind：%r" % (item,)


# ---------------------------------------------------------------------------
# ④ queue --json 契约 / queue 人读路径 rc=0
# ---------------------------------------------------------------------------

def test_queue_json_schema(card_factory, loop_cli, schema):
    card = card_factory("runnable")
    rc, doc = loop_cli.json(card, "queue", "--json")
    assert rc == 0
    schema.keys(doc, ["directions", "candidates", "stalled", "refuted"],
                "queue --json")
    assert isinstance(doc["directions"], dict) and doc["directions"]
    for name, info in doc["directions"].items():
        schema.keys(info, ["refutes", "status", "exhausted"],
                    "queue --json.directions[%s]" % name)
    schema.list_of(doc, "candidates", dict, "queue --json")
    schema.list_of(doc, "stalled", dict, "queue --json")
    schema.list_of(doc, "refuted", dict, "queue --json")
    assert len(doc["candidates"]) == 1
    cand = doc["candidates"][0]
    schema.keys(cand, ["id", "priority", "direction", "status", "variant",
                       "ran", "fails"], "queue --json.candidates[0]")
    assert cand["id"] == "impl-fuse"
    assert cand["status"] == "pending"
    assert cand["direction"] == "fusion-boundary"
    assert cand["ran"] is False and cand["fails"] == 0


def test_queue_human_path_rc_zero(card_factory, loop_cli):
    """没有人读路径抛异常 / 因为 caveat 误判 rc≠0（干净夹具不该有 caveat）。"""
    card = card_factory("runnable")
    proc = loop_cli.run(card, "queue")
    assert proc.returncode == 0, (
        "queue 人读路径 rc=%r\nstdout=%r\nstderr=%r"
        % (proc.returncode, proc.stdout[-1200:], proc.stderr[-1200:]))
    assert "待做" in proc.stdout, "queue 输出缺少「待做」段"
    assert "impl-fuse" in proc.stdout, "queue 输出没有列出待做候选"


# ---------------------------------------------------------------------------
# ④' 只读命令不写账本（E2E 不该污染证据链）
# ---------------------------------------------------------------------------

def test_read_commands_do_not_write_ledger(card_factory, loop_cli):
    """`status`/`next`/`queue`/`toolbox` 可以建空的 `runs/loop/`（engine 的约定），
    但**不能落任何记录** —— 证据必须来自真跑，不能来自「看了一眼」。"""
    card = card_factory("runnable")
    for args in (("status", "--json"), ("next", "--json"), ("queue",),
                 ("toolbox", "--all")):
        assert loop_cli.run(card, *args).returncode == 0
    # 账本记录：临时卡的 runs/loop/*.jsonl 必须为空
    records = sorted((card / "runs" / "loop").glob("*.jsonl")) \
        if (card / "runs" / "loop").is_dir() else []
    assert records == [], "只读命令写出了账本记录：%r" % ([str(p) for p in records],)
    # 状态视图里的 records.total 也必须是 0
    rc, doc = loop_cli.json(card, "status", "--json")
    assert rc == 0
    assert doc["records"]["total"] == 0


# ---------------------------------------------------------------------------
# ⑤ toolbox --all：工具清单里的路径必须真实存在（路径基准事故回归）
# ---------------------------------------------------------------------------

def test_toolbox_all_entries_exist(card_factory, loop_cli):
    card = card_factory("runnable")
    proc = loop_cli.run(card, "toolbox", "--all")
    assert proc.returncode == 0, (
        "toolbox --all rc=%r\nstdout=%r\nstderr=%r"
        % (proc.returncode, proc.stdout[-1200:], proc.stderr[-1200:]))
    out = proc.stdout
    assert "工具清单" in out, "toolbox --all 输出缺少「工具清单」标题"
    # 每条工具形如：id / 什么时候用 / 适用状态 / 文件      ：path / 命令…
    #
    # 「文件」字段有三种合法形态，只有第三种是**可直接复制的仓库路径**：
    #   ① `(engine 内建)`           —— 工具实现就在 engine 里，没有独立脚本
    #   ② `{card}/kernels/x.py`     —— 卡内模板，运行期才渲染成真实路径
    #   ③ `a.py + b.py`             —— 一个工具由多个文件组成（都要在）
    # 这里只校验 ③ 的每一段（② 在临时卡里没有对应文件，不归本测试管）。
    rel_paths = []
    for line in out.splitlines():
        s = line.strip()
        if not s.startswith("文件") or "：" not in s:
            continue
        raw = s.split("：", 1)[1].strip()
        if not raw or raw.startswith("(") or "{card}" in raw:
            continue
        for part in raw.split(" + "):
            part = part.strip()
            if part and not part.startswith("(") and "{card}" not in part:
                rel_paths.append(part)
    assert len(rel_paths) >= 10, (
        "toolbox --all 应列出 ≥10 条可复制的仓库脚本路径，实际 %d 条：%r"
        % (len(rel_paths), rel_paths))
    missing = [rel for rel in rel_paths if not (REPO / rel).is_file()]
    assert not missing, (
        "toolbox 注册的路径在仓库里不存在（agent 复制即失败）：%r" % missing)
