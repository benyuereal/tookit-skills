from __future__ import annotations

import pytest

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

def test_four_commands_rc_zero(card_factory, loop_cli):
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

def test_status_json_schema(card_factory, loop_cli, schema):
    card = card_factory("runnable")
    rc, doc = loop_cli.json(card, "status", "--json")
    assert rc == 0
    schema.keys(doc, ["card", "next", "candidates", "records", "knowledge",
                      "brief", "directions", "best"], "status --json")
    schema.type(doc, "card", str, "status --json")
    assert doc["card"] == "op-e2e"
    schema.keys(doc["next"], ["action", "reason", "cmd"], "status --json.next")
    schema.type(doc["next"], "action", str, "status --json.next")
    schema.type(doc["next"], "reason", str, "status --json.next")
    schema.type(doc["next"], "cmd", str, "status --json.next")
    for sect, keys in (("candidates", ["pending", "proposed", "refuted", "stalled"]),
                       ("records", ["total", "rounds", "reruns"])):
        schema.keys(doc[sect], keys, "status --json.%s" % sect)
        for k in keys:
            schema.type(doc[sect], k, int, "status --json.%s" % sect)
            assert doc[sect][k] >= 0, "status --json.%s.%s 不能为负" % (sect, k)
    assert doc["candidates"]["pending"] == 1
    assert doc["records"]["total"] == 0
    assert isinstance(doc["directions"], dict) and doc["directions"], \
        "directions 不能为空（夹具声明了 2 个方向）"
    for name, info in doc["directions"].items():
        assert isinstance(name, str) and name
        schema.keys(info, ["refutes", "exhausted"], "status --json.directions[%s]" % name)
        schema.type(info, "refutes", int, "status --json.directions[%s]" % name)
        schema.type(info, "exhausted", bool, "status --json.directions[%s]" % name)
    for key in ("knowledge", "best"):
        assert isinstance(doc[key], dict), "status --json.%s 应为 dict" % key
        for shape, item in doc[key].items():
            assert isinstance(shape, str)
            assert isinstance(item, dict), "status --json.%s[%s] 应为 dict" % (key, shape)
    assert doc["brief"] is None or isinstance(doc["brief"], str)
_NEXT_REQUIRED = [
    "card", "action", "task_type", "reason", "why", "cmd",
    "upstream", "downstream", "blocked_by", "detail",
    "n_records", "n_claimable", "n_pending", "n_proposed", "n_refuted",
]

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
    assert doc["task_type"] == "ab_test"
    assert doc["action"] == "run"
    assert "run" in doc["cmd"], "ab_test 的 cmd 必须是一条真能跑的 run 命令：%r" % doc["cmd"]
    schema.type(doc, "detail", dict, "next --json")
    detail = doc["detail"]
    assert isinstance(detail.get("required_actions"), list), \
        "detail.required_actions 必须存在且为 list（plan._attach_required_actions 契约）"
    for item in detail["required_actions"]:
        assert isinstance(item, dict) and isinstance(item.get("kind"), str), \
            "required_actions 每条必须有字符串 kind：%r" % (item,)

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
    card = card_factory("runnable")
    proc = loop_cli.run(card, "queue")
    assert proc.returncode == 0, (
        "queue 人读路径 rc=%r\nstdout=%r\nstderr=%r"
        % (proc.returncode, proc.stdout[-1200:], proc.stderr[-1200:]))
    assert "待做" in proc.stdout, "queue 输出缺少「待做」段"
    assert "impl-fuse" in proc.stdout, "queue 输出没有列出待做候选"

def test_read_commands_do_not_write_ledger(card_factory, loop_cli):
    card = card_factory("runnable")
    for args in (("status", "--json"), ("next", "--json"), ("queue",),
                 ("toolbox", "--all")):
        assert loop_cli.run(card, *args).returncode == 0
    records = sorted((card / "runs" / "loop").glob("*.jsonl")) \
        if (card / "runs" / "loop").is_dir() else []
    assert records == [], "只读命令写出了账本记录：%r" % ([str(p) for p in records],)
    rc, doc = loop_cli.json(card, "status", "--json")
    assert rc == 0
    assert doc["records"]["total"] == 0

def test_toolbox_all_entries_exist(card_factory, loop_cli):
    card = card_factory("runnable")
    proc = loop_cli.run(card, "toolbox", "--all")
    assert proc.returncode == 0, (
        "toolbox --all rc=%r\nstdout=%r\nstderr=%r"
        % (proc.returncode, proc.stdout[-1200:], proc.stderr[-1200:]))
    out = proc.stdout
    assert "工具清单" in out, "toolbox --all 输出缺少「工具清单」标题"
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

pytestmark = pytest.mark.integration
