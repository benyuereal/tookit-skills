#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""锁「渲染来源是模板，不是硬编码」（CODE-GOV 首批落地）。

## 为什么需要这道测试

这次治理把三类硬编码渲染搬到了 `playbooks/*.yaml` + `prompts/renders/*.md`：

  1. `blocked.RULES / _GENERIC`   的 69 条五字段文案（B 类）
  2. `common._fix_steps`          的 11 分支 if/elif 修法表（B 类）
  3. `plan.plans`                 的 4 处 distill 命令拼装（C 类）

搬完最容易发生的退化是**「模板只是摆设」**：代码里留一份 fallback 字面量、
或者读表失败静默退回硬编码 —— 测试照样绿，治理等于没做。所以本文件不只
比对输出，还**证明数据流向**：

  · 改模板 → 输出**必须**变（说明模板真被读，不是装饰）
  · 删模板 → **必须**抛错（说明没有静默 fallback 到旧字面量）
  · 源码里**不许**再出现那些文案（说明硬编码真的搬走了）

前两条是变异验证（mutation），第三条是静态守卫。

## 逐字节不变的部分归谁

「输出与治理前逐字节一致」由 char 快照（`test_characterization.py`）与
`updates/CODE-GOV-REPORT.md` 里的 before/after 对账脚本负责；本文件负责
**机制**（模板是不是真来源）+ **表结构**（schema/数量/sha256 冻结）。
两者互补：没有 char 快照，机制对但文案改了查不出；没有本文件，文案对但
模板可以悄悄变成死数据。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
OPS = REPO / "Plugins" / "ops"
ENGINE = OPS / "engine"
PLAYBOOKS = OPS / "playbooks"
RENDERS = OPS / "prompts" / "renders"

for _p in (str(ENGINE), str(OPS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


PB = _load("_rt_playbooks", PLAYBOOKS / "__init__.py")
BLOCKED = _load("_rt_blocked", ENGINE / "plan" / "blocked.py")
COMMON = _load("_rt_common", ENGINE / "plan" / "common.py")


def _sha(obj) -> str:
    blob = json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=1)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _table(name):
    return yaml.safe_load((PLAYBOOKS / ("%s.yaml" % name)).read_text(encoding="utf-8"))


# ── 1. 表本身：schema / 数量 / sha256 冻结 ────────────────────────────────
def test_blocked_rules_table_is_byte_frozen():
    """文案表结构与内容冻结：任何无意的改动立刻红。

    sha256 写进 YAML 头部注释（`# sha256:`），生成 side 与校验 side 同源；
    这里再算一遍，防「YAML 被改但注释没同步」。
    """
    doc = _table("blocked_rules")
    assert doc["schema"] == 1
    assert len(doc["rules"]) == 69, "五字段文案条数变了：%d" % len(doc["rules"])
    assert set(doc["generic"]) == {"threshold", "how_to_satisfy", "retry_hint"}
    for rid, spec in doc["rules"].items():
        assert set(spec) <= {"threshold", "how_to_satisfy", "retry_hint"}, rid
        assert spec.get("how_to_satisfy") or spec.get("threshold"), rid
    head = (PLAYBOOKS / "blocked_rules.yaml").read_text(encoding="utf-8")
    frozen = [ln.split(":", 1)[1].strip() for ln in head.splitlines()
              if ln.startswith("# sha256:")][0]
    assert _sha(doc) == frozen, (
        "文案表内容与头部 `# sha256:` 不一致 —— 改了表就要同步那一行。\n"
        "新值：%s" % _sha(doc))


def test_fix_steps_table_is_byte_frozen():
    doc = _table("fix_steps")
    assert doc["schema"] == 1
    assert len(doc["rules"]) == 10, "修法条数变了：%d" % len(doc["rules"])
    ids = [r["id"] for r in doc["rules"]]
    assert len(ids) == len(set(ids)), "rule id 重复：%r" % ids
    for rule in doc["rules"]:
        assert rule["match_any"], rule["id"]
        assert isinstance(rule["step"], str) and rule["step"].strip(), rule["id"]
        # step 必须是**渲染文案**（中文），不是占位/空话
        assert any("\u4e00" <= ch <= "\u9fff" for ch in rule["step"]), rule["id"]
    head = (PLAYBOOKS / "fix_steps.yaml").read_text(encoding="utf-8")
    frozen = [ln.split(":", 1)[1].strip() for ln in head.splitlines()
              if ln.startswith("# sha256:")][0]
    assert _sha(doc) == frozen


def test_commands_table_has_distill_template():
    doc = _table("commands")
    tpl = doc["distill_card"]
    assert tpl == "python3 -I {{distill}} --card {{card}}", tpl
    head = (PLAYBOOKS / "commands.yaml").read_text(encoding="utf-8")
    frozen = [ln.split(":", 1)[1].strip() for ln in head.splitlines()
              if ln.startswith("# sha256:")][0]
    assert _sha(doc) == frozen


# ── 2. 数据流：改模板 → 输出变；删模板 → 炸（不许静默 fallback）──────────
def test_blocked_text_comes_from_playbook(tmp_path, monkeypatch):
    """变异：改 YAML 里的 how_to_satisfy → `entry()` 输出必须跟着变。

    如果代码里还留着旧字面量当 fallback，这里会拿到旧文案而失败。
    """
    base = tmp_path / "pb"
    shutil.copytree(PLAYBOOKS, base,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    doc = yaml.safe_load((base / "blocked_rules.yaml").read_text(encoding="utf-8"))
    marker = "变异标记-CODGOV-9f3a"
    doc["generic"]["how_to_satisfy"] = marker
    doc["rules"]["gate.language"]["how_to_satisfy"] = marker
    (base / "blocked_rules.yaml").write_text(
        yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    monkeypatch.setenv("OPS_PLAYBOOKS_ROOT", str(base))

    mutated = _load("_rt_blocked_mut", ENGINE / "plan" / "blocked.py")
    assert mutated._GENERIC["how_to_satisfy"] == marker
    assert mutated.RULES["gate.language"]["how_to_satisfy"] == marker
    item = mutated.entry("gate.language", current="x")
    assert item["how_to_satisfy"] == marker
    # 未知 rule_id 走 generic —— 同样来自表
    unknown = mutated.entry("gate.never_seen_before", current="y")
    assert unknown["how_to_satisfy"] == marker


def test_fix_steps_come_from_playbook(tmp_path, monkeypatch):
    """变异：改 YAML 里某条 step → `_fix_steps` 输出必须跟着变。"""
    base = tmp_path / "pb"
    shutil.copytree(PLAYBOOKS, base,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    doc = yaml.safe_load((base / "fix_steps.yaml").read_text(encoding="utf-8"))
    marker = "变异修法-CODGOV-9f3a"
    for rule in doc["rules"]:
        if rule["id"] == "cost_account":
            rule["step"] = marker
    (base / "fix_steps.yaml").write_text(
        yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    monkeypatch.setenv("OPS_PLAYBOOKS_ROOT", str(base))

    mutated = _load("_rt_common_mut", ENGINE / "plan" / "common.py")
    assert mutated._fix_steps(["缺 cost_account"]) == [marker]


def test_distill_command_comes_from_playbook(tmp_path, monkeypatch):
    """变异：改命令模板 → `_distill_cmd` 输出必须跟着变（含 shlex 转义语义）。"""
    base = tmp_path / "pb"
    shutil.copytree(PLAYBOOKS, base,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    doc = yaml.safe_load((base / "commands.yaml").read_text(encoding="utf-8"))
    doc["distill_card"] = "XY {{distill}} --card {{card}}"
    (base / "commands.yaml").write_text(
        yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    monkeypatch.setenv("OPS_PLAYBOOKS_ROOT", str(base))
    assert PB.command("distill_card", distill="/d.py", card="a b") == \
        "XY /d.py --card 'a b'"


@pytest.mark.parametrize("name,fn", [
    ("blocked_rules", lambda pb: pb.table("blocked_rules")),
    ("fix_steps", lambda pb: pb.table("fix_steps")),
    ("commands", lambda pb: pb.table("commands")),
])
def test_missing_table_raises_not_silent(tmp_path, monkeypatch, name, fn):
    """删表 → 必须抛 PlaybookError。静默退回空表 = 文案全丢，比崩更糟。"""
    empty = tmp_path / ("empty_%s" % name)
    empty.mkdir()
    monkeypatch.setenv("OPS_PLAYBOOKS_ROOT", str(empty))
    with pytest.raises(PB.PlaybookError):
        fn(PB)


def test_missing_text_template_raises(tmp_path, monkeypatch):
    base = tmp_path / "pb"
    shutil.copytree(PLAYBOOKS, base,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    monkeypatch.setenv("OPS_PLAYBOOKS_ROOT", str(base))
    with pytest.raises(PB.PlaybookError):
        PB.text("no_such_render_ever")


def test_render_requires_all_keys():
    """`{{k}}` 缺键必须炸 —— 不许像宽松渲染器那样静默变空串。"""
    with pytest.raises(PB.PlaybookError):
        PB.command("distill_card", distill="/d.py")   # 少 card


# ── 3. 静态守卫：文案真的搬出了 .py ──────────────────────────────────────
_BLOCKED_PROBES = (
    "按 next --json 的 cmd / upstream 补齐上游产物",     # _GENERIC
    "把题面两件套放进卡目录：definition.json",            # task.spec_missing
    "HIP 路已封" ,                                       # gate.language（代码里也该没有）
    "先执行 next --json 的 `cmd`（它就是补上游的操作）",   # task.upstream_missing
)

_FIX_PROBES = (
    "在 `_common.py` 里实现 build_inputs()（按 shapes.yaml 造输入）",
    "补该卡的 `bench/ab.py` 适配器（缺它没有测量入口）",
    "给已 adopted 的候选补 `done_when`（一条能裁决的命令）",
)


def test_blocked_py_no_longer_hardcodes_copy():
    """`plan/blocked.py` 里不该再有那些五字段文案（它们在 YAML 里）。

    只查**文案**，不查 rule_id / 判据 —— 判据留在代码里是设计（A 类）。
    """
    src = (ENGINE / "plan" / "blocked.py").read_text(encoding="utf-8")
    leaked = [p for p in _BLOCKED_PROBES if p in src]
    assert not leaked, "这些文案还硬编码在 blocked.py（应搬去 playbooks/）：%r" % leaked
    # 也不该再有没人用的 _GENERIC/RULES dict 字面量（只剩 dict(...) 一行拷贝）
    assert src.count('"how_to_satisfy": (') <= 2, "疑似残留字面量块"


def test_common_py_no_longer_hardcodes_fix_steps():
    src = (ENGINE / "plan" / "common.py").read_text(encoding="utf-8")
    leaked = [p for p in _FIX_PROBES if p in src]
    assert not leaked, "这些修法文案还硬编码在 common.py：%r" % leaked
    body = src.split("def _fix_steps", 1)[1].split("\ndef ", 1)[0]
    assert "elif " not in body, "`_fix_steps` 里还有 elif 链（应走表驱动）"
    assert "for rule in" in body, "`_fix_steps` 没在读表"


def test_plans_py_no_longer_repeats_distill_literal():
    """distill 命令字面量原来抄 4 遍；现在只允许出现在 YAML + 帮助函数里。"""
    src = (ENGINE / "plan" / "plans.py").read_text(encoding="utf-8")
    assert src.count('"python3 -I %s --card %s"') == 0, \
        "命令字面量还在 plans.py 里重复（应走 playbooks/commands.yaml）"
    assert src.count("_distill_cmd(") >= 5, "4 个调用点 + 1 个定义"


# ── 4. 渲染器本身：语法与边界 ────────────────────────────────────────────
def test_renderer_optional_line_semantics():
    """`{{?key}}` = 行级开关；空/缺失 → 整行消失（含换行），非空 → 保留。"""
    tpl = PB.template("blocked_item")
    assert "{{?threshold}}" in tpl
    out = PB.text("blocked_item", indent="  ", rule_id="r", how_to_satisfy="h",
                  threshold="", current=None, retry_hint="R")
    assert "阈值" not in out and "当前" not in out
    assert "重试：R" in out
    assert out.endswith("\n"), "行级开关不许吃掉末行换行"


def test_renderer_quotes_only_commands():
    """`command()` 走 shlex（可粘贴）；`text()` 不转义（是文案不是命令）。"""
    assert PB.command("distill_card", distill="/d.py", card="a b") == \
        "python3 -I /d.py --card 'a b'"
    assert PB.text("blocked_more", indent="", rest=2).strip().startswith("（另有 2 条")


def test_renderer_tables_listing():
    assert set(PB.tables()) >= {"blocked_rules", "fix_steps", "commands"}
