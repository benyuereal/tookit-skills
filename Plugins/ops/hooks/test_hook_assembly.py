#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""L2 · 装配验证 —— settings / plugin hooks / 工具白名单 / 知识库是否真的接上了。

不调模型、不需要 GPU / API key，秒级。被测对象是「装配」，不是判定逻辑
（那归 L0/L1），这里只回答四件事 ——

  ① `arms/c.py::stage_files()` 生成的 `.claude/settings.local.json` 里：
     `enabledPlugins` 启用了 ops，且 `extraKnownMarketplaces` 指向**本臂 cwd 里的
     `skill/` 副本**（2026-12-02 旧副本污染修复：之前全局 settings 指向
     `/tmp/opbench-skill` 那份 12-01 拷贝，SessionStart 注入旧引擎路径）；
     同时 settings 里**不许再挂 hooks** —— PreToolUse 只该有插件自带的那一个；
  ② 拷贝进 cwd 的插件里，`hooks/hooks.json` 的 PreToolUse **有且只有一个**
     hook，指向存在的 `hooks/ops_gate.py`；`gate_check.py` 必须已不存在；
  ③ `harness/launch.py` 的 `ALLOWED_TOOLS` 真的注册了 `"Skill"`（并且真的传给了
     CLI）—— 少了它，168 个 SKILL.md 一个都不可达（2026-12-02 根因）；
  ④ 装配出来的 hook 真能拦住违规命令（不是「配置里有个字符串」而已）。

跨仓库说明：装配代码在 toolkit-opbench 的 `harness/arms/c.py`（三臂执行器），
本仓库不复制它，按 `OPBENCH_ROOT` 或同级目录定位。找不到就让测试红，
**不 skip** —— 装配缺了是事故，不是「环境不支持」。

**变异验证**：每个断言都写成了可单测的纯函数（`_assert_*`），测试里先证明
「真实产物能通过」，再把产物故意改坏（删 hooks、改 matcher、加第二个 hook、
去掉 Skill…），断言助手必须抛 AssertionError。这样才证明它真会红 —— 且不碰
仓库里的真实文件。
"""
import ast
import copy
import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import pytest

HOOKS_DIR = Path(__file__).resolve().parent          # Plugins/ops/hooks
REPO = HOOKS_DIR.parents[2]                          # 仓库根（tookit-skills）
OPS_GATE = HOOKS_DIR / "ops_gate.py"
GATE_CHECK = HOOKS_DIR / "gate_check.py"             # 历史遗留：必须已删除

BENCH_CMD = "python3 Plugins/ops/skills/op-gemm-bf16/bench/ab.py"
BENIGN_CMD = "ls -la"


# ──────────────────────────── 定位 / 加载被测装配代码 ────────────────────────────

def _locate_opbench():
    """定位 toolkit-opbench 仓库（三臂执行器所在）。

    顺序：$OPBENCH_ROOT → 本仓库的同级目录 → /workspace/toolkit-opbench。
    全找不到就让测试红，不 skip。
    """
    candidates = []
    env = os.environ.get("OPBENCH_ROOT")
    if env:
        candidates.append(Path(env))
    candidates.append(REPO.parent / "toolkit-opbench")
    candidates.append(Path("/workspace/toolkit-opbench"))
    for root in candidates:
        if (root / "harness" / "arms" / "c.py").is_file():
            return root
    raise AssertionError(
        "找不到 toolkit-opbench（harness/arms/c.py 是装配代码的宿主）。"
        "把 OPBENCH_ROOT 指过去即可。试过：%r" % [str(c) for c in candidates])


def _load_arm_c(opbench: Path):
    """按文件路径加载 arms/c.py（不是 Python 包，只能 spec 加载）。"""
    path = opbench / "harness" / "arms" / "c.py"
    spec = importlib.util.spec_from_file_location("opbench_arm_c_under_test",
                                                  str(path))
    assert spec is not None and spec.loader is not None, "无法加载 %s" % path
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _candidates_yaml(extra=""):
    return ("- id: base-1\n  direction: baseline\n  expect: 首轮基线\n" + extra)


def _write_card(card: Path, roofline=None, tag="opt-1", direction="optimization"):
    """造一张卡：candidates.yaml + 可选 roofline.json。"""
    card.mkdir(parents=True, exist_ok=True)
    (card / "candidates.yaml").write_text(
        _candidates_yaml("- id: %s\n  direction: %s\n  expect: 优化\n"
                         % (tag, direction)),
        encoding="utf-8")
    if roofline is not None:
        (card / "roofline.json").write_text(
            json.dumps(roofline, ensure_ascii=False), encoding="utf-8")
    return card


# ──────────────────────────── 被测断言函数（可单独做变异） ────────────────────────────

def _load_hooks_json(plugin_root: Path) -> dict:
    path = plugin_root / "hooks" / "hooks.json"
    assert path.is_file(), "插件里没有 hooks/hooks.json —— 时程 hook 一个都不会触发"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), "hooks.json 不是 JSON 对象"
    return data


def _pretooluse_entries(hooks_json: dict) -> list:
    """展开 hooks.json 里所有 PreToolUse 条目 → [(matcher, entry), ...]。"""
    hooks = hooks_json.get("hooks")
    assert isinstance(hooks, dict), (
        "hooks.json 里没有 hooks 段 —— PreToolUse 门禁没有机制保证")
    groups = hooks.get("PreToolUse")
    assert isinstance(groups, list) and groups, (
        "PreToolUse 为空 —— 测量/流程规矩没有任何机制保证")
    out = []
    for group in groups:
        assert isinstance(group, dict), "PreToolUse 组不是对象"
        for entry in group.get("hooks") or []:
            out.append((group.get("matcher"), entry))
    assert out, "PreToolUse 组里没有任何 hook 条目"
    return out


def _expand_plugin_root(command: str, plugin_root: Path) -> str:
    """把 hook command 里的 ${CLAUDE_PLUGIN_ROOT} 展开成插件根（Claude Code 的行为）。"""
    return command.replace("${CLAUDE_PLUGIN_ROOT}", str(plugin_root))


def _assert_single_pretooluse_hook(hooks_json: dict, plugin_root: Path) -> Path:
    """断言「PreToolUse 只有一个 hook，matcher 含 Bash，指向存在的 ops_gate.py」。

    2026-12-02 之前这里有两个 hook（gate_check + ops_gate 同时 fire），
    合并后只允许一个 —— 这条断言就是防回潮。
    """
    entries = _pretooluse_entries(hooks_json)
    assert len(entries) == 1, (
        "PreToolUse 只该有 1 个 hook（ops_gate），实际 %d 个：%r"
        % (len(entries), [m for m, _ in entries]))
    matcher, entry = entries[0]
    assert isinstance(matcher, str) and "Bash" in matcher.split("|"), (
        "matcher 必须覆盖 Bash（实际 %r）：否则 agent 用 Bash 跑 bench 时 hook 不触发"
        % (matcher,))
    assert isinstance(entry, dict), "hook 条目不是对象"
    command = _expand_plugin_root(str(entry.get("command") or ""), plugin_root)
    assert command.strip(), "hook 条目没有可执行的 command"
    parts = shlex.split(command)
    assert parts and "python3" in shlex.split(command)[0], (
        "hook command 要用 python3 解释执行：%r" % command)
    script = Path(parts[-1])
    assert script.is_absolute(), "hook command 里的脚本路径必须是绝对路径：%r" % script
    assert script.is_file(), (
        "hook command 指向的脚本不存在：%s —— 该 hook 在 Claude Code 启动时"
        "直接失败/被忽略" % script)
    assert script.name == "ops_gate.py", "hook 指向的不是 ops_gate.py：%s" % script
    return script


def _assert_single_pre_tool_use_hook_never_two(plugin_root: Path) -> dict:
    """生产侧的 hooks.json 必须只有一个 PreToolUse hook（防两 hook 并存的回潮）。"""
    return _load_hooks_json(plugin_root)


def _assert_marketplace_points_at_arm_copy(settings: dict, cwd) -> Path:
    """断言 marketplace 声明指向本臂 cwd 里的 skill 副本（不是全局旧副本）。"""
    marketplaces = settings.get("extraKnownMarketplaces")
    assert isinstance(marketplaces, dict) and marketplaces, (
        "settings 没有声明 extraKnownMarketplaces —— 会回落到全局 marketplace"
        "（2026-12-02 实测回落到了 /tmp/opbench-skill 旧副本）")
    mp = marketplaces.get("dcu-toolkit-marketplace")
    assert isinstance(mp, dict), "缺少 dcu-toolkit-marketplace 的声明"
    src = mp.get("source") or {}
    assert src.get("source") == "directory", (
        "marketplace source 必须是 directory（实际 %r）" % (src.get("source"),))
    path = Path(str(src.get("path") or ""))
    assert path.is_absolute(), "marketplace 路径必须是绝对路径（cwd 会被 chdir 影响）"
    expected = Path(cwd) / "skill"
    assert path == expected, (
        "marketplace 必须指向本臂副本 %s，实际 %s —— 指向共享副本会让 SessionStart "
        "注入旧引擎路径、账本写错地方" % (expected, path))
    return path


def _assert_no_second_hook_in_settings(settings: dict) -> None:
    """断言 settings.local.json 里没有 hooks 段（PreToolUse 只来自插件 hooks.json）。"""
    assert "hooks" not in settings or not settings.get("hooks"), (
        "settings.local.json 里又挂了 hooks：%r —— 会和插件的 ops_gate 同时 fire，"
        "回到「两个 PreToolUse hook」的老问题" % (settings.get("hooks"),))


def _assert_plugin_enabled(settings: dict) -> None:
    enabled = settings.get("enabledPlugins") or {}
    assert enabled.get("ops@dcu-toolkit-marketplace") is True, (
        "enabledPlugins 没启用 ops 插件：%r" % (enabled,))


def _allowed_tools(source: str):
    """从 launch.py 源码静态解析 ALLOWED_TOOLS 元组（不 import、不执行）。"""
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "ALLOWED_TOOLS"
                for t in node.targets):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, SyntaxError) as exc:
                raise AssertionError("ALLOWED_TOOLS 不是可静态求值的字面量：%s" % exc)
            assert isinstance(value, tuple), "ALLOWED_TOOLS 应是 tuple，实际 %r" % type(value)
            return value
    raise AssertionError("launch.py 里找不到 ALLOWED_TOOLS 赋值 —— 白名单被删/改名")


def _assert_skill_registered(source: str):
    """断言 Skill 工具在白名单里（168 个 SKILL.md 的唯一入口）。"""
    tools = _allowed_tools(source)
    assert "Skill" in tools, (
        "ALLOWED_TOOLS 里没有 'Skill' —— 168 个 SKILL.md 又变成不可达（2026-12-02 根因）")
    return tools


def _assert_skill_corpus(count: int, where: str = "") -> None:
    """断言知识库规模 > 100（防「插件目录被搬空/拷贝排除了 skills」）。"""
    assert count > 100, (
        "%s: SKILL.md 只有 %d 个，知识库疑似缺失（应 >100）" % (where or "知识库", count))


def _count_skill_md(root: Path) -> int:
    return sum(1 for _ in root.rglob("SKILL.md"))


# ──────────────────────────── 装配 fixture（整个模块只 stage 一次） ────────────────────────────

@pytest.fixture(scope="module")
def assembled():
    opbench = _locate_opbench()
    arm_c = _load_arm_c(opbench)
    # 生产里 SKILL_ROOT=/workspace/toolkit_skills（指向本仓库的符号链接）。
    # 离开容器跑测试时若那个路径不存在，就用本仓库当知识库源 —— 被测的是装配
    # 逻辑，不是那个常量。
    if not os.path.isdir(arm_c.SKILL_ROOT):
        arm_c.SKILL_ROOT = str(REPO)
    assert os.path.isdir(arm_c.SKILL_ROOT), (
        "C 臂知识库不存在：%r" % arm_c.SKILL_ROOT)
    cwd = Path(tempfile.mkdtemp(prefix="arm-c-stage-"))
    try:
        staged = arm_c.stage_files(str(cwd))
        settings_path = cwd / ".claude" / "settings.local.json"
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
        plugin_root = cwd / "skill" / "Plugins" / "ops"
        yield types.SimpleNamespace(
            opbench=opbench, arm_c=arm_c, cwd=cwd, staged=staged,
            settings_path=settings_path, settings=settings,
            plugin_root=plugin_root, hooks_json=_load_hooks_json(plugin_root),
        )
    finally:
        shutil.rmtree(cwd, ignore_errors=True)


# ──────────────────────────── ① stage_files 产物契约 ────────────────────────────

class TestStageContract:
    def test_stage_files_returns_expected_artifacts(self, assembled):
        """stage_files 必须交出 skill 副本 + settings + CLAUDE.md 三样。
        防：装配漏项 —— 只拷了 skill 但没写 settings，agent 不知道插件已启用。"""
        staged = assembled.staged
        for rel in ("skill", ".claude/settings.local.json", "CLAUDE.md"):
            assert rel in staged, "staged 列表缺 %r：%r" % (rel, staged)
            assert (assembled.cwd / rel).exists(), "staged 声明了 %r 但文件不存在" % rel

    def test_staged_copy_contains_the_hook_script(self, assembled):
        """拷进 cwd 的插件里必须有 hooks/ops_gate.py，且与仓库当前版本一致。
        防：copytree 的 ignore 规则把 hooks/ 排掉/或拷了旧副本 —— 线上 hook 是空壳。"""
        staged_hook = assembled.plugin_root / "hooks" / "ops_gate.py"
        assert staged_hook.is_file(), "staged 插件里没有 hooks/ops_gate.py"
        assert staged_hook.read_bytes() == OPS_GATE.read_bytes(), (
            "staged 的 ops_gate.py 与仓库当前版本不一致")

    def test_gate_check_is_gone(self, assembled):
        """合并后 `gate_check.py` 必须已删除（仓库和 staged 副本都不能有）。
        防：删了挂载但文件还在 → 以后有人又挂回去，两个 hook 并存的问题复现。"""
        assert not GATE_CHECK.exists(), (
            "gate_check.py 还在仓库里：%s —— 规矩已合并进 ops_gate，这个文件该删" % GATE_CHECK)
        assert not (assembled.plugin_root / "hooks" / "gate_check.py").exists(), (
            "staged 副本里还有 hooks/gate_check.py")

    def test_staged_copy_keeps_skill_corpus(self, assembled):
        """staged 副本里 SKILL.md 数量 > 100（168 个知识库随卡拷贝）。
        防：ignore 规则太狠把 knowledge/skills 也排掉 → C 臂退化。"""
        count = _count_skill_md(assembled.cwd / "skill" / "Plugins")
        _assert_skill_corpus(count, where="staged 副本")

    def test_claude_md_mentions_loop_engine(self, assembled):
        """CLAUDE.md 里必须写清引擎入口（loop.py），否则 agent 不知道被验的流程。
        防：装配出的 CLAUDE.md 是空模版。"""
        md = (assembled.cwd / "CLAUDE.md").read_text(encoding="utf-8")
        assert "loop.py" in md, "CLAUDE.md 没提 loop.py，agent 只能自己去猜入口"


# ──────────────────────────── ② settings.local.json 装配 ────────────────────────────

class TestSettingsAssembly:
    def test_plugin_is_enabled(self, assembled):
        """settings 里必须启用 ops 插件（enabledPlugins）。
        防：插件装了但没 enable → Skill 工具看不到 skill。"""
        _assert_plugin_enabled(assembled.settings)

    def test_marketplace_points_at_arm_copy(self, assembled):
        """marketplace 必须指向本臂 cwd 的 skill 副本。
        防：回落到全局 marketplace（实测是 /tmp/opbench-skill 12-01 旧副本）——
        那样 SessionStart 注入旧引擎路径，账本还会写进共享副本。"""
        _assert_marketplace_points_at_arm_copy(assembled.settings, assembled.cwd)

    def test_no_second_pretooluse_hook_in_settings(self, assembled):
        """settings.local.json 里不许再挂 hooks（PreToolUse 只来自插件）。
        防：合并后又被加回去 → 两个 hook 同时 fire，回到本任务要修的问题。"""
        _assert_no_second_hook_in_settings(assembled.settings)

    # ---- 变异验证：把生成的 settings 故意改坏，断言助手必须红 ----

    def test_mutation_missing_marketplace_turns_assertion_red(self, assembled):
        """变异：删掉 extraKnownMarketplaces → 必须红。
        防：只断言「有 enabledPlugins」就放行 —— 插件会从全局旧副本解析。"""
        broken = copy.deepcopy(assembled.settings)
        broken.pop("extraKnownMarketplaces", None)
        with pytest.raises(AssertionError):
            _assert_marketplace_points_at_arm_copy(broken, assembled.cwd)

    def test_mutation_shared_marketplace_path_turns_assertion_red(self, assembled):
        """变异：marketplace 指到共享目录 /tmp/opbench-skill → 必须红。
        防：路径是绝对的但指错地方（旧副本污染的老症状）。"""
        broken = copy.deepcopy(assembled.settings)
        broken["extraKnownMarketplaces"]["dcu-toolkit-marketplace"]["source"]["path"] = (
            "/tmp/opbench-skill")
        with pytest.raises(AssertionError):
            _assert_marketplace_points_at_arm_copy(broken, assembled.cwd)

    def test_mutation_hooks_readded_turns_assertion_red(self, assembled):
        """变异：settings 里重新挂一个 PreToolUse hook → 必须红。
        防：合并后又出现「两个 PreToolUse hook」。"""
        broken = copy.deepcopy(assembled.settings)
        broken["hooks"] = {"PreToolUse": [{"matcher": "Bash", "hooks": [
            {"type": "command", "command": "python3 /tmp/hook.py"}]}]}
        with pytest.raises(AssertionError):
            _assert_no_second_hook_in_settings(broken)

    def test_mutation_disable_plugin_turns_assertion_red(self, assembled):
        """变异：enabledPlugins 改成 false → 必须红。
        防：插件没启用但测试绿着。"""
        broken = copy.deepcopy(assembled.settings)
        broken["enabledPlugins"]["ops@dcu-toolkit-marketplace"] = False
        with pytest.raises(AssertionError):
            _assert_plugin_enabled(broken)


# ──────────────────────────── ③ 插件 hooks.json 装配 ────────────────────────────

class TestPluginHooksAssembly:
    def test_exactly_one_pretooluse_hook(self, assembled):
        """plugins/ops/hooks/hooks.json 的 PreToolUse 有且只有一个 ops_gate。
        防：合并后又出现第二个 PreToolUse hook（历史问题：gate_check + ops_gate
        同时 fire，`--debug=hooks` 里能看到两行）。"""
        script = _assert_single_pretooluse_hook(assembled.hooks_json,
                                                assembled.plugin_root)
        assert script == assembled.plugin_root / "hooks" / "ops_gate.py"

    def test_session_start_hook_present(self, assembled):
        """SessionStart hook 还在（入口注入），且指向存在的 ops_session_start.py。
        防：只顾合并 PreToolUse，把 SessionStart 弄丢 —— agent 又不知道引擎入口。"""
        groups = (assembled.hooks_json.get("hooks") or {}).get("SessionStart") or []
        entries = [(g.get("matcher"), e) for g in groups for e in (g.get("hooks") or [])]
        assert len(entries) == 1, "SessionStart 只该有 1 个 hook，实际 %r" % (entries,)
        command = _expand_plugin_root(str(entries[0][1].get("command") or ""),
                                      assembled.plugin_root)
        script = Path(shlex.split(command)[-1])
        assert script.is_file(), "SessionStart 指向的脚本不存在：%s" % script
        assert script.name == "ops_session_start.py"

    # ---- 变异验证 ----

    def test_mutation_removing_pretooluse_turns_assertion_red(self, assembled):
        """变异：删掉 PreToolUse 段 → 必须红。防：断言写得太松。"""
        broken = copy.deepcopy(assembled.hooks_json)
        broken["hooks"].pop("PreToolUse", None)
        with pytest.raises(AssertionError):
            _assert_single_pretooluse_hook(broken, assembled.plugin_root)

    def test_mutation_wrong_matcher_turns_assertion_red(self, assembled):
        """变异：matcher 从 Bash 改成 Write → 必须红。
        防：只断言「有 PreToolUse」，matcher 错了也发现不了。"""
        broken = copy.deepcopy(assembled.hooks_json)
        broken["hooks"]["PreToolUse"][0]["matcher"] = "Write"
        with pytest.raises(AssertionError):
            _assert_single_pretooluse_hook(broken, assembled.plugin_root)

    def test_mutation_two_hooks_turns_assertion_red(self, assembled):
        """变异：再加一个 PreToolUse hook → 必须红。
        防：回潮成两个 hook 同时 fire（这正是本任务要修的问题）。"""
        broken = copy.deepcopy(assembled.hooks_json)
        broken["hooks"]["PreToolUse"][0]["hooks"].append(
            {"type": "command",
             "command": "python3 ${CLAUDE_PLUGIN_ROOT}/hooks/gate_check.py"})
        with pytest.raises(AssertionError):
            _assert_single_pretooluse_hook(broken, assembled.plugin_root)

    def test_mutation_nonexistent_command_turns_assertion_red(self, assembled):
        """变异：command 指向不存在的脚本 → 必须红。
        防：只比对字符串前缀、不检查文件存在 —— 路径写错线上静默失效。"""
        broken = copy.deepcopy(assembled.hooks_json)
        broken["hooks"]["PreToolUse"][0]["hooks"][0]["command"] = (
            "python3 ${CLAUDE_PLUGIN_ROOT}/hooks/no-such-hook.py")
        with pytest.raises(AssertionError):
            _assert_single_pretooluse_hook(broken, assembled.plugin_root)


# ──────────────────────────── ④ launch.py 工具白名单 ────────────────────────────

class TestLaunchAllowlist:
    @pytest.fixture(scope="class")
    def launch_source(self, assembled):
        path = assembled.opbench / "harness" / "launch.py"
        assert path.is_file(), "找不到 harness/launch.py：%s" % path
        return path.read_text(encoding="utf-8")

    def test_skill_tool_is_registered(self, launch_source):
        """ALLOWED_TOOLS 必须含 'Skill'。
        防：2026-12-02 事故复现 —— 168 个 SKILL.md 写好但 Skill 工具没注册，
        550 次工具调用里 0 次加载 skill。"""
        tools = _assert_skill_registered(launch_source)
        assert "Bash" in tools, "白名单缺 Bash（基本盘），解析可能出错"
        assert len(tools) >= 7, "白名单条目异常少：%r" % (tools,)

    def test_allowed_tools_actually_passed_to_cli(self, launch_source):
        """ALLOWED_TOOLS 必须真的被传给 `claude --allowedTools`（而不是定义了不用）。
        防：白名单变量存在但 CLI 命令行没接 → 改了等于没改。"""
        assert "*ALLOWED_TOOLS" in launch_source, (
            "launch.py 里没有展开 ALLOWED_TOOLS 的地方，白名单没接线")
        assert "--allowedTools" in launch_source, (
            "launch.py 没传 --allowedTools")

    def test_mutation_removing_skill_turns_assertion_red(self, launch_source):
        """变异：把源码里的 "Skill" 换成别的工具 → _assert_skill_registered 必须红。
        防：断言里写成 `assert isinstance(tools, tuple)` 之类，Skill 没了也不红。"""
        broken = launch_source.replace('"Skill"', '"Read"')
        assert broken != launch_source, "变异没生效：源码里没有 \"Skill\""
        with pytest.raises(AssertionError):
            _assert_skill_registered(broken)


# ──────────────────────────── ⑤ 知识库规模 ────────────────────────────

class TestSkillCorpus:
    def test_repo_has_more_than_100_skills(self):
        """仓库 Plugins 下 SKILL.md 数量 > 100（历史事实：168 个）。
        防：知识库被误删/搬家，测试还绿着。"""
        count = _count_skill_md(REPO / "Plugins")
        _assert_skill_corpus(count, where="仓库 Plugins")

    def test_mutation_zero_count_turns_assertion_red(self):
        """变异：count=0 → _assert_skill_corpus 必须红。
        防：断言写成 assert count >= 0 这种永真检查。"""
        with pytest.raises(AssertionError):
            _assert_skill_corpus(0, where="反例-空知识库")


# ──────────────────────────── ⑥ 装配出来的 hook 真的能拦 ────────────────────────────

class TestAssembledHookEndToEnd:
    """用 staged 副本里那条 command 去跑真进程 —— 装配链路（配置→脚本→行为）端到端。"""

    def _run_staged_hook(self, assembled, event):
        # 从真实 hooks.json 里解析出来的 command 跑（展开 ${CLAUDE_PLUGIN_ROOT}）
        entries = _pretooluse_entries(assembled.hooks_json)
        command = _expand_plugin_root(str(entries[0][1].get("command") or ""),
                                      assembled.plugin_root)
        argv = shlex.split(command)
        # 装配链路测的是「配置→脚本→行为」通不通，不是调用型门本身；
        # 后者只看 transcript 里的 mcp__* 调用，夹具里没有 ⇒ 每条
        # baseline 放行用例都会被拦一次。调用型门另有专门用例。
        return subprocess.run(
            argv,
            input=json.dumps(event, ensure_ascii=False),
            capture_output=True, text=True, cwd=str(assembled.cwd), timeout=120,
            env={**os.environ, "OPS_GATE_TOOL_GATE": "off"},
        )

    def test_staged_hook_blocks_direct_bench(self, assembled):
        """staged hook + 真实子进程：直接跑 bench ⇒ exit 2 + block decision。
        防：配置里路径对、文件也在，但 hook 逻辑/解释器/环境不对 → 线上拦不住。"""
        event = {"hook_event_name": "PreToolUse", "tool_name": "Bash",
                 "tool_input": {"command": BENCH_CMD}}
        p = self._run_staged_hook(assembled, event)
        assert p.returncode == 2, "staged hook 没拦住直接测量：exit=%r" % p.returncode
        d = json.loads(p.stdout.strip())
        assert d.get("decision") == "block"
        assert "禁止直接调用测量脚本" in d.get("reason", "")

    def test_staged_hook_allows_benign_command(self, assembled):
        """staged hook 对普通命令放行（exit 0）。
        防：装了个「全拦」的 hook，agent 根本没法干活。"""
        event = {"hook_event_name": "PreToolUse", "tool_name": "Bash",
                 "tool_input": {"command": BENIGN_CMD}}
        p = self._run_staged_hook(assembled, event)
        assert p.returncode == 0
        assert p.stdout.strip() == ""

    def test_staged_hook_blocks_opt_without_roofline(self, assembled):
        """staged hook 拦「没做 roofline 就优化」——用真实卡片目录。
        防：hook 只在自己单测里对，装配后 cwd/卡解析路径不同导致漏拦。"""
        card = _write_card(assembled.cwd / "card")
        cmd = ("python3 -I %s/engine/loop.py -C %s run opt-1"
               % (assembled.plugin_root, card))
        event = {"hook_event_name": "PreToolUse", "tool_name": "Bash",
                 "tool_input": {"command": cmd}}
        p = self._run_staged_hook(assembled, event)
        assert p.returncode == 2, "staged hook 没拦住缺 roofline 的优化实验"
        assert "roofline" in p.stdout

    def test_staged_hook_allows_baseline(self, assembled):
        """staged hook 放行 baseline（首轮豁免）——用真实卡片目录。
        防：装配后把所有 loop.py run 都拦死，三臂跑不出第一个数。"""
        card = _write_card(assembled.cwd / "card", tag="base-2",
                           direction="baseline")
        cmd = ("python3 -I %s/engine/loop.py -C %s run base-2"
               % (assembled.plugin_root, card))
        event = {"hook_event_name": "PreToolUse", "tool_name": "Bash",
                 "tool_input": {"command": cmd}}
        p = self._run_staged_hook(assembled, event)
        assert p.returncode == 0, "baseline 被 staged hook 误拦：%r" % p.stderr
