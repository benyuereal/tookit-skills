#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""L2 · 装配验证 —— settings / 工具白名单 / 知识库三者是否真的接上了。

不调模型、不需要 GPU / API key，秒级。被测对象是「装配」，不是 gate_check 的
判定逻辑（那归 L0/L1）：这里只回答三件事 ——

  ① `stage_files()` 生成的 `.claude/settings.local.json` 里，PreToolUse hook
     真的挂在 matcher=Bash 上，且 command 指向的脚本**真实存在**；
  ② `harness/launch.py` 的 `ALLOWED_TOOLS` 真的注册了 `"Skill"`（并且真的传给了
     CLI）—— 少了它，168 个 SKILL.md 一个都不可达（2026-12-02 根因）；
  ③ 装配出来的 hook 真能拦住违规命令（不是「配置里有个字符串」而已）。

跨仓库说明：装配代码在 toolkit-opbench 的 `harness/arms/c.py`（三臂执行器），
本仓库不复制它，按 `OPBENCH_ROOT` 或同级目录定位。找不到就让测试红，
**不 skip** —— 装配缺了是事故，不是「环境不支持」。

**变异验证**：每个断言都写成了可单测的纯函数（`_assert_*`），测试里先证明
「真实产物能通过」，再把产物故意改坏（删 hooks、改 matcher、去掉 Skill…），
断言助手必须抛 AssertionError。这样才证明它真会红 —— 且不碰仓库里的真实文件。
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
GATE_CHECK = HOOKS_DIR / "gate_check.py"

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

def _hook_command(settings: dict) -> str:
    """从 settings 里取出 PreToolUse 的 hook command。"""
    hooks = settings.get("hooks")
    assert isinstance(hooks, dict), (
        "settings 里没有 hooks 段 —— C 臂不会被任何 hook 约束（可绕过 loop.py 跑 bench）")
    pre = hooks.get("PreToolUse")
    assert isinstance(pre, list) and pre, (
        "PreToolUse 为空 —— 测量/流程规矩没有任何机制保证")
    group = pre[0]
    assert group.get("matcher") == "Bash", (
        "matcher 必须是 'Bash'（实际 %r）：否则 agent 用 Bash 跑 bench 时 hook 不触发"
        % (group.get("matcher"),))
    entries = group.get("hooks") or []
    assert isinstance(entries, list) and entries, "matcher 组里没有任何 hook 条目"
    entry = entries[0]
    cmd = entry.get("command") if isinstance(entry, dict) else None
    assert isinstance(cmd, str) and cmd.strip(), "hook 条目没有可执行的 command"
    return cmd


def _hook_script(settings: dict, base_dir) -> Path:
    """从 command 里解析出 hook 脚本的绝对路径（相对路径按 base_dir 解析）。"""
    parts = shlex.split(_hook_command(settings))
    script = Path(parts[-1])
    if not script.is_absolute():
        script = Path(base_dir) / script
    return script


def _assert_hook_wired(settings: dict, base_dir) -> Path:
    """断言「matcher=Bash 的 PreToolUse hook（command 指向存在的脚本）」。

    这是一个纯函数，测试里会喂「已知会错」的 settings 证明它会抛 AssertionError。
    """
    script = _hook_script(settings, base_dir)
    assert os.path.isfile(str(script)), (
        "hook command 指向的脚本不存在：%s —— 该 hook 在 Claude Code 启动时直接失败/被忽略"
        % script)
    assert script.name == "gate_check.py", (
        "hook 指向的不是 gate_check.py：%s" % script)
    assert "python3" in shlex.split(_hook_command(settings))[0], (
        "hook command 要用 python3 解释执行：%r" % _hook_command(settings))
    return script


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
        yield types.SimpleNamespace(
            opbench=opbench, arm_c=arm_c, cwd=cwd, staged=staged,
            settings_path=settings_path, settings=settings,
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
        """拷进 cwd 的 skill 副本里必须有 gate_check.py，且与仓库当前版本一致。
        防：copytree 的 ignore 规则把 hooks/ 排掉/或拷了旧副本 —— 线上 hook 是空壳。"""
        staged_hook = assembled.cwd / "skill" / "Plugins" / "ops" / "hooks" / "gate_check.py"
        assert staged_hook.is_file(), "staged skill 副本里没有 hooks/gate_check.py"
        assert staged_hook.read_bytes() == GATE_CHECK.read_bytes(), (
            "staged 的 gate_check.py 与仓库当前版本不一致")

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
        enabled = assembled.settings.get("enabledPlugins") or {}
        assert enabled.get("ops@dcu-toolkit-marketplace") is True, (
            "enabledPlugins 没启用 ops 插件：%r" % (enabled,))

    def test_pretooluse_matcher_is_bash(self, assembled):
        """PreToolUse[0].matcher 必须是 'Bash'（hooks 只在 Bash 工具前触发）。
        防：matcher 写成 '*' 或别的工具 → 跑 bench 时 hook 不触发。"""
        pre = assembled.settings["hooks"]["PreToolUse"]
        assert pre[0]["matcher"] == "Bash", pre[0]["matcher"]

    def test_hook_command_points_to_existing_script(self, assembled):
        """command 里的绝对路径必须真实存在（os.path.isfile）且是 gate_check.py。
        防：路径写错/写死旧目录（如 /workspace/toolkit_skills 换成别的布局）→
        Claude Code 静默忽略坏 hook，门禁消失。"""
        script = _assert_hook_wired(assembled.settings, assembled.cwd)
        assert os.path.isfile(str(script)), "os.path.isfile(%s) 必须是 True" % script
        assert script == (assembled.cwd / "skill" / "Plugins" / "ops" / "hooks"
                          / "gate_check.py")

    # ---- 变异验证：把生成的 settings 故意改坏，断言助手必须红 ----

    def test_mutation_removing_hooks_turns_assertion_red(self, assembled):
        """变异：删掉 hooks 段 → _assert_hook_wired 必须抛 AssertionError。
        防：断言写得太松（只看 settings 是 dict），hook 没了照样绿。"""
        broken = copy.deepcopy(assembled.settings)
        broken.pop("hooks", None)
        with pytest.raises(AssertionError):
            _assert_hook_wired(broken, assembled.cwd)

    def test_mutation_wrong_matcher_turns_assertion_red(self, assembled):
        """变异：matcher 从 Bash 改成 Write → 必须红。
        防：只断言「有 PreToolUse」，matcher 错了也发现不了。"""
        broken = copy.deepcopy(assembled.settings)
        broken["hooks"]["PreToolUse"][0]["matcher"] = "Write"
        with pytest.raises(AssertionError):
            _assert_hook_wired(broken, assembled.cwd)

    def test_mutation_nonexistent_command_turns_assertion_red(self, assembled):
        """变异：command 指向不存在的脚本 → 必须红。
        防：只比对字符串前缀、不检查文件存在 —— 路径写错线上静默失效。"""
        broken = copy.deepcopy(assembled.settings)
        broken["hooks"]["PreToolUse"][0]["hooks"][0]["command"] = (
            "python3 /nonexistent/definitely/gate_check.py")
        with pytest.raises(AssertionError):
            _assert_hook_wired(broken, assembled.cwd)

    def test_mutation_empty_hook_list_turns_assertion_red(self, assembled):
        """变异：PreToolUse 的 hooks 列表清空 → 必须红。
        防：只检查 matcher 字段存在就认为装配好了。"""
        broken = copy.deepcopy(assembled.settings)
        broken["hooks"]["PreToolUse"][0]["hooks"] = []
        with pytest.raises(AssertionError):
            _assert_hook_wired(broken, assembled.cwd)


# ──────────────────────────── ③ launch.py 工具白名单 ────────────────────────────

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


# ──────────────────────────── ④ 知识库规模 ────────────────────────────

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


# ──────────────────────────── ⑤ 装配出来的 hook 真的能拦 ────────────────────────────

class TestAssembledHookEndToEnd:
    """用 settings 里那条 command 去跑真进程 —— 装配链路（配置→脚本→行为）端到端。"""

    def _run_staged_hook(self, assembled, event):
        script = _hook_script(assembled.settings, assembled.cwd)
        assert os.path.isfile(str(script))
        return subprocess.run(
            [sys.executable, "-I", str(script)],
            input=json.dumps(event, ensure_ascii=False),
            capture_output=True, text=True, cwd=str(assembled.cwd), timeout=60,
        )

    def test_staged_hook_blocks_direct_bench(self, assembled):
        """装配出来的 hook + 真实子进程：直接跑 bench ⇒ exit 2 + block decision。
        防：配置里路径对、文件也在，但 hook 逻辑/解释器/环境不对 → 线上拦不住。"""
        event = {"hook_event_name": "PreToolUse", "tool_name": "Bash",
                 "tool_input": {"command": BENCH_CMD}}
        p = self._run_staged_hook(assembled, event)
        assert p.returncode == 2, "staged hook 没拦住直接测量：exit=%r" % p.returncode
        d = json.loads(p.stdout.strip())
        assert d.get("decision") == "block"
        assert "禁止直接调用测量脚本" in d.get("reason", "")

    def test_staged_hook_allows_benign_command(self, assembled):
        """装配出来的 hook 对普通命令放行（exit 0）。
        防：装了个「全拦」的 hook，agent 根本没法干活。"""
        event = {"hook_event_name": "PreToolUse", "tool_name": "Bash",
                 "tool_input": {"command": BENIGN_CMD}}
        p = self._run_staged_hook(assembled, event)
        assert p.returncode == 0
        assert p.stdout.strip() == ""

    def test_staged_hook_blocks_opt_without_roofline(self, assembled):
        """装配出来的 hook 拦「没做 roofline 就优化」——用真实卡片目录。
        防：hook 只在自己单测里对，装配后 cwd/卡解析路径不同导致漏拦。"""
        card = _write_card(assembled.cwd / "card")
        cmd = ("python3 -I /workspace/skill/Plugins/ops/engine/loop.py "
               "-C %s run opt-1" % card)
        event = {"hook_event_name": "PreToolUse", "tool_name": "Bash",
                 "tool_input": {"command": cmd}}
        p = self._run_staged_hook(assembled, event)
        assert p.returncode == 2, "staged hook 没拦住缺 roofline 的优化实验"
        assert "roofline" in p.stdout

    def test_staged_hook_allows_baseline(self, assembled):
        """装配出来的 hook 放行 baseline（首轮豁免）——用真实卡片目录。
        防：装配后把所有 loop.py run 都拦死，三臂跑不出第一个数。"""
        card = _write_card(assembled.cwd / "card", tag="base-2",
                           direction="baseline")
        cmd = ("python3 -I /workspace/skill/Plugins/ops/engine/loop.py "
               "-C %s run base-2" % card)
        event = {"hook_event_name": "PreToolUse", "tool_name": "Bash",
                 "tool_input": {"command": cmd}}
        p = self._run_staged_hook(assembled, event)
        assert p.returncode == 0, "baseline 被 staged hook 误拦：%r" % p.stderr
