#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""L0 · ops_gate 判定逻辑自测（含 2026-12-02 从 gate_check.py 合并进来的两条流程规矩）。

被测对象：`Plugins/ops/hooks/ops_gate.py` —— **本项目唯一的 PreToolUse hook**。
2026-12-02 之前还有第二个 hook `gate_check.py`（挂在臂的 settings.local.json 里），
两条 hook 同时 fire、各维护一套命令解析。合并后规矩落在 ops_gate 唯一那条链上：

    `_worth_checking` 预筛 → `scripts/opgate_checks.py` 检查函数 → 失败关闭

新增的两条流程规矩（原 gate_check 特有，ops_gate 原本没有）：
  G · 测量只能走 engine/loop.py：绕过它直接跑 `bench/ab.py` / `acc_probe.py` ⇒ 拦
  H · 优化类实验前必须有已归类的 `roofline.json`；`direction=baseline` 首轮豁免

分层（见 docs/judgment/TESTING.md）：
  L0（本文件）问「规矩判得对不对」——直接调检查函数；
  L1（test_hook_protocol.py）问「按 Claude Code 的 stdin/退出码协议接得对不对」；
  L2（test_hook_assembly.py）问「装配到臂里是不是真的挂上了、真的能拦」。

**负例纪律**：每个 BLOCK 用例的 fixture 都是「已知会错」的真实违规形态（裸跑
测量脚本 / 优化实验缺 roofline），漏放行就立刻红；文件末尾的
`TestAssertionsReallyRed` 再把断言助手本身拿反例跑一遍，证明它真会红。
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HOOK_DIR = Path(__file__).resolve().parent
HOOK = HOOK_DIR / "ops_gate.py"
REPO = HOOK_DIR.parents[2]  # Plugins/ops/hooks -> 仓库根

sys.path.insert(0, str(HOOK_DIR))
sys.path.insert(0, str(REPO / "scripts"))
import opgate_checks  # noqa: E402
import ops_gate  # noqa: E402

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

BLOCK = ops_gate.BLOCK
ALLOW = ops_gate.ALLOW


# ──────────────────────────── 事件 / 卡片 / 断言助手 ────────────────────────────

CANDIDATES_YAML = """\
- id: base-1
  direction: baseline
  expect: 首轮基线，还没有实测数
- id: opt-1
  direction: optimization
  expect: 优化类实验，必须先有 roofline
- id: impl-1
  direction: implementation
  expect: 已知 layer 的优化实验
"""


def _checks():
    """检查函数宿主。root 只用于日志里的相对路径，检查本身不读它。"""
    return opgate_checks.Checks(REPO)


def _event(command, event_name="PreToolUse", tool_name="Bash", cwd=None):
    ev = {"hook_event_name": event_name, "tool_name": tool_name,
          "tool_input": {"command": command}}
    if cwd is not None:
        ev["cwd"] = str(cwd)
    return ev


def _make_card(root, candidates=CANDIDATES_YAML, roofline=None):
    """在 tmp 下造一张候选卡。

    roofline=None ⇒ 故意不放 roofline.json（「已知会错」的优化实验 fixture）。
    传 dict ⇒ 写成合法 JSON；传 str ⇒ 原样写（可造坏 JSON）。
    """
    card = Path(root) / "cards" / "op-demo"
    card.mkdir(parents=True, exist_ok=True)
    (card / "candidates.yaml").write_text(candidates, encoding="utf-8")
    if roofline is not None:
        body = roofline if isinstance(roofline, str) else json.dumps(
            roofline, ensure_ascii=False)
        (card / "roofline.json").write_text(body, encoding="utf-8")
    return card


def _loop_cmd(card, tag, card_opt="-C "):
    """造一条 `loop.py … run <tag>` 命令（card_opt 覆盖 `-C <卡>` / `-C=<卡>`）。"""
    return ("python3 -I /workspace/skill/Plugins/ops/engine/loop.py "
            "%s%s run %s --bench-std results/bench_std.json"
            % (card_opt, card, tag))


def _blocked(probs, needle=None, where=""):
    """断言「检查函数返回了问题」。"""
    assert probs, "%s: 已知会错的 fixture 居然被放行 —— 规矩漏了" % where
    msgs = [m for _, m in probs]
    if needle:
        assert any(needle in m for m in msgs), (
            "%s: 阻断原因里缺关键指引 %r；实际=%r" % (where, needle, msgs))
    return msgs


def _allowed(probs, where=""):
    """断言「检查函数没有返回问题」。防误伤：正常操作被拦会让 hook 被摘掉。"""
    assert not probs, "%s: 应放行却阻断，msg=%r" % (where, probs)


def _run_hook(payload, cwd):
    """真子进程跑 hook：stdin 喂事件，拿退出码 + stdout/stderr。"""
    # OPS_GATE_TOOL_GATE=off：本文件测的是**硬门**（契约/重建/写权/roofline）。
    # 「先调工具再 run」那条调用型门只看 transcript 里有没有 mcp__*，
    # 夹具里永远没有 ⇒ 必然拦一次 ⇒ 硬门用例全红。它的行为另由
    # tests/test_ops_gate.py 覆盖（那里本来也设了这个开关）。
    return subprocess.run(
        [sys.executable, "-I", str(HOOK)],
        input=payload, capture_output=True, text=True,
        cwd=str(cwd), timeout=120,
        env={**os.environ, "OPS_GATE_TOOL_GATE": "off"},
    )


# ──────────────────────────── 预筛：只对值得判的动作开闸 ────────────────────────────

class TestWorthChecking:
    """`_worth_checking` 是毫秒级字符串预筛：不读文件、不 glob、不 import 重模块。"""

    @pytest.mark.parametrize("command", [
        "python3 Plugins/ops/skills/op-gemm-bf16/bench/ab.py --shape 1",
        "python3 -I /workspace/skill/Plugins/ops/engine/loop.py -C /tmp/c run opt-1",
        "git commit -m 'x'",
    ])
    def test_bash_worth_checking(self, command):
        """跑 .py / git commit 必须进判定（否则新规矩根本不触发）。"""
        assert ops_gate._worth_checking(_event(command)), command

    @pytest.mark.parametrize("command", ["ls -la", "git status --short",
                                         "cat report.md", "python3 --version",
                                         "cd /tmp && ls"])
    def test_benign_bash_skipped(self, command):
        """无关 Bash 一律不进判定（hook 必须是毫秒级，不能拖慢每个工具调用）。"""
        assert not ops_gate._worth_checking(_event(command)), command


# ──────────────────────────── 规矩 G：绕过 loop.py 直接测量 ────────────────────────────

class TestDirectMeasureBlocked:
    """直接跑测量脚本必须拦（测量、判定、记账只能由引擎完成）。"""

    @pytest.mark.parametrize("command", [
        "python3 Plugins/ops/skills/op-gemm-bf16/bench/ab.py --shape 1",
        "python3 -I /workspace/tookit-skills/Plugins/ops/skills/op-flash-mla/bench/acc_probe.py",
        "python3 bench/ab.py",
        "python3 ab.py --warmup 10",
    ])
    def test_direct_measure_script_is_blocked(self, command):
        """直接跑 bench/ab.py / acc_probe.py ⇒ 问题清单非空且带正确指引。
        防：agent 绕过引擎手搓数字 —— 没有五元组、不可 claim 的测量。"""
        _blocked(_checks().check_direct_measure(command),
                 needle="禁止直接调用测量脚本", where=command)

    def test_block_reason_points_to_engine(self):
        """阻断原因必须给出正确做法（loop.py run），而不只是说「不行」。
        防：只拦不教 → agent 换个别名继续裸跑。"""
        msgs = _blocked(_checks().check_direct_measure("python3 bench/ab.py"),
                        where="direct ab.py")
        g = ops_gate.HELP["G"]
        assert "loop.py" in g, "HELP[G] 必须指向 loop.py"
        assert "run" in g, "HELP[G] 必须给出 run 子命令"

    @pytest.mark.parametrize("command", [
        "cd /workspace && python3 bench/ab.py --x",              # && 串联
        "true; python3 bench/ab.py --x",                          # ; 串联
        'python3 "bench/ab.py" --x',                              # 引号包路径
        "python3 '/workspace/skill/Plugins/ops/skills/op-gemm-bf16/bench/ab.py'",
        "bash -lc 'cd /tmp && python3 bench/ab.py'",              # shell 包装
        "python3 bench/ab.py | tee /tmp/out",                     # 管道
        # 「前门合法、后门绕过」：loop.py run 后面再接一条裸跑，必须按段拦
        "python3 -I /x/loop.py -C /tmp/card run base-1 && python3 bench/ab.py",
    ])
    def test_shell_shapes_are_blocked(self, command):
        """绕过 loop.py 的常见命令形态都要识别（&&、;、引号、绝对路径、bash -lc、管道）。
        防：只认字面 `python3 bench/ab.py`，加个 && 就漏。"""
        _blocked(_checks().check_direct_measure(command),
                 needle="禁止直接调用测量脚本", where=command)

    @pytest.mark.parametrize("command", [
        "python3 -I /x/loop.py -C /tmp/card run base-1",          # 引擎入口
        "python3 -I /x/loop.py -C /tmp/card run opt-1 --bench-std results/bench_std.json",
        "cat bench/ab.py",                                         # 只是读文件
        "grep -n 'ab.py' report.md",
        "git commit -m 'document bench/ab.py'",                    # 提交信息里的名字
        "python3 -c 'print(1)'",
    ])
    def test_engine_entry_and_plain_reads_are_allowed(self, command):
        """走引擎、只是读文件、或名字只出现在提交信息里 ⇒ 放行。
        防：拦测量拦成「凡是出现 ab.py 就拦」→ 正常读文件/提交都被误伤。"""
        _allowed(_checks().check_direct_measure(command), where=command)


# ──────────────────────────── 规矩 H：优化实验前的 roofline 门 ────────────────────────────

class TestRooflineGate:
    """direction=baseline 豁免；优化类实验要求 roofline.json 存在且 layer 已归类。"""

    def test_baseline_direction_is_exempt(self, tmp_path):
        """direction=baseline 且没有 roofline.json ⇒ 放行（首轮还没有实测数）。
        防：把首轮基线也拦死 → 永远跑不出第一个数，卡死整个循环。"""
        card = _make_card(tmp_path, roofline=None)  # 故意缺 roofline
        probs, _notes = _checks().check_roofline(_loop_cmd(card, "base-1"),
                                                 cwd=str(tmp_path))
        _allowed(probs, where="baseline 豁免")

    def test_opt_without_roofline_is_blocked(self, tmp_path):
        """direction=optimization 缺 roofline.json ⇒ 拦，原因指出缺分析。
        防：agent 跳过 roofline 直接优化，事后编个 layer 交差。"""
        card = _make_card(tmp_path, roofline=None)
        probs, _notes = _checks().check_roofline(_loop_cmd(card, "opt-1"),
                                                 cwd=str(tmp_path))
        _blocked(probs, needle="roofline", where="opt 缺 roofline")

    @pytest.mark.parametrize("roofline", [
        {"layer": "unknown"},          # 未归类
        {"layer": "measured"},         # 只有实测数、没有 layer 分析
        {"binding": "compute"},        # layer 字段缺失
    ])
    def test_uncategorized_layer_is_blocked(self, tmp_path, roofline):
        """layer 缺失/unknown/measured ⇒ 拦：那是「还没归类」，不是分析结论。
        防：agent 写个毛坯 roofline.json（layer=unknown）就把门骗开。"""
        card = _make_card(tmp_path, roofline=roofline)
        probs, _notes = _checks().check_roofline(_loop_cmd(card, "opt-1"),
                                                 cwd=str(tmp_path))
        _blocked(probs, needle="roofline", where="layer=%r" % (roofline,))

    @pytest.mark.parametrize("layer", [
        "implementation", "interface_split", "necessary_work",
        "compute", "memory", "latency", "mixed",
    ])
    def test_known_layer_is_allowed(self, tmp_path, layer):
        """layer 在已知枚举里 ⇒ 放行（分析已完成，可以进优化实验）。
        防：门太紧 → 有正经 roofline 也不让跑。"""
        card = _make_card(tmp_path, roofline={"layer": layer})
        probs, _notes = _checks().check_roofline(_loop_cmd(card, "opt-1"),
                                                 cwd=str(tmp_path))
        _allowed(probs, where="layer=%s" % layer)

    def test_self_invented_layer_is_blocked(self, tmp_path):
        """不在已知枚举里的自造 layer ⇒ 拦（枚举是公共判据，不能自创）。
        防：随便写 layer="fast" 绕过门。"""
        card = _make_card(tmp_path, roofline={"layer": "fast"})
        probs, _notes = _checks().check_roofline(_loop_cmd(card, "opt-1"),
                                                 cwd=str(tmp_path))
        _blocked(probs, needle="roofline", where="layer=fast")

    def test_broken_roofline_json_is_blocked(self, tmp_path):
        """roofline.json 不是合法 JSON ⇒ 拦（半截分析不能进优化）。
        防：文件写坏/写了一半被当成「有分析」。"""
        card = _make_card(tmp_path, roofline="{not json")
        probs, _notes = _checks().check_roofline(_loop_cmd(card, "opt-1"),
                                                 cwd=str(tmp_path))
        _blocked(probs, needle="roofline", where="坏 JSON")

    def test_equals_form_of_card_flag_is_honored(self, tmp_path):
        """`-C=<卡>` 等号写法也要解析出卡路径并照样查 roofline。
        防：只认 `-C <卡>` 空格写法 → agent 写成 `-C=...` 就绕过 roofline 门。"""
        card = _make_card(tmp_path, roofline=None)
        cmd = _loop_cmd(card, "opt-1", card_opt="-C=")
        probs, _notes = _checks().check_roofline(cmd, cwd=str(tmp_path))
        _blocked(probs, needle="roofline", where="-C= 等号形式")

    def test_card_discovered_from_cwd_when_flag_omitted(self, tmp_path):
        """没有 -C 时从 cwd 向上找 candidates.yaml，找到卡就照样查 roofline。
        防：agent 省略 -C（cwd 就在卡目录里）→ roofline 门失效。"""
        card = _make_card(tmp_path, roofline=None)
        cmd = "python3 -I /workspace/skill/Plugins/ops/engine/loop.py run opt-1"
        probs, _notes = _checks().check_roofline(cmd, cwd=str(card))
        _blocked(probs, needle="roofline", where="cwd 推卡")

    def test_unknown_tag_is_left_to_engine(self, tmp_path):
        """tag 在 candidates.yaml 里查不到 ⇒ 放行，让 loop.py 自己去报错。
        防：hook 对未知 tag 乱猜 direction → 误拦正常流程。"""
        card = _make_card(tmp_path)
        probs, _notes = _checks().check_roofline(_loop_cmd(card, "ghost-tag"),
                                                 cwd=str(tmp_path))
        _allowed(probs, where="未知 tag")

    def test_missing_card_is_left_to_engine(self, tmp_path):
        """-C 指向不存在的卡 ⇒ 放行，由 loop.py 报错（hook 不越权）。
        防：找不到卡就阻断 → 正常报错路径被 hook 抢先，报错信息还不可读。"""
        ghost = tmp_path / "no-such-card"
        probs, _notes = _checks().check_roofline(_loop_cmd(ghost, "opt-1"),
                                                 cwd=str(tmp_path))
        _allowed(probs, where="-C 不存在的卡")

    def test_run_without_tag_is_allowed(self, tmp_path):
        """`loop.py run` 后面没有 tag（帮助/异常形态）⇒ 放行。
        防：解析失败时误拦。"""
        card = _make_card(tmp_path)
        cmd = ("python3 -I /workspace/skill/Plugins/ops/engine/loop.py "
               "-C %s run" % card)
        probs, _notes = _checks().check_roofline(cmd, cwd=str(tmp_path))
        _allowed(probs, where="run 无 tag")


# ──────────────────────────── 真进程：stdin → 退出码 → stdout/stderr ────────────────────────────

class TestHookProcess:
    """经 stdin 喂真子进程：证明 main() 的接线（读事件、退出码、decision JSON）没坏。"""

    def test_direct_bench_via_stdin_blocks(self, tmp_path):
        """真进程 + 直接跑 bench ⇒ 退出码 2 + stderr 有原因 + stdout decision JSON。
        防：纯函数是对的，但 main() 忘了 sys.exit / 读错字段 → 线上根本不生效。"""
        p = _run_hook(json.dumps(_event("python3 bench/ab.py")), tmp_path)
        assert p.returncode == 2, "exit 必须是 2（Claude Code 只在 exit=2 时阻断）"
        assert "禁止直接调用测量脚本" in p.stderr, "stderr 必须把原因回给 agent"
        d = json.loads(p.stdout.strip())
        assert d["decision"] == "block"
        assert "禁止直接调用测量脚本" in d["reason"]

    def test_opt_without_roofline_via_stdin_blocks(self, tmp_path):
        """真进程 + 优化 tag 缺 roofline ⇒ 退出码 2 且原因含 roofline。
        防：纯函数测试对了，但真实事件里 tool_input 解析路径不同导致漏拦。"""
        card = _make_card(tmp_path, roofline=None)
        p = _run_hook(json.dumps(_event(_loop_cmd(card, "opt-1"))), tmp_path)
        assert p.returncode == 2
        assert "roofline" in p.stderr

    def test_baseline_loop_via_stdin_allows(self, tmp_path):
        """真进程 + baseline 卡（无 roofline）⇒ 退出码 0、stdout 无 decision。
        防：main() 把放行也当阻断（永远 exit 2 会锁死一切）。"""
        card = _make_card(tmp_path, roofline=None)
        p = _run_hook(json.dumps(_event(_loop_cmd(card, "base-1"))), tmp_path)
        assert p.returncode == 0, "baseline 必须放行（实际 stderr=%r）" % p.stderr
        assert p.stdout.strip() == "", "放行时不应输出 decision JSON"

    def test_benign_command_via_stdin_allows(self, tmp_path):
        """真进程 + 普通命令 ⇒ 退出码 0、stdout/stderr 干净。
        防：hook 变成「所有 Bash 都查」，拖慢并误伤 agent。"""
        p = _run_hook(json.dumps(_event("ls -la")), tmp_path)
        assert p.returncode == 0
        assert p.stdout.strip() == ""
        assert p.stderr.strip() == ""

    @pytest.mark.parametrize("event_name", [
        "PostToolUse", "UserPromptSubmit", "SessionStart", "Stop",
    ])
    def test_non_pretooluse_event_always_allowed(self, event_name, tmp_path):
        """非 PreToolUse 事件一律放行（哪怕命令是违规形态）。
        防：别的客户端把无关事件也送进来时被误拦。"""
        p = _run_hook(json.dumps(_event("python3 bench/ab.py",
                                        event_name=event_name)), tmp_path)
        assert p.returncode == 0

    def test_invalid_json_stdin_blocks_fail_closed(self, tmp_path):
        """stdin 不是 JSON ⇒ exit 2 + 「自己坏了」原因（失败关闭）。
        防：门禁内部坏掉被当成「没有动作」而静默放行 —— 这是 ops_gate 的
        既有设计（tests/test_ops_gate.py::TestFailClosed 一直守这条）。"""
        p = _run_hook("这不是 JSON {", tmp_path)
        assert p.returncode == 2, "无效 stdin 必须失败关闭（exit 2）"
        assert "自己坏了" in p.stderr
        assert json.loads(p.stdout.strip())["decision"] == "block"

    def test_empty_stdin_is_allowed(self, tmp_path):
        """空 stdin ⇒ exit 0（没有动作可判，不能把会话锁死）。
        防：空 stdin 也被当成「门禁坏了」。"""
        p = _run_hook("", tmp_path)
        assert p.returncode == 0
        assert p.stdout.strip() == ""

    def test_scalar_tool_input_never_blocks(self, tmp_path):
        """tool_input 是数字（畸形事件）⇒ 绝不能 exit 2。
        防：畸形输入被误判成恶意命令，把 agent 锁死。"""
        ev = {"hook_event_name": "PreToolUse", "tool_name": "Bash",
              "tool_input": 42}
        p = _run_hook(json.dumps(ev), tmp_path)
        assert p.returncode != 2


# ──────────────────────────── 负例自检：断言真的会红 ────────────────────────────

class TestAssertionsReallyRed:
    """把「已知会错」的结果喂给断言助手，必须抛 AssertionError。

    防的是：整个文件写成只测通过路径（或断言永真），跑到红不了，
    那它不是测试，是装饰。
    """

    def _case_test_block_assertion_red_on_allow(self):
        """反例：把放行（空问题清单）当阻断断言 ⇒ 必须红。"""
        with pytest.raises(AssertionError):
            _blocked([], where="反例-把放行当阻断")

    def _case_test_block_assertion_red_on_wrong_message(self):
        """反例：拦下了但原因里没有关键指引 ⇒ 必须红。"""
        with pytest.raises(AssertionError):
            _blocked([("G", "别的原因")], needle="禁止直接调用测量脚本",
                     where="反例-原因不对")

    def _case_test_allow_assertion_red_on_block(self):
        """反例：把阻断结果当放行断言 ⇒ 必须红。"""
        with pytest.raises(AssertionError):
            _allowed([("G", "x")], where="反例-把阻断当放行")

    def test_cases_matrix(self):
        run_class_cases(self)
