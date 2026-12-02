#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""L0 · gate_check 纯函数自测 + stdin 真进程冒烟。

被测对象：`Plugins/ops/hooks/gate_check.py`（PreToolUse hook，守两条流程规矩）

  * `check(ev, cwd)` 是纯函数 —— 毫秒级，直接断言 (exit_code, message)；
  * `main()` 从 stdin 读 Claude Code 事件 —— 用真子进程跑，走的就是
    Claude Code 触发 hook 的那条路（stdin → 退出码 → stdout/stderr）。

分层定位（见 docs/TESTING.md）：
  L0 = 不调模型、不碰 GPU、不需要网络，亚秒级，每次提交都跑。
  L1（test_hook_protocol.py）只测协议契约；L2（test_hook_assembly.py）测装配。
  这里测「规矩本身对不对」：什么该拦、什么必须放。

两条规矩：
  ① 测量只能走 loop.py，直接跑 bench/ab.py / acc_probe.py 一律拦；
  ② 优化类实验前必须有 roofline.json，且 layer 不能是 unknown/measured；
     direction=baseline 的首轮豁免（还没有实测数，算不出 roofline）。

**负例纪律**：每个 BLOCK 用例的 fixture 都是「已知会错」的（真实违规形态），
漏放行就立刻红；文件末尾的 TestAssertionsReallyRed 再把断言助手本身
拿反例跑一遍，证明它真会红而不是永远绿。
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

HOOK_DIR = Path(__file__).resolve().parent
HOOK = HOOK_DIR / "gate_check.py"
REPO = HOOK_DIR.parents[2]  # Plugins/ops/hooks -> 仓库根

sys.path.insert(0, str(HOOK_DIR))
import gate_check  # noqa: E402

BLOCK = gate_check.BLOCK
ALLOW = gate_check.ALLOW


# ──────────────────────────── 事件 / 卡片 / 断言助手 ────────────────────────────

CANDIDATES_YAML = """\
- id: base-1
  direction: baseline
  expect: 首轮基线，还没有实测数
- id: opt-1
  direction: optimization
  expect: 优化类实验，必须先有 roofline
- id: opt-impl
  direction: implementation
  expect: 已知 layer 的优化实验
"""


def _event(command, event_name="PreToolUse", tool_name="Bash"):
    """构造一条 Claude Code PreToolUse 事件。"""
    return {"hook_event_name": event_name, "tool_name": tool_name,
            "tool_input": {"command": command}}


def _make_card(root, candidates=CANDIDATES_YAML, roofline=None):
    """在 tmp_path 下造一张候选卡。

    roofline=None ⇒ 故意不放 roofline.json（「已知会错」的优化实验 fixture）。
    传 dict ⇒ 写成 roofline.json，用 layer 控制该拦还是该放。
    """
    card = Path(root) / "cards" / "demo-card"
    card.mkdir(parents=True, exist_ok=True)
    (card / "candidates.yaml").write_text(candidates, encoding="utf-8")
    if roofline is not None:
        (card / "roofline.json").write_text(
            json.dumps(roofline, ensure_ascii=False), encoding="utf-8")
    return card


def _loop_cmd(card, tag, card_opt="-C "):
    """造一条 `loop.py ... run <tag>` 命令。

    card_opt 用来覆盖 `-C <卡>` 与 `-C=<卡>` 两种写法 —— 等号写法是最容易
    被正则漏掉的绕过口。
    """
    return ("python3 -I /workspace/skill/Plugins/ops/engine/loop.py "
            "%s%s run %s --bench-std results/bench_std.json"
            % (card_opt, card, tag))


def _expect_blocked(result, needle=None, where=""):
    """断言「阻断」。所有 BLOCK 用例共用，保证测的是真拦截而不是「跑得通」。"""
    code, msg = result
    assert code == BLOCK, (
        "%s: 已知会错的 fixture 居然被放行（exit=%r）—— 规矩漏了" % (where, code))
    assert msg, "%s: 阻断必须带原因，否则 agent 不知道该改什么" % where
    if needle:
        assert needle in msg, (
            "%s: 阻断原因里缺关键指引 %r；实际=%r" % (where, needle, msg))


def _expect_allowed(result, where=""):
    """断言「放行」。防误伤：正常操作被拦会让 hook 被绕过/摘掉。"""
    code, msg = result
    assert code == ALLOW, (
        "%s: 应放行却阻断（exit=%r），msg=%r" % (where, code, msg))
    assert msg == "", "%s: 放行时不应带阻断原因：%r" % (where, msg)


def _run_hook(payload, cwd):
    """真子进程跑 hook：stdin 喂事件，拿退出码 + stdout/stderr。"""
    return subprocess.run(
        [sys.executable, "-I", str(HOOK)],
        input=payload, capture_output=True, text=True,
        cwd=str(cwd), timeout=60,
    )


class TestExitCodeConstants:
    """退出码常量必须钉死成 Claude Code 协议值（0 放行 / 2 阻断）。"""

    def test_constants_match_claude_code_protocol(self):
        """ALLOW 必须是 0、BLOCK 必须是 2。
        防：把 BLOCK 改成 0 或 1 —— 0 等于门禁失效，1 等于 hook 出错被放行。
        （这是变异验证的第一道哨兵：constants 一动这里立刻红。）"""
        assert ALLOW == 0, "Claude Code 协议里 0 = 放行"
        assert BLOCK == 2, "Claude Code 协议里 2 = 阻断；别的值 = hook 出错不阻断"


# ──────────────────────────── 规矩 ①：绕过 loop.py 直接测量 ────────────────────────────

class TestDirectBenchBlocked:
    """直接跑测量脚本必须 exit 2（测量、判定、记账只能由引擎完成）。"""

    @pytest.mark.parametrize("command", [
        "python3 Plugins/ops/skills/op-gemm-bf16/bench/ab.py --shape 1",
        "python3 -I /workspace/tookit-skills/Plugins/ops/skills/op-flash-mla/bench/acc_probe.py",
        "python3 bench/ab.py",
        "python3 ab.py --warmup 10",
    ])
    def test_direct_measure_script_is_blocked(self, command):
        """直接跑 bench/ab.py / acc_probe.py ⇒ exit 2 + 「禁止直接调用测量脚本」。
        防：agent 绕过引擎手搓数字 —— 没有五元组、不可 claim 的测量。"""
        _expect_blocked(gate_check.check(_event(command), cwd="/tmp"),
                        needle="禁止直接调用测量脚本", where=command)

    def test_block_reason_points_to_loop_py(self):
        """阻断原因必须给出正确做法（loop.py run），而不只是说「不行」。
        防：只拦不教 → agent 换个别名继续裸跑。"""
        code, msg = gate_check.check(_event("python3 bench/ab.py"), cwd="/tmp")
        _expect_blocked((code, msg), where="direct ab.py")
        assert "loop.py" in msg, "阻断原因里必须出现正确入口 loop.py"
        assert "run" in msg, "阻断原因里必须给出 run 子命令"

    @pytest.mark.parametrize("command", [
        "cd /workspace && python3 bench/ab.py --x",              # && 串联
        "true; python3 bench/ab.py --x",                          # ; 串联
        'python3 "bench/ab.py" --x',                              # 引号包路径
        "python3 '/workspace/skill/Plugins/ops/skills/op-gemm-bf16/bench/ab.py'",
        "bash -lc 'cd /tmp && python3 bench/ab.py'",              # shell 包装
        "python3 bench/ab.py | tee /tmp/out",                     # 管道
    ])
    def test_shell_shapes_are_blocked(self, command):
        """绕过 loop.py 的常见命令形态都要识别（&&、;、引号、绝对路径、bash -lc、管道）。
        防：正则只认字面 `python3 bench/ab.py`，加个 && 就漏。"""
        _expect_blocked(gate_check.check(_event(command), cwd="/tmp"),
                        needle="禁止直接调用测量脚本", where=command)

    def test_non_measurement_bash_is_allowed(self):
        """普通 Bash 命令不能被误拦。
        防：拦测量拦成「什么 Bash 都拦」→ agent 无法工作、hook 被摘。"""
        for cmd in ("ls -la", "git status --short", "cat report.md",
                    "python3 --version", "cd /tmp && ls"):
            _expect_allowed(gate_check.check(_event(cmd), cwd="/tmp"),
                            where=cmd)


# ──────────────────────────── 规矩 ②：优化实验前的 roofline 门 ────────────────────────────

class TestRooflineGate:
    """direction=baseline 豁免；优化类实验要求 roofline.json 存在且 layer 已归类。"""

    def test_baseline_direction_is_exempt(self, tmp_path):
        """direction=baseline 且没有 roofline.json ⇒ 放行（首轮还没有实测数）。
        防：把首轮基线也拦死 → 永远跑不出第一个数，卡死整个循环。"""
        card = _make_card(tmp_path, roofline=None)  # 故意缺 roofline
        _expect_allowed(gate_check.check(_event(_loop_cmd(card, "base-1")),
                                         cwd=str(tmp_path)),
                        where="baseline 豁免")

    def test_opt_without_roofline_is_blocked(self, tmp_path):
        """direction=optimization 缺 roofline.json ⇒ exit 2，原因指出缺 analysis。
        防：agent 跳过 roofline 直接优化，事后编个 layer 交差。"""
        card = _make_card(tmp_path, roofline=None)
        _expect_blocked(gate_check.check(_event(_loop_cmd(card, "opt-1")),
                                         cwd=str(tmp_path)),
                        needle="roofline", where="opt 缺 roofline")

    @pytest.mark.parametrize("roofline", [
        {"layer": "unknown"},          # 未归类
        {"layer": "measured"},         # 只有实测数、没有 layer 分析
        {"binding": "compute"},        # layer 字段缺失
    ])
    def test_uncategorized_layer_is_blocked(self, tmp_path, roofline):
        """layer 缺失/unknown/measured ⇒ 拦：那是「还没归类」，不是分析结论。
        防：agent 写个毛坯 roofline.json（layer=unknown）就把门骗开。"""
        card = _make_card(tmp_path, roofline=roofline)
        _expect_blocked(gate_check.check(_event(_loop_cmd(card, "opt-1")),
                                         cwd=str(tmp_path)),
                        needle="roofline", where="layer=%r" % (roofline,))

    @pytest.mark.parametrize("layer", [
        "implementation", "interface_split", "necessary_work",
        "compute", "memory", "latency", "mixed",
    ])
    def test_known_layer_is_allowed(self, tmp_path, layer):
        """layer 在已知枚举里 ⇒ 放行（分析已完成，可以进优化实验）。
        防：门太紧 → 有正经 roofline 也不让跑。"""
        card = _make_card(tmp_path, roofline={"layer": layer})
        _expect_allowed(gate_check.check(_event(_loop_cmd(card, "opt-1")),
                                         cwd=str(tmp_path)),
                        where="layer=%s" % layer)

    def test_self_invented_layer_is_blocked(self, tmp_path):
        """不在已知枚举里的自造 layer ⇒ 拦（枚举是公共判据，不能自创）。
        防：随便写 layer="fast" 绕过门。"""
        card = _make_card(tmp_path, roofline={"layer": "fast"})
        _expect_blocked(gate_check.check(_event(_loop_cmd(card, "opt-1")),
                                         cwd=str(tmp_path)),
                        needle="roofline", where="layer=fast")

    def test_broken_roofline_json_is_blocked(self, tmp_path):
        """roofline.json 不是合法 JSON ⇒ 拦（半截分析不能进优化）。
        防：文件写坏/写了一半被当成「有分析」。"""
        card = _make_card(tmp_path)
        (card / "roofline.json").write_text("{not json", encoding="utf-8")
        _expect_blocked(gate_check.check(_event(_loop_cmd(card, "opt-1")),
                                         cwd=str(tmp_path)),
                        needle="roofline", where="坏 JSON")

    def test_equals_form_of_card_flag_is_honored(self, tmp_path):
        """`-C=<卡>` 等号写法也要解析出卡路径并照样查 roofline。
        防：只认 `-C <卡>` 空格写法 → agent 写成 `-C=...` 就绕过 roofline 门。"""
        card = _make_card(tmp_path, roofline=None)
        cmd = _loop_cmd(card, "opt-1", card_opt="-C=")
        _expect_blocked(gate_check.check(_event(cmd), cwd=str(tmp_path)),
                        needle="roofline", where="-C= 等号形式")

    def test_card_discovered_from_cwd_when_flag_omitted(self, tmp_path):
        """没有 -C 时从 cwd 向上找 candidates.yaml，找到卡就照样查 roofline。
        防：agent 省略 -C（cwd 就在卡目录里）→ roofline 门失效。"""
        card = _make_card(tmp_path, roofline=None)
        cmd = "python3 -I /workspace/skill/Plugins/ops/engine/loop.py run opt-1"
        _expect_blocked(gate_check.check(_event(cmd), cwd=str(card)),
                        needle="roofline", where="cwd 推卡")

    def test_unknown_tag_is_left_to_loop_py(self, tmp_path):
        """tag 在 candidates.yaml 里查不到 ⇒ 放行，让 loop.py 自己去报错。
        防：hook 对未知 tag 乱猜 direction → 误拦正常流程。"""
        card = _make_card(tmp_path)
        _expect_allowed(gate_check.check(
            _event(_loop_cmd(card, "ghost-tag")), cwd=str(tmp_path)),
            where="未知 tag")

    def test_missing_card_is_left_to_loop_py(self, tmp_path):
        """-C 指向不存在的卡 ⇒ 放行，由 loop.py 报错（hook 不越权）。
        防：找不到卡就阻断 → 正常报错路径被 hook 抢先，报错信息还不可读。"""
        ghost = tmp_path / "no-such-card"
        _expect_allowed(gate_check.check(
            _event(_loop_cmd(ghost, "opt-1")), cwd=str(tmp_path)),
            where="-C 不存在的卡")

    def test_run_without_tag_is_allowed(self, tmp_path):
        """`loop.py run` 后面没有 tag（帮助/异常形态）⇒ 放行。
        防：解析失败时误拦。"""
        card = _make_card(tmp_path)
        cmd = "python3 -I /workspace/skill/Plugins/ops/engine/loop.py -C %s run" % card
        _expect_allowed(gate_check.check(_event(cmd), cwd=str(tmp_path)),
                        where="run 无 tag")


# ──────────────────────────── 退化事件（hook 不能自伤） ────────────────────────────

class TestDegenerateEvents:
    """事件不完整时一律放行 —— hook 自己坏掉不能锁死 agent。"""

    def test_empty_event_allows(self):
        """空事件 {} ⇒ exit 0。防：无人值守/非工具事件被误拦。"""
        _expect_allowed(gate_check.check({}, cwd="/tmp"), where="{}")

    def test_missing_tool_input_allows(self):
        """没有 tool_input 字段 ⇒ exit 0（不是 Bash 事件，没命令可判）。"""
        _expect_allowed(gate_check.check({"hook_event_name": "PreToolUse"},
                                         cwd="/tmp"), where="无 tool_input")

    def test_empty_command_allows(self):
        """tool_input 里没有 command ⇒ exit 0（Read/Write 等工具本来就没 command）。"""
        ev = {"hook_event_name": "PreToolUse", "tool_name": "Bash",
              "tool_input": {}}
        _expect_allowed(gate_check.check(ev, cwd="/tmp"), where="空 command")


# ──────────────────────────── 真进程冒烟（stdin → exit code） ────────────────────────────

class TestRealProcessStdin:
    """经 stdin 喂真子进程：证明 main() 的接线（读 stdin、退出码、stdout）没坏。"""

    def test_direct_bench_via_stdin_blocks(self, tmp_path):
        """真进程 + 直接跑 bench ⇒ 退出码 2 + stderr 有原因（Claude Code 看退出码）。
        防：纯函数是对的，但 main() 忘了 sys.exit / 读错字段 → 线上根本不生效。"""
        p = _run_hook(json.dumps(_event("python3 bench/ab.py")), tmp_path)
        assert p.returncode == 2, "exit 必须是 2（Claude Code 只在 exit=2 时阻断）"
        assert "禁止直接调用测量脚本" in p.stderr, "stderr 必须把原因回给 agent"
        d = json.loads(p.stdout.strip())
        assert d["decision"] == "block"
        assert "禁止直接调用测量脚本" in d["reason"]

    def test_baseline_loop_via_stdin_allows(self, tmp_path):
        """真进程 + baseline 卡（无 roofline）⇒ 退出码 0、stdout 无 decision。
        防：main() 把放行也当阻断（永远 exit 2 会锁死一切）。"""
        card = _make_card(tmp_path, roofline=None)
        p = _run_hook(json.dumps(_event(_loop_cmd(card, "base-1"))), tmp_path)
        assert p.returncode == 0, "baseline 必须放行"
        assert p.stdout.strip() == "", "放行时不应输出 decision JSON"
        assert p.stderr.strip() == ""

    def test_opt_without_roofline_via_stdin_blocks(self, tmp_path):
        """真进程 + 优化 tag 缺 roofline ⇒ 退出码 2。
        防：纯函数测试对了，但真实事件里 tool_input 解析路径不同导致漏拦。"""
        card = _make_card(tmp_path, roofline=None)
        p = _run_hook(json.dumps(_event(_loop_cmd(card, "opt-1"))), tmp_path)
        assert p.returncode == 2
        assert "roofline" in p.stderr

    def test_invalid_json_stdin_allows(self, tmp_path):
        """非法 JSON stdin ⇒ 退出码 0（hook 自己坏不能锁死 agent）。
        防：读 stdin 抛异常被当成阻断 → agent 一步都走不了。"""
        p = _run_hook("这不是 JSON {", tmp_path)
        assert p.returncode == 0, "hook 自己坏了要放行，不能锁死 agent"
        assert "decision" not in p.stdout


# ──────────────────────────── 负例自检：断言真的会红 ────────────────────────────

class TestAssertionsReallyRed:
    """把「已知会错」的结果喂给断言助手，必须抛 AssertionError。

    防的是：整个文件写成只测通过路径（或断言永真），跑到红不了，
    那它不是测试，是装饰。
    """

    def test_block_assertion_red_on_allow(self):
        """反例：把放行结果当阻断断言 ⇒ 必须红。"""
        with pytest.raises(AssertionError):
            _expect_blocked((ALLOW, ""), where="反例-把放行当阻断")

    def test_block_assertion_red_on_wrong_message(self):
        """反例：退出码对了但原因里没有关键指引 ⇒ 必须红。"""
        with pytest.raises(AssertionError):
            _expect_blocked((BLOCK, "别的原因"),
                            needle="禁止直接调用测量脚本",
                            where="反例-原因不对")

    def test_allow_assertion_red_on_block(self):
        """反例：把阻断结果当放行断言 ⇒ 必须红。"""
        with pytest.raises(AssertionError):
            _expect_allowed((BLOCK, "x"), where="反例-把阻断当放行")

    def test_allow_assertion_red_on_message_leak(self):
        """反例：放行却带阻断原因（会误导客户端）⇒ 必须红。"""
        with pytest.raises(AssertionError):
            _expect_allowed((ALLOW, "看起来像阻断"), where="反例-放行带阻断原因")
