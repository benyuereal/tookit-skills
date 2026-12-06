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

from _case_matrix import run_unittest_cases

BLOCK = ops_gate.BLOCK
ALLOW = ops_gate.ALLOW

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
    return opgate_checks.Checks(REPO)

def _make_card(root, candidates=CANDIDATES_YAML, roofline=None):
    card = Path(root) / "cards" / "op-demo"
    card.mkdir(parents=True, exist_ok=True)
    (card / "candidates.yaml").write_text(candidates, encoding="utf-8")
    if roofline is not None:
        body = roofline if isinstance(roofline, str) else json.dumps(
            roofline, ensure_ascii=False)
        (card / "roofline.json").write_text(body, encoding="utf-8")
    return card

def _loop_cmd(card, tag, card_opt="-C "):
    return ("python3 -I /workspace/skill/Plugins/ops/engine/loop.py "
            "%s%s run %s --bench-std results/bench_std.json"
            % (card_opt, card, tag))

def _blocked(probs, needle=None, where=""):
    assert probs, "%s: 已知会错的 fixture 居然被放行 —— 规矩漏了" % where
    msgs = [m for _, m in probs]
    if needle:
        assert any(needle in m for m in msgs), (
            "%s: 阻断原因里缺关键指引 %r；实际=%r" % (where, needle, msgs))
    return msgs

def _allowed(probs, where=""):
    assert not probs, "%s: 应放行却阻断，msg=%r" % (where, probs)

class TestDirectMeasureBlocked:
    @pytest.mark.parametrize("command", [
        "python3 Plugins/ops/skills/op-gemm-bf16/bench/ab.py --shape 1",
        "python3 -I /workspace/tookit-skills/Plugins/ops/skills/op-flash-mla/bench/acc_probe.py",
        "python3 bench/ab.py",
        "python3 ab.py --warmup 10",
    ])
    def test_direct_measure_script_is_blocked(self, command):
        _blocked(_checks().check_direct_measure(command),
                 needle="禁止直接调用测量脚本", where=command)
    def test_block_reason_points_to_engine(self):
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
        "python3 -I /x/loop.py -C /tmp/card run base-1 && python3 bench/ab.py",
    ])
    def test_shell_shapes_are_blocked(self, command):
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
        _allowed(_checks().check_direct_measure(command), where=command)

class TestRooflineGate:
    def test_baseline_direction_is_exempt(self, tmp_path):
        card = _make_card(tmp_path, roofline=None)  # 故意缺 roofline
        probs, _notes = _checks().check_roofline(_loop_cmd(card, "base-1"),
                                                 cwd=str(tmp_path))
        _allowed(probs, where="baseline 豁免")
    def test_opt_without_roofline_is_blocked(self, tmp_path):
        card = _make_card(tmp_path, roofline=None)
        probs, _notes = _checks().check_roofline(_loop_cmd(card, "opt-1"),
                                                 cwd=str(tmp_path))
        _blocked(probs, needle="roofline", where="opt 缺 roofline")
    @pytest.mark.parametrize("layer", [
        "implementation", "interface_split", "necessary_work",
        "compute", "memory", "latency", "mixed",
    ])
    def test_known_layer_is_allowed(self, tmp_path, layer):
        card = _make_card(tmp_path, roofline={"layer": layer})
        probs, _notes = _checks().check_roofline(_loop_cmd(card, "opt-1"),
                                                 cwd=str(tmp_path))
        _allowed(probs, where="layer=%s" % layer)
    def test_run_without_tag_is_allowed(self, tmp_path):
        card = _make_card(tmp_path)
        cmd = ("python3 -I /workspace/skill/Plugins/ops/engine/loop.py "
               "-C %s run" % card)
        probs, _notes = _checks().check_roofline(cmd, cwd=str(tmp_path))
        _allowed(probs, where="run 无 tag")

pytestmark = pytest.mark.integration
