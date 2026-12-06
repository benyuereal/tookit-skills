from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
ENGINE = REPO / "Plugins" / "ops" / "engine"
LOOP = ENGINE / "loop.py"

TASK_TYPES = frozenset({
    "card", "analyze", "direction", "implement", "ab_test", "ablate", "isa",
    "paired", "claim", "promote", "deliver", "sediment", "stop", "fix",
})

ACTION_ALIAS = {"ab_test": "run", "direction": "explore", "deliver": "report"}

RC0_ACTIONS = ("run", "baseline", "implement", "explore")

def _loop_env():
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("OPS_L3", None)          # 绝不进付费 L3
    env.pop("OPS_E2E_GPU", None)     # 绝不意外触发 GPU 用例
    return env

def run_loop(card, *args, timeout=180):
    cmd = [sys.executable, "-I", str(LOOP), "-C", str(card), *args]
    return subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout,
        cwd=str(Path(card).parent), env=_loop_env(), check=False)

def last_json(proc, what=""):
    for line in reversed(str(proc.stdout or "").strip().splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            return json.loads(line)
        except ValueError:
            continue
    raise AssertionError(
        "%s：stdout 末行没有合法 JSON\nrc=%r\nstdout 尾部=%r\nstderr 尾部=%r"
        % (what or "loop.py --json", proc.returncode,
           (proc.stdout or "")[-800:], (proc.stderr or "")[-800:]))

def json_command(card, *args, what=""):
    proc = run_loop(card, *args)
    return proc.returncode, last_json(proc, what or " ".join(args))
_CAND_EMPTY = """\
defaults:
  base: impl-ref
  rounds: 3
  bench_args: []
bottleneck:
  bound: memory
directions:
- id: baseline
  statement: 先量参考实现基线，作为后续改动的比较口径
  status: open
  refutes: 0
- id: fusion-boundary
  statement: 融合边界是否真的省掉一趟 HBM 往返
  status: open
  refutes: 0
candidates: []
refuted: []
"""

_CAND_ONE = """\
methods:
- id: memory.coalesced_access
  desc: 合并各段的首尾访存
  status: todo
defaults:
  base: impl-ref
  rounds: 3
  bench_args: []
bottleneck:
  bound: memory
directions:
- id: baseline
  statement: 先量参考实现基线，作为后续改动的比较口径
  status: open
  refutes: 0
- id: fusion-boundary
  statement: 融合边界是否真的省掉一趟 HBM 往返
  status: open
  refutes: 0
candidates:
- id: impl-fuse
  variant: __VARIANT__
  status: pending
  priority: 1
  level: P1
  direction: fusion-boundary
  class: memory-path
  action_class: reduce-bytes
  purpose: performance
  change_scope: 把两趟式实现改成单趟融合
  means: 单趟融合省掉一趟 HBM 往返
  expect: -10%
  expect_confidence: low
  expect_basis: 少一趟读写
  cost_account:
    saves: 少一趟 HBM 读写（字节量减半）
    adds: 无
    fits: 单趟实现，资源不变
    verdict: net_positive
    basis: 两趟→一趟，读两遍变读一遍
  expected_evidence: PMC 的 DRAM 读写下降、kernel 数 2→1
  precise_target_evidence: runs/loop/*.jsonl 里 tag=impl-fuse 的 cand_ms 对比 base_ms
refuted: []
"""

_VARI = """\
variants:
- name: impl-ref
  source: 本卡 _common.py 的参考实现
  status: reference
  role: correctness_only
  applies_to: [s0]
  mutates_inputs: false
  semantics:
    inputs: [x1]
    outputs: [y]
    mutates: []
    traffic_passes: 3
- name: v-fuse
  source: 单趟融合实现
  status: available
  role: competitor
  applies_to: [s0]
  mutates_inputs: false
  semantics:
    inputs: [x1]
    outputs: [y]
    mutates: []
    traffic_passes: 1
"""

_SHAPES = """\
s0:
  params:
    M: 128
    H: 512
  note: e2e 临时形状
"""

_CONTRACT = """\
tolerance:
  max_abs: 0.05
  cosine: 0.999
"""

_COMMON = """\
VARIANTS = ("impl-ref", "v-fuse")

def get_runner(name, **kw):
    return lambda *a, **k: None
"""

_IMPL = "def forward(x1):\n    return x1\n"

_ROOFLINE = {
    "schema": 1,
    "card": "op-e2e",
    "shape": None,
    "generated_by": "tests/e2e fixture",
    "layer": "implementation",
    "binding": "memory",
    "bound": "memory",
    "cu_count": 64,
    "launch_ctas": 128,
    "waves": 2.0,
    "resident_ctas_per_cu": 2,
    "binding_evidence": {"measured_us": 100.0, "bw_floor_us": 80.0},
    "layer_why": "访存为主，launch 已填满机器",
}

_ROOFLINE_MEASURED = {
    "schema": 1,
    "card": "op-e2e",
    "generated_by": "tests/e2e fixture",
    "layer": "measured",
    "cu_count": 64,
}

def _write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path

def make_card(root, state="runnable"):
    card = Path(root) / "op-e2e"
    card.mkdir(parents=True, exist_ok=True)
    _write(card / "candidates.yaml",
           _CAND_EMPTY if state in ("analyze", "blocked", "direction")
           else _CAND_ONE.replace("__VARIANT__",
                                  "v-fuse" if state == "runnable" else "v-todo"))
    if state == "bootstrap":
        return card
    _write(card / "_common.py", _COMMON)
    _write(card / "bench" / "ab.py", "# e2e 夹具：适配器桩（真跑由 GPU 用例覆盖）\n")
    _write(card / "shapes.yaml", _SHAPES)
    _write(card / "variants.yaml", _VARI)
    _write(card / "contract.yaml", _CONTRACT)
    _write(card / "baselines" / "impl.py", _IMPL)
    if state == "analyze":
        return card
    _write(card / "roofline.json", json.dumps(
        _ROOFLINE_MEASURED if state == "blocked" else _ROOFLINE,
        ensure_ascii=False, indent=2))
    if state in ("blocked", "direction"):
        return card
    if state in ("implement", "runnable"):
        return card
    raise ValueError("未知的 E2E 卡状态：%r（可选：bootstrap/analyze/blocked/"
                     "direction/implement/runnable）" % (state,))

class Schema:
    @staticmethod
    def keys(doc, keys, where):
        assert isinstance(doc, dict), "%s：顶层必须是 dict，实际 %r" % (where, type(doc))
        missing = [k for k in keys if k not in doc]
        assert not missing, "%s：缺字段 %r（实际字段 %r）" % (where, missing, sorted(doc))
    @staticmethod
    def type(doc, key, types, where):
        assert key in doc, "%s：缺字段 %r" % (where, key)
        assert isinstance(doc[key], types), (
            "%s：字段 %r 类型应为 %r，实际 %r"
            % (where, key, types, type(doc[key]).__name__))
    @staticmethod
    def list_of(doc, key, item_type, where, allow_empty=True):
        Schema.type(doc, key, list, where)
        if not allow_empty:
            assert doc[key], "%s：列表 %r 不能为空" % (where, key)
        for i, item in enumerate(doc[key]):
            assert isinstance(item, item_type), (
                "%s：%s[%d] 类型应为 %r，实际 %r"
                % (where, key, i, item_type, type(item).__name__))

@pytest.fixture()
def schema():
    return Schema

class LoopCLI:
    REPO = REPO
    LOOP = LOOP
    @staticmethod
    def run(card, *args, timeout=180):
        return run_loop(card, *args, timeout=timeout)
    @staticmethod
    def json(card, *args):
        assert "--json" in args, "loop_cli.json 只用于带 --json 的子命令"
        proc = run_loop(card, *args)
        return proc.returncode, last_json(proc, "loop.py " + " ".join(args))

@pytest.fixture()
def loop_cli():
    return LoopCLI

@pytest.fixture()
def card_factory(tmp_path):
    def _make(state="runnable", root=None):
        return make_card(tmp_path / (root or "card"), state)
    return _make

@pytest.fixture()
def repo_root():
    return REPO
