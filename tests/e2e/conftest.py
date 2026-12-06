# -*- coding: utf-8 -*-
"""`tests/e2e/` 的共享夹具：临时卡构造 + 子进程调 `loop.py`。

## 这个目录测什么（与 `Plugins/ops/tests/` 的分工）

`Plugins/ops/tests/` 是**单元测试**：直接 import 引擎模块、测纯函数与契约，
单文件秒级。`tests/e2e/` 是**端到端**：走 agent 真正会执行的那条路
（`python3 -I engine/loop.py -C <卡> <子命令>`），断言多步串起来之后的
JSON 契约与状态流。按 `docs/operations/TESTING.md`：单元测试先跑，E2E 最后跑。

## 三条硬纪律

1. **只碰临时卡**：卡一律用 `make_card()` 在 `tmp_path` 里现造，绝不改仓库
   真实卡 / `runs/` 账本。loop.py 的 memory 索引也因「卡不在仓库内」自动关闭
   （见 `loop_ledger.py::append_record`），不需要额外开关。
2. **无 GPU 也能跑**：E2E-1/2/3 全离线；需要真 GPU 的只放在 `test_e2e_gpu.py`
   并打 `@pytest.mark.gpu`，默认声明式 skip。
3. **不进付费链**：显式清掉 `OPS_L3`，E2E 绝不启动 claude 会话。

## 临时卡的状态签名（`make_card(state=...)`）

按真实生命周期逐级加产物，对应 `engine/plan/decisions.py` 的判定器顺序：

    bootstrap → card      （只有 candidates.yaml：卡骨架缺件）
    analyze   → analyze   （6 件套齐、缺 roofline.json：先分析）
    blocked   → analyze   （roofline.json 存在但 layer 不可用：分析层矛盾）
    direction → direction （分析齐、队列空：先定方向出题）
    implement → implement （有候选、变体未实现：写实现）
    runnable  → ab_test   （候选变体已实现可跑：跑实验）

`make_card` 返回卡目录 `Path`；同一 `root` 下多次调用会复用目录（幂等覆盖）。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

#: 仓库根：tests/e2e/conftest.py -> parents[0]=tests/e2e, [1]=tests, [2]=仓库根
REPO = Path(__file__).resolve().parents[2]
ENGINE = REPO / "Plugins" / "ops" / "engine"
LOOP = ENGINE / "loop.py"

#: `loop.py` 的 12 类 task_type + 两个异常分支（见 plan/decisions.py 文档串）
TASK_TYPES = frozenset({
    "card", "analyze", "direction", "implement", "ab_test", "ablate", "isa",
    "paired", "claim", "promote", "deliver", "sediment", "stop", "fix",
})

#: task_type → 老字段 action 的兼容别名（见 plan/decisions.py 文档串）
ACTION_ALIAS = {"ab_test": "run", "direction": "explore", "deliver": "report"}

#: `next` 的 rc 契约（loop_views.py::cmd_next）：
#: 只有这些 action 返回 0，其余返回 1（=「这一步需要人/上游补齐」的信号，
#: 不是错误码）。E2E 用这条锁住「rc 别被无意改掉」。
RC0_ACTIONS = ("run", "baseline", "implement", "explore")


# ---------------------------------------------------------------------------
# 子进程调用
# ---------------------------------------------------------------------------

def _loop_env():
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("OPS_L3", None)          # 绝不进付费 L3
    env.pop("OPS_E2E_GPU", None)     # 绝不意外触发 GPU 用例
    return env


def run_loop(card, *args, timeout=180):
    """跑一次 `python3 -I loop.py -C <card> <args>`（不消费成败，返回 CompletedProcess）。"""
    cmd = [sys.executable, "-I", str(LOOP), "-C", str(card), *args]
    return subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout,
        cwd=str(Path(card).parent), env=_loop_env(), check=False)


def last_json(proc, what=""):
    """取 stdout **末行**合法 JSON（`--json` 契约：日志走 stderr，末行是契约行）。"""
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
    """跑一条 `--json` 子命令 → (rc, doc)。JSON 契约行必须存在（失败路径也要有）。"""
    proc = run_loop(card, *args)
    return proc.returncode, last_json(proc, what or " ".join(args))


# ---------------------------------------------------------------------------
# 临时卡夹具：按状态签名逐级加产物
# ---------------------------------------------------------------------------

#: candidates.yaml：空队列（direction 状态用）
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

#: candidates.yaml：一条**登记完整**的待做候选（variant 由占位符注入）。
#: cost_account / expected_evidence / precise_target_evidence 是 preflight 的
#: 三个硬字段，缺一个 next 就会落到 fix（不是 implement），见 plan/preflight.py。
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

#: 一份「分析层已完成」的 roofline.json：layer=implementation / binding=memory，
#: launch 几何填满机器（launch_ctas>=cu_count、resident>=2）→ selfdev.diagnose
#: 判 ok。刻意用**最小字段集**：E2E 断言的是契约，不是 derive 的算法。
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

#: roofline 存在但 layer 不可消费（层级判不出来 = 「未知」，不许猜）→ analyze 判 blocked。
#: 刻意**不写 launch 几何**：有 launch_ctas/resident 时 selfdev 会用真实几何反推出
#: implementation 并覆盖声明值；没有几何时 derive 只能判 measured → 不可 explore。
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
    """在 `root` 下造一张**临时卡**并返回卡目录（`root` 一般是 `tmp_path`）。

    `state` 见模块 docstring 的状态签名表。调用只写 `root` 之内，绝不碰仓库。
    """
    card = Path(root) / "op-e2e"
    card.mkdir(parents=True, exist_ok=True)

    # ① bootstrap：只有 candidates.yaml（故意缺 _common.py / bench/ab.py）
    _write(card / "candidates.yaml",
           _CAND_EMPTY if state in ("analyze", "blocked", "direction")
           else _CAND_ONE.replace("__VARIANT__",
                                  "v-fuse" if state == "runnable" else "v-todo"))
    if state == "bootstrap":
        return card

    # ② analyze：6 件套齐（candidates / _common / bench / shapes / variants / contract）
    _write(card / "_common.py", _COMMON)
    _write(card / "bench" / "ab.py", "# e2e 夹具：适配器桩（真跑由 GPU 用例覆盖）\n")
    _write(card / "shapes.yaml", _SHAPES)
    _write(card / "variants.yaml", _VARI)
    _write(card / "contract.yaml", _CONTRACT)
    _write(card / "baselines" / "impl.py", _IMPL)
    if state == "analyze":
        return card

    # ③ direction / blocked：加了 roofline.json（blocked 的 layer 不可消费）
    _write(card / "roofline.json", json.dumps(
        _ROOFLINE_MEASURED if state == "blocked" else _ROOFLINE,
        ensure_ascii=False, indent=2))
    if state in ("blocked", "direction"):
        return card

    # ④ implement / runnable：candidates.yaml 已带一条完整登记的候选
    if state in ("implement", "runnable"):
        return card
    raise ValueError("未知的 E2E 卡状态：%r（可选：bootstrap/analyze/blocked/"
                     "direction/implement/runnable）" % (state,))


# ---------------------------------------------------------------------------
# JSON schema 断言助手（不引入 jsonschema 依赖，只断言结构契约）
# ---------------------------------------------------------------------------

class Schema:
    """极简 JSON 结构断言：字段存在 / 类型 / 列表元素类型。

    为什么不用 jsonschema：这是 E2E 冒烟，断言的是调用方**实际消费的字段**；
    引入第三方库会让「有没有装 jsonschema」变成新的环境依赖。
    """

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
    """`schema.keys(...)` / `schema.type(...)` / `schema.list_of(...)` 断言助手。"""
    return Schema


# ---------------------------------------------------------------------------
# pytest 夹具
# ---------------------------------------------------------------------------

class LoopCLI:
    """跑 `loop.py` 子命令的小门面（路径与子进程细节留在 conftest 一处）。"""

    REPO = REPO
    LOOP = LOOP

    @staticmethod
    def run(card, *args, timeout=180):
        return run_loop(card, *args, timeout=timeout)

    @staticmethod
    def json(card, *args):
        """跑一条 `--json` 子命令 → (rc, doc)；JSON 契约行缺失即失败。"""
        assert "--json" in args, "loop_cli.json 只用于带 --json 的子命令"
        proc = run_loop(card, *args)
        return proc.returncode, last_json(proc, "loop.py " + " ".join(args))


@pytest.fixture()
def loop_cli():
    return LoopCLI


@pytest.fixture()
def card_factory(tmp_path):
    """返回 `make_card` 的绑定版本：`card_factory("direction")` → 卡目录。

    加 `root=` 可让不同状态各用**独立目录**：`status`/`next` 等只读命令也会在卡里
    建空的 `runs/loop/`（`has_run` 会因此变化），逐级推进时若复用同一目录，
    后面的状态会带着前面状态留下的 `runs/` 副作用 —— 独立目录才是干净的状态签名。
    """
    def _make(state="runnable", root=None):
        return make_card(tmp_path / (root or "card"), state)
    return _make


@pytest.fixture()
def repo_root():
    return REPO
