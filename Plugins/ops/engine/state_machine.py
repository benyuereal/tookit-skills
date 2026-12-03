#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""state_machine —— 轻量级状态机骨架（**外层**包住 `plan_next`，不替换它）。

## 为什么要有它（2026-12-03）

今天挖出 6 个死锁，本质都是「**节点没有出口条件**」。根因不是 `plan_next` 判得
不对（12 类判定是好的），而是它**无状态重算**：每次从文件重新推断下一步 ——
同一状态可能判出不同结果（flip-flop）、卡住时没有「现在第几步」可查、重试次数
无处记录（无限循环）。

这里加显式状态：`<卡>/runs/state.json` 落盘「第几步 + 重试次数 + 失败方案 +
已跳过任务」，主循环**每步都落盘**（断点可续跑），路由由**表**决定（节点只返回
「做了什么 + 成没成」，无权决定下一步）。

## 与现有代码的关系（不重写，包一层）

    loop.py status → plan_next() → 给一条 cmd → agent 自己决定做不做
    新增 loop.py state → state_machine.run()
                          ↓
                       每个 Step 内部仍调 plan_next() 拿具体 cmd
                          ↓
                       但「进哪个 Step」由本文件 ROUTER 决定

**不动**：`plan_next` 的 12 类判定、`toolbox`、`persist`、hooks。

## 五个出口（实测：真臂 100% 被预算砍死，什么都没留）

    wave3  exit_code=-9 (SIGKILL) budget=900
    1800b  exit_code=-9 (SIGKILL) budget=1800

两次都不是自己决定结束。所以主循环有五个**显式**出口；`budget_85pct` 是硬要求
（留 15% 写 report.md / 落 bench_std），不能等 SIGKILL 把整轮收走：

    ① max_iterations   轮次上限          → FAILED（best_effort，保留 best_ms）
    ② retry_exceeded   同步重试 > 3      → FAILED（best_effort）
    ③ budget_85pct     预算用掉 85%      → FINISHED（best_effort，转去交付）
    ④ target_met       must_beat 全通过  → FINISHED（业务终止；先走完归因链）
    ⑤ at_floor         remaining < 0.10  → FINISHED（业务终止）

终止原因写进 `state.json` 顶层 `reason` + `terminated{...}`，并追加一条
`history[-1].reason`，**可审计**。

## LLM 只在两个节点参与（其余全是硬计算）

    ANALYZING / GENERATING → 调 Claude（复用 iterate.render_prompt + backends.ClaudeAgent）
    BASELINE / PROFILING / EVALUATING / ABLATING → 纯命令，不调 LLM

`claude -p` 每次是**新进程、无对话历史**（冷启动）。真臂实测 15 分钟里 67% 时间
在侦察（读 1410 行），所以每次 prompt 都由状态机注入「你现在在哪」
（`_position_block`）：第几轮 / 当前 Step / 上一步结果 / 已失败方案 / 当前最强 /
目标门槛 —— 让它不用自己推断，只读 BRIEF + state.json。

## 不泄题

prompt / plan / gate 的文案里只有**数据**（轮次、阈值、产物缺什么），没有
「瓶颈是 X、该改 Y」这类结论。gate 对 ANALYZING 只查「plan 有没有引用 binding
这个字段名」，不评判方案对错。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

# ── StrEnum 兼容：容器是 Python 3.10（`enum.StrEnum` 3.11 才有）
try:
    from enum import StrEnum as _StrEnum
except ImportError:                                    # pragma: no cover
    class _StrEnum(str, Enum):
        def __str__(self):
            return str(self.value)


# ════════════════════════════════════════════════════════ 常量

#: 状态文件（业主决策 3：`<卡>/runs/state.json`，随 attempt 复制，有状态但不跨臂）
STATE_REL = Path("runs") / "state.json"

#: schema 版本。读不懂就当「没有状态」重新开始（不猜字段含义）
SCHEMA = 1

#: 格式标记。**不能只靠 schema 数字**：同一天里别的状态机草稿也写 `schema: 1`，
#: 但字段布局不同（`iteration` 从 0 起、终止原因叫 `reason` 在顶层且无
#: `terminated`）。只认数字会把别人的状态当自己的读进来 → step=FINISHED、
#: iteration=0 这种"看起来跑完了"的假状态。标记缺失一律当外来文件备份后重来。
FORMAT = "state_machine/v1"

#: 同一步失败多少次判死（设计 §3：`retry > 3` 才 FAILED）
MAX_RETRY = 3

#: 主循环 history 上限（兜底保险丝；正常由 retry/预算出口先命中）
MAX_HISTORY = 240

#: 地板判据（复用 `scripts/advance.py::AT_FLOOR`：remaining < 0.10 ⇒ 别再折腾）
AT_FLOOR = 0.10

#: 预算软线：用掉 85% 就主动收尾，留 15% 做交付
BUDGET_SOFT_RATIO = 0.85

#: 单条子命令超时（run/ablate 都可能跑 bench）
CMD_TIMEOUT_S = 3600

#: 归因链（ABLATING 是一大步，内部按这个顺序走；blocked 记 skipped 不堵链）
ABLATE_CHAIN = ("ablate", "isa", "paired", "claim", "promote")

#: 终止原因 → 终态。业务终止 / 优雅收尾记 FINISHED，硬失败记 FAILED。
_TERMINAL_STEP = {
    "target_met": "FINISHED",
    "at_floor": "FINISHED",
    "chain_done": "FINISHED",
    "budget_85pct": "FINISHED",      # 主动收尾去交付，不是失败
    "max_iterations": "FAILED",      # 设计 §3：轮次用尽 → FAILED（保留 best_ms）
    "retry_exceeded": "FAILED",
    "history_cap": "FAILED",
    "chain_stuck": "FAILED",         # 归因链无法前进（产物没落地）—— 判死但留证
}

_ENGINE_DIR = Path(__file__).resolve().parent


# ════════════════════════════════════════════════════════ 加载器

def _load(name):
    """加载 `engine/<name>.py`（key 与 `loop.py::_engine` 一致，共用同一份）。

    先把 engine/ 放进 `sys.path` 再 exec：兄弟模块里有 `from _loader import ...`
    这种裸 import（ablate.py 就是），不加路径会 `ModuleNotFoundError`。
    先挂 `sys.modules` 再 exec，避免同一文件被执行两遍导致模块级缓存分裂。
    失败返回 None（单文件部署是真实形态，缺兄弟模块不是程序错误）。
    """
    key = "_ops_engine_" + name
    if key in sys.modules:
        return sys.modules[key]
    path = _ENGINE_DIR / (name + ".py")
    if not path.is_file():
        return None
    import importlib.util
    d = str(_ENGINE_DIR)
    if d not in sys.path:
        sys.path.insert(0, d)
    spec = importlib.util.spec_from_file_location(key, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        del sys.modules[key]                 # 失败的模块不许留在缓存里
        raise
    return mod


def _nextstep():
    """`engine/nextstep.py`（用 loop.py 同一个 key，避免加载出第二份策略）。"""
    key = "_engine_nextstep"
    if key in sys.modules:
        return sys.modules[key]
    import importlib.util
    spec = importlib.util.spec_from_file_location(key, str(_ENGINE_DIR / "nextstep.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        del sys.modules[key]
        raise
    return mod


def _plan_next(card):
    """**唯一的策略入口**（单测 monkeypatch 这一个就够了，不必假装整条链）。

    只是转发，不重写 `plan_next` 的任何判定 —— 状态机是外层骨架。
    """
    return _nextstep().plan_next(card)


def _load_script(name):
    """加载仓库 `scripts/<name>.py`（key 与 `engine/_loader.py::script` 同构）。"""
    key = "_op_script_" + name
    if key in sys.modules:
        return sys.modules[key]
    p = _repo_root() / "scripts" / (name + ".py")
    if not p.is_file():
        return None
    import importlib.util
    spec = importlib.util.spec_from_file_location(key, str(p))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        del sys.modules[key]
        raise
    return mod


def _repo_root():
    """仓库根（找 `.git`）。engine/ 在 `Plugins/ops/` 下，上 3 层是根。"""
    return next((p for p in Path(__file__).resolve().parents if (p / ".git").exists()),
                Path(__file__).resolve().parents[3])


def _now_ts():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _clock():
    """时间源。单测 monkeypatch 它就能验预算出口，不用真睡。"""
    return time.time()


# ════════════════════════════════════════════════════════ 状态定义（设计 §1）

class Step(_StrEnum):
    """7 个 Step（另有 FINISHED / FAILED 两个终态）。

    与 12 类 task_type 是**映射**不是替换：Step 是「第几大步」，task_type 是
    「这一步内部具体做哪个动作」，仍由 `plan_next` 给。
    """
    INIT = "INIT"                  # 卡就绪、基线待测
    BASELINE = "BASELINE"          # 测当前最强
    PROFILING = "PROFILING"        # PMC + roofline（硬数据，不许 LLM 跳过）
    ANALYZING = "ANALYZING"        # LLM 定方向（输入=硬数据，输出=plan）
    GENERATING = "GENERATING"      # LLM/forge 生成 K 个分支
    EVALUATING = "EVALUATING"      # 硬评测（run + acc + must_beat）
    ABLATING = "ABLATING"          # 归因（一大步：ablate→isa→paired→claim→promote）
    FINISHED = "FINISHED"
    FAILED = "FAILED"


@dataclass
class Context:
    """状态机的全部可变状态。**唯一真源是落盘的 `runs/state.json`**。

      进度组  step / iteration / max_iterations / history
      判据组  best_ms / must_beat / target_met / at_floor / last_eval
      记账组  retry / failed_plans / done_tasks / skipped / blocked / terminated
    """
    card: Path
    step: Step = Step.INIT
    iteration: int = 1
    max_iterations: int = 5

    history: list = field(default_factory=list)
    retry: dict = field(default_factory=dict)
    failed_plans: list = field(default_factory=list)
    done_tasks: dict = field(default_factory=dict)      # {task: True | "skipped"}
    skipped: list = field(default_factory=list)
    blocked: str = None

    best_ms: dict = field(default_factory=dict)
    must_beat: dict = field(default_factory=dict)
    last_eval: dict = None
    plan_md: str = ""
    branches: list = field(default_factory=list)

    target_met: bool = False
    at_floor: bool = False
    evaluated: bool = False
    terminated: dict = None
    chain_stuck: str = None            # 归因链卡在哪个 task（判死时留证）

    # ── 运行期字段（不落盘）
    dry_run: bool = False
    backend: object = None
    started_at: float = None
    budget_s: float = None

    _PERSIST = ("step", "iteration", "max_iterations", "history", "retry",
                "failed_plans", "done_tasks", "skipped", "blocked", "best_ms",
                "must_beat", "last_eval", "plan_md", "branches", "target_met",
                "at_floor", "evaluated", "terminated", "chain_stuck")

    def to_doc(self):
        """落盘 dict（**字段顺序固定**：同样的状态两次 save 逐字节相同）。"""
        d = {"schema": SCHEMA, "format": FORMAT, "card": self.card.name,
             "step": str(self.step), "iteration": self.iteration,
             "max_iterations": self.max_iterations}
        for k in self._PERSIST:
            if k in ("step", "iteration", "max_iterations"):
                continue
            d[k] = getattr(self, k)
        # 顶层 `reason` 供 grep / 交付门读；`terminated` 带完整审计信息
        d["reason"] = (self.terminated or {}).get("reason")
        d["terminated"] = self.terminated
        return d

    @classmethod
    def from_doc(cls, card, doc):
        ctx = cls(card=Path(card))
        for k in cls._PERSIST:
            if k not in doc:
                continue
            v = doc[k]
            if k == "step":
                try:
                    v = Step(str(v))
                except ValueError:
                    v = Step.INIT
            setattr(ctx, k, v)
        return ctx


# ════════════════════════════════════════════════════════ 状态文件（设计 §2）

def state_path(card):
    return Path(card) / STATE_REL


def new_state(card, max_iterations=5):
    return Context(card=Path(card), max_iterations=int(max_iterations))


def load_state(card, max_iterations=None):
    """读 `<卡>/runs/state.json` → Context；没有 / 读坏 / schema 不认识 → None。

    **坏文件不当空状态直接覆盖**：先备份成 `state.json.broken-<ts>`。否则
    「文件写坏了」会看起来像「这是第一轮」，白跑一整轮。
    """
    p = state_path(card)
    try:
        raw = p.read_text(encoding="utf-8")
    except OSError:
        return None
    try:
        doc = json.loads(raw)
    except ValueError:
        _backup(p, "broken")
        return None
    if (not isinstance(doc, dict) or doc.get("schema") != SCHEMA
            or doc.get("format") != FORMAT):
        _backup(p, "foreign")
        return None
    ctx = Context.from_doc(card, doc)
    # iteration 从 1 起（它是**已完成轮次数**）。落盘里出现 0/负数说明文件被
    # 手工改过或来自别的实现 —— 归一到 1，别让 `iteration % 2` 的判据飘。
    ctx.iteration = max(1, int(ctx.iteration or 1))
    if max_iterations:
        ctx.max_iterations = int(max_iterations)
    return ctx


def _backup(p, tag):
    """把认不出来的状态文件挪到旁边留证（**不删**）。

    文件名带**序号去重**：同一秒内连跑两次 `--reset` 时，纯时间戳会覆盖第一份
    备份 —— 而"备份被覆盖"等于证据丢失，比不备份更坏（实测踩到）。
    """
    stamp = time.strftime("%Y%m%dT%H%M%S")
    try:
        for i in range(0, 1000):
            suffix = stamp if i == 0 else "%s-%d" % (stamp, i)
            dst = p.with_name("%s.%s-%s" % (p.name, tag, suffix))
            if not dst.exists():
                os.replace(p, dst)
                return dst
        return None
    except OSError:
        return None


def save_state(card, ctx):
    """原子写：先写同目录临时文件再 `os.replace`。

    中途被 SIGKILL 也不会留下半个 JSON（实测真臂就是被 -9 砍死，半截状态文件
    比没有状态更坏）。幂等由「save 只序列化、不追加 history」保证。
    """
    p = state_path(card)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(ctx.to_doc(), ensure_ascii=False, indent=2) + "\n"
    tmp = p.with_name(".%s.tmp-%d" % (p.name, os.getpid()))
    tmp.write_text(data, encoding="utf-8")
    os.replace(tmp, p)
    return p


def reset_state(card):
    """重置到 INIT（谨慎）：老状态先备份成 `state.json.bak-<ts>`，**不删**。"""
    p = state_path(card)
    bak = _backup(p, "bak") if p.exists() else None
    ctx = new_state(card)
    save_state(card, ctx)
    return ctx, bak


# ════════════════════════════════════════════════════════ 判据刷新（复用现有）

def _read_json(p):
    try:
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _roofline(card):
    """roofline.json（derive.py 的正式产物）。读卡统一走 `engine/card.py`。"""
    c = _load("card")
    try:
        return c.load_roofline(card) if c is not None else _read_json(Path(card) / "roofline.json")
    except Exception:                                    # noqa: BLE001
        return _read_json(Path(card) / "roofline.json")


def _receipts(card):
    try:
        return sorted((Path(card) / "runs" / "receipts").glob("*.json"))
    except OSError:
        return []


def _analyze_cmd(card):
    """补分析命令（**唯一实现是 `nextstep.analyze_cmd`**，这里只做防炸转发）。"""
    try:
        return _nextstep().analyze_cmd(card)
    except Exception:                                    # noqa: BLE001
        return ""


def _refresh_evidence(ctx):
    """刷新 best_ms / must_beat。**判据来源只有两处，不在这里发明阈值**：

    · best_ms  ← `runs/loop/*.jsonl` 里**真接受**的记录（`decisions.is_accepted`），
                 按 shape 取最小 cand_ms；
    · must_beat ← 题面 `definition.json::must_beat`（`scripts/brief.py::read_must_beat`，
                 与 harness 的 `enforce_progress` 同源）。

    读不到 must_beat 时 `target_met` 恒 False：**未知 ≠ 达标**。
    """
    ns = _nextstep()
    dec = _load("decisions")
    best = {}
    try:
        recs = ns.read_records(Path(ctx.card))
    except Exception:                                    # noqa: BLE001
        recs = []
    for r in recs:
        if not isinstance(r, dict):
            continue
        try:
            accepted = (dec.is_accepted(r.get("decision")) if dec is not None
                        else str(r.get("decision") or "").startswith("ACCEPTED"))
        except Exception:                                # noqa: BLE001
            accepted = False
        if not accepted:
            continue
        ms = r.get("cand_ms")
        if isinstance(ms, bool) or not isinstance(ms, (int, float)):
            continue
        try:
            shape = ns.rec_shape_name(r) or "_default"
        except Exception:                                # noqa: BLE001
            shape = "_default"
        if shape not in best or float(ms) < float(best[shape]):
            best[shape] = float(ms)
    ctx.best_ms = best

    mb = {}
    try:
        brief = _load_script("brief")
        got = brief.read_must_beat(Path(ctx.card))[0] if brief is not None else None
        if isinstance(got, dict):
            mb = {str(k): float(v) for k, v in got.items()
                  if isinstance(v, (int, float)) and not isinstance(v, bool)}
    except Exception:                                    # noqa: BLE001
        mb = {}
    ctx.must_beat = mb
    return ctx


def _judge_target(ctx):
    """`target_met`：**must_beat 全 shape 严格通过**。未知一律不算达标。"""
    if not ctx.must_beat:
        return {"met": False, "why": "题面没有 must_beat（或读不到）—— 未知≠达标"}
    miss = []
    for shape, thr in ctx.must_beat.items():
        got = ctx.best_ms.get(shape)
        if got is None:
            miss.append("%s 无实测" % shape)
        elif float(got) >= float(thr):
            miss.append("%s %.6f ≥ %.6f" % (shape, got, thr))
    return {"met": not miss, "why": ("全 shape 达标" if not miss else "；".join(miss))}


def _floor_remaining(ctx):
    """remaining（复用 `engine/floor.py`；算不出返回 None —— 不自己算地板）。"""
    fl = _load("floor")
    if fl is None:
        return None
    try:
        f = fl.resolve(Path(ctx.card), sources=("roofline",))
    except Exception:                                    # noqa: BLE001
        return None
    rem = getattr(f, "remaining", None)
    return rem if isinstance(rem, (int, float)) and getattr(f, "ok", False) else None


# ════════════════════════════════════════════════════════ 硬门（设计 §5）

def check_gate(ctx):
    """每个 Step 的硬门：返回**非空字符串 = blocked（不前进）**，None = 放行。

    **门在节点之前检查**，保护的是「不许在没有硬数据的情况下假装做过了」，
    所以查的是**该步赖以成立的输入/产物**（PROFILING 查 roofline、ANALYZING 查
    binding、EVALUATING 查分支）。

    节点**自己产出的**东西（receipts / plan_md / bench_std）在节点返回值里判
    （`ok=False` → 重试）。§5 表里「BASELINE 要有 receipts」是**产物判据**，
    实现落在 `_node_baseline` 的返回值——否则第一次进这一步就会被自己的产物卡死。
    """
    step, card = ctx.step, Path(ctx.card)

    if step == Step.BASELINE:
        if not (card / "bench" / "ab.py").is_file():
            return "缺 bench/ab.py（没有测量入口，基线测不出来）—— 先补卡骨架"

    elif step == Step.PROFILING:
        roof = _roofline(card)
        if not roof:
            cmd = _analyze_cmd(card)
            return ("缺 roofline.json（分析层没产出）—— 状态机不许 LLM 跳过 PMC；"
                    "先跑：%s" % (cmd or "derive.py（见 nextstep 的 analyze 分支）"))
        pc = roof.get("pmc_crosscheck")
        if not isinstance(pc, dict) or not pc:
            return ("roofline.json 缺 pmc_crosscheck（A2 自洽门：叙述与 PMC 实测"
                    "无法对账）—— 补完分析再往下走")

    elif step == Step.ANALYZING:
        binding = str((_roofline(card) or {}).get("binding") or "").strip()
        if not binding:
            return "roofline.json 没有 binding（分析层结论缺失）—— 不许猜，先补分析"
        if ctx.plan_md and binding not in str(ctx.plan_md):
            return ("plan 没有引用 binding=%r（只查有没有引用字段名，不评判方案对错）"
                    % binding)

    elif step == Step.GENERATING:
        if not str(ctx.plan_md or "").strip() and not ctx.branches:
            return "ANALYZING 没有产出 plan —— 不许直接生成（节点无权跳过分析）"
        bad = _branches_compile_error(ctx)
        if bad:
            return bad

    elif step == Step.EVALUATING:
        if not ctx.branches:
            return "GENERATING 没有产出任何分支 —— 没有可评测的对象"
        bs = card / "results" / "bench_std.json"
        if bs.is_file():
            miss = _five_tuple_missing(_read_json(bs))
            if miss:
                return ("results/bench_std.json 缺五元组 %s —— 交付口径不完整，"
                        "不可 claim" % ",".join(miss))

    # INIT / ABLATING / 终态：没有额外门。
    # ABLATING 的门是**路由不变式**（每个 task 要么 done 要么 skipped，见
    # `_route_ablating`），不在这里查 —— 否则会把「blocked 应记 skipped 继续」
    # 变成「整链停下」，正是本次要修的孤儿契约。
    return None


def _five_tuple_missing(doc):
    """五元组齐不齐（判据只有 `loop.py::_five_tuple_of` 一份，这里只读字段名）。"""
    need = {"caliber": "sha256", "code": "impl_sha256", "env": "sclk_mhz",
            "window": "contention", "denominator": "variant"}
    miss = []
    for k, sub in need.items():
        blk = doc.get(k)
        if not isinstance(blk, dict) or blk.get(sub) in (None, ""):
            miss.append(k)
    return miss


def _branches_compile_error(ctx):
    """分支能 py_compile 吗（只对**落成文件**的分支查；名字型分支跳过）。"""
    import py_compile
    for b in ctx.branches or []:
        if not isinstance(b, dict) or not b.get("path"):
            continue
        fp = Path(str(b["path"]))
        if not fp.is_file():
            return "分支实现文件不存在：%s" % fp
        try:
            py_compile.compile(str(fp), doraise=True)
        except py_compile.PyCompileError as e:
            return "分支 %s 编译失败：%s" % (fp.name, str(e)[:160])
    return None


# ════════════════════════════════════════════════════════ 执行器（dry_run 的唯一闸）

def _run_cmd(ctx, cmd):
    """执行一条引擎命令 → (rc, 输出尾部)。**`dry_run` 时绝不执行**。

    这是 dry_run 的唯一闸门：所有节点都走这里，没有第二条执行路径，
    所以 `--dry-run` 可以被 reviewer 当作「绝对不跑命令」的证据。
    """
    if ctx.dry_run:
        return 0, "[dry-run] 未执行"
    text = str(cmd or "").strip()
    if not text:
        return 2, "（plan_next 没给出可执行命令）"
    try:
        r = subprocess.run(text, shell=True, capture_output=True, text=True,
                           timeout=CMD_TIMEOUT_S, cwd=str(_repo_root()))
    except subprocess.TimeoutExpired:
        return 124, "超时 %ss" % CMD_TIMEOUT_S
    except OSError as e:
        return 127, "%s: %s" % (type(e).__name__, e)
    out = ((r.stdout or "") + (r.stderr or "")).strip().splitlines()
    return r.returncode, "\n".join(out[-20:])


def _tail(out, n=2, width=240):
    """命令输出尾部 → **短摘要**（进 history / state.json）。

    为什么要截断：`state.json` 是"我在第几步"的定位载体，不是日志。实测把
    `ablate --json` 的整份输出塞进去，一个 tail 就 1.5KB —— 状态文件从 20 行
    膨胀到上百行，agent 读它就又变成了"读大文件"。完整输出留在引擎自己的
    `runs/*` 里，这里只留"为什么失败"能看懂的最短摘要。
    """
    lines = [x for x in str(out or "").splitlines() if x.strip()]
    txt = " / ".join(lines[-n:])
    return txt if len(txt) <= width else txt[:width] + "…"


def _plan_brief(plan):
    """把 plan 压成一小段进 history（只记动作与命令，不搬判据文案）。"""
    return {"task_type": (plan or {}).get("task_type"),
            "cmd": str((plan or {}).get("cmd") or "").strip(),
            "blocked_by": list((plan or {}).get("blocked_by") or [])}


# ════════════════════════════════════════════════════════ 节点（只做事，不决定下一步）

def _plan_cmd(plan):
    """plan_next 的 cmd（永远是可复制执行的命令，或空串）。"""
    return str((plan or {}).get("cmd") or "").strip()


def _loop_cmd(card, *args):
    """构造一条 `python3 -I loop.py -C <卡> <args>`（口径与 nextstep._loop_cmd 一致）。"""
    import shlex
    loop = Path(__file__).resolve().parent / "loop.py"
    return " ".join(["python3", "-I", shlex.quote(str(loop)), "-C",
                     shlex.quote(str(card))] + [str(a) for a in args])


def _card_base(card):
    """`candidates.yaml::defaults.base`（基线变体名）。读不到返回 None。"""
    try:
        d = _load("card").load_candidates(Path(card)) or {}
        return str((d.get("defaults") or {}).get("base") or "") or None
    except Exception:                                    # noqa: BLE001
        return None


def _node_init(ctx):
    """检查卡骨架（`nextstep.card_problems`：candidates.yaml / _common.py / bench/ab.py）。"""
    try:
        probs = list(_nextstep().card_problems(Path(ctx.card)))
    except Exception as e:                               # noqa: BLE001
        return {"ok": False, "why": "读卡失败：%s: %s" % (type(e).__name__, e)}
    if probs:
        return {"ok": False, "why": "卡骨架不全：%s" % "、".join(probs),
                "missing": probs}
    return {"ok": True, "why": "卡骨架就位"}


def _node_baseline(ctx):
    """测基线：调 `loop.py run`（**节点自己造命令**，不指望 plan_next 恰好判到 ab_test）。

    产物 = `runs/loop/*.jsonl` 一条 calibration 记录 + `runs/receipts/`。
    """
    plan = _plan_next(Path(ctx.card))
    cmd = _plan_cmd(plan)
    if str((plan or {}).get("task_type") or "") not in ("ab_test",):
        base = _card_base(ctx.card)
        if base:
            cmd = _loop_cmd(ctx.card, "run", base, "--bench-std",
                            "results/bench_std.json")
    if ctx.dry_run:
        return {"ok": True, "why": "本会测基线", "dry_run": True,
                "would_run": cmd, "task_type": (plan or {}).get("task_type")}
    rc, out = _run_cmd(ctx, cmd)
    _refresh_evidence(ctx)
    ok = rc == 0
    return {"ok": ok,
            "why": ("基线已测" if ok else "基线命令 rc=%d：%s" % (rc, _tail(out))),
            "rc": rc, "command": cmd, "tail": _tail(out),
            "receipts": len(_receipts(ctx.card))}


def _node_profiling(ctx):
    """PMC + roofline：调 `derive.py`（**纯计算，不碰 LLM**）。

    命令优先用 plan_next 的 `analyze` 分支；不是 analyze 时直接取
    `nextstep.analyze_cmd`（唯一实现，不在这里拼第二份参数）。
    """
    plan = _plan_next(Path(ctx.card))
    cmd = _plan_cmd(plan) if str((plan or {}).get("task_type") or "") == "analyze" else ""
    cmd = cmd or _analyze_cmd(ctx.card)
    if ctx.dry_run:
        return {"ok": True, "why": "本会跑 derive（PMC/roofline）", "dry_run": True,
                "would_run": cmd, "task_type": (plan or {}).get("task_type")}
    rc, out = _run_cmd(ctx, cmd)
    roof = _roofline(ctx.card)
    pc = roof.get("pmc_crosscheck") if isinstance(roof, dict) else {}
    limiter = pc.get("likely_limiter") if isinstance(pc, dict) else None
    ok = rc == 0 and bool(roof)
    return {"ok": ok,
            "why": ("分析层已产出" if ok else "derive rc=%d：%s" % (rc, _tail(out))),
            "rc": rc, "command": cmd, "binding": roof.get("binding"),
            "limiter": limiter}


def _candidate_of(ctx):
    """当前候选：队列里 priority 最小的 pending（没有就 None）。"""
    try:
        cands = _load("card").load_candidates(Path(ctx.card))
    except Exception:                                    # noqa: BLE001
        cands = {}
    pend = [c for c in (cands.get("candidates") or [])
            if isinstance(c, dict) and str(c.get("status", "pending")) == "pending"]
    return min(pend, key=lambda c: c.get("priority", 99)) if pend else None


def _position_block(ctx):
    """**状态机注入的「你现在在哪」**：冷启动 LLM 最需要的一段。

    「不泄题」：只有数据（轮次 / 上一步结果 / 最强 / 门槛 / 失败方案），
    没有「瓶颈是 X、该改 Y」这类结论性文案。
    """
    return ("\n\n## 你现在的位置（状态机注入，不要自己推断）\n"
            "- 第 %d 轮 / 共 %d 轮\n- 当前 Step: %s\n"
            "- 上一步结果: %s\n- 已失败方案（不要再试）: %s\n"
            "- 当前最强: %s\n- 目标门槛: %s\n\n"
            "先读 `BRIEF.md`（若存在）再动手，不要重读整个卡。\n"
            % (ctx.iteration, ctx.max_iterations, ctx.step,
               json.dumps(ctx.last_eval, ensure_ascii=False),
               json.dumps(ctx.failed_plans[-5:], ensure_ascii=False),
               json.dumps(ctx.best_ms, ensure_ascii=False),
               json.dumps(ctx.must_beat, ensure_ascii=False)))


def _render_agent_prompt(ctx):
    """渲染 agent prompt：**复用 `iterate.render_prompt`**（不写第二份模板）。

    模板/依赖不可用时退回最小 prompt 而不是崩掉整轮 —— 那是部署形态问题。
    """
    cand = _candidate_of(ctx)
    try:
        it = _load("iterate")
        base = it.render_prompt(Path(ctx.card), cand, Path(ctx.card) / "runs",
                                ctx.iteration, ctx.last_eval, ctx.failed_plans)
    except Exception as e:                               # noqa: BLE001
        base = ("# 算子实现任务：%s\n\n（模板渲染失败：%s: %s）\n"
                % (Path(ctx.card).name, type(e).__name__, e))
    return base + _position_block(ctx), cand


def _ensure_backend(ctx, agent_cmd=None):
    """按需构造 backend：**复用 `backends.ClaudeAgent`**（不自己起 agent 进程）。"""
    if ctx.backend is not None or not agent_cmd or ctx.dry_run:
        return ctx.backend
    try:
        _load("iterate")                     # 先把 engine/ 放上 sys.path（backends 依赖它）
        agent = _load("backends").ClaudeAgent(str(agent_cmd), Path(ctx.card),
                                              dict(os.environ))

        class _Adapter:
            """把 `ClaudeAgent.run(prompt)` 适配成 `run_agent(prompt, role)`。"""
            def __init__(self, a):
                self._a = a
                self.last_agent_meta = {}

            def run_agent(self, prompt, role="student"):
                out = self._a.run(prompt)
                self.last_agent_meta = getattr(self._a, "last_agent_meta", {}) or {}
                return out

        ctx.backend = _Adapter(agent)
    except Exception as e:                               # noqa: BLE001
        print("[state] backend 构造失败：%s: %s" % (type(e).__name__, e),
              file=sys.stderr)
        ctx.backend = None
    return ctx.backend


def _node_analyzing(ctx):
    """LLM 定方向：渲染 prompt（含位置注入）→ 调 Claude → 产出 plan_md。

    只约束输入/输出格式，**不干涉推理**；plan 有没有引用硬数据由 gate 查。
    """
    prompt, cand = _render_agent_prompt(ctx)
    if ctx.dry_run:
        # dry-run 用**明确标记的占位**推进骨架（不伪造方案内容）
        binding = str((_roofline(ctx.card) or {}).get("binding") or "")
        ctx.plan_md = ("[dry-run] plan 占位（未调用 LLM）；binding=%s" % binding)
        return {"ok": True, "why": "本会调 Claude 定方向", "dry_run": True,
                "would_run": "run_agent(role=analyst)", "prompt_chars": len(prompt),
                "position_injected": True, "candidate": (cand or {}).get("id")}
    _ensure_backend(ctx)
    if ctx.backend is None:
        return {"ok": False, "why": "没有 backend（未给 --agent-cmd）",
                "prompt_chars": len(prompt)}
    try:
        text = str(ctx.backend.run_agent(prompt, role="analyst") or "").strip()
    except Exception as e:                               # noqa: BLE001
        return {"ok": False, "why": "agent 调用失败：%s: %s" % (type(e).__name__, e)}
    if not text:
        return {"ok": False, "why": "agent 没有产出 plan（空输出）"}
    ctx.plan_md = text
    binding = str((_roofline(ctx.card) or {}).get("binding") or "")
    return {"ok": True, "why": "已产出 plan", "plan_chars": len(text),
            "position_injected": True,
            "references_binding": bool(binding and binding in text),
            "candidate": (cand or {}).get("id")}


def _node_generating(ctx):
    """LLM/forge 生成分支：调 Claude 写实现，落 `ctx.branches`。"""
    prompt, cand = _render_agent_prompt(ctx)
    if ctx.dry_run:
        ctx.branches = [{"id": "branch-1", "planned": True}]
        return {"ok": True, "why": "本会调 Claude 生成分支", "dry_run": True,
                "would_run": "run_agent(role=student)", "prompt_chars": len(prompt),
                "position_injected": True, "branches": 1,
                "candidate": (cand or {}).get("id")}
    try:
        before = set(_nextstep().implementable_variants(Path(ctx.card)))
    except Exception:                                    # noqa: BLE001
        before = set()
    _ensure_backend(ctx)
    if ctx.backend is None:
        return {"ok": False, "why": "没有 backend（未给 --agent-cmd）"}
    try:
        text = str(ctx.backend.run_agent(prompt, role="student") or "")
    except Exception as e:                               # noqa: BLE001
        return {"ok": False, "why": "agent 调用失败：%s: %s" % (type(e).__name__, e)}
    try:
        after = set(_nextstep().implementable_variants(Path(ctx.card)))
    except Exception:                                    # noqa: BLE001
        after = set()
    new = sorted(after - before)
    ctx.branches = ([{"id": x} for x in new]
                    or ([{"id": "agent-output", "note": text.strip()[:200]}]
                        if text.strip() else []))
    ok = bool(ctx.branches)
    return {"ok": ok, "why": ("已生成分支" if ok else "没有新分支落卡"),
            "branches": len(ctx.branches), "new_variants": new[:8],
            "candidate": (cand or {}).get("id")}


def _node_evaluating(ctx):
    """硬评测：调 `loop.py run` + 判 must_beat（不达标就是这轮失败，不许口述）。"""
    plan = _plan_next(Path(ctx.card))
    task_type = str((plan or {}).get("task_type") or "")
    cmd = _plan_cmd(plan) if task_type == "ab_test" else ""
    # **节点自己造命令**（不指望 plan_next 恰好判到 ab_test）：遍历本轮分支跑评测。
    # 分支 id 是 `implementable_variants` 的差集（真变体名）；dry-run 的占位分支
    # `branch-1` 不是可跑变体，跳过它。
    if not cmd:
        tags = [str(b.get("id")) for b in (ctx.branches or [])
                if isinstance(b, dict) and b.get("id")
                and not b.get("planned")]
        if not tags:
            base = _card_base(ctx.card)
            tags = [base] if base else []
        if tags:
            cmd = " && ".join(
                _loop_cmd(ctx.card, "run", t, "--bench-std", "results/bench_std.json")
                for t in tags[:3])
    if ctx.dry_run:
        _refresh_evidence(ctx)
        verdict = _judge_target(ctx)
        ctx.target_met, ctx.evaluated = bool(verdict["met"]), True
        ctx.last_eval = {"iteration": ctx.iteration, "target_met": ctx.target_met,
                         "why": verdict["why"], "best_ms": dict(ctx.best_ms),
                         "dry_run": True}
        return {"ok": True, "why": "本会跑评测", "dry_run": True, "would_run": cmd,
                "target_met": ctx.target_met, "judge": verdict["why"],
                "task_type": (plan or {}).get("task_type")}
    rc, out = _run_cmd(ctx, cmd)
    _refresh_evidence(ctx)
    verdict = _judge_target(ctx)
    ctx.target_met, ctx.evaluated = bool(verdict["met"]), True
    ctx.last_eval = {"iteration": ctx.iteration, "target_met": ctx.target_met,
                     "why": verdict["why"], "best_ms": dict(ctx.best_ms), "rc": rc}
    ok = rc == 0
    return {"ok": ok,
            "why": ("评测完成" if ok else "评测命令 rc=%d：%s" % (rc, _tail(out))),
            "rc": rc, "command": cmd, "tail": _tail(out),
            "target_met": ctx.target_met, "judge": verdict["why"]}


def _next_ablating_task(ctx):
    """`plan_next` 在这条链上点到的 task（**不是**链上第一个未做的）。

    为什么不用「链上第一个未做」：`plan_next` 是**按链序**判定的，它返回
    `promote` 就蕴含「ablate/isa/paired/claim 都已完成或不适用」—— 包括
    「`methods:` 不足 → ablate 跳过」这种（nextstep 的死锁1 修复已经这样做了）。
    所以：
      · 返回链内 task 且未做  → 就是它；
      · 返回链内 task 但已做  → 产物没落地（下面按失败处理，不许空转）；
      · 返回**链外** task      → 整条链已无可做，交给路由收尾。
    """
    plan = _plan_next(Path(ctx.card))
    task_type = str((plan or {}).get("task_type") or "")
    if task_type in ABLATE_CHAIN:
        return task_type, plan
    return None, plan


def _ablating_skip_reason(ctx, task):
    """task 是否**做不了**（只问执行器前置，不跑命令、不复刻 plan_next 判定）。

    ★ 修孤儿契约的地方：`ablate` 在 `candidates.yaml` 没有 `methods:` 段时命令
    必然 rc=2 拒绝，旧实现直接 `return` 堵死整条链。现在**记 skipped 继续**。
    """
    if task != "ablate":
        return ""
    ab = _load("ablate")
    if ab is None:
        return ""
    try:
        ns = _nextstep()
        champ = ns.champion_of(ns.read_records(Path(ctx.card))) or {}
        tag = str(champ.get("tag") or "")
        if not tag:
            return "没有冠军 run 记录（消融没有对象）"
        probs = list(ab.preflight_ablate(Path(ctx.card), tag))
    except Exception as e:                               # noqa: BLE001
        return "ablate 前置判不了：%s: %s" % (type(e).__name__, e)
    return "；".join(probs)


def _mark_skipped(ctx, task, why):
    """记 skipped（**不堵链**）：`done_tasks[task]="skipped"` + `skipped[]` 留证。"""
    ctx.skipped.append({"task": task, "why": str(why)[:400], "at": _now_ts(),
                        "iteration": ctx.iteration})
    ctx.done_tasks[task] = "skipped"


def _node_ablating(ctx):
    """归因链（一大步）：一次做一个 task；做不了记 skipped 继续。"""
    task, plan = _next_ablating_task(ctx)
    if task is None:
        return {"ok": True, "why": "plan_next 已不看归因链（%s）—— 交给路由收尾"
                % (plan or {}).get("task_type"), "task": None, **_plan_brief(plan)}

    if ctx.done_tasks.get(task):
        # 做完了一遍，plan_next 却还指向它 = **产物没落地**。这是死锁形态，
        # 必须**立即判死**（带 `stuck` 标记），不许走 3 次重试白白空转 ——
        # 重试同一个不落产物的命令只会烧预算。
        return {"ok": False, "stuck": True, "task": task,
                "why": "%s 已执行过，但 plan_next 仍返回它（产物未落地）" % task,
                **_plan_brief(plan)}

    # ★ 修孤儿契约（业主伪代码的位置）：plan 说这步 blocked ⇒ **记 skipped 继续**，
    # 绝不执行、也绝不 return 堵死整条链。放在节点里（而不是只在路由里）是因为
    # 路由已无法区分「blocked 所以没做」和「做了没成」—— 两处判据会打架。
    blocked = plan.get("blocked_by") or []
    if blocked:
        _mark_skipped(ctx, task, "；".join(str(x) for x in blocked))
        return {"ok": True, "why": "skipped（blocked_by 非空）", "task": task,
                "skipped": True, **_plan_brief(plan)}

    why = _ablating_skip_reason(ctx, task)
    if why:
        _mark_skipped(ctx, task, why)
        return {"ok": True, "why": "skipped：%s" % why, "task": task,
                "skipped": True, **_plan_brief(plan)}

    cmd = _plan_brief(plan)["cmd"]
    if ctx.dry_run:
        ctx.done_tasks[task] = True
        return {"ok": True, "why": "本会做 %s" % task, "task": task,
                "dry_run": True, "would_run": cmd, **_plan_brief(plan)}

    rc, out = _run_cmd(ctx, cmd)
    if rc == 0:
        ctx.done_tasks[task] = True
        return {"ok": True, "why": "%s 完成" % task, "task": task, "rc": rc,
                "command": cmd, "tail": _tail(out), **_plan_brief(plan)}
    if rc == 2:
        # rc=2 = 执行器**前置门**拒绝（不是测量失败）：记 skipped，不耗重试。
        _mark_skipped(ctx, task, "命令前置门拒绝（rc=2）：%s" % _tail(out))
        return {"ok": True, "why": "skipped（前置门拒绝）", "task": task,
                "skipped": True, "rc": rc, "tail": _tail(out), **_plan_brief(plan)}
    return {"ok": False, "why": "%s 失败 rc=%d：%s" % (task, rc, _tail(out)),
            "task": task, "rc": rc, "command": cmd, "tail": _tail(out),
            **_plan_brief(plan)}


NODES = {
    Step.INIT: _node_init,
    Step.BASELINE: _node_baseline,
    Step.PROFILING: _node_profiling,
    Step.ANALYZING: _node_analyzing,
    Step.GENERATING: _node_generating,
    Step.EVALUATING: _node_evaluating,
    Step.ABLATING: _node_ablating,
}


# ════════════════════════════════════════════════════════ 路由（设计 §3；节点无权决定）

def _route_evaluating(ctx):
    """评测后的唯一分叉点。三条路，都有明确条件 + 次数上限。

    决策 2（业主已定）：不达标回 `ANALYZING`（profiling 数据没变，重算是浪费），
    但 **`iteration % 2 == 0` 时强制回 `PROFILING` 一次** —— 防「基于错数据分析」
    （今天 LDS/VGPR 矛盾就是这类）。这里 `cur` 是**已完成轮次**，所以第 1 轮失败
    仍回 ANALYZING，第 2 轮失败才强制回 PROFILING。
    """
    cur = int(ctx.iteration)
    if ctx.target_met:
        return Step.ABLATING
    if cur >= int(ctx.max_iterations):
        return Step.FAILED

    why = ""
    if isinstance(ctx.last_eval, dict):
        why = str(ctx.last_eval.get("why") or "")
    ctx.failed_plans.append({"plan": (ctx.last_eval or {}).get("plan") or "上一轮方向",
                             "why": why or "未达标", "iteration": cur,
                             "at": _now_ts()})
    ctx.retry["ANALYZING"] = int(ctx.retry.get("ANALYZING", 0)) + 1
    if ctx.retry["ANALYZING"] > MAX_RETRY:
        ctx.blocked = "ANALYZING 重试 %d 次仍无进展" % ctx.retry["ANALYZING"]
        return Step.FAILED
    ctx.iteration = cur + 1
    return Step.PROFILING if cur % 2 == 0 else Step.ANALYZING


def _skip_remaining(ctx, why, upto=None):
    """把链上还没处理的 task 记 skipped（**不猜，留证**）。

    `upto` 给定时只处理它**之前**的任务（当 plan_next 跳过它们前进时用）。
    """
    for t in ABLATE_CHAIN:
        if upto is not None and t == upto:
            break
        if not ctx.done_tasks.get(t):
            _mark_skipped(ctx, t, why)


def _route_ablating(ctx):
    """归因链：ablate → isa → paired → claim → promote → FINISHED。

    **任何一步做不了 → 记 skipped，继续下一个** ← 修的就是 `ablate` 孤儿契约
    （`methods` 缺失时旧实现 `return` 堵死整条链，后面的 isa/paired/claim/promote
    全部不可达）。

    判定来源只有 `plan_next` 一处：它是**按链序**判定的，返回 `promote` 就蕴含
    「ablate/isa/paired/claim 都已完成或不适用」。所以这里不去猜「链上第一个
    未做」，而是：

      ① plan 在链上、前面还有未做的 task → 那些 task **本就不适用**，
         记 skipped（这是「blocked 不堵链」的另一半证据）；
      ② plan 在链上、该 task 自己也 blocked → 记 skipped，**再问一次**；
      ③ plan 在链上、未做、不 blocked → 回 ABLATING 让节点执行；
      ④ plan 在链上但**已经做过** → 无法前进：dry-run 收尾到 FINISHED
         （dry-run 不落产物，骨架验到这里就够了），真跑判 FAILED 并写明原因；
      ⑤ plan 已不在链上 → 剩下的全记 skipped → FINISHED。

    循环上界 `len(ABLATE_CHAIN)+1`：每次 `continue` 必然消掉一个 task。
    """
    for _ in range(len(ABLATE_CHAIN) + 1):
        plan = _plan_next(Path(ctx.card))
        task = str((plan or {}).get("task_type") or "")

        if task not in ABLATE_CHAIN:                       # ⑤
            _skip_remaining(ctx, "plan_next 已不看归因链（返回 %r）" % (task or "?"))
            return Step.FINISHED

        _skip_remaining(ctx, "plan_next 跳过（链上不适用）", upto=task)   # ①

        if not ctx.done_tasks.get(task):
            blocked = plan.get("blocked_by") or []
            if blocked:                                    # ②
                _mark_skipped(ctx, task, "；".join(str(x) for x in blocked))
                continue                                   # ★ blocked 不堵链
            return Step.ABLATING                           # ③ 待做

        # ④ 已处理过，plan_next 仍指向它 = **无法前进**（产物没落地）。
        # 这正是「死锁」的形态，所以必须**显式判死**，不许原地空转到被 SIGKILL。
        detail = _chain_stuck_detail(ctx, task)
        _skip_remaining(ctx, "归因链停在这里：%r 已处理但 plan_next 仍返回它"
                        % task)
        if ctx.dry_run:
            # dry-run 不落产物 ⇒ plan_next 必然还指向它，这是预期形态，不是死锁
            return Step.FINISHED
        ctx.blocked = ("归因链无法前进：%r 已执行但 plan_next 仍返回它"
                       "（产物未落地）%s" % (task, detail))
        ctx.chain_stuck = task
        return Step.FAILED

    _skip_remaining(ctx, "归因链循环达到上界（%d 轮）" % (len(ABLATE_CHAIN) + 1))
    return Step.FINISHED


def _chain_stuck_detail(ctx, task):
    """链卡住时的**结构化原因**（复用 `nextstep` 的 state 判据，不自己发明）。

    最典型：`loop.py ablate` 返回 ok，但 `status=all_missing`（一个改动都没有
    消融件）→ `ablate_state.done=False` → `plan_next` 永远推 ablate。
    这里把 `all_missing` 这类词抄进 blocked，交付侧一眼能看出「不是没跑，
    是跑了但没测到」。
    """
    try:
        ns = _nextstep()
        card = Path(ctx.card)
        if task == "ablate":
            ns_recs = ns.read_records(card)
            champ = ns.champion_of(ns_recs) or {}
            st = ns.ablate_state(card, str(champ.get("tag") or ""))
            why = str(st.get("why") or "")
            if why:
                return " —— %s" % why
        return ""
    except Exception:                                    # noqa: BLE001
        return ""


def _route_failure(ctx, step):
    """失败重试：**同一步原地重试**，超过上限 → FAILED。

    与设计 §3 伪代码的差异（刻意）：那里写 `return ROUTER[step](ctx)`，但失败时
    照常路由等于「把失败当成功推进」（ANALYZING 失败 → 直接去 GENERATING），
    与 §0「失败不许前进」矛盾。这里原地重试，上限仍由 `retry` 控制。
    """
    key = str(step)
    ctx.retry[key] = int(ctx.retry.get(key, 0)) + 1
    if ctx.retry[key] > MAX_RETRY:
        ctx.blocked = "%s 失败 %d 次仍无进展" % (key, ctx.retry[key])
        return Step.FAILED
    return step


ROUTER = {
    Step.INIT: lambda ctx: Step.BASELINE,
    Step.BASELINE: lambda ctx: Step.PROFILING,
    Step.PROFILING: lambda ctx: Step.ANALYZING,
    Step.ANALYZING: lambda ctx: Step.GENERATING,
    Step.GENERATING: lambda ctx: Step.EVALUATING,
    Step.EVALUATING: _route_evaluating,
    Step.ABLATING: _route_ablating,
}


# ════════════════════════════════════════════════════════ 终止（五个出口）

def _finish(ctx, reason, best_effort=False):
    """收尾：把**已有最好结果**写进 state.json，并记下终止原因（可审计）。"""
    _refresh_evidence(ctx)                   # best_ms / must_beat 落盘前再刷一次
    ctx.terminated = {"reason": reason, "at": _now_ts(),
                      "best_effort": bool(best_effort),
                      "best_ms": dict(ctx.best_ms), "iteration": ctx.iteration}
    ctx.step = Step(_TERMINAL_STEP.get(reason, "FAILED"))
    ctx.history.append({"step": str(ctx.step), "ok": ctx.step == Step.FINISHED,
                        "reason": reason, "best_effort": bool(best_effort),
                        "at": _now_ts(), "best_ms": dict(ctx.best_ms)})
    if best_effort and not ctx.blocked:
        ctx.blocked = "best_effort 收尾（%s）：保留 best_ms 供交付" % reason
    return ctx


# ════════════════════════════════════════════════════════ 主循环（设计 §4 + 五出口）

def run(card, *, max_iterations=5, dry_run=False, max_steps=None, budget_s=None,
        backend=None, agent_cmd=None, fresh=False):
    """推进状态机，返回结果 dict。

      max_iterations  轮次上限（默认 5）
      dry_run         **不真跑任何命令**，只推进状态 + 记录「本会执行什么 cmd」
      max_steps       本次最多推进几步（`loop.py state --run N`；None = 不封顶）
      budget_s        预算秒数；None 时读 `OPBENCH_DEADLINE_TS`（harness 注入的
                      绝对 unix 秒）；两者都没有就**不做**预算出口（不假装知道）
      backend         任何有 `run_agent(prompt, role)` 的对象（单测/真臂注入）
      agent_cmd       给了就用 `backends.ClaudeAgent`（`claude -p`）
      fresh           True = 忽略磁盘状态重新开始
    """
    card = Path(card).resolve()
    ctx = None if fresh else load_state(card, max_iterations=max_iterations)
    if ctx is None:
        ctx = new_state(card, max_iterations=max_iterations)
    else:
        ctx.max_iterations = int(max_iterations or ctx.max_iterations)
    ctx.card = card

    ctx.dry_run = bool(dry_run)
    if backend is not None:
        ctx.backend = backend
    _ensure_backend(ctx, agent_cmd)

    # 预算按「本次 run()」计：断点续跑不该被上一轮留下的时钟吃掉
    ctx.started_at = _clock()
    ctx.budget_s = _resolve_budget(budget_s)

    steps = 0
    stop_reason = None
    while str(ctx.step) not in ("FINISHED", "FAILED"):
        # ── 出口 ① 轮次上限
        if int(ctx.iteration) > int(ctx.max_iterations):
            stop_reason = "max_iterations"
            break
        # ── 出口 ② 重试上限（防无限循环）
        if any(int(v) > MAX_RETRY for v in ctx.retry.values()):
            stop_reason = "retry_exceeded"
            break
        # ── 出口 ③ ★ 预算 85% 主动收尾（留 15% 做交付；真臂 100% 被砍死）
        if _budget_exhausted(ctx):
            stop_reason = "budget_85pct"
            break
        # ── 出口 ④ 达标（业务终止）。`target_met` 只由 EVALUATING 节点产生，
        # 所以：
        #   · 还在 EVALUATING → **不许抢跑**（否则没评测就"达标"了，等于没测）；
        #   · 在 ABLATING → 也不抢跑（设计 §3：达标后仍走完归因链才有交付证据）；
        #   · 其它 Step → 达标即收尾。
        if ctx.target_met and ctx.step not in (Step.ABLATING, Step.EVALUATING):
            stop_reason = "target_met"
            break
        # ── 出口 ⑤ 地板（业务终止）。归因链已开始就让它走完，别丢交付。
        if ctx.step != Step.ABLATING and _at_floor(ctx):
            stop_reason = "at_floor"
            break
        # ── 保险丝：history 上限
        if len(ctx.history) >= MAX_HISTORY:
            stop_reason = "history_cap"
            break

        # ── 硬门：不过就 blocked 停住（在节点之前，见 check_gate 语义）
        gate = check_gate(ctx)
        if gate:
            ctx.blocked = gate
            ctx.history.append({"step": str(ctx.step), "ok": False, "blocked": gate,
                                "at": _now_ts()})
            save_state(card, ctx)
            return _result(ctx, steps=steps)

        # ── 执行节点（只做事，不决定下一步）
        node = NODES.get(ctx.step)
        if node is None:
            ctx.blocked = "没有 %s 的节点实现" % ctx.step
            save_state(card, ctx)
            return _result(ctx, steps=steps)
        try:
            result = node(ctx)
        except Exception as e:                           # noqa: BLE001
            result = {"ok": False, "why": "%s: %s" % (type(e).__name__, e)}

        # ── 每步落盘（断点可续跑）
        ctx.history.append({"step": str(ctx.step), "ok": bool(result.get("ok")),
                            "at": _now_ts(),
                            **{k: v for k, v in result.items() if k != "ok"}})
        save_state(card, ctx)

        # ── 路由（由表哥决定，节点无权）
        if result.get("ok"):
            ctx.step = ROUTER[ctx.step](ctx)
        elif result.get("stuck"):
            # 归因链卡死：**立即判死**，不进重试（重试不会让产物出现）。
            task = str(result.get("task") or "")
            _skip_remaining(ctx, "归因链停在这里：%r 已处理但 plan_next 仍返回它"
                            % task)
            if ctx.dry_run:
                ctx.target_met = True          # dry-run 不落产物，骨架验完即收尾
                ctx.step = Step.FINISHED
            else:
                ctx.blocked = ("归因链无法前进：%r 已执行但 plan_next 仍返回它"
                               "（产物未落地）%s"
                               % (task, _chain_stuck_detail(ctx, task)))
                ctx.chain_stuck = task or "?"
                ctx.step = Step.FAILED
            steps += 1
            break
        else:
            ctx.step = _route_failure(ctx, ctx.step)

        steps += 1
        if max_steps is not None and steps >= int(max_steps):
            break

    if stop_reason:
        _finish(ctx, stop_reason,
                best_effort=stop_reason in ("max_iterations", "retry_exceeded",
                                            "history_cap", "budget_85pct"))
    elif str(ctx.step) == "FAILED" and ctx.terminated is None:
        # FAILED 也可能由**路由**产生（`_route_failure` 超限 / `_route_evaluating`
        # 判死）。终止原因同样必须落盘 —— 否则 state.json 里 `reason=null`，
        # 「为什么停」就丢了，正是这次要修的「排查困难」。
        if ctx.chain_stuck:
            reason = "chain_stuck"
        elif any(int(v) > MAX_RETRY for v in ctx.retry.values()):
            reason = "retry_exceeded"
        else:
            reason = "failed"
        _finish(ctx, reason, best_effort=True)
    elif str(ctx.step) == "FINISHED":
        # 自然走到 FINISHED：业务终止原因**按判据认**，不编
        if ctx.target_met:
            _finish(ctx, "target_met")
        elif ctx.at_floor:
            _finish(ctx, "at_floor")
        else:
            _finish(ctx, "chain_done")
    save_state(card, ctx)
    return _result(ctx, steps=steps)


def _result(ctx, steps=0):
    return {"ok": str(ctx.step) == "FINISHED" and not ctx.blocked,
            "step": str(ctx.step),
            "steps": steps,
            "iteration": ctx.iteration,
            "max_iterations": ctx.max_iterations,
            "blocked": ctx.blocked,
            "reason": (ctx.terminated or {}).get("reason"),
            "terminated": ctx.terminated,
            "target_met": ctx.target_met,
            "best_ms": ctx.best_ms,
            "must_beat": ctx.must_beat,
            "retry": ctx.retry,
            "done_tasks": ctx.done_tasks,
            "skipped": ctx.skipped,
            "failed_plans": ctx.failed_plans,
            "history": ctx.history,
            "state": ctx.to_doc(),
            "state_path": str(state_path(ctx.card))}


def _resolve_budget(budget_s):
    """预算秒数：显式参数 > `OPBENCH_DEADLINE_TS`（harness 注入的绝对 unix 秒）。"""
    if budget_s is not None:
        try:
            return float(budget_s)
        except (TypeError, ValueError):
            return None
    try:
        dl = float(os.environ.get("OPBENCH_DEADLINE_TS") or 0)
    except (TypeError, ValueError):
        return None
    return max(0.0, dl - _clock()) if dl > 0 else None


def _budget_exhausted(ctx):
    """预算用掉 85% → True。**没有预算就永远 False**（未知 ≠ 用完了）。"""
    b = ctx.budget_s
    if not b or b <= 0 or ctx.started_at is None:
        return False
    return (_clock() - ctx.started_at) >= float(b) * BUDGET_SOFT_RATIO


def _at_floor(ctx):
    """地板出口：remaining < 0.10（复用 floor.py；算不出 = 未知，不放行出口）。"""
    rem = _floor_remaining(ctx)
    ctx.at_floor = bool(rem is not None and rem < AT_FLOOR)
    return ctx.at_floor


# ════════════════════════════════════════════════════════ 人读渲染（CLI 用）

def describe(ctx_or_doc):
    """把 Context / state doc 渲染成人读的几行（给 `loop.py state` 用）。"""
    doc = ctx_or_doc if isinstance(ctx_or_doc, dict) else ctx_or_doc.to_doc()
    out = ["步骤      %s" % doc.get("step"),
           "轮次      %s / %s" % (doc.get("iteration"), doc.get("max_iterations"))]
    if doc.get("reason"):
        out.append("终止原因  %s（best_effort=%s）"
                   % (doc.get("reason"),
                      (doc.get("terminated") or {}).get("best_effort")))
    if doc.get("blocked"):
        out.append("阻塞      %s" % doc.get("blocked"))
    if doc.get("best_ms"):
        out.append("当前最强  %s" % json.dumps(doc["best_ms"], ensure_ascii=False))
    if doc.get("must_beat"):
        out.append("目标门槛  %s" % json.dumps(doc["must_beat"], ensure_ascii=False))
    if doc.get("retry"):
        out.append("重试      %s" % json.dumps(doc["retry"], ensure_ascii=False))
    done = doc.get("done_tasks") or {}
    if done:
        out.append("归因链    %s" % json.dumps(done, ensure_ascii=False))
    sk = doc.get("skipped") or []
    if sk:
        out.append("已跳过    %d 条" % len(sk))
        for s in sk[-6:]:
            out.append("  - %-8s %s" % (s.get("task"), str(s.get("why"))[:110]))
    hist = doc.get("history") or []
    if hist:
        out.append("历史      %d 步" % len(hist))
        for h in hist[-10:]:
            flag = "ok" if h.get("ok") else "!!"
            extra = (h.get("command") or h.get("would_run") or h.get("why")
                     or h.get("blocked") or h.get("reason") or "")
            out.append("  %-9s %s  %s" % (h.get("step"), flag, str(extra)[:110]))
    return "\n".join(out)


__all__ = ["Step", "Context", "ROUTER", "NODES", "STATE_REL", "SCHEMA",
           "MAX_RETRY", "AT_FLOOR", "BUDGET_SOFT_RATIO", "ABLATE_CHAIN",
           "check_gate", "load_state", "save_state", "reset_state", "new_state",
           "run", "describe", "state_path"]
