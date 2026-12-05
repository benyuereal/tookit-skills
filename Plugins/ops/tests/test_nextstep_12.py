# -*- coding: utf-8 -*-
"""`engine/nextstep.py` 12 类 task_type 判定器的产物链用例。

规格 = `docs/architecture/ARCH-COORDINATOR.md` §3。每个 task_type 声明三件事：
**消费哪个产物 / 跑什么命令 / 产出哪个产物**；判定规则只有两条：

  ① 上游产物不存在 → 该 task 不可达（`blocked_by` 非空，不许跳步）
  ② 下游产物已存在且有效 → 该 task 已完成（不重复做）

## 为什么值得单测

实测（2026-12-02）：C 臂真实会话只走到 12 个分支里的 5 个
（implement/ab_test/claim/deliver/direction）。根因不是 agent 不会做，
是 `nextstep.plan_next()` 只判 7 类 action —— 它从不建议 card/analyze/ablate/
isa/paired/promote/sediment，agent 自然不做。这个文件把 12 类的判据钉住：
每类造一张「上游产物已就绪、下游产物缺失」的临时卡，断言 `task_type` 正确，
并对 12 类做一次**变异验证**（把某一类从源码里删掉 → 断言必须变红）。

## 夹具原则

临时卡只放**这一类上游需要的最小产物**；不写真实测试卡（不污染 repo），
不跑 GPU（判据全是文件/记录字段，不需要测量）。
"""
import contextlib
import importlib.util
import io
import json
import shlex
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"
NS_PATH = ENGINE / "nextstep.py"
LOOP_PATH = ENGINE / "loop.py"


def _load(name, path):
    """按路径加载模块（与本仓既有测试同一套写法）。"""
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ns = _load("_ns_test12", NS_PATH)


# ---------------------------------------------------------------- 夹具小工具

def _write(p: Path, text: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def _yaml(doc) -> str:
    import yaml
    return yaml.safe_dump(doc, allow_unicode=True, sort_keys=False)


def _record(tag, *, decision="ACCEPTED_BITEXACT", cand_ms=0.18, base_ms=0.30,
            significant=True, acc_ok=True, claim_ok=True, **kw):
    """一条最小 run 记录。claim_ok=True 时能过 loop.claim_gate 的四项判据。"""
    r = {"ts": "2026-01-01T00:00:00", "tag": tag,
         "measure_mode": "event_isolated", "decision": decision,
         "cand_ms": cand_ms, "base_ms": base_ms, "mad": 0.0005,
         "significant": significant,
         "acc_ok": acc_ok,
         "evidence_kind": "vendor_library",
         "caliber": {"what": "op_call", "alloc": False, "state": "hot",
                     "shape": "s0", "device": "gpu"}}
    if claim_ok:
        r["acc"] = {"1": {"max_abs": 0.001, "max_ulp": 1.0, "cosine": 0.99999,
                          "nonfinite": 0}}
    r.update(kw)
    return r


def make_card(tmp_path, *, name="op-t12", skeleton=True, definition=False,
              shapes=True, roofline=True, candidates=None, variants=(),
              records=(), methods=None, ablate=None, paired=False, isa_evidence=False,
              knowledge=False, bench_std=False, report=False, base=None,
              roofline_layer="implementation"):
    """造一张只含指定产物的小卡（按参数增删，缺什么由调用方决定）。"""
    card = tmp_path / name
    card.mkdir(parents=True, exist_ok=True)
    if definition:
        _write(card / "definition.json",
               json.dumps({"id": name, "family": "moe", "axes": {}}))
        _write(card / "workload.jsonl",
               json.dumps({"uuid": "pub-2048", "axes": {"M": 2048}}) + "\n")
    if skeleton:
        doc = {"bottleneck": {"bound": "memory", "derive_evidence": "fixture"},
               "directions": [
                   {"id": "occupancy", "statement": "夹具用方向", "status": "open",
                    "refutes": 0},
                   {"id": "baseline", "statement": "基线方向", "status": "open",
                    "refutes": 0}],
               "candidates": list(candidates or []),
               "refuted": []}
        if methods:
            doc["methods"] = [{"id": m, "desc": "夹具改动 %s" % m} for m in methods]
        if base:
            doc["defaults"] = {"base": base}
        _write(card / "candidates.yaml", _yaml(doc))
        src = ("VARIANTS = (%s)\n\ndef get_runner(name, **kw):\n"
               "    return lambda *a, **k: None\n"
               % ", ".join('"%s"' % v for v in variants))
        _write(card / "_common.py", src)
        _write(card / "bench" / "ab.py", "# stub —— 夹具不真的测\n")
    if shapes:
        _write(card / "shapes.yaml",
               _yaml({"pub-2048": {"params": {"M": 2048, "N": 256, "K": 512}}}))
    if roofline:
        _write(card / "roofline.json", json.dumps({
            "schema": 1, "card": name, "shape": "pub-2048",
            "binding": "occupancy", "bound": "memory",
            "layer": roofline_layer, "ceiling": {"kind": "fixture"}},
            ensure_ascii=False))
    if records:
        _write(card / "runs" / "loop" / "20260101.jsonl",
               "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n")
    if ablate:
        _write(card / "runs" / "ablate" / "20260101.jsonl",
               json.dumps({"champion": ablate, "ts": "2026-01-01T00:00:00"},
                          ensure_ascii=False) + "\n")
    if paired:
        _write(card / "runs" / "paired" / "20260101.jsonl",
               json.dumps({"candidate": paired, "status": "improved"},
                          ensure_ascii=False) + "\n")
    if isa_evidence:
        _write(card / "runs" / "isa" / "fixture.json", "{}")
    if knowledge:
        _write(card / "knowledge" / "best_known.json", json.dumps({
            "schema": 1, "card": name,
            "best": {"pub-2048": {"ms": 0.18, "variant": "v-impl"}}},
            ensure_ascii=False))
    if bench_std:
        _write(card / "results" / "bench_std.json", json.dumps({
            "detail": {"card": name, "generated_by": "fixture"},
            "shapes": []}, ensure_ascii=False))
    if report:
        _write(card / "report.md", "# fixture report\n")
    return card


# ---------------------------------------------------------------- 12 类夹具
# 每个夹具 = 「该类的上游产物已就绪、下游产物缺失」。

def _cand(cid="v-impl", variant="v-impl", **kw):
    """一条**合规**的候选。

    2026-12-04：`run` / `next` 现在共用同一套纪律门（cost_account /
    change_scope / expected_evidence / precise_target_evidence）。夹具原来
    不带这四项，于是 `next` 对每个夹具都判 `fix` —— 测的就不是原来那件事了。
    真实的卡建出来就带这四项（`op_bootstrap.build_candidates_yaml` 已修），
    所以这里补齐才是**如实模拟**；要测「缺字段」的场景请显式传
    `cost_account=None` 之类覆盖掉。
    """
    d = {"id": cid, "direction": "occupancy", "status": "pending", "priority": 1,
         "variant": variant,
         "cost_account": {"saves": "夹具：省一次访存", "adds": "夹具：无",
                          "fits": "夹具：放得下", "verdict": "net_positive",
                          "basis": "夹具构造，非实测"},
         "change_scope": "夹具：只改 %s 一处" % variant,
         "expected_evidence": "runs/loop 里该 tag 的 cand_ms 低于 base",
         "precise_target_evidence": "runs/loop/*.jsonl tag=%s 的 cand_ms 字段" % cid}
    d.update(kw)
    return d


def fix_card(tmp_path):
    """上游：题面 definition.json/workload.jsonl；下游：卡骨架（三件）缺失。"""
    return make_card(tmp_path, skeleton=False, shapes=False, roofline=False,
                     definition=True)


def fix_analyze(tmp_path):
    """上游：卡 + shapes.yaml；下游：roofline.json 缺失。"""
    return make_card(tmp_path, roofline=False)


def fix_direction(tmp_path):
    """上游：roofline.json；下游：candidates.yaml 里没有候选方向。"""
    return make_card(tmp_path)


def fix_implement(tmp_path):
    """上游：候选已登记；下游：变体没实现（不在 _common.VARIANTS）。"""
    return make_card(tmp_path, candidates=[_cand("c-new", "v-new")],
                     variants=("v-impl",))


def fix_ab_test(tmp_path):
    """上游：变体已实现；下游：runs/loop 没有记录。"""
    return make_card(tmp_path, candidates=[_cand()], variants=("v-impl",))


def fix_ablate(tmp_path):
    """上游：冠军记录（ACCEPTED）；下游：runs/ablate 没有归因。"""
    return make_card(tmp_path, candidates=[_cand()], variants=("v-impl",),
                     records=[_record("v-impl")], methods=["m1", "m2"])


def fix_isa(tmp_path):
    """上游：冠军 + 候选声明了 isa_expect；下游：runs/isa 没有证据。"""
    cand = dict(_cand(), isa_expect=["ds_read_b128"],
                isa_target="build/impl.so", isa_kernel="gemm_kernel")
    return make_card(tmp_path, candidates=[cand], variants=("v-impl",),
                     records=[_record("v-impl")], ablate="v-impl")


def fix_paired(tmp_path):
    """上游：有实测记录 + 对照组（defaults.base）；下游：runs/paired 没有配对确认。

    `defaults.base` 是 paired 的 `--control` 来源：缺它时命令补不出来，
    plan_next 会判成 blocked（见 test_paired_without_base_is_blocked）。
    这条用例要的是「对照组在、只是还没做配对」，所以必须给 base。
    """
    return make_card(tmp_path, base="v-impl", records=[_record(
        "v-impl", decision="INCONCLUSIVE", significant=False)])


def fix_claim(tmp_path):
    """上游：冠军记录；下游：claim 五项没全过（acc_ok=false）。"""
    return make_card(tmp_path, candidates=[_cand()], variants=("v-impl",),
                     records=[_record("v-impl", acc_ok=False, claim_ok=False)],
                     ablate="v-impl")


def fix_promote(tmp_path):
    """上游：claim PASS 的冠军；下游：还没晋升（defaults.base 是别人）。"""
    return make_card(tmp_path, candidates=[_cand()], variants=("v-impl",),
                     records=[_record("v-impl")], ablate="v-impl",
                     base="old-base")


def fix_deliver(tmp_path):
    """上游：冠军 + 已晋升；下游：results/bench_std.json + report.md 缺失。"""
    return make_card(tmp_path, candidates=[_cand()], variants=("v-impl",),
                     records=[_record("v-impl")], ablate="v-impl",
                     base="v-impl")


def fix_sediment(tmp_path):
    """上游：冠军 + 交付物齐；下游：knowledge/best_known.json 缺失。"""
    return make_card(tmp_path, candidates=[_cand()], variants=("v-impl",),
                     records=[_record("v-impl")], ablate="v-impl",
                     base="v-impl", bench_std=True, report=True)


STAGE_BUILDERS = {
    "card": fix_card, "analyze": fix_analyze, "direction": fix_direction,
    "implement": fix_implement, "ab_test": fix_ab_test, "ablate": fix_ablate,
    "isa": fix_isa, "paired": fix_paired, "claim": fix_claim,
    "promote": fix_promote, "deliver": fix_deliver, "sediment": fix_sediment,
}


# =====================================================================
# 1. 12 类：每类一条「上游就绪、下游缺失 → task_type 正确」
# =====================================================================

def test_task_types_are_twelve():
    """防回归：12 类少了/改名了（文档与代码两处漂移的第一道闸）。"""
    assert len(ns.TASK_TYPES) == 12, ns.TASK_TYPES
    assert set(ns.TASK_TYPES) == set(STAGE_BUILDERS), \
        "夹具覆盖的 task_type 与 TASK_TYPES 不一致"


@pytest.mark.parametrize("tt", ns.TASK_TYPES)
def test_each_task_type(tmp_path, tt):
    """上游产物就绪、下游产物缺失 → 必须判成该类（不许跳到后面）。"""
    card = STAGE_BUILDERS[tt](tmp_path)
    plan = ns.plan_next(card)
    assert plan["task_type"] == tt, (tt, plan)
    # 老字段向后兼容：action 是 task_type 的兼容别名（新类同名）。
    assert plan["action"] == ns.ACTION_ALIAS.get(tt, tt), plan
    assert plan["reason"], "没有 why 的判定等于没判"
    # 每类都要声明上下游（ARCH §3 的核心：产物关联要机器可检）。
    assert plan["upstream"], "%s 没声明 upstream" % tt
    assert plan["downstream"], "%s 没声明 downstream" % tt
    # 2026-12-03：direction / paired 在「引擎出不了题」时是 **fail-closed**
    # （cmd="" + blocked_by 写明缺什么），不再是硬给一条必败命令。
    # 真臂实测：那两条命令分别 rc=1「没有候选可写」/ rc=2「配对没有对象」。
    #
    # 2026-12-04 扩到 analyze：`3a8ed49` 给 analyze 加了上游校验 ——
    # roofline 的 `layer` 不可用 / 自洽门 mismatch 时，**必须**写 blocked_by
    # 告诉调用方「下游不可达，先补分析」。这不是掩码，恰恰是反掩码
    # （原来会带着坏数据分析往下走）。
    #
    # **注意 blocked_by 的两种语义**（这一点最初写错过，记在这里防复发）：
    #   · direction/paired：`blocked_by` = 「**本任务做不了**」→ cmd 必须为空
    #   · analyze：`blocked_by` = 「**当前产物不可用**」→ cmd 恰恰是**修复状态**
    #     的那条命令（重跑 derive）。两者不矛盾：前者是终态，后者是修复入口。
    if tt in ("direction", "paired", "analyze"):
        assert isinstance(plan["blocked_by"], list), plan
        if tt in ("direction", "paired") and plan["blocked_by"]:
            assert not (plan.get("cmd") or "").strip(), (
                "%s 声明了做不了（blocked_by=%r）却又给了 cmd —— "
                "fail-closed 的语义就是不给必败命令"
                % (tt, plan["blocked_by"]))
    else:
        assert plan["blocked_by"] == [], (tt, plan["blocked_by"])


# =====================================================================
# 2. 上游缺失 → blocked_by 非空（不能跳步）
# =====================================================================

def test_blocked_by_nonempty_when_task_definition_missing(tmp_path):
    """card 的上游是题面：没有 definition.json/workload.jsonl → 不可达。"""
    card = make_card(tmp_path, skeleton=False, shapes=False, roofline=False)
    plan = ns.plan_next(card)
    assert plan["task_type"] == "card", plan
    assert plan["blocked_by"], plan


def test_blocked_by_nonempty_when_shape_input_missing(tmp_path):
    """analyze 的上游是 shapes.yaml：没有形状输入（但有题面）→ 不可达。"""
    card = make_card(tmp_path, roofline=False, shapes=False, definition=True)
    plan = ns.plan_next(card)
    assert plan["task_type"] == "analyze", plan
    assert plan["blocked_by"], plan


def test_paired_without_base_is_blocked(tmp_path):
    """paired 缺 `defaults.base` → 不可达（`--control` 没法自己补出来）。

    历史 bug：这里曾把 `'<基线>'` 占位符拼进 cmd，模板渲染成
    「照做（复制粘贴即可）」，agent 粘进 shell 会拿一个叫 `<基线>` 的
    变体名去跑。对照组只能由人指定（选错 = 拿两个不同基线比），
    所以正确形态是 cmd 空 + blocked_by + need。
    """
    card = make_card(tmp_path, records=[_record(
        "v-impl", decision="INCONCLUSIVE", significant=False)])
    plan = ns.plan_next(card)
    assert plan["task_type"] == "paired", plan
    assert plan["blocked_by"], plan
    assert not (plan.get("cmd") or "").strip(), plan["cmd"]
    assert (plan.get("detail") or {}).get("need"), plan


def test_analyze_refuses_measured_layer(tmp_path):
    """layer=measured 是「还没分析」—— 未知不许猜，禁止往下走（ARCH §3 ②）。"""
    card = make_card(tmp_path, roofline_layer="measured")
    plan = ns.plan_next(card)
    assert plan["task_type"] == "analyze", plan
    assert plan["blocked_by"], "layer=measured 没标成不可达"


# =====================================================================
# 3. 老字段向后兼容（action/why/cmd 不能删）
# =====================================================================

def test_legacy_fields_kept(tmp_path):
    card = fix_ab_test(tmp_path)
    plan = ns.plan_next(card)
    for k in ("action", "reason", "cmd", "detail", "n_records", "n_claimable",
              "n_pending", "n_proposed", "n_refuted"):
        assert k in plan, "老字段 %r 被删了" % k
    assert plan["action"] == "run"          # ab_test 的老名字


def test_iso_legacy_actions(tmp_path):
    """direction 沿用老名字 explore、deliver 沿用老名字 report。"""
    p1 = ns.plan_next(fix_direction(tmp_path / "a"))
    assert p1["action"] == "explore" and p1["task_type"] == "direction"
    p2 = ns.plan_next(fix_deliver(tmp_path / "b"))
    assert p2["action"] == "report" and p2["task_type"] == "deliver"


# =====================================================================
# 4. cmd 可执行性：**分三层，一层只证明一层**（L4 不在这里）
#
# 历史缺陷（本轮修复的起因）：这里原来只有一条断言 —— `cmd --help` rc==0 ——
# 却被当成「cmd 可执行」，进而被当成「业务跑得通」。实测 argparse 的 `--help`
# **先于一切参数校验**退出 0（`test_help_exit0_is_blind_to_args` 复现并钉住）：
#
#   derive.py grouped-gemm -C /tmp/nonexistent-card --shape pub-2048 --help → rc=0
#   derive.py grouped-gemm -C /tmp/nonexistent-card --shape pub-2048        → rc=1
#
# 现在的分层（L4 = 真跑出产物，**不在本文件**，见 `scripts/verify_cmd_l4.py`）：
#
#   L1 静态     shlex 可解析 + 首 token 是解释器 + 脚本路径**真的存在**
#               证明：这是一条**指向真实脚本**的命令行
#               不证明：脚本能启动、参数对、跑得通
#   L2 启动     `cmd --help` rc==0
#               证明：解释器能加载脚本、argparse 能建起来
#               不证明：**任何**参数契约 —— 追加一个它不认识的参数，--help 照样 rc==0
#   L3 参数契约  真跑 cmd（把卡路径换成不存在的），只看**报错类型**
#               argparse 错误（unrecognized arguments / invalid choice …）→ 红
#               业务错误（卡不存在 / 缺文件 / 拒绝跑 …）→ 绿（说明参数已越过 argparse）
#               不证明：业务跑得通、产物对 —— 那是 L4
#
# **L4 不放在本文件**：L4 要真跑（写账本/写知识/可能要 GPU），慢且污染仓库，
# 由 `scripts/verify_cmd_l4.py` 在沙箱仓库里做（见该文件头部）。
# =====================================================================

#: 合法解释器前缀。`python3 -I` 是本仓脚本的统一入口（`-I` 隔离 dsh 环境）。
EXEC_FIRST_TOKENS = ("python3", "python", "sh", "bash")

#: **必须**是「人来做」的 task_type（cmd 必须为空，且必须给结构化步骤）。
#:
#: 这组存在本身就是反假绿的：cmd 为空时，测试**换一套断言**（要求
#: `detail.manual_steps` 或 `detail.need`），而不是跳过。所以「cmd 没了」
#: 不会让覆盖消失，只会让断言转向。
#:  · implement —— 实现一个变体 = 写代码，没有 shell 命令能代做。
#:
#: 若哪天它把散文塞回 cmd（历史上 fix 就是「看下面的 problems 逐条修」），
#: `test_manual_cmd_branch_is_structured` 会红 —— 散文不是命令。
#: **cmd 可以为空**的 task_type（设计如此，不是缺陷）。
#:
#: 2026-12-03 加 direction / paired：
#:   · direction：队列空 + 无冠军 + 引擎出不了题时，实测 `explore.py --apply`
#:     rc=1「没有候选可写」。开发修掉这个死锁后，该分支改为 `cmd=""` +
#:     `need`（需要人给方向）—— **设计上的 fail-closed**，不是坏命令。
#:   · paired：对照组与候选同源（control == candidate）时 `paired` rc=2
#:     「配对没有对象」。修复后同样 `cmd=""` + `need`。
#: 这两条现有明确的 fail-closed 语义（真臂实测证据在
#: `/tmp/ABC-DEADLOCK-FIX-REPORT.md`），所以归入「允许空 cmd」。
MANUAL_TT = ("implement", "direction", "paired")

#: **两形态** task_type：cmd 可以是空（配结构化步骤），也可以是**真命令**。
#:
#: fix 是唯一一个这样的分支，理由是它的预检问题分两类：
#:   · 代码/登记类（改 `_common.py`、改 `candidates.yaml`）→ 没有 shell 命令
#:     能代做 → `cmd=""` + `detail.manual_steps`；
#:   · 分析层类（bottleneck 记录缺失/过期）→ 重跑 derive 就是修复 →
#:     `cmd = analyze_cmd(card)`，是一条**真命令**。
#: 用单形态判据会把其中一种误杀，所以两形态都要验（`test_fix_branch_dual_shape`）。
DUAL_SHAPE_TT = ("fix",)

#: 有 shell cmd 的 task_type = 12 类里去掉上面两组。`stop` 不在 TASK_TYPES，
#: 单独在 `test_stop_branch_is_parameterized` 里三层全验。
SHELL_TT = tuple(t for t in ns.TASK_TYPES
                 if t not in MANUAL_TT and t not in DUAL_SHAPE_TT)

#: argparse 的**参数错误**特征。任一条出现 = L3 红（参数与脚本契约不一致）。
ARGPARSE_ERROR_MARKERS = (
    "unrecognized arguments",
    "invalid choice",
    "the following arguments are required",
    "no such option",
    "unrecognized option",
    "expected one argument",
    "error: argument",
)

#: 英文业务错误特征（中文输出直接用 `_has_cjk` 判）。
ENGLISH_BUSINESS_MARKERS = (
    "no such file", "not found", "no_champion", "no_methods", "no_record",
    "no changes", "missing", "cannot find", "no card",
)


def _is_shell_command(cmd: str) -> bool:
    """cmd 是不是一条 shell 命令行（只看首 token，不执行）。"""
    try:
        toks = shlex.split(cmd or "")
    except ValueError:
        return False
    return bool(toks) and toks[0] in EXEC_FIRST_TOKENS


def _has_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in (text or ""))


def assert_L1(cmd: str) -> list:
    """L1（静态语法）：cmd 能 shlex 解析、首 token 是解释器、脚本路径存在。

    **证明什么**：这是一条指向**真实脚本**的、语法上可执行的命令行。
    **不证明什么**：脚本能否启动（L2）、参数是否被接受（L3）、业务是否跑通（L4）。
    纯静态，0.1 秒级，无副作用。
    """
    text = (cmd or "").strip()
    assert text, "L1 红：cmd 是空的 —— 空 cmd 属于「人来做」的分支，不该进 L1"
    try:
        toks = shlex.split(text)
    except ValueError as e:
        raise AssertionError(
            "L1 红：cmd 连 shlex 都解析不了（引号不配对？）：%r（%s）" % (cmd, e))
    assert toks, "L1 红：cmd 解析后为空"
    assert toks[0] in EXEC_FIRST_TOKENS, (
        "L1 红：首 token %r 不是解释器 %s —— 这不是一条可直接执行的命令行：%r"
        % (toks[0], list(EXEC_FIRST_TOKENS), cmd))
    scripts = [t for t in toks if t.endswith(".py") or t.endswith(".sh")]
    assert scripts, (
        "L1 红：cmd 里没有任何 .py/.sh 脚本路径 —— 看不出它要跑哪个脚本：%r" % cmd)
    for s in scripts:
        p = Path(s) if Path(s).is_absolute() else (REPO / s)
        assert p.is_file(), (
            "L1 红：脚本不存在 %s（cmd=%r）—— 命令指向不存在的脚本，谁跑谁失败"
            % (p, cmd))
    return toks


def assert_L2(cmd: str, timeout: int = 180):
    """L2（启动）：`cmd --help` rc==0，证明进程**能启动**并建起 argparse。

    **只证明这一层**：解释器存在、脚本可读、顶层 import 没炸。
    **不证明参数契约**：`--help` 是 argparse 里最先触发的动作，任何未知参数
    都来不及被拒绝就退出 0。L2 绿 ≠ L3 绿，更 ≠ L4 绿 —— 旧测试正是在这里
    用一层冒充了全部。
    """
    text = (cmd or "").strip()
    assert text, "L2 红：cmd 是空的，无法启动"
    try:
        toks = shlex.split(text)
    except ValueError as e:
        raise AssertionError("L2 红：cmd 解析不了：%r（%s）" % (cmd, e))
    try:
        proc = subprocess.run(toks + ["--help"], cwd=str(REPO),
                              capture_output=True, text=True, timeout=timeout)
    except OSError as e:
        raise AssertionError(
            "L2 红：进程起不来（这不是可执行命令）：%r（%s: %s）"
            % (cmd, type(e).__name__, e))
    assert proc.returncode == 0, (
        "L2 红：%r 跑 --help rc=%s\nstdout=%s\nstderr=%s"
        % (cmd, proc.returncode, proc.stdout[-400:], proc.stderr[-400:]))
    return proc


def _broken_card_argv(card, cmd: str, scratch) -> list:
    """把 cmd 里的**卡路径**（以及 `.so` 目标）换成不存在的位置。

    为什么要换：L3 只问「参数被接受了吗」，所以必须让脚本**必然走到业务错误**。
    真卡路径会真的跑业务（有副作用、依赖 GPU），而且「跑成功」反而说明不了
    argparse 是否接受参数。
    """
    scratch = Path(scratch)
    miss_card = str(scratch / "不存在的卡-9x7")
    miss_so = str(scratch / "不存在的目标-9x7.so")
    out = []
    for t in shlex.split(cmd):
        if t == str(card):
            out.append(miss_card)
        elif t.endswith(".so"):
            out.append(miss_so)
        else:
            out.append(t)
    return out


def assert_L3(card, cmd: str, scratch, timeout: int = 180):
    """L3（参数契约）：真跑 cmd（卡换成不存在的），只看**报错类型**。

    **证明什么**：脚本接受了 `plan_next` 给的这些参数 —— 它越过了 argparse、
    进入业务逻辑，然后因为「卡/目标不存在」这类**业务**原因失败或空转。
    **不证明什么**：参数**值**的语义正确、业务跑得通、产物对（L4）。

    判据刻意不依赖退出码：本仓不少脚本用 rc=2 表示业务拒绝（六道门），
    拿 rc 判 layer 会误杀。只认两件事：
      ① 有 argparse 参数错误特征 → 红；
      ② 没有任何业务错误特征（中文字样/英文 business marker）→ 也无法证明
         参数被接受（可能被当成某个选项的值吞掉了）→ 红。
    """
    text = (cmd or "").strip()
    assert text, "L3 红：cmd 是空的"
    argv = _broken_card_argv(card, text, scratch)
    try:
        proc = subprocess.run(argv, cwd=str(REPO), capture_output=True,
                              text=True, timeout=timeout)
    except OSError as e:
        raise AssertionError("L3 红：进程起不来：%r（%s）" % (cmd, e))
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    low = combined.lower()
    hits = [m for m in ARGPARSE_ERROR_MARKERS if m in low]
    assert not hits, (
        "L3 红：argparse 拒绝了 plan_next 给的参数（%s）—— 命令与脚本的参数契约不一致：\n"
        "  cmd = %r\n--- 输出 ---\n%s" % (", ".join(hits), text, combined[-1200:]))
    reached_business = _has_cjk(combined) or any(
        m in low for m in ENGLISH_BUSINESS_MARKERS)
    assert reached_business, (
        "L3 红：把卡换成不存在的路径后，脚本既没报参数错、也没走到业务逻辑 —— "
        "无法证明「这些参数已被接受」：\n  cmd = %r\n--- 输出 ---\n%s"
        % (text, combined[-1200:]))
    return proc


def _plan_and_cmd(tmp_path, tt):
    """造该类夹具 → plan_next → 断言判成该类 → 返回 (card, cmd)。"""
    card = STAGE_BUILDERS[tt](tmp_path)
    plan = ns.plan_next(card)
    assert plan["task_type"] == tt, (tt, plan)
    cmd = plan["cmd"]
    assert cmd.strip(), (
        "%s 的 cmd 是空的 —— 如果这是**新**改成「人来做」的分支，请把它登记进 "
        "MANUAL_TT 并说明必须给什么结构化步骤；不许静默跳过：%r" % (tt, plan))
    return card, cmd


@pytest.mark.parametrize("tt", SHELL_TT)
def test_cmd_L1_parseable_and_script_exists(tmp_path, tt):
    """L1：shlex 可解析、首 token 是解释器、脚本文件存在（纯静态）。

    证明「这是一条指向真脚本的命令行」；不证明启动/参数/业务。
    """
    _card, cmd = _plan_and_cmd(tmp_path, tt)
    assert_L1(cmd)


@pytest.mark.parametrize("tt", SHELL_TT)
def test_cmd_L2_starts(tmp_path, tt):
    """L2：`cmd --help` rc==0 —— **只证明能启动**，不许冒充参数/业务验证。

    旧测试用这一条声称「cmd 可执行」；现在它仍然保留（它确实能抓「脚本没了/
    import 炸了」），但名字与边界写死：参数契约在 L3，业务在
    `scripts/verify_cmd_l4.py`。
    """
    _card, cmd = _plan_and_cmd(tmp_path, tt)
    proc = assert_L2(cmd)
    assert proc.stdout or proc.stderr, "%s 的 --help 没有任何输出：%r" % (tt, cmd)


@pytest.mark.parametrize("tt", SHELL_TT)
def test_cmd_L3_argparse_accepts(tmp_path, tt):
    """L3：真跑 cmd（卡换成不存在的），argparse 必须接受这些参数。

    判据只看**报错类型**：argparse 错误 → 红；业务错误（卡不存在/缺文件/
    拒绝跑）→ 绿。证明「参数契约对」，不证明「业务跑得通」（那是 L4）。
    """
    card, cmd = _plan_and_cmd(tmp_path, tt)
    assert_L3(card, cmd, tmp_path)


def test_help_exit0_is_blind_to_args(tmp_path):
    """把旧的假绿判据原样复现，钉住它**证明力为零**。

    同一 cmd 追加一个脚本根本不认识的参数后：
      · `cmd --bad-arg --help` 仍然 rc==0（旧断言照样绿）；
      · L3 立刻红（unrecognized arguments）。
    所以「--help 退出 0」不能作为「cmd 可执行/参数合法」的证据。
    若哪天 argparse 行为变了导致前提不成立，本用例会红并提示重写 ——
    但**不能**因此退回「--help 当可执行」。
    """
    card = STAGE_BUILDERS["analyze"](tmp_path)
    base_cmd = ns.plan_next(card)["cmd"]
    bad_cmd = base_cmd + " --这个参数根本不存在"
    proc = subprocess.run(shlex.split(bad_cmd) + ["--help"], cwd=str(REPO),
                          capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, (
        "前提变了：--help 不再「先于参数校验」退出 0（rc=%s）。本用例论点需重写，"
        "但**不能**因此退回「--help 当可执行」：%r" % (proc.returncode, bad_cmd))
    with pytest.raises(AssertionError, match="argparse"):
        assert_L3(card, bad_cmd, tmp_path)


def fix_fix(tmp_path):
    """fix 分支：预检发现候选不能跑（direction 拼错 → 方向预算计不了）。"""
    return make_card(tmp_path, candidates=[dict(_cand(), direction="nosuch")],
                     variants=("v-impl",))


@pytest.mark.parametrize("tt", MANUAL_TT)
def test_manual_cmd_branch_is_structured(tmp_path, tt):
    """「人来做」的分支：**cmd 必须为空，且给结构化的人工步骤**。

    为什么这条不是「跳过」：实现变体是写代码，没有一条可复制粘贴的 shell
    命令能代做。正确形态是 `cmd=""` + `detail.manual_steps`（agent 自己能做，
    但没有命令）或 `detail.need`（外部输入，agent 造不出来）。

    历史缺陷：`fix` 的 cmd 曾是散文「看下面的 problems 逐条修」——
    它会被模板渲染成「照做（复制粘贴即可）」，agent 粘进 shell 直接报错。
    本用例堵死两种坏形态：
      · cmd 非空但不是 shell → 红（散文回潮）
      · cmd 非空且是 shell → 红（已可执行：请移出 MANUAL_TT，纳入 L1/L2/L3）
      · cmd 空且既无 manual_steps 也无 need → 红（agent 拿到空下一步）
    """
    card = STAGE_BUILDERS[tt](tmp_path)
    plan = ns.plan_next(card)
    assert plan["task_type"] == tt, (tt, plan)
    cmd = plan["cmd"]
    if cmd.strip():
        if _is_shell_command(cmd):
            raise AssertionError(
                "%s 的 cmd 现在可执行了 —— 已修复：请把它移出 MANUAL_TT，"
                "并纳入 L1/L2/L3 参数化：%r" % (tt, cmd))
        raise AssertionError(
            "%s 的 cmd 是**散文**（不是 shell 命令、也不是空）—— 正是历史上"
            "「复制粘贴即可」的假命令形态：%r" % (tt, cmd))
    detail = plan.get("detail") or {}
    steps = detail.get("manual_steps") or []
    need = detail.get("need") or []
    assert steps or need, (
        "%s 的 cmd 是空的，但既没有 manual_steps 也没有 need —— agent 会拿到"
        "一个空的「下一步」：%r" % (tt, plan))
    if steps:
        assert all(str(s).strip() for s in steps), (
            "%s 的 manual_steps 里有空步骤：%r" % (tt, steps))


def test_fix_branch_dual_shape(tmp_path):
    """fix：两形态都合法，但**散文是第三种形态，必须红**。

    fix 的预检问题分两类（见 `DUAL_SHAPE_TT` 注释），所以它的 cmd 有两条合法出路：
      · 空 cmd + 结构化步骤（代码/登记类问题）；
      · 真 shell 命令（分析层问题 → 重跑 derive 就是修复）。
    `fix_fix` 夹具实测走的是第一条（direction 拼错 → direction 预算计不了）。
    本用例把判据写成两形态，并额外断言 `detail.problems` 非空 ——
    `fix` 的全部意义就是「先修这些问题」，没有问题清单的 fix 是空判定。
    """
    card = fix_fix(tmp_path)
    plan = ns.plan_next(card)
    assert plan["task_type"] == "fix", plan
    assert plan["detail"].get("problems"), (
        "fix 分支没有 problems 清单 —— 它存在的意义就是给出问题：%r" % plan)
    cmd = plan["cmd"]
    if cmd.strip():
        if not _is_shell_command(cmd):
            raise AssertionError(
                "fix 的 cmd 是**散文**（第三种形态，不是命令）—— 历史上"
                "「看下面的 problems 逐条修」就是这种形态，agent 粘进 shell 会报错：%r"
                % cmd)
        # 形态二：真命令 → 三层判据同样适用（不许因为是 fix 就放宽）
        assert_L1(cmd)
        assert_L2(cmd)
        assert_L3(card, cmd, tmp_path)
    else:
        detail = plan.get("detail") or {}
        assert (detail.get("manual_steps") or detail.get("need")), (
            "fix 的 cmd 是空的，但既没有 manual_steps 也没有 need：%r" % plan)


def fix_fix_bottleneck_only(tmp_path):
    """fix 的**真命令**形态：分析层产物全缺 → problems 只剩「缺 bottleneck 记录」一条
    → 重跑 derive 就是修复，所以 cmd 是 analyze_cmd(card)。

    实测触发条件（四种组合都试过，只有这一种走真命令）：
      roofline=True  + shape 任意            → ab_test（瓶颈门已过）
      roofline=False + shapes=True           → analyze（analyze 分支先接管）
      roofline=True(measured) + shapes=False → ab_test
      roofline=False + shapes=False + **无 bottleneck 块** → fix + analyze_cmd ✅
    """
    card = make_card(tmp_path, roofline=False, shapes=False,
                     candidates=[_cand()], variants=("v-impl",))
    doc = yaml.safe_load((card / "candidates.yaml").read_text(encoding="utf-8"))
    doc.pop("bottleneck", None)
    (card / "candidates.yaml").write_text(
        yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return card


def test_fix_real_command_shape(tmp_path):
    """fix 的第二种形态：**cmd 是真 shell 命令**（分析层问题 → 重跑 derive 就是修复）。

    这条与 `test_fix_branch_dual_shape` 合起来把 fix 的两种合法出口都钉住：
      · 代码/登记类问题 → cmd="" + manual_steps（那个用例）
      · 分析层问题     → cmd=analyze_cmd(card)（本用例）

    真命令形态必须**过 L1/L2/L3**：不许因为「它是 fix」就放宽成「跑起来不报错就行」，
    否则又回到「--help 退出 0 就算可执行」的老路。
    """
    card = fix_fix_bottleneck_only(tmp_path)
    plan = ns.plan_next(card)
    assert plan["task_type"] == "fix", plan
    probs = plan["detail"].get("problems") or []
    assert probs and all(("bottleneck" in p or "瓶颈" in p) for p in probs), (
        "夹具失效：fix 的真命令形态要求 problems 全落在分析层，实测是 %r" % probs)
    cmd = plan["cmd"]
    assert cmd.strip(), (
        "分析层问题的 fix 应该给出真命令（重跑 derive 就是修复），现在是空 cmd：%r"
        % plan)
    assert _is_shell_command(cmd), "fix 的 cmd 不是 shell 命令（散文回潮？）：%r" % cmd
    assert "derive.py" in cmd, (
        "分析层问题的修复命令应该是重跑 derive，实际是：%r" % cmd)
    assert_L1(cmd)
    assert_L2(cmd)
    assert_L3(card, cmd, tmp_path)


def fix_stop(tmp_path):
    """stop 分支：候选全撞硬结论（split-K）→ 前提不成立，不为填预算造改动。"""
    return make_card(
        tmp_path,
        candidates=[dict(_cand(), hypothesis="split-k streamk 分解 K 轴")],
        variants=("v-impl",))


def test_stop_branch_is_parameterized(tmp_path):
    """stop：分支可达 + 不声称下游产物 + cmd **三层全过**。

    stop 不在 12 类里，所以它从来没被参数化过；这条用例把它当一等公民验：
    L1（脚本存在）、L2（能启动）、L3（`status` 接受 -C 参数）。
    """
    card = fix_stop(tmp_path)
    plan = ns.plan_next(card)
    assert plan["task_type"] == "stop", plan
    assert plan["downstream"] == [], (
        "stop 不该声称有下游产物：%r" % plan["downstream"])
    assert plan["reason"], "没有 why 的判定等于没判"
    assert_L1(plan["cmd"])
    assert_L2(plan["cmd"])
    assert_L3(card, plan["cmd"], tmp_path)


# ---------------------------------------------------------------- 负例（必须真红）
# 三条已知缺陷形态：只要断言真的在验东西，它们就必须抛 AssertionError。
# 这些用例**绿 = 断言抓得住缺陷**，不是「缺陷不存在」。

def test_negative_L1_missing_script_must_go_red(tmp_path):
    """负例①：脚本路径不存在 → L1 必须红（旧 --help 判据抓不到这个）。"""
    bad = "python3 -I %s --bad-arg" % (tmp_path / "不存在的脚本-9x7.py")
    with pytest.raises(AssertionError, match="L1"):
        assert_L1(bad)


def test_negative_L3_unknown_flag_must_go_red(tmp_path):
    """负例②：真脚本 + 完全不认识的参数 → L3 必须红（unrecognized arguments）。

    注意：**同一条命令加 `--help` 仍然 rc==0**（见
    `test_help_exit0_is_blind_to_args`），所以这条负例同时证明「L2 绿 ≠ L3 绿」。
    """
    card = STAGE_BUILDERS["analyze"](tmp_path)
    bad = ns.plan_next(card)["cmd"] + " --完全不认识的参数"
    with pytest.raises(AssertionError, match="argparse"):
        assert_L3(card, bad, tmp_path)


def test_negative_L2_comment_only_must_go_red():
    """负例③：`# 注释` → L1/L2 必须红（复制粘贴什么也不会发生）。"""
    bad = "# 注释：这不可能是命令"
    with pytest.raises(AssertionError, match="L1"):
        assert_L1(bad)
    with pytest.raises(AssertionError, match="L2"):
        assert_L2(bad)


# =====================================================================
# 5. 变异验证：删掉某一类 → 测试必须红
# =====================================================================

def _mutate(src, old, new):
    assert old in src, "变异锚点不存在（nextstep.py 改了？）：%r" % old
    return src.replace(old, new, 1)


def _mutant_module(name, text):
    """把改过的源码当模块跑（__file__ 指向真文件，_REPO/_LOOP_PY 才能解析对）。"""
    mod = types.ModuleType(name)
    mod.__file__ = str(NS_PATH)
    sys.modules[name] = mod
    exec(compile(text, str(NS_PATH), "exec"), mod.__dict__)
    return mod


def test_mutation_delete_ablate_branch_turns_red(tmp_path):
    """变异①：把 ablate 分支的触发条件改成永不成立 → 判定必须不再是 ablate。

    证明「删掉某一类 → 本文件的 test_each_task_type[ablate] 会红」，
    而不是断言恒真。
    """
    src = NS_PATH.read_text(encoding="utf-8")
    text = _mutate(src, '        if not ab["done"]:',
                   '        if False and not ab["done"]:')
    mut = _mutant_module("_mut_nextstep_ablate", text)
    plan = mut.plan_next(fix_ablate(tmp_path))
    assert plan["task_type"] != "ablate", (
        "删掉 ablate 分支后仍然判成 ablate —— 用例抓不住回归：%r" % plan)


def test_mutation_delete_analyze_gate_turns_red(tmp_path):
    """变异②：把 analyze 闸门删掉 → 缺 roofline 的卡会被直接放行到后续分支。"""
    src = NS_PATH.read_text(encoding="utf-8")
    text = _mutate(src, '    if not rs["done"]:',
                   '    if False and not rs["done"]:')
    mut = _mutant_module("_mut_nextstep_analyze", text)
    plan = mut.plan_next(fix_analyze(tmp_path))
    assert plan["task_type"] != "analyze", (
        "删掉 analyze 闸门后仍然判成 analyze —— 用例抓不住回归：%r" % plan)


# =====================================================================
# 6. `loop.py do`（收口命令）：打印/执行/防递归
# =====================================================================

loop = _load("_t12_loop", LOOP_PATH)


def _fake_plan(cmd, task_type="ab_test", action="run"):
    return {"card": "op-fake", "task_type": task_type, "action": action,
            "reason": "夹具判定", "cmd": cmd, "upstream": ["op-fake/_common.py"],
            "downstream": ["op-fake/runs/loop/*.jsonl"], "blocked_by": [],
            "n_records": 0, "n_claimable": 0, "n_pending": 1, "n_proposed": 0,
            "n_refuted": 0, "detail": {}}


@contextlib.contextmanager
def _patched_nextstep(plan):
    nsmod = loop._nextstep()
    old = nsmod.plan_next
    nsmod.plan_next = lambda card: dict(plan)
    try:
        yield nsmod
    finally:
        nsmod.plan_next = old


def _run_do(card, *, do_exec, json_out=True):
    """调 loop._cmd_do 并抓 stdout 的契约行。"""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = loop._cmd_do(SimpleNamespace(card=card, do_exec=do_exec,
                                          json_out=json_out))
    lines = [x for x in buf.getvalue().splitlines() if x.strip().startswith("{")]
    doc = json.loads(lines[-1]) if lines else None
    return rc, doc, buf.getvalue()


def test_do_default_only_prints(tmp_path):
    """`do --json` 默认只判定不执行（executed=false，rc=0；命令没有被跑）。"""
    card = fix_ab_test(tmp_path)
    marker = tmp_path / "should_not_run.txt"
    cmd = "python3 -c \"open(%r,'w').write('ran')\"" % str(marker)
    with _patched_nextstep(_fake_plan(cmd)):
        rc, doc, out = _run_do(card, do_exec=False)
    assert rc == 0, out
    assert doc["executed"] is False and doc["rc"] is None, doc
    assert doc["task_type"] == "ab_test", doc
    assert not marker.exists(), "没加 --exec 却执行了命令"


def test_do_exec_really_runs(tmp_path):
    """`do --exec` 真的执行 cmd，并把子进程退出码透传。"""
    marker = tmp_path / "ran.txt"
    card = fix_ab_test(tmp_path / "card")
    cmd = "python3 -c \"open(%r,'w').write('ok')\"" % str(marker)
    with _patched_nextstep(_fake_plan(cmd)):
        rc, doc, out = _run_do(card, do_exec=True)
    assert rc == 0, out
    assert doc["executed"] is True and doc["rc"] == 0, doc
    assert marker.read_text() == "ok", "do --exec 没真的执行命令"


def test_do_exec_refuses_recursion_into_next_or_do(tmp_path):
    """防递归①：cmd 里再调 loop.py next/do（协调器调协调器）→ 拒绝执行。"""
    card = fix_ab_test(tmp_path / "card")
    for sub in ("next", "do"):
        cmd = "python3 -I %s -C %s %s --json" % (LOOP_PATH, card, sub)
        with _patched_nextstep(_fake_plan(cmd)):
            rc, doc, out = _run_do(card, do_exec=True)
        assert rc == 2, (sub, rc, out)
        assert doc["executed"] is False and doc["refused"], doc
        assert "成环" in doc["refused"] or "协调器" in doc["refused"], doc


def test_do_exec_refuses_non_shell_cmd(tmp_path):
    """散文 cmd（不是 shell 命令）→ `do --exec` 只打印不代跑。

    真实 implement 分支现在给的是**空 cmd**（写代码没有命令），所以散文这种
    形态只能由夹具直接构造 —— 它仍在防御「有人又把散文写回 cmd」，
    这是 `_chain_cmd_safety` 那层守卫的回归用例。
    """
    card = fix_implement(tmp_path)
    plan = _fake_plan("编辑 %s/_common.py：把 v-new 加进 VARIANTS" % card,
                      task_type="implement", action="implement")
    with _patched_nextstep(plan):
        rc, doc, out = _run_do(card, do_exec=True)
    assert rc == 2 and doc["executed"] is False, (rc, doc, out)
    assert "不是一条 shell 命令" in doc["refused"], doc


def test_do_exec_refuses_empty_cmd(tmp_path):
    """implement 的真 cmd 是空的 → `do --exec` 必须拒绝（没有可执行的命令）。"""
    plan = ns.plan_next(fix_implement(tmp_path))
    assert not (plan.get("cmd") or "").strip(), plan
    with _patched_nextstep(plan):
        rc, doc, out = _run_do(fix_implement(tmp_path), do_exec=True)
    assert rc == 2 and doc["executed"] is False, (rc, doc, out)
    assert "cmd 为空" in (doc["refused"] or ""), doc


def test_do_exec_depth_guard(tmp_path, monkeypatch):
    """防递归②：子进程环境里的 TOOKIT_LOOP_DO_DEPTH 让重入的 do 拒绝执行。"""
    card = fix_ab_test(tmp_path / "card")
    marker = tmp_path / "nested.txt"
    cmd = "python3 -c \"open(%r,'w').write('x')\"" % str(marker)
    monkeypatch.setenv("TOOKIT_LOOP_DO_DEPTH", "1")
    with _patched_nextstep(_fake_plan(cmd)):
        rc, doc, out = _run_do(card, do_exec=True)
    assert rc == 2 and doc["executed"] is False, (rc, doc, out)
    assert "重入" in (doc["refused"] or ""), doc
    assert not marker.exists(), "深度守卫失效：嵌套 do 真执行了"


def test_do_cli_runs_on_real_card(tmp_path):
    """验收口径：`loop.py -C <卡> do --json` 在真卡上能跑、输出契约行。"""
    real = REPO / "Plugins" / "ops" / "skills" / "op-moe-layer-l1"
    if not (real / "candidates.yaml").is_file():
        pytest.skip("仓库里没有 op-moe-layer-l1（精简部署）")
    proc = subprocess.run(
        [sys.executable, "-I", str(LOOP_PATH), "-C", str(real), "do", "--json"],
        cwd=str(REPO), capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, (proc.stdout[-500:], proc.stderr[-500:])
    lines = [x for x in proc.stdout.splitlines() if x.strip().startswith("{")]
    assert lines, "do --json 没给契约行：%r" % proc.stdout[-500:]
    doc = json.loads(lines[-1])
    assert doc["action"] == "do" and doc["task_type"], doc
    assert doc["executed"] is False, doc


# =====================================================================
# 4. isa 可达性：候选 id ≠ 变体名（真卡常态）
# =====================================================================

def test_isa_reachable_when_candidate_id_differs_from_variant(tmp_path):
    """账本 `tag` 是**变体名**，候选 id 常常不同 —— isa_expect 不许因此被丢掉。

    真卡实测（2026-12-04）：15 张卡里 11 张有 `id != variant` 的候选
    （例：`p1-layout-pack` → `impl-x`）。`loop.py cmd_run` 把 `v["tag"]`（变体名）
    写进记录，而冠军链用 `_candidate_of(cands, tag)` 找候选 —— 原来只按 id 比，
    于是 `cand=None`，候选上声明的 `isa_expect` **被静默丢弃**，
    `isa` 分支结构性不可达（拿不到 declared 就永远 applicable=False）。

    这条钉住：id 与变体名不同、声明了 isa_expect、有 target/kernel 时，
    必须判成 isa 且 cmd 可执行。
    """
    cand = dict(_cand("p-layout", "v-impl"), isa_expect="ds_read_b128",
                isa_target="build/v-impl.so", isa_kernel="gemm_kernel")
    card = make_card(tmp_path, candidates=[cand], variants=("v-impl",),
                     # 记录 tag = 变体名（与 loop.py cmd_run 一致）
                     records=[_record("v-impl")], ablate="v-impl")
    plan = ns.plan_next(card)
    assert plan["task_type"] == "isa", (plan["task_type"], plan["detail"])
    assert (plan["detail"] or {}).get("declared") == "ds_read_b128", plan["detail"]
    assert "tools/isa_probe.py" in plan["cmd"] and "--kernel gemm_kernel" in plan["cmd"], \
        plan["cmd"]


def test_isa_not_claimed_when_candidate_id_differs_and_no_isa_expect(tmp_path):
    """反向：id ≠ 变体名但**没有**声明 isa_expect → 不许凭空要求 ISA 证据。

    否则上一个修复会把「所有 id≠variant 的卡」都硬拉去反汇编（造假数据）。
    """
    cand = _cand("p-layout", "v-impl")          # 无 isa_expect
    card = make_card(tmp_path, candidates=[cand], variants=("v-impl",),
                     records=[_record("v-impl")], ablate="v-impl")
    plan = ns.plan_next(card)
    assert plan["task_type"] != "isa", (plan["task_type"], plan["detail"])
