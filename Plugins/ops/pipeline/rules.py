#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阻塞规则目录（FIX4 P0-2）：decision / executor / compose / render 的**唯一** blocked 来源。

## 为什么要这个模块（R1 P1-1 / P1-9）

R1 实测同一处缺口在接线后会以三套 rule_id / 三套字段出现：

  · ``decision``：``state.records_without_impl``（7 字段，无 retry_hint）
  · ``executor``：``executor.upstream.missing.route_decision``（8 字段）
  · ``compose`` ：原样拼接上面两套（字段再叠一层 source）

对 agent 的后果是「同一件事三个名字、三份补齐指引」，且 blocked JSON 字段不稳定。
本模块把 **rule_id → 判据/补齐动作/重试提示** 钉成一张表：

- 所有层只许用 :func:`make` 构造 :class:`contracts.GateProblem`；
- ``GateProblem.to_dict()`` 只输出对外五字段（``contracts.GATE_PROBLEM_FIELDS``）；
- 未登记 rule_id 直接 ``ContractError``（fail-closed，不许自造）；
- 表里的 ``how_to_satisfy`` / ``retry_hint`` 必须是**可执行动作**（attempt-64 实测：
  agent 55 次读引擎源码反推规则，空话阻塞等于没写）。

与 P4-C（``engine/plan/blocked.py``）的关系：P4-C 是运行期引擎侧的同一契约
（五字段 + RULES）。本表是 pipeline 侧（尚未接运行时）的投影；两边 rule_id
命名空间约定一致（``gate.* / task.* / perf.* / env.* / budget.*`` 归 P4-C，
``upstream.* / state.* / stop.* / purpose.* / executor.* / compose.* / command.*``
归本表）。合入运行时后应做「并集」而不是再抄一份。
"""
from __future__ import annotations

from typing import Any

from .contracts import GATE_PROBLEM_FIELDS, GateProblem, contract_fail

__all__ = [
    "RULES",
    "RULE_PREFIXES",
    "make",
    "known",
    "defaults",
    "validate_problem",
]

#: rule_id 前缀 → 归属层（测试按这个查「谁产的阻塞」；新增前缀必须登记）。
RULE_PREFIXES: dict[str, str] = {
    "upstream": "decision/executor：入口产物缺口",
    "state": "decision：状态自相矛盾",
    "stop": "decision：停判 blocked",
    "purpose": "decision：P4-B 豁免 candidate 越权",
    "command": "decision/render：命令模板不可执行",
    "executor": "executor：派发契约问题",
    "compose": "compose：组合层问题",
}

#: 规则目录。每条只放**与代码同源**的判据与满足方式（真臂里出现过的门）。
#: ``threshold`` 写「满足条件」，``how_to_satisfy`` 写「怎么补」，``retry_hint``
#: 写「补完怎么验证」。三条都不许空（R1：空话阻塞等于没写）。
RULES: dict[str, dict[str, str]] = {
    # ── upstream.<签名谓词>：入口产物缺口（decision/executor 共用） ──────────
    "upstream.has_spec": {
        "threshold": "卡面契约完整（contract/shapes/bench/baselines 齐 + 指纹）",
        "how_to_satisfy": "跑 task=card：编辑/补齐卡面契约，或按题面 op_bootstrap 建卡",
        "retry_hint": "补完卡面后重跑 `loop.py next --json`，看 upstream.has_spec 是否消失",
    },
    "upstream.has_baseline": {
        "threshold": "baselines/base.json 存在且可追溯（BASELINE_RECEIPT 证据）",
        "how_to_satisfy": "跑 task=promote 把已 claim 的冠军写回 base，产出基线收据",
        "retry_hint": "写回后重跑 `loop.py next`；不要把 knowledge 的历史数当本轮基线",
    },
    "upstream.has_roofline": {
        "threshold": "roofline.json 存在（binding/achieved/achievable 可判定）",
        "how_to_satisfy": "跑 task=analyze：`derive.py -C {card} --shape {shape}` 产出画像",
        "retry_hint": "derive 成功后重跑 `loop.py next`；缺 PMC 先采 runs/pmc",
    },
    "upstream.has_pending_candidates": {
        "threshold": "candidates.yaml 至少一条 status=todo/doing 的正常用途候选",
        "how_to_satisfy": "跑 task=direction：把下一方向登记成 1–3 条可测候选",
        "retry_hint": "登记后重跑 `loop.py next`；已封方向不许重开",
    },
    "upstream.has_impl": {
        "threshold": "IMPL_CODE/BUILD 证据存在（实现文件 + 源码指纹）",
        "how_to_satisfy": "跑 task=implement：写变体并注册，产出可构建的实现",
        "retry_hint": "实现落盘后重跑 `loop.py next`；不要在无实现时直接测量",
    },
    "upstream.has_isa": {
        "threshold": "ISA_SIDECAR 证据存在（声明的指令真出现，且与源码 sha 一致）",
        "how_to_satisfy": "跑 task=isa：用 isa_probe 采集反汇编并落 runs/isa",
        "retry_hint": "ISA 落盘后重跑 `loop.py next`；不信口述「指令出现了」",
    },
    "upstream.has_records": {
        "threshold": "本轮账本有记录（runs/loop/*.jsonl 或 RECEIPTS 证据）",
        "how_to_satisfy": "跑 task=ab_test：用引擎口径 `loop.py run {tag}` 测一轮",
        "retry_hint": "记录出现后重跑 `loop.py next`；contended 窗口的数不算",
    },
    "upstream.has_verdict": {
        "threshold": "有可 claim 的裁决（ACCEPTED*/CALIBRATION_ONLY，五元组齐全）",
        "how_to_satisfy": "跑 task=ab_test/paired：拿机器判定的 verdict（非口述）",
        "retry_hint": "verdict 出现后重跑 `loop.py next`；REJECTED 的数不能拿去 claim",
    },
    "upstream.has_champion": {
        "threshold": "已验证冠军已定（knowledge/base/账本三源最小值）",
        "how_to_satisfy": "跑 task=claim：过闭环检查与五项审计，确定可晋升冠军",
        "retry_hint": "冠军出现后重跑 `loop.py next`；别拿弱基线当冠军",
    },
    # ── state.*：状态自相矛盾（decision 内部；每条的 how 都指向先补哪一步） ──
    "state.blocked": {
        "threshold": "stop.action != blocked（没有显式判死）",
        "how_to_satisfy": "先解决 blocked 里其它 rule_id；GPU/环境类阻塞等窗口后重跑",
        "retry_hint": "阻塞解除后重跑 `loop.py next`；不要绕门硬跑",
    },
    "state.roofline_without_spec": {
        "threshold": "has_roofline=true ⇒ has_spec=true（画像不能脱离卡面）",
        "how_to_satisfy": "先跑 task=card 补齐卡面契约，再重新 profile",
        "retry_hint": "卡面补齐后重跑 `loop.py next`；不要用旧画像顶新卡",
    },
    "state.impl_without_spec": {
        "threshold": "has_impl=true ⇒ has_spec=true（实现来源必须可追溯）",
        "how_to_satisfy": "先跑 task=card 补齐卡面契约，再重跑实现/构建",
        "retry_hint": "卡面补齐后重跑 `loop.py next`；不要保留无指纹实现",
    },
    "state.records_without_impl": {
        "threshold": "has_records=true ⇒ has_impl=true（记录必须能追到实现）",
        "how_to_satisfy": "先跑 task=implement 产出实现证据，再重跑测量",
        "retry_hint": "实现证据出现后重跑 `loop.py next`；陈旧/外来记录不算本轮证据",
    },
    "state.verdict_without_records": {
        "threshold": "has_verdict=true ⇒ has_records=true（裁决要能追到记录）",
        "how_to_satisfy": "先跑 task=ab_test 落本轮记录，再 claim",
        "retry_hint": "记录出现后重跑 `loop.py next`；历史裁决不能顶本轮",
    },
    "state.champion_without_spec": {
        "threshold": "has_champion=true ⇒ has_spec=true（冠军口径要可追溯）",
        "how_to_satisfy": "先跑 task=card 补齐卡面契约，再重新选冠军",
        "retry_hint": "卡面补齐后重跑 `loop.py next`",
    },
    "state.baseline_without_spec": {
        "threshold": "has_baseline=true ⇒ has_spec=true（基线来源要可追溯）",
        "how_to_satisfy": "先跑 task=card 补齐卡面契约，再重跑基线",
        "retry_hint": "卡面补齐后重跑 `loop.py next`",
    },
    # ── stop.* ────────────────────────────────────────────────────────────
    "stop.blocked": {
        "threshold": "stop_policy 未判 blocked",
        "how_to_satisfy": "按 stop_policy 的 detail 补齐（预算/GPU/方向）；补齐后重判",
        "retry_hint": "修正后重跑 `loop.py next`；不要无视停判继续跑",
    },
    # ── purpose.*：P4-B 豁免候选越权（ablation/calibration 不得被推荐去实现/主张） ──
    "purpose.exempt_candidates": {
        "threshold": "implement/claim/promote 只面向 purpose=performance 的候选",
        "how_to_satisfy": (
            "在 candidates.yaml 登记 purpose=performance 的正常候选（豁免件只做"
            "归因/校准，不声称收益）；ablation/calibration 候选走各自用途，不进主张链"
        ),
        "retry_hint": "登记正常候选后重跑 `loop.py next`；**不要用 purpose 字段绕门**",
    },
    # ── executor.*：派发契约问题 ──────────────────────────────────────────
    "executor.agent.no_prompt": {
        "threshold": "executor=agent 时 prompt 非空（renderer 或 instrument/command）",
        "how_to_satisfy": "给该 task 写 Plugins/ops/prompts/tasks/<task>.md，或注入 renderer",
        "retry_hint": "补 prompt 后重新 plan_execution；空 prompt 不许派给 agent",
    },
    "executor.mcp.no_tool": {
        "threshold": "executor=mcp 的 task 至少 1 条 ToolBinding",
        "how_to_satisfy": "在 task 契约里声明 ToolBinding(tool=<id>, collects=<ArtifactKind>)",
        "retry_hint": "补工具绑定后重新 plan_execution；mcp 模式必须有 tool",
    },
    "executor.auto.no_command": {
        "threshold": "executor=auto 的 task 必须有 command 模板",
        "how_to_satisfy": "在 task 契约里写 command（python3 -I ... -C {card} <sub>）",
        "retry_hint": "补 command 后重新 plan_execution；auto 模式必须给命令",
    },
    # ── compose.*：组合层问题 ────────────────────────────────────────────
    "compose.prompt.missing": {
        "threshold": "agent 类 task 的整轮 prompt 非空",
        "how_to_satisfy": "补 prompts/{global.md,states/<key>.md,tasks/<task>.md}，或注入 renderer",
        "retry_hint": "补模板后重跑 plan_next；空 prompt 不许发货",
    },
}


def known(rule_id: str) -> bool:
    """rule_id 是否已登记（含 ``command.*`` 这类前缀族由调用方显式登记）。"""
    return rule_id in RULES


def defaults(rule_id: str) -> dict[str, str]:
    """取规则目录里的三字段默认值；未知 rule_id 抛 ContractError（不许自造）。"""
    try:
        return dict(RULES[rule_id])
    except KeyError:
        raise contract_fail(
            "rules",
            "未登记的 rule_id=%r（新增阻塞必须先登记 rules.RULES，"
            "否则 agent 只能读源码反推）" % (rule_id,),
        ) from None


def make(rule_id: str, **overrides: Any) -> GateProblem:
    """按规则目录造一条 :class:`GateProblem`（三字段缺省从目录取，overrides 覆盖）。

    允许覆盖：``threshold/current/how_to_satisfy/retry_hint/severity/message/retryable``。
    """
    data = defaults(rule_id)
    problem = GateProblem(rule_id=rule_id, **{**data, **overrides})
    return problem


def validate_problem(problem: Any) -> list[str]:
    """校验一条 blocked 条目：五字段可序列化、rule_id 已登记、三条文案非空。"""
    problems: list[str] = []
    if not isinstance(problem, GateProblem):
        return ["blocked 条目必须是 contracts.GateProblem，实际 %s"
                % type(problem).__name__]
    payload = problem.to_dict()
    if tuple(payload) != GATE_PROBLEM_FIELDS:
        problems.append("对外字段顺序必须 %r：%r" % (GATE_PROBLEM_FIELDS, tuple(payload)))
    if not known(problem.rule_id):
        problems.append("rule_id 未登记：%r" % (problem.rule_id,))
    for name in ("threshold", "how_to_satisfy", "retry_hint"):
        if not str(getattr(problem, name)).strip():
            problems.append("%s.%s 不能为空（空话阻塞等于没写）" % (problem.rule_id, name))
    return problems
