# -*- coding: utf-8 -*-
"""调度器：`_PLAN_STEPS` 顺序短路（原守卫链顺序 = 行为契约）。

P3.2b（2026-12-06，P3.2-WIP 轨）：从 `engine/nextstep.py` **机械搬出**，只搬不改。
"""
from __future__ import annotations


from plan.blocked import (attach as _attach_blocked)
from plan.common import (MAX_LISTED)
from plan.context import (_PlanCtx,
    _prepare_budget,
    _prepare_candidates,
    _prepare_champion,
    _prepare_closing)
from plan.plans import (plan_ab_test,
    plan_fix,
    plan_implement)
from plan.plans import (plan_ablate,
    plan_claim,
    plan_deliver,
    plan_isa,
    plan_paired,
    plan_promote,
    plan_sediment)
from plan.plans import (plan_analyze,
    plan_card,
    plan_direction,
    plan_stop)




# ══════════════════════════════════════════════════════════════════════════
# 调度器：顺序 = 原 `_plan_next_impl` 守卫链的顺序（行为契约）。
# 每项 `(判定函数, phase)`；phase=None 表示「只计算、不判定」的预处理阶段。
# ══════════════════════════════════════════════════════════════════════════

_PLAN_STEPS = (
    (plan_stop, "floor"),                 # ⓪ 地板：贴地板收工
    (plan_card, "main"),                  # ① card
    (plan_analyze, "main"),               # ② analyze
    (_prepare_candidates, None),          # 原 L3406-3436：已封方向/硬前提/已完成变体
    (_prepare_budget, None),              # 原 L3440-3487：预算字段
    (plan_deliver, "budget"),             # 收尾链 A：预算告急 → 先交付
    (plan_sediment, "budget"),            # 收尾链 A：预算告急 → 沉淀
    (plan_stop, "budget"),                # 收尾链 A：预算告急 → 收工
    (plan_direction, "main"),             # ③b direction
    (plan_fix, "premise"),                # ③c-1 premise：可修 → fix
    (plan_stop, "premise"),               # ③c-1 premise：撞硬结论 → stop
    (plan_fix, "preflight"),              # ③c preflight → fix
    (plan_deliver, "ceiling"),            # ③c-2 物理触顶 → 交付
    (plan_sediment, "ceiling"),           # ③c-2 物理触顶 → 沉淀
    (plan_stop, "ceiling"),               # ③c-2 物理触顶 → 收工
    (plan_implement, "escalation"),       # ③d 强制晋升（换语言）
    (plan_implement, "hip"),              # ⑤' 强制 HIP
    (plan_implement, "main"),             # ④ implement
    (plan_ab_test, "main"),               # ⑤ ab_test
    (plan_implement, "route"),            # ④' 路由层断粮
    (_prepare_champion, None),            # ⑥-⑫ 冠军链头部变量
    (plan_deliver, "champion_e2e"),       # ⑤'' PENDING_E2E → 交付命令转正
    (plan_fix, "champion_e2e"),           # ⑤'' 未声明 e2e → fix
    (plan_implement, "champion_runnable"),  # ⑥ 冠军不可运行 → implement
    (plan_implement, "champion_ablate"),  # ⑥ ablate all_missing → 先造消融件
    (plan_ablate, "champion"),            # ⑥ ablate
    (plan_isa, "champion"),               # ⑥ isa
    (plan_paired, "champion"),            # ⑦ paired
    (plan_claim, "champion"),             # ⑧ claim
    (plan_promote, "champion"),           # ⑨ promote
    (plan_deliver, "champion"),           # ⑩ deliver
    (plan_sediment, "champion"),          # ⑪ sediment
    (plan_analyze, "chain_done"),         # ⑫ 链齐：分析过期 → analyze
    (plan_implement, "chain_done"),       # ⑫ 链齐：性能目标未达标 → implement
    (plan_stop, "chain_done"),            # ⑫ 链齐 → stop
    (plan_paired, "noise"),               # 无冠军分支：噪声 → paired
    (plan_claim, "noise"),                # 无冠军分支：claim
    (plan_stop, "premise_second"),        # 第二个合法 stop 理由
    (_prepare_closing, None),             # 收尾三分支字段
    (plan_deliver, "closing"),            # 收尾：补交付
    (plan_sediment, "closing"),           # 收尾：沉淀
    (plan_implement, "closing"),          # 收尾：性能目标未达标
    (plan_stop, "closing"),               # 收尾：stop
    (plan_direction, "fallback"),         # ⑫ 回到方向
)
def _plan_next_impl(card_dir, limit: int = MAX_LISTED, *, gates=None,
                    hooks=None) -> dict:
    """算出下一步（12 类 task_type 判定器，ARCH-COORDINATOR §3）。

    返回顶层字段（**老字段 `action`/`why`/`cmd` 全部保留**）：
        task_type   12 类规范名：card / analyze / direction / implement / ab_test /
                    ablate / isa / paired / claim / promote / deliver / sediment
                    （另有 stop / fix 两个异常分支）
        action      老字段：task_type 的兼容别名（ab_test→run、direction→explore、
                    deliver→report；其余同名），老调用方不用改
        why         为什么是这一步（一句话，含判据）
        cmd         可直接复制执行的命令
        upstream    该任务**消费**的产物（`<卡>/xxx` 口径）
        downstream  该任务**产出**的产物
        blocked_by  非空 = 该任务不可达（上游缺失/无效）；此时 cmd 是补上游的操作
        detail      老字段：附加信息（tag / variant / problems / also / ...）
        n_records / n_claimable / n_pending / n_proposed / n_refuted  老计数

    判据全部是产物存在性（roofline 的 layer / candidates 的状态 / runs/loop 的
    记录与 decision / claim 字段 / bench_std.json / knowledge），见各分支注释。

    `gates`：{(判定函数, phase): gate(ctx) -> bool}，False 表示跳过该步；
    `hooks`：传给 `_PlanCtx` 的注入函数（preflight / _real_hip_candidates）。
    """
    ctx = _PlanCtx(card_dir, limit, hooks=hooks)
    for _fn, _phase in _PLAN_STEPS:
        if gates is not None:
            _gate = gates.get((_fn, _phase))
            if _gate is not None and not _gate(ctx):
                continue
        _plan = _fn(ctx) if _phase is None else _fn(ctx, _phase)
        if _plan is not None:
            # P4-C：所有出口统一挂 `blocked`（五字段可解释阻塞）。
            # 放在**唯一出口**而不是各判定器里 —— 漏一个判定器就少一类阻塞，
            # 而真臂只会看到「引擎什么都没说」。
            # FIX16：语言门的 `how_to_satisfy` 要按**卡状态**给可执行出路
            # （三段/诊断/重开），所以把卡路径显式传下去 —— plan["card"] 是
            # 卡**名**（cid），不是路径。
            return _attach_blocked(_plan, card=card_dir)
    raise AssertionError("_plan_next_impl: 守卫链没有出口（不应到达）")  # pragma: no cover

