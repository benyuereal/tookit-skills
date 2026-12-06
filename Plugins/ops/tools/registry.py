# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass, field

STAGES = ("intake", "profile", "route", "select", "plan", "implement",
          "verify", "sediment")

TASK_STAGE = {
    "card": "intake",
    "analyze": "profile",
    "direction": "route",
    "implement": "implement",
    "ab_test": "verify",
    "ablate": "implement",
    "isa": "implement",
    "paired": "verify",
    "claim": "sediment",
    "promote": "sediment",
    "deliver": "sediment",
    "sediment": "sediment",
    "intake": "intake",
    "profile": "profile",
    "route": "route",
    "select": "select",
    "plan": "plan",
    "verify": "verify",
}

TASK_TOOL_OVERRIDES = {
    "ablate": (
        ("ablate", "消融：回答「哪个改动真有效」"),
        ("att_trace", "指令级 trace（= SQTT 等价物）"),
    ),
    "isa": (
        ("isa_probe", "反汇编验证"),
    ),
    "claim": (
        ("check_closed_loop", "闭环检查：结论有没有证据链"),
        ("check_diagnosis", "诊断完整性"),
    ),
    "paired": (
        ("compare_bench", "多变体对比"),
    ),
}

TASK_HINT_MAX = 2

ARTIFACT_KINDS = ("pmc", "trace", "isa", "att", "stack", "plan", "design",
                  "bench", "ablation", "diagnosis", "closed_loop", "calib",
                  "sediment", "status", "none")

FRESHNESS = ("source_sha", "ttl_24h", "none")

COSTS = ("cheap", "mid", "expensive")

TOOLBOX_STAGES = ("no_candidate", "has_candidate", "has_champion")

TOOLBOX_STAGE_ORDER = {
    "no_candidate": (
        "distill_knowledge",   # 0 条记录时先看历史，别把「本轮没账本」当「没历史」
        "card_doctor",         # 先确认这张卡的数字可复核
        "explore",             # 队列空 → 出题
        "design_space",        # 有方向 → 先给 tile/配置先验
        "check_means",         # 写候选前把算理算清
    ),
    "has_candidate": (
        "check_means",         # 这条候选要跑，先把成本账写清
        "check_expect",        # expect 必须是数值，否则无法校准/证伪
        "isa_probe",           # 实现前先看它会编成什么
        "kernel_trace",        # 跑一次真 dispatch：grid/耗时/占用（归因第一步）
        "pmc_counters",        # 要写 pmc.txt 但不知道这卡有哪些计数器
        "pmc_collect",         # 门要 PMC 证据：真采一次，落 runs/pmc/<ts>.json
        "measure_mode",        # 跑之前确认测量口径可 claim
        "method_options",      # 有候选但不确定方向 → 按瓶颈轴复核该试哪些方法
        "kernel_stack",        # 想知道「谁调它」→ 调用链
    ),
    "has_champion": (
        "ablate",              # 收益来自哪一步（消融归因）
        "att_trace",           # 冠军的指令级 trace（= SQTT 等价物）
        "pmc_counters",        # 归因要用计数器：先确认这卡到底有哪几列
        "pmc_collect",         # 归因要真数据：采一份 runs/pmc/<ts>.json
        "check_diagnosis",     # 诊断四字段：假设 → 判定
        "check_closed_loop",   # 闭环四查：产出被下一环消费了吗
        "compare_bench",       # 两份测量是否可比（五元组）
        "measure_mode",        # claim 之前再确认一次口径
        "kernel_trace",        # 冠军也要能出 dispatch 级耗时表
    ),
}

BRIEF_READINGS = (
    ("pmc_counters", "PMC 读数"),
    ("pmc_counters", "PMC 对照"),
    ("isa_probe", "ISA 直方图"),
    ("kernel_trace", "kernel_trace 读数"),
    ("derive_hip_plan", "推导区间"),
)

@dataclass(frozen=True)
class ToolSpec:

    id: str                       # 引擎内唯一 id（= `loop.py toolbox --show <id>`）
    mcp_name: str | None          # MCP 注册名（None = 纯脚本工具）
    stages: tuple                 # 归属流水线阶段（STAGES 子集；meta 为空）
    collects: str                 # 产物种类（ARTIFACT_KINDS）
    freshness: str                # FRESHNESS
    cost: str                     # COSTS
    prompt: str                   # 一句话用途（生成提示用）
    owner_gate: str               # 消费该产物的 gate 名（"" = 无门）

    what: str = ""
    mcp_aliases: tuple = ()       # 兼容旧 MCP 名（只增不改；见 docstring 规则 1）
    owners: tuple = ()            # mcp_tool_owners 的归属标签（gate:/brief:/status:/manual:）
    when: str = ""                # agent 第一人称场景（toolbox 的 when 列）
    path: str | None = None       # 脚本在仓库内的相对路径（脚本工具必填）
    cmd: str = ""                 # 字面量命令模板（{card} 会被换绝对路径）
    template: str | None = None   # playbook 模板名（instrument/prompts/commands.yaml）
    tool: str | None = None       # 底层 profiler / 工具名
    maps_to: str | None = None    # 映射到的外部工具名（XProf/SQTT 之类）
    known_issue: str | None = None
    engine: str | None = None     # 同一能力的 engine 层文件（可选）
    card_path: str | None = None  # 卡内脚本相对路径（per-card 工具，如 derive_hip_plan）
    meta: bool = False            # True = 不是性能工具（toolbox_list / engine_status）
    #: True = 该 kind 的**真生产者**（产物由它落盘）。同一 kind 允许多条工具
    #: （pmc_counters 只列清单、pmc_collect 真采集），`artifact_tool()` 取 primary。
    collects_primary: bool = False

    @property
    def toolbox_stages(self) -> tuple:
        return tuple(st for st in TOOLBOX_STAGES
                     if self.id in TOOLBOX_STAGE_ORDER.get(st, ()))

    def path_or_card(self) -> str:
        if self.path:
            return self.path
        if self.card_path:
            return "{card}/" + self.card_path
        return "(engine 内建)"

    def to_toolbox(self) -> dict:
        return {
            "id": self.id,
            "path": self.path or "",
            "what": self.what or self.prompt,
            "when": self.when,
            "cmd": self.cmd,
            "stages": self.toolbox_stages,
            "pipeline_stages": self.stages,
            "template": self.template,
            "tool": self.tool,
            "maps_to": self.maps_to,
            "known_issue": self.known_issue,
            "engine": self.engine,
            "extra_path": self.path_or_card() if not self.path else "",
            "meta": self.meta,
            "card_scoped": bool(self.card_path),
        }

SPECS = (
    ToolSpec(
        id="distill_knowledge",
        what='从账本蒸馏历史最好成绩',
        mcp_name="distill_knowledge",
        stages=("sediment",),
        collects="sediment", freshness="none", cost="cheap",
        prompt="从账本蒸馏历史最好成绩（负知识：什么试过不行）",
        owner_gate="",
        owners=("manual:查沉淀入口",),
        when="我要判断这张卡有没有历史成绩，但 status 说「共记录 0 条」",
        path="scripts/tools/distill_knowledge.py",
        cmd="python3 -I scripts/tools/distill_knowledge.py --card {card} --dry-run",
    ),
    ToolSpec(
        id="card_doctor",
        what='体检：这张卡能否产出可信数字',
        mcp_name="card_doctor",
        stages=("intake",),
        collects="none", freshness="none", cost="cheap",
        prompt="体检：这张卡能否产出可信数字",
        owner_gate="",
        owners=("manual:查卡体检入口",),
        when="我刚接手一张卡，但还没确认它产出的数可不可复核",
        path="scripts/tools/card_doctor.py",
        cmd="python3 -I scripts/tools/card_doctor.py --card {card}",
    ),
    ToolSpec(
        id="explore",
        what='队列空时从通用信号出题',
        mcp_name="explore",
        mcp_aliases=("explore_surfaces",),   # 旧名：surfaces 已是本工具的子命令
        stages=("route",),
        collects="none", freshness="none", cost="cheap",
        prompt="队列空时从通用信号出题 / 列 11 条预枚举攻击面（子命令：surfaces）",
        owner_gate="",
        owners=("status:方向枚举", "manual:列候选方向",
                "manual:找还没试过的方向"),
        when="候选队列空了，我不知道下一步该改什么",
        path="scripts/tools/explore.py",
        cmd="python3 -I scripts/tools/explore.py --card {card}",
    ),
    ToolSpec(
        id="design_space",
        what='枚举 tile 配置并预测哪个好',
        mcp_name="design_space",
        stages=("route", "select"),
        collects="design", freshness="none", cost="cheap",
        prompt="枚举 tile 配置并预测哪个好（设计空间）",
        owner_gate="",
        owners=("manual:查设计空间",),
        when="我想改 tile/配置，但还没先验知道哪个可能更好",
        path="scripts/tools/design_space.py",
        cmd="python3 -I scripts/tools/design_space.py --m 8192 --n 8192 --k 8192 --top 5",
    ),
    ToolSpec(
        id="method_options",
        what='按瓶颈轴从 31 个方法里挑候选（带触发指标 + 耦合约束 + 已知死路过滤）',
        mcp_name="method_options",
        stages=("route",),
        collects="none", freshness="none", cost="cheap",
        prompt="按瓶颈轴从方法库里挑候选（含已判死的方法及原因）",
        owner_gate="",
        owners=("manual:查可用方法",),
        when="我知道卡在 compute/memory/latency 哪一轴，但不知道该试什么方法",
        path="scripts/tools/method_options.py",
        cmd="python3 -I scripts/tools/method_options.py --roofline {card}/roofline.json",
    ),
    ToolSpec(
        id="check_means",
        what='手工候选先写清算理再开跑',
        mcp_name="check_means",
        stages=("verify",),
        collects="none", freshness="none", cost="cheap",
        prompt="手工候选先写清算理再开跑（means 是否可证伪）",
        owner_gate="",
        owners=("manual:查口径",),
        when="我想加一个新候选，但还没算过它划不划算、卡在哪",
        path="scripts/tools/check_means.py",
        cmd="python3 -I scripts/tools/check_means.py {card}",
    ),
    ToolSpec(
        id="check_expect",
        what='候选的 expect 必须是数值',
        mcp_name="check_expect",
        stages=("intake", "verify"),
        collects="none", freshness="none", cost="cheap",
        prompt="候选的 expect / isa_expect 必须是可机器校验的数值/断言",
        owner_gate="",
        owners=("manual:声明预期前自检", "status:isa_expect 对账"),
        when="我要跑一个候选，但还没确认它的 expect 能被机器校验",
        path="scripts/tools/check_expect.py",
        cmd="python3 -I scripts/tools/check_expect.py --skill {card}",
    ),
    ToolSpec(
        id="isa_probe",
        what='反汇编：看 kernel 编成了什么',
        mcp_name="isa_probe",
        stages=("profile", "implement"),
        collects="isa", freshness="source_sha", cost="mid",
        prompt="反汇编：看 kernel 编成了什么（落 runs/isa/<kernel>.ISA 指纹 sidecar）",
        owner_gate="perf_evidence",
        owners=("gate:perf_evidence", "brief:digest.isa"),
        when="我要写这个候选的实现，但还没看它最终会编成哪些指令",
        path="scripts/tools/isa_probe.py",
        cmd="python3 -I scripts/tools/isa_probe.py /opt/dtk/lib/hipblaslt/library/extop_gfx928.co",
    ),
    ToolSpec(
        id="measure_mode",
        what='测量模式真源：结论可否 claim',
        mcp_name="measure_mode_help",     # 兼容旧 MCP 名（harness CLAUDE.md 写死）
        stages=("intake", "select", "verify"),
        collects="calib", freshness="none", cost="cheap",
        prompt="测量模式真源：event_batched vs event_isolated，结论可否 claim",
        owner_gate="",
        owners=("manual:查计时口径",),
        when="我要 claim 一个结论，但还没确认两边 measure_mode 可比",
        path="scripts/tools/measure_mode.py",
        cmd="python3 -I scripts/tools/measure_mode.py",
    ),
    ToolSpec(
        id="ablate",
        what='消融归因：收益来自哪一步',
        mcp_name="ablate_help",           # 兼容旧 MCP 名（harness CLAUDE.md 写死）
        stages=("implement", "verify"),
        collects="ablation", freshness="none", cost="mid",
        prompt="消融归因：收益来自哪一步（缺 spec 时如实报缺）",
        owner_gate="",
        owners=("manual:查消融用法",),
        when="我已经有冠军，但还没弄清收益到底是哪一步带来的",
        path="scripts/tools/ablate.py",
        # COMP-ENGINE（2026-12-06）：engine/ablate.py 已随 dead 模块批 A 删除；
        # 保留 registry 条目与 CLI 形状，去掉 engine 实现路径（toolbox 文件行不再指向空气）。
        cmd="python3 -I scripts/tools/ablate.py --card {card} --spec ...",
    ),
    ToolSpec(
        id="check_diagnosis",
        what='诊断必须带「假设→判定」四字段',
        mcp_name="check_diagnosis",
        stages=("verify",),
        collects="diagnosis", freshness="none", cost="cheap",
        prompt="诊断必须带「假设→判定」四字段",
        owner_gate="",
        owners=("manual:查诊断入口",),
        when="我要下结论/记诊断，但还没写清什么实测能推翻它",
        path="scripts/tools/check_diagnosis.py",
        cmd="python3 -I scripts/tools/check_diagnosis.py",
    ),
    ToolSpec(
        id="check_closed_loop",
        what='闭环四查：产出被下一环消费',
        mcp_name="check_closed_loop",
        stages=("verify", "sediment"),
        collects="closed_loop", freshness="none", cost="cheap",
        prompt="闭环四查：产出被下一环消费",
        owner_gate="",
        owners=("manual:查闭环检查入口",),
        when="我要说这一轮闭环成立，但还没查产出有没有被下一环消费",
        path="scripts/tools/check_closed_loop.py",
        cmd="python3 -I scripts/tools/check_closed_loop.py --records {card}/runs/loop",
    ),
    ToolSpec(
        id="compare_bench",
        what='两份 bench_std 是否可比',
        mcp_name="compare_bench",
        stages=("verify",),
        collects="bench", freshness="none", cost="cheap",
        prompt="两份 bench_std 是否可比（五元组）",
        owner_gate="",
        owners=("manual:查对比入口",),
        when="我要比较两份测量，但还没确认它们是不是同一件事",
        path="scripts/tools/compare_bench.py",
        cmd="python3 -I scripts/tools/compare_bench.py A.json B.json",
    ),
    ToolSpec(
        id="kernel_trace",
        what='每次 launch 的 grid/耗时/占用',
        mcp_name="kernel_trace",
        stages=("profile", "verify"),
        collects="trace", freshness="source_sha", cost="expensive",
        prompt="每次 launch 的 grid/耗时/占用（rocprofv2 --kernel-trace）",
        owner_gate="perf_evidence",
        owners=("gate:perf_evidence", "brief:digest.trace"),
        when="候选跑出来了，但我说不清时间花在哪个 kernel、每次 launch 多大",
        path="scripts/tools/rocprof_trace.py",
        cmd=("python3 -I scripts/tools/rocprof_trace.py --mode kernel-trace "
             "--out /tmp/kernel-trace -- python3 -I scripts/pmc_kernel_driver.py "
             "--card {card} --iters 1 --warmup 1"),
        template="kernel_trace",
        tool="rocprofv2 --kernel-trace",
    ),
    ToolSpec(
        id="att_trace",
        what='指令级 trace（= SQTT 等价物）',
        mcp_name="att_trace",
        stages=("profile",),
        collects="att", freshness="source_sha", cost="expensive",
        prompt="指令级 trace（= SQTT 等价物；本机只有采集原件，后处理缺依赖）",
        owner_gate="",
        owners=("manual:归因消融（指令级时间线）",),
        when="我要看冠军 kernel 的真实执行流与 stall，但静态 ISA 计数说明不了动态权重",
        path="scripts/tools/rocprof_trace.py",
        cmd=("python3 -I scripts/tools/rocprof_trace.py --mode att "
             "--out /tmp/att-trace -- python3 -I scripts/pmc_kernel_driver.py "
             "--card {card} --iters 1 --warmup 1"),
        template="att_trace",
        tool="rocprofv2 --plugin att",
        maps_to="SQTT",
        known_issue=("采集出 .att 原件可核验；逐指令 CSV 需 att.py 后处理，"
                     "而它缺**两个**依赖：python 的 matplotlib + "
                     "librocprofv2_att.so（/opt/dtk/rocprofiler/lib/hsa-amd-aqlprofile/"
                     "librocprofv2_att.so，本机不存在）⇒ 分析阶段 skip。"
                     "两个都补上后把 --mode off 改 file 即可。"),
    ),
    ToolSpec(
        id="kernel_stack",
        what='kernel 调用链：谁调它',
        mcp_name="kernel_stack",
        stages=("profile",),
        collects="stack", freshness="source_sha", cost="mid",
        prompt="kernel 调用链：谁调它（hipprof --kernel-stack）",
        owner_gate="",
        owners=("manual:栈/占用排查",),
        when="我要改这个 kernel，但还没确认它是从哪条 Python/HIP 路径调起来的",
        path="scripts/tools/rocprof_trace.py",
        cmd=("python3 -I scripts/tools/rocprof_trace.py --mode kernel-stack "
             "--out /tmp/kernel-stack -- python3 -I scripts/pmc_kernel_driver.py "
             "--card {card} --iters 1 --warmup 1"),
        template="kernel_stack",
        tool="hipprof --kernel-stack",
    ),
    ToolSpec(
        id="pmc_counters",
        what='本卡可用 PMC 计数器清单',
        mcp_name="pmc_counters",
        stages=("profile", "verify"),
        collects="pmc", freshness="source_sha", cost="mid",
        prompt="本卡可用 PMC 计数器清单（rocprofiler XML）",
        owner_gate="perf_evidence",
        owners=("gate:perf_evidence", "brief:digest.pmc", "brief:digest.pmc_list"),
        # FIX17：**只列清单、不落盘**。它 collect="pmc" 是为了让 brief/gate 能按
        # kind 反查到「计数器有哪些列」这个读数；但真证据生产者是 pmc_collect
        # （collects_primary=True）。这条区别就是 attempt-69 死锁的根源。
        collects_primary=False,
        when="我要写 pmc.txt 采计数器，但不知道这卡到底有哪些列名",
        path="scripts/tools/pmc_counters.py",
        cmd="python3 -I scripts/tools/pmc_counters.py --list --filter SQ",
        template="pmc_counters",
        tool="rocprofiler XML（gfx_metrics.xml / metrics.xml）",
    ),
    ToolSpec(
        id="pmc_collect",
        what='真跑 PMC 采集并落盘证据（runs/pmc/<ts>.json）',
        mcp_name="pmc_collect",
        stages=("profile", "verify"),
        collects="pmc", freshness="source_sha", cost="expensive",
        prompt=("真跑一次 PMC 采集并落盘 `runs/pmc/<ts>.json`"
                "（geometry / metrics / profiled_source_sha256）"),
        owner_gate="perf_evidence",
        owners=("gate:perf_evidence", "brief:digest.pmc"),
        collects_primary=True,        # runs/pmc/*.json 的唯一真生产者（FIX17）
        when=("门要 PMC 证据，但我手里只有计数器清单（pmc_counters 只列列名、不落盘）"
              "—— 必须先真采一次"),
        path="scripts/pmc_tools.py",
        # `--device {device}` 里的 {device} 由调用方换成设备号（MCP 的 pmc_collect
        # 默认空 = 不传）。**这一条是 PMC 证据的唯一生产者**：pmc_counters 只列清单。
        cmd=("python3 -I scripts/pmc_tools.py collect --card {card} "
             "--device {device} --iters 8"),
        tool="hipprof --pmc（rocprof 降级）",
    ),
    ToolSpec(
        id="toolbox_list",
        mcp_name="toolbox_list",
        stages=(),
        collects="none", freshness="none", cost="cheap",
        prompt="列出全部工具与用法（不确定有什么工具时先看它）",
        owner_gate="",
        owners=("brief:工具清单", "manual:自查有哪些工具"),
        when="我不知道这轮能用哪些工具",
        cmd="python3 -I Plugins/ops/engine/loop.py toolbox --all",
        meta=True,
    ),
    ToolSpec(
        id="engine_status",
        mcp_name="engine_status",
        stages=(),
        collects="status", freshness="none", cost="cheap",
        prompt="引擎当前状态（进度 / 最优 / 待做 / 可用工具；比 status 更结构化）",
        owner_gate="",
        owners=("status:引擎自检",),
        when="我想先确认引擎自己看到的状态对不对",
        cmd="python3 -I Plugins/ops/engine/loop.py -C {card} status --json",
        meta=True,
    ),
    ToolSpec(
        id="derive_hip_plan",
        mcp_name=None,                    # 卡内脚本，没有 MCP（设计 §7.2 S3 明确）
        stages=("select", "plan"),
        collects="plan", freshness="none", cost="mid",
        prompt="从 roofline 推 HIP kernel 参数（tile/residency），产出 runs/hip-plan/",
        owner_gate="",
        owners=("manual:推 HIP 参数计划", "brief:digest.plan"),
        when="我要手写 HIP，但还没把参数算成可验收预算",
        card_path="kernels/derive_hip_plan.py",
        cmd="python3 -I {card}/kernels/derive_hip_plan.py --card {card}",
    ),
)

BY_ID = {s.id: s for s in SPECS}

BY_MCP = {s.mcp_name: s for s in SPECS if s.mcp_name}
BY_MCP.update({a: s for s in SPECS for a in s.mcp_aliases})

def ids() -> tuple:
    return tuple(s.id for s in SPECS)

def by_id(tool_id) -> ToolSpec | None:
    return BY_ID.get(str(tool_id or "").strip())

def by_mcp_name(name) -> ToolSpec | None:
    return BY_MCP.get(str(name or "").strip())

def mcp_names() -> tuple:
    out = []
    for s in SPECS:
        if s.mcp_name:
            out.append(s.mcp_name)
        out.extend(s.mcp_aliases)
    return tuple(out)

def stage_tools(stage: str) -> tuple:
    st = str(stage or "").strip()
    return tuple(s.id for s in SPECS if st in s.stages)

def tools_for_stage(stage: str) -> tuple:
    return tuple(s for s in SPECS if str(stage or "") in s.stages)

def task_stage(task_type) -> str | None:
    return TASK_STAGE.get(str(task_type or "").strip())

def task_tools(task_type):
    tt = str(task_type or "").strip()
    if not tt:
        return None
    forced = TASK_TOOL_OVERRIDES.get(tt)
    if forced:
        out = []
        for tid, why in forced:
            spec = by_id(tid)
            if spec is not None:
                out.append((spec.id, why))
        return out or None
    st = task_stage(tt)
    if not st:
        return None
    out = [(spec.id, spec.what or spec.prompt) for spec in tools_for_stage(st)]
    return out[:TASK_HINT_MAX] or None

def toolbox_stage_ids(stage: str) -> tuple:
    return tuple(TOOLBOX_STAGE_ORDER.get(str(stage or ""), ()))

def tools_collecting(kind: str) -> tuple:
    k = str(kind or "").strip()
    return tuple(s.id for s in SPECS if s.collects == k)

def artifact_tool(kind: str) -> ToolSpec | None:
    """该 artifact 的**真生产者**（优先 `collects_primary`）。

    FIX17 修复点：`pmc` 有两条工具 —— `pmc_counters`（只列清单、不落盘）与
    `pmc_collect`（真采集、落 `runs/pmc/<ts>.json`）。旧实现按 SPECS 顺序取第一条，
    于是「PMC 证据由谁产」的答案永远是 pmc_counters，agent 照着调就永远产不出证据
    （`gate.perf_evidence.pmc` 死锁）。primary 标记把这条区别写进单一真源。
    """
    k = str(kind or "").strip()
    cands = [s for s in SPECS if s.collects == k]
    primary = [s for s in cands if s.collects_primary]
    if primary:
        return primary[0]
    gated = [s for s in cands if s.owner_gate]
    cands = gated or cands
    return cands[0] if cands else None

def gate_artifacts() -> dict:
    out: dict[str, tuple] = {}
    for s in SPECS:
        if not s.owner_gate:
            continue
        out.setdefault(s.owner_gate, ())
        if s.collects not in out[s.owner_gate]:
            out[s.owner_gate] = out[s.owner_gate] + (s.collects,)
    order = ("pmc", "isa", "trace")
    for g, kinds in out.items():
        out[g] = tuple(k for k in order if k in kinds) + tuple(
            k for k in kinds if k not in order)
    return out

def evidence_tools() -> tuple:
    return tuple(s.id for s in SPECS if s.owner_gate == "perf_evidence")

def brief_readings() -> tuple:
    return BRIEF_READINGS

def brief_tools() -> tuple:
    out = []
    for tid, _label in BRIEF_READINGS:
        if tid not in out:
            out.append(tid)
    return tuple(out)

def meta_ids() -> tuple:
    return tuple(s.id for s in SPECS if s.meta)

def toolbox_tools() -> list:
    return [s.to_toolbox() for s in SPECS]

def summary() -> str:
    return ("工具 %d 个（MCP 注册名 %d 个：%d primary + %d 兼容 alias；"
            "meta %d 个不参与 stage 强制）"
            % (len(SPECS), len(mcp_names()),
               len([s for s in SPECS if s.mcp_name]),
               len(mcp_names()) - len([s for s in SPECS if s.mcp_name]),
               len(meta_ids())))

def validate() -> bool:
    ids_seen, mcp_seen = set(), set()

    def _need(cond, msg):
        if not cond:
            raise AssertionError(msg)

    _need(len(SPECS) == 21, "ToolSpec 必须 21 条，当前 %d" % len(SPECS))
    for s in SPECS:
        _need(bool(s.id), "缺 id")
        _need(s.id not in ids_seen, "id 重复：%s" % s.id)
        ids_seen.add(s.id)
        _need(isinstance(s.stages, tuple), "%s: stages 必须是 tuple" % s.id)
        _need(set(s.stages) <= set(STAGES),
              "%s: stages 有未知 stage %s" % (s.id, set(s.stages) - set(STAGES)))
        _need(s.collects in ARTIFACT_KINDS,
              "%s: collects=%r 不在 %s" % (s.id, s.collects, ARTIFACT_KINDS))
        _need(s.freshness in FRESHNESS, "%s: freshness=%r" % (s.id, s.freshness))
        _need(s.cost in COSTS, "%s: cost=%r 不在 %s" % (s.id, s.cost, COSTS))
        _need(bool(s.prompt), "%s: 缺 prompt" % s.id)
        _need(isinstance(s.owner_gate, str), "%s: owner_gate 必须是 str" % s.id)
        _need(bool(s.path or s.card_path or s.meta),
              "%s: 脚本工具必须声明 path（或 meta=True）" % s.id)
        _need(bool(s.cmd), "%s: 缺 cmd（toolbox --show 要给可执行命令）" % s.id)
        for name in ((s.mcp_name,) if s.mcp_name else ()) + tuple(s.mcp_aliases):
            _need(name not in mcp_seen, "MCP 名重复：%s" % name)
            mcp_seen.add(name)
    for legacy in ("measure_mode_help", "ablate_help", "explore_surfaces"):
        _need(legacy not in ids_seen, "归并规则失效：%s 又成了独立 id" % legacy)
        _need(by_mcp_name(legacy) is not None, "兼容 MCP 名丢了：%s" % legacy)
    _need(by_mcp_name("measure_mode_help").id == "measure_mode", "help 归并错")
    _need(by_mcp_name("ablate_help").id == "ablate", "help 归并错")
    _need(by_mcp_name("explore_surfaces").id == "explore", "surfaces 归并错")
    for mid in meta_ids():
        _need(by_id(mid).stages == (), "%s: meta 工具不该有 stages" % mid)
        _need(all(mid not in v for v in TOOLBOX_STAGE_ORDER.values()),
              "%s: meta 工具不该进 toolbox stage" % mid)
    for stage, seq in TOOLBOX_STAGE_ORDER.items():
        _need(stage in TOOLBOX_STAGES, "未知 toolbox stage：%s" % stage)
        _need(len(seq) == len(set(seq)), "TOOLBOX_STAGE_ORDER[%s] 有重复 id" % stage)
        for tid in seq:
            _need(tid in ids_seen, "%s 引用了不存在的工具 %r" % (stage, tid))
            _need(by_id(tid).toolbox_stages, "%s: %r 没有派生 stage" % (stage, tid))
        for s in SPECS:
            if s.toolbox_stages and stage in s.toolbox_stages:
                _need(s.id in seq, "%s 漏了 %s" % (stage, s.id))
    for tt in ("analyze", "direction", "implement", "ab_test", "ablate",
               "isa", "claim"):
        _need(task_tools(tt) is not None, "nextstep 提示丢了：%s" % tt)
    for st in ("profile", "route", "implement", "verify", "sediment"):
        _need(task_tools(st) is not None, "stage 别名渲染不了：%s" % st)
    _need(set(evidence_tools()) == {"pmc_collect", "pmc_counters", "isa_probe",
                                    "kernel_trace"},
          "证据门工具集合漂了：%s" % (evidence_tools(),))
    # FIX17：`runs/pmc/*.json` 的唯一真生产者是 pmc_collect；pmc_counters 只列
    # 计数器清单（不落盘），不许再被当成 PMC 证据生产者（那是 attempt-69 死锁的根源）。
    _need(artifact_tool("pmc") is not None and artifact_tool("pmc").id == "pmc_collect",
          "PMC 证据生产者漂了：%s（必须是 pmc_collect）"
          % (getattr(artifact_tool("pmc"), "id", None),))
    _need(by_id("pmc_counters").collects_primary is False,
          "pmc_counters 不许声明为真生产者（它只列清单、不落盘）")
    _need(by_id("pmc_collect").cost == "expensive" and by_id("pmc_collect").path,
          "pmc_collect 必须是 expensive 脚本工具且声明 path")
    _need(gate_artifacts().get("perf_evidence") == ("pmc", "isa", "trace"),
          "证据门 artifact 集合漂了：%s" % (gate_artifacts().get("perf_evidence"),))
    for tid, _label in BRIEF_READINGS:
        _need(tid in ids_seen, "brief 读数引用了不存在的工具：%s" % tid)
    return True

def _main(argv=None) -> int:
    import json
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--json" in argv:
        print(json.dumps([{
            "id": s.id, "mcp_name": s.mcp_name, "mcp_aliases": list(s.mcp_aliases),
            "stages": list(s.stages), "collects": s.collects,
            "freshness": s.freshness, "cost": s.cost,
            "owner_gate": s.owner_gate, "prompt": s.prompt,
        } for s in SPECS], ensure_ascii=False, indent=2))
        return 0
    if "--check" in argv or not argv:
        try:
            validate()
        except AssertionError as e:
            print("registry: %s" % e, file=sys.stderr)
            return 1
        print("[ok] ToolSpec %d 条 / MCP 名 %d 个：%s"
              % (len(SPECS), len(mcp_names()), summary()))
        return 0
    print("用法: python3 -I registry.py [--check|--json]", file=sys.stderr)
    return 2

if __name__ == "__main__":
    import sys
    sys.exit(_main())
