# -*- coding: utf-8 -*-
"""ToolRegistry —— 工具**单一注册表**（20 条 ToolSpec，2026-12-06 P0-B）。

设计依据：`docs/design/2026-12-06-pipeline-blackboard-design.md` §7
（"ToolRegistry（单一来源，20 工具归一）"）。

## 为什么有这个文件

2026-12-06 盘点：同一批工具存在**三份互不一致的清单**：

| 来源 | 数量 | 问题 |
|---|---|---|
| `engine/toolbox.py::TOOLS` | 17 | 少了 `toolbox_list` / `engine_status`，且没有 stage 语义 |
| `engine/mcp_tool_owners.py` | 20 | 名字是另一套：`measure_mode_help` / `ablate_help` / `explore_surfaces` |
| `nextstep._TOOLS_OF_TASK` | 6 类 task / 12 条提示 | 手写，与上面两套都对不上 |

后果不是"清单不好看"，而是**工具植入不可靠**：给 agent 的命令、提示里劝它
调的工具、门要求的证据产物，三处可以各说各话（attempt-59 的 MCP 工具使用数
是 0，根因之一就是提示里给的名字在 MCP 服务端根本不存在）。

本文件是**唯一真源**：5 个消费点（MCP 注册 / toolbox 列表 / nextstep 提示 /
brief 读数行 / gate 需要的 artifact 集合）全部从这里派生或对着它校验。
`tests/test_tool_registry.py` 是那条 CI 锁。

## 归并规则（设计 §7.1）

1. 以 MCP 名为主键。`measure_mode_help` → `measure_mode`、`ablate_help` →
   `ablate`：`help` 由 `loop.py toolbox --show <id>` 渲染，**不再单独占 id**。
   MCP 服务端仍注册旧名（`mcp_name` / `mcp_aliases`），因为
   `toolkit-opbench/harness/arms/c.py` 的 CLAUDE.md 表里写死了旧名 ——
   改注册名会静默打断在跑的臂。等 harness 侧同步后再切 canonical。
2. `explore_surfaces` 并入 `explore`：`surfaces` 是 `explore` 的子命令
   （`loop.py enumerate`）；旧 MCP 名保留为 alias。
3. `toolbox_list` / `engine_status` 不是性能工具：归 `meta` 类，
   `stages` 为空 ⇒ 不参与任何 stage 强制，只在状态页/清单里出现。
4. 每条 ToolSpec 只声明**事实**（id / mcp / stage / 产物 / 新鲜度 / 成本 /
   一句话用途 / 消费它的 gate / 展示字段），展示层（toolbox 的 when/what/cmd）
   也从这里取，不许再抄一份。

## Freshness（产物新鲜度判据）

- `source_sha`：产物必须带**被测源码 sha256**（perf_evidence 的过期判据；
  PMC / ISA / trace / ATT 都按这条）
- `ttl_24h`：24h 内有效（本仓库当前没有工具用，占位以统一枚举）
- `none`：不是可复用产物（一次性查询 / 说明）

## 新增工具的正确姿势

1. 在本文件加一条 ToolSpec；
2. 脚本放 `scripts/tools/<id>.py`（或登记 `card_path`），保证
   `python3 -I <脚本> --help` 可跑；
3. 若是 MCP 工具：在 `scripts/mcp_toolbox_server.py` 写 handler + `@_tool()`
   （注册名必须等于本表 `mcp_name` 或 `mcp_aliases`，否则 import 即报错）；
4. 跑 `pytest tests/test_tool_registry.py Plugins/ops/tests/test_mcp_tool_owners.py`。

**不许**在别处再手写工具清单（`mcp_tool_owners.py` 已改成只读兼容 shim）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

# ─────────────────────────────────────────────────────────── 枚举
#: 流水线阶段（设计 §6 的 S0–S6；`select`/`plan` 是 S3 的两半）。
#: 这就是 ToolSpec.stages 的合法取值。
STAGES = ("intake", "profile", "route", "select", "plan", "implement",
          "verify", "sediment")

#: nextstep 的 task_type → 流水线阶段（含历史别名 analyze/direction/ab_test/isa/claim）。
#: 需求原文：「按 stage 别名 analyze/profile/route/implement/verify/sediment 渲染」。
TASK_STAGE = {
    # 历史 task_type（12 类判定器）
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
    # stage 名本身也可直接当 task_type 查（"至少覆盖 analyze/profile/route/
    # implement/verify/sediment 别名"）
    "intake": "intake",
    "profile": "profile",
    "route": "route",
    "select": "select",
    "plan": "plan",
    "verify": "verify",
}

#: 历史 7 类 task_type 的提示**逐字保留**（这些是 agent 读数最多的入口：
#: 「为什么该用它」是每条 task 的实测理由，不是工具通用说明，所以连文案一起钉住）。
#: 新 task_type / stage 别名按 stage 从 registry 取（文案用 ToolSpec.prompt）。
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

#: 每条提示最多露几条（超过 agent 不读；与 toolbox.MAX_TOOLS 同源精神）。
TASK_HINT_MAX = 2

#: 产物种类（collects 的合法取值）。门只认 pmc/isa/trace 三种（perf_evidence）。
ARTIFACT_KINDS = ("pmc", "trace", "isa", "att", "stack", "plan", "design",
                  "bench", "ablation", "diagnosis", "closed_loop", "calib",
                  "sediment", "status", "none")

#: 新鲜度判据（见模块 docstring）。
FRESHNESS = ("source_sha", "ttl_24h", "none")

#: 成本档（agent 预算有限，贵的工具要明说）。
COSTS = ("cheap", "mid", "expensive")

#: toolbox 的三个历史 stage（`loop.py status` 的判定）。
TOOLBOX_STAGES = ("no_candidate", "has_candidate", "has_champion")

#: 每个 toolbox stage 的工具**显示顺序**（=「先用什么 → 再用什么」）。
#: 归并后单一来源：toolbox 的 STAGE_ORDER / 每条工具的 stages 都从这里生成。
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
        "measure_mode",        # 跑之前确认测量口径可 claim
        "method_options",      # 有候选但不确定方向 → 按瓶颈轴复核该试哪些方法
        "kernel_stack",        # 想知道「谁调它」→ 调用链
    ),
    "has_champion": (
        "ablate",              # 收益来自哪一步（消融归因）
        "att_trace",           # 冠军的指令级 trace（= SQTT 等价物）
        "pmc_counters",        # 归因要用计数器：先确认这卡到底有哪几列
        "check_diagnosis",     # 诊断四字段：假设 → 判定
        "check_closed_loop",   # 闭环四查：产出被下一环消费了吗
        "compare_bench",       # 两份测量是否可比（五元组）
        "measure_mode",        # claim 之前再确认一次口径
        "kernel_trace",        # 冠军也要能出 dispatch 级耗时表
    ),
}

#: 在哪条 stage 的 brief 里读哪条产物（brief 的「工具读数行」从这生成）。
#: (tool_id, 人读标签) —— 标签必须与 `scripts/brief.py` 现有渲染逐字一致。
BRIEF_READINGS = (
    ("pmc_counters", "PMC 读数"),
    ("pmc_counters", "PMC 对照"),
    ("isa_probe", "ISA 直方图"),
    ("kernel_trace", "kernel_trace 读数"),
    ("derive_hip_plan", "推导区间"),
)


@dataclass(frozen=True)
class ToolSpec:
    """一条工具的唯一声明（设计 §7.1 要求 8 个字段 + 展示层所需字段）。"""

    # ── 设计要求的 8 个字段 ─────────────────────────────
    id: str                       # 引擎内唯一 id（= `loop.py toolbox --show <id>`）
    mcp_name: str | None          # MCP 注册名（None = 纯脚本工具）
    stages: tuple                 # 归属流水线阶段（STAGES 子集；meta 为空）
    collects: str                 # 产物种类（ARTIFACT_KINDS）
    freshness: str                # FRESHNESS
    cost: str                     # COSTS
    prompt: str                   # 一句话用途（生成提示用）
    owner_gate: str               # 消费该产物的 gate 名（"" = 无门）

    # ── 展示 / 兼容层（toolbox / MCP / mcp_tool_owners shim 用）──
    #: toolbox 的 `what` 列（历史文案，逐字保留 —— 它进 agent 提示词，
    #: 改一个字都等于改 benchmark，`test_prompt_templates` 逐字节守着）。
    #: 为空时退回 `prompt`。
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

    # ── 派生 ──────────────────────────────────────────
    @property
    def toolbox_stages(self) -> tuple:
        """该工具在 toolbox 的三个历史 stage 里出现的位置（从 TOOLBOX_STAGE_ORDER 生成）。"""
        return tuple(st for st in TOOLBOX_STAGES
                     if self.id in TOOLBOX_STAGE_ORDER.get(st, ()))

    def path_or_card(self) -> str:
        """展示用路径：仓库脚本 / 卡内脚本 / （engine 内建）。"""
        if self.path:
            return self.path
        if self.card_path:
            return "{card}/" + self.card_path
        return "(engine 内建)"

    def to_toolbox(self) -> dict:
        """转成 `engine/toolbox.py::TOOLS` 的 dict 形状（历史字段不变）。"""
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


# ─────────────────────────────────────────────────────────── 20 条 ToolSpec
#: **声明顺序** = `loop.py toolbox --all` 的显示顺序（17 条性能工具 → 2 meta → 1 per-card 脚本）。
SPECS = (
    # ────────────────────────────── 知识 / 卡（before / after run）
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
    # ────────────────────────────── 方向（route）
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
    # ────────────────────────────── 算理 / 预期（intake / verify）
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
    # ────────────────────────────── 证据三件套（profile / verify）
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
    # ────────────────────────────── 归因 / 闭环（verify / sediment）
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
    # ────────────────────────────── profiler 深度能力（profile）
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
        when="我要写 pmc.txt 采计数器，但不知道这卡到底有哪些列名",
        path="scripts/tools/pmc_counters.py",
        cmd="python3 -I scripts/tools/pmc_counters.py --list --filter SQ",
        template="pmc_counters",
        tool="rocprofiler XML（gfx_metrics.xml / metrics.xml）",
    ),
    # ────────────────────────────── meta（不参与 stage 强制）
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
    # ────────────────────────────── per-card 脚本工具（select/plan）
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


# ─────────────────────────────────────────────────────────── 查询 API
#: id → ToolSpec（含 meta / per-card）
BY_ID = {s.id: s for s in SPECS}

#: MCP 注册名 → ToolSpec（含 alias；旧名映射到归并后的 canonical spec）
BY_MCP = {s.mcp_name: s for s in SPECS if s.mcp_name}
BY_MCP.update({a: s for s in SPECS for a in s.mcp_aliases})


def ids() -> tuple:
    """全部 20 个 canonical id（声明顺序）。"""
    return tuple(s.id for s in SPECS)


def by_id(tool_id) -> ToolSpec | None:
    """按 canonical id 取；**不猜、不做模糊匹配**。"""
    return BY_ID.get(str(tool_id or "").strip())


def by_mcp_name(name) -> ToolSpec | None:
    """按 MCP 注册名取（含兼容 alias）。"""
    return BY_MCP.get(str(name or "").strip())


def mcp_names() -> tuple:
    """MCP 服务端应注册的全部名字（primary + 兼容 alias，声明顺序）。

    当前 = 20（与 2026-12-05 的 MCP 工具集合**逐名相同**，改名会打断 harness）。
    """
    out = []
    for s in SPECS:
        if s.mcp_name:
            out.append(s.mcp_name)
        out.extend(s.mcp_aliases)
    return tuple(out)


def stage_tools(stage: str) -> tuple:
    """某个流水线 stage 的工具（按声明顺序）。"""
    st = str(stage or "").strip()
    return tuple(s.id for s in SPECS if st in s.stages)


def tools_for_stage(stage: str) -> tuple:
    """某个流水线 stage 的 ToolSpec（按声明顺序）。"""
    return tuple(s for s in SPECS if str(stage or "") in s.stages)


def task_stage(task_type) -> str | None:
    """nextstep task_type → 流水线 stage；未知返回 None。"""
    return TASK_STAGE.get(str(task_type or "").strip())


def task_tools(task_type):
    """nextstep 的 task_type → [(tool_id, prompt)]（历史 7 类保持原样，其余按 stage）。

    返回 None = 该 task_type 没有工具提示（`_tools_hint` 返回空串）。
    """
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
    """toolbox 某历史 stage 的 id 顺序（从 TOOLBOX_STAGE_ORDER 生成）。"""
    return tuple(TOOLBOX_STAGE_ORDER.get(str(stage or ""), ()))


def tools_collecting(kind: str) -> tuple:
    """产出某类 artifact 的工具 id。"""
    k = str(kind or "").strip()
    return tuple(s.id for s in SPECS if s.collects == k)


def artifact_tool(kind: str) -> ToolSpec | None:
    """artifact 种类 → **证据门认可**的生产者（`owner_gate` 非空优先）。"""
    k = str(kind or "").strip()
    cands = [s for s in SPECS if s.collects == k and s.owner_gate]
    if not cands:
        cands = [s for s in SPECS if s.collects == k]
    return cands[0] if cands else None


def gate_artifacts() -> dict:
    """gate → 它需要的 artifact 种类（从 ToolSpec.owner_gate 生成）。

    当前唯一消费方是 `engine/perf_evidence.py`（性能证据门）。它要求
    pmc / isa / trace 三类产物 —— 这里由 registry 生成，测试对着门校验，
    防止「门要一个工具没接上的证据种类」。
    """
    out: dict[str, tuple] = {}
    for s in SPECS:
        if not s.owner_gate:
            continue
        out.setdefault(s.owner_gate, ())
        if s.collects not in out[s.owner_gate]:
            out[s.owner_gate] = out[s.owner_gate] + (s.collects,)
    # 稳定顺序：与 ToolSpec 声明顺序一致
    order = ("pmc", "isa", "trace")
    for g, kinds in out.items():
        out[g] = tuple(k for k in order if k in kinds) + tuple(
            k for k in kinds if k not in order)
    return out


def evidence_tools() -> tuple:
    """产物被性能证据门认可的工具 id。"""
    return tuple(s.id for s in SPECS if s.owner_gate == "perf_evidence")


def brief_readings() -> tuple:
    """brief 的「工具读数行」来源：((tool_id, label), ...)。"""
    return BRIEF_READINGS


def brief_tools() -> tuple:
    """brief 读数涉及的工具 id（去重、声明顺序）。"""
    out = []
    for tid, _label in BRIEF_READINGS:
        if tid not in out:
            out.append(tid)
    return tuple(out)


def meta_ids() -> tuple:
    """meta 工具（不参与 stage 强制）。"""
    return tuple(s.id for s in SPECS if s.meta)


def toolbox_tools() -> list:
    """转成 `engine/toolbox.py::TOOLS`（20 条，含 meta / per-card）。"""
    return [s.to_toolbox() for s in SPECS]


def summary() -> str:
    """一行摘要（status / mcp_tool_owners.summary_line 用）。"""
    return ("工具 %d 个（MCP 注册名 %d 个：%d primary + %d 兼容 alias；"
            "meta %d 个不参与 stage 强制）"
            % (len(SPECS), len(mcp_names()),
               len([s for s in SPECS if s.mcp_name]),
               len(mcp_names()) - len([s for s in SPECS if s.mcp_name]),
               len(meta_ids())))


# ─────────────────────────────────────────────────────────── 自检
def validate() -> bool:
    """全量自检（测试与 `python3 -I registry.py --check` 都调它）。

    失败即抛 AssertionError —— 这是 CI 一致性的**第一道**锁：字段缺失、
    枚举越界、id/mcp 重复、归并规则被改回去，都会在这里红。
    """
    ids_seen, mcp_seen = set(), set()

    def _need(cond, msg):
        if not cond:
            raise AssertionError(msg)

    _need(len(SPECS) == 20, "ToolSpec 必须 20 条，当前 %d" % len(SPECS))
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
    # 归并规则：help / surfaces 不许再单独占 id
    for legacy in ("measure_mode_help", "ablate_help", "explore_surfaces"):
        _need(legacy not in ids_seen, "归并规则失效：%s 又成了独立 id" % legacy)
        _need(by_mcp_name(legacy) is not None, "兼容 MCP 名丢了：%s" % legacy)
    _need(by_mcp_name("measure_mode_help").id == "measure_mode", "help 归并错")
    _need(by_mcp_name("ablate_help").id == "ablate", "help 归并错")
    _need(by_mcp_name("explore_surfaces").id == "explore", "surfaces 归并错")
    # meta 类不参与 stage 强制
    for mid in meta_ids():
        _need(by_id(mid).stages == (), "%s: meta 工具不该有 stages" % mid)
        _need(all(mid not in v for v in TOOLBOX_STAGE_ORDER.values()),
              "%s: meta 工具不该进 toolbox stage" % mid)
    # toolbox 顺序表只能引用真实 id，且覆盖每个含 toolbox stage 的工具
    for stage, seq in TOOLBOX_STAGE_ORDER.items():
        _need(stage in TOOLBOX_STAGES, "未知 toolbox stage：%s" % stage)
        _need(len(seq) == len(set(seq)), "TOOLBOX_STAGE_ORDER[%s] 有重复 id" % stage)
        for tid in seq:
            _need(tid in ids_seen, "%s 引用了不存在的工具 %r" % (stage, tid))
            _need(by_id(tid).toolbox_stages, "%s: %r 没有派生 stage" % (stage, tid))
        for s in SPECS:
            if s.toolbox_stages and stage in s.toolbox_stages:
                _need(s.id in seq, "%s 漏了 %s" % (stage, s.id))
    # nextstep：历史 7 类必须仍有提示；stage 别名必须能渲染
    for tt in ("analyze", "direction", "implement", "ab_test", "ablate",
               "isa", "claim"):
        _need(task_tools(tt) is not None, "nextstep 提示丢了：%s" % tt)
    for st in ("profile", "route", "implement", "verify", "sediment"):
        _need(task_tools(st) is not None, "stage 别名渲染不了：%s" % st)
    # 证据门：三件套必须真执行且登记 owner_gate
    _need(set(evidence_tools()) == {"pmc_counters", "isa_probe", "kernel_trace"},
          "证据门工具集合漂了：%s" % (evidence_tools(),))
    _need(gate_artifacts().get("perf_evidence") == ("pmc", "isa", "trace"),
          "证据门 artifact 集合漂了：%s" % (gate_artifacts().get("perf_evidence"),))
    # brief 读数：每个标签都必须指向存在的工具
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
