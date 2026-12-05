#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""toolbox —— 引擎里「已有但 status 不说」的工具清单（唯一真源）。

为什么有这个文件
----------------
2026-12-02 盘点（`updates/handoff/REVIEW-2-WIRING-2026-12-02.md`）：
`Plugins/ops/engine/` 有 24 个模块、`scripts/` 有 20+ 个脚本，但 agent 的唯一
入口 `loop.py status` 一条都不提。实测后果：C 臂读完「共记录 0 条」就走，
opt 手写 7 个脚本 —— 根因不是能力不足，是**能力不可见**。

本文件做两件事：
  1. `TOOLS`：工具清单（id / path / what / when / cmd / stages），**单一真源**；
     `path` 是仓库相对路径，`check()` 逐一校验它真实存在。
  2. `render(card, stage)`：按当前状态只给 3–5 条（太多 agent 不看），
     `cmd` 里的 `{card}` 换成真实绝对路径 —— 复制就能跑。

`when` 为什么必填
-----------------
agent 缺的不是「这个工具存在」，而是「**什么时候该用它**」。所以 `when` 一律
写成 agent 第一人称的场景（「我要 X，但还没 Y」），不写功能描述。它决定该工具
归到哪个 stage（`stages`）；精确的 when 文本用 `--all` 打印。

三个 stage（与 `loop.py cmd_status` 的判定一致）
----------------------------------------------
  no_candidate  还没候选     → 先看历史 / 体检 / 出题 / 先验配置 / 算账
  has_candidate 有候选待跑   → 跑之前先把校验过掉，别直接开跑
  has_champion  已有冠军     → 归因 / 闭环 / 可比性，别急着收尾

profiler 深度能力（2026-12-03 接入）
------------------------------------
owner 提出的 **XProf / XCompute / SQTT** 三个名字在本机**不存在**（`find /opt
/usr/local /workspace` 全为 0 结果）——所以本文件**不注册它们**。注册的是本机
真实存在、且每条都真跑通过的等价能力（`cmd` 先跑通再注册，见 `selfcheck`）：

  kernel_trace   rocprofv2 --kernel-trace   每次 launch 的 grid/耗时/占用
  att_trace      rocprofv2 --plugin att     **SQTT 等价物**（AMD ATT 指令级 trace）
  kernel_stack   hipprof --kernel-stack     kernel 调用链（谁调它）
  pmc_counters   scripts/tools/pmc_counters.py    本卡可用 PMC 计数器清单（XML 解析）

**命令走 playbook**：这四条声明 `template`（`instrument/prompts/commands.yaml`
里的模板名），`render_command` 优先用 playbook 渲染；playbook 不可用（单文件部署）
时退回字面量 `cmd`。这样「改一处全对」，且 agent 拿到的仍是可复制命令。

**`att_trace` 的已知缺陷要看见**：采集能出 `.att` 原件，但 ATT 的 python 后处理
`att.py` 第 8 行 `import matplotlib.pyplot` 在本机失败（DTK 的 python3 没装
matplotlib）⇒ 逐指令 CSV 出不来。所以该工具的 `cmd` 用 `--mode off`（只采集），
输出里 `collect_ok=true / analyze_ok=false` 分开报，**不把「后处理缺依赖」说成
「工具不存在」**。

部署约束（重要）
----------------
仓库里存在**只安装 engine/loop.py 的布局**（见 loop.py::_FallbackCard 的说明）。
所以本文件不 import 任何 engine 兄弟模块，`render()` 会跳过文件不存在的工具
（不给假命令）；全量校验留给 `--check`。

用法
----
    python3 -I Plugins/ops/engine/toolbox.py --check
    python3 -I Plugins/ops/engine/toolbox.py --card <卡> --stage has_candidate
    python3 -I Plugins/ops/engine/loop.py -C <卡> toolbox --all
"""
import sys
import unicodedata
from pathlib import Path

#: 一次最多露几条。超过 5 条 agent 不看完（实测：列 12 条时它只读前 2 条）。
MAX_TOOLS = 5

#: **注册表**每个 stage 的条数上限（`check()` 用这个，不是 `MAX_TOOLS`）。
#: 为什么要分开：2026-12-03 接入 4 条 profiler 工具后，has_candidate 变成 8 条、
#: has_champion 7 条 —— 而 `MAX_TOOLS` 是**渲染**上限（agent 一次看几条）。
#: 混用会让「注册表够全」和「界面别太长」互相打架：加工具就必然撑破渲染上限。
#: 分开后：注册表可以有 8 条，渲染仍只露前 5 条（多的用 `--all` 看全）。
STAGE_MAX = 12

STAGES = ("no_candidate", "has_candidate", "has_champion")

#: 状态 → 人读标签（`status` 里的「当前状态：…」）。
STAGE_LABELS = {
    "no_candidate": "还没候选",
    "has_candidate": "有候选待跑",
    "has_champion": "已有冠军",
}

#: 场景级的 when（agent 口吻）—— 逐条工具的 when 见 TOOLS。状态本身就回答
#: 「现在该不该用这一组工具」，所以这一段必须出现在 `status` 里。
STAGE_WHEN = {
    "no_candidate": "我不知道该改什么，但还没出题、也没先验",
    "has_candidate": "我要跑候选，但还没确认它可不可跑",
    "has_champion": "我已经有冠军，但还没说清收益来自哪",
}

#: 不传 stage（老调用方 / 刚接手）时的缺省：有候选待跑是最常见的场景。
DEFAULT_STAGE = "has_candidate"

#: 每个 stage 的显示顺序 = 「先用什么 → 再用什么」。id 必须在 TOOLS 里存在，
#: 且与 TOOLS[*].stages 完全一致（`check()` 会拦住漂移）。
STAGE_ORDER = {
    "no_candidate": [
        "distill_knowledge",   # 0 条记录时先看历史，别把「本轮没账本」当「没历史」
        "card_doctor",         # 先确认这张卡的数字可复核
        "explore",             # 队列空 → 出题
        "design_space",        # 有方向 → 先给 tile/配置先验
        "check_means",         # 写候选前把算理算清,
    ],
    "has_candidate": [
        "check_means",         # 这条候选要跑，先把成本账写清
        "check_expect",        # expect 必须是数值，否则无法校准/证伪
        "isa_probe",           # 实现前先看它会编成什么
        "kernel_trace",        # 跑一次真 dispatch：grid/耗时/占用（归因第一步）
        "pmc_counters",        # 要写 pmc.txt 但不知道这卡有哪些计数器
        "measure_mode",        # 跑之前确认测量口径可 claim
        "method_options",      # 有候选但不确定方向 → 按瓶颈轴复核该试哪些方法
        "kernel_stack",        # 想知道「谁调它」→ 调用链
    ],
    "has_champion": [
        "ablate",              # 收益来自哪一步（消融归因）
        "att_trace",           # 冠军的指令级 trace（= SQTT 等价物）：真实执行流/stall
        "pmc_counters",        # 归因要用计数器：先确认这卡到底有哪几列
        "check_diagnosis",     # 诊断四字段：假设 → 判定
        "check_closed_loop",   # 闭环四查：产出被下一环消费了吗
        "compare_bench",       # 两份测量是否可比（五元组）
        "measure_mode",        # claim 之前再确认一次口径
        "kernel_trace",        # 冠军也要能出 dispatch 级耗时表
    ],
}

#: 工具清单（唯一真源）。`path` 相对仓库根；`engine` 是同一个能力的引擎层
#: （消融是 scripts 判据 + engine 编排两层，缺一不可）。
#: `what` 来自各文件 docstring 的「用途」，不是从文件名猜的。
TOOLS = [
    {
        "id": "distill_knowledge",
        "path": "scripts/tools/distill_knowledge.py",
        "what": "从账本蒸馏历史最好成绩",
        "when": "我要判断这张卡有没有历史成绩，但 status 说「共记录 0 条」",
        "cmd": "python3 -I scripts/tools/distill_knowledge.py --card {card} --dry-run",
        "stages": ("no_candidate",),
    },
    {
        "id": "card_doctor",
        "path": "scripts/tools/card_doctor.py",
        "what": "体检：这张卡能否产出可信数字",
        "when": "我刚接手一张卡，但还没确认它产出的数可不可复核",
        "cmd": "python3 -I scripts/tools/card_doctor.py --card {card}",
        "stages": ("no_candidate",),
    },
    {
        "id": "explore",
        "path": "scripts/tools/explore.py",
        "what": "队列空时从通用信号出题",
        "when": "候选队列空了，我不知道下一步该改什么",
        "cmd": "python3 -I scripts/tools/explore.py --card {card}",
        "stages": ("no_candidate",),
    },
    {
        "id": "design_space",
        "path": "scripts/tools/design_space.py",
        "what": "枚举 tile 配置并预测哪个好",
        "when": "我想改 tile/配置，但还没先验知道哪个可能更好",
        "cmd": "python3 -I scripts/tools/design_space.py --m 8192 --n 8192 --k 8192 --top 5",
        "stages": ("no_candidate",),
    },
    {
        "id": "method_options",
        "path": "scripts/tools/method_options.py",
        "what": "按瓶颈轴从 31 个方法里挑候选（带触发指标 + 耦合约束 + 已知死路过滤）",
        "when": "我知道卡在 compute/memory/latency 哪一轴，但不知道该试什么方法",
        "cmd": "python3 -I scripts/tools/method_options.py --roofline {card}/roofline.json",
        # 有候选但不确定方向 → 按瓶颈轴复核该试哪些方法
        # （不放进 no_candidate：那个阶段已有 5 条，且此刻还没瓶颈分析可用）
        "stages": ("has_candidate",),
    },
    {
        "id": "check_means",
        "path": "scripts/tools/check_means.py",
        "what": "手工候选先写清算理再开跑",
        "when": "我想加一个新候选，但还没算过它划不划算、卡在哪",
        "cmd": "python3 -I scripts/tools/check_means.py {card}",
        "stages": ("no_candidate", "has_candidate"),
    },
    {
        "id": "check_expect",
        "path": "scripts/tools/check_expect.py",
        "what": "候选的 expect 必须是数值",
        "when": "我要跑一个候选，但还没确认它的 expect 能被机器校验",
        "cmd": "python3 -I scripts/tools/check_expect.py --skill {card}",
        "stages": ("has_candidate",),
    },
    {
        "id": "isa_probe",
        "path": "scripts/tools/isa_probe.py",
        "what": "反汇编：看 kernel 编成了什么",
        "when": "我要写这个候选的实现，但还没看它最终会编成哪些指令",
        "cmd": "python3 -I scripts/tools/isa_probe.py /opt/dtk/lib/hipblaslt/library/extop_gfx928.co",
        "stages": ("has_candidate",),
    },
    {
        "id": "measure_mode",
        "path": "scripts/tools/measure_mode.py",
        "what": "测量模式真源：结论可否 claim",
        "when": "我要 claim 一个结论，但还没确认两边 measure_mode 可比",
        "cmd": "python3 -I scripts/tools/measure_mode.py",
        "stages": ("has_candidate", "has_champion"),
    },
    {
        "id": "ablate",
        "path": "scripts/tools/ablate.py",
        "engine": "Plugins/ops/engine/ablate.py",
        "what": "消融归因：收益来自哪一步",
        "when": "我已经有冠军，但还没弄清收益到底是哪一步带来的",
        "cmd": "python3 -I scripts/tools/ablate.py --card {card} --spec ...",
        "stages": ("has_champion",),
    },
    {
        "id": "check_diagnosis",
        "path": "scripts/tools/check_diagnosis.py",
        "what": "诊断必须带「假设→判定」四字段",
        "when": "我要下结论/记诊断，但还没写清什么实测能推翻它",
        "cmd": "python3 -I scripts/tools/check_diagnosis.py",
        "stages": ("has_champion",),
    },
    {
        "id": "check_closed_loop",
        "path": "scripts/tools/check_closed_loop.py",
        "what": "闭环四查：产出被下一环消费",
        "when": "我要说这一轮闭环成立，但还没查产出有没有被下一环消费",
        "cmd": "python3 -I scripts/tools/check_closed_loop.py --records {card}/runs/loop",
        "stages": ("has_champion",),
    },
    {
        "id": "compare_bench",
        "path": "scripts/tools/compare_bench.py",
        "what": "两份 bench_std 是否可比",
        "when": "我要比较两份测量，但还没确认它们是不是同一件事",
        "cmd": "python3 -I scripts/tools/compare_bench.py A.json B.json",
        "stages": ("has_champion",),
    },
    # ------------------------------------------------------------------ #
    # profiler 深度能力（2026-12-03 接入；**每条 cmd 都真跑通过**）
    #
    # 为什么是这四条：owner 要的 XProf / XCompute / SQTT **本机不存在**
    # （find /opt /usr/local /workspace 全 0 结果），注册它们就是编造工具。
    # 注册的是本机真实的等价能力，映射关系写进 `what` / `maps_to`。
    # ------------------------------------------------------------------ #
    {
        "id": "kernel_trace",
        "path": "scripts/tools/rocprof_trace.py",
        "what": "每次 launch 的 grid/耗时/占用",
        "when": "候选跑出来了，但我说不清时间花在哪个 kernel、每次 launch 多大",
        # 真命令：rocprofv2 --kernel-trace -d <out> <被采集命令>
        "cmd": "python3 -I scripts/tools/rocprof_trace.py --mode kernel-trace "
               "--out /tmp/kernel-trace -- python3 -I scripts/pmc_kernel_driver.py "
               "--card {card} --iters 1 --warmup 1",
        "template": "kernel_trace",
        "tool": "rocprofv2 --kernel-trace",
        "stages": ("has_candidate", "has_champion"),
    },
    {
        "id": "att_trace",
        "path": "scripts/tools/rocprof_trace.py",
        "what": "指令级 trace（= SQTT 等价物）",
        "when": "我要看冠军 kernel 的真实执行流与 stall，但静态 ISA 计数说明不了动态权重",
        # 真命令：rocprofv2 -i <cfg> --plugin att <ISA> --mode off -d <out> <cmd>
        # `--mode off` = 只采集不分析（分析阶段的 att.py 缺 matplotlib，见 known_issue）
        "cmd": "python3 -I scripts/tools/rocprof_trace.py --mode att "
               "--out /tmp/att-trace -- python3 -I scripts/pmc_kernel_driver.py "
               "--card {card} --iters 1 --warmup 1",
        "template": "att_trace",
        "tool": "rocprofv2 --plugin att",
        "maps_to": "SQTT",
        "stages": ("has_champion",),
        "known_issue": "采集出 .att 原件可核验；逐指令 CSV 需 att.py 后处理，"
                       "而它缺**两个**依赖：python 的 matplotlib + "
                       "librocprofv2_att.so（/opt/dtk/rocprofiler/lib/hsa-amd-aqlprofile/"
                       "librocprofv2_att.so，本机不存在）⇒ 分析阶段 skip。"
                       "两个都补上后把 --mode off 改 file 即可。",
    },
    {
        "id": "kernel_stack",
        "path": "scripts/tools/rocprof_trace.py",
        "what": "kernel 调用链：谁调它",
        "when": "我要改这个 kernel，但还没确认它是从哪条 Python/HIP 路径调起来的",
        # 真命令：hipprof -d <out> -o <name> --kernel-stack --hip-trace <cmd>
        "cmd": "python3 -I scripts/tools/rocprof_trace.py --mode kernel-stack "
               "--out /tmp/kernel-stack -- python3 -I scripts/pmc_kernel_driver.py "
               "--card {card} --iters 1 --warmup 1",
        "template": "kernel_stack",
        "tool": "hipprof --kernel-stack",
        "stages": ("has_candidate",),
    },
    {
        "id": "pmc_counters",
        "path": "scripts/tools/pmc_counters.py",
        "what": "本卡可用 PMC 计数器清单",
        "when": "我要写 pmc.txt 采计数器，但不知道这卡到底有哪些列名",
        "cmd": "python3 -I scripts/tools/pmc_counters.py --list --filter SQ",
        "template": "pmc_counters",
        "tool": "rocprofiler XML（gfx_metrics.xml / metrics.xml）",
        "stages": ("has_candidate", "has_champion"),
    },
]

#: 渲染时 id / what 两列的显示宽度（中文按 2 列算，见 _disp_width）。
ID_WIDTH = 18
WHAT_WIDTH = 30

REQUIRED_FIELDS = ("id", "path", "what", "when", "cmd", "stages")


def repo_root():
    """仓库根：向上找到 `.git` 为止（与 loop.py / advance.py 同一策略）。"""
    here = Path(__file__).resolve()
    return next((p for p in here.parents if (p / ".git").exists()),
                here.parents[3])


def tool_paths(tool):
    """一条工具声明的全部文件路径（`path` + 可选 `engine` 层）。"""
    paths = [tool["path"]]
    eng = tool.get("engine")
    if eng:
        paths.extend(eng if isinstance(eng, (list, tuple)) else [eng])
    return paths


def missing_paths(root=None):
    """TOOLS 里声明了但仓库里不存在的路径（部署裁剪时用）。"""
    root = Path(root) if root is not None else repo_root()
    return [p for t in TOOLS for p in tool_paths(t) if not (root / p).is_file()]


def assert_paths_exist(root=None):
    """断言 TOOLS 里每个 path 真实存在。缺一个就抛 AssertionError。"""
    miss = missing_paths(root)
    if miss:
        raise AssertionError("toolbox.TOOLS 里这些 path 不存在：%s" % ", ".join(miss))
    return True


def check(root=None):
    """全量自检：路径存在 + 字段齐全 + STAGE_ORDER 与 TOOLS 一致。

    `--check` 和测试都调这个函数。改 TOOLS 后必须仍能满足：
      · 每个 stage 恰好覆盖「stages 含它」的工具，不多不少；
      · 每个 stage 3–MAX_TOOLS 条（太少失去发现意义，太多 agent 不看）。
    """
    assert_paths_exist(root)
    ids = [t["id"] for t in TOOLS]
    if len(ids) != len(set(ids)):
        raise AssertionError("TOOLS 里有重复 id：%s" % ids)
    for t in TOOLS:
        for k in REQUIRED_FIELDS:
            if not t.get(k):
                raise AssertionError("工具 %r 缺字段 %s" % (t.get("id"), k))
        bad = set(t["stages"]) - set(STAGES)
        if bad:
            raise AssertionError("工具 %r 的 stages 有未知状态 %s" % (t["id"], sorted(bad)))
    for stage in STAGES:
        expect = {t["id"] for t in TOOLS if stage in t["stages"]}
        got = STAGE_ORDER.get(stage) or []
        if set(got) != expect:
            raise AssertionError(
                "STAGE_ORDER[%s] 与 TOOLS[*].stages 漂了：多 %s / 少 %s"
                % (stage, sorted(set(got) - expect), sorted(expect - set(got))))
        if len(got) != len(set(got)):
            raise AssertionError("STAGE_ORDER[%s] 有重复 id" % stage)
        if not 3 <= len(got) <= STAGE_MAX:
            raise AssertionError(
                "STAGE_ORDER[%s] 有 %d 条，必须 3–%d 条" % (stage, len(got), STAGE_MAX))
    covered = set()
    for t in TOOLS:
        covered |= set(t["stages"])
    if covered != set(STAGES):
        raise AssertionError("有 stage 没有任何工具：%s" % sorted(set(STAGES) - covered))
    return True


def _disp_width(s):
    """终端显示宽度：CJK 宽字符算 2 列（对齐用）。"""
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in s)


def _pad(s, width):
    return s + " " * max(0, width - _disp_width(s))


def resolve_path(p, root=None):
    """**唯一**的声明路径解析入口：`scripts/x.py` / `engine/y.py` → 绝对路径。

    ## 为什么必须是唯一入口（2026-12-03 实测）

    `render()` 此前**过滤用 `repo_root()`、输出用裸相对路径** —— 基准不一致：
    - 过滤：`(root / "scripts/x.py").is_file()` → 通过
    - 输出：`python3 -I scripts/x.py` → agent 在臂里（cwd=attempt-1/）执行时
      解析成 `attempt-1/scripts/x.py`（那是 agent 自己的目录）→ **必失败**

    实测后果：agent 读到「可用工具」却一条都跑不通，猜路径也错，
    最后回 `loop.py run` → 注册表工具使用数 ≈ 0。

    **规则：凡给 agent 的命令，路径必须来自这个函数。**
    """
    if not p:
        return Path("")
    pp = Path(str(p))
    if pp.is_absolute():
        return pp
    r = Path(root) if root is not None else repo_root()
    return r / pp


def resolve_script(tool, root=None):
    """工具的脚本路径（`path` 字段）→ 绝对路径。过滤与渲染**都调它**。"""
    return resolve_path(tool.get("path"), root)


def _instrument():
    """加载 `Plugins/ops/instrument/__init__.py`（playbook 渲染器）；失败返回 None。

    **为什么不 `import`**：本文件的设计约束是「不 import engine 兄弟模块」
    （单文件部署也要能跑）。instrument 是 `Plugins/ops/` 下的另一层，同样用
    `spec_from_file_location` 按路径加载，缺了就返回 None（退回字面量 cmd）。
    """
    import importlib.util
    p = Path(__file__).resolve().parents[1] / "instrument" / "__init__.py"
    if not p.is_file():
        return None
    try:
        spec = importlib.util.spec_from_file_location("_toolbox_pb", str(p))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    except (OSError, ImportError, SyntaxError):    # pragma: no cover - 部署裁剪
        return None


def _tpl_render(name, **ctx):
    """严格模板渲染（`instrument/render.py`，按路径加载，见 `_instrument`）。

    **缺模板 / 缺键 / 语法错一律抛**，不兜底：这些文本是喂给被测 agent 的
    提示词，静默少一行等于改 benchmark（`tests/test_prompt_templates.py`
    用逐字节快照守这件事）。
    """
    inst = _instrument()
    if inst is None:                              # pragma: no cover - 部署裁剪
        raise RuntimeError("instrument/ 缺失，提示词模板渲染不了：%s" % name)
    try:
        return inst.render_strict(name, **ctx)
    except AttributeError:                        # pragma: no cover - 老 instrument
        raise RuntimeError(
            "instrument/ 里没有 render_strict —— 模板渲染器版本不对：%s" % name)


def _playbook_context(tool, card, root=None):
    """给 playbook 模板的上下文：脚本绝对路径 + 卡绝对路径 + repo 根。

    键名固定成 `script` / `card` / `repo` / `out`：模板里用 `{{script}}` 等，
    这样**模板与工具 id 解耦**（一条模板可服务多个工具，改一处全对）。
    """
    return {
        "script": str(resolve_script(tool, root)),
        "card": _card_arg(card),
        "repo": str(Path(root) if root is not None else repo_root()),
        "out": "/tmp/%s" % str(tool.get("id") or "tool").replace("_", "-"),
    }


def render_command(tool, card, root=None):
    """把 `cmd` 渲染成**可直接复制执行**的命令：脚本路径绝对化。

    两条路径，优先 playbook：
      1. 工具声明了 `template`（`instrument/prompts/commands.yaml` 里的模板名）
         **且** playbook 可用 → 用 `instrument.command()` 渲染；
      2. 否则（单文件部署 / playbook 缺模板）→ 用字面量 `cmd`，`{card}` 换绝对
         路径、`path` 相对路径换绝对路径。

    **为什么优先 playbook**（2026-12-03，与 `nextstep.py` 同一条纪律）：
    `cmd` 是给 agent 复制粘贴的；模板集中一处，改一处全对。字面量是**降级**，
    不是主路径 —— 它只是保证「模板不在时命令仍可执行」。
    """
    tpl = tool.get("template")
    if tpl:
        inst = _instrument()
        if inst is not None:
            try:
                return inst.command(tpl, **_playbook_context(tool, card, root))
            except (KeyError, TypeError, ValueError):   # pragma: no cover - 模板漂移
                pass                                   # 退回字面量
    cmd = str(tool.get("cmd") or "").replace("{card}", _card_arg(card))
    rel = str(tool.get("path") or "")
    if rel:
        abs_p = str(resolve_script(tool, root))
        if rel in cmd:
            cmd = cmd.replace(rel, abs_p, 1)
        elif abs_p not in cmd:
            # cmd 里没引用 path（少见）→ 保守不动，selfcheck 会把它抓出来
            pass
    return cmd


def stage_for_tool(tool_id, default=None):
    """工具 id → 它适用的**第一个** stage。用于让 `status` 的 stage 与「下一步」同源。

    ## 为什么需要（2026-12-03 实测）

    `status` 里 stage 由 `best`（**只认 ACCEPTED，排除 NUMERICS_PENDING_E2E**）算，
    而「下一步」由 `nextstep.plan_next`（**从 knowledge 看冠军**）算 —— 两套冠军判定。

    实测：本卡冠军 `impl-a` 是 `ACCEPTED_NUMERICS_PENDING_E2E`
    → `best` 空 → stage=`has_candidate`（工具推 check_means）
    但「下一步」推 `ablate`（has_champion 的工具）→ **自相矛盾**。

    改成：stage 从「下一步」的 action 反查注册表 → 两边同源。
    """
    for t in TOOLS:
        if t.get("id") == tool_id:
            st = t.get("stages") or ()
            return st[0] if st else (default or DEFAULT_STAGE)
    return default or DEFAULT_STAGE


def selfcheck(card=None):
    """逐条验证：脚本存在 + `python3 -I <脚本> --help` 能跑（≤10s）。

    返回 `{"ok": bool, "n": int, "bad": [{id, path, why, rc, tail}]}`。
    **每条都验**，不抽样 —— 因为给 agent 的命令必须条条能跑。
    """
    import subprocess
    import sys as _sys
    out = {"ok": True, "n": len(TOOLS), "bad": []}
    for t in TOOLS:
        p = resolve_script(t)
        if not p.is_file():
            out["ok"] = False
            out["bad"].append({"id": t.get("id"), "path": str(p),
                               "reason": "脚本不存在"})
            continue
        cmd = [_sys.executable, "-I", str(p), "--help"]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        except (subprocess.TimeoutExpired, OSError) as e:
            out["ok"] = False
            out["bad"].append({"id": t.get("id"), "path": str(p),
                               "reason": "%s: %s" % (type(e).__name__, e)})
            continue
        if r.returncode != 0:
            out["ok"] = False
            tail = ((r.stderr or r.stdout or "").strip().splitlines() or [""])[-1]
            out["bad"].append({"id": t.get("id"), "path": str(p),
                               "reason": "`--help` 退出码 %d" % r.returncode,
                               "rc": r.returncode, "tail": tail[:200]})
    return out


def _card_arg(card):
    """把卡目录换成命令里可复制的绝对路径。"""
    p = Path(card)
    if p.is_absolute():
        return str(p)
    try:
        return str(p.resolve())
    except OSError:                              # pragma: no cover - 极端路径
        return str(p)


def tools_for(stage):
    """某个 stage 该显示的工具（按 STAGE_ORDER 的「先 → 后」顺序）。"""
    if stage not in STAGES:
        stage = DEFAULT_STAGE
    by_id = {t["id"]: t for t in TOOLS}
    return [by_id[i] for i in STAGE_ORDER[stage] if i in by_id]


def render(card, stage=None):
    """按当前状态渲染「可用工具」段；没有可显示的工具时返回空串。

    `card` 用于把 `cmd` 里的 `{card}` 换成真实绝对路径。
    `stage` 取 `no_candidate` / `has_candidate` / `has_champion`；未知或缺省按
    DEFAULT_STAGE 处理。文件不存在的工具不显示 —— 单文件部署下宁可不给，
    也不给一条一跑就 FileNotFound 的假命令。

    文本骨架在 `instrument/prompts/toolbox/list.txt`；本函数只算哪几条要露、
    每条的 id/what 显示宽度、以及命令。**改文案改模板，别改这里。**
    """
    if stage not in STAGES:
        stage = DEFAULT_STAGE
    root = repo_root()
    rows = []
    for tool in tools_for(stage):
        if len(rows) >= MAX_TOOLS:
            break
        # **过滤与渲染共用 resolve_path**（2026-12-03 修：原来过滤按 root、
        # 输出用裸相对路径 → 臂里必失败）
        if any(not resolve_path(p, root).is_file() for p in tool_paths(tool)):
            continue
        rows.append({"id": _pad(tool["id"], ID_WIDTH),
                     "what": _pad(tool["what"], WHAT_WIDTH),
                     "cmd": render_command(tool, card, root)})
    if not rows:
        return ""
    # 过滤是必须的（多了不看），但**不能让「没列出」等于「不存在」**：
    # 一行兜底告诉 agent 还有别的工具，并给一条能看全的入口。
    hidden = len(TOOLS) - len(rows)
    return _tpl_render(
        "toolbox/list",
        stage_label=STAGE_LABELS[stage],
        stage_when=STAGE_WHEN[stage],
        hidden=hidden if hidden > 0 else "",
        loop_py=str(resolve_path("Plugins/ops/engine/loop.py", root)),
        tools=rows,
    )


def by_id(tool_id):
    """按 id 取一条工具；没有返回 None。**不猜、不做模糊匹配**。"""
    tid = str(tool_id or "").strip()
    for t in TOOLS:
        if t.get("id") == tid:
            return t
    return None


def show_one(tool_id, card):
    """只打印**一条**工具的明细（含可直接复制的绝对路径命令）。

    ## 为什么需要（2026-12-05 实测）

    `scripts/mcp_toolbox_server.py` 里有 10 个 MCP tool 调的是
    `loop.py toolbox --show <id>`，而 `loop.py toolbox` 的 argparse **根本没有
    `--show`**（只有 --stage/--all/--check/--selfcheck）。于是这 10 条全部
    死掉：`rc=2, unrecognized arguments: --show method_options`。

    实测代价（真臂 attempt-36/37/38）：MCP 调用次数 1 / 0 / 0 —— agent 拿着
    CLAUDE.md 的「18 个专用工具」表去调，第 5 条起全撞墙，最后自己写脚本。

    输出形状与 `detail()` 一致（同一份 `toolbox/detail` 模板），只是 `tools`
    只放一条 —— 这样 agent 看到的字段名与 `--all` 相同，不会两套读法。

    找不到 id 时**返回报错文本而不是空串**：空串会让调用方以为「工具存在但
    没有输出」，与「id 拼错」分不开。
    """
    t = by_id(tool_id)
    if t is None:
        return ("✗ 没有这个工具：%r\n可用 id：%s"
                % (tool_id, " / ".join(x["id"] for x in TOOLS)))
    root = repo_root()
    return _tpl_render(
        "toolbox/detail",
        count=1,
        max_tools=MAX_TOOLS,
        tools=[{
            "id": t["id"],
            "what": t["what"],
            "when": t["when"],
            "stages": " / ".join(t["stages"]),
            "paths": " + ".join(tool_paths(t)),
            "tool": t.get("tool"),
            "maps_to": t.get("maps_to"),
            "known_issue": t.get("known_issue"),
            # ★ 这里给的是**可复制执行**的命令（绝对路径），不是模板里的
            #   `python3 -I scripts/xxx.py` —— MCP tool 的用途就是「直接去跑」。
            "cmd": render_command(t, card, root),
        } for t in [t]],
    )


def detail():
    """全部工具的明细（含 when）—— 给人看「什么时候该用哪条」。

    文本骨架在 `instrument/prompts/toolbox/detail.txt`；这里只把 `TOOLS` 摊成
    模板要的字段（`if t.get("tool")` 那三行的条件由模板的 `{{if:…}}` 段表达）。
    """
    return _tpl_render(
        "toolbox/detail",
        count=len(TOOLS),
        max_tools=MAX_TOOLS,
        tools=[{
            "id": t["id"],
            "what": t["what"],
            "when": t["when"],
            "stages": " / ".join(t["stages"]),
            "paths": " + ".join(tool_paths(t)),
            "tool": t.get("tool"),
            "maps_to": t.get("maps_to"),
            "known_issue": t.get("known_issue"),
            "cmd": t["cmd"],
        } for t in TOOLS],
    )


# 本模块是库，**不自带 CLI**（分层约定：engine/ 里唯一允许自带 CLI 的是 loop.py）。
# 人读入口是 `loop.py -C <卡> toolbox [--all] [--check]`，
# 见 loop.py 的 handler 表。
