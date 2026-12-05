# -*- coding: utf-8 -*-
"""通用底座：常量、按路径加载兄弟模块、命令/字段格式工具、账本小工具。

P3.2b（2026-12-06，P3.2-WIP 轨）：从 `engine/nextstep.py` **机械搬出**，只搬不改。
"""
from __future__ import annotations

import json
import os
import re
import shlex
import sys
import time
from pathlib import Path

_PLAN_DIR = Path(__file__).resolve().parent
_ENGINE_DIR = _PLAN_DIR.parent
_OPS_DIR = _ENGINE_DIR.parent
for _p in (str(_ENGINE_DIR), str(_OPS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from instrument import command as _command  # noqa: E402
from _loader import load_module as _load_module  # noqa: E402




# 建议命令里的脚本一律用绝对路径：调用者的 cwd 可能是题目工作目录，
# 不是仓库根 —— 相对路径会给出**一条跑不起来的命令**（实测 2026-11-28）。
_LOOP_PY = _ENGINE_DIR / "loop.py"
_REPO = _PLAN_DIR.parents[3]

FLOOR_STOP = 0.10          # 剩余空间低于这个就别再抠（与 advance.AT_FLOOR 同源）
MAX_LISTED = 3

#: HIP 交付性能门槛（cand/base）；朴素版只算冒烟，不算交付
HIP_MAX_RATIO = 1.5

# 知识层：卡作者维护的「已知最好成绩」。**不是证据**，见 read_knowledge 的说明。
KNOWLEDGE_REL = Path("knowledge") / "best_known.json"


def _load(name):
    """加载 engine/ 下的兄弟模块（key `_ns_<name>`；失败不留缓存）。"""
    return _load_module("_ns_" + name, _ENGINE_DIR / (name + ".py"))


#: C 类静默吞错的 fail-closed 开关（P2-C，2026-12-06）。默认关 = 旧行为；
#: `OPS_FAILCLOSED=1/true/yes/on` 时把「静默吞错」变成 stderr 显式告警（必要时拒/记问题）。
FAILCLOSED_ENV = "OPS_FAILCLOSED"


def _failclosed_warn(where: str, why: str) -> bool:
    """开关开 → stderr 显式告警并返回 True；默认关 → 静默返回 False（旧行为）。"""
    if str(os.environ.get(FAILCLOSED_ENV) or "").strip().lower() not in (
            "1", "true", "yes", "on"):
        return False
    print("[FAILCLOSED] %s: %s" % (where, why), file=sys.stderr)
    return True



def _load_candidates(card):
    """`candidates.yaml` → candidate dict 列表（P0-B 回归修复）。

    2026-12-06：P0-B 重构后本文件有两处 `_load_candidates(card)` 调用，
    但该函数只存在于 escalation（且返回 **doc dict**，不是 list）→ 直接
    `for _c in doc` 会迭代 key，更糟的是本文件从未定义它 → NameError，
    打断 real-card plan 路径（test_required_actions/test_route_wiring）。
    这里提供 local wrapper：兼容 doc/list 两种 schema，统一返回 dict 列表。
    """
    try:
        esc = _load("escalation")
        doc = esc._load_candidates(card) or {}
        if isinstance(doc, dict):
            return [c for c in (doc.get("candidates") or []) if isinstance(c, dict)]
        if isinstance(doc, list):
            return [c for c in doc if isinstance(c, dict)]
    except Exception as e:                               # noqa: BLE001
        print("[warn] nextstep._load_candidates: 候选读取回退失败，按「无候选」继续："
              "%s: %s" % (type(e).__name__, e), file=sys.stderr)
    return []


def _decisions():
    """判定字符串的唯一解释处（`engine/decisions.py`）。

    为什么不直接 `startswith("ACCEPTED")`：`ACCEPTED_VS_TASK_BASELINE`
    （只赢了题目基线）也以 ACCEPTED 开头，但它**不是**真接受。
    混用它会让「假胜利」从冠军层漏回来（2026-12-02 实测）。
    """
    return _load("decisions")


# ---------------------------------------------------------------- 12 类 task_type
#
# 2026-12-02：`plan_next()` 原本只判 7 类 action（report/run/implement/explore/\
# baseline/stop/fix），缺 card/analyze/direction/ablate/isa/paired/claim/promote/
# sediment 8 类 —— C 臂真实会话只走到 5/12 分支的根因就在这里：nextstep 不会
# 建议 analyze/ablate/claim，agent 自然不会做。
#
# 扩法照 docs/architecture/ARCH-COORDINATOR.md §3：**每个 task_type 声明三件事**
# （消费哪个产物 / 命令 / 产出哪个产物），判定规则只有两条：
#   ① 上游产物不存在 → 该 task 不可达（blocked_by 非空，不许跳步）
#   ② 下游产物已存在且有效 → 该 task 已完成（不重复做）
# 所有判据都从仓库事实算（文件/记录/字段），不靠 agent 猜。
#
# 判定顺序（ARCH §3，不可乱）：
#   stop 检查 → card 检查 → analyze 检查 → 按产物缺失顺序走
#   ③ direction ④ implement ⑤ ab_test ⑥ ablate/isa ⑦ paired ⑧ claim
#   ⑨ promote ⑩ deliver ⑪ sediment ⑫ 都齐了 → 回到 ①

#: 12 类 task_type 的规范名（顺序 = docs/architecture/ARCH-COORDINATOR.md §3 表顺序）。
TASK_TYPES = ("card", "analyze", "direction", "implement", "ab_test", "ablate",
              "isa", "paired", "claim", "promote", "deliver", "sediment")

#: 旧 `action` 字段的兼容别名。**老字段不能删**：`loop.py cmd_next` 的退出码、
#: `cmd_status` 的标签表、报告模板都按老名字写死。新判定器内部一律用 task_type，
#: 出口再映射回老名字（老名字没有的新类，action == task_type）。
ACTION_ALIAS = {"ab_test": "run", "direction": "explore", "deliver": "report"}

#: `render()` 的人读标签。`instrument/prompts/next_step.md` 是共享模板，只登记了
#: 7 个老 action 的 label_* 片段；新类缺片段时用这张表兜底（不改模板文件）。
_LABELS = {
    "card": "建卡", "analyze": "补分析", "direction": "定方向",
    "implement": "实现变体", "ab_test": "跑实验", "ablate": "消融归因",
    "isa": "ISA 证据", "paired": "配对复测", "claim": "审计五项",
    "promote": "晋升基线", "deliver": "交付报告", "sediment": "沉淀知识",
    "stop": "停止", "fix": "修预检问题",
}

#: 优化层级（低层先做）。
#:
#: 为什么是这个顺序（业主 P0–P4 定义）：
#:   P0 换库/换后端 —— 不动 kernel，换实现栈，最便宜且天花板最高
#:   P1 结构融合/布局 —— 改数据流边界
#:   P2 执行配置 —— tile/驻留/调度，不改语义（**最容易一头扎进来**的一层）
#:   P3 ISA 级 —— 指令选择/向量化
#:   P4 精度/语义降级 —— 动数值，最激进
#:
#: 实测教训：卡里 7 条候选全 direction=baseline，候选按 priority 排、与层级无关
#: → 一上来就调 Triton 参数（P2），把最便宜的换库（P0）永远跳过。
LEVEL_ORDER = ("P0", "P1", "P2", "P3", "P4")

#: 「同层连续几次 NO_GAIN 判该层走完」。业主定 2。
LEVEL_NOGAIN_STREAK = 2


def _slug(text: str) -> str:
    """把库名/候选 id 变成可做文件名的片段（`aiter-ck-moe` → `aiter_ck_moe`）。"""
    import re as _re
    out = _re.sub(r"[^0-9a-zA-Z]+", "_", str(text or "")).strip("_").lower()
    return out or "lib"


#: 卡骨架（task_type=card 的下游产物）。缺任何一个就说明卡还没建好。
#: 只列**跑 nextstep 必需**的三件；variants/shapes/contract 由 op_bootstrap
#: 一起产出，但老卡/夹具可能没有，不拿来当"卡不存在"的判据（会误伤）。
CARD_FILES = ("candidates.yaml", "_common.py", "bench/ab.py")

#: 12 类里各命令用到的脚本（绝对路径：调用者 cwd 不一定是仓库根）。
_DERIVE_PY = _REPO / "Plugins" / "ops" / "skills" / "op-roofline" / "derive.py"
_ISA_PROBE = _REPO / "scripts" / "tools/isa_probe.py"
_DISTILL = _REPO / "scripts" / "tools/distill_knowledge.py"


def _q(x) -> str:
    """shell 转义（命令要能直接复制执行 -> 含空格的卡路径必须引起来）。"""
    return shlex.quote(str(x))


def _loop_cmd(card, *args) -> str:
    """生成一条 `python3 -I <loop.py> -C <卡> <args...>` 命令。"""
    return " ".join(["python3", "-I", _q(_LOOP_PY), "-C", _q(card)]
                    + [str(a) for a in args])


def _rel(cid, *parts) -> str:
    """卡相对产物名（`<卡>/roofline.json` 口径，给 upstream/downstream 用）。"""
    return "/".join((str(cid),) + tuple(str(p) for p in parts))


def _need(*items) -> list:
    """`detail.need` —— **我拿不到**的东西（题面/数据/字段），得由人/外部提供。

    为什么必须是结构化 list 而不是往 `cmd` 里塞一句话：`cmd` 的契约是
    「一条能直接粘进 shell 的命令」（`instrument/prompts/next_step.md`），
    把「请提供 shapes.yaml」写进 cmd，agent 复制粘贴得到的是一条报错。
    """
    return [str(x) for x in items if str(x).strip()]


def _manual(*steps) -> list:
    """`detail.manual_steps` —— **要你动手**的事（写代码/填 YAML/改配置）。

    与 `need` 的区别只有一个：**谁能补**。
      · `need`          agent 自己也造不出来的外部输入（题面、实测数据）；
      · `manual_steps`  agent 自己就能做，但**没有一条可复制粘贴的 shell
                        命令能替代**（写 kernel 代码不是命令；改 YAML 也不是）。
    混为一谈的后果：agent 以为这两类都能"跑条命令解决"，于是去找命令，
    找不到就自己发明一个 —— 正是 `cmd` 契约被破坏的那条路径。
    """
    return [str(x) for x in steps if str(x).strip()]


def _fix_steps(problems) -> list:
    """预检问题 → 「要你动手」的具体步骤（只分类，不改问题本身）。

    预检的问题绝大多数落在两类：代码（`_common.py` 的实现）与登记
    （`candidates.yaml` 的字段）。这里按问题文本归类给出落点，
    避免只丢一句「看下面的 problems 逐条修」——那句话是散文，不是命令，
    也没有告诉 agent 该动哪个文件。
    """
    steps = []
    for p in (problems or []):
        t = str(p)
        if "[占位符]" in t or "build_inputs" in t:
            steps.append("在 `_common.py` 里实现 build_inputs()（按 shapes.yaml 造输入）")
        elif "reference" in t:
            steps.append("在 `_common.py` 里实现 reference()（真实数学，正确性的唯一锚）")
        elif "不在可跑清单" in t:
            steps.append("把该变体登记进 `_common.py` 的 VARIANTS（或 HIP_VARIANTS）")
        elif "缺适配器" in t:
            steps.append("补该卡的 `bench/ab.py` 适配器（缺它没有测量入口）")
        elif "direction" in t or "方向" in t:
            steps.append("修 `candidates.yaml`：候选的 direction 必须是 directions 段里的 id")
        elif "done_when" in t:
            steps.append("给已 adopted 的候选补 `done_when`（一条能裁决的命令）")
        elif "bottleneck" in t or "瓶颈" in t:
            steps.append("先补齐分析层的 bottleneck 记录（roofline.json 的 bound/evidence）")
        # ★ 2026-12-04：`run` 的四项纪律字段。原来被拒时只打印「缺 X」，
        # 不告诉人该怎么填 —— 实测每张新卡第一次 run 都卡在这里，
        # 而这四个字段的形状在 `selfdev.derive_forge_disciplines()` 里有现成样例。
        elif "cost_account" in t:
            steps.append(
                "在 `candidates.yaml` 该候选下补 `cost_account`（五个键，缺一不可）："
                "`saves`（省了什么：字节/kernel 数）、`adds`（新增什么开销）、"
                "`fits`（LDS/VGPR/驻留放不放得下）、"
                "`verdict`（net_positive / neutral / net_negative / unknown）、"
                "`basis`（**依据**，不能只写结论）。"
                "判 neutral/net_negative 的候选会被直接判 refuted、不消耗实验轮次")
        elif "change_scope" in t:
            steps.append(
                "补 `change_scope`：一句话说清**这一条改动的范围**（一次只改一处）。"
                "同一条候选里合并了多个改动时，必须拆成多条候选，"
                "否则 ablate 分不出是哪个改动带来的收益")
        elif "expected_evidence" in t or "precise_target_evidence" in t:
            steps.append(
                "补 `expected_evidence` 与 `precise_target_evidence`："
                "**预期看到什么证据**（精确到哪个指标、哪一行输出）。"
                "写「预期快 10%」不算证据 —— 证据是 "
                "`runs/loop/*.jsonl 里 tag=X 的 cand_ms 低于 base` 这种可核的句子")
    # 去重保序：两条问题常常落在同一个落点上（例如 direction 拼错会同时
    # 触发「不在 surfaces.yaml」和「不在 directions 段」），重复的行只会
    # 让 agent 以为要改两处。
    seen, uniq = set(), []
    for s in steps:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq or ["按下面 problems 逐条修（改代码或改 candidates.yaml），修完重跑 next"]


def _exists(p) -> bool:
    try:
        return Path(p).exists()
    except OSError:
        return False


def _read_json(p) -> dict:
    try:
        d = json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def _jsonl_records(card, sub) -> list:
    """读 `<卡>/runs/<sub>/*.jsonl`（ablate/paired/isa 这类旁路证据）。"""
    out = []
    d = Path(card) / "runs" / sub
    if not d.is_dir():
        return out
    for f in sorted(d.glob("*.jsonl")):
        try:
            lines = f.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def _num(x) -> bool:
    """真数字（排除 bool：`isinstance(True, int)` 是 True，会骗过数值判断）。"""
    return isinstance(x, (int, float)) and not isinstance(x, bool)
