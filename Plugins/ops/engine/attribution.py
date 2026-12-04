# -*- coding: utf-8 -*-
"""attribution —— 消融与归因的**结构化产出**（一张卡一轮实验的账本行）。

## 为什么要有这个对象

消融结论散在两处：`runs/loop/*.jsonl`（每条是一个候选的胜/负）和
`docs/measurements/*.md`（人读的表）。这两处都回答不了三个问题：

  1. **这类算子该切哪几段？** —— 分段名散在文档里，代码不知道；
  2. **这一刀改的是哪个阶段？** —— `-no-<method>` 表达不了「删掉 A 拷贝」
     或「stage 从 3 降到 2」；
  3. **加总对不对？** —— 归因表的各项必须能加回去，散点记录没有分母。

本模块只定义一个**容器 + 两条判据**：

  · `FAMILIES`：算子族 -> 阶段 -> 该阶段的消融轴（文档 §2 的可执行版）；
  · `Attribution`：一次实验的归因表（各项可加）+ 消融表（边际 Δ，不可加）；
  · `check()`：加总对账 <= 5%、置信区间覆盖的 Δ 不许当结论。

它**不跑任何实验**，也不判定「谁快」。写记录仍走 `loop.py run`。

## 三类量的性质（混了就是伪归因）

| 量 | 可否加总 | 唯一合法用法 |
|---|---|---|
| 归因表 `parts` | **可加** | 占比、找大头；加总必须对得回 `measured_us` |
| 消融表 `delta_us` | **不可加** | 单开关的边际贡献；组合看 `interaction_us` |
| Δ 落在置信区间内 | -- | 记 `inconclusive`，**不报数字** |

术语（与 `docs/judgment/ABLATION-BY-STAGE.md` §1 同口径）：
**消融** = 关掉某个可选优化测边际 Δ；**归因** = 把总耗时拆成可加的阶段构成；
**中性化** = 对不可删阶段（发射/访存/计算）用实验手段消掉其影响。
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

#: 归因表加总允许的相对偏差。超过就说「实验被污染」，先查再加结论。
#: 口径参考 hbird-gemm `reports/m160_tall_tile_overhead`：四部分和 50.8us
#: 对 55.4us 的残余，4.6us 显式记为交互项。
RECONCILE_TOL_PCT = 5.0

#: |Δ| <= ci * SIGNIFICANCE 视为无显著差异。
SIGNIFICANCE = 1.0


# --------------------------------------------------------------------- 分段定义
@dataclass(frozen=True)
class Stage:
    """算子内部可以被单独计时的一段。

    `neutralize` 是对不可删阶段做实验的手段名：发射用空 kernel、访存用
    L2 驻留、计算用 no-op 替换。**没有中性化手段的分段不能进归因表**。
    """
    id: str
    name: str
    #: `launch` / `mem` / `compute` / `sync` / `glue`
    kind: str
    neutralize: str
    #: 能否从外部直接测到；不能的靠删除式消融反推
    directly_measurable: bool = True
    note: str = ""


@dataclass(frozen=True)
class Axis:
    """一条消融轴：某个阶段上「改一个东西」的档位表。"""
    id: str
    stage: str
    question: str
    levels: Tuple[str, ...]
    read: str
    #: 本仓可执行物（method id / surfaces id / 探针名）；空 = 还没有
    wired: str = ""


@dataclass(frozen=True)
class StageFamily:
    """一个算子族的分段与消融轴。`family` 与 op-atlas 的 `family` 同名。"""
    family: str
    stages: Tuple[Stage, ...]
    axes: Tuple[Axis, ...]
    priority: Tuple[str, ...] = ()
    traps: Tuple[str, ...] = ()

    def stage_ids(self) -> List[str]:
        return [s.id for s in self.stages]

    def stage(self, sid: str) -> Optional[Stage]:
        return next((s for s in self.stages if s.id == sid), None)

    def axes_of(self, sid: str) -> List[Axis]:
        return [a for a in self.axes if a.stage == sid]


# --------------------------------------------------------------------- 归因表
@dataclass
class Part:
    """归因表的一行。**可加** —— 所有 part 之和必须对上 measured_us。"""
    stage: str
    us: float
    #: 怎么量出来的：`stamp` / `empty_kernel` / `delete` / `fit` / `external`
    method: str = ""
    note: str = ""


@dataclass
class Ablation:
    """消融表的一行。**不可加** —— 只报单开关的边际 Δ。"""
    axis: str
    from_level: str
    to_level: str
    #: 关掉之后**慢了多少**（正数 = 该开关有价值）
    delta_us: Optional[float] = None
    ci_us: Optional[float] = None
    #: 与别的轴同时开关时的偏差；`None` = 没测，**不能当 0**
    interaction_us: Optional[float] = None
    #: planned / measured / inconclusive / failed_numerics
    verdict: str = "planned"
    numerics: str = ""

    def significant(self) -> bool:
        """Δ 是否超出置信区间。"""
        if self.delta_us is None:
            return False
        if self.ci_us is None:
            return self.verdict == "measured"
        return abs(self.delta_us) > self.ci_us * SIGNIFICANCE


# --------------------------------------------------------------------- 一次实验
@dataclass
class Attribution:
    """一张卡、一轮、一个形状的归因账本。写 `<card>/runs/attribution/*.json`。"""
    card: str
    family: str
    shape: str = ""
    #: 负载档（batch / M 档）。**不猜**，没有就空
    workload: str = ""
    measured_us: Optional[float] = None
    #: 五元组指纹（caliber.stamp 的 sha256）。没有就不能跨窗口比较
    caliber: str = ""
    parts: List[Part] = field(default_factory=list)
    ablations: List[Ablation] = field(default_factory=list)
    #: 探针没跑 / 卡不干净 / 数值没过 —— 显式记，不靠「字段为空」表达
    missing: List[str] = field(default_factory=list)
    note: str = ""

    # -- 归因表 -----------------------------------------------------------
    def add_part(self, stage: str, us: float, method: str = "",
                 note: str = "") -> Part:
        p = Part(stage=stage, us=float(us), method=method, note=note)
        self.parts.append(p)
        return p

    def part_sum(self) -> float:
        return sum(p.us for p in self.parts)

    def reconcile(self) -> Dict[str, Any]:
        """加总对账。`ok=False` 时**先查污染，不要下结论**。"""
        total = self.part_sum()
        if self.measured_us is None:
            return {"ok": False, "reason": "missing_measured", "sum_us": total}
        if self.measured_us <= 0:
            return {"ok": False, "reason": "bad_measured", "sum_us": total}
        dev = abs(total - self.measured_us) / self.measured_us * 100.0
        ok = dev <= RECONCILE_TOL_PCT
        return {
            "ok": ok,
            "reason": "" if ok else "sum_off",
            "sum_us": round(total, 3),
            "measured_us": self.measured_us,
            "residual_us": round(self.measured_us - total, 3),
            "deviation_pct": round(dev, 2),
            "tolerance_pct": RECONCILE_TOL_PCT,
        }

    def shares(self) -> Dict[str, float]:
        """各阶段占比。分母 = 归因表加总，不是 measured（差额单独看）。"""
        total = self.part_sum() or 1.0
        out: Dict[str, float] = {}
        for p in self.parts:
            out[p.stage] = round(out.get(p.stage, 0.0) + p.us / total, 4)
        return out

    def top_stages(self, n: int = 3) -> List[Dict[str, Any]]:
        total = self.part_sum() or 1.0
        rows = sorted(self.parts, key=lambda p: -p.us)
        return [{"stage": p.stage, "us": round(p.us, 3),
                 "pct": round(p.us / total, 4)} for p in rows[:n]]

    # -- 消融表 -----------------------------------------------------------
    def add_ablation(self, axis: str, from_level: str, to_level: str,
                     delta_us: Optional[float] = None,
                     ci_us: Optional[float] = None,
                     interaction_us: Optional[float] = None,
                     verdict: str = "planned", numerics: str = "") -> Ablation:
        a = Ablation(axis=axis, from_level=str(from_level),
                     to_level=str(to_level), delta_us=delta_us, ci_us=ci_us,
                     interaction_us=interaction_us, verdict=verdict,
                     numerics=numerics)
        self.ablations.append(a)
        return a

    def conclusive(self) -> List[Ablation]:
        """能当结论用的行：有数、显著、数值过门。"""
        return [a for a in self.ablations
                if a.significant() and a.verdict == "measured"]

    def interactions(self) -> List[Ablation]:
        """有交互项的行 —— 报告必须显式标符号，否则叠加会翻车。"""
        return [a for a in self.ablations if a.interaction_us is not None]

    # -- 判据 -------------------------------------------------------------
    def check(self) -> Dict[str, Any]:
        """这张账本能不能当结论。任一 problem 都不许进报告。"""
        problems: List[str] = []
        rec = self.reconcile()
        if not self.parts:
            problems.append("没有归因表（只有消融表不能称归因）")
        elif not rec.get("ok"):
            problems.append(
                "归因表加总对不上（%s，偏差 %s%% / 允许 %s%%）"
                % (rec.get("reason"), rec.get("deviation_pct"), RECONCILE_TOL_PCT))
        if self.ablations and not self.caliber:
            problems.append("有消融行却缺口径指纹：跨窗口不可比")
        if not self.missing and self.measured_us is None:
            problems.append("既没有 measured_us 也没有记 missing：不知道漏了什么")
        for a in self.ablations:
            if a.verdict == "measured" and a.delta_us is None:
                problems.append("消融 %s 标 measured 却没有 delta" % a.axis)
            if a.verdict == "inconclusive" and a.delta_us is None:
                problems.append("消融 %s 标 inconclusive 却没记 Δ（不显著也要留数以便审计）"
                                % a.axis)
            if (a.verdict == "measured" and a.delta_us is not None
                    and a.ci_us is not None and not a.significant()):
                problems.append("消融 %s 标 measured 但 |Δ|<=CI（应记 inconclusive）"
                                % a.axis)
            if a.verdict == "measured" and not a.numerics:
                problems.append("消融 %s 没有数值校验（性能数据无效）" % a.axis)
        return {
            "ok": not problems,
            "problems": problems,
            "reconcile": rec,
            "n_parts": len(self.parts),
            "n_ablations": len(self.ablations),
            "n_conclusive": len(self.conclusive()),
            "has_interaction": bool(self.interactions()),
        }

    # -- 序列化 -----------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["summary"] = {
            "part_sum_us": round(self.part_sum(), 3),
            "top_stages": self.top_stages(),
            "shares": self.shares(),
            "reconcile": self.reconcile(),
            "check": self.check(),
        }
        return d

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent,
                          default=str)

    def write(self, path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_json() + "\n", encoding="utf-8")
        return p

    @classmethod
    def read(cls, path) -> "Attribution":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        pf = Part.__dataclass_fields__
        af = Ablation.__dataclass_fields__
        return cls(
            card=d.get("card", ""), family=d.get("family", ""),
            shape=d.get("shape", ""), workload=d.get("workload", ""),
            measured_us=d.get("measured_us"), caliber=d.get("caliber", ""),
            parts=[Part(**{k: v for k, v in p.items() if k in pf})
                   for p in d.get("parts", [])],
            ablations=[Ablation(**{k: v for k, v in a.items() if k in af})
                       for a in d.get("ablations", [])],
            missing=d.get("missing", []), note=d.get("note", ""),
        )


# --------------------------------------------------------------------- 族注册
def _st(pid, name, kind, neutralize, direct=True, note=""):
    return Stage(id=pid, name=name, kind=kind, neutralize=neutralize,
                 directly_measurable=direct, note=note)


def _ax(aid, stage, question, levels, read, wired=""):
    return Axis(id=aid, stage=stage, question=question,
                levels=tuple(levels), read=read, wired=wired)


FAMILIES: Dict[str, StageFamily] = {}


def _register(f: StageFamily) -> None:
    FAMILIES[f.family] = f


# ---- gemm ----------------------------------------------------------------
_register(StageFamily(
    family="gemm",
    stages=(
        _st("launch", "发射与排空", "launch", "empty kernel 同 grid",
            note="hbird 实测 4.3us 平于 1..640 CTA；数千 CTA 后约 4.3ns/CTA"),
        _st("prologue", "首块装载（prologue）", "mem", "时间戳 slot0->slot1"),
        _st("kloop", "k-loop（mmac + 流水）", "compute", "时间戳 slot1->slot2"),
        _st("store", "C 写回（含暴露尾）", "mem",
            "时间戳 slot2->slot3 + 空 store 版"),
        _st("reduction", "split-K 归约（ksum）", "glue", "拆 env 单独计一个 burst"),
        _st("apack", "A 预打包（每次调用）", "mem", "prod - kernel 两臂同窗口",
            note="只在 prod 口径存在；kernel-only 里为 0"),
    ),
    axes=(
        _ax("block-tile", "kloop", "tile 多大最好",
            ("64x64", "128x128", "128x256", "256x128"),
            "拐点即最优；tile 变大而 L2 命中率下降说明到顶", "occupancy"),
        _ax("stage-depth", "kloop", "流水几级饱和", ("1", "2", "3", "4"),
            "3->4 无增益即流水饱和", "prefetch-depth"),
        _ax("a-path", "kloop", "A 走哪条路（全局->LDS 拷贝 vs 直读）",
            ("copy-lds", "global-frag", "reg-direct"),
            "hbird: 直读 L2 +176%、行主序直读 -20..44%，拷贝形态已最便宜"),
        _ax("b-cache-hint", "kloop", "B 的 cache 策略",
            ("default", "slc", "evict-first"),
            "hbird a6: -0.4%，落在臂自身散布内 => 关", "slc-policy"),
        _ax("wait-depth", "kloop", "body 等几个在飞 load",
            ("vmcnt(0)", "vmcnt(2)", "vmcnt(3)", "vmcnt(4)"),
            "收紧变慢=已最优；放松无变化=延迟已藏住"),
        _ax("split-k", "reduction", "切几刀",
            ("1", "2", "4", "6", "8", "stream-k"),
            "收益必须覆盖归约开销；M=128 down 最优是 6 不是 8", "latency.split_k_streamk"),
        _ax("occupancy", "launch", "每 CU 驻留几个 CTA", ("1", "2", "3"),
            "hbird: 丢第二个 CTA -6.5%、丢第三个 -27%；驻留由 LDS 定不是 VGPR",
            "occupancy"),
    ),
    priority=("block-tile", "stage-depth", "split-k"),
    traps=(
        "ncu 采样开销对短 kernel（<10us）失真大，改用 nsys 或加大重复",
        "split-K 结论必须绑定 M 档扫描，单点结论会被推翻",
        "tile x stage x 寄存器上限有交互，先做 3x3x3 小全因子再报单轴",
        "删除式消融会把「填充流水」的项误判为成本（hbird: 删 A LDS 读反而变慢）",
    ),
))

# ---- attention -----------------------------------------------------------
_register(StageFamily(
    family="attention",
    stages=(
        _st("launch", "发射", "launch", "empty kernel；decode batch=1 必查"),
        _st("qk", "QK^T", "compute", "时间戳 / 分块单测"),
        _st("softmax", "online softmax", "compute", "ncu 指令 mix 里 SFU+规约占比",
            direct=False, note="不能删，只能中性化（去掉重校正）"),
        _st("pv", "PV（权重 x V）", "compute", "时间戳"),
        _st("kv-load", "KV 读", "mem", "短 seq（驻 L2）vs 长 seq"),
        _st("mask", "mask 与跳块", "glue", "实际计算块数 / 理论必算块数"),
    ),
    axes=(
        _ax("q-tile", "qk", "Q 分块", ("64", "128", "256"),
            "decode 小 Q tile 减少冗余 KV 读"),
        _ax("kv-tile", "qk", "KV 分块", ("64", "128", "256"), "KV 重读次数"),
        _ax("softmax-form", "softmax", "两遍 vs online", ("two-pass", "online"),
            "两遍版多一次 KV 重读"),
        _ax("causal-skip", "mask", "因果跳块", ("off", "on"),
            "收益随 seq 增长（因果占比下降）"),
        _ax("kv-layout", "kv-load", "GQA 复制 vs 索引共享",
            ("replicate", "shared"),
            "复制版显存↑会压低可用 batch 上限，必须记"),
        _ax("kv-precision", "kv-load", "KV 精度",
            ("bf16", "fp8-e4m3", "fp8-e5m2"),
            "kernel 误差 + 端到端生成质量双层校验"),
    ),
    priority=("kv-load", "q-tile"),
    traps=("短 seq 时发射占比可能反超计算，先归因再优化",
           "KV 精度只报 kernel 误差不够，必须报端到端质量"),
))

# ---- elementwise / norm / quant / rope -----------------------------------
_register(StageFamily(
    family="elementwise",
    stages=(
        _st("launch", "发射", "launch", "empty kernel 同 grid；小张量是大头"),
        _st("load", "读", "mem", "只读版（不算、不写）"),
        _st("compute", "逐元素运算", "compute",
            "同访存模式、计算换 no-op",
            note="exp/sigmoid 走 SFU，与向量宽度耦合"),
        _st("store", "写", "mem", "只写版（不读、常数写）"),
        _st("reduce", "行内归约（norm 类）", "sync", "两遍 vs 单遍 Welford"),
    ),
    axes=(
        _ax("fusion-boundary", "launch", "融合到哪一层为止",
            ("all-fused", "split-1", "split-2", "split-all"),
            "画拆出衰减曲线；第一个拆出损失最大 = 融合主导", "fusion-boundary"),
        _ax("vector-width", "compute", "向量宽度", ("4B", "8B", "16B"),
            "16B 无增益即饱和；本仓 W12 已测 12B 步长 VM fault",
            "vmem-vector-width"),
        _ax("coalesce", "load", "布局是否合并", ("raw", "coalesced"),
            "看 sector 请求数，非合并的惩罚倍数", "layout-pack"),
        _ax("cache-hint", "load", "一次性数据的 cache 策略",
            ("default", "__ldg", "streaming"), "streaming 防污染 L2",
            "memory.cache_policy_glc_slc"),
        _ax("norm-pass", "reduce", "两遍 vs 单遍", ("two-pass", "welford"),
            "单遍省一次读但寄存器↑"),
    ),
    priority=("fusion-boundary", "vector-width"),
    traps=("融合消融的对照必须同一分配策略（池化 vs 临时分配会污染结论）",
           "小 kernel 的发射开销常被漏掉，batch 变小会出现反转"),
))

# ---- reduce / allreduce --------------------------------------------------
_register(StageFamily(
    family="reduce",
    stages=(
        _st("launch", "发射", "launch", "empty kernel；规约 kernel 极短，易漏"),
        _st("warp", "warp 内 shuffle", "sync", "层级时间分解（slot 打点）"),
        _st("smem", "smem 二级", "sync", "同上"),
        _st("global", "跨 block（原子 / 二次 kernel）", "sync", "同上"),
    ),
    axes=(
        _ax("reduction-level", "smem", "归约层次",
            ("warp-only", "warp+smem", "atomic-global"),
            "小规模单级够；跨 block 原子在大规模上惩罚重"),
        _ax("accum-precision", "warp", "累加精度", ("fp32", "bf16"),
            "成对报时间+误差"),
        _ax("vector-width", "warp", "向量宽度", ("scalar", "128b"), "指令数",
            "vmem-vector-width"),
        _ax("comm-algo", "global", "通信算法",
            ("ring", "tree", "one-shot", "two-shot"),
            "小消息 one-shot、大消息 ring"),
    ),
    priority=("reduction-level",),
    traps=("原子归并顺序不定 => run-to-run 抖动，固定种子并加大重复",
           "归约项占比 <5% 时停止消融（天花板太低）"),
))

# ---- moe -----------------------------------------------------------------
_register(StageFamily(
    family="moe",
    stages=(
        _st("launch", "发射（整层 n 个 kernel 的固定开销）", "launch",
            "empty kernel x 段数",
            note="本仓 layer_floor 已按 26us/段 x 6 段估过"),
        _st("gate", "gate / route（logits+softmax+topk）", "compute",
            "fused vs 逐 dispatch 两版"),
        _st("align", "align / permute（排序、分组、padding）", "glue",
            "排序 kernel 开销 vs 分组 GEMM 提速",
            note="align 尾部未初始化会读飞，先 pad_sorted_ids 并预填"),
        _st("gemm1", "分组 GEMM1（gate+up）", "compute",
            "拆段计时 / 换 dense 循环版"),
        _st("act", "SwiGLU（act_and_mul）", "compute",
            "融合进 GEMM1 epilogue vs 独立 kernel"),
        _st("gemm2", "分组 GEMM2（down，已乘 topk_w）", "compute", "拆段计时"),
        _st("combine", "combine / moe_sum", "glue",
            "独立 kernel vs 融进 GEMM2 epilogue"),
    ),
    axes=(
        _ax("expert-gemm-form", "gemm1", "分组 kernel vs 循环 dense",
            ("grouped", "loop-dense"), "端到端；循环版发射次数 x 专家数"),
        _ax("token-sort", "align", "排不排序", ("no-sort", "sort"),
            "净账可能为负，必须端到端"),
        _ax("capacity-factor", "align", "容量因子", ("1.0", "1.25", "1.5"),
            "吞吐 + drop 率成对报"),
        _ax("epilogue-fusion", "combine", "act/moe_sum 融不融",
            ("none", "act-fused", "moe_sum-fused", "both"),
            "只改 epilogue 不碰 MMAC；本仓已测 moe_sum 融合 12x 慢"),
        _ax("graph-replay", "launch", "单流 vs graph", ("eager", "graph"),
            "M=2048 graph ~1.6x；M=4096 中性"),
        _ax("expert-skew", "gemm2", "专家分布",
            ("uniform", "mild-skew", "real-trace"),
            "倾斜度扫描找收益区间，尾延迟看 P99"),
    ),
    priority=("epilogue-fusion", "expert-gemm-form", "graph-replay"),
    traps=("所有实验必须固定同一 token 分布 trace",
           "净账（排序开销 vs 分组提速）必须端到端，不能只看 kernel",
           "本仓 84 次 moe_sum = 42+42 非冗余，别当成重复可删"),
))

# ---- memory / copy -------------------------------------------------------
_register(StageFamily(
    family="memory",
    stages=(
        _st("launch", "发射", "launch", "empty kernel"),
        _st("read", "读", "mem", "只读版"),
        _st("write", "写", "mem", "只写版"),
    ),
    axes=(
        _ax("vector-width", "read", "向量宽度", ("4B", "8B", "16B"),
            "16B 饱和即停", "vmem-vector-width"),
        _ax("align", "read", "对齐", ("unaligned", "32B", "128B"),
            "对齐差的惩罚倍数"),
        _ax("grid-map", "launch", "grid 映射",
            ("linear", "row-block", "grid-tail"), "小张量 grid 不足", "grid-tail"),
    ),
    priority=("vector-width",),
    traps=("有效带宽 >85% 即到顶，别再微调访存",),
))


#: op-atlas family -> 本表 family。**没有映射的族返回 None，不编造分段**。
_OPS_DIR = Path(__file__).resolve().parent.parent

_ALIAS = {
    "linear-attn": "attention",
    "kv": "attention",
    "activation": "elementwise",
    "norm": "elementwise",
    "quant": "elementwise",
    "rope": "elementwise",
    "sampling": "reduce",
}


def family(name: str) -> Optional[StageFamily]:
    """按 op-atlas 的 family 名取分段定义；未定义返回 None。"""
    key = (name or "").strip().lower()
    return FAMILIES.get(_ALIAS.get(key, key))


def names() -> List[str]:
    return sorted(FAMILIES)


def unwired(registry_ids: Sequence[str] = (),
            surface_ids: Sequence[str] = ()) -> List[Dict[str, str]]:
    """哪些轴挂在不存在的方法/surfaces 上。空列表才是干净。

    纯函数：不读文件，调用方把 id 集合传进来（`method_registry.json` 与
    `surfaces.yaml` 的读取各有一处实现，这里不另起炉灶）。
    """
    known = set(registry_ids) | set(surface_ids)
    bad = []
    for fam in FAMILIES.values():
        for ax in fam.axes:
            if ax.wired and ax.wired not in known:
                bad.append({"family": fam.family, "axis": ax.id,
                            "wired": ax.wired})
    return bad


def coverage(atlas_families: Sequence[str]) -> Dict[str, Any]:
    """哪些 atlas 族有分段定义、哪些没有。`missing` 不许静默为空。"""
    covered, missing = [], []
    for f in atlas_families:
        (covered if family(f) else missing).append(f)
    return {"covered": covered, "missing": missing,
            "pct": round(len(covered) / max(len(atlas_families), 1) * 100, 1)}


# --------------------------------------------------------------------- 轴筛选
#: 一轮最多派几条轴。超过这个数，agent 会同时改多处、Δ 无法归属，
#: 而且单卡一次实验预算撑不住（本仓 loop.py 一轮约 3-6 分钟）。
MAX_AXES_PER_ROUND = 4


def select_axes(fam: StageFamily, *, bound: Optional[str] = None,
                surfaces: Sequence[str] = (), achieved_pct: Optional[float] = None,
                ceiling_hit: bool = False,
                limit: int = MAX_AXES_PER_ROUND) -> Dict[str, Any]:
    """按信号把一族轴裁成**这一轮该试的**，并说明砍掉的为什么。

    设计取舍（业主 2026-12-04）：**代码筛菜单，agent 做菜，代码验菜**。
    纯靠 agent 挑会漂（同一张卡两次给不同轴），纯靠代码挑落不了地
    （轴要变成变体，只有 agent 能写）。所以这里只做「排序 + 剪枝 + 给理由」，
    不产出变体，也不判定结果。

    返回 `keep`（按优先级排序，带理由）/ `drop`（带理由）/ `deferred`。
    """
    surf = set(x for x in surfaces if x)
    keep: List[Dict[str, Any]] = []
    drop: List[Dict[str, Any]] = []

    # 阶段级的剪枝：这个族里本卡根本用不到的段
    if bound == "memory" and achieved_pct is not None and achieved_pct >= 85.0:
        # 带宽已贴顶：访存类轴全部推后，先看发射与融合
        mem_stages = {s.id for s in fam.stages if s.kind == "mem"}
    else:
        mem_stages = set()

    order = {a: i for i, a in enumerate(fam.priority)}
    for ax in fam.axes:
        reasons: List[str] = []
        score = 100 - order.get(ax.id, 50)
        if ax.id in fam.priority:
            reasons.append("本族优先轴（第 %d 位）" % (order[ax.id] + 1))
        if ax.wired and ax.wired in surf:
            reasons.append("本卡攻击面命中 `%s`" % ax.wired)
            score += 20
        if bound == "compute" and ax.stage in ("kloop", "qk", "pv", "compute", "gemm1", "gemm2"):
            reasons.append("本卡判定为计算受限，该轴直接作用在计算段")
            score += 10
        if bound == "memory" and ax.stage in ("kv-load", "load", "read", "store", "apack"):
            reasons.append("本卡判定为访存受限，该轴直接作用在访存段")
            score += 10
        if ax.id in ("b-cache-hint", "prefetch-depth") and ceiling_hit:
            reasons.append("同类轴已证伪/已到顶，降权")
            score -= 60

        row = {"axis": ax.id, "stage": ax.stage, "question": ax.question,
               "levels": list(ax.levels), "read": ax.read,
               "wired": ax.wired, "score": score, "why": reasons}
        if score <= 40:
            row["why"] = reasons + ["分数低于阈值，本轮不派"]
            drop.append(row)
        elif ax.stage in mem_stages and achieved_pct is not None and achieved_pct >= 85.0:
            row["why"] = reasons + ["有效带宽已 %.1f%%（>=85%%），访存微调已到顶" % achieved_pct]
            drop.append(row)
        else:
            keep.append(row)

    keep.sort(key=lambda r: (-r["score"], r["axis"]))
    deferred: List[Dict[str, Any]] = []
    if limit and len(keep) > limit:
        for r in keep[limit:]:
            r["why"] = r["why"] + ["超出本轮轴数上限 %d，排到下一轮" % limit]
        deferred = keep[limit:]
        keep = keep[:limit]
    return {
        "family": fam.family,
        "keep": keep,
        "drop": drop,
        "deferred": deferred,
        "traps": list(fam.traps),
        "n_stages": len(fam.stages),
        "limit": limit,
    }


def render_menu(fam: StageFamily, picked: Dict[str, Any], card: str = "") -> str:
    """把 `select_axes` 的结果渲染成给 agent 的人读块（也进 prompt）。"""
    L: List[str] = []
    L.append("阶段（%d 段）：" % len(fam.stages))
    for s in fam.stages:
        tag = "" if s.directly_measurable else "（不可直接测，靠删除反推）"
        L.append("  - `%s` %s [%s]%s" % (s.id, s.name, s.kind, tag))
        if s.note:
            L.append("      注：%s" % s.note)
    L.append("")
    L.append("本轮该试的轴（%d 条，已按本卡信号排序）：" % len(picked["keep"]))
    for r in picked["keep"]:
        L.append("  - `%s`（阶段 `%s`）：%s" % (r["axis"], r["stage"], r["question"]))
        L.append("      档位：%s" % " / ".join(r["levels"]))
        L.append("      判读：%s" % r["read"])
        if r["why"]:
            L.append("      为什么选它：%s" % "；".join(r["why"]))
    if picked.get("deferred"):
        L.append("")
        L.append("排到下一轮（%d 条）：%s"
                 % (len(picked["deferred"]),
                    "、".join("`%s`" % r["axis"] for r in picked["deferred"])))
    if picked["drop"]:
        L.append("")
        L.append("本轮不派（%d 条，附理由）：" % len(picked["drop"]))
        for r in picked["drop"]:
            L.append("  - `%s`：%s" % (r["axis"], "；".join(r["why"])))
    if fam.traps:
        L.append("")
        L.append("本族的坑：")
        for t in fam.traps:
            L.append("  - %s" % t)
    return "\n".join(L)


# --------------------------------------------------------------------- prompt
def attribution_prompt(card: str, fam: StageFamily, picked: Dict[str, Any]) -> str:
    """把筛好的菜单渲染成给 agent 的 prompt（模板 `prompts/attribution.txt`）。

    与 `ablate.ablate_prompt` 同一渲染器（严格模式）：缺键抛错，不静默变空串。
    """
    # 必须用**严格**渲染器（instrument/render.py）：宽松版缺键会静默变空串，
    # 而这些文本是喂给被测 agent 的 prompt —— 少一行就是改 benchmark。
    _render = __import__("importlib").util.spec_from_file_location(
        "_attr_render", str(_OPS_DIR / "instrument" / "render.py"))
    _m = __import__("importlib").util.module_from_spec(_render)
    _render.loader.exec_module(_m)

    card_name = Path(card).name if card else ""
    return _m.render(
        "attribution",
        family=fam.family,
        card_suffix=("：" + card_name) if card_name else "",
        menu=render_menu(fam, picked, card_name),
    )


def prompt_from_signals(card: str, family_name: str, *,
                        bound: Optional[str] = None,
                        surfaces: Sequence[str] = (),
                        achieved_pct: Optional[float] = None,
                        ceiling_hit: bool = False,
                        limit: int = MAX_AXES_PER_ROUND) -> Dict[str, Any]:
    """一步到位：族名 + 信号 -> {picked, prompt}。族未定义时**不编造**，返回 None。"""
    fam = family(family_name)
    if fam is None:
        return {"ok": False, "reason": "family_not_defined",
                "family": family_name,
                "known": names(),
                "detail": "op-atlas 的 family=%r 还没有阶段定义" % family_name}
    picked = select_axes(fam, bound=bound, surfaces=surfaces,
                         achieved_pct=achieved_pct, ceiling_hit=ceiling_hit,
                         limit=limit)
    return {"ok": True, "family": fam.family, "picked": picked,
            "prompt": attribution_prompt(card, fam, picked)}
