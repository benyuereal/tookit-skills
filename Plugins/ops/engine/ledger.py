# -*- coding: utf-8 -*-
"""ledger —— 记账：候选计划、判死/停滞流水、overlay 与进度文件。

## 为什么单独一个模块

`scripts/advance.py` 原来的 1058 行里混着三种东西：
  ① **纯数据结构与纯函数**（Cand/Top、parse_gain、replan、ledger_cites）
  ② 读写运行时文件的记账动作（runs/loop/*.jsonl、overlay、progress.json）
  ③ 编排骨架（advance 的 while 轮次、子进程调 loop.py、stop 判据）

①② 与「谁在跑编排」无关：`explore --apply` 也要写 overlay，
`check_diagnosis` 也要读流水，测试也要独立验证 replan 的七个分支。
把它们留在 advance.py 里，等于逼着每个消费者 import 一个有子进程、
有 GPU 假设、有 1000 行的编排器。这里只装 ①②，③ 留在 scripts/advance.py
（原因见该文件 advance 的注释：它读模块级 SURFACES_PATH，测试用
monkeypatch 改的就是那个名字，搬走会让补丁静默失效）。

## 一条纪律

本模块**不产生判定**：decision 是 loop.py 写的，这里只读；replan 是编排策略，
它只按 EV 数值和 ledger 里已有的 verdict 做决定，绝不重算显著性。
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

# advance 自己的进度文件（loop.py 写 runs/loop/，advance 写 runs/advance/）。
# **不写卡片**：写范围禁止碰任何 cards，所以 stage 只能落在运行时目录里。
ADVANCE_DIR = "advance"

# overlay 是「自动生成的候选」唯一合法的登记处（loop.py 只读合并它）。
FORGE_OVERLAY = "overlay.yaml"

# 阶段是有序的；「stage 前进」= 索引只增不减（blocked/stopped 是终态另算）。
STAGES = ("idle", "planned", "gated", "ran", "judged", "recorded", "replanned")
TERMINAL = ("blocked", "stopped")


# ---------------------------------------------------------------- 数据结构

@dataclass
class Cand:
    """一个候选（来自 candidates.yaml + surfaces.yaml 的排序附加信息）。"""
    id: str
    direction: str
    ev: float
    priority: int = 99
    surface: dict = None
    precondition_check: str = None
    variant: str = None
    raw: dict = None


class RejectedList(list):
    """rejected 列表。带上 ledger，使 `ledger_cites(rejected, prev)` 保持 2 参签名。"""

    def __init__(self, items=(), ledger=None):
        super().__init__(items)
        self.ledger = ledger


class Top(list):
    """top-N 计划。保留 `.rejected` / `.ledger`，与 §6.3 的伪代码对齐。"""

    def __init__(self, items=(), rejected=None, ledger=None):
        super().__init__(items)
        if isinstance(rejected, RejectedList):
            self.rejected = rejected
        else:
            self.rejected = RejectedList(rejected or [], ledger=ledger)
        self.ledger = ledger


class RecordView:
    """**只读的 dict 兼容层**：类型化记录对象仍然可以按旧方式 `r["key"]` 读。

    ## 为什么需要它（而不是「全仓改成属性访问」）

    这些返回值的读侧有三类：
      ① 本模块内部（可以随意改）；
      ② `scripts/advance.py` 的编排（可以改）；
      ③ **测试与外部脚本**（`tests/test_advance.py` 的 7 条 replan 分支用例
         就是 `r["action"]`）。

    业主的硬约束是「不许为让测试通过而改测试期望值」——**期望值**不改，
    也不去改动别人正在并行编辑的测试文件。方法：类作为内存表示（属性访问
    是推荐写法、有 IDE 补全与拼写检查），同时实现 Mapping 的读协议
    保旧代码不破。`to_dict()` 才是**序列化契约**，`__getitem__` 只是读取别名。

    子类必须实现 `to_dict()`；这里的所有读协议都委托给它，因此
    **不存在第二份字段映射**（加字段只需改 `to_dict` 与 dataclass 两处，
    而不是「属性 + `__getitem__` + `get` + `keys`」四处）。
    """

    def to_dict(self) -> dict:  # pragma: no cover - 抽象，子类实现
        raise NotImplementedError

    # ---- 只读 Mapping 协议（全部委托 to_dict，单一真源）----
    def __getitem__(self, key):
        return self.to_dict()[key]

    def get(self, key, default=None):
        return self.to_dict().get(key, default)

    def keys(self):
        return self.to_dict().keys()

    def items(self):
        return self.to_dict().items()

    def values(self):
        return self.to_dict().values()

    def __iter__(self):
        return iter(self.to_dict())

    def __len__(self):
        return len(self.to_dict())

    def __contains__(self, key):
        return key in self.to_dict()

    def __eq__(self, other):
        """与旧 dict 比较时按序列化形状比（测试夹具 `r == {...}` 兼容）。"""
        if isinstance(other, dict):
            return self.to_dict() == other
        if isinstance(other, RecordView):
            return self.to_dict() == other.to_dict()
        return NotImplemented

    __hash__ = None                      # 可变视图不做键


# ---------------------------------------------------------------- 读流水

def read_records(card):
    """读 `runs/loop/*.jsonl` —— 只读 loop.py 的产出，不产生任何判定。

    只扫顶层（不进 `noise/`）：噪声记录已被 loop.py 隔离，把它们算进
    「上一轮跑了什么」会让 replan 按一次没形成决策的测量改路线。
    """
    out = []
    d = Path(card) / "runs" / "loop"
    if not d.is_dir():
        return out
    for f in sorted(d.glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


@dataclass
class Judgement(RecordView):
    """`judge()` 的返回：本轮账本新增记录的主判定。

    ## 为什么从裸 dict 改成类（2026-12-04 业主指出）

    `scripts/advance.py` 的 `run_advance` 用 `j["decision"]` 取值，测试也这么
    读。这个形状只有一个生产者（`judge`），但**两个模块消费**（编排 + 测试），
    且 `decision` 为 `None` 是合法值（「本轮没有新增记录」）—— 用 `.get()` 读取
    时，「字段拼错」和「值为 None」无法区分。属性访问 + 默认值把这两种情况分开。

    ## 字段语义
      decision  本轮最后一条新增记录的 decision；没有新增记录时为 None
      records   本轮新增的全部记录（**原样保留**，供报告/审计）
      reason    「为什么是这个判定」的一句话（人读；不是机器判据）
    """
    decision: str = None
    records: list = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict:
        """**逐字节等价的序列化**（键顺序 decision / records / reason）。"""
        return {"decision": self.decision, "records": self.records,
                "reason": self.reason}


def judge(card, before_len) -> Judgement:
    """从 loop.py 的产出里读 decision。**不自己算显著性、不重判。**

    loop.py 在一个 tag 下会为每个 variant×shape 各写一条记录；这里取本轮新增
    记录的最后一条为主判定，并原样保留全部记录供报告。
    """
    recs = read_records(card)
    new = recs[before_len:]
    if not new:
        return Judgement(decision=None, records=[], reason="本轮没有新增记录")
    return Judgement(decision=new[-1].get("decision"), records=new,
                     reason="读自 runs/loop")


def confirm_record(card, before_len):
    """确认 loop.py 的 append 真的落盘了（advance 只确认，不代写）。"""
    recs = read_records(card)
    new = recs[before_len:]
    return len(new) > 0, new


# ---------------------------------------------------------------- plan

def parse_gain(text):
    """把 surfaces.yaml 的 `expected_gain` 文本解析成一个 0..1 的**代理值**。

    这是 plan 的**简化版**（完整 EV 归 plan.py，后续阶段）。它不是 EV：
    只用于排序与 replan 的塌缩判据。取值口径写死如下，避免「凭感觉」：
      20~60%  → 区间中点 0.40
      ≤15%    → 上界 0.15
      ≈0      → 0.0
      约 2×   → 1.0（2 倍加速 = 收益 100%）
    """
    if not text:
        return 0.0
    s = str(text)
    m = re.search(r"(\d+(?:\.\d+)?)\s*[~～\-]\s*(\d+(?:\.\d+)?)\s*%", s)
    if m:
        return (float(m.group(1)) + float(m.group(2))) / 2.0 / 100.0
    m = re.search(r"约\s*(\d+(?:\.\d+)?)\s*[×x]", s)
    if m:
        return max(0.0, float(m.group(1)) - 1.0)
    m = re.search(r"[≤<=]\s*(\d+(?:\.\d+)?)\s*%", s)
    if m:
        return float(m.group(1)) / 100.0
    m = re.search(r"(\d+(?:\.\d+)?)\s*%", s)
    if m:
        return float(m.group(1)) / 100.0
    return 0.0


def sweep_key(cid):
    """同一批 sweep 的变体共享同一前缀：auto-<template>-h<H>-t<N>-v<M> → 去掉末段。"""
    m = re.match(r"^(auto-[a-z0-9]+-h\d+)-t\d+-v\d+$", str(cid))
    return m.group(1) if m else None


def build_plan(cands, surfaces, ledger=None):
    """候选队列 + surfaces.yaml → top3（可能因 sweep 兄弟而多于 3）。

    排序只按 `expected_gain` 解析出的代理值（简化版，不做完整 EV）。
    只挑 pending 候选：loop.py 的登记门要求候选在队列里，plan 不越权发明候选。

    `cands` / `surfaces` 由调用方传进来（而不是在这里读文件）：
    调用方持有「从哪读」的知识（比如测试会 monkeypatch 路径常量），
    读文件的方式一换，这里不用动。
    """
    surf = {str(s["id"]): s for s in (surfaces or []) if isinstance(s, dict) and s.get("id")}
    items = []
    for c in cands.get("candidates") or []:
        if not isinstance(c, dict):
            continue
        if str(c.get("status") or "pending") != "pending":
            continue
        d = str(c.get("direction") or "")
        s = surf.get(d) or {}
        if isinstance(c.get("ev"), (int, float)):
            ev = float(c["ev"])
        else:
            ev = parse_gain(s.get("expected_gain"))
        items.append(Cand(
            id=str(c.get("id") or "?"), direction=d, ev=ev,
            priority=int(c.get("priority") or 99), surface=s,
            precondition_check=s.get("precondition_check"),
            variant=c.get("variant"), raw=c))
    items.sort(key=lambda x: (-x.ev, x.priority, x.id))
    # top3 是「一次跑几个**不同方向**」的上限，但同一次 sweep 出来的兄弟变体
    # 必须整组一起跑 —— 它们共用一次 base 测量才可比，被截断的那组就白生成了。
    # 判据：id 前缀相同（auto-<template>-h<H>-）即视为同一批 sweep。
    top = items[:3]
    seen = {sweep_key(c.id) for c in top}
    for c in items[3:]:
        k = sweep_key(c.id)
        if k and k in seen:
            top.append(c)
    rejected = RejectedList(items[3:], ledger=ledger)
    return Top(top, rejected=rejected, ledger=ledger)


@dataclass(eq=False)
class Citation(RecordView):
    """「新 top1 为什么要换向」引用的上轮 verdict（`ledger_cites` 的返回值）。

    ## 为什么从裸 dict 改成类（2026-12-04 业主指出）

    这个形状在 `replan()` 里被造一次、在 `run_advance` 的报告与自检里被读
    多次，字段名靠约定。三个字段里 `card` / `ts` **在候选自带 `cites` 的
    情况下就是 None**（见 `ledger_cites` 的两条来源），读侧要自己兜底。

    序列化是**对外契约**：`to_dict()` 的键顺序与改类之前完全一致
    （`json.dumps` 逐字节相同，见 tests/test_ledger_types.py）。

    ## 字段语义
      tag      被引用的候选 id
      verdict  上轮判定（`cited-by-candidate` = 候选自己写的理由，
               否则是 runs/loop 记录里的 verdict/decision）
      card     记录所属卡名；来源是候选自带 cites 时为 None
      ts       记录时间戳；来源是候选自带 cites 时为 None
    """
    tag: str
    verdict: str
    card: str = None
    ts: str = None
    #: 旧实现的**两个来源键序不同**（这不是笔误，json.dumps 的输出逐字节不同）：
    #:   · 候选自带 cites → tag, verdict, card, ts
    #:   · runs/loop 记录 → card, ts, tag, verdict
    #: 序列化契约要求逐字节等价，所以把来源键序一起带上。
    _order: tuple = field(default=("tag", "verdict", "card", "ts"),
                          repr=False, compare=False)

    @classmethod
    def from_ledger(cls, card, ts, tag, verdict) -> "Citation":
        """来源 = runs/loop 记录（旧实现的键序是 card/ts/tag/verdict）。"""
        return cls(tag=tag, verdict=verdict, card=card, ts=ts,
                   _order=("card", "ts", "tag", "verdict"))

    @classmethod
    def from_dict(cls, doc):
        """从旧形状的 dict 读回来（历史数据/测试夹具兼容）。读不懂返回 None。

        **保留原 dict 的键序**：再次 `to_dict()` 时逐字节还原。
        """
        if not isinstance(doc, dict):
            return None
        tag = doc.get("tag")
        if tag is None:
            return None
        return cls(tag=str(tag), verdict=str(doc.get("verdict") or ""),
                   card=doc.get("card"), ts=doc.get("ts"),
                   _order=tuple(doc.keys()))

    def to_dict(self) -> dict:
        """**逐字节等价的序列化**（键顺序沿用旧实现的两个来源）。"""
        vals = {"tag": self.tag, "verdict": self.verdict,
                "card": self.card, "ts": self.ts}
        return {k: vals[k] for k in self._order}


@dataclass(eq=False)
class ReplanDecision(RecordView):
    """`replan()` 的返回值（§6.3 防 EV 塌缩）。

    ## 为什么从裸 dict 改成类（2026-12-04 业主指出）

    `README`/编排器/自检都读 `result["action"]` 与 `result["reason"]`，
    拼错 `"acton"` 不会报错、只会让 `action` 变成 `None` 再被判成「未知动作」。
    五个分支（STOP×3 / CONTINUE_SAME / STALLED / CONTINUE_SWITCH）各写一份
    dict，字段集**不一致**（只有 CONTINUE_SWITCH 有 `cited`）—— 这正是
    类型化最有价值的地方：默认值把「没有引用」写成 `cited=None`。

    ## 关键约束：`to_dict()` 必须与改类之前逐字节相同

    `run_advance` 的 `report["replan"]` 与 `--json` 输出是**对外契约**。
    键顺序固定为 `action / reason`，且 **只有 CONTINUE_SWITCH 才出现
    `cited` 键**（旧 dict 的形状就是这样，见 tests/test_ledger_types.py 的
    逐字节对比）。加键会让下游 `==` 断言与 JSON 快照全部变化。
    """
    action: str
    reason: str
    cited: Citation = None

    @classmethod
    def from_dict(cls, doc):
        """从旧形状的 dict 读回来（历史报告/测试夹具兼容）。读不懂返回 None。"""
        if not isinstance(doc, dict):
            return None
        action = doc.get("action")
        if action is None:
            return None
        return cls(action=str(action), reason=str(doc.get("reason") or ""),
                   cited=Citation.from_dict(doc.get("cited")))

    def to_dict(self) -> dict:
        """**逐字节等价的序列化**（键顺序与旧 dict 完全相同）。

        - `action` / `reason` 恒在；
        - `cited` **只在 CONTINUE_SWITCH 分支存在**（旧实现只有那一个分支
          往 dict 里放了 cited）。其余分支不得凭空多一个 `"cited": null` ——
          那会改变 `json.dumps` 的输出与下游 `==` 断言。
        """
        d = {"action": self.action, "reason": self.reason}
        if self.action == self._SWITCH:
            d["cited"] = self.cited.to_dict() if self.cited is not None else None
        return d

    #: 唯一带 citation 的分支名（与 §6.3 的分支一一对应）
    _SWITCH = "CONTINUE_SWITCH"

    @property
    def should_stop(self) -> bool:
        """编排器是否该停（`action == "STOP"`）。"""
        return self.action == "STOP"

    @property
    def is_switch(self) -> bool:
        """是否换向（`CONTINUE_SWITCH`，此时才可能有 citation）。"""
        return self.action == self._SWITCH

    @property
    def is_stalled(self) -> bool:
        """是否判抖动（`STALLED`：不换向，沿用当前方向再跑一轮）。"""
        return self.action == "STALLED"


def ledger_cites(rejected, prev, ledger=None):
    """新 top1 的取舍必须引用上一轮 verdict。返回 `Citation` 或 None。

    两个来源：
      1. rejected 条目显式 `cites` 了 prev.id（候选自己写的理由）
      2. ledger（runs/loop 记录）里存在 prev.id 的 verdict（机器记录）
    """
    pid = getattr(prev, "id", None) or (prev.get("id") if isinstance(prev, dict) else None)
    if not pid:
        return None
    ledger = ledger if ledger is not None else getattr(rejected, "ledger", None)

    for item in rejected or []:
        raw = getattr(item, "raw", None) or {}
        cites = raw.get("cites") or []
        if pid in [str(x) for x in cites]:
            return Citation(tag=pid, verdict="cited-by-candidate")

    for r in ledger or []:
        if r.get("tag") == pid or r.get("candidate") == pid:
            verdict = r.get("verdict") or r.get("decision")
            if verdict:
                return Citation.from_ledger(card=r.get("card"), ts=r.get("ts"),
                                            tag=pid, verdict=verdict)
    return None


def replan(prev_top, new_top, ledger=None) -> ReplanDecision:
    """§6.3 防 EV 塌缩。**逐条照实现**，分支顺序不能改。"""
    if not new_top:
        return ReplanDecision(action="STOP", reason="无可挖方向")
    if new_top[0].ev < 0.30:
        return ReplanDecision(action="STOP", reason="EV 塌缩到 0.3 以下")
    # prev_top 为空时「掉一半」无从比（与上一轮不可比），按不塌缩处理；
    # 直接跳过该判据而不是抛 IndexError——编排器不能因为数据稀疏就崩。
    if prev_top and new_top[0].ev < 0.5 * prev_top[0].ev:
        return ReplanDecision(action="STOP", reason="EV 掉了一半以上")
    if prev_top and prev_top[0].id == new_top[0].id:
        return ReplanDecision(action="CONTINUE_SAME", reason="top1 未变")
    # 只有 1 个候选时不存在「拉开差距」的问题（没有第二名可比）。
    if len(new_top) >= 2 and new_top[0].ev < 1.5 * new_top[1].ev:
        return ReplanDecision(action="STALLED", reason="没拉开差距，可能是抖动")
    cited = ledger_cites(new_top.rejected, prev_top[0] if prev_top else Cand("?", "", 0.0),
                         ledger)
    return ReplanDecision(action="CONTINUE_SWITCH", reason="换向", cited=cited)


# ---------------------------------------------------------------- overlay

#: 方向 id → 人读说明（只用于登记时补 statement；**id 必须来自 surfaces.yaml**）
_DIRECTION_STATEMENT = {
    "occupancy": "并行度与驻留：CTA 填不满 CU，或每 CU 驻留 CTA 不足",
    "grid-tail": "grid 规模不整除 CU，尾轮有 CTA 空转",
    "prefetch-depth": "流水深度：预取不够，延迟掩盖不足",
    "barrier-width": "同步宽度：跨 lane/wave 的等待代价",
    "layout-pack": "布局与对齐：向量化宽度、stride 对齐",
    "table-miss": "是否命中库的调优表（换库/换档位）",
    "fusion-boundary": "融合边界：段间是否真的省了 HBM 往返",
    "precision-drop": "精度路径：能否换更快的精度",
    "split-k": "K 轴切分（只在 K 够长时成立）",
    "gather-path": "间接访问的地址分布（gather/scatter）",
    "lds-read-form": "LDS 读形态：bank 冲突与读带宽",
    "lsd-read-form": "LDS 读形态（别名）",
    "cross-lane-fold": "跨 lane 归约的折叠",
    "epilogue-expansion": "epilogue 展开与写回形态",
    "vmem-vector-width": "VMEM 向量宽度",
    "slc-policy": "SLC 策略（已证伪，仅留档）",
    "mls-path": "MLS 模板路径",
    "prefetch-depth-isa": "ISA 级预取深度",
}


def register_directions(card, direction_ids) -> list:
    """把方向 id 登记进卡的 `candidates.yaml::directions` 段（幂等）。

    ## 为什么必须自动登记（2026-12-04）

    `loop.py run` 的校验是「候选的 direction 必须在卡自己的 directions 段里」，
    而 bootstrap 建的卡只有 `baseline` 一个方向。于是 explore 出的题
    **永远跑不了** —— 实测连撞两次：
        「候选 X 的 direction=occupancy 不在 directions 段里（拼错？）」
        「候选 X 的 direction=memory-path 不在 directions 段里」

    这与 `propose` 的 action_class 词表不一致是同一类病：
    **生成器产的东西，消费方不认**。

    ## 边界

      · 只登记**候选真的用到的**方向（不是把 surfaces 全抄一遍 ——
        那会让方向预算分母虚高）；
      · `status: open` —— 方向是「待探索的面」，不是结论；
      · 幂等：已存在就不动（不覆盖 refutes 计数）。

    返回**本次新登记**的 id 列表（空 = 没新增）。
    """
    from pathlib import Path as _P
    want = [str(d).strip() for d in (direction_ids or []) if str(d or "").strip()]
    if not want:
        return []
    cp = _P(str(card)) / "candidates.yaml"
    if not cp.is_file():
        return []
    try:
        import yaml
        doc = yaml.safe_load(cp.read_text(encoding="utf-8")) or {}
    except (OSError, ValueError, ImportError):
        return []
    if not isinstance(doc, dict):
        return []
    dirs = doc.get("directions")
    if not isinstance(dirs, list):
        dirs = doc["directions"] = []
    have = {str(x.get("id")) for x in dirs if isinstance(x, dict)}
    added = []
    for d in want:
        if d in have:
            continue
        dirs.append({"id": d,
                     "statement": _DIRECTION_STATEMENT.get(
                         d, "（未登记说明的攻击面）"),
                     "status": "open", "refutes": 0})
        added.append(d)
    if not added:
        return []
    try:
        import yaml
        cp.write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False),
                      encoding="utf-8")
    except (OSError, ImportError):
        return []
    return added


def write_overlay(card, entries):
    """把生成的候选写进 runs/advance/overlay.yaml（**只新增，不覆盖**）。

    loop.py 的 `load_candidates` 会合并它，并拒绝同 id 冲突。
    这里也做一次同 id 检查：两次生成同名变体时应当停下，而不是让第二次静默赢。
    """
    import sys
    card_io = _card()
    import yaml
    d = Path(card) / "runs" / ADVANCE_DIR
    d.mkdir(parents=True, exist_ok=True)
    f = d / FORGE_OVERLAY
    cur = {"candidates": []}
    if f.is_file():
        cur = card_io.read_yaml(f, {}) or {"candidates": []}
    have = {c.get("id") for c in cur.get("candidates") or [] if isinstance(c, dict)}
    for e in entries:
        if e["id"] in have:
            raise SystemExit(
                "overlay 已存在候选 %r。**不覆盖**：同名变体两次生成会让"
                "「这轮到底测的是哪个实现」无法回答。" % e["id"])
        cur.setdefault("candidates", []).append(e)
        have.add(e["id"])
    f.write_text(yaml.safe_dump(cur, allow_unicode=True, sort_keys=False),
                 encoding="utf-8")
    return f


def overlay_ids(card):
    """overlay 里已登记的候选 id（用于「别再生成一遍」）。"""
    card_io = _card()
    f = Path(card) / "runs" / ADVANCE_DIR / FORGE_OVERLAY
    if not f.is_file():
        return set()
    d = card_io.read_yaml(f, {})
    return {c.get("id") for c in d.get("candidates") or [] if isinstance(c, dict)}


# ---------------------------------------------------------------- progress

def progress_path(card):
    return Path(card) / "runs" / ADVANCE_DIR / "progress.json"


@dataclass
class BudgetSpend:
    """**跨会话**的预算账（2026-12-04，断点续传的记账层）。

    ## 为什么需要它（业主：「端点续传，不能每次都从最开始驱动引擎」）

    现在 `OPBENCH_DEADLINE_TS` 是 harness **单次注入**的绝对时间戳：
    第 2 次会话拿到的是一个**新的** deadline，引擎只知道「这次还剩多少」，
    **不知道历史上已经花了多少**。于是：
      · 无法判断「这张卡总共给了 900s×3，已用 2000s」
      · 重新起会话时不知道该不该继续
      · 报告里也说不出「这条结论花了多少预算换来」

    这个类只记**事实**（每次会话花了多少秒、多少次），不猜「还剩多少」——
    剩余由调用方用 total_budget_s - spent_s 算，且 total 未知（None）时
    不假装知道（返回 None 而不是 0）。

    ## 字段语义

      sessions         第几次会话（从 1 起）
      spent_s          累计**已用**秒数（含所有会话）
      total_budget_s   业主/题面给的总预算；None = 未知，不许瞎设
      last_at          最后一次会话的结束时间（人读/排期用）
    """
    sessions: int = 0
    spent_s: float = 0.0
    total_budget_s: float = None
    last_at: str = ""

    @classmethod
    def from_doc(cls, doc) -> "BudgetSpend":
        """从 progress.json 的字段构造。**读不懂就是 0/None，不抛**。"""
        if not isinstance(doc, dict):
            return cls()
        def _num(v):
            try:
                return float(v) if v is not None and not isinstance(v, bool) else None
            except (TypeError, ValueError):
                return None
        try:
            n = int(doc.get("sessions") or 0)
        except (TypeError, ValueError):
            n = 0
        return cls(sessions=max(0, n),
                   spent_s=max(0.0, _num(doc.get("spent_s")) or 0.0),
                   total_budget_s=_num(doc.get("total_budget_s")),
                   last_at=str(doc.get("last_at") or ""))

    def to_doc(self) -> dict:
        """写回 progress.json 的字段（**字段名与旧文件兼容**：旧文件没这几个键，
        读时按 0/None 处理，所以加字段不会破坏已有 progress.json）。"""
        return {"sessions": self.sessions, "spent_s": round(self.spent_s, 1),
                "total_budget_s": self.total_budget_s, "last_at": self.last_at}

    @property
    def remaining_s(self):
        """还剩多少秒。**total 未知就返回 None**（不假装知道）。"""
        if self.total_budget_s is None:
            return None
        return max(0.0, float(self.total_budget_s) - float(self.spent_s))

    def add_session(self, spent_s, total_budget_s=None) -> "BudgetSpend":
        """记一次会话的消耗（原地更新并返回 self，便于链式）。

        `total_budget_s=None` 表示**这次不知道总预算**，此时**保留已有的值**
        （不是抹成 None）。理由：第 1 次会话业主给了 2700s，第 2 次会话没重新
        指定 —— 总预算没变，不该因为没传就丢信息。
        """
        try:
            self.spent_s += max(0.0, float(spent_s or 0.0))
        except (TypeError, ValueError):
            pass
        self.sessions += 1
        if total_budget_s is not None:
            try:
                self.total_budget_s = float(total_budget_s)
            except (TypeError, ValueError):
                pass
        self.last_at = time.strftime("%Y-%m-%dT%H:%M:%S")
        return self

    def describe(self) -> str:
        """一行摘要（status/报告用）。total 未知时明说，不编。"""
        if self.total_budget_s is None:
            return ("预算  已用 %.0fs / %d 次会话（总预算未知）"
                    % (self.spent_s, self.sessions))
        return ("预算  已用 %.0fs / %.0fs（剩 %.0fs）· %d 次会话"
                % (self.spent_s, self.total_budget_s, self.remaining_s,
                   self.sessions))


def load_progress(card):
    p = progress_path(card)
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(d, dict):
            return d
    except (OSError, ValueError):
        pass
    return {"card": Path(card).name, "round": 0, "stage": "idle",
            "since": time.strftime("%Y-%m-%dT%H:%M:%S"), "history": []}


def load_budget(card) -> BudgetSpend:
    """读跨会话预算账（`progress.json` 的 **`budget` 嵌套字段**）。没有就是 0/None。

    注意：传进去的必须是 `doc["budget"]` 这一层，不是整个 progress doc ——
    两者字段完全不同（progress 有 card/round/stage/history），
    直接把整个 doc 喂给 `BudgetSpend.from_doc` 会静默读成 0/None（实测踩过）。
    """
    return BudgetSpend.from_doc((load_progress(card) or {}).get("budget"))


def save_budget(card, spend: BudgetSpend) -> None:
    """把预算账写回 progress.json（**保留其它字段**，不覆盖 round/stage/history）。

    注意：读的是**磁盘上**的 progress.json 再合并，所以调用方必须先
    `load_budget` → 修改 → `save_budget`（不要用旧的 BudgetSpend 对象反复写，
    否则会把中间的其他会话记录覆盖掉 —— 这是并发下的已知取舍：
    预算记账不是强一致需求，宁可丢一次也不要写坏 progress.json）。
    """
    state = load_progress(card)
    state["budget"] = spend.to_doc()
    save_progress(card, state)


def track_spend(card, spent_s, total_budget_s=None) -> BudgetSpend:
    """把**这次会话花掉的秒数**累计进卡上的预算账（读 → 加 → 写）。

    为什么叫 track 不是 record：它维护的是一本**长期账**（跨会话累计），
    每次调用都是「在已有账上加一笔」，不是产生一条独立记录。

    这是 `BudgetSpend.add_session()` 的**落盘版**：`add_session` 只改内存对象，
    这个函数负责「从磁盘读出来、加上去、写回去」，避免调用方自己拼顺序
    （实测踩过：先 `load` 再 `save` 一个旧对象，会把中间别的会话的记录覆盖掉）。

    `total_budget_s` 只在**已知**时传。不传就沿用磁盘上已有的值
    （第 2 次会话没重新指定总预算，不代表总预算变成了未知）。

    返回累计后的 `BudgetSpend`（已落盘）。
    """
    spend = load_budget(card)
    spend.add_session(spent_s, total_budget_s=total_budget_s)
    save_budget(card, spend)
    return spend


def save_progress(card, state):
    p = progress_path(card)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def advance_stage(state, stage):
    """stage 只许前进（终态除外）。返回是否真的前进。"""
    cur = state.get("stage") or "idle"
    if cur in TERMINAL:
        return False
    if stage in TERMINAL:
        state["stage"] = stage
        return True
    if cur in STAGES and stage in STAGES and STAGES.index(stage) > STAGES.index(cur):
        state["stage"] = stage
        return True
    return False


# ---------------------------------------------------------------- 内部

def _card():
    """按路径加载 card 模块（见 engine/loop.py::_engine 的说明）。"""
    import sys
    key = "_ops_engine_card"
    if key in sys.modules:
        return sys.modules[key]
    import importlib.util
    spec = importlib.util.spec_from_file_location(key, str(Path(__file__).resolve().parent / "card.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- 迭代台账

#: verdict → 决策词（scorecard.py::ledger_rounds 只认这三个词）
_DECISION = {"KEEP": "adopt", "REVERT": "refute", "NEUTRAL": "stalled",
             "NO_WORK": "stalled", "INVALID_NOOP": "stalled",
             "TAMPERED": "refute", "REFUTED": "refute"}


_REPO_ROOT = Path(__file__).resolve().parents[3]


def _real_card_dir(card_dir):
    """workspace 副本路径 → **主仓**卡路径（DISPATCH-14 §1）。

    为什么必须映射：scorecard 的 D4 只读 `<repo>/Plugins/ops/skills/<卡>/ledger.md`；
    iterate/orchestrator 的 `card` 都是 workspace 里的副本，直接写等于没写
    （2026-11-30 实测：ledger 有内容，D4 仍是 4 —— 「两处记账」第 4 次）。

    只在「目录名形如 op-* 且主仓存在同名卡」时映射，否则原样返回。
    """
    if card_dir is None:
        return None
    p = Path(str(card_dir)).resolve()
    if not (p.name.startswith("op-") and (p / "contract.yaml").is_file()):
        return p
    # ① workspace 布局：<repo>/.artifacts/<...>/workspace/Plugins/ops/skills/<卡>
    #    `.artifacts` 之前那段就是真仓库根 —— 这条不依赖 `__file__`
    #    （副本里 __file__ 也指向副本，按它算根会算回副本自己，实测无效）。
    sp = str(p)
    if "/.artifacts/" in sp:
        root = Path(sp.split("/.artifacts/")[0])
        real = root / "Plugins" / "ops" / "skills" / p.name
        if real.is_dir():
            return real
    # ② 普通布局：仓库根下直接跑
    real = _REPO_ROOT / "Plugins" / "ops" / "skills" / p.name
    if real.is_dir() and real != p:
        return real
    return p


def _f(rec, key, default=None):
    """兼容 dataclass（属性）与 dict（键）两种 record —— 两个入口各用一种。"""
    if isinstance(rec, dict):
        return rec.get(key, default)
    return getattr(rec, key, default)


def append_round(card_dir, rec) -> None:
    """把一轮写进 `<卡>/ledger.md` —— scorecard.py 的 D4 只认这个文件。

    格式是契约（`scorecard.py::ledger_rounds`）：`### 轮 N` 标题 + 正文出现
    adopt / refute / stalled 之一，两者取小才是轮次数。只追加，不改历史。

    2026-11-30 DISPATCH-10：原先只有 orchestrator 写，**iterate 这条入口漏了**
    （走 iterate 跑出来的轮次 D4 一分不认）。现在两个入口都调这里。
    """
    card_dir = _real_card_dir(card_dir)
    if card_dir is None:
        return
    from pathlib import Path as _P
    p = _P(str(card_dir)) / "ledger.md"
    verdict = str(_f(rec, "verdict", "") or "")
    round_no = _f(rec, "iter", None)
    if round_no is None:
        round_no = _f(rec, "round", 0)
    try:
        header = ""
        if not p.is_file():
            # 表头**不写**决策词：scorecard 统计全文出现次数，表头写成
            # "adopt/refute/stalled 都在这"会让每个 ledger 白送 3 个决策词。
            header = ("# %s 迭代台账\n\n"
                      "> 由引擎自动追加（orchestrator / iterate）；每轮结论行必须带"
                      "决策词，计分器只认这一行。请勿改写历史轮次。\n"
                      % _P(str(card_dir)).name)
        files = _f(rec, "changed_files", []) or []
        with p.open("a", encoding="utf-8") as f:
            if header:
                f.write(header)
            f.write("\n### 轮 %s（%s）\n" % (round_no, verdict))
            f.write("- 判定：**%s**（%s）\n"
                    % (_DECISION.get(verdict, "stalled"), verdict))
            f.write("- 候选：`%s`\n" % (_f(rec, "candidate", "") or "—"))
            f.write("- 改动：%s\n" % (", ".join(list(files)[:3]) or "无"))
            f.write("- 测量：cand=%s ms / base=%s ms / vs_base=%s\n"
                    % (_f(rec, "cand_ms"), _f(rec, "base_ms"), _f(rec, "vs_base")))
            f.write("- claim：%s；噪声底 %s\n"
                    % (_f(rec, "claim", "") or "—", _f(rec, "noise_floor")))
    except OSError as e:
        import sys as _s
        print("[ledger] 写入失败（不影响本次运行）：%s: %s"
              % (type(e).__name__, e), file=_s.stderr)
