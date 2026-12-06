# -*- coding: utf-8 -*-
"""性能证据门：没有 PMC / ISA 就没有优化依据（2026-12-05 业主定调）。

## 为什么是硬门，不是流程规范
之前把「先调 MCP」归到流程规范、决定不拦，这是错的。缺证据不是流程问题，是**判定无据**：
不知道每条 LDS 等几个周期、不知道驻留被谁卡住、不知道内层循环用了哪些指令，
所谓「优化」就是猜。它和脏分母同级 —— 判据不成立时不该产出结论。

## 判据是「证据新不新鲜」，不是「调没调过」
按调用次数判会逼出假合规：agent 空跑一次 `pmc_counters` 拿到没人看的数据就算过门。
所以这里只看**产物**：
  * 产物在；
  * 产物描述的源码没变（指纹一致，或产物比被测源码新）。
两条都满足 ⇒ 免采集，直接放行。源码一改 ⇒ 过期 ⇒ 必须重采。

## 不限制主动采集
门只要求「至少有一份**有效**证据」。归因消融需要多份对照（同一 kernel 不同实现、
或同一实现不同阶段），所以卡里有几份都行，多多益善 —— 门不会因为「已经有了一份」
就拦你再采第二份。

## 按 direction 要证据，不按 stage
stage（analyze / implement / ab_test…）和「需要什么数据」不对应；同一 stage 下
不同方向需要的数据完全不同。所以表建在 direction 上（candidates.yaml 里已有 24 个）。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

#: C 类静默吞错的 fail-closed 开关（P2-C，2026-12-06）。默认关 = 旧行为；
#: `OPS_FAILCLOSED=1/true/yes/on` 时把「静默吞错」变成 stderr 显式告警（必要时拒/记问题）。
#: 开关默认关时，所有调用点必须与改动前逐字节同行为（真臂不回归）。
FAILCLOSED_ENV = "OPS_FAILCLOSED"


def _failclosed_warn(where: str, why: str) -> bool:
    """开关开 → stderr 显式告警并返回 True；默认关 → 静默返回 False（旧行为）。

    只负责「可见性」，是否改变返回值由调用点自己决定：C 类里证据链断的点
    （如 isa_status）会据此返回显式错误；可恢复/会改判停语义的点只告警。
    """
    if str(os.environ.get(FAILCLOSED_ENV) or "").strip().lower() not in (
            "1", "true", "yes", "on"):
        return False
    print("[FAILCLOSED] %s: %s" % (where, why), file=sys.stderr)
    return True


#: direction → 必需证据种类（"pmc" / "isa" / "trace"）
#: 只列**优化方向**。baseline / swap-library 这类不是「改实现」的方向不要求，
#: 否则第一轮就会被门卡死，连基线都测不出来。
DIRECTION_EVIDENCE = {
    # 手写 / 改 kernel：资源约束和指令级都得看
    "native-kernel": ("pmc", "isa"),
    "native-kernel-segment": ("pmc", "isa"),
    # 指令级才看得出的方向
    "lds-read-form": ("isa",),
    "prefetch-depth-isa": ("isa",),
    "prefetch-depth": ("isa",),
    "cross-lane-fold": ("isa",),
    "mls-path": ("isa",),
    "vmem-vector-width": ("isa",),
    "gather-path": ("isa",),
    "layout-pack": ("isa",),
    "table-miss": ("isa",),
    # 资源 / 驻留 / 等待类：PMC 说话
    "occupancy": ("pmc",),
    "barrier-width": ("pmc",),
    "structure-residency": ("pmc",),
    "slc-policy": ("pmc",),
    "epilogue-expansion": ("pmc",),
    "precision-drop": ("pmc",),
    # 切分 / 尾块：既要时间分布也要看 kernel 边界
    "split-k": ("pmc", "trace"),
    "grid-tail": ("pmc", "trace"),
    # 融合边界：先看时间落在哪几个 kernel 上
    "fusion-boundary": ("trace",),
}

#: 被测源码（决定证据作不作数）。刻意非递归：`kernels/reference/` 是参考资料，不参与编译。
_SOURCE_GLOBS = ("kernels/*.hip", "kernels/*.cpp", "kernels/*.cu", "kernels/*.cc",
                 "kernels/*.c", "kernels/*.h", "kernels/*.hpp",
                 "baselines/impl*.py", "baselines/kernels*.py",
                 "scripts/pmc_kernel_driver.py")

#: 环境类阻塞的满足方式（与 COLLECT_HINT 分开：这条不是「去采」，是「先修环境」）。
COLLECT_HINT_ENV = {
    "pmc.unavailable": (
        "本机缺 PMC 采集工具（hipprof/rocprof 都不在 PATH/DTK 里）。"
        "装 DTK（提供 /opt/dtk/bin/hipprof）后重跑 "
        "`pmc_collect(card, device=0)`；探测是运行时的，装了自动变可用。"
        "**在此之前不要反复重试 PMC 采集** —— 它只会再落一份 explicit_unavailable；"
        "把这件事写进报告/提交给人，改用可拿到的证据继续（ISA/trace）。"),
}

#: 证据种类 → 稳定 rule_id（P4-C：门拒绝文案必须带 rule_id，agent 报告它而不是绕门）。
EVIDENCE_RULE_ID = {
    "pmc": "gate.perf_evidence.pmc",
    "pmc.unavailable": "gate.perf_evidence.pmc.unavailable",
    "isa": "gate.perf_evidence.isa",
    "trace": "gate.perf_evidence.trace",
    "isa_expect": "gate.isa_expect",
}

#: PMC 门三态（FIX17）。`status` 取自 `runs/pmc/*.json` 的 `status` 字段：
#:   collected        采集成功 ⇒ 按指纹判新鲜（指纹一致 = 过）
#:   explicit_unavailable  本机没有 PMC 工具（DTK/hipprof 缺）⇒ 独立 rule_id，
#:                     提示「装 DTK 后重跑」；这不是 agent 的错，不许与「没采」同文案
#:   collect_failed / collector_unverified 等 ⇒ 采过但没产出有效数据 ⇒ 按指纹/失败处理
PMC_COLLECTED = "collected"
PMC_UNAVAILABLE = "explicit_unavailable"
#: 明确说明「采集工具不可用」的历史状态值（老记录用 unavailable）
_PMC_UNAVAILABLE_STATES = frozenset({PMC_UNAVAILABLE, "unavailable"})


def rule_id_for(kind) -> str:
    """证据种类 → rule_id（未知种类归到 gate.perf_evidence，绝不返回空）。"""
    return EVIDENCE_RULE_ID.get(str(kind or ""), "gate.perf_evidence")


COLLECT_HINT = {
    "pmc": ("调用 MCP 工具 `pmc_collect(card, device=0)` —— **真采一次**，"
            "落盘 `runs/pmc/<ts>.json`（含 geometry / metrics / "
            "profiled_source_sha256，门按它指纹判新鲜）；"
            "只想看本卡有哪些计数器列名用 `pmc_counters`（**只列清单，不落盘**）"),
    "isa": ("调用 MCP 工具 `isa_probe`（真执行，会落盘 `runs/isa/<kernel>.ISA`）"),
    "trace": ("调用 MCP 工具 `kernel_trace`（真执行，会落盘 "
              "`runs/kernel-trace/trace.json`，含每个 dispatch 的 dur_ns）"),
}

#: ISA 直方图关注的指令族（49KB 原文不能整份进上下文，只摘计数）
_ISA_FAMILIES = (
    # gfx938/DCU 张量核是 v_mmac；v_mfma 是 CUDA 命名。两者都算 MMA。
    ("mfma", r"\bv_m(?:fma|mac)"),
    ("mmac", r"\bv_mmac"),
    ("lds_read", r"\bds_read"),
    ("lds_write", r"\bds_write"),
    ("global_load", r"\bglobal_load"),
    ("global_store", r"\bglobal_store"),
    ("buffer_load", r"\bbuffer_load"),
    ("buffer_store", r"\bbuffer_store"),
    ("barrier", r"\bs_barrier"),
    ("branch", r"\bs_c?branch"),
    ("valu", r"^\s*v_(?!mfma)"),
    ("salu", r"^\s*s_(?!c?branch|barrier)"),
)


def _source_files(card: Path):
    out, seen = [], set()
    for pat in _SOURCE_GLOBS:
        for p in Path(card).glob(pat):
            try:
                if not p.is_file():
                    continue
                key = p.resolve()
            except OSError:
                continue
            if key in seen:
                continue
            seen.add(key)
            out.append(p)
    return out


def _sha(path: Path):
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def newest_source_mtime(card: Path) -> float:
    ms = []
    for p in _source_files(card):
        try:
            ms.append(p.stat().st_mtime)
        except OSError:
            continue
    return max(ms) if ms else 0.0


def _load(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return None


def _newest(paths):
    paths = [p for p in paths if p.is_file()]
    if not paths:
        return None
    try:
        return max(paths, key=lambda p: p.stat().st_mtime)
    except OSError:
        return None



def _resolve(card: Path, rel: str, absolute: str = ""):
    """把记录里的 `rel` 解析成真实路径。

    真卡实测（2026-12-05）：PMC 记录的 `profiled_files[].rel` 有两种口径 ——
    `kernels/moe_ops.cpp`（相对**卡**）和 `Plugins/ops/skills/op-moe-layer-l1/kernels/moe_ops.cpp`
    （相对**仓库根**），外加 `scripts/pmc_kernel_driver.py`（相对仓库根）。
    只按卡目录拼会把后两种判成「读不到」⇒ 指纹永远对不上 ⇒ 门把**新鲜的** PMC 判成过期，
    逼 agent 重采一遍。这个坑很贵：多采一次 PMC 要 18 秒采集开销 + 整轮预算。
    """
    card = Path(card)
    cands = [card / rel]
    try:
        cands.append(card.parents[3] / rel)          # 卡在 Plugins/ops/skills/<卡>
    except IndexError:
        pass
    cands.append(Path(rel))
    if absolute:
        cands.append(Path(absolute))
    for c in cands:
        try:
            if c.is_file():
                return c
        except OSError:
            continue
    return None


def _pmc_freshness(card: Path, rec: Path):
    """(是否新鲜, 说明)。优先用记录自带的 profiled_files 逐个重算，mtime 兜底。"""
    d = _load(rec)
    if not isinstance(d, dict):
        return False, "记录读不出来（%s 不是合法 JSON）" % rec.name
    files = d.get("profiled_files")
    if isinstance(files, list) and files:
        bad = []
        for f in files:
            if not isinstance(f, dict):
                continue
            rel = f.get("rel") or f.get("path")
            want = f.get("sha256")
            if not rel or not want:
                continue
            p = _resolve(card, rel, str(f.get("path") or ""))
            got = _sha(p) if p is not None else None
            if got is None:
                bad.append("%s（读不到）" % rel)
            elif got != want:
                bad.append("%s（已改）" % rel)
        if bad:
            return False, "记录里的源码指纹对不上：%s" % "、".join(bad[:4])
        return True, "指纹一致（%d 个文件）" % len(files)
    # 老记录没有 profiled_files：只能比 mtime
    try:
        rec_m = rec.stat().st_mtime
    except OSError:
        return False, "记录 mtime 读不到"
    src_m = newest_source_mtime(card)
    if src_m > rec_m + 1.0:
        return False, "记录早于被测源码（记录 %s 之后 kernel 又改过）" % rec.name
    return True, "记录比被测源码新（老记录无指纹，按 mtime 判）"


def _pmc_record_state(data) -> str:
    """PMC 记录的三态（FIX17）：collected / unavailable / 其它失败态。

    **向后兼容**：FIX17 之前的记录没有 `status` 字段（老 schema 只有 ts/metrics），
    视为 `collected` —— 否则历史证据会被一夜判无效，逼所有卡重采。
    """
    st = str((data or {}).get("status") or "").strip().lower()
    if st in _PMC_UNAVAILABLE_STATES:
        return "unavailable"
    if not st or st == PMC_COLLECTED:
        return "collected"          # 空 status = 老记录（FIX17 前无该字段）
    return st


def pmc_status(card: Path):
    """PMC 证据的**三态**判定（FIX17）。返回 dict(ok, state, rule_id, why, ...)。

    ## 为什么必须区分三态（attempt-69 死锁）
    旧实现只问「最新一份 react 记录新不新鲜」，于是两种完全不同的处境被同一句
    `gate.perf_evidence.pmc` 打发：
      · 卡里根本没有 PMC 工具（DTK/hipprof 缺）→ 记录是 `explicit_unavailable`；
      · 真的没采过 → `runs/pmc/` 空。
    前者的 how_to_satisfy 若是「去采一次」，agent 会无限重试一件环境不许可的事
    （attempt-69 就是这样撞死在 pmc 门上）。所以这里把 `unavailable` 单列：
    独立 rule_id `gate.perf_evidence.pmc.unavailable` + 「装 DTK/hipprof 后重跑」。

    判定顺序：
      1. 从新到旧找 `status=collected` 且指纹/新鲜度过关的记录 → **过**；
      2. 有 collected 但都过期 → 拒（指纹不匹配，重采）；
      3. 没有 collected、但有 explicit_unavailable → unavailable（环境缺工具）；
      4. 一条记录都没有 → missing（从没采过）。
    """
    card = Path(card)
    d = card / "runs" / "pmc"
    recs = sorted(d.glob("*.json"),
                  key=lambda q: q.stat().st_mtime if q.is_file() else 0.0,
                  reverse=True) if d.is_dir() else []
    if not recs:
        return {"ok": False, "state": "missing", "rule_id": rule_id_for("pmc"),
                "why": "卡里没有任何 PMC 记录（runs/pmc/ 空）—— 还没采过",
                "record": None, "ts": "", "n_records": 0}

    stale = []          # collected 但指纹/新鲜度不过
    unavailable = []    # explicit_unavailable
    other = []          # collect_failed / collector_unverified …
    for rec in recs:
        data = _load(rec) or {}
        st = _pmc_record_state(data)
        if st == "unavailable":
            unavailable.append((rec, data))
            continue
        if st != "collected":
            other.append((rec, data, st))
            continue
        fresh, why = _pmc_freshness(card, rec)
        if fresh:
            return {"ok": True, "state": "collected",
                    "rule_id": rule_id_for("pmc"),
                    "why": why, "record": str(rec.relative_to(card)),
                    "ts": str(data.get("ts") or ""), "n_records": len(recs)}
        stale.append((rec, data, why))

    if stale:
        rec, data, why = stale[0]
        return {"ok": False, "state": "stale", "rule_id": rule_id_for("pmc"),
                "why": why, "record": str(rec.relative_to(card)),
                "ts": str(data.get("ts") or ""), "n_records": len(recs)}
    if unavailable:
        rec, data = unavailable[0]
        return {"ok": False, "state": "unavailable",
                "rule_id": rule_id_for("pmc.unavailable"),
                "why": ("本机没有可用的 PMC 采集工具（hipprof/rocprof 探测不到）："
                        "采集路径已试过，落的是 explicit_unavailable 证据 —— "
                        "这不是「没采」，是环境缺 DTK"),
                "record": str(rec.relative_to(card)),
                "ts": str(data.get("ts") or ""), "n_records": len(recs)}
    rec, data, st = other[0]
    return {"ok": False, "state": st or "failed", "rule_id": rule_id_for("pmc"),
            "why": ("最近一次 PMC 采集没有产出有效证据（status=%s）：%s"
                    % (st or "?", str(data.get("reason") or "看 runs/pmc/%s"
                                       % rec.name))),
            "record": str(rec.relative_to(card)),
            "ts": str(data.get("ts") or ""), "n_records": len(recs)}


def isa_status(card: Path):
    """最新一份 ISA 是否有效。

    ISA 产物是裸汇编（`runs/isa/<kernel>.ISA`，实测 49KB），**没有配套 JSON 记录**，
    没有 `profiled_source_sha256`。所以「代码没变可免采集」这条只能靠 mtime：
    .ISA 比被测源码新 ⇒ 认；源码在它之后改过 ⇒ 过期重采。
    （给 isa_probe 补一条带源码 hash 的 sidecar 是更稳的做法，见 TODO。）
    """
    card = Path(card)
    d = card / "runs" / "isa"
    # 0) sidecar 优先：isa_probe 新落盘的 sidecar 指向哪个 .ISA，就以哪个为准
    try:
        sidecars = sorted(d.glob("*.json"), key=lambda q: q.stat().st_mtime,
                          reverse=True) if d.is_dir() else []
        for sc in sidecars:
            data = _load(sc) or {}
            if not isinstance(data, dict) or data.get("kind") != "isa":
                continue
            f, want = data.get("isa_file"), data.get("isa_sha256")
            if not f or not want:
                continue
            fp = _resolve(card, str(f))
            if fp is None or not fp.is_file() or _sha(fp) != want:
                continue
            bad = []
            for it in (data.get("files") or []):
                if not isinstance(it, dict):
                    continue
                rel, w = it.get("rel"), it.get("sha256")
                if not rel or not w:
                    continue
                q = _resolve(card, rel, str(it.get("path") or ""))
                got = _sha(q) if q is not None else None
                if got != w:
                    bad.append(rel)
            if bad:
                return {"ok": False, "record": str(fp.relative_to(card)),
                        "why": "sidecar 记录的源码指纹对不上：%s" % "、".join(bad[:4]),
                        "n_records": len(sidecars)}
            return {"ok": True, "record": str(fp.relative_to(card)),
                    "why": "sidecar 指纹一致（指向新 ISA）",
                    "n_records": len(sidecars)}
    except Exception as e:                   # noqa: BLE001
        # ★ C 类 #37（P2-C）：sidecar 扫描失败 → 原来静默退回 mtime 旧路径，
        #   可能把旧 ISA 当成新证据（证据门 fail-open）。OPS_FAILCLOSED=1 时
        #   证据链断 = 不可恢复 → 显式返回 ok=False（门会拦），不再退回 mtime。
        if _failclosed_warn(
                "perf_evidence.isa_status",
                "ISA sidecar 扫描失败（%s: %s）—— 拒绝静默退回 mtime 旧路径"
                % (type(e).__name__, e)):
            return {"ok": False, "record": None,
                    "why": "ISA sidecar 扫描失败（%s: %s）；"
                           "OPS_FAILCLOSED=1 拒绝退回 mtime 旧路径"
                           % (type(e).__name__, e),
                    "n_records": 0}
    files = sorted(d.glob("*.ISA")) if d.is_dir() else []
    rec = _newest(files)
    if rec is None:
        return {"ok": False, "why": "卡里没有任何 ISA 产物（runs/isa/ 空）",
                "record": None, "n_records": 0}
    side = _isa_sidecar_for(card, rec)
    data = _load(side) if side is not None else None
    if isinstance(data, dict) and isinstance(data.get("files"), list) and data["files"]:
        bad = []
        for f in data["files"]:
            if not isinstance(f, dict):
                continue
            rel, want = f.get("rel"), f.get("sha256")
            if not rel or not want:
                continue
            p = _resolve(card, rel, str(f.get("path") or ""))
            got = _sha(p) if p is not None else None
            if got != want:
                bad.append(rel)
        if bad:
            return {"ok": False, "record": str(rec.relative_to(card)),
                    "why": "sidecar 记录的源码指纹对不上：%s" % "、".join(bad[:4]),
                    "n_records": len(files)}
        return {"ok": True, "record": str(rec.relative_to(card)),
                "why": "sidecar 指纹一致", "n_records": len(files)}
    try:
        rec_m = rec.stat().st_mtime
    except OSError:
        return {"ok": False, "why": "ISA mtime 读不到", "record": None,
                "n_records": len(files)}
    src_m = newest_source_mtime(card)
    if src_m > rec_m + 1.0:
        return {"ok": False, "record": str(rec.relative_to(card)),
                "why": "ISA 早于被测源码（%s 之后 kernel 又改过）" % rec.name,
                "n_records": len(files)}
    return {"ok": True, "record": str(rec.relative_to(card)),
            "why": "ISA 比被测源码新（无 sidecar，按 mtime 判）",
            "n_records": len(files)}


def trace_status(card: Path):
    card = Path(card)
    d = card / "runs" / "kernel-trace"
    rec = _newest(list(d.glob("*.json")) if d.is_dir() else [])
    if rec is None:
        return {"ok": False, "why": "卡里没有任何 kernel_trace 记录（runs/kernel-trace/ 空）",
                "record": None, "n_records": 0}
    try:
        rec_m = rec.stat().st_mtime
    except OSError:
        return {"ok": False, "why": "trace mtime 读不到", "record": None, "n_records": 0}
    src_m = newest_source_mtime(card)
    if src_m > rec_m + 1.0:
        return {"ok": False, "record": str(rec.relative_to(card)),
                "why": "trace 早于被测源码（%s 之后 kernel 又改过）" % rec.name,
                "n_records": len(list(d.glob('*.json')))}
    return {"ok": True, "record": str(rec.relative_to(card)),
            "why": "trace 比被测源码新", "n_records": len(list(d.glob("*.json")))}


_STATUS = {"pmc": pmc_status, "isa": isa_status, "trace": trace_status}


#: 方向级默认 ISA 期望：手写 native kernel 必须真的用张量核（v_mfma），
#: 否则就是 attempt-59 的 SIMT FMA 版（21× 慢）。候选可显式 `isa_expect: []` 关掉。
DIRECTION_ISA_EXPECT = {
    "native-kernel": ("mfma>=1",),
    "native-kernel-segment": ("mfma>=1",),
}


_ISA_EXPECT_RE = re.compile(r"^\s*([A-Za-z0-9_.\-]+)\s*(>=|<=|==|>|<)\s*(\d+)\s*$")


def isa_expect_for(card, tag: str):
    """候选声明的 ISA 期望（`isa_expect: ["mfma>=1"]`），没有返回 []。

    为什么需要（2026-12-05 handoff）：证据门只要求「有 ISA」，attempt-59 拿着
    `v_mfma = 0`（SIMT FMA 版，21× 慢）的 ISA 也放行了 —— 有证据≠证据支持该做法。
    候选可以声明必须出现的指令/指令族，run 前用最新 ISA 对账。
    """
    try:
        import yaml as _yaml
        doc = _yaml.safe_load((Path(str(card)) / "candidates.yaml").read_text(
            encoding="utf-8")) or {}
    except Exception:                                    # noqa: BLE001
        return []
    want = str(tag or "")
    _explicit = None
    _direction = ""
    for c in (doc.get("candidates") or []):
        if not isinstance(c, dict):
            continue
        cid = str(c.get("id") or c.get("variant") or "")
        if cid != want and str(c.get("variant") or "") != want:
            continue
        _direction = str(c.get("direction") or "")
        spec = c.get("isa_expect")
        if isinstance(spec, str):
            spec = [spec]
        _explicit = [str(x).strip() for x in (spec or []) if str(x).strip()]
        break
    if _explicit is not None:
        return _explicit
    return list(DIRECTION_ISA_EXPECT.get(_direction, ()))


def _isa_text(card):
    st = isa_status(Path(card))
    if not st.get("ok") or not st.get("record"):
        return ""
    try:
        return (Path(str(card)) / st["record"]).read_text(
            encoding="utf-8", errors="replace")
    except OSError:
        return ""


def check_isa_expect(card, tag: str):
    """按候选 isa_expect 对账最新 ISA；不满足返回问题（空 = 过）。"""
    exprs = isa_expect_for(card, tag)
    if not exprs:
        return []
    text = _isa_text(card)
    if not text:
        return []                         # 证据缺失由 check() 的 isa 项负责
    hist = isa_histogram(Path(str(card)) / (isa_status(Path(card)).get("record") or ""))
    problems = []
    for expr in exprs:
        m = _ISA_EXPECT_RE.match(expr)
        if not m:
            problems.append({"kind": "isa_expect", "soft": True,
                             "why": "表达式无法解析：%r（形如 mfma>=1 / v_mfma>=16）" % expr,
                             "hint": ""})
            continue
        op, cmp, want = m.group(1), m.group(2), int(m.group(3))
        if hist and op in hist:
            got = int(hist.get(op) or 0)
        elif op in ("mmac", "v_mmac"):
            got = int((hist or {}).get("mmac") or (hist or {}).get("mfma") or 0)
        elif op in ("mfma", "v_mfma"):
            got = int((hist or {}).get("mfma") or 0)
        else:
            got = len(re.findall(r"\b" + re.escape(op), text))
        ok = {">=": got >= want, "<=": got <= want, "==": got == want,
              ">": got > want, "<": got < want}[cmp]
        if not ok:
            problems.append({
                "kind": "isa_expect", "rule_id": rule_id_for("isa_expect"),
                "soft": False,
                "why": "ISA 对账失败：%s 实际 %d，不满足 `%s`" % (op, got, expr),
                "hint": ("先按 kernels/GEMM1-HIP-PLAN.md 用 gfx938 张量核 intrinsic（v_mmac，不是 v_mfma）写 kernel 再采 ISA；"
                         "SIMT FMA(v_fmac) 版等于没用张量核（attempt-59：v_mfma=0 → 21× 慢）"),
            })
    return problems


def required_for(direction: str):
    """该 direction 必需的证据种类；不要求则返回空元组。"""
    return tuple(DIRECTION_EVIDENCE.get(str(direction or ""), ()))


def check(card, direction: str, tag: str = ""):
    """返回问题清单（空 = 齐了）。每项 dict(kind, why, hint)。

    `tag` 给了才做候选 `isa_expect` 对账（否则只查证据新鲜度）。
    """
    problems = []
    for kind in required_for(direction):
        try:
            st = _STATUS[kind](Path(card))
        except Exception as e:                # noqa: BLE001
            # 判据自己坏了 ⇒ 不拦（宁可漏拦不可误锁）；真要拦得先修门。
            problems.append({"kind": kind, "rule_id": rule_id_for(kind),
                             "why": "判定异常：%s: %s" % (type(e).__name__, e),
                             "hint": COLLECT_HINT.get(kind, ""), "soft": True})
            continue
        if not st.get("ok"):
            # FIX17：三态各自带自己的 rule_id / hint（unavailable ≠ 没采过）
            _state = str(st.get("state") or "")
            _rid = st.get("rule_id") or rule_id_for(kind)
            _hint = (COLLECT_HINT_ENV.get("%s.%s" % (kind, _state))
                     or COLLECT_HINT.get(kind, ""))
            problems.append({"kind": kind, "rule_id": _rid,
                             "state": _state or None,
                             "why": st.get("why") or "无效",
                             "hint": _hint, "soft": False})
    if tag:
        try:
            problems += check_isa_expect(card, str(tag))
        except Exception:                # noqa: BLE001
            problems.append({"kind": "isa_expect",
                             "rule_id": rule_id_for("isa_expect"), "soft": True,
                             "why": "isa_expect 判定异常", "hint": ""})
    return problems


def block_message(tag: str, direction: str, problems) -> str:
    hard = [p for p in problems if not p.get("soft")]
    if not hard:
        return ""
    lines = [
        "性能证据门（rule_id 见下）拒绝 run：候选 `%s` 的 direction=%s 缺**必需的性能证据**。"
        % (tag, direction),
        "",
        "为什么必须：没有这些数据，「怎么优化」就没有依据 —— 不知道每条 LDS 等几个周期、",
        "驻留被谁卡住、内层循环用了哪些指令，剩下的都是猜。这不是流程规范，是判定前提：",
        "判据不成立时不该产出结论（和脏分母同级）。",
        "",
        "缺的是（**报告 rule_id，不要读 engine/ 源码推规则，也不要绕门**）：",
    ]
    for p in hard:
        _rid = str(p.get("rule_id") or rule_id_for(p.get("kind")))
        lines.append("  - [%s] **%s**：%s" % (_rid, str(p["kind"]).upper(),
                                               p["why"]))
        if p.get("hint"):
            lines.append("    满足方式：%s" % p["hint"])
        lines.append("    重试：采集完直接重跑同一条 `loop.py run`（门只看产物，不看你调了几次）")
    lines += [
        "",
        "已经采集过、且被测源码没变的话**不用重采** —— 门只看产物在不在、指纹对不对。",
        "归因消融需要多份对照时尽管多采，门不会因为「已经有一份」拦你。",
        "",
        "（本门没有运行时开关：证据不齐就不该产出结论；测试专用开关仅供 pytest，"
        "arm 内出现会被记录并忽略。被拒时看  的 blocked[]"
        "（同一条 rule_id + how_to_satisfy），或把 rule_id 报给引擎维护者。）"
    ]
    return "\n".join(lines)


def isa_histogram(path):
    """把 49KB 的 ISA 压成指令族计数 —— 原文不进上下文，只给这个。"""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    out = {}
    for name, pat in _ISA_FAMILIES:
        out[name] = len(re.findall(pat, text, re.M))
    out["lines"] = text.count("\n") + 1
    return out


def pmc_records(card, n: int = 3):
    """最近 n 份 PMC 记录，逐份判新鲜度 —— 归因消融要的是**多份对照**，不是只有最新那份。

    返回按 mtime 降序的 `[{"file","ts","kernel","ok","why"}]`。
    """
    card = Path(card)
    d = card / "runs" / "pmc"
    recs = sorted(d.glob("*.json"), key=lambda q: q.stat().st_mtime, reverse=True)[:n] \
        if d.is_dir() else []
    out = []
    for r in recs:
        fresh, why = _pmc_freshness(card, r)
        data = _load(r) or {}
        out.append({"file": str(r.relative_to(card)), "ts": str(data.get("ts") or ""),
                    "kernel": str(data.get("kernel") or "?"), "ok": fresh, "why": why})
    return out


def record_isa(card, kernel: str = "", text: str = "", isa_path=None):
    """采集 ISA 时落一条**带源码指纹**的 sidecar（`<卡>/runs/isa/<kernel>.json`）。

    ## 为什么必须补
    真卡实测（2026-12-05）：`runs/isa/` 里只有裸汇编 `gemm1_swiglu.ISA`（49KB），
    **没有任何 JSON 记录** —— 没有源码指纹、没有时刻。于是「代码没变可免采集」
    这条规则对 ISA 只能退化成 mtime，而 `nextstep` / `verify_cmd_l4` 期望的
    `runs/isa/*.json` 证据也一直是空的（声明了 isa_expect 却没有证据可查）。

    sidecar 记三件事：被测源码的 sha256、ISA 文件自身的 sha256、采集时刻。
    有了它，`isa_status` 就能像 PMC 那样按指纹判新鲜，而不是靠时间戳猜。
    """
    card = Path(card)
    d = card / "runs" / "isa"
    d.mkdir(parents=True, exist_ok=True)
    if isa_path is None:
        if text:
            # 本轮新反汇编：落成卡内 .ISA（attempt-61 实测：旧实现直接拿 runs/isa 里
            # 最旧的 .ISA 当证据，导致门读旧 ISA、新 kernel 既不能证真也不能证伪）
            stem = kernel or ("isa_" + time.strftime("%Y%m%dT%H%M%S"))
            isa_path = d / (stem + ".ISA")
            isa_path.write_text(text, encoding="utf-8")
        else:
            cands = sorted(d.glob("*.ISA"), key=lambda q: q.stat().st_mtime, reverse=True)
            isa_path = cands[0] if cands else None
    isa_path = Path(isa_path) if isa_path else None
    if isa_path is not None and isa_path.is_file() and str(isa_path.parent) != str(d):
        # 外部路径（如 /tmp）→ 复制进卡内，sidecar 才能被跨轮复核
        dst = d / ((kernel or isa_path.stem) + ".ISA")
        try:
            dst.write_text(isa_path.read_text(encoding="utf-8", errors="replace"),
                           encoding="utf-8")
            isa_path = dst
        except OSError:
            pass
    files = []
    for q in _source_files(card):
        h = _sha(q)
        if h:
            files.append({"rel": str(q.relative_to(card)), "sha256": h})
    rec = {"schema": 1, "kind": "isa",
           "ts": time.strftime("%Y%m%dT%H%M%S"),
           "kernel": kernel or (isa_path.stem if isa_path else ""),
           "files": files,
           "isa_file": (str(isa_path.relative_to(card)) if isa_path and isa_path.is_file()
                        else None),
           "isa_sha256": _sha(isa_path) if isa_path else None,
           "text_head": (text or "")[:2000]}
    stem = rec["kernel"] or "isa"
    out = d / (stem + ".json")
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    return str(out.relative_to(card))


def _isa_sidecar_for(card: Path, isa: Path):
    """找这条 ISA 对应的 sidecar：同名优先，其次 `isa_file` 指向它的记录。"""
    same = isa.with_suffix(".json")
    if same.is_file():
        return same
    d = isa.parent
    for p in sorted(d.glob("*.json")):
        data = _load(p)
        if isinstance(data, dict) and data.get("kind") == "isa":
            f = data.get("isa_file")
            if f and Path(str(f)).name == isa.name:
                return p
    return None
