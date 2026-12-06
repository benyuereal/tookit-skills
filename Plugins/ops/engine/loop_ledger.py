#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""loop 账本 / atlas 写回（P3.3 的 L2 层）。

记录读取、测量子进程、噪声隔离、可 claim 口径、atlas 实测/对比写回、
追加账本（含 memory 索引）。**纯搬运**，函数体未改。"""

import json
import os
import re
import subprocess
import sys
import traceback
import tempfile
import time
from pathlib import Path

# ---- P3.3：兄弟模块加载（复用 engine/_loader.py 的唯一实现）----
_ENGINE_DIR = Path(__file__).resolve().parent
if str(_ENGINE_DIR) not in sys.path:
    # `python3 -I` 下脚本目录不进 sys.path（同 deliverable.py / yaml_edit.py）
    sys.path.insert(0, str(_ENGINE_DIR))
from _loader import sibling as _loader_sibling  # noqa: E402


def _sibling(name):
    """加载 engine/ 下的兄弟模块；**文件不存在时返回 None**。

    与 loop.py::_engine 同一语义、同一个 sys.modules key（`_ops_engine_<name>`）；
    真正的加载实现只有 `engine/_loader.py::sibling` 一份。
    """
    if not (_ENGINE_DIR / (name + ".py")).is_file():
        return None
    return _loader_sibling(name)


_OUTPUT = _sibling("loop_output")

# ---- 跨模块名字（纯搬运：定义仍在原模块，这里只做名字引用）----
REPO_ROOT = _OUTPUT.REPO_ROOT
WARN = _OUTPUT.WARN
_CARD = _OUTPUT._CARD
_c = _OUTPUT._c
_json_child_stdio = _OUTPUT._json_child_stdio
db_dir = _OUTPUT.db_dir
load_candidates = _OUTPUT.load_candidates
#: P4-B：账本记录的 purpose 标注（实现在 engine/purpose_policy.py，唯一判据源）。
#: 记录是所有下游（claim/promote/next/finalize）的共同输入，因此**必须**在
#: 唯一写入口（append_record）落字段；不能指望每个消费方各自去查卡。
annotate_record_purpose = getattr(_OUTPUT, "annotate_record_purpose", None)



# 仓库根。engine/loop.py 在 Plugins/ops/engine/ 下，向上 3 层是仓库根；
# 原 auto-iteration/loop.py 在 Plugins/ops/skills/auto-iteration/ 下，需要 4 层。
# 用「找到 .git 为止」的方式，避免这种硬编码层级再出错。
# memory 写入开关。**测试必须把它关掉** —— 否则每次跑 pytest 都会往真实
# memory/ledger.jsonl 里灌临时卡记录（实测一次灌了 147 条 tmpXXXX）。
# 这个坑很隐蔽：流水看起来"有数据"，但全是测试假数据，检索会被污染。
MEMORY_WRITE = True



def direction_table(cands):
    """方向 → {refutes, status, exhausted}。计数只有这一个权威点（本段 yaml）。"""
    out = {}
    for d in cands.get("directions") or []:
        if not isinstance(d, dict) or not d.get("id"):
            continue
        refutes = int(d.get("refutes") or 0)
        status = str(d.get("status") or "open")
        out[str(d["id"])] = {
            "id": str(d["id"]),
            "statement": str(d.get("statement") or ""),
            "refutes": refutes,
            "status": status,
            "exhausted": status == "exhausted" or refutes >= MAX_DIRECTION_REFUTES,
        }
    return out



def read_records(card, include_noise=False):
    """读记录。`include_noise=True` 时**也读 noise/**（测到了但噪声大）。

    为什么需要：噪声轮不是「没测」，而是「测了但判不了」。iterate 与
    smoke 要判断的是「引擎到底出没出数」，把它们当成"没产出"会让整条链
    误报 REVERT（2026-12-01 冒烟实测：baseline MAD 8~12% 时 iterate 报
    「引擎 run 没产出本候选的记录」，而记录其实在 noise/ 里）。

    为什么还要过滤 `record_kind`：iterate 轮次也写进同一个目录
    （`record_kind: iteration` 行），它**没有 `tag` 字段**。调用方普遍
    按 `r["tag"]` 取值，混进来就 KeyError（2026-12-05 实测：op-flash-mla
    的 `queue` 直接崩）。这里统一丢掉非测量行，调用方不必各自防御。
    """
    out = []
    pats = ["*.jsonl"] + (["noise/*.jsonl"] if include_noise else [])
    for f in sorted(p for pat in pats for p in db_dir(card).glob(pat)):
        for line in f.read_text().splitlines():
            line = line.strip()
            if line:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(r, dict) and "tag" not in r:
                    continue
                out.append(r)
    return out



def repeat_measure(cmd, ab_json, card, reps, env, fail_hook=None):
    """同一 job 跑 reps 次，返回首份 ab 并给每个变体附 repeat_ms / repeat_spread。

    R1：噪声底必须是**同一次测量**的重复 spread，不是跨轮比值的 max-min。
    失败返回 None（调用方负责退出码）。

    `fail_hook(rc)`（FIX10，可选）：子进程失败时把 rc 交给调用方**归因**
    （测量层据此区分「窗口脏」与「参数/构建错」并写窗口标记）。默认 None =
    行为与旧实现完全一致；hook 自己抛异常不影响失败返回。
    """
    ab_list = []
    for r in range(max(1, int(reps or 1))):
        out = ab_json if r == 0 else db_dir(card) / ("_ab_r%d.json" % r)
        cmd_r = [x if x != str(ab_json) else str(out) for x in cmd]
        rc = subprocess.call(cmd_r, env=env, **_json_child_stdio())
        if rc != 0 or not out.exists():
            print(_c("A/B 失败（rc=%d，第 %d/%d 次），没有记录" % (rc, r + 1, reps), WARN))
            if fail_hook is not None:
                try:
                    fail_hook(rc)
                except Exception as e:              # noqa: BLE001
                    print("[warn] repeat_measure.fail_hook 失败（不影响退出码）："
                          "%s: %s" % (type(e).__name__, e), file=sys.stderr)
            return None
        ab_list.append(json.loads(out.read_text()))
    ab = ab_list[0]
    # ★ 2026-12-04 修：**repeat 必须按 (tag, shape) 分档聚合**。
    #
    # 实测（attempt-24）：原实现只按 tag 聚合 →
    #   impl-e pub-2048: repeat_ms=[0.18240, 0.30320] spread=0.655
    #   impl-e pub-4096: repeat_ms=[0.18240, 0.30320] spread=0.398
    # 同一个数组！因为 ab.py 每个 run 是一个 shape，2080 和 4096 的 ms
    # 被 append 进同一个 list → spread 变成跨档差（65%/40%），不是噪声底。
    # 业主判据：**两档必须分开存分开算**。
    def _run_shape(run, ab_doc):
        """这个 run 对应哪个 shape（优先级：run.shape > ab.shape > shape_names[i]）。"""
        sh = run.get("shape") or run.get("shape_name") or run.get("uuid")
        if sh:
            return str(sh)
        sh = ab_doc.get("shape")
        if sh:
            return str(sh)
        names = ab_doc.get("shape_names") or []
        idx = run.get("shape_index")
        if isinstance(idx, int) and 0 <= idx < len(names):
            return str(names[idx])
        return ""

    rep = {}
    for x in ab_list:
        for run in x.get("runs") or []:
            shp = _run_shape(run, x)
            for v in run.get("variants") or []:
                if v.get("ms") is not None:
                    rep.setdefault((v["tag"], shp), []).append(float(v["ms"]))
    for i, run in enumerate(ab.get("runs") or []):
        base = run.get("base_ms")
        shp = _run_shape(run, ab)
        for v in run.get("variants") or []:
            ms = rep.get((v["tag"], shp)) or []
            v["repeat_ms"] = ms
            v["repeat_shape"] = shp
            v["repeat_spread"] = ((max(ms) - min(ms)) / base
                                  if len(ms) > 1 and base else None)
    return ab



# 噪声记录（baseline MAD 超熔断线）**不是决策**，是「本轮没测出结论」。
# 实测代价（2026-11-24）：同一份代码在四张卡上，lightop 从 197µs 漂到 220~236µs，
# MAD 4.9~7.2% 全超 5% 熔断线。judge 正确地判了 INCONCLUSIVE，但记录照样进了
# 权威流水 —— D4 的轮次、calibrate 的 realized_med、recall 的检索都会把它算进去。
# 规则只有两条：**重跑，或者不写进权威流水**。这里选后者 + 隔离留证。
NOISE_DIR = "noise"



def is_noise_record(rec):
    """这条记录是不是「噪声过大、未形成决策」。"""
    if str(rec.get("decision")) != "INCONCLUSIVE":
        return False
    why = str(rec.get("reason") or "")
    return "本轮不可信" in why and "噪声" not in why or "MAD/median" in why



ATLAS_CARDS = REPO_ROOT / "Plugins/ops/op-atlas/cards"

# 这些判定才允许写回 atlas 卡：都要求"这一轮测的是真实实现且口径可 claim"
_ATLAS_OK_DECISIONS = ("CALIBRATION_ONLY", "ACCEPTED_BITEXACT",
                       "ACCEPTED_NUMERICS", "ACCEPTED_NUMERICS_PENDING_E2E")



#: 可 claim 的口径缓存（`scripts/tools/measure_mode.py::claimable` 是唯一真源）
_MM_MOD = None



def _claimable_mode(mode) -> bool:
    """某个 `measure_mode` 能不能当「可 claim 的结论」。

    ## 为什么要有它（2026-12-04）

    全仓原来有 **10+ 处** 硬编码 `measure_mode != "event_isolated"`，
    而本卡 `defaults.bench_args` 实际用的是 `event_batched`（历史记录
    150 条 batched vs 38 条 isolated）。后果是一整条链上的数据静默作废：

      · atlas `floor_inputs.t_actual_us` 恒 null → 地板算不出 → explore 出不了题
      · atlas `D3 comparison` 永不写
      · `report.md` 把 event_batched 记录渲染成「不可 claim」（与判定相反）
      · `signals.achieved_us` 忽略 150 条记录 → 达成率失真

    **判据必须只有一个**：`scripts/tools/measure_mode.py::claimable()`。
    本函数是它在 loop.py 里的薄封装（带模块缓存，避免热路径反复 import）。

    import 失败时**保守退化**为只认 event_isolated（fail-closed）——
    与 `nextstep._claimable_mode` / `ablate._measure_mode_claimable` 同策略。
    """
    global _MM_MOD
    m = str(mode or "")
    try:
        if _MM_MOD is None:
            import importlib.util as _ilu
            p = Path(__file__).resolve().parents[3] / "scripts" / "tools/measure_mode.py"
            if not p.is_file():
                raise FileNotFoundError(str(p))
            spec = _ilu.spec_from_file_location("_mm_for_loop", str(p))
            mod = _ilu.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _MM_MOD = mod
        return bool(_MM_MOD.claimable(m))
    except Exception:                                 # noqa: BLE001
        return m == "event_isolated"



def sync_atlas_measurement(card, rec):
    """把一条实测写回 atlas 卡的 `floor_inputs`，返回 (是否写了, 说明)。

    没有这一根线，新算子就永远没有地板：`floor.py` 只要
    `bytes_mb + pattern + t_actual_us` 就能算，但 `t_source=derived` 会被它
    拒算，而"实测出来了"这件事只有这里知道。见模块说明。
    """
    if os.environ.get("OPS_NO_ATLAS_SYNC") in ("1", "true", "yes"):
        return False, "OPS_NO_ATLAS_SYNC=1"
    if rec.get("preflight_skipped"):
        # 前置检查（干净卡/设备绑定）没过的数不能当地板：它测的是「争抢下的时间」。
        return False, "--skip-preflight：前置检查未过，数字不进 atlas"
    if "pytest" in sys.modules:
        return False, "pytest 环境不写真实卡"
    # ★ 2026-12-04 修：口径判据调 measure_mode.claimable()（唯一真源）。
    # 原来硬编码 event_isolated，于是 event_batched 记录（本卡实际口径，150 条）
    # 永远进不了 atlas → floor_inputs.t_actual_us 恒为 null → 地板算不出。
    if not _claimable_mode(str(rec.get("measure_mode") or "")):
        return False, "口径 %r 不可 claim" % rec.get("measure_mode")
    if str(rec.get("decision")) not in _ATLAS_OK_DECISIONS:
        return False, "判定 %r 不写回" % rec.get("decision")

    ms = [v for v in (rec.get("base_ms"), rec.get("cand_ms"))
          if isinstance(v, (int, float)) and v > 0]
    if not ms:
        return False, "记录里没有可用的耗时"
    best_ms = min(ms)
    # 哪个实现跑出了这个数：cand 更快就是候选变体，否则是基线
    who = str(rec.get("tag"))
    if isinstance(rec.get("base_ms"), (int, float)) and rec["base_ms"] <= best_ms + 1e-12 \
            and best_ms != rec.get("cand_ms"):
        who = "base"

    cid = card.name[3:] if card.name.startswith("op-") else card.name
    f = ATLAS_CARDS / ("%s.yaml" % cid)
    if not f.is_file():
        return False, "没有 atlas 卡 %s（不新建，建卡是 op_bootstrap 的事）" % f.name

    import yaml
    d = _CARD.read_yaml(f, {})
    fi = d.get("floor_inputs")
    if not isinstance(fi, dict):
        return False, "atlas 卡缺 floor_inputs，不从这里补"
    old = fi.get("t_actual_us")
    if isinstance(old, (int, float)) and fi.get("t_source") not in ("derived", "missing") \
            and old <= best_ms * 1000.0 + 1e-9:
        return False, "已有更快且非反推的 t_actual=%.1fµs，不覆盖" % old

    try:
        rel = str(Path(rec.get("_record_path") or "").relative_to(REPO_ROOT))
    except (ValueError, TypeError):
        rel = "runs/loop/"
    fi["t_actual_us"] = round(best_ms * 1000.0, 1)
    fi["t_source"] = "results"
    fi["t_variant"] = who
    fi["t_measured_at"] = rec.get("ts")
    fi["t_measure_mode"] = "event_isolated"
    fi["evidence"] = rel
    prev = fi.get("t_previous_us")
    if isinstance(old, (int, float)) and old != fi["t_actual_us"]:
        fi["t_previous_us"] = (prev or [])[-3:] + [old]
    d["floor_inputs"] = fi
    f.write_text(yaml.safe_dump(d, allow_unicode=True, sort_keys=False),
                 encoding="utf-8")
    return True, "atlas %s: t_actual_us=%.1f（%s，原 %s）" % (
        cid, fi["t_actual_us"], who, "无" if old is None else old)



# ---------------------------------------------------------------- atlas comparison

#: depth.py 认得的 baseline_role（未知值会让它判 0，所以宁可跳过也不猜）。
_COMPARISON_ROLES = ("competitor", "primary", "fallback", "same_family",
                     "reference", "self")



def _baseline_name(defaults):
    """基线名：`defaults.base`，或 `bench_args` 里的 `--base <name>`。"""
    base = str((defaults or {}).get("base") or "")
    if base:
        return base
    ba = (defaults or {}).get("bench_args") or []
    for i, a in enumerate(ba):
        if a == "--base" and i + 1 < len(ba):
            return str(ba[i + 1])
    return ""



def _baseline_info(card, rec=None):
    """(基线名, role)。**role 只从 variants.yaml 真取**，取不到返回空串。"""
    rec = rec or {}
    d = load_candidates(card).get("defaults") or {}
    name = str(rec.get("base") or rec.get("base_tag") or "") or _baseline_name(d)
    roles = {}
    for v in _CARD.load_variants(card):
        if isinstance(v, dict):
            tag = v.get("tag") or v.get("name") or v.get("id")
            if tag:
                roles[str(tag)] = str(v.get("role") or "")
    role = str(rec.get("base_role") or roles.get(name) or "")
    return name, role



def _baseline_forbidden(name: str) -> bool:
    """基线名是否命中 `baseline-policy.yaml::forbidden_impl_patterns`（E27）。"""
    import fnmatch as _fn
    import yaml as _yaml
    patterns = []
    try:
        pol = _yaml.safe_load(
            (ATLAS_CARDS.parent / "baseline-policy.yaml").read_text(encoding="utf-8"))
        patterns = [str(x) for x in ((pol or {}).get("forbidden_impl_patterns") or [])]
    except (OSError, ValueError, AttributeError):
        # 策略文件读不到 → 用最小硬编码集兜底（宁严勿松）
        patterns = ["ref-heavy", "torch-*", "*fp32*"]
    n = str(name or "").strip().lower()
    return any(_fn.fnmatch(n, str(p).strip().lower()) for p in patterns if str(p).strip())



def sync_atlas_comparison(card, rec, atlas_dir=None):
    """把一条实测写成 atlas 卡 `last_verdict.comparison` —— depth.py 的 D3 只认这个。

    与 `sync_atlas_measurement` 分工：那个写 `floor_inputs`（算地板），
    这个写「跟谁比」。三条 fail-closed（见 `PLAN-D-EXEC` §2）：

      · 口径不是 `event_isolated` → 不写（不可 claim 的数不能进分母）
      · 基线 role 取自 variants.yaml；取不到 / 是 correctness_only → 不写
        （打赢未优化的参考实现没有工程意义，硬写等于把 D3 刷高）
      · 没有 atlas 卡 → 不写（建卡是 op_bootstrap 的事）
    """
    if os.environ.get("OPS_NO_ATLAS_SYNC") in ("1", "true", "yes"):
        return False, "OPS_NO_ATLAS_SYNC=1"
    if atlas_dir is None and "pytest" in sys.modules:
        return False, "pytest 环境不写真实卡"
    # ★ 2026-12-04 修：同上（comparison 门）。
    if not _claimable_mode(str(rec.get("measure_mode") or "")):
        return False, "口径 %r 不可 claim" % rec.get("measure_mode")
    base_ms, cand_ms = rec.get("base_ms"), rec.get("cand_ms")
    if not (isinstance(base_ms, (int, float)) and isinstance(cand_ms, (int, float))):
        return False, "记录缺 base_ms/cand_ms"

    name, role = _baseline_info(card, rec)
    if not name:
        return False, "基线不明（defaults.base 与 bench_args 都没有 --base）"
    if role == "correctness_only":
        return False, "基线 %r 是 correctness_only 参考实现，不写 comparison" % name
    if role not in _COMPARISON_ROLES:
        return False, "基线 %r 的 role=%r 不在 depth 认得的集合里，不写" % (name, role)
    # ★ 2026-12-05（真臂 silu-mul 实测）：E27 的 forbidden_impl_patterns
    #   （torch-* / ref-heavy / *fp32*）在写入口也要拦 —— 打赢未优化参考没有
    #   工程意义。此前 role=competitor 的 torch-native 被写了 comparison，
    #   整套 atlas 校验因此 5 条红。
    if _baseline_forbidden(name):
        return False, ("基线 %r 命中 E27 forbidden_impl_patterns —— "
                       "打赢未优化参考不写 comparison" % name)

    cid = card.name[3:] if card.name.startswith("op-") else card.name
    adir = Path(atlas_dir) if atlas_dir is not None else ATLAS_CARDS
    f = adir / ("%s.yaml" % cid)
    if not f.is_file():
        return False, "没有 atlas 卡 %s（不新建）" % f.name

    import yaml
    d = _CARD.read_yaml(f, {})
    d["last_verdict"] = dict(d.get("last_verdict") or {})
    # **不覆盖已有 comparison**：atlas 卡是人策展的（含 baseline_impl /
    # reproduce_note / 结论文本，有的还是 `|` 块标量）。整文件 safe_dump
    # 会把块标量拉成一行、丢掉注释与字段 —— 实测 2026-11-29 回填时把
    # rmsnorm-fused 的 comparison 从 0.894 覆盖成 1.1591（更差的一次），
    # 那是篡改策展数据。这里只补"从来没有 comparison"的卡。
    if d["last_verdict"].get("comparison"):
        return False, "已有 comparison（策展数据），不覆盖"
    # E27：跨实现比较前必须先对齐访存口径（inputs/outputs）。
    # 从卡的 semantics 块复制（E36 要求 measured 卡必须有），缺就 fail-closed。
    _sem = d.get("semantics") if isinstance(d.get("semantics"), dict) else {}
    _ins = [str(x).strip() for x in (_sem.get("inputs") or []) if str(x).strip()]
    _outs = [str(x).strip() for x in (_sem.get("outputs") or []) if str(x).strip()]
    if not _ins or not _outs:
        return False, ("卡缺 semantics.inputs/outputs —— 跨实现比较没有访存口径，"
                       "不写 comparison（E27）")
    d["last_verdict"]["inputs"] = _ins
    d["last_verdict"]["outputs"] = _outs
    d["last_verdict"]["comparison"] = {
        "baseline": name,
        "baseline_role": role,
        "cand": str(rec.get("tag") or ""),
        "cand_us": round(cand_ms * 1000.0, 1),
        "base_us": round(base_ms * 1000.0, 1),
        "ratio": round(cand_ms / base_ms, 4) if base_ms else None,
        "significant": bool(rec.get("significant")),
        "measure_mode": "event_isolated",
        "verdict": str(rec.get("decision") or ""),
        "ts": str(rec.get("ts") or ""),
    }
    # 原子写：半写文件会让 depth.py 读到坏 YAML，整卡从分母里消失
    tmp = f.with_suffix(".yaml.tmp")
    tmp.write_text(yaml.safe_dump(d, allow_unicode=True, sort_keys=False),
                   encoding="utf-8")
    tmp.replace(f)
    return True, "写 comparison: %s（%s）" % (name, role)



def _mirror_ledger(card, rec, main_path):
    """把权威记录双写一份到 `<卡>/runs/loop/<date>.jsonl`（**兼容副本**）。

    为什么双写（DISPATCH-5）：主账本 P2 之后在
    `.artifacts/<arm>/<op>_<attempt>/runs/loop/`，而旧消费者（评测侧
    `_loop_evidence`、老工具、CLAUDE.md 里的指引）都找 `<卡>/runs/loop/`。
    只留一处就会把"跑了引擎"误判成"没跑"——2026-11-29 实测 C 臂三题全被判
    `invalid:no_loop_evidence`，而账本真实存在（藏在 .artifacts 里，glob 不进隐藏目录）。

    `runs/` 在 `.gitignore`（`**/runs/`）且三臂 copytree ignore 它，所以副本
    不进仓库、也不会让 C 臂"凭空有 loop 证据"。
    """
    try:
        d = Path(card) / "runs" / "loop"
        # 单文件/仓库外部署时主账本本来就在 <卡>/runs/loop —— 不要再套一层 runs/
        if Path(main_path).parent == d:
            return
        d.mkdir(parents=True, exist_ok=True)
        try:
            rel = str(Path(main_path).relative_to(REPO_ROOT))
        except ValueError:
            rel = str(main_path)
        with (d / Path(main_path).name).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(rec, mirror_of=rel), ensure_ascii=False) + "\n")
    except OSError as e:
        print(_c("[ledger] 兼容副本写入失败（不影响主账本）：%s: %s"
                 % (type(e).__name__, e), WARN), flush=True)



def append_record(card, rec):
    """写流水。噪声记录进 `runs/loop/noise/`，不进权威流（`runs/loop/*.jsonl`）。

    隔离而不是丢弃：证据要留，但它不能参与 D4 轮次 / calibrate / recall 的统计。

    ★ P4-B（2026-12-06）：落盘前**强制标注 purpose / exempt_reason**。
    `purpose=ablation/calibration` 的记录只允许跳过语言/层级门执行，其判定在
    这里被归一成不可主张的判定名（`ABLATION_ONLY` / `CALIBRATION_ONLY`），
    不参与冠军链、晋升、方向证伪、层统计与可 claim 交付物。
    判定归一的理由：改「消费者」要改 plan/claim/promote/atlas 十几处且彼此易
    漂移；记录是所有消费者的共同输入，在**唯一写入口**归一一处生效。
    """
    if annotate_record_purpose is not None:
        try:
            annotate_record_purpose(rec, load_candidates(card))
        except Exception as _pe:                 # noqa: BLE001
            # 标注失败不许让实验白跑：降级为不带 purpose 的旧记录，但留告警。
            print("[purpose] 记录标注失败（不影响本轮落盘）：%s: %s"
                  % (type(_pe).__name__, _pe), file=sys.stderr)
    d = db_dir(card)
    if is_noise_record(rec):
        d = d / NOISE_DIR
        d.mkdir(parents=True, exist_ok=True)
        rec = dict(rec, quarantined="baseline MAD 超熔断线，未形成决策（重跑或作废）")
    f = d / (time.strftime("%Y%m%d") + ".jsonl")
    with f.open("a") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    # 兼容副本：旧消费者只找 <卡>/runs/loop/（噪声记录不双写：它被隔离了）
    if not is_noise_record(rec):
        _mirror_ledger(card, rec, f)
    # P0：实测写回 atlas 卡，让 floor.py 对**任意**算子都能算出地板。
    # 放在落盘之后：先用日志留痕，再改卡；卡写失败也不能让这一轮白跑。
    try:
        _ok, _why = sync_atlas_measurement(card, dict(rec, _record_path=str(f)))
        if _ok:
            print("[atlas] " + _why, flush=True)
    except Exception as _e:                     # noqa: BLE001
        print(_c("[atlas] 写回失败（不影响本轮记录）：%s: %s"
                 % (type(_e).__name__, _e), WARN), flush=True)
    # D3 的账：跟谁比（depth.py 只读 last_verdict.comparison）
    try:
        _ok, _why = sync_atlas_comparison(card, dict(rec))
        if _ok:
            print("[atlas] " + _why, flush=True)
    except Exception as _e:                     # noqa: BLE001
        print(_c("[atlas] comparison 写入失败（不影响本轮记录）：%s: %s"
                 % (type(_e).__name__, _e), WARN), flush=True)
    # **memory 索引**（ENGINE.md §二：memory/ 只由 engine 写）。
    # 只索引权威流水里的记录：噪声记录已被隔离，它们没形成决策，索引了会污染检索。
    # 字段 = runs/loop 那份原样 + card，两者可逐字段对账，不做二次加工。
    # 三条闸：① 全局开关（测试可关）② 在 pytest 下自动关（防漏配）
    # ③ 卡片目录必须在仓库内（临时卡绝不进跨卡索引）。
    # 实测教训：只加开关不够 —— 4 个测试文件都会调 append_record，
    # 漏一个就灌 43 条假记录进真实索引。
    _under_pytest = "pytest" in sys.modules
    _card_in_repo = REPO_ROOT in card.resolve().parents
    if MEMORY_WRITE and not _under_pytest and _card_in_repo \
            and not is_noise_record(rec):
        try:
            mf = REPO_ROOT / "memory" / "ledger.jsonl"
            mf.parent.mkdir(parents=True, exist_ok=True)
            with mf.open("a") as fh:
                fh.write(json.dumps(dict(rec, card=card.name), ensure_ascii=False) + "\n")
        except OSError:
            pass        # memory 是索引不是权威：写不进去不该让实验失败
    return f
