#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""loop 的一次性动作子命令（P3.3 附加层 = 计划 §3.2 的 loop_actions.py）。

probe / record / claim / report / impl-broken / direction-refuted /
stalled / refute / verify / adopt / toolbox 的执行与 e2e 门。
**纯搬运**，函数体未改。"""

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
_LEDGER = _sibling("loop_ledger")
_GATES = _sibling("loop_gates")
_IMPL = _sibling("loop_impl")
_POLICY = _sibling("purpose_policy")   # P4-B：purpose 豁免的唯一判据源
_engine = _sibling  # loop.py::_engine 的同实现（按路径加载）

# ---- 跨模块名字（纯搬运：定义仍在原模块，这里只做名字引用）----
REPO_ROOT = _OUTPUT.REPO_ROOT
WARN = _OUTPUT.WARN
_add_direction = _OUTPUT._add_direction
_c = _OUTPUT._c
_cand_block = _OUTPUT._cand_block
_entry_indent = _OUTPUT._entry_indent
_item_block = _OUTPUT._item_block
_json_line = _OUTPUT._json_line
_load_floor = _OUTPUT._load_floor
_rel_to_card = _OUTPUT._rel_to_card
_set_field = _OUTPUT._set_field
_to_refuted = _OUTPUT._to_refuted
_to_stalled = _OUTPUT._to_stalled
_variant_backend = _OUTPUT._variant_backend
_want_json = _OUTPUT._want_json
_write_candidates = _OUTPUT._write_candidates
adopted_text = _OUTPUT.adopted_text
caliber = _OUTPUT.caliber
load_candidates = _OUTPUT.load_candidates
measure_mode = _OUTPUT.measure_mode
append_record = _LEDGER.append_record
direction_table = _LEDGER.direction_table
read_records = _LEDGER.read_records
claim_gate = _GATES.claim_gate
_report_fill = _IMPL._report_fill
_report_fragments = _IMPL._report_fragments



# 「不赚」分两类，落点不同（2026-11-23 从 CompoundingKernel 引入）：
#   refuted  机制上不成立（例：双流叠两个 GEMM 同引擎，物理不可能）⇒ **计方向预算**，可以封
#   stalled  变慢了但**结构变了**，值得留作父代 ⇒ **不计方向预算**，不封，只是不采纳
# 依据：论文 Quant/030 的最优路径 270 步里有 76 步持平或更慢，
# 最终仍从 6.25× 涨到 27.36× ——最好的结果不是从一直变快的路径长出来的。
# 所以「变慢」不能直接读成「这条路没戏」。

# verify 的口径（同为常量，不给开关去绕）：
VERIFY_TIMEOUT_S = 3600     # done_when 是外部命令，最长给 1 小时（跑真 bench 也够）

VERIFY_TAIL_LINES = 20      # 失败时只回显输出尾部 20 行，别把整份日志灌进上下文




def _five_tuple(card, doc, ab):
    """五元组行。实现在 engine/caliber.py 的 `FiveTuple`（口径的东西归口径管）。"""
    mod = _engine("caliber")
    if mod is None:                       # 单文件部署：没有兄弟模块
        return {}
    return mod.FiveTuple.of(card, doc, ab)



def _env_fingerprint():
    """环境指纹：复现的前提。取不到就写 unknown，不编。"""
    import json as _json
    import platform
    fp = {"python": platform.python_version(), "host": platform.node()}
    try:
        import torch
        fp["torch"] = torch.__version__
        fp["hip"] = getattr(torch.version, "hip", None)
        fp["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:                            # noqa: BLE001
        fp["torch"] = "unavailable"
    try:
        import subprocess as _sp
        r = _sp.run(["hy-smi"], capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            fp["hy_smi_head"] = " ".join(r.stdout.split())[:200]
    except Exception:                            # noqa: BLE001
        pass
    return fp



PROBE_NOTE = "probe 数字只用于探索；要下结论请用 run + claim"



def _probe_log(msg):
    """probe 的日志一律走 stderr：`--json` 时 stdout 必须只有一段 JSON。"""
    print(msg, file=sys.stderr)



def _probe_set_opt(args, opt, value):
    """把 `--opt value` 写进 argv 列表：有就替换值，没有就追加。"""
    if opt in args:
        i = args.index(opt)
        if i + 1 < len(args):
            args[i + 1] = value
        else:
            args.append(value)
    else:
        args += [opt, value]
    return args



def _probe_drop_opt(args, opt):
    """从 argv 列表里摘掉 `--opt value`（probe 自己决定 json/rounds）。"""
    out = []
    i = 0
    while i < len(args):
        if args[i] == opt:
            i += 2
            continue
        out.append(args[i])
        i += 1
    return out



def _probe_env(defaults):
    """选卡环境（与 cmd_run 同一套优先级，但不改 cmd_run）。

    优先级：OPS_GPU 环境变量 > 卡的 defaults.gpu > 7；外层若已用
    HIP_VISIBLE_DEVICES 限制进程，则把逻辑索引映射回物理卡号。
    """
    req = str(os.environ.get("OPS_GPU") or defaults.get("gpu", "7"))
    vis = (os.environ.get("HIP_VISIBLE_DEVICES")
           or os.environ.get("CUDA_VISIBLE_DEVICES"))
    if vis and req.isdigit():
        ids = [x.strip() for x in vis.split(",") if x.strip()]
        if int(req) < len(ids):
            req = ids[int(req)]
    return dict(os.environ, HIP_VISIBLE_DEVICES=str(req))



def _probe_floor(card, shape):
    """尝试算地板；算不出返回 None（**不编**）。"""
    try:
        f = _load_floor().resolve(card, shape=shape)
        v = getattr(f, "t_floor_us", None)
        return float(v) if v is not None else None
    except Exception:                        # noqa: BLE001
        return None



# ab.py 表达「这个变体我不测」的通用行：`variant=<name> 跳过: <reason>`
# （24 张卡的 bench/ab.py 都是这一行）。reason 原样带出，不改写。
_PROBE_SKIP_LINE_RE = re.compile(
    r"variant=(?P<name>[^\s:：,]+)\s*跳过[:：]\s*(?P<reason>.+?)\s*$")



def _probe_skip_notes(raw, stderr):
    """收集 ab.py **主动声明**的跳过说明，返回 {变体名: 原因}。

    两个来源：JSON 里的 `skipped` 字段（顶层或每个 run），以及 stderr 的
    `variant=<name> 跳过: <reason>` 行。取不到就留空，由调用方再按 .so 判定。
    """
    notes = {}

    def _add(name, reason):
        name = str(name or "").strip()
        reason = str(reason or "").strip()
        if name and reason and name not in notes:
            notes[name] = reason

    def _take(items):
        for it in items or []:
            if isinstance(it, dict):
                _add(it.get("name") or it.get("tag") or it.get("variant"),
                     it.get("reason") or it.get("reason") or it.get("message"))
            elif isinstance(it, str):
                m = re.match(r"^\s*(.+?)\s*(?:[:：]|——)\s*(.+)$", it)
                if m:
                    _add(m.group(1), m.group(2))
                else:
                    _add(it, "ab.py 报告该变体被跳过（未给原因）")

    if isinstance(raw, dict):
        _take(raw.get("skipped"))
        for run in raw.get("runs") or []:
            if isinstance(run, dict):
                _take(run.get("skipped"))
    for line in (stderr or "").splitlines():
        m = _PROBE_SKIP_LINE_RE.search(line)
        if m:
            _add(m.group("name"), m.group("reason"))
    return notes



def _probe_hip_variants(card):
    """AST 读 <卡>/_common.py 的 `HIP_VARIANTS`：{变体名: .so 文件名}。

    只读字面量，**不执行卡片代码**（执行会 import torch / 加载 .so）。
    读不出返回空 dict（调用方退回「未返回该变体」）。
    """
    import ast
    common = Path(str(card)) / "_common.py"
    try:
        tree = ast.parse(common.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError, ValueError):
        return {}
    got = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        names = {getattr(t, "id", None) for t in node.targets}
        if "HIP_VARIANTS" not in names or not isinstance(node.value, ast.Dict):
            continue
        for k, v in zip(node.value.keys, node.value.values):
            try:
                key = str(ast.literal_eval(k))
            except (ValueError, SyntaxError):
                continue
            so = None
            if isinstance(v, (ast.Tuple, ast.List)) and v.elts:
                try:
                    so = ast.literal_eval(v.elts[0])
                except (ValueError, SyntaxError):
                    so = None
            if isinstance(so, str):
                got[key] = so
    return got



def _probe_skipped(card, variants, found, notes):
    """`请求集合 − 返回集合`，逐个给出**具体、可执行**的原因。

    判定顺序（不猜）：ab.py 自己的跳过说明 → kernels/<x>.so 是否缺失 →
    兜底「ab.py 未返回」。返回顺序与 `--variants` 一致。
    """
    hip_sos = _probe_hip_variants(card)
    out = []
    for t in variants:
        if t in found:
            continue
        reason = notes.get(t)
        if not reason:
            so = hip_sos.get(t)
            if so is None:
                # 变体名后缀（fa-rms-mr4 → mr4）只在卡里真有同名 .hip 源时才算数，
                # 免得把库变体（lightop-*）误报成「缺 .so」。
                suffix = t.rsplit("-", 1)[-1]
                if (Path(str(card)) / "kernels" / ("%s.hip" % suffix)).is_file():
                    so = "%s.so" % suffix
            if so and not (Path(str(card)) / "kernels" / so).is_file():
                reason = "kernels/%s 不存在（需先编译）" % so
        if not reason:
            reason = "ab.py 未返回该变体（可能未实现/编译失败，看 stderr）"
        out.append({"name": t, "reason": reason})
    return out



def cmd_probe(a):
    """探索性测量：一次 bench 出数，**不进账本、不走六道门、永不可 claim**。

    与 `run`（正式测量）的区别：

    ==========  ==============================  =============================
                run                             probe
    ==========  ==============================  =============================
    进账本      是（runs/loop/*.jsonl）          否（本命令不写账本）
    六道门      全走                            不走（不查候选登记/方向预算/
                                                base role/done_when/天花板）
    可 claim    可以                            永不（输出 claimable=false）
    用途        要下结论/进报告                 探索、选型、试参数
    耗时        数十秒 + 流程                   一次 bench，秒级
    ==========  ==============================  =============================

    测量仍复用卡自己的 `bench/ab.py`（与 run 相同的 argv 构造），只是把
    `--rounds` 设小（默认 3）。`--json` 时 stdout 只有一段 JSON，日志走 stderr。
    """
    card = a.card
    variants = [v.strip() for v in (a.variants or "").split(",") if v.strip()]
    if not variants:
        _probe_log("probe 需要 --variants（逗号分隔的变体名，例如 --variants a,b）")
        return 2
    if not a.shape:
        _probe_log("probe 的 --shape 不能为空（shapes.yaml 里的档位名）")
        return 2

    cands = load_candidates(card)
    d = dict(cands.get("defaults") or {})
    bench = card / d.get("bench", "bench/ab.py")
    if not bench.exists():
        _probe_log("probe 拒绝：本卡没有 A/B 适配器 %s" % bench)
        return 2

    # 复用 run 的 argv 构造：卡片自己声明 bench_args（形状/base/口径），
    # probe 只覆盖本次要测的 variants 与 shape，并把 rounds 设小。
    bench_args = [str(x) for x in (d.get("bench_args") or [])]
    # 输出路径与轮数由 probe 掌控：卡片 bench_args 里若也写了，摘掉免得覆盖。
    bench_args = _probe_drop_opt(bench_args, "--json")
    bench_args = _probe_drop_opt(bench_args, "--rounds")
    _probe_set_opt(bench_args, "--shape", str(a.shape))
    _probe_set_opt(bench_args, "--variants", ",".join(variants))
    env = _probe_env(d)

    # ab.py 的中间产物放临时目录：**不碰 runs/loop/**（那会让 probe 污染账本）。
    import tempfile
    with tempfile.TemporaryDirectory(prefix="loop-probe-") as td:
        ab_json = Path(td) / "_ab.json"
        cmd = [sys.executable, str(bench), "--json", str(ab_json),
               "--rounds", str(int(a.rounds or 3)), *bench_args]
        _probe_log("$ HIP_VISIBLE_DEVICES=%s %s"
                   % (env.get("HIP_VISIBLE_DEVICES"), " ".join(cmd)))
        # ab.py 自己也会往 stdout/stderr 打进度。probe 的 stdout 只能是那段
        # JSON，所以整份子进程输出都转过去给 stderr。
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        for stream in (proc.stdout, proc.stderr):
            if stream and stream.strip():
                _probe_log(stream.rstrip())
        rc = proc.returncode
        if not ab_json.exists():
            _probe_log("probe 失败：ab.py rc=%d（未产出 %s）" % (rc, ab_json))
            return 1
        try:
            raw = json.loads(ab_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            _probe_log("probe 失败：读不懂 ab.py 的 JSON：%s: %s" % (type(e).__name__, e))
            return 1
        # 真 ab.py 在「一个变体都没测到」时就是 rc=1，但 JSON 照样写全。
        # 不能仅凭 rc 判失败——那等于又一次静默丢变体。继续解析，rc 由结果裁决。
        if rc != 0:
            _probe_log("probe 注意：ab.py rc=%d，但已产出 JSON，按其中结果继续" % rc)
        ab_stderr = proc.stderr or ""

    # ab.py 输出契约：{"caliber": {..., "rounds": N}, "measure_mode": ...,
    #                   "runs": [{"variants": [{"tag","ms","mad",...}]}]}
    found = {}
    for run in raw.get("runs") or []:
        for v in run.get("variants") or []:
            tag = v.get("tag")
            if tag in variants and tag not in found and v.get("ms") is not None:
                found[tag] = v
    # `iters` 必须是**单轮内的真实迭代次数**（bench_fn 的 iters_per_round），
    # 不是 AB 的轮数。原实现取 `caliber.rounds`（默认 3）⇒ 交付物永远被判
    # 「iters=3 < 下限 50」而写不出来 ⇒ 五元组不完整 ⇒ can_promote 永远 False
    # （2026-12-05 实测 flash-mla：每次都说"用 --iters 50 重跑"，但 run 根本没有
    #  --iters 这个参数 —— 提示与接口自相矛盾）。
    _cal = raw.get("caliber") or {}
    # 与 `deliverable.py` / 本文件 cmd_run 的取值顺序**保持一致**：
    # `iters` 优先，再 `iters_per_round`。原先这里反着写，同一条记录两处
    # 能算出不同的 iters（交付物与账本不一致的隐患）。
    iters = int(_cal.get("iters") or _cal.get("iters_per_round")
                or _cal.get("rounds") or a.rounds or 3)
    measure_mode = (raw.get("measure_mode")
                    or ("event_isolated" if "event_isolated" in bench_args
                        else "back_to_back"))
    floor_us = _probe_floor(card, a.shape)
    # **薄不能丢信息**：请求了 N 个、只回来 M 个，剩下 N−M 个必须逐个说明
    # 为什么没回来（判定见 _probe_skipped，不靠猜）。
    skipped = _probe_skipped(card, variants, found, _probe_skip_notes(raw, ab_stderr))

    out = {
        "card": card.name,
        "shape": a.shape,
        "measure_mode": measure_mode,
        "claimable": False,
        "note": PROBE_NOTE,
        "variants": [
            {"name": t, "ms": found[t].get("ms"), "mad": found[t].get("mad"),
             "iters": iters}
            for t in variants if t in found
        ],
        "skipped": skipped,
        "floor_us": floor_us,
    }

    if _want_json(a):
        _json_line(json.dumps(out, ensure_ascii=False))
    else:
        print("probe · %s · shape=%s · mode=%s · claimable=false"
              % (out["card"], out["shape"], out["measure_mode"]))
        print("  %-28s %12s %12s %6s" % ("variant", "ms", "mad", "iters"))
        for v in out["variants"]:
            print("  %-28s %12.6f %12.6f %6d"
                  % (v["name"], float(v["ms"]),
                     float(v["mad"]) if v["mad"] is not None else float("nan"),
                     v["iters"]))
        if skipped:
            if len(skipped) == 1:
                print("跳过 1 个：%s —— %s"
                      % (skipped[0]["name"], skipped[0]["reason"]))
            else:
                print("跳过 %d 个：%s"
                      % (len(skipped),
                         "；".join("%s —— %s" % (s["name"], s["reason"])
                                   for s in skipped)))
        print("  floor: %s"
              % ("%.1f µs" % floor_us if floor_us is not None else "算不出（null）"))
        print("  note: %s" % PROBE_NOTE)

    if not out["variants"]:
        _probe_log("probe 一个都没测到：%s"
                   % "；".join("%s（%s）" % (s["name"], s["reason"])
                               for s in skipped))
        return 2
    return 0



def cmd_record(a):
    """把**agent 自己做的**实验记进账本。不判定快慢，只保证可审计。

    这是"自由迭代 + 强制留痕"：agent 用自己喜欢的方式测，
    但要想让结论成立，必须能通过 `claim` 的五项审计。
    """
    card = a.card

    def _fail(why):
        print(_c(why, WARN))
        if _want_json(a):
            _json_line(json.dumps({"ok": False, "reason": why}, ensure_ascii=False))
        return 2

    if not a.command:
        return _fail("拒绝记录：缺 --command（复跑命令）。没有复跑方式的结果不可复现，"
                     "不能进账本。")
    if not a.impl:
        return _fail("拒绝记录：缺 --impl（`<文件>:<入口>`）。复测方靠它找到实现。")
    if a.mode not in ("event_isolated", "event_batched", "end_to_end", "back_to_back"):
        return _fail("拒绝记录：--mode 必须是 event_isolated / event_batched / end_to_end / back_to_back。")
    if a.ms is None or a.ms <= 0:
        return _fail("拒绝记录：缺 --ms（实测中位耗时，毫秒）。")
    delta = None
    if a.base_ms:
        delta = (a.ms - a.base_ms) / a.base_ms * 100.0
    rec = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "card": card.name,
        "tag": a.tag,
        "skv": a.skv or 0,
        "direction": a.direction,
        "shape": {"shape": a.shape} if a.shape else {},
        "base_ms": a.base_ms, "base_mad": 0.0,
        # 纪律 3：record 的 base_ms 来自账本（没有同窗口重测）⇒ ledger，
        # 此时 Δ 只作参考、不许写进报告结论。
        "base_source": ("ledger" if a.base_ms else None),
        "cand_ms": a.ms, "mad": a.mad or 0.0,
        "delta_pct": delta,
        "decision": "RECORDED_EXTERNAL",
        "reason": "由 agent 自行测量后经 `record` 记账；快慢与合理性由 `claim` 审计",
        "measure_mode": a.mode,
        "impl": a.impl,
        "command": a.command,
        # ---- B2（2026-12-04）：与 cmd_run 同三个字段 ----
        # backend 从 impl 路径/变体名判；level 由 record 不产候选，
        # 只能 unknown（不猜层）；action 明确是 ab_test（record 就是补记一次测量）。
        "level": "unknown",
        "action": "ab_test",
        "backend": _variant_backend(card, a.tag),
        "env": _env_fingerprint(),
        "acc_ok": bool(a.max_ulp is not None and a.max_ulp <= (a.tol_ulp or 2)),
        "acc": ({"1": {"tag": a.tag, "max_ulp": a.max_ulp,
                       "cosine": a.cosine}} if a.max_ulp is not None else {}),
        "notes": a.notes,
        "recorded_by": "agent",
    }
    written = append_record(card, rec)
    print("已记账：%s / %s  %.4f ms（口径 %s）" % (card.name, a.tag, a.ms, a.mode))
    print("下一步：`loop.py -C %s claim --tag %s` 审计五项性质" % (card, a.tag))
    if _want_json(a):
        _json_line(json.dumps({
            "ok": True,
            "tag": a.tag,
            "path": _rel_to_card(written, card),
            "decision": "RECORDED_EXTERNAL",
        }, ensure_ascii=False))
    return 0



# claim 审计的五项（业主点名的五件事）
# 每项检查的**机器 key**：--json 输出与会话控制流只用它，不再解析中文文案
CLAIM_CHECK_KEYS = {
    "口径可 claim": "caliber",
    "可复现": "reproducible",
    "实现可定位": "impl",
    "环境已冻结": "env",
    "有精度证据": "evidence",
}


CLAIM_CHECKS = (
    # `event_batched` = 与 opbench/harness 完全同协议（每轮 event、循环外同步、
    # L2 flush 在 event 对之外）。它同样量的是 GPU 时间，可 claim；
    # 而 event_isolated（每次调用同步）会把 Python 派发算进去，两者不可混比。
    ("口径可 claim",
     lambda r: str(r.get("measure_mode")) in ("event_isolated", "event_batched"),
     "measure_mode=event_isolated / event_batched（back_to_back 永远不可 claim）"),
    ("可复现", lambda r: bool(r.get("command")),
     "记录里有完整复跑命令（--command）"),
    ("实现可定位", lambda r: bool(r.get("impl")),
     "记录里有 `<文件>:<入口>`（--impl），复测方不必猜"),
    ("环境已冻结", lambda r: isinstance(r.get("env"), dict) and bool(r.get("env"))
     and r["env"].get("torch") not in (None, "unavailable"),
     "记录里有环境指纹（torch/hip/device）"),
    ("有精度证据", lambda r: str(r.get("evidence_kind") or "") in
     ("independent_reference", "vendor_library"),
     "证据种类必须是 independent_reference / vendor_library；"
     "self-consistent-only（只有模型自写 judge）判 FAIL：无独立核验，不能声称数值正确"),
)



def cmd_claim(a):
    """审计一条记录是否满足五项性质。**任一项不过就 FAIL。**

    `--json` 输出 `{tag, found, verdict, exit_code, checks:[{key,name,passed,why}],
    reasons:[key...]}` —— 会话控制流（driver/iterate）只许读它，不再解析中文文案。
    """
    want_json = _want_json(a)
    recs = [r for r in read_records(a.card) if r.get("tag") == a.tag]
    if not recs:
        if want_json:
            _json_line(json.dumps({"tag": a.tag, "found": False, "verdict": "NO_RECORD",
                                   "exit_code": 1, "checks": [], "reasons": ["no_record"]},
                                  ensure_ascii=False))
        else:
            print(_c("没有 tag=%r 的记录 —— 先 run 或 record" % a.tag, WARN))
        return 1
    rec = recs[-1]
    # ★ P4-B（2026-12-06）：**豁免 purpose 的记录硬拒 claim**。
    # 判据只在 purpose_policy；这里不重复写 == "ablation"/"calibration"。
    # 输出与正常 FAIL 同一 JSON 契约（{tag,found,verdict,exit_code,checks,reasons}），
    # 调用方的控制流不用为它分叉。
    _pblock = ""
    if _POLICY is not None:
        _pblock = _POLICY.claim_block_reason(rec)
        if not _pblock:
            try:
                _pc = _POLICY.candidate_for_record(load_candidates(a.card), rec)
            except Exception:                            # noqa: BLE001
                _pc = None
            if _pc is not None:
                _pblock = _POLICY.claim_block_reason(_pc)
    if _pblock:
        if want_json:
            _json_line(json.dumps({
                # verdict 沿用既有契约值 FAIL：调用方按「FAIL + reasons」分流，
                # 新增一个 verdict 值等于改契约（P4-B 只加 reason，不改形状）。
                "tag": a.tag, "found": True, "verdict": "FAIL",
                "exit_code": 1, "checks": [], "reasons": ["purpose_exempt"],
                "purpose": _POLICY.purpose_of(rec) if _POLICY is not None else None,
                "why": _pblock}, ensure_ascii=False))
        else:
            print(_c("✗ 不可 claim：%s" % _pblock, WARN))
            print("（消融对照/校准复测只产出归因与认证数据；要 claim 请把它登记成 "
                  "purpose: performance 的候选并跑出新记录）")
        return 1
    checks, reasons, ok = [], [], True
    for name, fn, why in CLAIM_CHECKS:
        try:
            passed = bool(fn(rec))
        except Exception:                        # noqa: BLE001
            passed = False
        key = CLAIM_CHECK_KEYS.get(name, name)
        checks.append({"key": key, "name": name, "passed": passed, "reason": why})
        if not passed:
            reasons.append(key)
            ok = False
    # ★ 死锁2 修复（2026-12-03）：**单一真源**。
    # 原来 cmd 的 VERDICT 只由 CLAIM_CHECKS 决定，而 plan_next/claim_state/
    # promote 用的是 claim_gate —— 两份判据不同源，于是「审计 PASS，但 next 仍
    # 推 claim」（agent 重跑同一条命令永远 PASS，出不去，实测死循环）。
    # 现在 VERDICT = CLAIM_CHECKS 全过 **且** claim_gate 过；
    # gate 的 reason（caliber_incomplete / not_significant / accuracy_missing /
    # evidence_unverified）并进 reasons，人读/机器读两份输出一致。
    # CLAIM_CHECKS 保留：它给出五项**逐项可读**的细目（业主点名的五件事），
    # 但它不再单独有否决/放行权。
    try:
        _gate_ok, _gate_why = claim_gate(rec)
    except Exception as _e:                      # noqa: BLE001
        _gate_ok, _gate_why = False, ["claim_gate 跑不起来: %s" % _e]
    if not _gate_ok:
        ok = False
        for _r in _gate_why:
            if _r not in reasons:
                reasons.append(_r)
        # 五项细目里哪一项被 gate 判负：把 gate 的 reason 打进对应行的 why。
        # **不加新 check 行**：checks 的 key 集合是既有契约
        # （test_claim_gate.py::test_json_shape 钉死「五项 + stamp」），
        # 只在已有行上补说明，verdict 由 gate 决定。
        _row_explain = {
            "caliber_incomplete": ("caliber", "claim_gate：口径五问不全"),
            "not_significant": ("evidence", "claim_gate：差异不显著（significant=false）"),
            "accuracy_missing": ("evidence", "claim_gate：无精度证据（acc_ok=false）"),
            "evidence_unverified": ("evidence", "claim_gate：证据不是独立核验"),
        }
        for _r in _gate_why:
            _pair = _row_explain.get(str(_r))
            if not _pair:
                continue
            for _row in checks:
                if _row.get("key") == _pair[0]:
                    _row["gate_reason"] = _pair[1]
    # 五元组（PLAN-CALIBER-STAMP §4.2）：**不阻断 claim，但必须可见** ——
    # claim 回答「这个数能不能用」，五元组回答「它能不能进比较表」，两件事。
    try:
        stamp_problems = caliber.stamp_problems if caliber else (
            lambda doc: ["caliber.py 加载失败"])
        _bs = None
        for _cand in (getattr(a, "bench_std", None),
                      getattr(a, "card", None) and Path(a.card) / "results" / "bench_std.json"):
            if _cand and Path(_cand).is_file():
                _bs = json.loads(Path(_cand).read_text(encoding="utf-8"))
                break
        _probs = ["未找到 bench_std.json"] if _bs is None else stamp_problems(_bs)
    except Exception as e:                       # noqa: BLE001
        _probs = ["五元组检查异常: %s" % e]
    checks.append({"key": "stamp", "name": "数字五元组完整",
                   "passed": not _probs,
                   "reason": ("齐全，可进比较表" if not _probs
                           else "缺：%s —— 不阻断 claim，但不可进入比较表"
                           % "; ".join(_probs)),
                   "blocking": False})

    # ★ 性能交付门（2026-12-05 业主口径）：**交付 = 达到 roofline 指标，不是跑赢基线。**
    #
    # 真实失败（真 Claude 臂 attempt-8，2026-12-05 20:50）：性能目标已经印在
    # `loop.py next` 首屏（「达成率 41.9% / 目标 70% → 未达标，还有 1 项」），
    # agent 仍然在踩过 `must_beat` 后收工，而 `claim` 给它 **PASS** ——
    # 根因是这道门只做到「显示」，没做到「拦截」。`claim` 是「这条记录能不能
    # 算数」的唯一机器裁决，所以性能未达标必须在这里 FAIL。
    #
    # 三种放行，两条纪律：
    #   · `met` / `ceiling`  → 达标或已到物理极限，正常放行；
    #   · `unknown`          → **不拿未知当未达标**（会把缺数据的卡永久锁死），
    #                          也不拿它当达标（next 首屏文案已写明缺什么）；
    #   · `perf_targets` 不可用 → 不阻断（保持原行为，别把流程锁死）。
    #
    # ★ **没有例外开关**（业主 2026-12-05 裁定）：真臂 attempt-11 实测 agent 会
    #   读源码翻出 `--allow-short` 自己写理由绕过。我们做性能优化，交付判据就是
    #   达标/触顶；认为目标本身不可达 → 修卡内 roofline/contract（数据错就修数据），
    #   不在 claim 层开口子。
    #
    # **不新增 check 行**：`checks` 的 key 集合是既有契约（五项 + stamp，
    # test_claim_gate.py::test_json_shape 钉死）。性能结论走 `reasons`，
    # 与 claim_gate 失败的机制一致 —— verdict 由门决定，reasons 说明为什么。
    _perf_blocked, _perf_why, _perf_ev = False, "", {}
    try:
        _pt = _engine("perf_targets")
    except Exception:                                # noqa: BLE001
        _pt = None                                   # 模块加载失败 → 不阻断
    if _pt is not None:
        try:
            _perf_blocked, _perf_why, _perf_ev = _pt.gate(a.card)
        except Exception as _e:                      # noqa: BLE001
            _perf_blocked, _perf_why, _perf_ev = (
                False, "性能目标评估失败(%s)" % _e, {})
    _perf_note = ""
    if _perf_blocked:
        # **没有例外开关**：short 一律 FAIL。见上方注释（attempt-11 实证）。
        ok = False
        if "perf_target_not_met" not in reasons:
            reasons.append("perf_target_not_met")
        _perf_note = str(_perf_why)
    if want_json:
        _json_line(json.dumps({"tag": a.tag, "found": True,
                               "verdict": "PASS" if ok else "FAIL",
                               "exit_code": 0 if ok else 1,
                               "checks": checks, "reasons": reasons},
                              ensure_ascii=False))
        return 0 if ok else 1
    print("审计 %s / %s（记录时间 %s）" % (a.card.name, a.tag, rec.get("ts")))
    print("")
    for c in checks:
        print("  %s %-12s %s" % ("✓" if c["passed"] else "✗", c["name"], c["reason"]))
    print("")
    if _perf_note:
        print("  " + _c("性能交付门：%s" % _perf_note, WARN))
        print("  交付判据是 roofline 指标（带宽 / 算力 / 达成率），不是「跑赢基线」：")
        print("    · 把 next 首屏标 `short` 的项压到目标，或压到物理触顶（ceiling）；")
        print("    · **没有例外开关**：认为目标本身不可达 → 修卡内 roofline/contract"
              "（数据错就修数据），不要在 claim 层绕。")
    if ok:
        print("结论：**PASS** —— 这条结论可以进报告（五项性质齐全）")
        return 0
    print(_c("结论：**FAIL** —— 缺项不能靠文字补，补完重新 record", WARN))
    return 1



def cmd_report(a):
    # 只渲染性能实验记录：verify 记录没有 skv/cand_ms，混进来会把交付表打崩
    recs = [r for r in read_records(a.card) if "skv" in r and "cand_ms" in r]
    # ★ P4-B（2026-12-06）：豁免 purpose 的记录**硬拒进入交付表**。
    # 它们只允许跳过语言/层级门做对照/校准，不构成「快了 x%」的主张；
    # 混进 report 会让读交付表的人（和 harness）把它们当真实收益。
    _exempt = [r for r in recs
               if _POLICY is not None
               and _POLICY.is_exempt_purpose(_POLICY.purpose_of(r))]
    if _exempt:
        recs = [r for r in recs if r not in _exempt]
        print(_c("[report] 已排除 %d 条 purpose 豁免记录（ablation/calibration 的"
                 "数字不参与交付主张）" % len(_exempt), WARN))
        if not recs:
            print("（没有可交付的性能记录：豁免记录不进交付表）", flush=True)
            if _want_json(a):
                _json_line(json.dumps({"rows": [], "held": []}, ensure_ascii=False))
            return 1
    frags = _report_fragments()
    if not recs:
        print(_report_fill(frags["cr_empty"]))
        if _want_json(a):
            _json_line(json.dumps({"rows": [], "held": []}, ensure_ascii=False))
        return 1
    # 每个 (skv, tag) 取**可 claim 的记录里最快的一条**；一条都不可 claim 时
    # 才退回"最快的"（那是给 held 表展示原因用的）。
    #
    # ★ 2026-12-05：原实现只按 cand_ms 最小选，于是把一条**不可 claim** 的
    # INCONCLUSIVE（0.1955 ms）选出来，而真正满足 claim_gate 的 ACCEPTED
    # 记录（0.2262 ms）被盖住 ⇒ report 永远显示 accuracy_missing，
    # 冠军链据此判"没有可 claim 的冠军"（实测 flash-mla maxn32）。
    best = {}
    best_ok = {}
    for r in recs:
        key = (r["skv"], r["tag"])
        if key not in best or r["cand_ms"] < best[key]["cand_ms"]:
            best[key] = r
        if claim_gate(r)[0] and (key not in best_ok
                                 or r["cand_ms"] < best_ok[key]["cand_ms"]):
            best_ok[key] = r
    for key, r in best_ok.items():
        best[key] = r                      # 可 claim 的优先，哪怕不是最快
    rows, held = [], []
    for (skv, tag), r in sorted(best.items()):
        ok, reasons = claim_gate(r)
        (rows if ok or getattr(a, "all", False) else held).append((skv, tag, r, reasons))

    if rows:
        print(_report_fill(frags["cr_table"]))
        for skv, tag, r, reasons in rows:
            tail = r["decision"] if not reasons else "%s (held: %s)" % (
                r["decision"], ",".join(reasons))
            print(_report_fill(
                frags["cr_row"],
                skv=skv, tag=tag,
                base="%.4f" % r["base_ms"], cand="%.4f" % r["cand_ms"],
                delta="%+.1f%%" % r["delta_pct"],
                fm="%.2fx" % r["fm_ratio"] if r.get("fm_ratio") else "-",
                maxdiff="%.2e" % (r.get("maxdiff") or 0.0),
                tail=tail))

    if held:
        print(_report_fill(frags["cr_held"], n=len(held)))
        for skv, tag, r, reasons in held:
            print(_report_fill(frags["cr_held_item"],
                               tag=tag, skv=skv, reasons=", ".join(reasons)))
        print(_report_fill(frags["cr_help"]))
    if _want_json(a):
        def _row(t):
            skv, tag, r, reasons = t
            return {"skv": skv, "tag": tag, "decision": r.get("decision"),
                    "base_ms": r.get("base_ms"), "cand_ms": r.get("cand_ms"),
                    "delta_pct": r.get("delta_pct"), "measure_mode": r.get("measure_mode"),
                    "acc_ok": r.get("acc_ok"), "held": list(reasons or [])}
        _json_line(json.dumps({"rows": [_row(t) for t in rows],
                               "held": [_row(t) for t in held]}, ensure_ascii=False))
    return 0





def cmd_impl_broken(a):
    """实现级失败：留在 optimize 修，**不消耗方向预算**；连挂 N 次该实现判死。"""
    card = a.card
    p = card / "candidates.yaml"
    cands = load_candidates(card)
    cand = next((c for c in cands["candidates"]
                 if isinstance(c, dict) and c.get("id") == a.tag), None)
    if cand is None:
        print(_c("拒绝：%s 不在 candidates 段里（先把它写进队列，再谈失败次数）" % a.tag, WARN))
        return 2
    fails = list(cand.get("fails") or [])
    fails.append("%s %s" % (time.strftime("%Y-%m-%d"), a.reason))
    n = len(fails)
    direction = cand.get("direction")
    text = p.read_text()
    text = _set_field(text, _cand_block(text, a.tag),
                      _entry_indent(text, "candidates", a.tag), "fails", fails)
    dead = n >= MAX_IMPL_FAILS
    if dead:
        text = _to_refuted(text, a.tag, "连挂 %d 次：%s" % (n, "；".join(fails)), "impl", direction)
    _write_candidates(p, text)
    append_record(card, {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "card": card.name, "tag": a.tag,
        "direction": direction, "decision": "IMPL_BROKEN", "n": n,
        "exhausted": dead, "reason": a.reason,
    })
    if dead:
        print("%s 连挂 %d 次 ⇒ 这个实现判死（已进 refuted，kind=impl）。" % (a.tag, n))
        if direction:
            print("方向 %s 的预算**没有**被消耗 —— 换个实现重来，别换方向。" % direction)
    else:
        print("%s 记一次实现失败（%d/%d）：修实现；方向预算没动。"
              % (a.tag, n, MAX_IMPL_FAILS))
        if n + 1 >= MAX_IMPL_FAILS:
            print(_c("下一次再挂就判死这个实现。", WARN))
    return 0



def cmd_direction_refuted(a):
    """方向级失败：回 op-constrain 重定约束；证伪 N 次封方向，拒绝再受理同类候选。

    **证否需要两条独立证据**（§10.8.1，opt 的实际做法）：
      · A gather：「单 kernel −0.84%」+「端到端 +3.2%」= 两条独立口径
      · combine 融 gemm2：流量账（cost_account，0 次实验）= 结构性证据
    单一口径的「更慢」不足以否掉一个方向 —— 今天三条无效负结论就是这么来的。
    """
    card = a.card
    p = card / "candidates.yaml"
    cands = load_candidates(card)
    cand = None
    if a.tag:
        cand = next((c for c in cands["candidates"]
                     if isinstance(c, dict) and c.get("id") == a.tag), None)
    # ★ P4-B（2026-12-06）：**豁免 purpose 不消耗方向预算**。
    # 消融对照/校准复测不是「这个方向不行」的证据；拿它 direction-refuted
    # 一次就吃掉 1/2 次预算，等于用对照实验替真候选封方向（attempt-64 后门）。
    if _POLICY is not None and cand is not None and _POLICY.is_exempt_purpose(cand):
        print(_c("拒绝：%s 是 purpose=%s 豁免件（%s）—— 豁免用途不消耗方向预算，"
                 "也不参与方向证伪；证伪请用负责该方向的 performance 候选"
                 % (a.tag, _POLICY.purpose_of(cand), _POLICY.exempt_reason_of(cand)),
                 WARN))
        return 2
    dir_id = a.direction or (cand or {}).get("direction")
    if not dir_id:
        if a.tag and cand is None:
            print(_c("拒绝：%s 不在 candidates 段里，且没给 --direction" % a.tag, WARN))
        else:
            print(_c("拒绝：这个候选没声明 direction，方向预算无从计。"
                     "补 direction: 或直接给 --direction <id>", WARN))
        return 2

    # 证否要两条独立证据（§10.8.1）。放在方向解析之后：先把「方向都没声明」这类
    # 用法错误报出来，再谈证据 —— 否则错误提示会指向错的地方。
    _sd = _engine("selfdev")
    if _sd is not None:
        _evp = _sd.refutation_evidence_problems(getattr(a, "evidence", None))
        if _evp:
            for _p in _evp:
                print(_c(_p, WARN))
            return 2
    table = direction_table(cands)
    text = p.read_text()
    info = table.get(str(dir_id))
    if info is None:
        text = _add_direction(text, dir_id, statement=a.reason)
        refutes, status = 0, "open"
        print("directions 段里没有 %s，已建条目（statement 待补）" % dir_id)
    else:
        refutes, status = info["refutes"], info["status"]
    refutes += 1
    if refutes >= MAX_DIRECTION_REFUTES:
        status = "exhausted"
    _ind = _entry_indent(text, "directions", str(dir_id))
    text = _set_field(text, _item_block(text, "directions", str(dir_id)), _ind, "refutes", refutes)
    text = _set_field(text, _item_block(text, "directions", str(dir_id)), _ind, "status", status)
    if cand is not None:
        text = _to_refuted(text, a.tag, a.reason, "direction", str(dir_id))
    _write_candidates(p, text)
    append_record(card, {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "card": card.name, "tag": a.tag,
        "direction": str(dir_id), "decision": "DIRECTION_REFUTED",
        "refutes": refutes, "exhausted": refutes >= MAX_DIRECTION_REFUTES, "reason": a.reason,
        # 两证据门的原始证据随记录落账（事后能查「凭什么否的」）
        "evidence": [str(x) for x in (getattr(a, "evidence", None) or [])],
    })
    print("方向 %s 已证伪 %d/%d —— %s" % (dir_id, refutes, MAX_DIRECTION_REFUTES, a.reason))
    if refutes >= MAX_DIRECTION_REFUTES:
        print(_c("方向 %s 已封：loop.py 不再受理 direction=%s 的任何候选。"
                 "下一个候选必须来自 op-constrain 重定后的约束。" % (dir_id, dir_id), WARN))
    else:
        print("回 op-constrain：这条约束不成立，重定一个再开候选。")
    return 0



def cmd_stalled(a):
    """候选变慢但结构变了：留作父代，**不耗方向预算、不封方向**。

    要求 `--what-changed` 写清结构上变了什么。没有它，「变慢」就退化成
    「试过，慢」——既违反本仓库的结论纪律，也没法被后续候选当父代复用。
    """
    card = a.card
    p = card / "candidates.yaml"
    cands = load_candidates(card)
    what_changed = str(getattr(a, "what_changed", "") or "").strip()
    if not what_changed:
        print(_c("拒绝：stalled 必须带 --what-changed（结构上变了什么）。"
                 "只写「变慢」等于「试过，慢」，既不能当父代也没法迁移。", WARN))
        return 2
    cand = None
    if a.tag:
        cand = next((c for c in cands["candidates"]
                     if isinstance(c, dict) and c.get("id") == a.tag), None)
    direction = a.direction or (cand or {}).get("direction")

    text = p.read_text()
    text = _to_stalled(text, a.tag, a.reason, what_changed, direction,
                       ratio=getattr(a, "ratio", None))
    _write_candidates(p, text)
    append_record(card, {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "card": card.name, "tag": a.tag,
        "direction": direction, "decision": "STALLED",
        "what_changed": what_changed, "reason": a.reason,
        "ratio_vs_parent": getattr(a, "ratio", None),
    })
    print("候选 %s 已记入 stalled（结构变了：%s）" % (a.tag, what_changed))
    print("  → 不耗方向预算。它可以被当成后续候选的 parent："
          "loop.py 不限制从 stalled 节点再出发。")
    if direction:
        table = direction_table(load_candidates(card))
        info = table.get(str(direction)) or {}
        print("  → 方向 %s 的计数不变（仍是 %s/%d）"
              % (direction, info.get("refutes", "?"), MAX_DIRECTION_REFUTES))
    return 0



def cmd_refute(a):
    print(_c("refute 已拆成两条（P0-3）：", WARN))
    print("  impl-broken <tag>        这次实现没写成/没跑对，留在 optimize 修，不耗方向预算")
    print("  direction-refuted <tag>  跑通了但这套攻击面不行，回 constrain 重定约束")
    return 2





def execute_done_when(cmd, card):
    """执行候选的 done_when。返回 (rc, 合并后的 stdout+stderr)。

    cwd = 仓库根（`scripts/opcheck.py` 这类共享脚本按仓库根相对路径写才对）；
    卡片目录用环境变量 `OPS_CARD` 暴露给命令，仓库根是 `OPS_REPO_ROOT`。
    超时按失败算（rc=124）——「跑不完」不能读成「通过」。
    """
    env = dict(os.environ)
    env["OPS_CARD"] = str(card)
    env["OPS_REPO_ROOT"] = str(REPO_ROOT)
    try:
        cp = subprocess.run(cmd, shell=True, cwd=str(REPO_ROOT), env=env,
                            capture_output=True, text=True, timeout=VERIFY_TIMEOUT_S)
    except subprocess.TimeoutExpired as e:
        def _s(x):
            if isinstance(x, bytes):
                return x.decode("utf-8", "replace")
            return x or ""
        return 124, ("done_when 超过 %ss 未结束：%s\n%s"
                     % (VERIFY_TIMEOUT_S, cmd, _s(e.stdout) + _s(e.stderr)))
    return cp.returncode, (cp.stdout or "") + (cp.stderr or "")



#: e2e 失败时回显的尾部行数（与 done_when 的 VERIFY_TAIL_LINES 同量级）
E2E_TAIL_LINES = 20



def evaluate_e2e_gate(card, cmd, variant=""):
    """执行**端到端质量门**命令。返回 (ok, info)。

    ## 它解决什么问题（A1）

    `ACCEPTED_NUMERICS_PENDING_E2E` = 「微基准数对了、端到端还没测」。
    这类记录永远停在「疑似赢了」：没有下一步、也没有任何证据能把它变成可晋升的
    判定。实测真卡冠军 impl-b 就是 PENDING_E2E，且 `plan_next` 反复推 `deliver`
    却永远转不了正（deliver 只是重跑微基准，`decide()` 仍返回 PENDING_E2E）。

    本函数是**唯一的转正执行器**：跑卡声明的 e2e 命令，rc=0 才算过。

    ## 执行口径（刻意与 `execute_done_when` 完全一致，避免第二套）
    · cwd = 仓库根（共享脚本按仓库根相对路径写才对）
    · `OPS_CARD` / `OPS_REPO_ROOT` / `OPS_VARIANT` 三个环境变量给命令用
    · 超时按失败算（rc=124）—— 「跑不完」不能读成「通过」
    · 返回的 tail 只留最后 E2E_TAIL_LINES 行（账本不该塞整份日志）

    ## 为什么 info 里要记 cmd 全文
    转正结论必须可复核：看到 `decision=ACCEPTED` 的人要能知道「它凭什么过的」。
    所以账本里存的是**命令原文 + rc + 耗时 + 输出尾部**，不是一句「已通过」。
    """
    env = dict(os.environ)
    env["OPS_CARD"] = str(card)
    env["OPS_REPO_ROOT"] = str(REPO_ROOT)
    if variant:
        env["OPS_VARIANT"] = str(variant)
    t0 = time.time()
    try:
        cp = subprocess.run(cmd, shell=True, cwd=str(REPO_ROOT), env=env,
                            capture_output=True, text=True, timeout=VERIFY_TIMEOUT_S)
        rc = cp.returncode
        out = (cp.stdout or "") + (cp.stderr or "")
    except subprocess.TimeoutExpired as e:
        def _s(x):
            return x.decode("utf-8", "replace") if isinstance(x, bytes) else (x or "")
        rc = 124
        out = "e2e 超过 %ss 未结束：%s\n%s" % (VERIFY_TIMEOUT_S, cmd,
                                            _s(e.stdout) + _s(e.stderr))
    except OSError as e:                                  # noqa: BLE001
        rc = 127
        out = "e2e 命令起不来：%s: %s" % (type(e).__name__, e)
    tail = "\n".join(str(out).splitlines()[-E2E_TAIL_LINES:])
    return rc == 0, {
        "cmd": cmd, "rc": rc, "ok": rc == 0,
        "duration_s": round(time.time() - t0, 1),
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "tail": tail,
    }



def apply_e2e_decision(decision, e2e_cmd, card, variant=""):
    """把 `ACCEPTED_NUMERICS_PENDING_E2E` 按端到端门结果转正。

    返回 `(new_decision, e2e_info, why_suffix)`：
      · 不是 PENDING_E2E、或没给命令 → 原样返回，info=None，suffix=""
        （**绝不自动转正** —— 不许把「没测」读成「过了」）
      · e2e rc=0 → ("ACCEPTED", info, "；端到端质量门通过…")
      · e2e rc≠0 → ("REJECTED_ACCURACY", info, "；端到端质量门失败…")

    抽成纯函数是为了可单测：`evaluate_e2e_gate` 会起子进程，但**判定规则**本身
    不依赖 GPU/bench，喂 `true` / `false` 就能验证三种分支。
    """
    d = str(decision or "")
    cmd = str(e2e_cmd or "").strip()
    if d != "ACCEPTED_NUMERICS_PENDING_E2E" or not cmd:
        return d, None, ""
    ok, info = evaluate_e2e_gate(card, cmd, variant=variant)
    if ok:
        # 判定名从 decisions 取（单点定义）—— 不在两处各写一遍字面量
        _dm = _engine("decisions")
        _verified = str(getattr(_dm, "E2E_VERIFIED", "ACCEPTED")) if _dm else "ACCEPTED"
        return (_verified, info,
                "；端到端质量门通过（e2e rc=0，%.1fs）—— 已转正"
                % (info.get("duration_s") or 0))
    return ("REJECTED_ACCURACY", info,
            "；**端到端质量门失败**（e2e rc=%s）—— 转正被拒" % (info.get("rc"),))



def cmd_verify(a):
    """完成判定：**只有 done_when 返回 0 才允许 adopted**。

    失败时保持原状态（不改 YAML），只回显尾部 20 行 + 记 `done_when_rc`——
    「我看日志觉得它没问题」不是通过条件。
    """
    card = a.card
    cands = load_candidates(card)
    cand = next((c for c in cands["candidates"]
                 if isinstance(c, dict) and c.get("id") == a.tag), None)
    if cand is None:
        print(_c("拒绝：%s 不在 candidates 段里（没有候选就没有完成判定可谈）" % a.tag, WARN))
        return 2
    # ★ P4-B（2026-12-06）：豁免 purpose 不得 adopted（完成判定=交付主张）。
    # 消融件/校准复测不是「可交付的改动」，把它们标成 adopted 就是绕交付门。
    if _POLICY is not None and _POLICY.is_exempt_purpose(cand):
        print(_c("拒绝 adopted：%s 是 purpose=%s 豁免件（%s）—— 豁免用途不参与"
                 "完成判定/交付主张；要 adopted 请把它登记成 purpose: performance "
                 "的候选并跑出可 claim 记录"
                 % (a.tag, _POLICY.purpose_of(cand), _POLICY.exempt_reason_of(cand)),
                 WARN))
        return 2
    cmd = str(cand.get("done_when") or "").strip()
    if not cmd:
        print(_c("拒绝：%s 没有 done_when —— 完成判定不能由模型口述。先在 candidates.yaml "
                 "给它写一条命令（写法见 auto-iteration/SKILL.md §七）" % a.tag, WARN))
        return 2

    # 主张门：adopted 是在主张「这个改动可交付」，必须有够格的记录支撑
    #
    # ★ 2026-12-05：记录里的 `tag` 是**变体名**，而 verify 的参数是**候选 id**。
    # 两者不等（如 candidates:maxn32 → variant:hip-glm-maxn32），原来只按 id 查
    # ⇒ 跑了满账本的实测也判「没有任何 run 记录」，导致 verify/adopt 对这类卡
    # 永远不可达。`run` 侧早就用 `_cid_of` 做了映射，这里补齐同一条路。
    _rec_tags = {str(a.tag), str(cand.get("variant") or a.tag)}
    recs = [r for r in read_records(card)
            if str(r.get("tag")) in _rec_tags and "cand_ms" in r]
    if recs:
        ok, reasons = claim_gate(recs[-1])
        if not ok:
            print(_c("拒绝 adopted：%s 的最新记录未达主张门槛（%s）。"
                     "用 report --all 看补齐方法；补齐后重跑 verify。"
                     % (a.tag, ", ".join(reasons)), WARN))
            return 2
    elif not getattr(a, "allow_no_record", False):
        print(_c("拒绝 adopted：%s 没有任何 run 记录 —— adopted 是「已测且够格」，"
                 "不是「我觉得行」。先 loop.py run %s。" % (a.tag, a.tag), WARN))
        return 2

    print("$ " + cmd, flush=True)
    rc, out = execute_done_when(cmd, card)
    tail = "\n".join(out.splitlines()[-VERIFY_TAIL_LINES:])
    if rc != 0:
        if tail:
            print(tail)
        print(_c("verify 失败（done_when rc=%d）：%s **保持原状态**（%s）。"
                 "完成判定没通过，不许写 adopted。"
                 % (rc, a.tag, cand.get("status") or "pending"), WARN))
        if str(cand.get("status") or "") == "adopted":
            print(_c("caveat 它现在是 adopted 但自己的 done_when 不过 —— 这条 adopted 不成立，"
                     "该降级并查为什么之前判过了。", WARN))
        append_record(card, {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "card": card.name, "tag": a.tag,
            "direction": cand.get("direction"), "decision": "VERIFY_FAILED",
            "done_when": cmd, "done_when_rc": rc,
            "status": str(cand.get("status") or "pending"),
        })
        return 1

    cur = str(cand.get("status") or "pending")
    if cur == "verified":
        # verified 是另一个终结态（知识卡/事实条目），复验通过只留记录，不改状态词
        print("%s 已是 verified；done_when 返回 0（复验通过），状态保持 verified" % a.tag)
    else:
        p = card / "candidates.yaml"
        _write_candidates(p, adopted_text(p.read_text(), a.tag))
        cur = "adopted"
        print("%s 的 done_when 返回 0 ⇒ status=adopted（完成判定由命令裁决）" % a.tag)
    append_record(card, {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "card": card.name, "tag": a.tag,
        "direction": cand.get("direction"), "decision": "VERIFIED",
        "done_when": cmd, "done_when_rc": 0, "status": cur,
    })
    return 0



def cmd_adopt(a):
    """旧名，等价于 verify：不跑命令就 adopted 的路已经关掉。"""
    print(_c("adopt 已并入 verify（同一个动作）：完成判定由 done_when 裁决，不由模型口述。", WARN))
    return cmd_verify(a)



def _cmd_toolbox(a):
    """`loop.py toolbox` —— 工具清单的唯一入口（实现在 engine/toolbox.py）。"""
    tb = _engine("toolbox")
    if tb is None:
        print(_c("toolbox 模块加载失败", WARN))
        return 2
    if getattr(a, "selfcheck", False):
        # 逐条验证：脚本存在 + `--help` 能跑。**给 agent 的命令必须条条能跑。**
        r = tb.selfcheck(getattr(a, "card", None))
        if r["ok"]:
            print("[ok] selfcheck：%d 条工具全部存在且 --help 可执行" % r["n"])
            return 0
        print("[bad] selfcheck：%d/%d 条不通：" % (len(r["bad"]), r["n"]),
              file=sys.stderr)
        for b in r["bad"]:
            print("  ✗ %-20s %s" % (b.get("id"), b.get("reason")), file=sys.stderr)
            if b.get("tail"):
                print("      %s" % b["tail"], file=sys.stderr)
        return 1
    if getattr(a, "check", False):
        try:
            tb.check()
        except AssertionError as e:
            print("toolbox: %s" % e, file=sys.stderr)
            return 1
        print("[ok] TOOLS %d 条，path 全部存在" % len(tb.TOOLS))
        return 0
    if getattr(a, "show", None):
        # 单条工具：给 MCP tool 调的（见 argparse 处的说明）。
        # 找不到 id 时 show_one 返回报错文本 → 退非 0，让调用方看得见「拼错了」。
        txt = tb.show_one(a.show, getattr(a, "card", None))
        print(txt)
        return 0 if tb.by_id(a.show) is not None else 2
    if getattr(a, "all", False):
        print(tb.detail())
        return 0
    txt = tb.render(a.card, getattr(a, "stage", None))
    print(txt if txt else "（没有可渲染的工具）")
    return 0
