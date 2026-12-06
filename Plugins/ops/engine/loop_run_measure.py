#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""loop run 的阶段函数（测量/交付层）：measure / run_deliver。P3.3b 从 cmd_run 逐段搬出，函数体未改（只加 ctx 进出）。"""

import json
import subprocess
import sys
import os
import sys
from pathlib import Path
# ---- P3.3b：兄弟模块加载（复用 engine/_loader.py 的唯一实现）----
_ENGINE_DIR = Path(__file__).resolve().parent
if str(_ENGINE_DIR) not in sys.path:
    # `python3 -I` 下脚本目录不进 sys.path（同 deliverable.py / yaml_edit.py）
    sys.path.insert(0, str(_ENGINE_DIR))
from _loader import sibling as _loader_sibling  # noqa: E402


def _sibling(name):
    """加载 engine/ 下的兄弟模块；文件不存在返回 None（与 loop.py::_engine 同语义）。"""
    if not (_ENGINE_DIR / (name + ".py")).is_file():
        return None
    return _loader_sibling(name)


_OUTPUT = _sibling("loop_output")
_LEDGER = _sibling("loop_ledger")
_GATES = _sibling("loop_gates")
_BASE = _sibling("loop_base")
_IMPL = _sibling("loop_impl")
_PROMOTE = _sibling("loop_promote")
_VIEWS = _sibling("loop_views")
_ACTIONS = _sibling("loop_actions")
_GW = _sibling("gpu_window")   # FIX10：GPU 窗口前置检查（缺失=单文件部署，跳过检查）
_engine = _sibling  # loop.py::_engine 的同实现（按路径加载）

# ---- 跨模块名字（纯搬运：定义仍在原模块，这里只做名字引用）----
ImplContractError = _OUTPUT.ImplContractError
WARN = _OUTPUT.WARN
_base_us = _OUTPUT._base_us
_c = _OUTPUT._c
_env_fingerprint = _ACTIONS._env_fingerprint
_impl_file_for = _OUTPUT._impl_file_for
_json_child_stdio = _OUTPUT._json_child_stdio
caliber = _OUTPUT.caliber
db_dir = _OUTPUT.db_dir
load_contract_tol = _GATES.load_contract_tol
load_tolerance_json = _GATES.load_tolerance_json
repeat_measure = _LEDGER.repeat_measure
write_bench_std = _OUTPUT.write_bench_std


def measure(a, ctx):
    """测量：GPU 窗口前置检查 + HCU 采样 + repeat_measure 起 bench 子进程。

    返回 None = 继续下一阶段；1 = A/B 子进程失败；2 = **快速拒测**
    （GPU 窗口被占：没有启动 bench、没有写账本、不计方向 refute，见 FIX10）。
    """
    card = ctx['card']
    cmd = ctx['cmd']
    ab_json = ctx['ab_json']
    gpu = ctx['gpu']
    env = ctx['env']
    # ---- 同一 job 重复测量（R1）----
    # 噪声底必须是**同一次测量的重复 spread**，不是跨轮比值的 max-min：
    # 后者在出现一次大改善后会把噪声底抬到几十个百分点，真实收益被 NEUTRAL。
    reps = max(1, int(getattr(a, "repeat", 1) or 1))
    # ---- 五元组的窗口与占用（PLAN-CALIBER-STAMP §2.3）----
    from datetime import datetime as _dt
    _cal_mod = caliber
    hcu_sample = _cal_mod.hcu_sample if _cal_mod else (lambda *_: None)
    make_stamp = (_cal_mod.make_stamp if _cal_mod else
                  (lambda **kw: {'caliber': {}, 'code': {}, 'env': {},
                                 'window': {'contention': 'dirty',
                                            'reason': 'caliber.py 加载失败'},
                                 'denominator': {}}))
    _t0 = _dt.now()
    _hcu_before = [hcu_sample(gpu) for _ in range(3)]
    # ---- FIX10：测量前 GPU 窗口检查（被占 → 快速拒测，不进长测量）----
    #
    # 位置**必须在 repeat_measure 之前**：attempt-66 的 0 记录就是因为等 bench
    # 子进程起来才被 ab.py 前置检查拒（HCU 100%），白花 35s 且没有重试提示。
    # 这里命中时直接返回 2：不写 runs/loop、不写 bench_std、不记 receipt、
    # 不 consume 方向 refute；安静窗口（采样 ≤ 阈值）自动放行。
    _gw = _GW
    _skip_pf = bool(ctx.get('_skip_pf'))
    if _gw is not None:
        _verdict = _gw.judge(card=card, device=gpu, samples=_hcu_before)
        if _verdict.get("busy") and not _skip_pf:
            _gw.write_mark(card, kind="engine_preflight",
                           samples=_verdict.get("samples"), device=gpu,
                           reason=_verdict.get("reason") or "")
            _gw.print_reject(_verdict)
            # `--json` 模式下给机器一条带 rule_id 的契约行（日志一律 stderr）：
            # 命令自己没 emit 时 loop.py 的兜底契约没有 rule_id，agent 拿不到拒绝码。
            if getattr(_OUTPUT, "_JSON_MODE", False):
                print(json.dumps({"ok": False, "action": "run",
                                  "rule_id": _gw.RULE_ID,
                                  "retry_after_s": int(_verdict.get("retry_after_s") or 0),
                                  "retry_hint": _verdict.get("retry_hint") or "",
                                  "why": _verdict.get("reason") or ""},
                                 ensure_ascii=False), file=sys.stderr, flush=True)
            return 2
        if _verdict.get("busy") and _skip_pf:
            print("[gpu.busy] 显式 --skip-preflight：跳过快速拒测"
                  "（窗口脏时数字不可进 atlas；建议等窗口）——%s"
                  % (_verdict.get("reason") or ""), flush=True)
        elif _verdict.get("cleared_mark"):
            _gw.print_quiet_note(_verdict)
    _fail_rc = {}

    def _on_fail(rc):
        _fail_rc['rc'] = rc

    ab = repeat_measure(cmd, ab_json, card, reps, env, fail_hook=_on_fail)
    _t1 = _dt.now()
    _hcu = _hcu_before + [hcu_sample(gpu) for _ in range(2)]
    if ab is None:
        # A/B 失败归因：rc=2 + 采样超 ab 前置阈值 → 写窗口标记并给 retry_hint；
        # 采样干净 → 明说「不是窗口问题」。两种情况都不写账本记录。
        if _gw is not None:
            _gw.record_ab_failure(card, rc=_fail_rc.get('rc'), samples=_hcu,
                                  device=gpu)
        return 1
    # 成功测量 → 上次的窗口脏标记作废（下次不用再等）
    if _gw is not None:
        _gw.clear_mark(card)
    ctx.update({
        'ab': ab,
        '_t0': _t0,
        '_t1': _t1,
        '_hcu': _hcu,
        'make_stamp': make_stamp,
    })
    return None


def deliver(a, ctx):
    """交付/口径：收据 + bench_std（判定前先落盘）+ 精度探针 + 容差/主口径参数。"""
    card = ctx['card']
    d = ctx['d']
    ab = ctx['ab']
    vmap = ctx['vmap']
    tags = ctx['tags']
    gpu = ctx['gpu']
    cmd = ctx['cmd']
    _t0 = ctx['_t0']
    _t1 = ctx['_t1']
    _hcu = ctx['_hcu']
    make_stamp = ctx['make_stamp']
    _doc = ctx['_doc']
    skv = ctx['skv']
    # ---- 交付物落盘（--bench-std）----
    # 放在判定之前：一个变体被拒不代表这次测量无效，已测到的数仍应成为交付物。
    # 这是「引擎在主路上」的关键一环：评分只读 results/bench_std.json，
    # 而 loop.py 原先只写 runs/loop/*.jsonl，两者是两套 —— agent 自然先手搓
    # 一份能得分的，再把 loop.py 当打卡（2026-11-28 读 C 臂对话实证）。
    _deliver = getattr(a, "deliver", None)
    _bench_std = _deliver or getattr(a, "bench_std", None)
    if _deliver:
        # 交付位置：建父目录，并在测量前先声明"这个文件要由引擎写"
        _dp = Path(_deliver)
        if not _dp.is_absolute():
            _dp = Path.cwd() / _dp
        _dp.parent.mkdir(parents=True, exist_ok=True)
        print("[deliver] 引擎将把 bench_std 写到：%s" % _dp, flush=True)
        a.bench_std = str(_dp)
    if _bench_std:
        _den = None
        try:
            _roof = card / "roofline.json"
            if _roof.is_file():
                _r = json.loads(_roof.read_text())
                _pb = (_r.get("ridge") or {}).get("peak_bw") or {}
                if _pb.get("id") and _pb.get("value") is not None:
                    _den = {"peak_id": _pb["id"], "value_gbs": _pb["value"]}
        except (OSError, json.JSONDecodeError, TypeError):
            _den = None
        # rounds 是本次实际测量轮数，交给交付物当 iters；
        # 不传的话 write_bench_std 只能写 1，读的人会以为是单次测的。
        ab["rounds"] = int(getattr(a, "rounds", 0) or 1)
        _cal = (ab.get("caliber") or {})
        # 分母名：优先命令行 --base，其次卡自己声明的 defaults.base（含晋升后的值）。
        # 不能只读 a.base —— 多数卡不传 --base，分母会变成 None（V2 实测）。
        _base_name = (getattr(a, "base", None)
                      or (d.get("base") if isinstance(d, dict) else None))
        _stamp = make_stamp(
            mode=(ab.get("measure_mode") or "unknown"),
            iters=(_cal.get("iters") or _cal.get("iters_per_round") or ab["rounds"]),
            warmup=10,
            flush="outside_event_pair",
            sync="end_only",
            wrapper=str(_cal.get("wrapper") or "as-is"),
            impl_path=_impl_file_for(card, getattr(a, "impl_str", None)),
            bench_path=card / "bench" / "ab.py",
            variant=vmap.get(str(_base_name), _base_name),
            base_value_us=_base_us(ab),
            host=None, device=str(gpu), t0=_t0, t1=_t1, hcu_samples=_hcu)
        _umap = None
        if getattr(a, "bench_uuid_map", None):
            _umap = {}
            for part in str(a.bench_uuid_map).split(","):
                if "=" in part:
                    k, v = part.split("=", 1)
                    _umap[k.strip()] = v.strip()
        # ---- L2：**先发收据，再写交付物** ----
        # 顺序是硬要求：write_bench_std 里的 L3 校验要能查到本次的收据，
        # 否则一律 `receipts_missing`（实测：0.186079 ms 无收据被拒）。
        _rcpt_mod = _engine("receipts")
        if _rcpt_mod is not None:
            _mode_r = ab.get("measure_mode")
            _stdout_json = json.dumps(ab, ensure_ascii=False, sort_keys=True)
            _env_r = {**(ab.get("env") or {}), **_env_fingerprint()}
            for _run in ab.get("runs") or []:
                _shp_r = (_run.get("shape") or (ab.get("shape") or {}).get("shape")
                          or (ab.get("shape") or {}).get("_name") or "")
                for _v in _run.get("variants") or []:
                    if _v.get("tag") not in tags:
                        continue
                    _ms_r = _v.get("ms")
                    if not isinstance(_ms_r, (int, float)):
                        continue
                    try:
                        _rcpt_mod.write(card, _rcpt_mod.build(
                            issued_by="loop.py::run", card=card.name,
                            measure_mode=_mode_r,
                            base_ms=_run.get("base_ms"), cand_ms=float(_ms_r),
                            iters=(_cal.get("iters") or _cal.get("iters_per_round")
                                   or ab.get("rounds")),
                            warmup=10, shape=str(_shp_r),
                            base_variant=_base_name, cand_variant=_v["tag"],
                            env=_env_r, run_stdout=_stdout_json))
                    except Exception as _e:          # noqa: BLE001
                        print(_c("警告：收据写失败（%s: %s）—— 交付物将被 L3 拒绝"
                                 % (type(_e).__name__, _e), WARN), flush=True)
        # ---- L3：写交付物之前，自检本次每档的 ms 都有收据（fail-closed）----
        # 放在 cmd_run 而不是 write_bench_std：后者也被单测直接调用来测「impl 契约」
        # 「五元组」等别的性质，那里没有真实测量、不该要求收据。
        # **生产路径（这里）永远检查。**
        _rcpt_chk = _engine("receipts")
        if _rcpt_chk is not None:
            _mode_chk = ab.get("measure_mode")
            _bad_chk = []
            for _run_c in ab.get("runs") or []:
                for _v_c in _run_c.get("variants") or []:
                    if _v_c.get("tag") not in tags:
                        continue
                    _ms_c = _v_c.get("ms")
                    if not isinstance(_ms_c, (int, float)):
                        continue
                    _r_c = _rcpt_chk.check_number(
                        card, float(_ms_c), measure_mode=_mode_chk,
                        what="%s" % _v_c.get("tag"))
                    if not _r_c["ok"]:
                        _bad_chk.append((_v_c.get("tag"), float(_ms_c), _r_c))
            if _bad_chk:
                for _t_c, _m_c, _r_c in _bad_chk:
                    print(_c(
                        "unbacked_number: %.6g ms（%s）\n"
                        "这个数没有引擎收据（runs/receipts/ 找不到同值 ±0.50%%）。\n"
                        "  reason=%s：%s"
                        % (_m_c, _t_c, _r_c["reason"], _r_c["reason"]), WARN), flush=True)
                print(_c("[bench_std] ✗ 交付物拒写（fail-closed）：%d 个变体的数无收据"
                         % len(_bad_chk), WARN), flush=True)
                return 2
        _doc = {}
        try:
            _p = write_bench_std(a.bench_std, card, ab,
                                 {vmap[t] for t in tags}, denominator=_den,
                                 stamp=_stamp, uuid_map=_umap,
                                 impl_str=getattr(a, "impl_str", None))
        except ImplContractError as _e:
            # 漏洞2 fail-closed：impl 契约不过 → 整轮不算完成，**不写交付物、
            # 不记账**。写一份 harness 解析不了的交付物等于给下游一个假产物。
            print(_c("[bench_std] ✗ 交付物契约不满足（fail-closed，未写出）：%s"
                     % _e, WARN), flush=True)
            return 2
        if _p:
            _doc = json.loads(Path(_p).read_text())
            if _deliver:
                # 标记"这份交付物是引擎直接写出的" —— 闭环 ④（信任环）据此判 PASS：
                # 只有一份数字，不存在"agent 自量 vs 引擎"的分歧。
                _doc.setdefault("detail", {})["delivered_by"] = "loop.py run --deliver"
                Path(_p).write_text(json.dumps(_doc, ensure_ascii=False, indent=2))
            _sh = _doc.get("shapes") or []
            print("[bench_std] 交付物已生成：%s（%d 个形状档）"
                  % (_p, len(_sh)), flush=True)
            if _deliver:
                # --deliver 是交付路径：形状名不能是 default（opbench 会判形状不符）
                _bad = [s0.get("uuid") for s0 in _sh if str(s0.get("uuid")) == "default"]
                if _bad:
                    print(_c("[deliver] ✗ 有 %d 个形状档的 uuid 落成 \"default\" ——"
                             "卡的 shapes.yaml 里没有匹配 params 的形状名。"
                             "请给 shapes.yaml 补该形状，或让 ab.py 带上 shape 名。"
                             % len(_bad), WARN), flush=True)
                    return 2
                print("[deliver] ✓ 交付就位，generated_by=%s"
                      % ((_doc.get("detail") or {}).get("generated_by")), flush=True)
        else:
            print(_c("[bench_std] 没写出来：ab 结果里没有可用的实测耗时"
                     "（所有变体都被跳过？）—— 交付物缺失，本轮不算完成", WARN), flush=True)

    acc = {}
    # 精度门是**可选适配器**。它的参数同样由卡片声明（acc_args），
    # 不能把 sparse-mla 的 --qscale/--skv 写死——那张卡的 qscale 是 logit 尺度，
    # 别的算子没有这个概念。原实现让 rmsnorm 这类卡要么报参数错、要么跑到错的档位。
    acc_adapter = d.get("acc", "bench/acc_probe.py")
    if not a.no_acc and (card / acc_adapter).exists():
        acc_json = db_dir(card) / "_acc.json"
        acc_args = d.get("acc_args")
        if acc_args is None:
            acc_args = ["--qscale", *[str(x) for x in (a.qscale or d.get("acc_qscale") or [1, 10])],
                        "--skv", str(skv[0])]
            print("note: 未声明 defaults.acc_args，退回 sparse-mla 默认（--qscale/--skv）",
                  flush=True)
        else:
            acc_args = [str(x) for x in acc_args]
        # **传变体名，不传候选 id**（2026-11-25 修）。记录里 acc 的键是
        # v["tag"]（变体名），而 a.tags 是候选 id —— 两者不同（候选 id ≠ 变体名，
        # 这个区别本文件 1340 行已经写过一次）。原来这里直接传 a.tags，
        # 于是 acc_probe 报的 tag 都对不上，acc 永远为空，acc_ok 恒 False。
        # 这和「全仓 0 条 acc_ok=true」是同一个根因：不是没测，是测了没接上。
        acc_tags = [vmap.get(t, t) for t in a.tags]
        cmd = [sys.executable, str(card / acc_adapter), *acc_tags,
               "--json", str(acc_json), *acc_args]
        print("$ " + " ".join(cmd), flush=True)
        if subprocess.call(cmd, **_json_child_stdio()) == 0 and acc_json.exists():
            raw = json.loads(acc_json.read_text())
            for qs, node in (raw.get("qscale") or {}).items():
                for row in node.get("rows", []):
                    acc.setdefault(row["tag"], {})[qs] = row

    _tol_meta = load_tolerance_json(card)
    tol = a.tol or _tol_meta.get("atol") or load_contract_tol(card)
    primary = "%g" % float(a.primary_qscale or d.get("acc_primary_qscale") or 1.0)
    stress_mult = float(a.stress_mult or d.get("acc_stress_mult") or 1.5)
    ctx.update({
        '_doc': _doc,
        'acc': acc,
        'cmd': cmd,
        '_tol_meta': _tol_meta,
        'tol': tol,
        'primary': primary,
        'stress_mult': stress_mult,
    })
    return None
