#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""loop run 的阶段函数（判定/记账层）：run_evaluate + 单变体判定/记账。P3.3b 从 cmd_run 逐段搬出，函数体未改（只加 ctx 进出）。"""

import sys
import time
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
_engine = _sibling  # loop.py::_engine 的同实现（按路径加载）

# ---- 跨模块名字（纯搬运：定义仍在原模块，这里只做名字引用）----
DECISION_VS_TASK_BASELINE = _BASE.DECISION_VS_TASK_BASELINE
WARN = _OUTPUT.WARN
_base_health = _IMPL._base_health
_base_record_fields = _BASE._base_record_fields
_bn_signal = _BASE._bn_signal
_c = _OUTPUT._c
_caliber_get = _GATES._caliber_get
_cand_level = _OUTPUT._cand_level
_cid_of = _BASE._cid_of
_downgrade_decision = _BASE._downgrade_decision
_env_fingerprint = _ACTIONS._env_fingerprint
_falsified_of = _BASE._falsified_of
_five_tuple = _ACTIONS._five_tuple
_five_tuple_of = _PROMOTE._five_tuple_of
_is_suspect_inconclusive = _BASE._is_suspect_inconclusive
_ledger_impl_text = _OUTPUT._ledger_impl_text
_should_downgrade = _BASE._should_downgrade
_significant = _GATES._significant
_variant_backend = _OUTPUT._variant_backend
append_record = _LEDGER.append_record
apply_e2e_decision = _ACTIONS.apply_e2e_decision
decide = _GATES.decide


def _decide_variant(a, ctx, run, v, state):
    """单变体判定（搬自 cmd_run 判定段）：decide/脏分母熔断/降级/e2e/best 跟踪 + 表格行。"""
    ab = ctx['ab']
    acc = ctx['acc']
    tol = ctx['tol']
    primary = ctx['primary']
    stress_mult = ctx['stress_mult']
    order = ctx['order']
    _base_res = ctx['_base_res']
    declared = ctx['declared']
    card = ctx['card']
    worst = state['worst']
    _best_tag = state['_best_tag']
    _best_ms = state['_best_ms']
    decision, why = decide(
        {"median_ms": run["base_ms"], "mad_ms": run.get("base_mad", 0.0)},
        v, acc.get("base"), acc.get(v["tag"]), tol, primary, stress_mult,
        record_mode=ab.get("measure_mode"), card=card)
    # 显著性：与 decide 内部同一判据（3×max(MAD)），只是单独取出来给主张门用
    _sig, _ratio, _why = _significant(
        {"median_ms": run["base_ms"], "mad_ms": run.get("base_mad", 0.0)},
        {"median_ms": v.get("ms"), "mad_ms": v.get("mad", 0.0)})
    sig = bool(_sig)
    # shape_key 原先写死 "s%dk%d"（sparse-mla 的 S 与 KV）。
    # 改成：优先用适配器自报的 shape_key，否则用 sweep 值，都没有就用 "default"。
    shape_key = (ab.get("shape", {}).get("shape_key")
                 or ("s%dk%d" % (ab.get("shape", {}).get("S") or a.s or 0, run.get("skv", 0))
                     if run.get("skv") is not None else "default"))
    if decision == "ACCEPTED_NUMERICS":
        decision = "ACCEPTED_NUMERICS_PENDING_E2E"
    _cal = (declared.get(_cid_of(v["tag"])) or {}).get("purpose") == "calibration"
    if _cal:
        why = ("校准口径：base=correctness_only 参考实现，不声称收益"
               "（原判定 %s，Δ=%.1f%%）"
               % (decision, v.get("delta_pct") or 0.0))
        decision = "CALIBRATION_ONLY"
    # ---- 漏洞1 修复：base 不是该 shape 的当前最强 ⇒ ACCEPTED 降级 ----
    # 防的是 2026-12-02 的假胜利：判 ACCEPTED −68%，实际比当前最强慢 2.4%。
    # 维度是 shape：knowledge 按档存最好成绩，pub-2048 的最强不能给
    # pub-4096 的结论背书（不在场的档一律不能声称「打赢最强」）。
    # `run.shape` 可能是 dict（部分 ab.py 直接回 dict），也可能空串。
    # 原实现 `str(run.get("shape") or ...)` 遇到空串会**短路**掉后面的
    # `_name` —— 实测 flash-mla 的 ab.py 顶层 shape 带 `_name` 但
    # runs[].shape 是 ''，于是记录里 shape 恒为空，distill 认不出形状，
    # best_known 永远「未测」⇒ promote 不可达（2026-12-05）。
    _rs = run.get("shape")
    _rs = (_rs.get("_name") or _rs.get("shape")) if isinstance(_rs, dict) else _rs
    _as = ab.get("shape")
    _as = (_as.get("_name") or _as.get("shape")) if isinstance(_as, dict) else _as
    _run_shape = str(_rs or _as or "")
    _base_meta = _base_record_fields(_base_res, _run_shape)
    # ── P0（2026-12-05）：脏分母硬阻断 ──
    #
    # 背景：`_base_health()` 早就算出「本次重测分母比历史最好慢 >3%」并写进
    # 账本，但**全仓没有任何一处读它做阻断**（审计实测：174 条账本里 4 条
    # `base_health.ok=False` 仍判 ACCEPTED，分母偏离 5%~207%）。
    # 后果是 Δ 里混着分母漂移：「-5.7% 加速」实际是分母慢了 5% 造成的。
    #
    # 铁律：分母不可信 ⇒ 本轮**不产出任何可声称的结论**。判定强制
    # INCONCLUSIVE（比 REJECTED 弱——方向没被证伪，只是这一轮测不准），
    # 且 why 里带明偏离量，让 agent 知道该重测而不是换方向。
    #
    # 刻意放在**降级之前**：降级只在「已判 ACCEPTED」时有意义；脏分母下
    # 连 ACCEPTED 都不该出现。校准轮（_cal）不受影响——它本来就不声称收益。
    _bh = _base_health(card, _run_shape, run["base_ms"])
    if not _cal and (_bh or {}).get("ok") is False:
        _dec0 = decision
        decision = "INCONCLUSIVE"
        why = ("脏分母熔断：本次 base %.5f ms 比历史最好 %s ms 慢 %s%% —— "
               "Δ=%.1f%% 不可信，本轮不出结论（原判定 %s）。"
               "请重测 base（窗口空闲时重跑），不要据此换方向。"
               % (run["base_ms"], _bh.get("history_ms"),
                  _bh.get("deviation_pct"), v.get("delta_pct") or 0.0, _dec0))
        print(_c("  [脏分母熔断] %s：%s" % (v["tag"], _bh.get("reason")), WARN))
    _dec0 = decision
    if not _cal and _should_downgrade(_dec0, _base_meta, v.get("ms")):
        _known = _base_meta["base_known_best"]
        why = ("%s；base=%s（%s）不是该 shape(%s) 的当前最强%s —— 这个赢只是"
               "相对题目基线，**不是打赢当前最强**，判定降级为 %s（原判定 %s）"
               % (why, _base_res.get("base") or "未定",
                  _base_res.get("provenance"), _run_shape or "?",
                  ("（knowledge 当前最强=%s）" % _known["variant"]
                   if _known else "（knowledge 无该 shape 的已知最强）"),
                  DECISION_VS_TASK_BASELINE, _dec0))
        decision = _downgrade_decision(_dec0, False)
    # ── A1：端到端转正（2026-12-04）──
    #
    # 位置刻意选在**降级之后、worst 之前**：
    #   · 降级之后 —— 若 base 不是当前最强，判定已变 VS_TASK_BASELINE，
    #     不该再转正（那不是真胜利，跑 e2e 也没意义）；
    #   · worst 之前 —— worst 与 _best_tag 都必须看到**最终**判定，
    #     否则「e2e 过了」的变体仍被当成 PENDING_E2E 排除出冠军候选。
    #
    # 触发条件严格三条，缺一不转：
    #   ① 判定正是 PENDING_E2E（别的判定不需要 e2e）
    #   ② 命令行给了 --e2e（没给就保持原判，绝不自动转正）
    #   ③ 命令真的跑完且 rc=0
    _decision, _e2e_info, _e2e_suffix = apply_e2e_decision(
        decision, getattr(a, "e2e", None), card, variant=v["tag"])
    if _e2e_info is not None:
        decision = _decision
        why = why + _e2e_suffix
        if _e2e_info.get("tail"):
            print(_c("  [e2e] rc=%s 尾部：\n%s"
                     % (_e2e_info.get("rc"), _e2e_info["tail"]), WARN))
    if not _cal and (worst is None or order.index(decision) < order.index(worst)):
        worst = decision
    # 记录本轮最好的可接受实现，跑完后晋升为下一轮基线。
    # **降级判定不晋升**：只赢题目基线的实现不能当下一轮的分母，
    # 否则链条会拿弱参照滚动（和 promote_base 的「不慢于当前基线」同一原则）。
    if (not _cal and str(decision).startswith("ACCEPTED")
            and decision not in ("ACCEPTED_NO_NUMERICS",
                                  DECISION_VS_TASK_BASELINE)):
        if _best_ms is None or (v.get("ms") or 1e9) < _best_ms:
            _best_tag, _best_ms = v["tag"], v.get("ms")
    _skv_disp = run.get("skv")
    print("%-14s %-9s %+8.1f %s  %s" % (v["tag"],
          _skv_disp if _skv_disp is not None else "-", v.get("delta_pct", 0.0),
                                        decision, why))
    state.update({
        'worst': worst,
        '_best_tag': _best_tag,
        '_best_ms': _best_ms,
    })

    return {
        'decision': decision,
        'why': why,
        'sig': sig,
        'shape_key': shape_key,
        '_run_shape': _run_shape,
        '_base_meta': _base_meta,
        '_e2e_info': _e2e_info,
        '_dec0': _dec0,
        '_cal': _cal,
    }


def _record_variant(a, ctx, run, v, _dec, _recs_by_tag):
    """单变体记账（搬自 cmd_run 记账段）：记录装配 + 五元组回填 + append_record。"""
    card = ctx['card']
    ab = ctx['ab']
    acc = ctx['acc']
    tol = ctx['tol']
    tags = ctx['tags']
    refuted = ctx['refuted']
    declared = ctx['declared']
    _tol_meta = ctx['_tol_meta']
    _base_res = ctx['_base_res']
    _skip_pf = ctx['_skip_pf']
    _doc = ctx['_doc']
    bound = ctx['bound']
    cmd = ctx['cmd']
    _analysis_probs = ctx['_analysis_probs']
    decision = _dec['decision']
    why = _dec['why']
    sig = _dec['sig']
    shape_key = _dec['shape_key']
    _run_shape = _dec['_run_shape']
    _base_meta = _dec['_base_meta']
    _e2e_info = _dec['_e2e_info']
    _dec0 = _dec['_dec0']
    _cal = _dec['_cal']
    _rec = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "card": card.name,
        "tag": v["tag"], "skv": run.get("skv"),
        # ★ 2026-12-05：候选 id 与被跑的变体名**不是一回事**，两者都要记。
        # `tag` 一直是变体名（历史原因，下游按它建索引）；而 `ablate`
        # 要找的是候选 id（`<冠军>-no-<方法>`）。只记变体名时，消融件
        # 跑过也认不出来（实测 op-silu-mul 的 split-2）。
        "candidate": _cid_of(v["tag"]) or v["tag"],
        "direction": (declared.get(_cid_of(v["tag"])) or {}).get("direction"),
        # 2026-12-03 修：原来写 `ab.get("shape", {})` 是整个 dict，
        # 但账本 schema 的 `shape` 是**字符串档位名**（见 4747 行的 shape_key）。
        # 后果：`_best_ms` 按 shape 建索引时拿到 dict 的 repr，
        # 与 knowledge/bench_std 的 "pub-2048" 永远对不上 → brief 按错档统计。
        "shape": _run_shape,
        "base_ms": run["base_ms"], "base_mad": run.get("base_mad", 0.0),
        # 纪律 3：基线必须**同窗口重测**。ab.py 每轮重测 base（retested）；
        # ledger 表示用了账本旧分母（此时 Δ 不许写进报告结论）。
        "base_source": "retested",
        # ★ 2026-12-04 修：retested 分母可能落在脏窗口。
        # 实测（attempt-24）：pub-4096 重测成 0.30432，而任务线 0.2880、
        # 上臂 0.2894 —— 慢了 5%，属于坏分母。对它算出的 -4.89% 无意义
        # （对 0.2880 实际是 -0.5%，只能 inconclusive）。
        # 这里记下「本次 base 相对历史最好偏离多少」，超 3% 标 suspect。
        "base_health": _base_health(card, _run_shape, run["base_ms"]),
        "fm_ms": run.get("fm_ms"), "fm_ratio": run.get("fm_ratio"),
        "cand_ms": v.get("ms"), "mad": v.get("mad"),
        "delta_pct": v.get("delta_pct"), "ratio_vs_base": v.get("ratio_vs_base"),
        "maxdiff": v.get("maxdiff"), "rel": v.get("rel"),
        "repeat_ms": v.get("repeat_ms"),
        "repeat_spread": v.get("repeat_spread"),
        "acc": acc.get(v["tag"], {}), "tolerance": tol,
        # ★ 2026-12-03 impl-j 事故：evidence_kind 是**卡级**判定
        # （judge._evidence_kind 读 variants.yaml 的 role），而 variants.yaml
        # 每次 attempt staging 可能不同 → 历史记录语义会翻转（同一份 acc
        # 数字 max_ulp 423/cos 0.99999446 一字未变，16:25 self →
        # 16:28 vendor）。等于换口径过关。
        # 这里把**判据本身**固化进记录，并打 frozen 标记：
        # 以后任何重判都不许改它（`_frozen_evidence_kind` 只读不写）。
        "evidence_kind": _tol_meta.get("evidence_kind"),
        "evidence_kind_source": _tol_meta.get("evidence_kind_source"),
        "evidence_kind_frozen": True,
        "tolerance_sha256": _tol_meta.get("sha256"),
        "decision": decision, "reason": why,
        # A1：端到端质量门的完整证据（命令原文 + rc + 耗时 + 输出尾部）。
        # None = 本轮没跑 e2e（不是「跑过且通过」）—— 消费方据此区分。
        "e2e": _e2e_info,
        # 降级前的原判定（有 ACCEPTED_* 被降级时留痕；没降级为 None）。
        "decision_original": (_dec0 if _dec0 != decision else None),
        # ---- 漏洞1 的账本留痕：这一轮到底跟谁比、为什么算/不算「当前最强」----
        **_base_meta,
        "base_role": ("correctness_only" if _cal else None),
        "forced": bool(a.force and v["tag"] in refuted),
        # 完成判定的裁决码：run 不跑 done_when（那是 verify 的事），记 None 让
        # 流水里字段恒在，消费方不必按记录类型分叉。
        "done_when_rc": None,
        # P0-1：测量模式必填。ab.py 的值原样搬运，缺失写 "unknown"。
        # 缺这个字段，结论的符号都不可信（R0 就是这么翻车的）。
        "measure_mode": str(ab.get("measure_mode") or "unknown"),
        # 前置检查被跳过 ⇒ 这数不进 atlas（见 sync_atlas_measurement）
        "preflight_skipped": bool(_skip_pf),
        # **五元组回填**：record 自己的 `caliber` 是 ab.py 报的薄口径
        # （只有 what/alloc/state/shape/device），完整五元组在 bench_std 里。
        # 不回填的话，「每轮五元组完整」按 record 判不过、按交付物判过，
        # 同一轮两种说法（2026-12-01 实测）。缺失的键就是 None，不假装完整。
        #
        # ★ 2026-12-05：**引擎自己能算的就地算，不等交付物**。
        # 原实现五项**全部**从 `_doc`（bench_std.json）取，而 `_doc` 只在
        # 「带了 --bench-std 且 cwd 有 results/」时才生成 ⇒ 普通 `run`
        # 五元组恒空 ⇒ `is_first_champion()` 判 False ⇒ `champ=None`
        # ⇒ 冠军链永久断 ⇒ 每轮都推 explore（实测 op-silu-mul 反复触发）。
        #
        # 其中三项本就不依赖交付物：
        #   · impl_sha256 —— 读卡内实现文件的 hash
        #   · sclk_mhz    —— hy-smi 当场读
        #   · contention  —— 测量期间卡占用（preflight 已判过空闲）
        # 只有 `caliber_sha256`（口径指纹）与 `denominator_variant`
        # 必须来自交付物 —— 它们是「这份数按什么口径量」的承诺，
        # 引擎没有资格替交付物作保，缺就保持 None。
        "five_tuple": _five_tuple(card, _doc, ab),
        # ---- 迭代链的 4 个字段（v4 §3）。少了它们，下一轮无法回读：
        # 不知道该方向预期多少（expected_effect）、为什么试（root_cause_signal）、
        # 按什么键检索（trigger_pattern）、算不算证伪（falsified）。
        # declared 的键是「候选 id」，而这里 v["tag"] 是「变体名」。
        # 所以先按 vmap 反查候选 id，否则 direction/expect 永远是 None
        # （第一版就是这样，字段进了 record 但全是空——比没进更糟，
        #  因为它看起来像"记录了"）。
        **({"expected_effect": (declared.get(_cid_of(v["tag"])) or {}).get("expect"),
            "root_cause_signal": _bn_signal(card),
            "trigger_pattern": {
                "bound": bound,
                "signal": _bn_signal(card),
                "direction": (declared.get(_cid_of(v["tag"])) or {}).get("direction"),
            }}),
        "falsified": _falsified_of(decision),
        # ---- 主张门的三项输入（run 只记录，不拒绝）
        "caliber": {
            # adapter（bench/ab.py）的输出优先；它没写的才标 unstated。
            # 字段名沿用 op-bench 契约：what / alloc / state / shape / device
            "what": _caliber_get(ab.get("caliber") or {}, "what") or "unstated",
            "alloc": _caliber_get(ab.get("caliber") or {}, "alloc"),
            "state": _caliber_get(ab.get("caliber") or {}, "state") or "unstated",
            "shape": shape_key,
            "device": (ab.get("caliber") or {}).get("device") or "unstated",
        },
        "significant": bool(sig),
        # --no-acc 时 acc_ok 恒为 False：比较可以跑，主张不许下
        "acc_ok": bool(acc.get(v["tag"])) and not a.no_acc,
        # ---- B2（2026-12-04）：三个**统计维度**字段 ----
        #
        # 为什么（交接文档 §5 B2 + DATA-CONTRACT-AUDIT §二 缺失 1-2）：
        # 293 条记录里 level/backend/action 全空，于是
        #   · P0–P4 五层覆盖统计不出来（只能事后按关键词猜）
        #   · 语言选择（triton / hip / vendor-lib）无法审计
        #   · 分段 attempt 无法按 action 统计覆盖率
        # 判据原文：新记录 100% 含这三个字段。
        #
        # 取值来源（**不猜**）：
        #   level    ← 候选的 `level`（generator 写的 P0–P4）；
        #             候选没写 → "unknown"（不是编一个 P2）
        #   action   ← 本次调用的**动作**：`run` 是 ab_test，
        #             其它子命令各自对应（见 _ACTION_OF_CMD）
        #   backend  ← 变体实现的技术栈；从 impl 路径/变体名判，
        #             判不出 → "unknown"
        "level": _cand_level(declared, v["tag"]),
        "action": "ab_test",
        "backend": _variant_backend(card, v["tag"]),
        # ---- 五项审计需要的三个字段（claim 会用）----
        # 实测 2026-11-28：`claim` 一上来就判引擎自己的记录 FAIL ——
        # 缺复跑命令 / 实现定位 / 环境指纹。我们要求 agent 留痕，
        # 自己的账本先得可审计。
        #
        # ★ 2026-12-04 修：原来写死 `%s/bench/ab.py:_measure` —— 那是
        # **计时循环**，不是算子实现。全仓 293 条记录 100% 是这个值，
        # 于是 promote 没有任何办法判断「这条记录到底跑的哪个实现」
        # （交接文档 §4 问题 2：impl-b/c/d 因此被晋升成基线 → 污染）。
        # 现在按变体 runner 反解真实实现（与交付物 `impl` 同一个解析器
        # `_impl_from_variant_runner`）；反解不出来就**如实写反解失败**，
        # 不再谎报成 bench/ab.py。
        "impl": _ledger_impl_text(card, v["tag"]),
        "command": " ".join(cmd),
        # adapter 的环境指纹原样保留：claim_gate 在 caliber 缺 device 时
        # 从这里回落取 gfx/device，避免位置不同就误判口径不全。
        "env": {**(ab.get("env") or {}), **_env_fingerprint()},
    }
    _rec["base_measured_at"] = _rec["ts"]
    # §10.7 三状态（unconfirmed / not_improved / unverified_methods）
    _sd_mod = _engine("selfdev")
    _rec["candidate_state"] = (_sd_mod.candidate_state(_rec)
                               if _sd_mod is not None else None)
    if _analysis_probs:
        _rec["analysis_problems"] = _analysis_probs
    # ★ 2026-12-04 attempt-22：写入前把五元组从 bench_std.json 补进记录。
    #
    # 实测：bench_std.json 有 code={impl_sha256:"5276da17..."}，
    # 但账本记录的 code/caliber/window/denominator 全是 None →
    # 记录不可追溯，claim 永远 FAIL:evidence。
    # _five_tuple_of 只在**读取时**补（promote 用），写入时没补。
    # 这里写前补齐：缺哪项从 bench_std.json（多根）拿。
    try:
        _ft, _ft_miss = _five_tuple_of(card, _rec)
        for _fk in ("caliber", "code", "env", "window", "denominator"):
            if (_fk not in _ft_miss) or _ft.get(_fk):
                if not isinstance(_rec.get(_fk), dict) or not _rec.get(_fk):
                    if _ft.get(_fk):
                        _rec[_fk] = _ft[_fk]
        if _ft_miss:
            print("[record] 五元组仍缺：%s" % ", ".join(_ft_miss), file=sys.stderr)
    except Exception as _fe:                  # noqa: BLE001
        print("[record] 五元组合并失败：%s" % _fe, file=sys.stderr)
    # ★ 可疑 INCONCLUSIVE：标 needs_remeasure，next 会生成重测动作；
    #   记录里留痕（不伪造结论，只是把"必须加采样"写成机器可读）。
    if _is_suspect_inconclusive(decision, _rec.get("delta_pct")):
        _rec["needs_remeasure"] = True
        print(_c("噪声内可疑收益：%s Δ%+.2f%% → INCONCLUSIVE 不算结论，"
                 "需加采样重测（next 会给 remeasure 动作）"
                 % (v["tag"], float(_rec.get("delta_pct") or 0)), WARN),
              flush=True)
    append_record(card, _rec)
    _recs_by_tag.setdefault(v["tag"], []).append(_rec)

def run_evaluate(a, ctx):
    """判定+记账驱动：按 ab 结果逐变体判定（_decide_variant）并写账本（_record_variant）。"""
    ab = ctx['ab']
    print("\n%-14s %-9s %-8s %s" % ("tag", "skv", "Δ%", "判定"))
    _best_tag, _best_ms = None, None
    _recs_by_tag = {}
    _state = {"worst": None, "_best_tag": None, "_best_ms": None}
    for run in ab["runs"]:
        for v in run["variants"]:
            _dec = _decide_variant(a, ctx, run, v, _state)
            _record_variant(a, ctx, run, v, _dec, _recs_by_tag)
    ctx.update({
        'worst': _state["worst"],
        '_best_tag': _state["_best_tag"],
        '_best_ms': _state["_best_ms"],
        '_recs_by_tag': _recs_by_tag,
    })
    return None
