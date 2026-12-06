#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""loop 的基线晋升（P3.3 附加层 = 计划 §3.2 的 loop_promote.py）。

baseline_history 读取/追加、五元组核对、can_promote、cmd_promote、
selfdev 预检。**纯搬运**，函数体未改。"""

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
_BASE = _sibling("loop_base")
_POLICY = _sibling("purpose_policy")   # P4-B：purpose 豁免的唯一判据源
_engine = _sibling  # loop.py::_engine 的同实现（按路径加载）

# ---- 跨模块名字（纯搬运：定义仍在原模块，这里只做名字引用）----
REPO_ROOT = _OUTPUT.REPO_ROOT
WARN = _OUTPUT.WARN
_c = _OUTPUT._c
_impl_locatable = _OUTPUT._impl_locatable
_json_line = _OUTPUT._json_line
_to_refuted = _OUTPUT._to_refuted
_write_candidates = _OUTPUT._write_candidates
db_dir = _OUTPUT.db_dir
load_candidates = _OUTPUT.load_candidates
append_record = _LEDGER.append_record
read_records = _LEDGER.read_records
claim_gate = _GATES.claim_gate
_read_best_known = _BASE._read_best_known





# ---------------------------------------------------------------- 基线晋升

BASELINE_HISTORY = "baseline_history.yaml"



def _read_history(card):
    """读 baseline_history.yaml（只追加，不改历史）。没有就返回 []。"""
    p = Path(card) / BASELINE_HISTORY
    if not p.is_file():
        return []
    try:
        import yaml as _y
        d = _y.safe_load(p.read_text(encoding="utf-8")) or []
        return d if isinstance(d, list) else []
    except Exception:                                   # noqa: BLE001
        return []



def current_base(card):
    """卡片声明的当前基线（candidates.yaml defaults.base）。"""
    try:
        return (load_candidates(card).get("defaults") or {}).get("base")
    except Exception:                                   # noqa: BLE001
        return None



def check_baseline_integrity(card):
    """基线变了必须有晋升记录，否则判 tampered（DISPATCH-24 §4）。

    首次（还没有 baseline_history.yaml）允许自由设置 —— 那是初始化。
    """
    cur = current_base(card)
    hist = _read_history(card)
    if not hist:
        return True, ""
    last = ((hist[-1] or {}).get("to") or {}).get("variant")
    if cur != last:
        return False, ("invalid:tampered_baseline —— 基线被手改成 %r，"
                       "但最后一次晋升记录是 %r" % (cur, last))
    return True, ""



def _latest_record_for(card, tag):
    """runs/loop/*.jsonl 里该 tag 的最后一条记录。

    ★ 2026-12-05：**候选 id 与变体名都认**。记录里的 `tag` 存的是变体名
    （run 侧 `_cid_of` 映射后写的），而 promote/verify/ablate 的参数是候选 id。
    只按 id 查 ⇒ 这些命令对「id ≠ variant」的卡永远判「没有记录」
    （实测 flash-mla maxn32 → hip-glm-maxn32：账本 7 条、promote 说 0 条）。
    """
    want = {str(tag)}
    try:
        _c = next((c for c in (load_candidates(card).get("candidates") or [])
                   if isinstance(c, dict) and str(c.get("id")) == str(tag)), None)
        if _c and _c.get("variant"):
            want.add(str(_c["variant"]))
    except Exception:                                  # noqa: BLE001
        pass
    # 只要**测量记录**：verify/adopt 成功会写一条同 tag 的 VERIFY 记录
    # （无 cand_ms），它排在测量记录之后，会把「最新」抢走并从而是
    # claim=FAIL(caliber_incomplete,...) —— 晋升/归因全被这条空记录堵死。
    best = None
    for r in read_records(card):
        if str(r.get("tag")) in want and r.get("cand_ms") is not None:
            best = r
    return best



def _five_tuple_of(card, rec):
    """五元组：记录里有就用记录的，否则回落到卡内 results/bench_std.json。"""
    keys = ("caliber", "code", "env", "window", "denominator")
    have = {k: (rec or {}).get(k) for k in keys}
    # 只看「块在不在」不够：旧记录的 caliber 是 dict 但没有 sha256，
    # code 可能是 {impl_sha256: None}。按**关键字段**判缺，缺了才回落 bench_std。
    _need = {"caliber": "sha256", "code": "impl_sha256", "env": "sclk_mhz",
             "window": "contention", "denominator": "variant"}
    miss = [k for k in keys
            if not isinstance(have.get(k), dict) or have[k].get(_need[k]) in (None, "")]
    for k in miss:
        have[k] = have.get(k) if isinstance(have.get(k), dict) else {}
    if miss:
        # ★ 死锁3 修复（2026-12-03）：**多根查找**
        # 原实现只读 `<卡>/results/bench_std.json`，但 `deliver`/`ab_test` 的 cmd
        # 把交付物写到 **cwd**/results（真臂布局 = attempt 根）→ promote 恒 rc=1
        # 「缺五元组」→ 死循环（实测连跑 4 轮 task_type 不变）。
        for _p in _bench_std_roots(card):
            try:
                bs = json.loads(_p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            for k in list(miss):
                if bs.get(k):
                    have[k] = bs[k]
                    miss.remove(k)
            if not miss:
                break
    return have, miss



def _bench_std_roots(card):
    """`bench_std.json` 的可能位置，**按真臂优先级**排。

    ★ 2026-12-03 死锁3：真臂里交付物写在 **cwd**（attempt 根）/results，
    不在卡内。原实现只找卡内 → promote 永远读不到五元组。

    顺序（先命中先用）：
      ① cwd/results           ← 真臂交付物实际位置（**优先**）
      ② 卡内 results/
      ③ 卡祖先（某些布局）
    """
    out = []
    try:
        cwd = Path.cwd().resolve()
        card_p = Path(card).resolve()
        repo = Path(__file__).resolve().parents[3]
        # ① cwd —— **不再排除仓库根**。
        #
        # 原来写的是 `if cwd not in (card_p, repo)`，本意是「仓库根不是交付物位置」。
        # 但 `next` 给的命令就是 `--bench-std results/bench_std.json`，而 agent
        # 几乎总在仓库根执行 → 文件真落在 `<repo>/results/bench_std.json`，
        # 而这里刚好把它排除掉 ⇒ `_five_tuple_of` 永远读不到 ⇒ 记录缺五元组
        # ⇒ `is_first_champion()` 判 False ⇒ **冠军链不可达**（实测 op-silu-mul）。
        #
        # 保留排除的只有卡目录本身（`--bench-std` 写进卡内时由 ② 覆盖）。
        if cwd != card_p:
            out.append(cwd / "results" / "bench_std.json")
        if repo != cwd and repo != card_p:
            out.append(repo / "results" / "bench_std.json")
    except (OSError, ValueError):
        pass
    # ② 卡内
    out.append(Path(card) / "results" / "bench_std.json")
    # ③ 卡父目录（极少数布局）
    try:
        out.append(Path(card).parent / "results" / "bench_std.json")
    except (OSError, ValueError):
        pass
    return out



def can_promote(card, tag):
    """四道验证（DISPATCH-24 §2）。返回 (ok, why, info)。"""
    rec = _latest_record_for(card, tag)
    if not rec:
        return False, "没有 %s 的记录" % tag, {}
    # ★ 2026-12-05：**已经是 knowledge 当前最强 ⇒ 晋升已完成，不再要求「再赢一次自己」**。
    #
    # 死锁：`sediment` 把冠军写进 knowledge 后，`run` 的 base 取 knowledge 最强
    # ⇒ base_variant 与候选同名 ⇒ 两条记录是同一实现的两次测量 ⇒ 差异必然在
    # 噪声内 ⇒ claim=FAIL(not_significant) ⇒ promote 永远过不了，而 `next`
    # 却一直推 promote（实测 op-flash-mla 的 hip-glm-maxn32）。
    #
    # 判据只看「它是不是已经是最强」这一事实，不放松任何别的门 ——
    # 下方 ②五元组 / ②'端到端 / ④可定位 仍然逐条要走（这里只跳过「必须更快」
    # 与「必须显著」，因为对「自己 vs 自己」这两条没有意义）。
    _kb = None
    try:
        _best = (_read_best_known(card) or {}).get("best") or {}
        for _sh, _e in _best.items():
            _ms = (_e or {}).get("ms")
            if not isinstance(_ms, (int, float)):
                continue
            if _kb is None or float(_ms) < float(_kb["ms"]):
                _kb = {"variant": (_e or {}).get("variant"), "ms": float(_ms),
                       "shape": _sh}
    except Exception:                                  # noqa: BLE001
        _kb = None
    if _kb and str(_kb.get("variant") or "") == str(tag):
        _same = True
    else:
        _same = False
    if _same:
        # 仍要过完整性门（五元组、端到端、impl 可定位），只是不比快慢
        five, miss = _five_tuple_of(card, rec)
        if miss:
            return False, "缺五元组 %s，不可信" % ",".join(miss), {}
        _dm0 = _engine("decisions")
        if _dm0 is not None and _dm0.is_pending_e2e(rec.get("decision")):
            return False, ("记录判定 %s（数对了但端到端未测）—— 先跑 e2e "
                           % rec.get("decision")), {}
        _okd, _whyd = _impl_locatable(card, rec.get("impl"))
        if not _okd:
            return False, "impl 不可定位（%s）—— 这条记录不能作晋升依据" % _whyd, {}
        return True, ("%s 已是 knowledge 当前最强（%.4f ms）—— 晋升已生效，"
                      "无需再以自己为 base 赢一次" % (tag, float(_kb.get("ms") or 0))), {
            "from": _kb.get("variant"), "from_ms": _kb.get("ms"),
            "to": tag, "to_ms": rec.get("cand_ms"), "delta_pct": 0.0}
    # ① claim 必须 PASS：记录里没写 claim 就用引擎自己的 claim_gate 现算
    claim = rec.get("claim")
    if claim is None:
        _ok, _why = claim_gate(rec)
        claim = "PASS" if _ok else "FAIL(%s)" % ",".join(_why)
    if claim != "PASS":
        return False, "%s 的 claim=%s，不是 PASS" % (tag, claim), {}
    # ② 五元组完整
    five, miss = _five_tuple_of(card, rec)
    if miss:
        return False, "缺五元组 %s，不可信" % ",".join(miss), {}
    # ②' 端到端必须转正（交接文档 A1，2026-12-04）
    #
    # 为什么：`ACCEPTED_NUMERICS_PENDING_E2E` 的语义是「数对了、端到端还没测」。
    # 实测漏洞：冠军是这个判定 + claim PASS 时 `plan_next` 直接推 promote，
    # 而 promote 会把一个**端到端没测**的实现写成新基线 —— 与「未转换不许进
    # promote」的纪律相反。这里堵在 promote 这一道，与 nextstep 的 A1 分支
    # 双保险（那边给 e2e 命令，这边拒绝越级）。
    _dm = _engine("decisions")
    if _dm is not None and _dm.is_pending_e2e(rec.get("decision")):
        return False, ("记录判定 %s（数对了但端到端未测）—— 先跑 e2e 验证并"
                       "转正为 ACCEPTED / REJECTED_ACCURACY，再晋升"
                       % rec.get("decision")), {}
    # ③ 必须比当前基线快（3×MAD）
    old_ms = rec.get("base_ms")
    new_ms = rec.get("cand_ms")
    if not isinstance(old_ms, (int, float)) or not isinstance(new_ms, (int, float)):
        return False, "记录里没有 base_ms/cand_ms，无法比较", {}
    mad = max(float(rec.get("mad") or rec.get("base_mad") or 0.0), 1e-6)
    if new_ms > old_ms - 3 * mad:
        return False, "新基线更慢（%.4f → %.4f ms），这是降级" % (old_ms, new_ms), {}
    # ④' 只赢题目基线的记录不许晋升（漏洞1：base≠当前最强时判定已降级，
    #     这里再兜一层 —— 否则手工 promote 能把弱参照写回基线）。
    if rec.get("base_is_best") is False:
        return False, ("记录判定 %s（base=%s 不是该 shape 的当前最强），不许晋升："
                       "先换当前最强作 base 重测"
                       % (rec.get("decision"), rec.get("base_variant"))), {}
    # ④ 记录必须指得出**卡内真实实现**（交接文档 A2 第 4 条硬门，2026-12-04）
    #
    # 为什么加：`impl` 原来被写死成 `<卡>/bench/ab.py:_measure`（计时循环），
    # 全仓 293/293 条都是。于是 impl-b/c/d 在「实现指向无效」的情况下仍被晋升，
    # 污染基线后被追回退到 impl-a（交接文档 §4 问题 2）。
    # 判据见 `_impl_locatable`：不能是 bench/、必须落在卡内、必须是真实现文件。
    _ok_impl, _why_impl = _impl_locatable(card, rec.get("impl"))
    if not _ok_impl:
        return False, ("impl 不可定位（%s）—— 晋升后无法复核「到底跑的哪个实现」，"
                       "拒绝写入基线" % _why_impl), {}
    # ④ 不能是同一份代码（防自己跟自己比）
    hist = _read_history(card)
    new_sha = (five.get("code") or {}).get("impl_sha256")
    if hist:
        prev_sha = ((hist[-1] or {}).get("evidence") or {}).get("impl_sha256")
        if new_sha and prev_sha and new_sha == prev_sha:
            return False, "新基线与旧 base 是同一份代码（md5 %s）" % new_sha[:12], {}
    info = {"from": current_base(card), "from_ms": old_ms,
            "to": tag, "to_ms": new_ms, "delta_pct": (new_ms / old_ms - 1.0) * 100.0,
            "five": five, "record": rec}
    return True, "可晋升 %.4f → %.4f ms（-%.1f%%）" % (
        old_ms, new_ms, (1 - new_ms / old_ms) * 100), info



def _write_variant_promotion(card, tag, info, ts):
    """variants.yaml：给新 base 补 role: competitor + promoted_* 审计字段。"""
    import re as _re
    p = Path(card) / "variants.yaml"
    if not p.is_file():
        return False
    v = p.read_text(encoding="utf-8")
    ts = ts or time.strftime("%Y-%m-%dT%H:%M:%S")
    if _re.search(r"(?m)^- name: %s$" % _re.escape(tag), v):
        i = v.index("- name: %s" % tag)
        j = v.find("\n- name:", i)
        blk = v[i:j if j != -1 else len(v)]
        if "role: competitor" not in blk:
            blk = blk.rstrip("\n") + "\n  role: competitor\n"
        blk = blk.rstrip("\n") + (
            "\n  promoted_at: \"%s\"\n  promoted_from: %s\n"
            % (ts, info.get("from")))
        v = v[:i] + blk + (v[j:] if j != -1 else "")
    else:
        v = v.rstrip("\n") + (
            "\n\n- name: %s\n  role: competitor\n  status: usable\n"
            "  source: \"基线晋升：claim PASS 且比旧基线快\"\n"
            "  mutates_inputs: false\n  promoted_at: \"%s\"\n"
            "  promoted_from: %s\n" % (tag, ts, info.get("from")))
    p.write_text(v, encoding="utf-8")
    return True



def _append_history(card, info, ts):
    """baseline_history.yaml：**缺文件先拷模板**（模板带字段说明），再追加一行。

    为什么先拷模板：这份文件的头部注释就是它的使用说明（字段含义、
    为什么每张卡都要有、防偷换规则）。用 yaml.dump 重写整份会把注释全丢掉，
    下一个人就只剩一堆看不懂的键。
    """
    import yaml as _y
    p = Path(card) / BASELINE_HISTORY
    if not p.is_file():
        tpl = Path(__file__).resolve().parent / "templates" / "baseline_history.yaml"
        p.write_text(tpl.read_text(encoding="utf-8") if tpl.is_file()
                     else "# 基线晋升历史（只追加）\n", encoding="utf-8")
    hist = _read_history(card)
    rec = info.get("record") or {}
    five = info.get("five") or {}
    hist.append({
        "ts": ts,
        "card": Path(card).name,
        "from": {"variant": info.get("from"), "ms": info.get("from_ms")},
        "to": {"variant": info.get("to"), "ms": info.get("to_ms")},
        "delta_pct": round(info.get("delta_pct") or 0.0, 1),
        "evidence": {
            "record": "%s#%s" % (rec.get("_file") or "runs/loop", rec.get("ts")),
            "claim": "PASS",
            "caliber_sha256": (five.get("caliber") or {}).get("sha256"),
            "impl_sha256": (five.get("code") or {}).get("impl_sha256"),
        },
        "promoted_by": "agent",
        "reason": "claim PASS 且比旧基线快",
    })
    # 追加而不是重写：保留模板头部注释与既有条目的原始排布
    with p.open("a", encoding="utf-8") as f:
        f.write(_y.safe_dump([hist[-1]], allow_unicode=True, sort_keys=False))
    # ---- 跨卡索引：面对**新题**时可查「同族/同形状上谁赢过」 ----
    # 只追加；一行一次晋升。仓库级路径（可提交、可被 op_bootstrap / next 查询）。
    try:
        idx = REPO_ROOT / "data" / "ops" / "baseline_history.jsonl"
        idx.parent.mkdir(parents=True, exist_ok=True)
        fam = None
        try:
            import yaml as _y2
            _c = _y2.safe_load((Path(card) / "contract.yaml").read_text(encoding="utf-8")) or {}
            fam = _c.get("family") or (_c.get("op") or "").split("-")[0] or None
        except Exception:                               # noqa: BLE001
            fam = None
        row = dict(hist[-1])
        row["family"] = fam
        with idx.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception as e:                              # noqa: BLE001
        print(_c("跨卡索引写入失败（不影响晋升）：%s" % e, WARN))



def cmd_promote(a):
    """`loop.py promote`：把更快、可 claim 的实现变成新基线（DISPATCH-24）。

    ★ P4-B（2026-12-06）：`purpose=ablation/calibration` 豁免件**硬拒晋升**。
    晋升 = 写 best/冠军链，而豁免用途只允许语言/层级门放行、不参与主张面。
    这里先按候选查一次（记录可能在旧账本里没有 purpose 字段，不能只靠记录）。
    """
    card = a.card
    tag = a.tag
    if _POLICY is not None:
        try:
            _cand = _POLICY.candidate_by_tag(load_candidates(card), tag)
        except Exception:                                # noqa: BLE001
            _cand = None
        if _cand is not None and _POLICY.is_exempt_purpose(_cand):
            _why = _POLICY.claim_block_reason(_cand)
            _out = {"ok": False, "action": "promote",
                    "from": {"variant": None, "ms": None},
                    "to": {"variant": tag, "ms": None},
                    "delta_pct": None, "wrote": [], "reason": _why,
                    "purpose": _POLICY.purpose_of(_cand)}
            if getattr(a, "json_out", False):
                _json_line(json.dumps(_out, ensure_ascii=False))
            else:
                print("✗ 不晋升：%s" % _why, flush=True)
            return 1
    ok, why, info = can_promote(card, tag)
    out = {"ok": bool(ok), "action": "promote",
           "from": {"variant": info.get("from"), "ms": info.get("from_ms")},
           "to": {"variant": info.get("to"), "ms": info.get("to_ms")},
           "delta_pct": round(info.get("delta_pct") or 0.0, 1) if info else None,
           "wrote": [], "reason": why}
    if not ok:
        if getattr(a, "json_out", False):
            _json_line(json.dumps(out, ensure_ascii=False))
        else:
            print("✗ 不晋升：%s" % why)
        return 1
    if getattr(a, "dry_run", False):
        if getattr(a, "json_out", False):
            _json_line(json.dumps(out, ensure_ascii=False))
        else:
            print("（dry-run）%s" % why)
        return 0
    ts = time.strftime("%Y-%m-%dT%H:%M:%S")
    wrote = []
    if _write_variant_promotion(card, tag, info, ts):
        wrote.append("variants.yaml")
    cands = Path(card) / "candidates.yaml"
    if cands.is_file():
        import re as _re
        s = cands.read_text(encoding="utf-8")
        s2 = _re.sub(r"(?m)^  base: .*$", "  base: %s" % tag, s, count=1)
        s2 = _re.sub(r"(?m)(- '--base'\n\s*- )'[^']*'", r"\1'%s'" % tag, s2, count=1)
        if s2 != s:
            cands.write_text(s2, encoding="utf-8")
            wrote.append("candidates.yaml")
    _append_history(card, info, ts)
    wrote.append(BASELINE_HISTORY)
    # 运行态同步（下一轮 run 直接读它）
    pp = db_dir(card) / "base.json"
    pp.parent.mkdir(parents=True, exist_ok=True)
    pp.write_text(json.dumps({"base": tag, "ms": info.get("to_ms"), "source_tag": tag,
                              "promoted_at": ts, "prev": info.get("from")},
                             ensure_ascii=False), encoding="utf-8")
    out["wrote"] = wrote
    if getattr(a, "json_out", False):
        _json_line(json.dumps(out, ensure_ascii=False))
    else:
        print("基线晋升：%s → %s（%s）" % (info.get("from"), tag, why))
        print("已写：%s" % ", ".join(wrote))
    return 0



def _selfdev_precheck(card, cands, tags, forced=()):
    """自研层纪律前置校验（吸收纪律 1/2/4 + §10.5 四字段 + 已知硬结论）。

    判据全在 engine/selfdev.py（单一实现）。这里只做两件 **loop.py 才能做**的事：
      1. cost_account 判 neutral/net_negative 的候选 → **直接写进 refuted 段**，
         依据（basis）一起落账，然后拒绝跑 —— **不消耗实验轮次**
         （opt 否掉「combine 融 gemm2」用的就是这条：一次实验都没浪费）。
      2. 把 forge 生成变体派生出的纪律字段打进日志（_auto=true，事后可审计）。

    返回 (problems, derived, refuted_any)。
    """
    sd = _engine("selfdev")
    if sd is None:
        return [], {}, False
    pre = sd.precheck_run(card, cands, list(tags), forced=forced)
    refuted_any = False
    if pre.get("refutations"):
        p = card / "candidates.yaml"
        if p.is_file():
            text = p.read_text()
            for r in pre["refutations"]:
                text = _to_refuted(
                    text, r["tag"],
                    "cost_account 判 %s，不消耗实验轮次：%s"
                    % (r["verdict"], r["reason"]),
                    "cost_account", r.get("direction"))
            _write_candidates(p, text)
            for r in pre["refutations"]:
                append_record(card, {
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "card": card.name,
                    "tag": r["tag"], "direction": r.get("direction"),
                    "decision": "REFUTED_COST_ACCOUNT",
                    "cost_account": r.get("cost_account"), "reason": r["reason"],
                })
                print(_c("已判 refuted（未跑实验）：%s —— cost_account=%s；依据：%s"
                         % (r["tag"], r["verdict"], r["reason"]), WARN))
            refuted_any = True
    for tag, ks in (pre.get("derived") or {}).items():
        print("note：%s 是 forge 生成的同方法超参变体，派生纪律字段 %s"
              "（_auto=true / verdict=unknown / 不进 knowledge）"
              % (tag, ", ".join(ks)), flush=True)
    return pre.get("problems") or [], pre.get("derived") or {}, refuted_any
