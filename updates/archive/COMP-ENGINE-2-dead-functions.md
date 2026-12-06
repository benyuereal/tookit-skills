# COMP-ENGINE-2: dead functions moved out of engine

> Rule: repo-wide `grep -rn` finds ZERO references outside the definition,
> and it is not an agent/hook/MCP entry (no CLI registration, no toolbox
> entry, no MCP tool name). Source removed; body kept here for review.


## `ledger.py`

### `append_round`

```python
def append_round(card_dir, rec) -> None:
    """
        把一轮写进 `<卡>/ledger.md` —— scorecard.py 的 D4 只认这个文件。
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
```


## `caliber.py`

### `verify_artifact_identity`

```python
def verify_artifact_identity(*, source_path=None, expect_source_sha=None,
                             artifact_path=None, expect_artifact_sha=None):
    """
        测量物身份门：源码 sha / 产物 sha 必须与构建收据一致。
    """
    record = {
        "source_path": str(source_path) if source_path else None,
        "source_sha256": file_sha256(source_path) if source_path else None,
        "artifact_path": str(artifact_path) if artifact_path else None,
        "artifact_sha256": file_sha256(artifact_path) if artifact_path else None,
        "reason": None,
    }
    if not expect_source_sha and not expect_artifact_sha:
        record["reason"] = "用法错误：没有期望 sha，身份门等于没验（fail-closed）"
        return False, [record["reason"]], record

    problems = []
    if expect_source_sha:
        if record["source_sha256"] is None:
            problems.append("源码缺失/读不到：%s" % source_path)
        elif record["source_sha256"] != str(expect_source_sha):
            problems.append("源码 sha 不符：期望 %s… 实际 %s…（改了源码没重编？）"
                            % (str(expect_source_sha)[:12],
                               record["source_sha256"][:12]))
    if expect_artifact_sha:
        if record["artifact_sha256"] is None:
            problems.append("被测产物缺失/读不到：%s（旁边同名 .so 不算证据）"
                            % artifact_path)
        elif record["artifact_sha256"] != str(expect_artifact_sha):
            problems.append("产物 sha 不符：期望 %s… 实际 %s…（被测物不是收据里那个"
                            "构建产物；旁边同名 .so 不算证据）"
                            % (str(expect_artifact_sha)[:12],
                               record["artifact_sha256"][:12]))
    if problems:
        record["reason"] = "%s: %s" % (ARTIFACT_FAIL, "；".join(problems))
        return False, [record["reason"]], record
    return True, [], record
```


## `loop.py`

### `next_step_hint`

```python
def next_step_hint(cands, runnable, card_name=""):
    """
    没有可跑候选时给下一步。返回 (文案, 是否需要补线)。
    """
    pend = [c for c in cands.get("candidates") or []
            if isinstance(c, dict) and c.get("status", "pending") == "pending"]
    prop = [c for c in cands.get("candidates") or []
            if isinstance(c, dict) and c.get("status") == "proposed"]
    cmd = _agent_cmd("scripts/tools/explore.py",
                     "--card %s --apply" % (card_name or "<卡>"))
    if runnable:
        return "", False
    if pend:
        return ("\n下一步：待做的 %d 条都被方向预算或登记门拦住了（见上）。"
                % len(pend)), False
    if prop:
        lines = ["\n下一步：待做 0 条，已有 %d 条**拟做**（status=proposed）。"
                 "它们还没有实现变体，所以 run 会（且应该）拒绝：" % len(prop)]
        for c in sorted(prop, key=lambda x: x.get("priority", 99))[:3]:
            lines.append("  [%s] %s — %s" % (c.get("priority", "-"), c.get("id"),
                                              str(c.get("hypothesis", ""))[:70]))
        lines.append("  推进：实现变体 → 把 status 改成 pending 并补 variant/done_when "
                     "→ loop.py run <id>")
        return "\n".join(lines), False
    return ("\n下一步：待做 0 条、拟做 0 条 —— 这张卡上没有候选了。\n"
            "  从通用信号（roofline / 带宽 / 占用率 / LDS / 串行比）生成拟做候选：\n"
            "    %s\n"
            "  只看不写：去掉 --apply。生成的是**拟做**不是待做：变体实现出来之前\n"
            "  run 仍然会拒，这是设计如此，不是故障。" % cmd), True
```


## `ctx.py`

### `record_tool_use`

```python
def record_tool_use(card, *, tool, evidence="", summary="", why="",
                    valid_until_iter=None) -> dict:
    """
    记一条工具使用。返回写入后的 ctx。
    """
    ctx = load_ctx(card)
    entry = {
        "tool": str(tool or "")[:64],
        "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "iter": int(ctx.get("iteration") or 0),
        "evidence": str(evidence or "")[:300],
        "summary": str(summary or "")[:400],
        "why": str(why or "")[:400],
        "valid_until_iter": (None if valid_until_iter is None
                             else int(valid_until_iter)),
        # 记录时刻的候选方向指纹：方向一变，时间分布必然变，台账自动失效。
        "direction_fp": _direction_fingerprint(card),
        # 记录时刻的 kernel 源码快照：**同方向但改了实现**时，方向指纹看不出来，
        # 靠这份快照判。空 dict 表示卡里没有 kernels/（不因此失效）。
        "source_snapshot": _kernel_source_snapshot(card),
    }
    led = list(ctx.get(TOOL_LEDGER_KEY) or [])
    led.append(entry)
    if len(led) > MAX_TOOL_ENTRIES:
        led = led[-MAX_TOOL_ENTRIES:]
    ctx[TOOL_LEDGER_KEY] = led
    save_ctx(card, ctx)
    return ctx
```


## `contract.py`

### `correctness_of_decision`

```python
def correctness_of_decision(decision: str | None) -> bool:
    """
    engine 的 decision → "实现是否仍然正确"。
    """
    d = str(decision or "")
    if not d:
        return False              # 没有记录 = 这轮测量失败
    return d not in ("REJECTED_ACCURACY", "ERROR", "IMPL_BROKEN")
```

### `noise_floor_from`

```python
def noise_floor_from(ratios, floor: float = NOISE_FLOOR) -> float:
    """同代 ratio spread（保留给无 --repeat 的旧路径；R1 后主路径用 repeat_spread）。"""
    vals = [float(r) for r in (ratios or []) if isinstance(r, (int, float))]
    if len(vals) < 2:
        return floor
    return max(floor, max(vals) - min(vals))
```

### `decide_verdict`

```python
def decide_verdict(correctness: bool | None, delta: float | None, noise: float,
                   pre_green: bool, claim: str = "", changed_files=None) -> str:
    """
    relaxed-revert：只有**正确性破坏**才 REVERT。
    """
    if not agent_changes(list(changed_files or [])):
        return "INVALID_NOOP"
    if correctness is False:
        return "REVERT"
    if claim.startswith("FAIL:accuracy"):
        return "REVERT"          # 精度破坏 = 真失败，必须回滚
    if claim.startswith("FAIL:evidence"):
        return "NEUTRAL"         # 证据链缺陷不归 agent
    if pre_green or correctness is None:
        return "NEUTRAL"
    if delta is not None and delta < -noise:
        return "KEEP"
    return "NEUTRAL"
```


## `gpu_window.py`

### `retry_text`

```python
def retry_text(threshold=None, retry_after=None):
    """公开的重试提示（paired 等其它测量入口共用，避免各自抄一份文案）。"""
    v = {"threshold": int(threshold if threshold is not None else contention_pct()),
         "retry_after_s": int(retry_after if retry_after is not None
                              else retry_after_s())}
    return _retry_hint(v)
```

### `blocked_entry`

```python
def blocked_entry(verdict):
    """一次判定结果 → blocked 五字段（busy 才有；调用方自己判 busy）。"""
    rec = {
        "kind": "engine_preflight",
        "reason": verdict.get("reason") or "",
        "samples": verdict.get("samples") or [],
        "threshold": verdict.get("threshold"),
        "retry_after_s": verdict.get("retry_after_s"),
    }
    return _entry_from_mark(rec, left=verdict.get("retry_after_s"))
```


## `signals.py`

### `load_surfaces_detail`

```python
def load_surfaces_detail() -> list:
    """
        攻击面**完整条目**（id / level / class / transform / legality …）。
    """
    d = card.read_yaml(SURFACES, {})
    ss = d.get("surfaces") if isinstance(d, dict) else d
    return [dict(s) for s in (ss or []) if isinstance(s, dict) and s.get("id")]
```


## `persist/base.py`

### `_card_has_variant`

```python
def _card_has_variant(ctx: dict, tag: str) -> bool:
    p = ctx["card_dir"] / COMMON_NAME
    try:
        return p.is_file() and ('"%s"' % tag) in p.read_text(encoding="utf-8")
    except OSError:
        return False
```


## `mcp_tool_owners.py`

### `owners_of`

```python
def owners_of(name: str):
    return tuple(TOOLS.get(str(name), {}).get("owners") or ())
```

### `orphans`

```python
def orphans():
    """没有任何归属的工具（应该恒为空）。"""
    return sorted(n for n, v in TOOLS.items() if not (v.get("owners") or ()))
```

### `evidence_tools`

```python
def evidence_tools():
    """产物被**性能证据门**认可的工具（PMC / ISA / trace）。"""
    return sorted(n for n, v in TOOLS.items()
                  if v.get("owner_gate") == "perf_evidence"
                  or any(o.startswith("gate:perf_evidence")
                         for o in (v.get("owners") or ())))
```


## `escalation.py`

### `is_high_perf_op`

```python
def is_high_perf_op(card) -> tuple:
    """兼容入口：纯高性能 **或** 含 GEMM 的复合算子都算（供旧调用方用）。"""
    ok, tok = is_pure_high_perf_op(card)
    if ok:
        return True, tok
    return contains_gemm(card)
```


## `perf_targets.py`

### `_ceiling_tf`

```python
def _ceiling_tf(roof: dict) -> tuple:
    c = roof.get("ceiling")
    c = c if isinstance(c, dict) else {}
    return (_f(c.get("max_tf_at_current_grid")), str(c.get("kind") or ""),
            str(c.get("upgrade_path") or ""), str(c.get("note") or ""))
```


## `plan/blocked.py`

### `public`

```python
def public(items):
    """对外 JSON 结构：`{schema, items:[五字段...]}`（status 用；next 直接给 list）。"""
    return {"schema": SCHEMA, "items": merge(items)}
```

