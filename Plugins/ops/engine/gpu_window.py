#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GPU 测量窗口前置检查（FIX10）：被占 → **快速拒测**，给 rule_id / retry_hint / retry_after_s。

## 为什么要有它（attempt-66 R4 实测，2026-12-06）

attempt-66 的唯一一次真实 A/B（12:30:09 起 `run impl-hip`）撞上**自家并行 track**
吃满 8 卡（W2 pytest 全量 / P3-A char / DELSTAGE pmc），12:30:44 才被 ab.py 前置检查
判「没有干净卡（HCU0=100%）」→ 0 记录。agent 拿到的是 `A/B 失败(rc=2)，没有记录`，
**没有 rule_id、没有等待/采样命令、没有重试间隔**：它只能再跑一次 `hy-smi` 看到
100%，然后放弃（19 分钟里最后 4 分钟都在收尾）。下一次它还会原样再撞一次。

结论：窗口被占不是「测量失败」，是**现在不该测**。这类拒绝必须：
  · 在**长测量之前**发生（不花 bench 子进程的时间）；
  · 不写账本记录（不产生脏数、不计方向 refute、不动 best/候选状态）；
  · 机器可读（`rule_id=gpu.busy`）且可执行（`retry_hint` + `retry_after_s`）；
  · 安静窗口**自动放行**（不需要 agent 改任何参数/加 `--force`）。

## 判定（三层；读不到一律 fail-open —— 环境问题不许当窗口问题）

1. **即时采样**：`hy-smi` 采 3 次，目标卡 HCU 最大值 > `CONTENTION_PCT`(20%，与
   engine/caliber.py 同源) → busy。
2. **上次窗口的证据**：`.artifacts/.../runs/loop/_gpu_window.json`（`retry_after_s`
   内有效，默认 60s）。上次 A/B 前置检查 rc=2 且采样 > `PREFLIGHT_PCT`
   (10%，与 scripts/gpu_guard.py::MAX_UTIL 同源 —— ab.py 前置检查比引擎更严)，
   或引擎自己刚拒过 → 现在即使 HCU 落在 10%~20% 也按「前置检查会再拒」快速拒测；
   若本次采样 ≤10%（安静窗口）→ **自动放行并清掉标记**。
3. 没有证据 → 放行（首次运行、无 hy-smi 的测试环境都不受影响）。

## 拒绝语义（`measure()` 在起 bench 子进程前调用本模块）

- **不进入长测量**：`repeat_measure` / ab.py / acc_probe 一个都不启动；
- **不写脏记录**：没有 runs/loop/*.jsonl、没有 bench_std、没有 receipt；
- **不计方向 refute**：没有记录 → finalize 的 `_bump_direction_refutes` 根本不会跑；
- `next --json` / `status` / stage 任务卡会带 `gpu.busy` 五字段与「等 GPU 窗口」提示
  （读上面的窗口标记，不在每次 status/next 里现场采样 —— 否则对外输出会随机器
  噪声变化，char 快照/断言都会 flaky）。

## 与环境变量的关系

- `OPS_GPU_RETRY_AFTER_S`：覆盖 `retry_after_s`（默认 60）。
- 卡的 `bench_args` 显式带 `--skip-preflight` 时**不快速拒测**（原有语义：显式跳过
  前置检查，数字不可进 atlas）；此时只打一行 caveat，不做隐藏的行为变更。
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# ---- 兄弟模块加载（复用 engine/_loader.py 的唯一实现）----
_ENGINE_DIR = Path(__file__).resolve().parent
if str(_ENGINE_DIR) not in sys.path:
    # `python3 -I` 下脚本目录不进 sys.path（同 loop_run_measure.py）
    sys.path.insert(0, str(_ENGINE_DIR))
try:
    from _loader import sibling as _loader_sibling
except Exception:                                        # noqa: BLE001
    _loader_sibling = None


def _sibling(name):
    """加载 engine/ 下的兄弟模块；加载失败返回 None（**不许让检查器自己崩**）。"""
    if _loader_sibling is None:
        return None
    try:
        return _loader_sibling(name)
    except Exception:                                    # noqa: BLE001
        return None


# ------------------------------------------------------------------ 常量（单一来源）
#: 稳定 rule_id。测试/agent 报告/blocked[] 都按这个 grep。
RULE_ID = "gpu.busy"

#: 引擎快速拒测阈值（%）：与 engine/caliber.py::CONTENTION_PCT 同源。
CONTENTION_PCT = 20

#: ab.py 前置检查阈值（%）：与 scripts/gpu_guard.py::MAX_UTIL 同源。
#: 引擎只对「上次窗口脏的证据」用这个更严的阈值（10%~20% 时 ab 也会拒）。
PREFLIGHT_PCT = 10

#: 窗口标记文件名（放在本轮 artifact 的 runs/loop/ 下，随账本一起被归档/清理）。
MARK_NAME = "_gpu_window.json"

#: 默认重试间隔（秒）；`OPS_GPU_RETRY_AFTER_S` 可覆盖。
DEFAULT_RETRY_AFTER_S = 60
RETRY_AFTER_ENV = "OPS_GPU_RETRY_AFTER_S"

#: agent 可见的「怎么解」文案（五字段里的 how_to_satisfy 同源）。
HOW_TO_SATISFY = (
    "等 GPU 安静窗口：`hy-smi` 看目标卡，HCU 连续 3 次 ≤%d%% 后再跑同一条 "
    "`loop.py run`（引擎自动放行；不要 --force，不要把 --skip-preflight 当解）"
    % CONTENTION_PCT)


def _caliber():
    """engine/caliber.py（HCU 采样 + CONTENTION_PCT 的权威实现）。"""
    return _sibling("caliber")


def _paths():
    """engine/paths.py（artifact 目录的唯一真源）。"""
    return _sibling("paths")


def contention_pct():
    """引擎快速拒测阈值（%）。与 caliber 同源；caliber 不可用时用模块常量。"""
    try:
        mod = _caliber()
        return int(getattr(mod, "CONTENTION_PCT", CONTENTION_PCT))
    except (TypeError, ValueError):
        return CONTENTION_PCT


def preflight_pct():
    """ab.py 前置检查阈值（%）。与 scripts/gpu_guard.py::MAX_UTIL 同源。"""
    try:
        if _loader_sibling is not None:
            from _loader import script as _loader_script   # noqa: PLC0415
            mod = _loader_script("gpu_guard")
            return float(getattr(mod, "MAX_UTIL", PREFLIGHT_PCT))
    except Exception:                                    # noqa: BLE001
        pass
    return float(PREFLIGHT_PCT)


def retry_after_s():
    """重试间隔（秒）。环境变量可覆盖；非法值回落默认，不抛。"""
    raw = os.environ.get(RETRY_AFTER_ENV)
    if raw is None or str(raw).strip() == "":
        return DEFAULT_RETRY_AFTER_S
    try:
        return max(0, int(float(str(raw).strip())))
    except (TypeError, ValueError):
        return DEFAULT_RETRY_AFTER_S


# ------------------------------------------------------------------ 采样
def _run(cmd, timeout=15):
    """跑一条读命令；失败返回空串（与 caliber._run 同语义，不抛）。"""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout if r.returncode == 0 else ""
    except Exception:                                    # noqa: BLE001
        return ""


def sample(device="0", n=3):
    """采 `n` 次目标卡 HCU（%）；读不到返回 None（**不猜 0**）。

    默认走 caliber.hcu_sample（hy-smi 解析的唯一实现）；模块缺失才退回本文件
    的等价解析，保证单文件/裁剪部署下仍能判断。
    """
    n = max(1, int(n or 1))
    cal = _caliber()
    fn = getattr(cal, "hcu_sample", None) if cal is not None else None
    if fn is not None:
        out = []
        for _ in range(n):
            try:
                out.append(fn(device))
            except Exception:                            # noqa: BLE001
                out.append(None)
        return out
    rows = _parse_hy_smi(_run(["hy-smi"]))
    return [rows.get(str(device)) for _ in range(n)]


def _parse_hy_smi(text):
    """解析 `hy-smi` 行 → {卡号字符串: HCU%}。解析不了的卡不出现。"""
    out = {}
    for line in str(text or "").splitlines():
        parts = line.split()
        if len(parts) < 7 or not parts[0].isdigit():
            continue
        try:
            out[parts[0]] = int(float(parts[6].rstrip("%")))
        except (TypeError, ValueError):
            continue
    return out


def _hcu_values(samples):
    """把采样列表收敛成数值列表（None/非法值剔除 —— 读不到不等于 0）。"""
    vals = []
    for s in samples or []:
        if isinstance(s, bool):
            continue
        try:
            vals.append(int(float(str(s).strip().rstrip("%"))))
        except (TypeError, ValueError):
            continue
    return vals


def _fmt_samples(samples):
    if not samples:
        return "无"
    return "[" + ", ".join("?" if s is None else str(s) for s in samples) + "]%"


# ------------------------------------------------------------------ 窗口标记（跨命令可见）
def _run_dir(card):
    """本轮 artifact 的 runs/loop 目录（读/写都走 engine/paths.py 的唯一真源）。

    只拼路径、**不 mkdir**：status/next 是只读命令，不能因为读窗口标记就造目录。
    """
    card = Path(str(card))
    mod = _paths()
    if mod is not None and hasattr(mod, "artifact_dir"):
        try:
            return Path(str(mod.artifact_dir(card))) / "runs" / "loop"
        except Exception:                                # noqa: BLE001
            pass
    return card / "runs" / "loop"


def mark_path(card):
    """窗口标记文件路径（`<card>/runs/loop/_gpu_window.json` 或 .artifacts 下）。"""
    return _run_dir(card) / MARK_NAME


def read_mark(card):
    """读窗口标记；不存在/坏文件返回 None（不抛）。"""
    try:
        p = mark_path(card)
        if not p.is_file():
            return None
        doc = json.loads(p.read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else None
    except (OSError, ValueError, TypeError):
        return None


def write_mark(card, *, kind, samples=None, device="0", reason="",
               retry_after=None):
    """原子写窗口标记（写失败只丢提示，不影响测量主路）。返回写入的记录或 None。"""
    if card is None:
        return None
    now = time.time()
    ra = retry_after_s() if retry_after is None else max(0, int(retry_after))
    vals = _hcu_values(samples)
    rec = {
        "schema": 1,
        "rule_id": RULE_ID,
        "kind": str(kind or "unknown"),
        "ts": datetime.now().astimezone().isoformat(timespec="seconds"),
        "epoch": round(now, 3),
        "device": str(device if device is not None else "0"),
        "samples": list(samples or []),
        "max_pct": max(vals) if vals else None,
        "threshold": contention_pct(),
        "preflight_pct": preflight_pct(),
        "retry_after_s": ra,
        "retry_until_epoch": round(now + ra, 3),
        "reason": str(reason or "")[:300],
    }
    try:
        p = mark_path(card)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(str(tmp), str(p))
        return rec
    except OSError:
        return None


def clear_mark(card):
    """清掉窗口标记（安静窗口放行 / 成功测量后调用）。失败不抛。"""
    if card is None:
        return False
    try:
        mark_path(card).unlink()
        return True
    except OSError:
        return False


def fresh_mark(card):
    """返回 (标记, 剩余秒数)；过期/不存在返回 (None, None)。"""
    rec = read_mark(card)
    if not isinstance(rec, dict):
        return None, None
    try:
        left = float(rec.get("retry_until_epoch") or 0) - time.time()
    except (TypeError, ValueError):
        left = 0.0
    if left <= 0:
        return None, None
    rec = dict(rec)
    rec["retry_left_s"] = int(round(left))
    return rec, int(round(left))


# ------------------------------------------------------------------ 判定
def _retry_hint(v):
    """可执行的重试提示（agent 照抄即可；含采样命令）。"""
    n = int(v.get("retry_after_s") or 0)
    pct = int(v.get("threshold") or CONTENTION_PCT)
    return ("先 `sleep %d` 再 `hy-smi` 看目标卡 HCU；连续 3 次 ≤%d%% 后重跑同一条 "
            "`loop.py run`（窗口安静时引擎会自动放行；不要 --force，"
            "也不要用 --skip-preflight 逃）" % (n, pct))


def _wait_command(v):
    n = int(v.get("retry_after_s") or 0)
    pct = int(v.get("threshold") or CONTENTION_PCT)
    return "sleep %d; hy-smi   # 目标卡 HCU 连续 3 次 ≤%d%% 再重跑" % (n, pct)


def retry_text(threshold=None, retry_after=None):
    """公开的重试提示（paired 等其它测量入口共用，避免各自抄一份文案）。"""
    v = {"threshold": int(threshold if threshold is not None else contention_pct()),
         "retry_after_s": int(retry_after if retry_after is not None
                              else retry_after_s())}
    return _retry_hint(v)


def judge(card=None, device="0", samples=None, n=3):
    """判定目标窗口能不能测。返回 dict（永远不抛、永远有 rule_id）。

    字段：busy / rule_id / threshold / samples / max_pct / known / retry_after_s /
    retry_hint / how_to_satisfy / wait_command / reason / mark / auto_allowed。
    """
    threshold = contention_pct()
    if samples is None:
        samples = sample(device, n)
    raw = list(samples or [])
    vals = _hcu_values(raw)
    live = max(vals) if vals else None
    ra = retry_after_s()
    out = {
        "rule_id": RULE_ID,
        "busy": False,
        "known": live is not None,
        "device": str(device if device is not None else "0"),
        "samples": raw,
        "max_pct": live,
        "threshold": threshold,
        "preflight_pct": preflight_pct(),
        "retry_after_s": ra,
        "retry_hint": "",
        "how_to_satisfy": HOW_TO_SATISFY,
        "wait_command": "",
        "reason": "",
        "mark": None,
        "auto_allowed": False,
        "cleared_mark": False,
    }
    mark, _left = fresh_mark(card) if card is not None else (None, None)
    if live is not None and live > threshold:
        out["busy"] = True
        out["reason"] = "即时采样 HCU max=%d%% > 快速拒测阈值 %d%%" % (live, threshold)
        out["mark"] = mark
    elif live is not None and mark is not None and live > preflight_pct():
        out["busy"] = True
        out["threshold"] = preflight_pct()
        out["reason"] = (
            "上次窗口脏（%s），本次 HCU max=%d%% > ab 前置检查阈值 %d%%（会再 rc=2）"
            % (mark.get("reason") or mark.get("kind") or "窗口脏",
               live, preflight_pct()))
        out["mark"] = mark
    elif live is None and mark is not None:
        out["busy"] = True
        out["reason"] = ("HCU 读不到，沿用上次窗口脏的证据（%s）"
                         % (mark.get("reason") or mark.get("kind") or "窗口脏"))
        out["mark"] = mark
    elif live is not None:
        out["reason"] = "窗口安静（HCU max=%d%%）" % live
        out["auto_allowed"] = True
        if mark is not None:
            # 安静窗口自动放行：标记作废，下一次不用再等
            clear_mark(card)
            out["cleared_mark"] = True
            out["reason"] += " → 自动放行（已清掉上次窗口脏标记）"
    else:
        out["reason"] = "HCU 读不到（无 hy-smi/权限不足）——不把环境问题当窗口问题，放行"

    out["retry_hint"] = _retry_hint(out) if out["busy"] else ""
    out["wait_command"] = _wait_command(out) if out["busy"] else ""
    return out


# ------------------------------------------------------------------ 五字段 / 渲染
def _entry_from_mark(rec, left=None):
    """窗口标记 → blocked 五字段（与 plan/blocked.py 同结构）。"""
    current = "%s：HCU 采样 %s（阈值 %s%%）；建议再等 %ss 后复采" % (
        rec.get("reason") or "上次测量窗口脏",
        _fmt_samples(rec.get("samples")),
        rec.get("threshold", CONTENTION_PCT),
        left if left is not None else rec.get("retry_after_s", DEFAULT_RETRY_AFTER_S))
    retry = ("先 `sleep %d` 再 `hy-smi` 看目标卡 HCU；连续 3 次 ≤%d%% 后重跑同一条 "
             "`loop.py run`" % (int(rec.get("retry_after_s") or DEFAULT_RETRY_AFTER_S),
                                int(rec.get("threshold") or CONTENTION_PCT)))
    how = ("等 GPU 安静窗口（别与其它 arm/任务/pytest 并行）；窗口安静后引擎自动放行，"
           "不需要改命令；**不要 --force、不要 --skip-preflight**")
    try:
        from plan import blocked as _blocked_mod         # noqa: PLC0415
        return _blocked_mod.entry(
            RULE_ID, current=current,
            threshold="测量前目标卡 HCU 连续 3 次 ≤%d%%（引擎阈值 %d%%；ab 前置检查 %d%%）"
                      % (int(rec.get("threshold") or CONTENTION_PCT),
                         int(contention_pct()), int(preflight_pct())),
            how_to_satisfy=how, retry_hint=retry)
    except Exception:                                    # noqa: BLE001
        return {
            "rule_id": RULE_ID,
            "threshold": ("测量前目标卡 HCU 连续 3 次 ≤%d%%（引擎阈值 %d%%）"
                          % (int(rec.get("threshold") or CONTENTION_PCT),
                             int(contention_pct()))),
            "current": str(current)[:400],
            "how_to_satisfy": how,
            "retry_hint": retry,
        }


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


def print_reject(verdict, stream=None):
    """agent 可见的快速拒测文案（含 rule_id / retry_hint / retry_after_s 字面量）。"""
    stream = stream or sys.stdout
    lines = [
        "[gpu.busy] GPU 测量窗口被占 —— 快速拒测（未启动 bench、未写账本、"
        "不计方向 refute）",
        "  目标卡：   %s" % verdict.get("device"),
        "  HCU 采样： %s（max=%s%%，阈值 %s%%）"
        % (_fmt_samples(verdict.get("samples")),
           "?" if verdict.get("max_pct") is None else verdict.get("max_pct"),
           verdict.get("threshold")),
        "  原因：     %s" % (verdict.get("reason") or ""),
        "  rule_id=gpu.busy  retry_after_s=%s"
        % verdict.get("retry_after_s"),
        "  retry_hint=%s" % verdict.get("retry_hint"),
        "  等窗口：   %s" % verdict.get("wait_command"),
        "  机器读：   `loop.py status --json | jq .blocked`（gpu.busy 五字段）",
    ]
    print("\n".join(lines), file=stream, flush=True)


def print_quiet_note(verdict, stream=None):
    """安静窗口自动放行时的**短**提示（只在有标记/异常时才有信息量）。"""
    if not verdict.get("auto_allowed"):
        return
    stream = stream or sys.stdout
    print("[gpu.busy] %s —— 继续测量" % (verdict.get("reason") or "窗口安静"),
          file=stream, flush=True)


def record_ab_failure(card, *, rc=None, samples=None, device="0", stream=None):
    """A/B 子进程失败后的归因：只有「窗口脏」的证据才写标记并给等待提示。

    - rc==2 是 ab.py 前置检查约定的失败码（也可能是 argparse 参数错，所以要看证据）；
      采样 max > ab 前置阈值(10%) → 认定窗口脏 → 写标记 + 打印 gpu.busy 提示；
      采样干净 → 明说「不是窗口问题」，让 agent 去看 [preflight] 输出；
    - 其它 rc / 采样未知 → 不写标记（不把未知当窗口问题）。
    """
    stream = stream or sys.stdout
    vals = _hcu_values(samples)
    live = max(vals) if vals else None
    pct = preflight_pct()
    if rc == 2 and live is not None and live > pct:
        rec = write_mark(
            card, kind="ab_preflight", samples=samples, device=device,
            reason="A/B 前置检查未过（rc=2），测量前后 HCU max=%d%% > %d%%"
                   % (live, pct))
        verdict = judge(card=card, device=device, samples=samples)
        verdict["busy"] = True
        verdict["threshold"] = int(pct)
        verdict["reason"] = "ab 前置检查未过（rc=2）且窗口采样超阈值"
        verdict["retry_hint"] = _retry_hint(verdict)
        verdict["wait_command"] = _wait_command(verdict)
        print("  判定：这次不是「测慢了/测挂了」，而是窗口脏 → 快速拒测；"
              "没有记录、不计方向 refute。", file=stream, flush=True)
        print_reject(verdict, stream=stream)
        return rec
    if rc == 2 and live is not None:
        print("  判定：A/B rc=2（前置检查未过），但测量前后 HCU 采样干净"
              "（max=%d%% ≤ %d%%）——更像设备绑定/构建产物/参数问题，不是窗口；"
              "看上面的 [preflight] 输出（不是 gpu.busy）。" % (live, int(pct)),
              file=stream, flush=True)
    return None


# ------------------------------------------------------------------ next/status/任务卡
#: 这些动作/命令会进入测量；只有它们才需要「等 GPU 窗口」提示。
_MEASURE_ACTIONS = ("run", "implement", "explore", "baseline")
_MEASURE_TASK_TYPES = ("ab_test", "implement", "direction", "paired", "run")


def needs_measurement(plan):
    """`next` 的计划是不是「接下来要测量」（决定要不要提示 GPU 窗口）。"""
    plan = plan or {}
    if not isinstance(plan, dict):
        return False
    act = str(plan.get("action") or "").strip().lower()
    ttype = str(plan.get("task_type") or "").strip().lower()
    if act in _MEASURE_ACTIONS or ttype in _MEASURE_TASK_TYPES:
        return True
    cmd = str(plan.get("cmd") or "")
    return bool(re.search(r"loop\.py\b.*\brun\b", cmd))


def plan_blockers(card, plan):
    """给 `next --json` / `status --json` 的 blocked[] 补 `gpu.busy`（**读标记，不采样**）。

    为什么不在 next/status 里现场 `hy-smi`：那会把机器当时的占用写进对外输出，
    `status --json` 的 char 快照和几十个断言会随机器负载 flaky。窗口忙的证据由
    `measure()` 的快速拒测写入窗口标记，next/status 只读它 → 稳定且可复现。
    """
    if card is None or not needs_measurement(plan):
        return []
    rec, left = fresh_mark(card)
    if rec is None:
        return []
    return [_entry_from_mark(rec, left=left)]


def prompt_note(card, plan):
    """stage 任务卡的一行提示（空串 = 不提示）。"""
    items = plan_blockers(card, plan)
    if not items:
        return ""
    e = items[0]
    return "⚠ 等 GPU 窗口（gpu.busy）：%s ｜ %s" % (
        e.get("current") or "", e.get("retry_hint") or "")
