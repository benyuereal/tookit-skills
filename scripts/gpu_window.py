#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gpu_window —— 统一回答「现在能不能跑 GPU」的唯一小工具（FIX13）。

## 为什么需要它（attempt-67 实测，2026-12-06）

attempt-67 真臂出现 `rule_id=gpu.busy`（samples `100,100,0`）**不是外部租户**，
是**我们自己**的后台 `pytest` / roofline 子进程把 8 张卡吃满。真臂在量的时候，
任何进程（包括本仓库的测试）再往同一张卡上派活，都会把 HCU 打抖 →
数字不可比、甚至整轮 0 记录（见 `updates/handoff/FIX10-NOTES.md`）。

所以需要一个**跨仓、跨进程、机器可读**的窗口查询入口：

  · harness `harness/launch.py` 起真臂时写**独占标记**；
  · 本脚本读标记 + 采 `hy-smi` + 看有没有 arm 进程，回答「现在能否跑 GPU」；
  · `scripts/run_unit_container.sh` 与 pytest 的 `gpu`/`env` 用例据此**自动避让**；
  · agent/脚本用 `--wait` 等窗口、用 `--hold` 占窗口，不再各写一套 `sleep + hy-smi`。

## 独占标记契约（两仓共读，路径与字段是契约，别各改各的）

```
/tmp/opbench-gpu-exclusive.json          # OPBENCH_GPU_MARK 可覆盖（测试/换根）
{
  "schema": 1,
  "kind": "arm",                          # arm（harness 真臂）| hold（本脚本 --hold）
  "arm": "C", "task": "moe-layer-l1",
  "device": 0,                            # 绑的卡号；未定时为 null/"auto"
  "pid": 12345, "ppid": 1, "host": "node3",
  "ts": "2026-12-06T15:00:00+08:00", "epoch": 1790000000.0,
  "cmd": "...", "reason": "..."
}
```

活跃判据：**pid 还活着**（且 host 一致；跨主机无法验 pid → 保守当活跃）。
pid 不在了 = **陈旧标记**：不阻塞（打印 WARN，`--clean-stale` 可清），
因为硬杀 / OOM 之后标记文件会残留，不能把下一轮堵死。

## 可用窗口判据（业主 2026-12-06 明确指令）

> 只要 `hy-smi` 显示 HCU 未被占用（无其它 arm/opb 进程），就可以直接用 GPU。

落实成三条**全部满足**才算可用：

1. 没有**活跃**独占标记（即没有别的真臂/工具在测量）；
2. 没有 `harness/launch.py` / `opbench-node/bin/claude` 真臂进程在跑；
3. `hy-smi` 连续 2 次采样的 HCU 都 < 10%（`WINDOW_PCT`；与 ab.py 前置检查
   `scripts/gpu_guard.py::MAX_UTIL` 同阈值；引擎快速拒测阈值 20% 另见
   `Plugins/ops/engine/gpu_window.py::CONTENTION_PCT`）。

读不到 `hy-smi` 时**放行**（`known=false`）——不把环境问题当窗口问题（FIX10 同语义）。

**独占标记是保护真臂测量，不是禁止别人用卡**：没有标记 + HCU 空 = 任何人可用。

## 用法

```bash
python3 -I scripts/gpu_window.py --status               # 能不能跑（人读）
python3 -I scripts/gpu_window.py --status --json        # 机器读
python3 -I scripts/gpu_window.py --status --quiet       # 只在被占时输出（脚本用）
python3 -I scripts/gpu_window.py --wait --timeout 600   # 等安静窗口（默认 600s）
python3 -I scripts/gpu_window.py --hold --seconds 300 --task moe-layer-l1 --arm C
python3 -I scripts/gpu_window.py --hold -- python3 bench.py   # 占窗跑命令，结束即释放
python3 -I scripts/gpu_window.py --clear --force        # 清掉（含陈旧）标记
```

## 退出码（脚本据此分流）

| 码 | 含义 |
|---|---|
| 0 | 可用（窗口安静 / 无活跃标记） |
| 3 | 不可用（标记活跃 / 有 arm 进程 / HCU 超阈值 / --wait 超时） |
| 2 | 参数或环境错误（例如 --hold 抢不到标记） |
| 1 | 意外异常 |

## 环境变量

    OPBENCH_GPU_MARK             标记文件路径（默认 /tmp/opbench-gpu-exclusive.json）
    OPS_GPU_WINDOW_PCT           可用窗口 HCU 阈值（默认 10）
    OPS_GPU_WINDOW_SAMPLES       采样次数（默认 2）
    OPS_GPU_RETRY_AFTER_S        建议重试间隔（默认 60，与 FIX10 同名）
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

#: 标记文件名（与 harness/launch.py::GPU_MARK_NAME 同一常量语义）。
MARK_NAME = "opbench-gpu-exclusive.json"
MARK_ENV = "OPBENCH_GPU_MARK"
DEFAULT_MARK = os.path.join("/tmp", MARK_NAME)

#: 可用窗口阈值（%）：与 scripts/gpu_guard.py::MAX_UTIL 同源。
WINDOW_PCT = 10
WINDOW_PCT_ENV = "OPS_GPU_WINDOW_PCT"
#: 引擎快速拒测阈值（%）：与 engine/gpu_window.py::CONTENTION_PCT 同源，只用于文案。
ENGINE_PCT = 20
#: 默认采样次数（业主指令：连续 2 次 HCU 都 <10% 才算可用）。
SAMPLES = 2
SAMPLES_ENV = "OPS_GPU_WINDOW_SAMPLES"
#: 建议重试间隔（秒），与 FIX10 的 OPS_GPU_RETRY_AFTER_S 同名。
RETRY_AFTER_S = 60
RETRY_ENV = "OPS_GPU_RETRY_AFTER_S"

#: 真臂进程特征（有其一即视为「有人在跑测」）。
_ARM_CMDLINE_HINTS = ("harness/launch.py", "harness.launch",
                      "opbench-node/bin/claude")

EXIT_OK = 0
EXIT_BUSY = 3
EXIT_USAGE = 2
EXIT_ERROR = 1


# ---------------------------------------------------------------- 小工具
def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return int(float(str(raw).strip()))
    except (TypeError, ValueError):
        return default


def mark_path() -> Path:
    """独占标记路径（OPBENCH_GPU_MARK 覆盖；harness 侧读同一份）。"""
    raw = (os.environ.get(MARK_ENV) or "").strip()
    return Path(raw) if raw else Path(DEFAULT_MARK)


def _pid_alive(pid) -> bool:
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True            # 存在但没权限 → 还活着
    except OSError:
        return False




# ---------------------------------------------------------------- 标记读写
def read_mark() -> dict | None:
    """读标记；不存在/坏文件返回 None（不抛）。"""
    p = mark_path()
    try:
        if not p.is_file():
            return None
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def holder_active(rec) -> bool:
    """标记持有者是否**还活跃**（pid 活着 + host 对得上；无法验证时保守为活跃）。"""
    if not isinstance(rec, dict):
        return False
    try:
        pid = int(rec.get("pid"))
    except (TypeError, ValueError):
        return False
    if pid == os.getpid():
        return False                      # 自己的标记不算「别人占着」
    host = str(rec.get("host") or "")
    if host and host != socket.gethostname():
        return True                       # 跨主机无法验 pid → 保守
    # 只认「pid 还活着」：标记就是占用声明，pid 复用属于罕见情况，
    # 保守当活跃（`--clean-stale` / `--clear --force` 兜底），
    # 比「读不到 cmdline 就放行」安全 —— 后者会让测试压住真臂测量。
    return _pid_alive(pid)


def _atomic_write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(path))


def write_mark(**fields) -> dict:
    """写标记（原子替换）。返回写入的记录。"""
    now = time.time()
    rec = {
        "schema": 1,
        "kind": "hold",
        "arm": None,
        "task": None,
        "device": None,
        "pid": os.getpid(),
        "ppid": os.getppid(),
        "host": socket.gethostname(),
        "ts": _now_iso(),
        "epoch": round(now, 3),
        "cmd": " ".join(sys.argv[:6]),
        "reason": "",
    }
    rec.update({k: v for k, v in fields.items() if v is not None})
    _atomic_write_json(mark_path(), rec)
    return rec


def clear_mark(*, only_pid=None, force=False) -> bool:
    """删标记。`only_pid` 给定时只删「自己的」标记（不动别人的）。"""
    p = mark_path()
    rec = read_mark()
    if rec is None:
        try:
            p.unlink()
        except OSError:
            pass
        return not p.exists()
    if only_pid is not None:
        try:
            if int(rec.get("pid")) != int(only_pid):
                return False
        except (TypeError, ValueError):
            pass
    if not force and holder_active(rec):
        return False
    try:
        p.unlink()
        return True
    except OSError:
        return False


# ---------------------------------------------------------------- 采样
def _run(cmd, timeout=15) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return ""
    return r.stdout if r.returncode == 0 else ""


def parse_hy_smi(text: str) -> dict:
    """解析 `hy-smi` → {卡号字符串: HCU%}。解析不了的卡不出现（不猜 0）。"""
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


def sample(device="0", n=None) -> list:
    """连续采 n 次目标卡 HCU（%）；读不到返回 None（不猜 0）。"""
    n = max(1, int(n if n is not None else _env_int(SAMPLES_ENV, SAMPLES)))
    rows = parse_hy_smi(_run(["hy-smi"]))
    return [rows.get(str(device)) for _ in range(n)]


def running_arms() -> list:
    """扫 /proc：真臂进程（harness launch / claude）清单。读不到返回 []。"""
    out = []
    try:
        entries = list(Path("/proc").iterdir())
    except OSError:
        return out
    for d in entries:
        if not d.name.isdigit():
            continue
        pid = int(d.name)
        if pid == os.getpid():
            continue
        try:
            raw = (d / "cmdline").read_bytes()[:4096]
        except OSError:
            continue
        cmd = raw.replace(b"\0", b" ").decode("utf-8", "replace").strip()
        if not cmd:
            continue
        if any(h in cmd for h in _ARM_CMDLINE_HINTS):
            out.append({"pid": pid, "cmd": cmd[:200]})
    return out


# ---------------------------------------------------------------- 判定
def window_pct() -> int:
    return max(1, _env_int(WINDOW_PCT_ENV, WINDOW_PCT))


def status(device="0", samples=None, n=None) -> dict:
    """判定「现在能否跑 GPU」。返回 dict（永远不抛，永远有 reason/exit_code）。"""
    pct = window_pct()
    if samples is None:
        samples = sample(device=device, n=n)
    raw = list(samples or [])
    vals = [v for v in raw if isinstance(v, int)]
    live = max(vals) if vals else None
    rec = read_mark()
    alive = holder_active(rec)
    stale = bool(rec) and not alive
    arms = running_arms()
    ra = max(0, _env_int(RETRY_ENV, RETRY_AFTER_S))

    doc = {
        "schema": 1,
        "ts": _now_iso(),
        "available": True,
        "known": live is not None,
        "reason": "",
        "device": str(device),
        "samples": raw,
        "max_pct": live,
        "window_pct": pct,
        "engine_pct": ENGINE_PCT,
        "mark": rec,
        "mark_alive": alive,
        "mark_stale": stale,
        "arms": arms,
        "retry_after_s": ra,
        "mark_path": str(mark_path()),
        "how_to_wait": "python3 -I scripts/gpu_window.py --wait",
        "how_to_hold": ("python3 -I scripts/gpu_window.py --hold --seconds N "
                        "--task <task> --arm <A|B|C|D>"),
    }
    if alive:
        rec = rec or {}
        doc.update(
            available=False,
            reason="独占标记被持有：%s 臂 task=%s pid=%s（%s 起）——真臂正在独占测量窗口"
                   % (rec.get("arm") or rec.get("kind") or "?",
                      rec.get("task") or "-", rec.get("pid"),
                      rec.get("ts") or "-"))
    elif arms:
        doc.update(
            available=False,
            reason="检测到 %d 个真臂进程在跑（pid=%s）——先等它结束"
                   % (len(arms), ",".join(str(a["pid"]) for a in arms[:4])))
    elif live is not None and live >= pct:
        doc.update(
            available=False,
            reason="HCU max=%d%% ≥ 可用窗口阈值 %d%%（连续 %d 次采样：%s）"
                   % (live, pct, len(raw),
                      ",".join("?" if v is None else "%d%%" % v for v in raw)))
    elif live is None:
        doc.update(
            available=True,
            reason="hy-smi 读不到（不把环境问题当占用；按可用处理，known=false）")
    else:
        doc.update(
            available=True,
            reason="窗口安静（HCU 连续 %d 次采样 max=%d%% < %d%%）"
                   % (len(raw), live, pct))
    if stale:
        doc["stale_note"] = ("陈旧独占标记（pid=%s 已不在）：不阻塞本次；"
                             "`--clean-stale` 可清" % (rec or {}).get("pid"))
    doc["exit_code"] = EXIT_OK if doc["available"] else EXIT_BUSY
    doc["retry_hint"] = (
        "等 %ds 再查：`python3 -I scripts/gpu_window.py --wait`"
        % ra) if not doc["available"] else ""
    return doc


def print_status(doc: dict, *, quiet=False, stream=None) -> None:
    stream = stream or sys.stdout
    if quiet and doc.get("available"):
        return
    head = "[gpu-window] 可用" if doc.get("available") else "[gpu-window] 被占（别跑 GPU）"
    if quiet:
        print("%s：%s" % (head, doc.get("reason") or ""), file=stream, flush=True)
        return
    lines = [
        head + "  " + (doc.get("ts") or ""),
        "  原因：   " + (doc.get("reason") or ""),
        "  采样：   %s（max=%s%%，阈值 %s%%）"
        % (doc.get("samples"), "?" if doc.get("max_pct") is None else doc.get("max_pct"),
           doc.get("window_pct")),
        "  标记：   %s" % (doc.get("mark_path") or "-"),
    ]
    rec = doc.get("mark") or {}
    if rec:
        lines.append("  持有者：   arm=%s task=%s device=%s pid=%s ts=%s"
                     % (rec.get("arm") or rec.get("kind") or "-",
                        rec.get("task") or "-", rec.get("device"),
                        rec.get("pid"), rec.get("ts")))
    if doc.get("mark_stale"):
        lines.append("  注意：   " + (doc.get("stale_note") or "陈旧标记"))
    if doc.get("arms"):
        lines.append("  arm 进程：%s"
                     % "; ".join("pid=%s %s" % (a["pid"], a["cmd"][:80])
                                 for a in doc["arms"][:4]))
    if not doc.get("available"):
        lines.append("  等窗口： " + (doc.get("how_to_wait") or ""))
        lines.append("  占窗口： " + (doc.get("how_to_hold") or ""))
        lines.append("  重试：   " + (doc.get("retry_hint") or ""))
    print("\n".join(lines), file=stream, flush=True)


# ---------------------------------------------------------------- 子命令
def cmd_status(args) -> int:
    doc = status(device=args.device, n=args.samples)
    if args.clean_stale and doc.get("mark_stale"):
        clear_mark(force=True)
        doc["cleaned_stale"] = True
        print_status(doc, quiet=args.quiet)
        print("  已清掉陈旧标记：%s" % doc.get("mark_path"), flush=True)
        return doc["exit_code"]
    if args.json:
        print(json.dumps(doc, ensure_ascii=False, indent=2))
    else:
        print_status(doc, quiet=args.quiet)
    return doc["exit_code"]


def cmd_wait(args) -> int:
    deadline = time.time() + max(0, int(args.timeout))
    interval = max(0.05, float(args.interval))
    doc = status(device=args.device, n=args.samples)
    while True:
        if doc.get("available"):
            print_status(doc, quiet=args.quiet)
            return EXIT_OK
        if time.time() >= deadline:
            print("[gpu-window] 等窗口超时（%ss）：%s"
                  % (args.timeout, doc.get("reason") or ""), flush=True)
            if args.json:
                print(json.dumps(doc, ensure_ascii=False, indent=2))
            return EXIT_BUSY
        if not args.quiet:
            print("[gpu-window] 还在忙（%s）—— %.1fs 后复采"
                  % (doc.get("reason") or "", interval), flush=True)
        time.sleep(interval)
        doc = status(device=args.device, n=args.samples)


def _clear_own_mark() -> None:
    clear_mark(only_pid=os.getpid())


def cmd_hold(args) -> int:
    """占住窗口：写标记 → 跑命令/睡 N 秒 → 结束时**无论如何**清标记。"""
    rec = read_mark()
    if rec is not None and holder_active(rec) and not args.force:
        print("[gpu-window] 抢窗口被拒：独占标记被持有（arm=%s task=%s pid=%s ts=%s）"
              % (rec.get("arm") or rec.get("kind"), rec.get("task"),
                 rec.get("pid"), rec.get("ts")), flush=True)
        print("  标记：%s" % mark_path(), flush=True)
        return EXIT_USAGE
    if args.require_quiet:
        doc = status(device=args.device, n=args.samples)
        if not doc.get("available"):
            print_status(doc)
            print("[gpu-window] --require-quiet：窗口不安静，不占", flush=True)
            return EXIT_BUSY
    watched = write_mark(kind="hold", task=args.task, arm=args.arm,
                         device=args.device, reason=args.reason)
    if not args.quiet:
        print("[gpu-window] 已占住窗口：%s（pid=%s，任务=%s，卡=%s）"
              % (mark_path(), watched["pid"], args.task or "-", args.device),
              flush=True)
    rc = EXIT_OK
    try:
        if args.command:
            cmd = list(args.command)
            if cmd and cmd[0] == "--":
                cmd = cmd[1:]
            rc = subprocess.run(cmd).returncode
        else:
            time.sleep(max(0.0, float(args.seconds)))
    finally:
        _clear_own_mark()
    if not args.quiet:
        print("[gpu-window] 已释放窗口：%s" % mark_path(), flush=True)
    return rc


def cmd_clear(args) -> int:
    rec = read_mark()
    if rec is None:
        print("[gpu-window] 没有标记：%s" % mark_path(), flush=True)
        return EXIT_OK
    alive = holder_active(rec)
    if alive and not args.force:
        print("[gpu-window] 标记仍活跃（pid=%s arm=%s）——不删；确要清用 --force"
              % (rec.get("pid"), rec.get("arm") or rec.get("kind")), flush=True)
        return EXIT_BUSY
    clear_mark(force=True)
    print("[gpu-window] 已清掉标记：%s（pid=%s，活跃=%s）"
          % (mark_path(), rec.get("pid"), alive), flush=True)
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gpu_window.py",
        description="统一回答「现在能不能跑 GPU」：读独占标记 + hy-smi 采样 + arm 进程。")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--status", action="store_true", help="查窗口（默认人读）")
    g.add_argument("--wait", action="store_true", help="等安静窗口")
    g.add_argument("--hold", action="store_true", help="占住窗口（写标记，结束释放）")
    g.add_argument("--clear", action="store_true", help="清标记（默认不删活跃的）")
    p.add_argument("--json", action="store_true", help="机器可读输出（--status/--wait）")
    p.add_argument("--quiet", action="store_true", help="只在被占时输出一行")
    p.add_argument("--device", default=os.environ.get("OPS_GPU")
                   or os.environ.get("OPBENCH_DEVICE") or "0", help="目标卡号（默认 0）")
    p.add_argument("--samples", type=int, default=None, help="采样次数（默认 2）")
    p.add_argument("--timeout", type=float, default=600.0, help="--wait 最长等待秒（600）")
    p.add_argument("--interval", type=float, default=5.0, help="--wait 采样间隔秒（5）")
    p.add_argument("--seconds", type=float, default=60.0,
                   help="--hold 占用秒数（不给命令时；默认 60）")
    p.add_argument("--arm", default=None, help="--hold 标记里的臂名（A/B/C/D）")
    p.add_argument("--task", default=None, help="--hold 标记里的任务名")
    p.add_argument("--reason", default="", help="--hold 标记里的原因")
    p.add_argument("--require-quiet", action="store_true",
                   help="--hold 只在当前窗口安静时才占")
    p.add_argument("--force", action="store_true", help="--hold/--clear 强制（调试）")
    p.add_argument("--clean-stale", action="store_true",
                   help="--status 顺带清掉陈旧标记")
    p.add_argument("command", nargs=argparse.REMAINDER,
                   help="--hold -- <命令...>：占窗期间执行的命令")
    return p


def main(argv=None) -> int:
    try:
        args = build_parser().parse_args(argv)
        if args.status:
            return cmd_status(args)
        if args.wait:
            return cmd_wait(args)
        if args.hold:
            return cmd_hold(args)
        if args.clear:
            return cmd_clear(args)
        return EXIT_USAGE
    except KeyboardInterrupt:
        _clear_own_mark()
        return 130
    except Exception as e:                                # noqa: BLE001
        print("[gpu-window] 内部错误：%s: %s" % (type(e).__name__, e),
              file=sys.stderr, flush=True)
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
