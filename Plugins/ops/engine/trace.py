# -*- coding: utf-8 -*-
"""
trace —— 结构化迭代轨迹（trace）的**唯一写入实现**（TRACE-1）。

## 为什么需要它

真臂 attempt-66→71 暴露：transcript（一次 100+ 工具调用）与账本都在，但
**「一轮迭代的完整链路」不在** —— 当时的状态签名是什么、为什么这么决策、
agent 调了哪些工具、被哪道门以什么 rule_id 拒、测量怎么判、最后沉淀了什么，
只能事后人肉读 transcript。本模块把这些事实写成**结构化事件**，供
`scripts/trace_report.py` 出时间线与聚合表，反哺流程。

## 三条硬约束（写进代码，不只写文档）

1. **故障静默降级**：任何异常（目录不可写、磁盘满、序列化失败、线程起不来）
   都在本模块内部吞掉并置 `broken`，**绝不许冒泡**到主流程 —— trace 是旁路，
   不是主路的一部分。
2. **不阻塞主流程**：事件进有界队列，由后台线程批量 append；队列满就**丢事件**
   （计 drop 数），不等待、不重试、不 print。`OPS_TRACE_SYNC=1` 可切同步模式
   （只给测试/排障用）。
3. **不改既有输出**：只 append `<attempt>/trace/events.jsonl`，不 print、
   不碰 stdout/JSON 契约、不写卡内运行态。

## 事件模型

`run_start` / `signature` / `decision` / `task_plan` / `tool_call` / `gate_reject` /
`measure` / `persist` / `sediment` / `run_end`（10 类，详见
`docs/design/TRACE-SCHEMA.md`）。

每条事件都有公共字段：`schema` / `ts` / `seq` / `pid` / `kind` / `trace_id` /
`attempt` / `arm` / `task` / `round_ts`。

## 开关与落盘位置

* `OPS_TRACE`：默认 **on**；`=0/false/off/no` 关；`=1` 强制开（pytest 下也开）。
  在 pytest 下**默认自动关**（与 `MEMORY_WRITE` 同一约定：测试不许往真实
  attempt / 仓库写运行态）。显式 `OPS_TRACE=1` 覆盖这个自动关。
* `OPS_TRACE_DIR`：显式指定 trace 目录（测试用）。
* `OPS_TRACE_ATTEMPT`：显式指定 attempt 根（其下建 `trace/`）。
* 否则从 cwd 向上找 attempt 根（目录名 `attempt-*`，或含 `meta.json`+`skill/`）；
  真臂里 cwd 可能是 `<attempt>/skill/Plugins/.../skills/<card>`，也能找到。
* 都找不到（例如在仓库根裸跑）→ **静默关闭**，不往仓库里丢 `trace/`。
"""
from __future__ import annotations

import atexit
import json
import os
import queue
import re
import sys
import threading
import time
import types
from pathlib import Path

#: 事件 schema 版本。新增字段是 homeomorphic 的（向后兼容）；改字段语义才升版。
SCHEMA = 1

#: 总开关（默认 on，pytest 下自动关，见 `_enabled`）。
ENV = "OPS_TRACE"
#: 显式 trace 目录（优先级最高）。
ENV_DIR = "OPS_TRACE_DIR"
#: 显式 attempt 根（优先级次之，落盘到 `<attempt>/trace`）。
ENV_ATTEMPT = "OPS_TRACE_ATTEMPT"
#: `1` = 同步写（不启后台线程；只给测试/排障）。
ENV_SYNC = "OPS_TRACE_SYNC"

#: 事件类型（10 类）。新增类型必须同步 `docs/design/TRACE-SCHEMA.md`、
#: `scripts/trace_report.py` 的渲染分支与 `test_trace_schema.py` 的期望集合。
KINDS = (
    "run_start",
    "signature",
    "decision",
    "task_plan",
    "tool_call",
    "gate_reject",
    "measure",
    "persist",
    "sediment",
    "run_end",
)

#: 每条事件都必须带的公共字段（顺序即写盘顺序，便于人读）。
COMMON_FIELDS = (
    "schema", "ts", "seq", "pid", "kind",
    "trace_id", "attempt", "arm", "task", "round_ts",
)

#: 每类事件的**载荷**必填键。缺失即 schema 违规（`validate_event` 报出来）。
PAYLOAD_FIELDS = {
    "run_start": ("cmd",),
    "signature": ("state",),
    "decision": ("decision",),
    "task_plan": ("task_type",),
    "tool_call": ("tool_id",),
    "gate_reject": ("rule_id",),
    #: measure 有两种形态：①「测到了」（无 decision，带 runs）
    #: ②「判定了」（有 decision + record_id，单变体）。两者都合法。
    "measure": ("shape",),
    "persist": ("step", "status"),
    "sediment": ("what",),
    "run_end": ("rc",),
}

#: 单值最大长度。trace 是索引不是正文：长文本截断（transcript 才是全文）。
MAX_VALUE_CHARS = 400
#: 队列上限。满了丢事件（丢比卡主流程好）。
QUEUE_MAX = 4096

#: 进程内共享状态键。**同一进程里 trace.py 可能被按多个 key 加载**
#: （`_ops_engine_trace` / `_ns_trace`），所以单例挂 sys.modules 而不是模块全局，
#: 否则两个实例会各建线程、各从 0 起 seq，往同一个文件写乱序。
_STATE_KEY = "_ops_trace_state"
_STOP = object()


# ─────────────────────────────────────────────────────────── 进程内共享状态

def _state() -> types.ModuleType:
    st = sys.modules.get(_STATE_KEY)
    if isinstance(st, types.ModuleType):
        return st
    st = types.ModuleType(_STATE_KEY)
    st.writer = None
    st.broken = None
    # 锁也放共享状态里：trace.py 可能被按多个模块名加载（loop 用
    # `_ops_engine_trace`、plan/ 用 `_ns_trace`），各自的模块级锁不互斥，
    # 会各建一个 writer/线程往同一文件写乱序 —— 单例必须整体共享。
    st.init_lock = threading.Lock()
    sys.modules[_STATE_KEY] = st
    return st


def _now_iso() -> str:
    """本地时间 ISO8601（带毫秒）。与账本 `ts` 同一时钟（`time.strftime` 系列）。"""
    t = time.time()
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t)) + ".%03d" % (
        int((t - int(t)) * 1000) % 1000)


# ───────────────────────────────────────────────────────────── 环境与路径解析

def _env_bool(raw):
    """'0'/'false'/... → False；'1'/'true'/... → True；其他 → None。"""
    v = str(raw or "").strip().lower()
    if v in ("0", "false", "no", "off", "disable", "disabled"):
        return False
    if v in ("1", "true", "yes", "on", "enable", "enabled"):
        return True
    return None


def _enabled() -> tuple[bool, str]:
    """(是否启用, 原因)。pytest 下默认关；显式 `OPS_TRACE=1` 覆盖。"""
    raw = os.environ.get(ENV)
    if raw is None or not str(raw).strip():
        if "pytest" in sys.modules:
            return False, "pytest-auto-off"
        return True, "default"
    flag = _env_bool(raw)
    if flag is None:
        return True, "env-unknown(%r)" % raw
    return flag, "env"


_ATTEMPT_RE = re.compile(r"^attempt[-_.][0-9A-Za-z._-]+$")


def _looks_like_attempt(p: Path) -> bool:
    """attempt 根的两种判据：目录名 `attempt-N`，或带 `meta.json` + `skill/`。"""
    try:
        if _ATTEMPT_RE.match(p.name):
            return True
        return (p / "meta.json").is_file() and (p / "skill").is_dir()
    except OSError:
        return False


def find_attempt_root(cwd=None, max_depth: int = 8):
    """从 cwd 向上找 attempt 根；找不到返回 None（**不猜、不新建**）。"""
    try:
        p = Path(cwd or os.getcwd()).resolve()
    except (OSError, ValueError):
        return None
    for _ in range(max_depth + 1):
        if _looks_like_attempt(p):
            return p
        if p.parent == p:
            break
        p = p.parent
    return None


def resolve_trace_dir(cwd=None):
    """(trace 目录 or None, 来源)。找不到返回 (None, 'none') —— 调用方据此静默关。"""
    raw = os.environ.get(ENV_DIR)
    if raw:
        try:
            return Path(raw).expanduser(), "OPS_TRACE_DIR"
        except (OSError, ValueError):
            return None, "none"
    raw = os.environ.get(ENV_ATTEMPT)
    if raw:
        try:
            return Path(raw).expanduser() / "trace", "OPS_TRACE_ATTEMPT"
        except (OSError, ValueError):
            return None, "none"
    root = find_attempt_root(cwd)
    if root is not None:
        return root / "trace", "attempt"
    return None, "none"


def _attempt_meta(root: Path) -> dict:
    """读 attempt 的 `meta.json`（arm/task）。读不到返回 {} —— 缺元数据不影响写事件。"""
    try:
        doc = json.loads((root / "meta.json").read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else {}
    except (OSError, ValueError):
        return {}


# ─────────────────────────────────────────────────────────────── 值清洗

def _fit(value, depth=0):
    """把任意值压成可 JSON 序列化、长度受限的形态（深结构转 repr）。"""
    if depth > 3:
        return _short(repr(value))
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return _short(value)
    if isinstance(value, (list, tuple)):
        return [_fit(v, depth + 1) for v in list(value)[:50]]
    if isinstance(value, dict):
        out = {}
        for i, (k, v) in enumerate(value.items()):
            if i >= 50:
                break
            out[str(_short(k, 80))] = _fit(v, depth + 1)
        return out
    return _short(repr(value))


def _short(text, limit=MAX_VALUE_CHARS) -> str:
    s = str(text)
    return s if len(s) <= limit else s[:limit] + "…(截断 %dB)" % (len(s) - limit)


# ─────────────────────────────────────────────────────────────── TraceWriter

class TraceWriter:
    """append-only JSONL 写入器。**任何方法都不许抛异常**（故障静默降级）。"""

    def __init__(self, path=None, *, sync=None, cwd=None):
        self.enabled = False
        self.reason = ""
        self.broken = None
        self.dropped = 0
        self.written = 0
        self.path = None
        self._q = None
        self._thread = None
        self._fh = None
        self._seq = 0
        self._pending = 0
        self._lock = threading.Lock()
        self._closed = False
        try:
            ok, why = _enabled()
            self.reason = why
            if not ok:
                return
            if path is None:
                d, why2 = resolve_trace_dir(cwd)
                if d is None:
                    self.reason = "no-attempt-context"
                    return
                self.reason = why2
                path = Path(d) / "events.jsonl"
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self.path = path
            self._seq = _last_seq(path)
            self.enabled = True
            if sync is None:
                sync = _env_bool(os.environ.get(ENV_SYNC)) is True
            self._sync = bool(sync)
            self.trace_id = "tr-%s-p%d-%s" % (
                time.strftime("%Y%m%dT%H%M%S"), os.getpid(), _short(path.parent.name, 40))
            self.round_ts = _now_iso()
            meta = {}
            root = path.parent.parent
            if _looks_like_attempt(root):
                meta = _attempt_meta(root)
                self.attempt = str(meta.get("attempt") or root.name)
            else:
                self.attempt = str(os.environ.get("OPS_RUN_ID") or root.name)
            self.arm = str(meta.get("arm") or os.environ.get("OPS_ARM") or "")
            self.task = str(meta.get("task") or os.environ.get("OPS_TRACE_TASK") or "")
            if not self._sync:
                self._q = queue.Queue(maxsize=QUEUE_MAX)
                self._thread = threading.Thread(
                    target=self._pump, name="ops-trace-writer", daemon=True)
                self._thread.start()
            atexit.register(self.close)
        except Exception as exc:                     # noqa: BLE001 —— 静默降级
            self.enabled = False
            self.broken = "%s: %s" % (type(exc).__name__, exc)

    # -- 写盘 ------------------------------------------------------------
    def _write_batch(self, batch) -> None:
        try:
            with open(self.path, "a", encoding="utf-8") as fh:
                for ev in batch:
                    fh.write(json.dumps(ev, ensure_ascii=False, sort_keys=False) + "\n")
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
            with self._lock:
                self.written += len(batch)
        except Exception as exc:                     # noqa: BLE001
            self.broken = "%s: %s" % (type(exc).__name__, exc)

    def _pump(self) -> None:
        try:
            while True:
                item = self._q.get()
                batch = []
                stop = False
                while True:
                    if item is _STOP:
                        stop = True
                    else:
                        batch.append(item)
                    try:
                        item = self._q.get_nowait()
                    except queue.Empty:
                        break
                if batch:
                    self._write_batch(batch)
                with self._lock:
                    self._pending = max(0, self._pending - len(batch))
                if stop:
                    break
        except Exception as exc:                     # noqa: BLE001 —— 线程死掉也不许吵
            self.broken = "%s: %s" % (type(exc).__name__, exc)

    # -- 对外 API --------------------------------------------------------
    def emit(self, kind, **fields) -> None:
        """写一条事件。**永不抛异常、永不阻塞**。"""
        if not self.enabled or self._closed:
            return
        try:
            with self._lock:
                self._seq += 1
                seq = self._seq
            ev = {
                "schema": SCHEMA,
                "ts": _now_iso(),
                "seq": seq,
                "pid": os.getpid(),
                "kind": str(kind),
                "trace_id": self.trace_id,
                "attempt": self.attempt,
                "arm": self.arm,
                "task": self.task,
                "round_ts": self.round_ts,
            }
            for k, v in fields.items():
                if k in ev:
                    continue
                ev[str(k)] = _fit(v)
            if self._sync:
                self._write_batch([ev])
                return
            try:
                self._q.put_nowait(ev)
                with self._lock:
                    self._pending += 1
            except queue.Full:
                self.dropped += 1
        except Exception as exc:                     # noqa: BLE001
            self.broken = "%s: %s" % (type(exc).__name__, exc)

    def flush(self, timeout: float = 3.0) -> bool:
        """等后台线程把队列写完（测试/报告前用）。返回是否已清空。"""
        if not self.enabled:
            return True
        try:
            if self._sync:
                return True
            deadline = time.time() + max(0.0, float(timeout))
            while time.time() < deadline:
                with self._lock:
                    if self._pending == 0:
                        return True
                time.sleep(0.001)
            return False
        except Exception:                            # noqa: BLE001
            return False

    def close(self) -> None:
        """flush + 停线程。atexit 与测试都会调；重复调用安全。"""
        if not self.enabled or self._closed:
            return
        try:
            self.flush(timeout=3.0)
            self._closed = True
            if self._q is not None:
                try:
                    self._q.put_nowait(_STOP)
                except queue.Full:
                    pass
            if self._thread is not None:
                self._thread.join(timeout=1.0)
        except Exception as exc:                     # noqa: BLE001
            self.broken = "%s: %s" % (type(exc).__name__, exc)
            self._closed = True


def _last_seq(path: Path) -> int:
    """读已有文件的最后一条 seq（跨进程追加时保持单调）。

    只读尾部 64KB：events.jsonl 可能很大，不能整文件读（trace 不许拖慢主流程）。
    """
    try:
        size = path.stat().st_size
        with open(path, "rb") as fh:
            if size > 65536:
                fh.seek(size - 65536)
            tail = fh.read().decode("utf-8", "replace")
        for line in reversed(tail.splitlines()):
            line = line.strip()
            if not line:
                continue
            try:
                seq = json.loads(line).get("seq")
            except (ValueError, AttributeError):
                continue
            if isinstance(seq, int):
                return seq
    except (OSError, ValueError):
        pass
    return 0


# ───────────────────────────────────────────────────── 进程级单例 + 埋点 API

def writer() -> TraceWriter:
    """取进程级单例（首次调用时创建；创建失败也返回一个 disabled 实例）。"""
    st = _state()
    w = getattr(st, "writer", None)
    if w is not None:
        return w
    with st.init_lock:
        w = getattr(st, "writer", None)
        if w is None:
            try:
                w = TraceWriter()
            except Exception as exc:                 # noqa: BLE001
                w = TraceWriter.__new__(TraceWriter)
                w.enabled = False
                w.broken = "%s: %s" % (type(exc).__name__, exc)
                w.reason = "init-error"
            st.writer = w
    return w


def event(kind, **fields) -> None:
    """轻量埋点入口：`event("measure", shape="pub-2048", ...)`。

    **永不抛异常**。这是所有埋点位置的唯一入口 —— 埋点代码不做 try/except
    也安全（异常在 writer 内部吞掉）。
    """
    try:
        writer().emit(kind, **fields)
    except Exception:                                # noqa: BLE001
        pass


def flush(timeout: float = 3.0) -> bool:
    try:
        return writer().flush(timeout=timeout)
    except Exception:                                # noqa: BLE001
        return False


def close() -> None:
    try:
        writer().close()
    except Exception:                                # noqa: BLE001
        pass


def status() -> dict:
    """自检/测试用：当前 writer 的开关与落盘状态（**只读，不建 writer**）。"""
    st = _state()
    w = getattr(st, "writer", None)
    if w is None:
        ok, why = _enabled()
        d, dwhy = resolve_trace_dir()
        return {"enabled": bool(ok and d is not None), "reason": why,
                "dir_source": dwhy, "path": None, "written": 0, "dropped": 0,
                "broken": None, "instantiated": False}
    return {"enabled": bool(w.enabled), "reason": w.reason,
            "path": str(w.path) if w.path else None,
            "written": int(w.written), "dropped": int(w.dropped),
            "broken": w.broken, "instantiated": True}


def reset() -> None:
    """测试用：关掉并清掉进程级单例（下一次 `event()` 重新解析环境）。"""
    st = _state()
    w = getattr(st, "writer", None)
    if w is not None:
        try:
            w.close()
        except Exception:                            # noqa: BLE001
            pass
    st.writer = None


# ───────────────────────────────────────────────────────── 关联键小工具

def record_id(rec) -> str:
    """账本记录的相关键，与 `engine/persist.record_key` **同一口径**
    （`ts|tag|impl_sha256`，缺 sha 时退化成 `ts|tag|cand=<ms>`）。

    不 import persist（避免 engine 内部耦合 + 循环加载）：这是那两个模块之间
    唯一的字段契约，测试 `test_trace_schema` 用两边实现做交叉断言。
    """
    if not isinstance(rec, dict):
        return ""
    ts, tag = rec.get("ts"), rec.get("tag")
    code = rec.get("code")
    sha = code.get("impl_sha256") if isinstance(code, dict) else None
    if sha:
        return "%s|%s|%s" % (ts, tag, sha)
    return "%s|%s|cand=%r" % (ts, tag, rec.get("cand_ms"))


def tool_call_id(tool_id: str, seq_hint=None) -> str:
    """工具调用相关键：`<tool>-<pid>-<n>`（与 transcript 的 tool_use.id 用
    `attempt + tool_id + ts` 对齐，见 TRACE-SCHEMA.md §4）。"""
    return "tc-%s-p%d-%s" % (_short(tool_id, 40), os.getpid(),
                            seq_hint if seq_hint is not None else int(time.time() * 1000))


# ───────────────────────────────────────────────────────────── schema 校验

def validate_event(ev) -> list:
    """校验一条事件。返回问题清单（空 = 合规）。

    消费方（report / 反哺脚本）用它做 fail-loud 的入参检查；写入路径**不做**
    这项校验（每事件多一次全字段扫描不值得，trace 是旁路）。
    """
    probs = []
    if not isinstance(ev, dict):
        return ["事件不是 JSON 对象：%r" % (type(ev).__name__,)]
    for k in COMMON_FIELDS:
        if k not in ev:
            probs.append("缺公共字段 %s" % k)
    if ev.get("schema") != SCHEMA:
        probs.append("schema=%r（期望 %d）" % (ev.get("schema"), SCHEMA))
    kind = ev.get("kind")
    if kind not in KINDS:
        probs.append("未知事件类型 %r（合法：%s）" % (kind, "/".join(KINDS)))
        return probs
    if not isinstance(ev.get("seq"), int) or int(ev.get("seq")) < 1:
        probs.append("seq 必须是正整数：%r" % (ev.get("seq"),))
    if not str(ev.get("ts") or ""):
        probs.append("ts 为空")
    for k in PAYLOAD_FIELDS.get(kind, ()):
        if k not in ev:
            probs.append("%s 缺载荷字段 %s" % (kind, k))
    return probs
