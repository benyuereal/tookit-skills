#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ops 门禁的检查函数（从 hooks/ops_gate.py 拆出来）。

hook 自己只负责「什么时候问、问到了怎么拦」；这里放「问什么」——A/B/C/D 契约与
身份、E 编译产物、F verified 提案。判定本身仍然只调用 opverify / opmanifest /
loop.py 里已有的函数，本模块不重新实现一遍判定逻辑。

`Checks` 以 root 为构造参数，测试可以指向临时仓库树。
"""

import collections
import json
import os
import pathlib
import re
import shlex
import subprocess
import sys

RESULT_REQUIRED = ("node", "op", "fingerprint")
PROPOSAL_KEYS = ("target", "evidence", "approved_by")
VERIFIED_STATUS_RE = re.compile(r"(?i)^\s*(?:[-*+]\s+)?status\s*:\s*[\"']?verified\b")
VERIFIED_WORD_RE = re.compile(r"已验证|\b[Vv]erified\b")

# 超过这个天数的 manifest 只提示不拦截：结论本身已经过期，该重新量而不是继续引用。
STALE_DAYS = 7

# ======================================================================
# 流程规矩（G/H，2026-12-02 从 hooks/gate_check.py 合并进来）
#
# 为什么合并：gate_check.py 曾作为「第二个 PreToolUse hook」挂在臂的
# `.claude/settings.local.json` 里，与插件自带的 ops_gate 同时 fire —— 两条
# hook 各维护一套命令解析，误报/漏报的口子会随两边漂移，而且 agent 看到两个
# 不同名字的门禁不知道以谁为准。规矩本身没变，只是搬进 ops_gate 唯一那条链：
# `_worth_checking` 预筛 → 本模块的检查函数 → 失败关闭。
#
#   G · 测量只能走引擎：绕过 loop.py 直接跑 bench/ab.py / acc_probe.py ⇒ 拦
#   H · 优化类实验前必须有 roofline 分析（direction=baseline 首轮豁免）⇒ 拦
# ======================================================================

# 测量脚本：必须经 engine/loop.py 调用，不许直接跑（裸跑的数字没有五元组）。
MEASURE_SCRIPTS = ("ab.py", "acc_probe.py")
# 引擎入口与它的测量子命令（shim 与迁后的真身都叫 loop.py）。
LOOP_ENTRY_NAMES = ("loop.py",)
LOOP_MEASURE_SUBCOMMANDS = ("run", "probe")
# roofline.json 的 layer 合法枚举（与 engine/selfdev.py::_KNOWN_LAYERS 同义）。
KNOWN_LAYERS = {"implementation", "interface_split", "necessary_work",
                "compute", "memory", "latency", "mixed"}
_UNKNOWN_LAYERS = ("", "unknown", "measured")
# 复合命令分割：`a && b`、`a; b`、`a | b`、换行。逐段判断，避免
# `loop.py run tag && python3 bench/ab.py` 这种「前门合法、后门绕过」漏拦。
_SEGMENT_RE = re.compile(r"(?:&&|\|\||;|\n|\|)")
_CARD_FLAGS = ("-C", "--card")
_PYTHON_RE = re.compile(r"^python(?:[0-9]+(?:\.[0-9]+)*)?$")
# shell 包装器的可执行名；只有它们后面的字符串才当成「内层命令」再解析。
_SHELL_NAMES = ("bash", "sh", "zsh", "dash", "ksh", "fish", "env")


def tokens_of(text):
    """shlex 分词；引号不配对等坏输入退化成空白切分（不能因解析失败放行）。"""
    try:
        return shlex.split(text, posix=True)
    except ValueError:
        return (text or "").split()


_SEPARATOR_TOKENS = {"&&", "||", ";", "|", "\n"}


def _segments(cmd):
    """把命令切成「小段」（每段一个 token 列表）。

    **必须 quote-aware**：`bash -lc 'cd /tmp && python3 bench/ab.py'` 里的 `&&`
    属于内层命令，不能把外层切成两半（否则第二段只剩半截引号，分词失败就漏拦）。
    做法：先用 shlex 分词（引号自然聚成一个 token），再按分隔符 token 切段。
    shlex 解析失败时退化成按正则切字符串。
    """
    text = cmd or ""
    toks = tokens_of(text)
    segs, cur = [], []
    for tok in toks:
        if tok in _SEPARATOR_TOKENS:
            if cur:
                segs.append(cur)
                cur = []
        else:
            cur.append(tok)
    if cur:
        segs.append(cur)
    if not segs and text.strip():
        segs = [[part] for part in _SEGMENT_RE.split(text) if part.strip()]
    return segs


def _is_python_token(tok):
    return bool(_PYTHON_RE.match(os.path.basename(tok or "").lower()))


def _measure_hits_in_segment(toks):
    """这一小段里被 python 直接执行的测量脚本名（递归一层 shell 包装）。"""
    if isinstance(toks, str):
        toks = tokens_of(toks)
    hits = []
    for i, tok in enumerate(toks):
        # shell 包装：整段内层命令是同一个 token（如 `bash -lc '… ab.py …'`）。
        # 必须先于「按 basename 认测量脚本」判断 ——
        # `os.path.basename("python3 bench/ab.py") == "ab.py"` 会被误认成脚本本身。
        # 只对 shell 包装器后面的字符串递归，否则
        # `git commit -m "python3 bench/ab.py"` 这种提交信息会被误拦。
        if (" " in tok or "\t" in tok) and ".py" in tok:
            if any(os.path.basename(t).lower() in _SHELL_NAMES or t in ("-c", "-lc")
                   for t in toks[:i]):
                hits += _measure_hits_in_segment(tok)
            continue
        if os.path.basename(tok) in MEASURE_SCRIPTS:
            # 必须是「python X/ab.py」形态；`cat bench/ab.py` 只是读文件，不拦。
            if any(_is_python_token(t) for t in toks[:i]):
                hits.append(os.path.basename(tok))
    return hits


def _segment_runs_engine(toks):
    """这一段是不是 `loop.py … run|probe …`（引擎自己的测量入口，合法）。"""
    for i, tok in enumerate(toks):
        if os.path.basename(tok) not in LOOP_ENTRY_NAMES:
            continue
        j = i + 1
        while j < len(toks):
            if toks[j] in _CARD_FLAGS:      # -C <卡>：跳过选项和它的值
                j += 2
                continue
            if toks[j] in LOOP_MEASURE_SUBCOMMANDS:
                return True
            j += 1
    return False


def direct_measure_scripts(cmd):
    """命令是否**绕过 loop.py** 直接跑测量脚本；返回命中的脚本名列表。"""
    hits = []
    for seg in _segments(cmd):
        if _segment_runs_engine(seg):
            continue
        hits += _measure_hits_in_segment(seg)
    return hits


# shell 元字符：候选 tag 是卡内 candidate id / variant 名，不会含这些字符。
# run 的 tag 必须在任何管道/重定向/命令分隔符之前；碰到它们即参数列表结束
# （之后的 token 是文件名/管道目标，不是 tag —— attempt-66 就栽在 `2>&1` 上）。
_SHELL_META_CHARS = frozenset("<>|&;")
# 只打印帮助、不会真正执行任何 tag 的选项（argparse 的 -h/--help）。
_HELP_FLAGS = ("--help", "-h")


def _loop_run_tag(cmd):
    """从 `loop.py … run <tag>` 里抠出 tag；不是 run / 只是帮助 / 没 tag 返回 None。

    只取 `run` 后的**第一个非选项 token**，且它必须出现在任何 shell 分隔符
    （`|`/`&&`/`;`…）或重定向（`2>&1`/`>log`/`<in`…）之前：

    - 分隔符/重定向 token 里含 `<>|&;` ⇒ 参数列表在此结束（后面不是 tag）；
    - `--help` / `-h` ⇒ 只打印帮助、不执行任何 tag，整条命令返回 None；
    - `-C/--card <卡>` 先跳过选项和它的值（卡路径不是 tag）。

    attempt-66 实测（ATTEMPT-66-DIAGNOSIS §5.4/§9-1）：`loop.py run --help 2>&1`
    曾被解析成 tag=`2>&1` → `gate.run_target` 误拦，agent 因此不再敢试 `run`。
    """
    toks = tokens_of(cmd)
    for i, tok in enumerate(toks):
        if os.path.basename(tok) not in LOOP_ENTRY_NAMES:
            continue
        j = i + 1
        while j < len(toks):
            cur = toks[j]
            if cur in _CARD_FLAGS:          # -C <卡>：跳过选项和它的值
                j += 2
                continue
            if cur == "run":
                k = j + 1
                tag = None
                while k < len(toks):
                    arg = toks[k]
                    if arg in _CARD_FLAGS:
                        k += 2
                        continue
                    if arg in _HELP_FLAGS:
                        return None         # 帮助请求：不算 run 任何 tag
                    if any(ch in _SHELL_META_CHARS for ch in arg):
                        break               # `2>&1` / `>log` / `| head`：列表结束
                    if tag is None and not arg.startswith("-"):
                        tag = arg
                    k += 1
                return tag
            j += 1
    return None


def _card_flag_value(cmd):
    """命令里的 -C / --card / -C= / --card= 值（原样，未解析相对路径）。"""
    toks = tokens_of(cmd)
    for i, tok in enumerate(toks):
        if tok in _CARD_FLAGS and i + 1 < len(toks):
            return toks[i + 1]
        if tok.startswith("--card="):
            return tok.split("=", 1)[1]
        if tok.startswith("-C="):
            return tok.split("=", 1)[1]
    return None


def _resolve_card(cmd, cwd):
    """命令/当前目录指向的卡目录；找不到返回 None（交给 loop.py 自己报错）。"""
    raw = _card_flag_value(cmd)
    base = pathlib.Path(cwd or os.getcwd())
    if raw:
        p = pathlib.Path(raw)
        return p if p.is_absolute() else (base / p)
    try:
        p = base.resolve()
    except OSError:
        return None
    for q in [p] + list(p.parents):
        if (q / "candidates.yaml").is_file():
            return q
    return None


def _candidate_segment(card, tag):
    """按 `- id: <tag>` / `variant: <tag>` 取候选段文本（无 yaml 依赖，hook 毫秒级）。"""
    p = pathlib.Path(card) / "candidates.yaml"
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    lines = text.splitlines()
    start = None
    for i, ln in enumerate(lines):
        st = ln.strip()
        if st in ("- id: %s" % tag, "variant: %s" % tag,
                  "- id: \"%s\"" % tag, "variant: \"%s\"" % tag) or \
                st.startswith("- id: %s" % tag) or st.startswith("variant: %s" % tag):
            start = i
            break
    if start is None:
        return ""
    seg = [lines[start]]
    for ln in lines[start + 1:]:
        if ln.strip().startswith("- id:"):
            break
        seg.append(ln)
    return "\n".join(seg)


def _has_e2e_flag(cmd):
    """命令是否带 `--e2e`（端到端转正/校验入口；见 `loop.py run --e2e`）。"""
    for tok in tokens_of(cmd):
        if tok == "--e2e" or tok.startswith("--e2e="):
            return True
    return False


def run_target_problems(cmd, cwd):
    """PreToolUse 预检 `loop.py … run <tag>`：**跑之前**拦掉注定被拒/无意义的动作。

    真臂 attempt-41/42 实测：引擎的语言门/champion 守卫生效了，但 agent
    反复构造 `run impl-kpack`/`run impl-wide` → 被拒 9 次、0 记录、20 分钟空转。
    把判定前移到 PreToolUse：直接告诉它「只允许 run impl-hip-native」。

    ★ FIX7（2026-12-06）：**冠军 e2e 转正豁免**。`loop.py next` 给
    `ACCEPTED_NUMERICS_PENDING_E2E` 冠军的唯一合法动作是
    `run <champion> … --e2e '<卡声明的端到端门>'`（rc=0 才转正为 ACCEPTED）。
    它只做端到端精度/交付校验，**不产生新的性能 claim**。原实现把它当普通
    `run <tag>` 拦掉（强制 HIP / 重测冠军），造成「引擎指令被门自己拒」的死锁
    （attempt-66 实测 run_target×2、0 记录）。豁免只给「当前冠军 + 带 --e2e」
    这一种形态；其余判定不变。
    """
    tag = _loop_run_tag(cmd)
    if not tag:
        return []
    card = _resolve_card(cmd, cwd)
    if card is None:
        return []
    # ② 先算 champion：e2e 转正豁免（下面）与重测守卫（②）共用同一判据。
    champion = None
    try:
        champion = json.loads(
            (pathlib.Path(card) / "baselines" / "base.json").read_text(
                encoding="utf-8")).get("base")
    except (OSError, ValueError):
        champion = None
    if champion and str(tag) == str(champion) and _has_e2e_flag(cmd):
        return []
    probs = []
    # ① 卡声明了强制语言（force_language: hip）→ 只允许 hip 载体
    force = None
    try:
        txt = (pathlib.Path(card) / "candidates.yaml").read_text(
            encoding="utf-8", errors="replace")
        m = re.search(r"^\s*force_language:\s*([A-Za-z0-9_\-]+)", txt, re.M)
        if m:
            force = m.group(1).strip().lower()
    except OSError:
        force = None
    declared = _candidate_segment(card, tag).lower()
    lang = "hip" if "language: hip" in declared else ""
    _next_steps = ("\n  现在唯一允许的动作：① `python3 -I kernels/derive_hip_plan.py --card .` "
                   "② `python3 -I kernels/gen_hip_kernel.py --card . --out kernels/gen/moe_ops_gen.cpp` "
                   "③ 填 `kernels/moe_ops.cpp` 的 gemm1 段（BM128/BN128/BK32 双缓冲，见 "
                   "kernels/GEMM1-HIP-PLAN.md）④ `bash kernels/build.sh` "
                   "⑤ `loop.py run impl-hip-gemm1`（或 impl-hip-native，≤1.5x base 才算交付）")
    if force == "hip" and tag != "impl-hip-native" and lang != "hip":
        probs.append(
            "强制 HIP 通道未完成：`run %s` 会被语言门拒（卡声明 force_language=hip）。"
            "本轮只允许 HIP 实现。" % tag + _next_steps)
    # ①.5 有已登记的分段 HIP 候选 → 优先 run 它，别整层重写 impl-hip-native
    if force == "hip" and tag == "impl-hip-native":
        try:
            _t = (pathlib.Path(card) / "candidates.yaml").read_text(
                encoding="utf-8", errors="replace")
            if ("- id: impl-hip-gemm1" in _t or "- id: impl-hip-gemm2" in _t) \
                    and "status: pending" in _t:
                probs.append(
                    "卡里已登记分段候选 impl-hip-gemm1（gemm1 HIP，按 "
                    "kernels/GEMM1-HIP-PLAN.md）。**不要整层重写 impl-hip-native**"
                    "（真臂 attempt-46 整层 dense-8× 实测 7.1× 慢）。" + _next_steps)
        except OSError:
            pass
    # ② champion 重测（换弱 base 也不行）—— 冠军 e2e 转正已在上面豁免
    if champion and str(tag) == str(champion) and "purpose: calibration" not in declared:
        probs.append(
            "重测 champion `%s` 不产生新结论（换弱 base 也不行）。" % champion
            + _next_steps)
    return probs


def _candidate_direction(card, tag):
    """读 candidates.yaml，返回该 tag 的 direction（找不到返回 None）。

    不依赖 PyYAML：按 `- id: <tag>` 分段，只取该段里的 direction 行。
    hook 是毫秒级路径，不能在这里 import 重型依赖。
    """
    p = pathlib.Path(card) / "candidates.yaml"
    if not p.is_file():
        return None
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    blocks = re.split(r"^\s*-\s+id:\s*", text, flags=re.M)
    for block in blocks[1:]:
        lines = block.splitlines()
        first = lines[0].strip().strip("\"'") if lines else ""
        if first != tag:
            continue
        m = re.search(r"^\s*direction:\s*(\S+)", block, re.M)
        return m.group(1).strip("\"'").rstrip(",") if m else None
    return None


def roofline_state(card):
    """返回 (roofline.json 是否存在, layer, 阻塞原因)。原因空 = 分析已归类。"""
    p = pathlib.Path(card) / "roofline.json"
    if not p.is_file():
        return False, None, "roofline.json 不存在"
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (ValueError, OSError) as e:
        return True, None, "roofline.json 读不出来（%s）" % type(e).__name__
    if not isinstance(data, dict):
        return True, None, "roofline.json 不是 JSON 对象"
    layer = str(data.get("layer") or "").strip()
    if layer in _UNKNOWN_LAYERS:
        return True, layer or None, "roofline.json 的 layer=%r（未知/未归类）" % (layer or None)
    if layer not in KNOWN_LAYERS:
        return True, layer, "roofline.json 的 layer=%r 不在已知枚举里" % layer
    return True, layer, ""


def _manifest_age_days(man):
    """manifest 记录距今多少天；读不出时间就当无限旧（不阻塞无关动作）。"""
    import datetime as _dt
    raw = (man.get("recorded_at") or "") if isinstance(man, dict) else ""
    for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            then = _dt.datetime.strptime(raw[:len(raw)], fmt)
        except (ValueError, TypeError):
            continue
        now = _dt.datetime.now(then.tzinfo) if then.tzinfo else _dt.datetime.now()
        return max(0, (now - then).days)
    return 10 ** 6


def card_op(card):
    """卡片目录名 → 契约里的算子名。`op-sparse-mla` → `sparse-mla`。"""
    name = pathlib.Path(card).name
    return name[3:] if name.startswith("op-") else name


class Checks:
    """一棵仓库树上的全部检查。root 是构造参数，只为测试能指向临时目录。"""

    def __init__(self, root):
        self.root = pathlib.Path(root).resolve()
        self.skills = self.root / "Plugins" / "ops" / "skills"
        self.runs = self.root / "runs" / "auto-iteration"
        self.scripts = self.root / "scripts"

    # ------------------------------------------------------------ 基础设施
    def _mod(self, name):
        s = str(self.scripts)
        if s not in sys.path:
            sys.path.insert(0, s)
        return __import__(name)

    def cards(self):
        return sorted(p.parent for p in self.skills.glob("*/contract.yaml"))

    def manifests(self):
        return sorted(self.runs.glob("*/*/manifest.json"))

    def _read_manifest(self, p):
        return json.loads(pathlib.Path(p).read_text(encoding="utf-8"))

    def _rel(self, p):
        try:
            return str(pathlib.Path(p).relative_to(self.root))
        except ValueError:
            return str(p)

    def newest_manifest(self, card):
        """按 manifest 自己的 `op` 字段认领，只认最新的一份（老 manifest 必然过期）。"""
        op, best = card_op(card), None
        for p in self.manifests():
            try:
                man = self._read_manifest(p)
            except Exception:  # noqa: BLE001 — 坏 manifest 跳过，按「没有」处理
                continue
            if isinstance(man, dict) and str(man.get("op") or "") == op:
                if best is None or p.stat().st_mtime > best.stat().st_mtime:
                    best = p
        return best

    @staticmethod
    def _under(p, root):
        try:
            pathlib.Path(os.path.realpath(p)).relative_to(os.path.realpath(root))
            return True
        except ValueError:
            return False

    def _target(self, payload):
        ti = payload.get("tool_input") or {}
        raw = ti.get("file_path") or ti.get("notebook_path") or ""
        if not raw:
            return ""
        p = pathlib.Path(raw)
        if not p.is_absolute():
            p = pathlib.Path(payload.get("cwd") or self.root) / p
        return os.path.realpath(p)

    # ---------------------------------------------------------------- 检查
    def check_contracts(self, card_list):
        ov, probs = self._mod("opverify"), []
        for card in card_list:
            c = ov.parse_yaml((card / "contract.yaml").read_text(encoding="utf-8"))
            for p in ov.check_contract(c, base_dir=str(card)):
                probs.append(("A", "[%s] 契约：%s" % (card.name, p)))
        return probs

    def check_identity(self, card_list):
        """身份闸：只核验**本次动作相关**的卡，且陈旧 manifest 不阻塞无关动作。

        为什么要这条：manifest 记的是某次 run 的产物指纹，它随机器/缓存目录变动而失效
        （换一台机器，`~/.tilelang/cache/...` 必然不存在）。让一条 2026-10 的记录永久挡住
        所有 `git commit`，就把「身份闸」变成了「仓库锁」——这正是要避免的重约束。

        规则：只核验 card_list 里的卡；每张卡只看最新一份 manifest；**记录早于
        STALE_DAYS 天**的只报为提示（进 note，不拦），因为它的结论已经过期，
        该做的是重新量而不是继续引用。`OPS_GATE_STRICT=1` 可恢复全量拦截。
        """
        om, probs, seen, notes = self._mod("opmanifest"), [], [], []
        strict = os.environ.get("OPS_GATE_STRICT") == "1"
        for m in self.manifests():          # 坏 manifest 不能静默消失（fail-open）
            try:
                man = self._read_manifest(m)
            except Exception as e:
                probs.append(("B", "%s 读不出来（%s: %s）—— 身份无法核验"
                              % (self._rel(m), type(e).__name__, e)))
                continue
            if not isinstance(man, dict):
                probs.append(("B", "%s 不是 JSON 对象 —— 身份无法核验" % self._rel(m)))
        for card in card_list:
            m = self.newest_manifest(card)
            if m is None:
                continue
            man = self._read_manifest(m)
            stale = _manifest_age_days(man) > STALE_DAYS
            roles, keys = om.contract_requirements(str(card / "contract.yaml"))
            for p in om.validate_manifest(man, roles, keys):
                if stale and not strict:
                    notes.append("[%s] 陈旧 manifest（%s 天前）不再拦截：%s"
                                 % (card.name, _manifest_age_days(man), p))
                    continue
                probs.append(("B", "[%s] 身份（%s）：%s" % (card.name, self._rel(m), p)))
            seen.append(self._rel(m))
        return probs, seen, notes

    def check_budget(self, card_list):
        probs = []
        # auto-iteration 在 `Plugins/ops/skills/auto-iteration/`（搬过两次，
        # 这条注释原本写反了）。`self.skills` 已是 `Plugins/ops/skills`，
        # 所以直接拼子目录，不能再 `.parent`。
        loop = self.skills / "auto-iteration" / "loop.py"
        for card in card_list:
            if not (card / "candidates.yaml").exists():
                continue
            cp = subprocess.run([sys.executable, "-I", str(loop), "-C", str(card), "queue"],
                                capture_output=True, text=True, timeout=120)
            if cp.returncode != 0:
                probs.append(("C", "[%s] 方向预算：loop.py queue 退出码 %d\n%s"
                              % (card.name, cp.returncode, (cp.stdout + cp.stderr).strip())))
        return probs

    def check_result_shape(self):
        """节点交付件 runs/auto-iteration/<run>/<node>/result.json 至少能回溯 node/op/fingerprint。"""
        probs = []
        for rj in sorted(self.runs.glob("*/*/result.json")):
            rel = self._rel(rj)
            try:
                d = json.loads(rj.read_text(encoding="utf-8"))
            except Exception as e:
                probs.append(("D", "%s 读不出来（%s: %s）" % (rel, type(e).__name__, e)))
                continue
            if not isinstance(d, dict):
                probs.append(("D", "%s 不是 JSON 对象" % rel))
                continue
            miss = [k for k in RESULT_REQUIRED if k not in d]
            if miss:
                probs.append(("D", "%s 缺字段 %s（交付件必须能回溯）" % (rel, ", ".join(miss))))
        return probs

    def declared_paths(self, role=None):
        """所有 manifest 里声明过的产物路径（按 role 过滤）。"""
        out = set()
        for m in self.manifests():
            for a in self._read_manifest(m).get("artifacts") or []:
                if isinstance(a, dict) and a.get("path") and role in (None, a.get("role")):
                    out.add(os.path.realpath(a["path"]))
        return out

    # ------------------------------------------------- F verified 资产的提案门
    @staticmethod
    def is_verified_doc(p):
        p = pathlib.Path(p)
        return p.suffix.lower() == ".md" and (
            p.name == "SKILL.md" or any(part == "references" for part in p.parts))

    @staticmethod
    def verified_marks(text):
        return [s for s in (line.strip() for line in (text or "").splitlines())
                if s and (VERIFIED_STATUS_RE.search(s) or VERIFIED_WORD_RE.search(s))]

    def verified_delta(self, payload, current):
        """这次写新增/改写了哪些 verified 标记；返回 (added, None) 或 (None, 原因)。"""
        ti = payload.get("tool_input") or {}
        tool = payload.get("tool_name") or ""

        def delta(old_text, new_text):
            return list((collections.Counter(self.verified_marks(new_text))
                         - collections.Counter(self.verified_marks(old_text))).elements())

        if tool == "Write":
            new = ti.get("content")
            return (delta(current, new), None) if isinstance(new, str) else (None, "缺 content")
        if tool == "Edit":
            if not isinstance(ti.get("new_string"), str) or not isinstance(ti.get("old_string"), str):
                return None, "缺 old_string/new_string"
            return delta(ti["old_string"], ti["new_string"]), None
        if tool == "MultiEdit":
            edits = ti.get("edits")
            if not isinstance(edits, list) or not edits:
                return None, "缺 edits"
            added = []
            for e in edits:
                if not isinstance(e, dict) or not isinstance(e.get("new_string"), str) \
                        or not isinstance(e.get("old_string"), str):
                    return None, "edits 里有条目缺 old_string/new_string"
                added += delta(e["old_string"], e["new_string"])
            return added, None
        return None, "工具 %s 的写入内容读不出来" % (tool or "?")

    def check_proposal(self, proposal, target):
        """同目录提案是否成立。返回问题清单，空 = 提案齐了。"""
        if not proposal.exists():
            return ["缺提案文件"]
        try:
            data = json.loads(proposal.read_text(encoding="utf-8"))
        except Exception as e:
            return ["提案读不出来（%s: %s）" % (type(e).__name__, e)]
        if not isinstance(data, dict):
            return ["提案不是 JSON 对象"]
        probs = ["缺 %s" % k for k in PROPOSAL_KEYS if k not in data]
        if data.get("target") != target.name:
            probs.append("target=%r 与目标文件名 %r 不符" % (data.get("target"), target.name))
        ev = data.get("evidence")
        if not isinstance(ev, list) or not ev or not all(
                isinstance(x, str) and x.strip() for x in ev):
            probs.append("evidence 必须是非空字符串数组（可回溯的路径或命令）")
        if not str(data.get("approved_by") or "").strip():
            probs.append("approved_by 为空（谁批的）")
        return probs

    def check_verified_write(self, payload):
        """新增/改写 verified 标记 ⇒ 必须带提案；普通编辑一律放行。"""
        target = pathlib.Path(self._target(payload))
        if not self.is_verified_doc(target) or not self._under(target, self.root):
            return []
        try:
            current = target.read_text(encoding="utf-8", errors="replace") if target.exists() else ""
        except Exception:
            current = ""
        added, why = self.verified_delta(payload, current)
        if added is None:
            return [("F", "%s 的写入内容读不出来（%s）—— 无法判定是否新增 verified，失败关闭"
                     % (self._rel(target), why))]
        if not added:
            return []
        proposal = target.with_name(target.name + ".proposal.json")
        probs = self.check_proposal(proposal, target)
        if not probs:
            return []
        sample = "；".join(added[:3]) + ("…" if len(added) > 3 else "")
        return [("F", "写 verified 需要提案：%s\n"
                      "    目标 %s 这次新增/改写了 %d 个 verified 标记（%s）\n"
                      "    %s\n"
                      "    提案格式：{\"target\": \"%s\", \"evidence\": [\"<可回溯路径或命令>\"], "
                      "\"approved_by\": \"<人名或标记>\"}"
                 % (self._rel(proposal), self._rel(target), len(added), sample,
                    "\n    ".join(probs), target.name))]

    # ------------------------------------------------- 流程规矩 G：测量入口
    def check_direct_measure(self, command):
        """绕过 loop.py 直接跑测量脚本 ⇒ G。返回问题清单，空 = 没绕过。"""
        probs = []
        for name in direct_measure_scripts(command):
            probs.append(("G", "禁止直接调用测量脚本 %s：测量、判定、记账必须由引擎"
                          "完成，裸跑出来的数字没有五元组、不可 claim" % name))
        return probs

    # ------------------------------------------- 流程规矩 H：优化前的 roofline
    def check_roofline(self, command, cwd=None):
        """优化类实验前必须有已归类的 roofline.json；baseline 首轮豁免。

        返回 (问题清单, 提示清单)：问题非空 ⇒ 拦；提示只说明 hull 已通过。
        `direction=baseline` / 未知 tag / 找不到卡 一律放行 —— hook 不越权，
        让 loop.py 自己报它更具体的错。
        """
        tag = _loop_run_tag(command)
        if not tag:
            return [], []
        card = _resolve_card(command, cwd)
        if card is None or not (pathlib.Path(card) / "candidates.yaml").is_file():
            return [], []
        direction = _candidate_direction(card, tag)
        if direction is None or direction.strip("\"'").lower() in ("baseline", "base"):
            return [], []      # 首轮基线：还没有实测数，roofline 算不出来
        exists, layer, why = roofline_state(card)
        if not exists or why:
            return [("H", "候选 %r 的 direction=%r（不是 baseline），但 %s"
                     % (tag, direction, why))], []
        return [], ["roofline layer=%r 已归类" % layer]
