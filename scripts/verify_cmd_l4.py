#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""L4（业务）验证：**真跑** `plan_next` 给出的 cmd，检查产物，输出判定矩阵。

## 这是哪一层，不是哪一层

`tests/test_nextstep_12.py` 里只做 L1/L2/L3：

  L1 静态  —— cmd 能解析、首 token 是解释器、脚本存在
  L2 启动  —— `cmd --help` rc==0（**只证明能启动**）
  L3 参数  —— 真跑但用不存在的卡，看是否 `unrecognized arguments`

**L4 是「真跑出产物」**，慢、有副作用（写账本/写知识/可能上 GPU），所以不放进
单元测试。本脚本就是 L4 的机械部分：每个 `task_type` 真跑一次它的 cmd，
检查 ① 退出码 ② 预期产物文件是否真的出现/更新。

工作流级（真 Claude 会不会走完整条链）**不在本脚本职责内** —— 那是 L3 真会话
测试（`tests/test_perf_l3_real_claude.py`，`OPS_L3=1` 才跑）。

## 为什么要在沙箱仓库里跑

`plan_next(card)` 会把**卡路径**烘进 cmd。直接对真卡跑 = 往真账本写记录、
往真卡写 knowledge、`op_bootstrap` 还会往仓库 registry 注册 —— 都会污染。

所以本脚本：

  1. 在 `<repo>/.artifacts/l4_verify/<stamp>/repo/` 复制一份**最小可跑仓库**
     （scripts / engine / instrument / op-atlas / op-roofline / data/ops）；
  2. 把 `--card` 指定的卡**拷进**沙箱的 `Plugins/ops/skills/<卡名>/`；
  3. 从沙箱引擎加载 `nextstep`，这样它生成的 cmd 全部指向沙箱内部；
  4. 每个 task_type 都用**卡的一份新副本**（互不污染），按 recipe 改成
     「该类上游就绪、下游缺失」的状态，先断言 `plan_next` 真的判成该类，
     再真跑它的 cmd。

`.artifacts/` 不在 git 里，跑完默认删除沙箱（`--keep` 保留以便排查）。
**不碰真卡、不碰真账本、不提交 git。**

## 用法

    python3 -I scripts/verify_cmd_l4.py --card Plugins/ops/skills/op-moe-layer-l1
    python3 -I scripts/verify_cmd_l4.py --card <卡> --task-type ablate
    python3 -I scripts/verify_cmd_l4.py --card <卡> --all --json
    python3 -I scripts/verify_cmd_l4.py --card <卡> --all --allow-gpu   # 真跑 GPU 类

## 判定（每行）

    PASS            真跑完，预期产物真的出现/更新（或输出型命令给出结构化结论）
    FAIL            参数错 / 崩溃 / 超时 / rc 非零且不是业务门拒绝
    BLOCKED         业务门拒绝（rc 非零 + 业务原因）：**L4 未达成**，如实报原因
    SKIPPED-GPU     cmd 真要上 GPU，没给 --allow-gpu（防污染/防慢）
    SKIPPED-NOCMD   cmd 不是 shell 命令（implement 按设计是模型动作）
    SKIPPED-PROS    cmd 是散文（fix 已知缺陷）
    NOT-REACHED     recipe 没能让 plan 判成该类（矩阵缺行，说明覆盖不足）

`PASS` 必须同时满足「rc 符合」+「产物命中」。所以它证明的是
**这条 cmd 在这张卡的这个状态下真能产出声明的下游产物**，
不证明「agent 会走整条链」（工作流级）。
"""
import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# 顶层 import 失败时给出可执行的提示，而不是 traceback 满天飞。
try:
    import yaml
except ImportError:                                        # pragma: no cover
    yaml = None

REPO = Path(__file__).resolve().parents[1]

#: 复制进沙箱的子树（只挑跑 cmd 真正需要的；不复制 `.artifacts` / 真卡账本）。
_SANDBOX_INCLUDE = (
    "scripts",
    "Plugins/ops/engine",
    "Plugins/ops/instrument",
    "Plugins/ops/op-atlas",
    "Plugins/ops/skills/op-roofline",
    # bound-to-class.yaml / surfaces 在 auto-iteration 下：缺了它，preflight 的
    # 瓶颈归因门会报「bound 没有映射」，plan 就判成 fix —— 整个矩阵会跑偏。
    "Plugins/ops/skills/auto-iteration",
    "data/ops",
)
_SANDBOX_FILES = ("Plugins/ops/SKILL.md",)
_IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "runs", "*.so", "*.ISA",
                                 ".artifacts", "perf", "evals")

#: L4 建卡用的新 id（**故意不复用既有卡名**：op_bootstrap 拒绝覆盖既有卡）。
#: 注意：`op_bootstrap` 会给 id **加 `op-` 前缀**再建目录（`op-<id>`），
#: 所以这里写不带前缀的 id，落盘目录是 `op-l4-verify-tmp`（实测过）。
L4_CARD_ID = "l4-verify-tmp"
L4_CARD_DIR = "op-" + L4_CARD_ID

#: 会真跑 GPU 的 task_type（默认跳过；它们的结果受机器状态影响，不该进快检）。
GPU_TYPES = {"ab_test", "paired", "deliver"}

#: argparse 参数错误特征（= L3 红，自然也是 L4 红）。
ARGPARSE_MARKERS = (
    "unrecognized arguments", "invalid choice",
    "the following arguments are required", "no such option",
    "unrecognized option", "expected one argument", "error: argument",
)

#: 业务门拒绝特征（中文输出用 `_has_cjk` 直接判）。
BUSINESS_MARKERS = (
    "no such file", "not found", "no_champion", "no_methods", "no record",
    "no_record", "no changes", "missing", "cannot find", "no card",
    "不在", "缺", "拒绝", "没有", "不存在", "无法", "失败",
)


# ---------------------------------------------------------------- 小工具

def _has_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in (text or ""))


def _business_reason(text: str) -> str:
    """从输出里摘一句「业务门为什么拒绝」，给矩阵的 reason 列。"""
    for line in (text or "").splitlines():
        s = line.strip()
        if not s:
            continue
        low = s.lower()
        if _has_cjk(s) or any(m in low for m in BUSINESS_MARKERS):
            return s[:160]
    return ""


def _snapshot(card: Path) -> dict:
    """卡内文件 → (mtime_ns, size)。用来判「产物真的出现/更新了」。"""
    snap = {}
    for p in card.rglob("*"):
        if not p.is_file():
            continue
        try:
            st = p.stat()
        except OSError:
            continue
        snap[str(p.relative_to(card))] = (st.st_mtime_ns, st.st_size)
    return snap


def _changed(card: Path, before: dict) -> list:
    after = _snapshot(card)
    out = []
    for rel, meta in after.items():
        if rel not in before:
            out.append((rel, "new"))
        elif meta != before[rel]:
            out.append((rel, "modified"))
    return sorted(out)


def _match_artifacts(card: Path, patterns, changed) -> list:
    """changed 里命中 downstream/expect glob 的文件（返回 (rel, why)）。"""
    hit = []
    for pattern in patterns:
        # downstream 里可能写成 `runs/loop/*.jsonl#claim`（伪后缀），去掉它
        pat = str(pattern).split("#")[0]
        if "/" in pat:
            pat = pat.split("/", 1)[1]        # 去掉 `<卡名>/` 前缀
        for rel, why in changed:
            if Path(rel).match(pat) or fnmatch(rel, pat):
                hit.append((rel, why))
    # 去重，保持稳定
    seen, out = set(), []
    for rel, why in hit:
        if rel not in seen:
            seen.add(rel)
            out.append((rel, why))
    return out


def fnmatch(path: str, pattern: str) -> bool:
    """支持 `**` 的 fnmatch（Path.match 对多级 glob 行为不一致）。"""
    import fnmatch as _f
    if "**" in pattern:
        head, _, tail = pattern.partition("**/")
        return path.startswith(head) and _f.fnmatch(Path(path).name, tail)
    return _f.fnmatch(path, pattern)


# ---------------------------------------------------------------- 沙箱仓库

class Sandbox:
    """最小可跑仓库副本 + 卡副本。所有 cmd 都在里面跑。"""

    def __init__(self, base: Path):
        self.base = base
        # **进程级**设置：`plan_next` 的 preflight 会**在进程内**调 loop.py 读账本。
        # 不设这个，loop 会去 `.artifacts/<arm>/<card>_<run>/runs/loop` 找记录
        # （cwd 是沙箱根时 run=local），而卡里明明有账本 → 预检误报「缺 bottleneck」
        # → plan 判成 fix 而不是目标类。子进程也继承这份 env，口径一致。
        os.environ["OPS_ARTIFACTS_LEGACY"] = "1"
        self.root = base / "repo"
        self.root.mkdir(parents=True, exist_ok=True)
        for rel in _SANDBOX_INCLUDE:
            src = REPO / rel
            if not src.exists():
                continue
            dst = self.root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src, dst, ignore=_IGNORE)
        for rel in _SANDBOX_FILES:
            src = REPO / rel
            if src.exists():
                dst = self.root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        self._ns = None

    # -- 引擎 ---------------------------------------------------------
    def engine(self):
        """按路径加载**沙箱里**的 nextstep（它生成的 cmd 才会指向沙箱）。"""
        if self._ns is not None:
            return self._ns
        path = self.root / "Plugins/ops/engine/nextstep.py"
        spec = importlib.util.spec_from_file_location("_l4_nextstep", str(path))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_l4_nextstep"] = mod
        spec.loader.exec_module(mod)
        self._ns = mod
        return mod

    # -- 卡 -----------------------------------------------------------
    def new_card(self, src_card: Path, tag: str) -> Path:
        """复制一份卡到沙箱 skills 下（每类一份，互不污染）。"""
        name = "%s" % src_card.name
        card = self.root / "Plugins/ops/skills" / name
        if card.exists():
            shutil.rmtree(card)
        shutil.copytree(src_card, card, ignore=shutil.ignore_patterns("__pycache__"))
        return card

    # -- 跑 -----------------------------------------------------------
    def run(self, cmd: str, timeout: int = 240, env_extra=None):
        import shlex
        env = dict(os.environ)
        # 账本写回卡内 runs/loop：与 read_records / 断言口径一致
        env["OPS_ARTIFACTS_LEGACY"] = "1"
        env.pop("OPS_ARM", None)
        env.pop("OPS_RUN_ID", None)
        if env_extra:
            env.update(env_extra)
        t0 = time.time()
        try:
            proc = subprocess.run(shlex.split(cmd), cwd=str(self.root),
                                  capture_output=True, text=True, timeout=timeout,
                                  env=env)
            return {"rc": proc.returncode, "stdout": proc.stdout,
                    "stderr": proc.stderr, "sec": round(time.time() - t0, 2)}
        except subprocess.TimeoutExpired as e:
            return {"rc": "TIMEOUT", "stdout": (e.stdout or "") if isinstance(e.stdout, str) else "",
                    "stderr": "超时 %ss" % timeout,
                    "sec": round(time.time() - t0, 2)}
        except OSError as e:
            return {"rc": "OSERROR", "stdout": "", "stderr": str(e),
                    "sec": round(time.time() - t0, 2)}


# ---------------------------------------------------------------- 各类 recipe
# recipe(card) → 把卡改成「该类上游就绪、下游缺失」；返回 None。
# 每个 recipe 都只做文件级改动（不跑命令），可重复执行。

def _cands(card: Path):
    return yaml.safe_load((card / "candidates.yaml").read_text(encoding="utf-8"))


def _save_cands(card: Path, doc):
    (card / "candidates.yaml").write_text(
        yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")


def _drop_records(card: Path, tags):
    for f in sorted((card / "runs/loop").glob("*.jsonl")):
        keep = [ln for ln in f.read_text(encoding="utf-8").splitlines()
                if ln.strip() and not any(('"tag": "%s"' % t) in ln or
                                          ('"tag":"%s"' % t) in ln for t in tags)]
        f.write_text("\n".join(keep) + ("\n" if keep else ""), encoding="utf-8")


def _add_ablate(card: Path, champion: str):
    d = card / "runs/ablate"
    d.mkdir(parents=True, exist_ok=True)
    (d / "20260101.jsonl").write_text(
        json.dumps({"champion": champion, "ts": "2026-01-01T00:00:00"}) + "\n",
        encoding="utf-8")


def _drop_route_eval(card: Path):
    """去掉路线分流门的触发数（achieved/achievable/gap），让冠军链往前走。

    **这是夹具构造，不是改判据**：路线分流门本身有单测
    （`tests/test_nextstep_12.py::test_route_eval_*`），这里只是为了让 ablate/isa
    这些**排在它后面**的分支可达。
    """
    p = card / "roofline.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    for k in ("achieved_tf", "achievable_tf", "gap"):
        d.pop(k, None)
    p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")


def _drop_base_json(card: Path):
    for f in (card / "runs/loop").glob("base.json"):
        f.unlink()


def _write_bench_std(card: Path, tag: str):
    """给 promote 补五元组（caliber/code/env/window/denominator）。

    真实 ledger 里的记录缺这五项时 promote 会拒绝（业务门，正确行为）。
    本 recipe 写一份**夹具用** bench_std.json 让「晋升」这一步可达；
    矩阵里的 PASS 因此只说明「cmd 的机械链路通」，不说明真账本可信。
    """
    p = card / "results" / "bench_std.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({
        "caliber": {"sha256": "fixture-caliber-sha"},
        "code": {"impl_sha256": "fixture-" + tag},
        "env": {"sclk_mhz": 1200},
        "window": {"contention": "clean"},
        "denominator": {"variant": tag},
        "detail": {"card": card.name, "generated_by": "verify_cmd_l4 fixture"},
        "shapes": [],
    }, ensure_ascii=False), encoding="utf-8")


def r_card(card: Path):
    """造「题面在、卡骨架缺」的状态。**必须换一个 atlas 里没有的 id** ——
    `op_bootstrap` 明确拒绝覆盖既有卡（实测：id 撞了直接 rc=1「已存在」）。"""
    for name in ("candidates.yaml", "_common.py", "bench", "roofline.json",
                 "roofline_inputs.json", "shapes.yaml"):
        t = card / name
        if t.is_dir():
            shutil.rmtree(t)
        elif t.exists():
            t.unlink()
    # op_bootstrap 会写到 `Plugins/ops/skills/op-<definition.id>` + atlas 卡。
    # id 用固定值（atlas 里没有），产物断言按这个 glob 找，而不是找 `card`。
    _cid = L4_CARD_ID
    (card / "definition.json").write_text(json.dumps({
        "id": _cid, "family": "gemm",
        "axes": {"M": {"type": "const", "value": 4096},
                 "N": {"type": "const", "value": 4096},
                 "K": {"type": "const", "value": 4096}},
        "inputs": {"a": {"dtype": "bf16", "shape": ["M", "K"]},
                   "b": {"dtype": "bf16", "shape": ["K", "N"]}},
        "outputs": {"c": {"dtype": "bf16", "shape": ["M", "N"]}},
        "math": "C = A @ B",
        "tolerance": {"rtol": 0.01, "atol": 0.01},
    }, ensure_ascii=False), encoding="utf-8")
    (card / "workload.jsonl").write_text(
        json.dumps({"uuid": "pub-4096",
                    "axes": {"M": 4096, "N": 4096, "K": 4096}}) + "\n",
        encoding="utf-8")


def r_analyze(card: Path):
    (card / "roofline.json").unlink(missing_ok=True)


def r_direction(card: Path):
    doc = _cands(card)
    doc["candidates"], doc["refuted"] = [], []
    doc.pop("methods", None)
    _save_cands(card, doc)
    shutil.rmtree(card / "runs", ignore_errors=True)
    shutil.rmtree(card / "knowledge", ignore_errors=True)


def r_implement(card: Path):
    doc = _cands(card)
    doc["candidates"] = [{"id": "c-new", "direction": "baseline",
                          "status": "pending", "priority": 1,
                          "variant": "variant-不存在"}]
    _save_cands(card, doc)


def r_ab_test(card: Path):
    shutil.rmtree(card / "runs/loop", ignore_errors=True)


def r_ablate(card: Path):
    _drop_records(card, ["impl-b", "impl-c"])
    _drop_route_eval(card)
    doc = _cands(card)
    doc["methods"] = [{"id": "m-tile", "desc": "tile 扫描"},
                      {"id": "m-bk", "desc": "BK=32"}]
    _save_cands(card, doc)
    shutil.rmtree(card / "runs/ablate", ignore_errors=True)


def r_isa(card: Path, so: str, sym: str):
    _drop_records(card, ["impl-b", "impl-c"])
    _drop_route_eval(card)
    _add_ablate(card, "impl-d")
    doc = _cands(card)
    doc["candidates"].append({
        "id": "impl-d", "direction": "baseline", "status": "pending",
        "priority": 1, "variant": "impl-d", "isa_expect": ["ds_read"],
        "isa_target": so, "isa_kernel": sym})
    _save_cands(card, doc)


def r_paired(card: Path):
    _drop_records(card, ["impl-b", "impl-c"])
    _drop_route_eval(card)
    _add_ablate(card, "impl-d")
    for f in sorted((card / "runs/loop").glob("*.jsonl")):
        out = []
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("tag") == "impl-d":
                rec["significant"] = False
            out.append(json.dumps(rec, ensure_ascii=False))
        f.write_text("\n".join(out) + "\n", encoding="utf-8")


def r_claim(card: Path):
    _drop_records(card, ["impl-b", "impl-c"])
    _drop_route_eval(card)
    _add_ablate(card, "impl-d")
    for f in sorted((card / "runs/loop").glob("*.jsonl")):
        out = []
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("tag") == "impl-d":
                rec.pop("acc", None)
                rec["acc_ok"] = False
                rec["evidence_kind"] = "self-consistent"
            out.append(json.dumps(rec, ensure_ascii=False))
        f.write_text("\n".join(out) + "\n", encoding="utf-8")


def _append_fixture_record(card: Path, tag: str):
    """追加一条**夹具**记录，让 promote 的五道验证都能过。

    为什么要这条：真账本里 impl-d 最新一条是 `ACCEPTED_VS_TASK_BASELINE` 且
    `base_is_best=False`（base=impl-a 不是该 shape 当前最强），`promote` 合理地
    拒绝晋升。那是**业务正确行为**，不是缺陷 —— 但 L4 要验的是「promote 这条
    cmd 的机械链路通不通」，所以需要一条能过关的记录。

    这条记录是**夹具**：矩阵里的 PASS 只说明「cmd 能真跑通并写出 base.json」，
    不说明真账本可信（真账本的 promote 由业务门把守，那是另一件事）。
    """
    five = {"caliber": {"sha256": "fixture-caliber"},
            "code": {"impl_sha256": "fixture-" + tag},
            "env": {"sclk_mhz": 1200},
            "window": {"contention": "clean"},
            "denominator": {"variant": tag}}
    rec = {"ts": "2099-01-01T00:00:00", "tag": tag,
           "measure_mode": "event_isolated",
           "decision": "ACCEPTED_BITEXACT",
           "cand_ms": 0.10, "base_ms": 0.20, "mad": 0.0005,
           "significant": True, "acc_ok": True, "claim": "PASS",
           "base_is_best": True, "evidence_kind": "independent_reference",
           "shape": "pub-2048"}
    rec.update(five)
    d = card / "runs/loop"
    d.mkdir(parents=True, exist_ok=True)
    with (d / "20990101.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def r_promote(card: Path):
    _drop_records(card, ["impl-b", "impl-c"])
    _drop_route_eval(card)
    _add_ablate(card, "impl-d")
    _drop_base_json(card)
    _write_bench_std(card, "impl-d")
    _append_fixture_record(card, "impl-d")


def r_deliver(card: Path):
    r_promote(card)
    # 让「已晋升」成立：写 base.json（promote 的 L4 已单独验）
    (card / "runs/loop").mkdir(parents=True, exist_ok=True)
    (card / "runs/loop/base.json").write_text(json.dumps({
        "base": "impl-d", "ms": 0.1772, "source_tag": "impl-d",
        "promoted_at": "2026-01-01T00:00:00", "prev": "lightop-1000-128"},
        ensure_ascii=False), encoding="utf-8")
    for p in (card / "results").glob("*") if (card / "results").exists() else []:
        if p.is_file():
            p.unlink()
    (card / "report.md").unlink(missing_ok=True)


def r_sediment(card: Path):
    """到 sediment 要求：冠军 + 归因 + claim PASS + 已晋升 + 交付物齐。"""
    r_promote(card)
    (card / "runs/loop").mkdir(parents=True, exist_ok=True)
    (card / "runs/loop/base.json").write_text(json.dumps({
        "base": "impl-d", "ms": 0.1772, "source_tag": "impl-d",
        "promoted_at": "2026-01-01T00:00:00", "prev": "lightop-1000-128"},
        ensure_ascii=False), encoding="utf-8")
    # 交付物齐（deliver 的 L4 是 GPU 型，这里只造它的**产物**，不跑它）
    res = card / "results" / "bench_std.json"
    res.parent.mkdir(parents=True, exist_ok=True)
    res.write_text(json.dumps({"detail": {"card": card.name,
                                          "generated_by": "verify_cmd_l4 fixture"},
                               "shapes": []}, ensure_ascii=False), encoding="utf-8")
    (card / "report.md").write_text("# fixture report\n", encoding="utf-8")
    # 只删知识 → 才轮到 sediment
    shutil.rmtree(card / "knowledge", ignore_errors=True)


def r_stop(card: Path):
    shutil.rmtree(card / "runs", ignore_errors=True)
    shutil.rmtree(card / "knowledge", ignore_errors=True)
    doc = _cands(card)
    doc["candidates"] = [{
        "id": "c-splitk", "direction": "baseline", "status": "pending",
        "priority": 1, "variant": "impl-d",
        "hypothesis": "split-k streamk 分解 K 轴"}]
    doc["refuted"] = []
    doc.pop("methods", None)
    _save_cands(card, doc)


def r_fix(card: Path):
    shutil.rmtree(card / "runs", ignore_errors=True)
    doc = _cands(card)
    doc["candidates"] = [{
        "id": "c-fix", "direction": "nosuch-direction", "status": "pending",
        "priority": 1, "variant": "impl-d"}]
    _save_cands(card, doc)


#: task_type → (recipe, 预期产物 glob, 允许的 rc 集合)
#: 预期产物 = 相对卡目录的 glob（`downstream` 的机器可检版本）。
SPEC = {
    # card 的产物落在**新建的卡**里（不在被改造的那张卡上）：见 CARD_GLOBS
    "card": (r_card, ("candidates.yaml", "_common.py", "bench/ab.py"), {0}),
    "analyze": (r_analyze, ("roofline.json",), {0}),
    "direction": (r_direction, ("runs/advance/overlay.yaml", "candidates.yaml"), {0}),
    "implement": (r_implement, (), {0}),
    "ab_test": (r_ab_test, ("runs/loop/*.jsonl", "results/bench_std.json"), {0}),
    # ablate 的业务拒绝（没有消融件时）也是 rc=0 + 写一条 jsonl：
    "ablate": (r_ablate, ("runs/ablate/*.jsonl",), {0}),
    # isa 的 cmd 带 `--out <卡>/runs/isa/isa_check.json`：产物**必须是文件**。
    # 这一条是 L4 的直接价值所在：`--expect`/`--out` 两个实参位置写反时，
    # isa_probe 把输出路径当指令名去找 → rc=1 且**不落盘**。L1/L2/L3 全绿
    # （argparse 两个都是 str，位置反了不报错），只有「真跑 + 查产物」抓得到。
    "isa": (r_isa, ("runs/isa/*.json",), {0}),
    "paired": (r_paired, ("runs/paired/*.jsonl",), {0}),
    "claim": (r_claim, (), {0, 1}),          # 输出型：审计 JSON 就是产物
    "promote": (r_promote, ("runs/loop/base.json", "baseline_history.yaml"), {0}),
    "deliver": (r_deliver, ("results/bench_std.json", "report.md"), {0}),
    "sediment": (r_sediment, ("knowledge/best_known.json",), {0}),
    "stop": (r_stop, (), {0}),               # 输出型：status 摘要
    "fix": (r_fix, (), {0}),                 # cmd 是散文（已知缺陷）
}

#: 判断「输出型命令真的给出了结论」的 marker（防止 rc=0 但其实啥也没干）。
OUTPUT_MARKERS = {
    # claim 的产物就是审计 JSON（--json）
    "claim": ('"verdict"', "verdict"),
    # isa_probe --json 的结论字段
    "isa": ('"instruction_count"', '"all_present"', '"kernel"'),
    # stop 的 cmd 是 `loop.py status`（人读文本）：有「下一步/候选」才说明真给出了结论
    "stop": ("下一步", "候选", '"records"'),
}


def verify_one(sb: Sandbox, src_card: Path, tt: str, *, allow_gpu: bool,
               timeout: int) -> dict:
    ns = sb.engine()
    row = {"task_type": tt, "plan_task_type": None, "cmd": "", "rc": None,
           "sec": None, "artifacts": [], "verdict": "", "reason": "",
           "output_tail": ""}
    if tt not in SPEC:
        row.update(verdict="NOT-REACHED", reason="没有 recipe")
        return row
    recipe, expect, ok_rc = SPEC[tt]
    card = sb.new_card(src_card, tt)
    # isa 需要真实的 .so + 符号：优先用卡内/仓库里现有的；没有就跳过该行
    if tt == "isa":
        so, sym = _find_isa_target()
        if not so:
            row.update(verdict="NOT-REACHED", reason="仓库里没有可用的 .so/.ISA 样本")
            return row
        recipe(card, so, sym)
    else:
        try:
            recipe(card)
        except Exception as e:                            # noqa: BLE001
            row.update(verdict="NOT-REACHED",
                       reason="recipe 失败：%s: %s" % (type(e).__name__, e))
            return row

    plan = ns.plan_next(card)
    row["plan_task_type"] = plan.get("task_type")
    row["cmd"] = plan.get("cmd") or ""
    if plan.get("task_type") != tt:
        row.update(verdict="NOT-REACHED",
                   reason="recipe 后 plan 判成 %r（期望 %r）"
                          % (plan.get("task_type"), tt))
        return row

    cmd = row["cmd"].strip()
    if not cmd:
        row.update(verdict="SKIPPED-NOCMD", reason="plan 的 cmd 为空（该类要求人来做）")
        return row
    import shlex as _shlex
    try:
        first = _shlex.split(cmd)[0]
    except ValueError:
        first = ""
    if first not in ("python3", "python", "sh", "bash"):
        row.update(verdict="SKIPPED-PROS",
                   reason="cmd 不是 shell 命令（散文/模型动作）：%s" % cmd[:80])
        return row

    if tt in GPU_TYPES and not allow_gpu:
        row.update(verdict="SKIPPED-GPU",
                   reason="该 cmd 会真跑 GPU 测量；加 --allow-gpu 才执行")
        return row

    before = _snapshot(card)
    res = sb.run(cmd, timeout=timeout)
    row["rc"], row["sec"] = res["rc"], res["sec"]
    combined = (res["stdout"] or "") + "\n" + (res["stderr"] or "")
    row["output_tail"] = combined.strip()[-400:]
    changed = _changed(card, before) if tt != "card" else []
    if tt == "card":
        # 建卡的产物是**新卡目录**（<sandbox>/Plugins/ops/skills/op-<id>）
        newcard = sb.root / "Plugins/ops/skills" / L4_CARD_DIR
        hits = [("skills/%s/%s" % (L4_CARD_DIR, p.name), "new")
                for p in sorted(newcard.glob("*"))] if newcard.is_dir() else []
        hits = [h for h in hits if h[0].endswith(("candidates.yaml", "_common.py",
                                                 "ab.py", "shapes.yaml"))]
    else:
        hits = _match_artifacts(card, expect, changed)
    row["artifacts"] = ["%s(%s)" % (rel, why) for rel, why in hits[:6]]

    low = combined.lower()
    arg_hits = [m for m in ARGPARSE_MARKERS if m in low]
    if arg_hits:
        row.update(verdict="FAIL",
                   reason="argparse 拒绝参数：%s" % ", ".join(arg_hits))
        return row
    if res["rc"] == "TIMEOUT" or res["rc"] == "OSERROR":
        row.update(verdict="FAIL", reason=str(row["rc"]))
        return row
    if res["rc"] not in ok_rc:
        row.update(verdict="BLOCKED",
                   reason=_business_reason(combined) or "rc=%s" % res["rc"])
        return row
    if expect:
        if not hits:
            row.update(verdict="FAIL",
                       reason="rc=%s 但预期产物没出现/没更新（%s）"
                              % (res["rc"], ", ".join(expect) or "新卡目录"))
            return row
        row.update(verdict="PASS",
                   reason="产物命中 %d 个" % len(hits))
        return row
    # 输出型：rc 对之外，还要求输出里有结构化结论
    markers = OUTPUT_MARKERS.get(tt, ())
    if markers and not any(m in combined for m in markers):
        row.update(verdict="FAIL",
                   reason="rc=%s 但输出里没有结构化结论（缺 %s）"
                          % (res["rc"], "/".join(markers)))
        return row
    row.update(verdict="PASS", reason="输出型命令给出结论（无文件产物）")
    return row


def _find_isa_target():
    """找一个真实 .so + 它的符号（给 isa 的 L4 用）。"""
    for p in REPO.rglob("*.so"):
        if ".artifacts" in p.parts:
            continue
        try:
            out = subprocess.run(
                ["python3", "-I", str(REPO / "scripts/tools/isa_probe.py"), str(p),
                 "--list-symbols"],
                capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            continue
        syms = [ln.strip() for ln in (out.stdout or "").splitlines()
                if ln.strip().startswith("_Z")]
        if syms:
            return str(p), syms[0]
    return "", ""


# ---------------------------------------------------------------- 自检（L4 负例）

def selftest_rows(sb: Sandbox, src_card: Path) -> list:
    """L4 的**负例自检**：坏 cmd 必须判 FAIL，好 cmd 必须判 PASS。

    为什么要有：L4 自己也可能变成假绿（比如产物 glob 写错，永远匹配不上就说
    FAIL、或者写成 `if not expect: return PASS`）。这里用三条已知形态钉住它：

      ① 空转命令（`python3 -c pass`）→ 预期产物没出现 → **必须 FAIL**
      ② 直接崩的命令（`python3 -c "raise SystemExit(3)"`）→ rc 不对 → **必须 FAIL**
      ③ 真的产物命令（analyze 的 derive.py）→ 产物真出现 → **必须 PASS**

    自检绿 = 「L4 判定器抓得住坏命令」，不是「命令都好」。
    """
    rows = []
    cases = [
        ("① 空转命令不产生产物", "python3 -c pass", ("roofline.json",), "FAIL"),
        ("② 命令直接崩（rc=3）", "python3 -c \"raise SystemExit(3)\"",
         ("roofline.json",), "FAIL"),
    ]
    for label, cmd, expect, want in cases:
        card = sb.new_card(src_card, "selftest")
        before = _snapshot(card)
        res = sb.run(cmd, timeout=60)
        hits = _match_artifacts(card, expect, _changed(card, before))
        got = "PASS" if (res["rc"] == 0 and hits) else "FAIL"
        rows.append({"case": label, "cmd": cmd, "rc": res["rc"],
                     "artifacts": [h[0] for h in hits],
                     "want": want, "got": got, "ok": got == want})

    # ③ 正例：真命令必须 PASS（否则 L4 会把好东西也判死）
    ns = sb.engine()
    recipe, expect, ok_rc = SPEC["analyze"]
    card = sb.new_card(src_card, "selftest_ok")
    recipe(card)
    plan = ns.plan_next(card)
    before = _snapshot(card)
    res = sb.run(plan["cmd"], timeout=120)
    hits = _match_artifacts(card, expect, _changed(card, before))
    got = "PASS" if (res["rc"] in ok_rc and hits) else "FAIL"
    rows.append({"case": "③ 真命令（analyze derive）", "cmd": plan["cmd"],
                 "rc": res["rc"], "artifacts": [h[0] for h in hits],
                 "want": "PASS", "got": got, "ok": got == "PASS"})
    return rows


# ---------------------------------------------------------------- 主流程

def _fmt_matrix(rows) -> str:
    head = ("task_type | plan | cmd | rc | sec | artifacts | L4 | reason")
    lines = [head, "-" * len(head)]
    for r in rows:
        cmd = r["cmd"] or "-"
        if len(cmd) > 110:
            cmd = cmd[:107] + "..."
        arts = ", ".join(r["artifacts"]) or "-"
        if len(arts) > 60:
            arts = arts[:57] + "..."
        lines.append("%s | %s | %s | %s | %s | %s | %s | %s" % (
            r["task_type"], r["plan_task_type"], cmd, r["rc"], r["sec"],
            arts, r["verdict"], (r["reason"] or "")[:80]))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="L4 业务验证：真跑 plan_next 的 cmd，检查产物（沙箱内，不碰真卡）")
    ap.add_argument("--card", required=True,
                    help="卡目录（真实卡；只读，复制进沙箱后跑）")
    ap.add_argument("--task-type", action="append", default=None,
                    help="只验这些 task_type（可重复）；默认 = --all")
    ap.add_argument("--all", action="store_true", help="验全部 task_type（默认）")
    ap.add_argument("--allow-gpu", action="store_true",
                    help="允许跑 GPU 类 cmd（ab_test/paired/deliver）")
    ap.add_argument("--timeout", type=int, default=240, help="单条 cmd 超时（秒）")
    ap.add_argument("--json", action="store_true", help="输出 JSON 矩阵")
    ap.add_argument("--keep", action="store_true", help="保留沙箱目录（排查用）")
    ap.add_argument("--selftest", action="store_true",
                    help="只跑 L4 自身的负例自检（坏 cmd 必须 FAIL、真命令必须 PASS）")
    ap.add_argument("--workdir", default=None, help="沙箱根目录（默认 .artifacts/l4_verify/<stamp>）")
    a = ap.parse_args(argv)

    src_card = Path(a.card).resolve()
    if not src_card.is_dir():
        print("卡不存在：%s" % src_card, file=sys.stderr)
        return 2
    if yaml is None:
        print("需要 pyyaml", file=sys.stderr)
        return 2

    stamp = time.strftime("%Y%m%d-%H%M%S")
    base = Path(a.workdir) if a.workdir else (REPO / ".artifacts" / "l4_verify" / stamp)
    base.mkdir(parents=True, exist_ok=True)
    sb = Sandbox(base)
    print("沙箱仓库：%s" % sb.root, file=sys.stderr)
    print("源卡（只读）：%s" % src_card, file=sys.stderr)

    if a.selftest:
        rows = selftest_rows(sb, src_card)
        bad = [r for r in rows if not r["ok"]]
        if a.json:
            print(json.dumps({"selftest": rows, "ok": not bad},
                             ensure_ascii=False, indent=1))
        else:
            print("L4 判定器自检（负例必须红、正例必须绿）")
            print("-" * 78)
            for r in rows:
                print("%-26s rc=%-4s got=%-5s want=%-5s %s"
                      % (r["case"], r["rc"], r["got"], r["want"],
                         "OK" if r["ok"] else "**自检失败**"))
                print("   cmd: %s" % r["cmd"][:110])
                print("   artifacts: %s" % (", ".join(r["artifacts"]) or "-"))
            print()
            print("自检结论：%s" % ("PASS —— L4 抓得住坏 cmd" if not bad
                                   else "FAIL —— L4 判定器自己也假绿了"))
        if not a.keep and not a.workdir:
            shutil.rmtree(base, ignore_errors=True)
        return 1 if bad else 0

    types = a.task_type or list(SPEC)
    # 顺序：先便宜的输出/文件类，最后 GPU 类
    order = [t for t in ("card", "analyze", "direction", "implement", "stop", "fix",
                         "claim", "ablate", "isa", "sediment", "promote", "deliver",
                         "ab_test", "paired") if t in types]
    order += [t for t in types if t not in order]
    rows = []
    for tt in order:
        try:
            row = verify_one(sb, src_card, tt, allow_gpu=a.allow_gpu,
                             timeout=a.timeout)
        except Exception as e:                            # noqa: BLE001
            row = {"task_type": tt, "plan_task_type": None, "cmd": "", "rc": None,
                   "sec": None, "artifacts": [], "verdict": "FAIL",
                   "reason": "验证器异常：%s: %s" % (type(e).__name__, e),
                   "output_tail": ""}
        rows.append(row)
        print("  %-10s %-14s %s" % (tt, row["verdict"], (row["reason"] or "")[:100]),
              file=sys.stderr)

    counts = {}
    for r in rows:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    if a.json:
        print(json.dumps({"card": str(src_card), "sandbox": str(sb.root),
                          "rows": rows, "counts": counts}, ensure_ascii=False,
                         indent=1))
    else:
        print(_fmt_matrix(rows))
        print()
        print("判定统计：" + ", ".join("%s=%d" % kv for kv in sorted(counts.items())))
    if not a.keep and not a.workdir:
        shutil.rmtree(base, ignore_errors=True)
    # 有 FAIL 就非零退出（BLOCKED/NOT-REACHED 是"没验证到"，不是"命令坏了"）
    return 1 if counts.get("FAIL") else 0


if __name__ == "__main__":
    sys.exit(main())
