# -*- coding: utf-8 -*-
"""流程测试（workflow chain）：**只测产物链的顺序与契约，不测优化效果**。

业主口径（2026-12-02）：「我们首先保证我们的流程、工作流没问题，然后再谈优化效果」。

## 为什么要有这一组（和已有的单测不重复）

仓库里已有 176+ 个 pytest，大多测「某个函数算得对不对」。这一组只回答一个问题：

    task.md + reference.py
        └─[card]──► 卡骨架
            └─[analyze]──► roofline.json（binding/layer/ceiling）
                └─[direction]──► candidates.yaml 里一条 direction
                    └─[implement]──► impl.py / variant
                        └─[ab_test]──► runs/loop/*.jsonl（五元组）
                            ├─[claim]──► PASS
                            ├─[promote]──► base.json
                            └─[deliver]──► bench_std.json + report.md
                                └─[sediment]──► knowledge/best_known.json

**上游产物不存在 → 下游不可达**（ARCH-COORDINATOR §3 判定规则 1）。
这条规则如果只在文档里，agent 就会跳步（C 臂实测：0 次 roofline 直接手写 bench 出数）。

## 分档

- 无 GPU（5 条）：gate G/H 规矩 / claim / write_bench_std / status 知识层 / 12 类产物链
- GPU（2 条，`@pytest.mark.gpu` + `torch.cuda.is_available()` 条件 skip）：
  derive.py 真出 roofline、loop.py run 真出账本记录

无 GPU 的机器上 GPU 用例**自动 skip**（skipif 是声明式的，不是 pytest.skip 硬跳）；
GPU 用例不测性能数字，只断言「产物落地 + 字段齐全」。

## 纪律

- 每个断言旁写「防什么回归」。
- 临时卡一律 finally 清理：`Plugins/ops/skills/` 下只允许出现 `zz-flow-*` 的短暂存在，
  函数退出后必须消失（今天踩过：夹具卡不删会污染 repo）。
- 测试卡放在仓库外（tmp_path）时账本天然落在 `<卡>/runs/loop`；GPU 用例必须放在
  仓库树内（ab.py 要求），用 `OPS_ARTIFACTS_LEGACY=1` 把账本也钉在夹具卡内，
  再整目录删除 —— 不往 `.artifacts/` 和 `memory/ledger.jsonl` 漏。
"""
import contextlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"
HOOKS = REPO / "Plugins" / "ops" / "hooks"
SCRIPTS = REPO / "scripts"
SKILLS = REPO / "Plugins" / "ops" / "skills"
REAL_CARD = SKILLS / "op-moe-layer-l1"
DERIVE = SKILLS / "op-roofline" / "derive.py"
LOOP_PY = ENGINE / "loop.py"
ARCH_DOC = REPO / "docs" / "architecture" / "ARCH-COORDINATOR.md"

# `engine/` 的兄弟模块靠 sys.path 互相 import（-I 模式下脚本目录不在 sys.path）。
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(REPO / "Plugins" / "ops"))
sys.path.insert(0, str(SCRIPTS))


def _load(name, path):
    """按路径加载模块（与本仓既有测试同一套写法）。"""
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _cuda_ready() -> bool:
    """GPU 用例是否可跑。**import 失败 = 无卡**，不抛异常。"""
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:                       # noqa: BLE001
        return False


CUDA = _cuda_ready()
GPU_ONLY = pytest.mark.skipif(
    not CUDA, reason="需要 GPU：这是「真跑 derive/run 产生产物」的链路用例")

# 测试必须关掉 memory 索引写入：否则临时卡记录会灌进真实 memory/ledger.jsonl
# （test_loop.py 也做了同一件事，实测一次灌了 147 条假记录）。
loop = _load("_flow_loop", LOOP_PY)
loop.MEMORY_WRITE = False

FIVE_KEYS = ("caliber", "code", "env", "window", "denominator")


# =====================================================================
# 公共夹具
# =====================================================================

def _write(p: Path, text: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def _candidates_yaml(*, bottleneck=True, candidates=()):
    """手写 candidates.yaml 文本（**不用 safe_dump**：roofline 门按文本找 `- id:`）。"""
    head = ""
    if bottleneck:
        head = ("bottleneck:\n"
                "  bound: mixed\n"
                "  derive_evidence: 流程测试夹具（synthetic）\n")
    lines = [
        "directions:",
        "  - id: occupancy",
        "    statement: 流程测试用方向",
        "    status: open",
        "    refutes: 0",
        "  - id: baseline",
        "    statement: 基线校准方向",
        "    status: open",
        "    refutes: 0",
        "candidates:",
    ]
    if not candidates:
        lines[-1] = "candidates: []"
    for c in candidates:
        for i, (k, v) in enumerate(c.items()):
            lines.append("  - %s: %s" % (k, v) if i == 0 else "    %s: %s" % (k, v))
    lines.append("refuted: []")
    return head + "\n".join(lines) + "\n"


def _minimal_card(root: Path, *, name="op-flow-fixture", with_bottleneck=True,
                  candidates=None, variants=("v-impl",), common=True):
    """造一张最小卡：只放流程链需要的产物，不依赖 GPU / lightop。"""
    card = root / name
    card.mkdir(parents=True, exist_ok=True)
    if candidates is None:
        candidates = (
            {"id": "c-impl", "direction": "occupancy", "status": "pending",
             "priority": 1, "variant": "v-impl"},
        )
    _write(card / "candidates.yaml",
           _candidates_yaml(bottleneck=with_bottleneck, candidates=candidates))
    if common:
        _write(card / "_common.py",
               "VARIANTS = (%s)\n\n"
               "def get_runner(name, **kw):\n"
               "    return lambda *a, **k: None\n"
               % ", ".join('"%s"' % v for v in variants))
    # loop.py run 在真正调 bench 之前会校验适配器存在（不存在 → rc=2）；
    # 夹具带一个空壳文件，让「拒绝」发生在更上游的门上（这正是要测的顺序）。
    _write(card / "bench" / "ab.py", "# stub —— 流程测试不真的测\n")
    return card


@contextlib.contextmanager
def _repo_card_copy(prefix: str):
    """把真卡复制进仓库树（ab.py 要求卡在仓库树内找 scripts/opverify.py）。

    **必须 finally 删掉**：夹具卡留在 `Plugins/ops/skills/` 会污染 repo，
    并让 `ls | grep zz-` 之类的自检变红（今天踩过）。
    """
    name = "zz-flow-%s-%s" % (prefix, uuid.uuid4().hex[:8])
    dst = SKILLS / name
    assert not dst.exists(), "夹具卡名冲突（uuid 重复？）：%s" % dst
    shutil.copytree(REAL_CARD, dst, ignore=shutil.ignore_patterns(
        "__pycache__", "*.pyc", "runs", ".artifacts",
        # per-host 运行态：真实卡的冠军基线（会被 persist 改）不能带进夹具，
        # 否则夹具卡的 bench/ab.py 里没有那个变体 → A/B rc=1（2026-12-05 实测）。
        "base.json", "baseline_history.jsonl"))
    try:
        yield dst
    finally:
        shutil.rmtree(dst, ignore_errors=True)
        # 兜底：任何漏网的重定向目录也一起清（防测试写进 .artifacts/local/）
        for p in list((REPO / ".artifacts").glob("*/%s_*" % name)):
            shutil.rmtree(p, ignore_errors=True)
        assert not dst.exists(), "夹具卡没清理干净：%s" % dst


def _run_in_process(fn, *args, **kwargs):
    """跑一个 cmd_* 函数并捕获 stdout/stderr 与返回码。"""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = fn(*args, **kwargs)
    return rc, out.getvalue(), err.getvalue()


# =====================================================================
# 1. analyze：真卡跑 derive.py → roofline.json（binding/layer/ceiling）
# =====================================================================

@pytest.mark.env
@pytest.mark.slow
@pytest.mark.gpu
@GPU_ONLY
def test_analyze_produces_roofline(tmp_path):
    """[分析] derive.py 必须把 roofline.json 落进卡目录，且带三个消费方要的键。

    防什么回归：`bottleneck_problems` / `selfdev.diagnose` / ops_gate 都读
    roofline.json 的 binding/layer/ceiling；文件写得出来但缺键 = 下游全瘫。
    用真卡副本（不在真卡上写）证明「复制 → 补分析」这条链第一步可执行。
    """
    card = tmp_path / "op-moe-layer-l1"
    shutil.copytree(REAL_CARD, card, ignore=shutil.ignore_patterns(
        "__pycache__", "*.pyc", "runs", ".artifacts"))
    # 删掉现成 roofline.json：不删的话「文件存在」可能是拷来的，测不出 derive 真跑。
    (card / "roofline.json").unlink()

    proc = subprocess.run(
        [sys.executable, "-I", str(DERIVE), "grouped-gemm",
         "-C", str(card), "--shape", "pub-2048"],
        capture_output=True, text=True, timeout=300, cwd=str(REPO))
    assert proc.returncode == 0, "derive.py 失败：\n%s\n%s" % (proc.stdout, proc.stderr)

    out = card / "roofline.json"
    assert out.is_file(), "derive.py 没写出 roofline.json（分析层产物缺失）"
    doc = json.loads(out.read_text(encoding="utf-8"))
    # 防回归：三个键是下游（diagnose/ops_gate/交付）的分母来源，少一个整条链读不了。
    for k in ("binding", "layer", "ceiling"):
        assert k in doc, "roofline.json 缺 %r（下游消费方会读空）" % k
    assert doc["binding"], "binding 为空 —— 下游无法判方向"
    assert doc["layer"] in (
        "implementation", "interface_split", "necessary_work",
        "compute", "memory", "latency", "measured"), \
        "layer=%r 不在已知枚举里，ops_gate 的 roofline 门会拦掉所有优化实验" % doc["layer"]


# =====================================================================
# 2. analyze 的门：没有 roofline → 优化实验被拦；补上 → 放行
# =====================================================================

@pytest.mark.env
@pytest.mark.slow
def test_roofline_gates_experiment(tmp_path):
    """[analyze→ab_test 门] 直接调 gate_check.check()（纯函数，无 GPU）。

    防什么回归：提示词写「先做 roofline」不是保证（C 臂 0 次 roofline 就直接
    手写 bench 出数）。hook 必须对「优化类 run」硬拦，对 baseline 豁免。
    """
    # 2026-12-02：gate_check.py 已合并进 ops_gate（唯一 PreToolUse hook）、原文件
    # 删除；两条流程规矩（G 绕过引擎直跑 / H 优化前缺 roofline）的检查函数在
    # scripts/opgate_checks.py —— 这里直接调检查函数，不依赖 hook 进程。
    checks = _load("_flow_opgate_checks", SCRIPTS / "opgate_checks.py").Checks(REPO)
    BLOCK, ALLOW = 2, 0
    card = _minimal_card(tmp_path)
    loop_cmd = ("python3 -I %s -C %s run %s"
                % (LOOP_PY, card, "c-impl"))

    def check(cmd):
        """先查 G（绕过引擎直跑测量脚本），没命中再查 H（roofline 门）。"""
        probs = checks.check_direct_measure(cmd)
        if not probs:
            probs, _notes = checks.check_roofline(cmd, cwd=str(card))
        return (BLOCK if probs else ALLOW), "\n".join(m for _, m in probs)

    # ① 没有 roofline.json → 优化类 run 必须被拦（rc=2，理由说明缺 roofline）。
    rc, msg = check(loop_cmd)
    assert rc == BLOCK, "缺 roofline 时优化实验没被拦：%r" % msg
    assert "roofline" in msg.lower(), "拦截理由没说清是缺 roofline：%r" % msg

    # ② 补上 roofline（layer 已知）→ 放行。
    _write(card / "roofline.json", json.dumps(
        {"binding": "compute", "layer": "implementation", "ceiling": {}}))
    rc, msg = check(loop_cmd)
    assert rc == ALLOW, "roofline 已存在但实验仍被拦：%r" % msg

    # ③ layer=unknown（分析没做完）→ 仍要拦：unknown 不许猜（hygon 纪律）。
    _write(card / "roofline.json", json.dumps({"layer": "unknown"}))
    rc, msg = check(loop_cmd)
    assert rc == BLOCK, "layer=unknown 时优化实验被放行（跳步成功）：%r" % msg

    # ④ baseline 类候选豁免：首轮还没有实测数，算不出 roofline。
    _write(card / "roofline.json", json.dumps({"layer": "implementation"}))
    _write(card / "candidates.yaml",
           _candidates_yaml(candidates=(
               {"id": "base-ref", "direction": "baseline", "status": "pending",
                "priority": 1, "variant": "v-impl"},)))
    rc, msg = check("python3 -I %s -C %s run base-ref" % (LOOP_PY, card))
    assert rc == ALLOW, "baseline 被 roofline 门误伤（首轮永远跑不了）：%r" % msg

    # ⑤ 绕过 loop.py 直接跑 bench 也必须拦：测量只能走引擎（防自出数）。
    rc, msg = check("python3 bench/ab.py --json /tmp/x.json")
    assert rc == BLOCK, "直接跑 bench/ab.py 没被拦（引擎被绕过）：%r" % msg
    assert "测量脚本" in msg, "拦截理由没说明「测量必须由引擎做」：%r" % msg


# =====================================================================
# 3. ab_test：真卡跑一次 loop.py run → runs/loop 新增记录（五元组）
# =====================================================================

@pytest.mark.env
@pytest.mark.slow
@pytest.mark.gpu
@GPU_ONLY
def test_run_produces_ledger_record(tmp_path, monkeypatch):
    """[ab_test] 临时卡跑一次 run → 账本新增记录且带五元组字段。

    防什么回归：run 跑完只打印不记账（C 臂实测：引擎跑没跑过无法审计）；
    记录里缺 `five_tuple`（五元组回填断掉，交付物与账本两套口径）。

    用**真卡副本**而不是手搓卡：六道门、ab.py 契约、atlas/账本路径都走真路径。
    `baseline-ref` 是 purpose=calibration 的候选，免 cost_account 等自研层纪律，
    正好当「第一条基线记录」。不测性能数字，只看产物。
    """
    with _repo_card_copy("run") as card:
        # 夹具内把 --skip-preflight 钉上：共享 GPU 上别人在跑时前置检查会脏，
        # 那是环境噪声，不是流程问题（本测试只验证产物链）。
        import yaml
        cp = card / "candidates.yaml"
        doc = yaml.safe_load(cp.read_text(encoding="utf-8"))
        ba = doc["defaults"].setdefault("bench_args", [])
        if "--skip-preflight" not in ba:
            ba.append("--skip-preflight")
        cp.write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False),
                      encoding="utf-8")

        # 账本钉在夹具卡内：出仓的卡不写 .artifacts；整目录删除即无残留。
        monkeypatch.setenv("OPS_ARTIFACTS_LEGACY", "1")
        monkeypatch.setenv("OPS_GPU", "0")
        bench_std = tmp_path / "bench_std.json"
        before = loop.read_records(card)

        # rounds=8：ab.py 的 event_isolated 每轮测 rounds*7 次 = 56 iters，
        # 过 write_bench_std 的 50 iters 下限（下限门本身也要被这次 run 走到）。
        a = SimpleNamespace(
            card=card, tags=["baseline-ref"], skv=None, s=None, topk=None,
            nvalid=None, heads=None, qscale=None, rounds=8, repeat=1, tol=None,
            primary_qscale=None, stress_mult=None, no_acc=True, report=None,
            bench_std=str(bench_std), deliver=None, bench_uuid_map=None,
            impl_str=None, promote_to_card=False, allow_promote_worse=False,
            analysis=None, json_out=False, force=False, base=None)
        rc, out, err = _run_in_process(loop.cmd_run, a)
        assert rc == 0, "loop.py run 失败：\n%s\n%s" % (out, err)

        recs = loop.read_records(card)
        new = recs[len(before):]
        # 防回归：跑了但没记账 —— 之后 claim/distill/复盘全部看不到这次测量。
        assert len(new) == 2, "预期新增 2 条记录（pub-2048/pub-4096），实际 %d 条" % len(new)
        # 防回归：记录 tag 记错（候选 id 与变体名混用会污染归因）。
        assert all(r.get("tag") == "ref-heavy" for r in new), \
            "记录 tag 不是变体名：%r" % [r.get("tag") for r in new]
        # 2026-12-02 业主定：口径改 event_batched（与 opbench/harness 同协议）。
        # 卡的 bench_args 已改，这条期望随之更新（不是放宽：仍然要求明确口径）。
        assert all(r.get("measure_mode") in ("event_isolated", "event_batched")
                   for r in new), \
            "measure_mode 缺失/不对：%r" % [r.get("measure_mode") for r in new]
        # 防回归：五元组回填字段被删（交付物说齐全、账本说是 None 的旧病）。
        for r in new:
            ft = r.get("five_tuple")
            assert isinstance(ft, dict), "记录里没有 five_tuple 块：%r" % r
            for k in ("caliber_sha256", "impl_sha256", "sclk_mhz",
                      "contention", "denominator_variant", "iters"):
                assert k in ft, "five_tuple 缺 %r（五元组回填断了）" % k
            # 防回归：iters 丢了 → 21 次与 50 次的中位数被当成同一个数。
            assert isinstance(ft.get("iters"), int) and ft["iters"] >= 50, \
                "iters=%r 不是真实迭代数（交付物会被下限门拒收）" % ft.get("iters")
            # caliber_sha256 是口径指纹：缺了说明 stamp 没进账本。
            assert ft.get("caliber_sha256"), "caliber_sha256 为空 —— stamp 没回填"

        # 账本文件真实存在（不是只在内存里）。
        ledger_files = sorted((card / "runs" / "loop").glob("*.jsonl"))
        assert ledger_files, "runs/loop/*.jsonl 不存在（记录没落盘）"
        # 交付物也由引擎写出（run --bench-std 的产物），五元组齐全。
        assert bench_std.is_file(), "bench_std.json 没写出（交付物链断了）"
        bs = json.loads(bench_std.read_text(encoding="utf-8"))
        for k in FIVE_KEYS:
            assert k in bs, "bench_std.json 缺五元组 %r" % k


# =====================================================================
# 4. claim：读账本，输出五项检查
# =====================================================================

def _claim_record(card: Path):
    """一条**真的可 claim** 的记录。

    2026-12-03 修：原夹具只填了「cmd 五项」要的字段（command/impl/env/
    measure_mode/evidence_kind），没填 `claim_gate` 要的 caliber 五问 /
    significant / acc_ok —— 于是它断言「五项齐全 → claim PASS」，而按项目
    自己的定义这条记录**不可 claim**（口径没声明 = 分母不可信）。这是夹具
    假绿：claim 的 verdict 改成与 `claim_gate` 同源（死锁2）后立刻暴露。
    补齐字段，断言（五项名字 + PASS）不变。
    """
    return {
        "ts": "2026-01-01T00:00:00", "card": card.name, "tag": "c-claim",
        "measure_mode": "event_isolated", "decision": "ACCEPTED_BITEXACT",
        "command": "python3 loop.py -C %s run c-claim" % card,
        "impl": "impl.py:run", "env": {"torch": "2.11.0", "device": "gfx938"},
        "evidence_kind": "vendor_library", "cand_ms": 1.0, "base_ms": 1.2,
        # claim_gate 的三条硬门：口径齐全 / 显著 / 有精度
        "caliber": {"what": "op_call", "alloc": False, "state": "hot",
                    "shape": "s0", "device": "gfx938"},
        "significant": True,
        "acc_ok": True,
    }


@pytest.mark.env
@pytest.mark.slow
def test_claim_reads_ledger(tmp_path):
    """[claim] 审计只认 runs/loop 账本；没有记录 → FAIL(NO_RECORD)。

    防什么回归：claim 用别的来源（或缓存）凑数 —— 那样「没测过」也能变 PASS；
    五项检查（口径可 claim / 可复现 / 实现可定位 / 环境已冻结 / 有精度证据）
    是数字升级成结论的唯一关口，输出必须逐项可见。
    """
    card = _minimal_card(tmp_path / "card")
    # 先没有账本：claim 必须判「没有记录」而不是 PASS（上游不存在 → 下游 blocked）。
    rc, out, err = _run_in_process(loop.cmd_claim, SimpleNamespace(
        card=card, tag="c-claim", bench_std=None, json_out=False))
    assert rc == 1, "账本为空时 claim 居然通过（证据可以凭空出现）"
    assert "没有 tag" in out, "没记录时的提示不对：%r" % out

    # 造一条满足五项的记录 → claim 必须逐项报出来。
    _write(card / "runs" / "loop" / "20260101.jsonl",
           json.dumps(_claim_record(card), ensure_ascii=False) + "\n")
    rc, out, err = _run_in_process(loop.cmd_claim, SimpleNamespace(
        card=card, tag="c-claim", bench_std=None, json_out=False))
    assert rc == 0, "五项齐全的记录 claim 失败：\n%s\n%s" % (out, err)
    assert "PASS" in out, "claim 没给 PASS 结论：%r" % out
    # 防回归：某项检查被删/改名（五项是契约，消费方按名字读）。
    for name in ("口径可 claim", "可复现", "实现可定位", "环境已冻结", "有精度证据"):
        assert name in out, "claim 输出缺检查项 %r（五项契约被改）" % name


# =====================================================================
# 5. deliver：write_bench_std 必须写五元组；无 stamp 显式不可比
# =====================================================================

@pytest.mark.env
@pytest.mark.slow
def test_deliverable_has_five_tuple(tmp_path):
    """[deliver] 直接调 write_bench_std：交付物顶层必须含五元组五个键。

    防什么回归：交付物缺字段却按「可比」流出去（2026-12-01 四个数据伪影全是这一类）；
    缺五元组必须是 `comparable=False`，不是静默当完整。
    """
    card = _minimal_card(tmp_path / "card")
    out_path = tmp_path / "results" / "bench_std.json"
    ab = {
        "shape": {"shape": "pub-2048", "params": {"M": 2048}},
        "measure_mode": "event_isolated",
        "caliber": {"iters": 50},
        "runs": [{"shape": "pub-2048", "params": {"M": 2048},
                  "base_ms": 1.0, "base_mad": 0.01,
                  "variants": [{"tag": "v-impl", "ms": 0.9, "mad": 0.01}]}],
    }
    stamp = {
        "caliber": {"sha256": "c" * 64, "iters": 50},
        "code": {"impl_sha256": "i" * 64},
        "env": {"sclk_mhz": 1200},
        "window": {"contention": "clean"},
        "denominator": {"variant": "base-impl", "peak_id": "bw", "value_gbs": 1730},
    }
    p = loop.write_bench_std(out_path, card, ab, {"v-impl"}, stamp=stamp)
    assert p is not None, "write_bench_std 没写出交付物（所有变体被跳过？）"
    doc = json.loads(Path(p).read_text(encoding="utf-8"))
    # 防回归：五元组键被删（本组用变异验证过：删任意一个键这条断言必红）。
    for k in FIVE_KEYS:
        assert k in doc, "bench_std.json 缺五元组键 %r" % k
    assert doc["caliber"]["sha256"] == "c" * 64
    assert doc["code"]["impl_sha256"] == "i" * 64
    assert doc["env"]["sclk_mhz"] == 1200
    assert doc["window"]["contention"] == "clean"
    assert doc["denominator"]["variant"] == "base-impl"
    # 防回归：iters 被写成 rounds（1）而不是真实迭代数。
    assert doc["shapes"][0]["iters"] >= 50, "iters 不是真实测量次数：%r" % doc["shapes"][0]
    # 防回归：交付物不是引擎写的（手搓文件会混进来）。
    assert "write_bench_std" in doc["detail"]["generated_by"]

    # 没有 stamp → 必须显式标不可比（缺字段 = 不可比较，不是警告）。
    p2 = loop.write_bench_std(tmp_path / "results" / "bench_std_nostamp.json",
                              card, ab, {"v-impl"})
    doc2 = json.loads(Path(p2).read_text(encoding="utf-8"))
    assert doc2.get("comparable") is False, "缺 stamp 的交付物没标 comparable=False"
    assert doc2.get("comparable_reason"), "缺 stamp 时没写原因"


# =====================================================================
# 6. sediment 的关键防回归：knowledge 的数不进「本轮记录数」
# =====================================================================

@pytest.mark.env
@pytest.mark.slow
def test_knowledge_not_evidence(tmp_path, monkeypatch):
    """[sediment 边界] knowledge/best_known.json 是**知识**，不是本轮证据。

    防什么回归（2026-12-02 实测根因）：臂的工作目录排除了 `runs/`（证据门要求），
    status 于是报「共记录 0 条 / 先跑 baseline-ref」，而同一张卡历史上已经做到
    0.1824 ms。修法是知识/证据分离：
      · knowledge → 只显示「已知最好」，**不进 read_records / 轮次 / claim**
      · runs/loop  → 唯一证据来源

    做法：临时卡里造 knowledge 但 runs 为空 → 必须「共记录 0 条」+「已知最好」；
    再加入一条账本记录 → 记录数变 1，knowledge 的数字仍不被计数。
    """
    card = _minimal_card(tmp_path / "card")
    _write(card / "knowledge" / "best_known.json", json.dumps({
        "schema": 1, "card": card.name, "updated": "2026-12-02T13:00:00",
        "source": "card-authored",
        "note": "不是本轮证据，loop-evidence 门不认它",
        "best": {"pub-2048": {"ms": 0.1824, "variant": "impl-a", "iters": 50,
                              "sclk_mhz": 1200, "contention": "clean"}},
        "refuted_directions": [],
    }, ensure_ascii=False))

    # ① 只有 knowledge、没有 runs → 「共记录 0 条」+「已知最好」并存。
    # cwd 切到临时目录：plan_next 的「硬交付物检查」读的是 cwd 下的 results/，
    # 不切的话会读到仓库根里别人的产物，把用例变成环境相关。
    monkeypatch.chdir(tmp_path)
    rc, out, err = _run_in_process(loop.cmd_status, SimpleNamespace(
        card=card, json_out=True))
    rc = rc or 0           # cmd_status 的成功路径没有显式 return
    assert rc == 0, "status 在只有 knowledge 的卡上崩了：\n%s\n%s" % (out, err)
    assert "共记录 0 条" in out, "runs 为空时记录数不是 0：\n%s" % out
    assert "已知最好" in out, "status 没显示 knowledge 层（历史最好成绩不可见）"
    assert "0.1824" in out, "status 没显示 knowledge 里的最好值：\n%s" % out
    # 防回归：knowledge 的数字被混进「共记录」计数（知识当证据）。
    for line in out.splitlines():
        if "共记录" in line:
            assert "0.1824" not in line, "knowledge 的数混进了本轮记录数：%r" % line
    # 机器可读摘要里也必须是两个独立的数。
    payload = json.loads([ln for ln in out.splitlines() if ln.strip().startswith("{")][-1])
    assert payload["records"]["total"] == 0, "knowledge 被算进了 records.total"
    assert payload["knowledge"]["pub-2048"]["ms"] == 0.1824, "JSON 没带出 knowledge 段"

    # ② 加一条真实账本记录 → 本轮记录数 = 1，knowledge 仍不被计入。
    _write(card / "runs" / "loop" / "20260101.jsonl", json.dumps({
        "ts": "2026-01-01T00:00:00", "tag": "c-impl",
        "measure_mode": "event_isolated", "decision": "CALIBRATION_ONLY",
        "cand_ms": 1.0, "base_ms": 1.0,
    }, ensure_ascii=False) + "\n")
    rc, out, err = _run_in_process(loop.cmd_status, SimpleNamespace(
        card=card, json_out=True))
    payload = json.loads([ln for ln in out.splitlines() if ln.strip().startswith("{")][-1])
    # 防回归：证据是账本、知识只是提示，两者不许相加。
    assert payload["records"]["total"] == 1, \
        "账本 1 条 + knowledge 后 records.total=%r（知识被当证据计数）" \
        % payload["records"]["total"]
    assert payload["knowledge"]["pub-2048"]["ms"] == 0.1824, \
        "knowledge 段在第二轮 status 丢了"


# =====================================================================
# 7. 12 类 task_type 的产物链顺序：上游不存在 → 判定为 blocked
# =====================================================================

#: 12 类 task_type 的 upstream 产物（对应 docs/architecture/ARCH-COORDINATOR.md §3 表）。
#: 这里的 `upstream` 写的是**引擎实际读的文件**（比文档的概念名更精确）；
#: 文档表本身由 `_doc_task_types()` 解析并断言一致，防两处漂移。
_CHAIN = [
    # task_type, upstream 产物, downstream 产物
    ("card", ["definition.json", "workload.jsonl"],
     ["candidates.yaml", "variants.yaml", "shapes.yaml", "bench/ab.py"]),
    ("analyze", ["candidates.yaml"], ["roofline.json"]),
    ("direction", ["roofline.json"], ["candidates.yaml 里一条 direction"]),
    ("implement", ["candidates.yaml 里一条 direction"], ["_common.py 的 VARIANTS"]),
    ("ab_test", ["_common.py 的 VARIANTS"], ["runs/loop/*.jsonl"]),
    ("ablate", ["runs/loop 里冠军记录（ACCEPTED）"], ["attribution"]),
    ("isa", ["被点名的 kernel 符号"], ["ISA 证据"]),
    ("paired", ["control/candidate 两个可解析变体"], ["四轮配对记录"]),
    ("claim", ["runs/loop 记录"], ["PASS / FAIL"]),
    ("promote", ["claim PASS 且更快的记录"], ["base.json"]),
    ("deliver", ["冠军记录"], ["bench_std.json", "report.md"]),
    ("sediment", ["runs/loop 的可采纳记录"], ["knowledge/best_known.json"]),
]


def _doc_task_types():
    """从 docs/architecture/ARCH-COORDINATOR.md 解析 12 类 task_type（唯一真源是文档）。"""
    text = ARCH_DOC.read_text(encoding="utf-8")
    rows, in_table = [], False
    for line in text.splitlines():
        if line.startswith("| # | task_type |"):
            in_table = True
            continue
        if not in_table:
            continue
        if not line.startswith("|"):
            break
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 4 and cells[0].isdigit():
            rows.append(cells[1].strip("`"))
    return rows


def _blocked(ok: bool, why: str) -> tuple:
    return (not ok, why)


@pytest.mark.env
@pytest.mark.slow
def test_artifact_chain_order(tmp_path, monkeypatch):
    """[全链] 对 12 类 task_type：上游产物不存在时，判定函数必须返回 blocked。

    防什么回归：链条只写在文档里，代码不认 → agent 跳步成功（C 臂 0 次 roofline、
    opt 手写 7 个脚本绕过引擎）。本用例逐类构造「上游缺失」的夹具，调用**真实的
    引擎判定点**（diagnose / bottleneck_problems / plan_next / cmd_run /
    preflight_ablate / symbol_block / cmd_paired / cmd_claim / can_promote /
    write_bench_std / distill main / read_task）断言 blocked。

    判定规则只有两条（ARCH-COORDINATOR §3）：
      1. 上游产物不存在 → 该 task 不可达（不能跳步）
      2. 下游产物已存在且有效 → 该 task 已完成（不重复做）
    本用例只验规则 1（规则 2 由各命令的幂等逻辑分别覆盖）。
    """
    doc_types = _doc_task_types()
    assert len(doc_types) == 12, "文档里的 task_type 不是 12 类：%r" % doc_types
    # 防回归：文档表加了/改了 task_type 而代码/测试没跟（两处漂移）。
    assert [t[0] for t in _CHAIN] == doc_types, \
        "测试里的任务链与 ARCH-COORDINATOR.md 不一致（文档改了没同步）"

    selfdev = _load("_flow_selfdev", ENGINE / "selfdev.py")
    nextstep = _load("_flow_nextstep", ENGINE / "nextstep.py")
    ablate = _load("_flow_ablate", ENGINE / "ablate.py")
    paired = _load("_flow_paired", ENGINE / "paired.py")
    isa_probe = _load("_flow_isa_probe", SCRIPTS / "tools/isa_probe.py")
    op_bootstrap = _load("_flow_op_bootstrap", SCRIPTS / "op_bootstrap.py")
    distill = _load("_flow_distill", SCRIPTS / "tools/distill_knowledge.py")

    failures = []

    def record(task, blocked, why):
        if not blocked:
            failures.append("%s：上游缺失却没 blocked（%s）" % (task, why))

    # ---------------------------------------------------------------- card
    # 上游：题面定义。只放 task.md（没有 definition.json / workload.jsonl）→
    # op_bootstrap 读题面必须失败（不能凭空建卡）。
    task_dir = tmp_path / "task" / "moe-layer-l1"
    _write(task_dir / "task.md", "# 题面\n")
    try:
        op_bootstrap.read_task(task_dir)
        record("card", False, "read_task 对空题面没报错")
    except (FileNotFoundError, ValueError, KeyError) as e:
        record("card", True, "%s: %s" % (type(e).__name__, e))

    # ---------------------------------------------------------------- analyze
    # 上游：卡骨架。缺 roofline.json → diagnose 必须 ok=False（explore 不可达）。
    card = _minimal_card(tmp_path / "analyze")
    diag = selfdev.diagnose(card)
    record("analyze", (not diag.get("ok")) and diag.get("reason") == "missing_file",
           "diagnose 在缺 roofline 时没判 blocked：%r" % diag.get("reason"))

    # ---------------------------------------------------------------- direction
    # 上游：roofline.json 的 bound。没有分析 → 候选方向不可判（bottleneck 门拦）。
    card = _minimal_card(tmp_path / "direction", with_bottleneck=False)
    probs = loop.bottleneck_problems(loop.load_candidates(card),
                                     tags={"c-impl"}, card=card)
    record("direction", bool(probs), "缺分析时 bootstrap 方向没被拦")
    assert probs and "bottleneck" in probs[0], "拦截理由没指向缺失的分析产物：%r" % probs
    # 补上 roofline → 放行（证明拦的是「缺上游」，不是别的原因）。
    _write(card / "roofline.json", json.dumps({"schema": 1, "bound": "mixed"}))
    probs2 = loop.bottleneck_problems(loop.load_candidates(card),
                                      tags={"c-impl"}, card=card)
    assert not probs2, "补上 roofline 后方向仍被拦（拦错了）：%r" % probs2

    # ---------------------------------------------------------------- implement
    # 上游：direction 对应的实现。变体没实现 → next 只能给 implement，
    # 绝不允许直接给 run（下游 ab_test 不可达）。
    card = _minimal_card(tmp_path / "implement",
                         candidates=({"id": "c-novariant", "direction": "occupancy",
                                      "status": "pending", "priority": 1},),
                         variants=())
    # plan_next 的「硬交付物」检查看 cwd；切到题目工作目录（不能读到仓库根）。
    monkeypatch.chdir(tmp_path / "implement")
    plan = nextstep.plan_next(card)
    record("implement", plan.get("action") == "implement",
           "变体没实现时 next 给了 %r（跳过了 implement）" % plan.get("action"))
    # implement 的 cmd **必须是空的**（写代码没有 shell 命令，见
    # test_plan_cmd_contract.py 的契约）；要动手的地方改由 manual_steps 说。
    assert not (plan.get("cmd") or "").strip(), \
        "implement 编出了 shell 命令：%r" % plan.get("cmd")
    steps = " ".join((plan.get("detail") or {}).get("manual_steps") or [])
    assert "VARIANTS" in steps or "_common" in steps, \
        "implement 的 manual_steps 没指向变体实现处：%r" % steps

    # ---------------------------------------------------------------- ab_test
    # 上游：候选登记（candidates.yaml）。没登记的 tag 不许跑（没方向/预期无法记账）。
    card = _minimal_card(tmp_path / "abtest")
    rc, out, _ = _run_in_process(loop.cmd_run, SimpleNamespace(
        card=card, tags=["ghost-tag"], skv=None, s=None, topk=None, nvalid=None,
        heads=None, qscale=None, rounds=1, repeat=1, tol=None,
        primary_qscale=None, stress_mult=None, no_acc=True, report=None,
        bench_std=None, deliver=None, bench_uuid_map=None, impl_str=None,
        promote_to_card=False, allow_promote_worse=False, analysis=None,
        json_out=False, force=False, base=None))
    record("ab_test", rc == 2 and "不在 candidates.yaml" in out,
           "未登记 tag 跑实验没被拒：rc=%r out=%r" % (rc, out[-200:]))

    # ---------------------------------------------------------------- ablate
    # 上游：冠军记录。没有 run 记录 → 消融 preflight 必须报问题。
    card = _minimal_card(tmp_path / "ablate")
    problems = ablate.preflight_ablate(card, "c-impl")
    record("ablate", bool(problems), "没有冠军记录却允许消融")
    assert any("没有 run 记录" in p for p in problems), \
        "消融拦截理由没指向缺失记录：%r" % problems

    # ---------------------------------------------------------------- isa
    # 上游：被点名的 kernel 符号。ISA 里匹配不到 → 必须拒绝（不许扫整文件）。
    isa_text = "  .type other_kernel,@function\nother_kernel:\n  v_mov_b32 v0, v1\n"
    res = isa_probe.symbol_block(isa_text, "claimed_kernel")
    record("isa", not res.get("found"),
           "符号不存在时 symbol_block 仍判找到了（会把别人的指令算进来）")

    # ---------------------------------------------------------------- paired
    # 上游：control/candidate 两个可解析变体。解析不到 → 拒绝配对测量。
    card = _minimal_card(tmp_path / "paired")
    rc, out, _ = _run_in_process(paired.cmd_paired, SimpleNamespace(
        card=card, control="ghost-ctl", candidate="v-impl", rounds=4,
        noise_pct=None, max_regression_pct=None, allow_busy=False, shape=None,
        measure_mode=None, timeout=600, json_out=False))
    record("paired", rc == 2 and "拒绝配对测量" in out,
           "变体解析不到仍开跑配对：rc=%r out=%r" % (rc, out[-200:]))

    # ---------------------------------------------------------------- claim
    # 上游：runs/loop 记录。没有记录 → NO_RECORD（不许凭记忆出结论）。
    card = _minimal_card(tmp_path / "claim")
    rc, out, _ = _run_in_process(loop.cmd_claim, SimpleNamespace(
        card=card, tag="c-impl", bench_std=None, json_out=True))
    record("claim", rc == 1 and "NO_RECORD" in out,
           "没有账本记录 claim 没判 blocked：rc=%r out=%r" % (rc, out[-200:]))

    # ---------------------------------------------------------------- promote
    # 上游：claim PASS 且更快的记录。没有记录 → can_promote 必须 False。
    card = _minimal_card(tmp_path / "promote")
    ok, why, info = loop.can_promote(card, "c-impl")
    record("promote", not ok, "没有记录却允许晋升基线")
    assert "记录" in (why or ""), "晋升拒绝理由没指向缺失记录：%r" % why

    # ---------------------------------------------------------------- deliver
    # 上游：冠军记录（有实测数）。ab 里没有可用 ms → write_bench_std 必须拒绝
    # 写交付物（None），而不是写一份空/假文件出去。
    card = _minimal_card(tmp_path / "deliver")
    no_data = {"shape": {"params": {}}, "runs": [
        {"base_ms": 1.0, "variants": [{"tag": "v-impl"}]}]}
    p = loop.write_bench_std(tmp_path / "deliver" / "results" / "bench_std.json",
                             card, no_data, {"v-impl"})
    record("deliver", p is None, "没有可用实测数也写出了交付物")

    # ---------------------------------------------------------------- sediment
    # 上游：可采纳的 runs/loop 记录。没有账本 → 蒸馏必须 rc=2（无中生有不行）。
    card = _minimal_card(tmp_path / "sediment")
    rc, out, err = _run_in_process(distill.main, ["--card", str(card)])
    record("sediment", rc == 2 and "没有账本" in err,
           "没有账本也允许蒸馏知识：rc=%r err=%r" % (rc, err[-200:]))

    assert not failures, "产物链顺序被破坏：\n  " + "\n  ".join(failures)
