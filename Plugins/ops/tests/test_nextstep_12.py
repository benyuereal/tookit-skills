# -*- coding: utf-8 -*-
"""`engine/nextstep.py` 12 类 task_type 判定器的产物链用例。

规格 = `docs/ARCH-COORDINATOR.md` §3。每个 task_type 声明三件事：
**消费哪个产物 / 跑什么命令 / 产出哪个产物**；判定规则只有两条：

  ① 上游产物不存在 → 该 task 不可达（`blocked_by` 非空，不许跳步）
  ② 下游产物已存在且有效 → 该 task 已完成（不重复做）

## 为什么值得单测

实测（2026-12-02）：C 臂真实会话只走到 12 个分支里的 5 个
（implement/ab_test/claim/deliver/direction）。根因不是 agent 不会做，
是 `nextstep.plan_next()` 只判 7 类 action —— 它从不建议 card/analyze/ablate/
isa/paired/promote/sediment，agent 自然不做。这个文件把 12 类的判据钉住：
每类造一张「上游产物已就绪、下游产物缺失」的临时卡，断言 `task_type` 正确，
并对 12 类做一次**变异验证**（把某一类从源码里删掉 → 断言必须变红）。

## 夹具原则

临时卡只放**这一类上游需要的最小产物**；不写真实测试卡（不污染 repo），
不跑 GPU（判据全是文件/记录字段，不需要测量）。
"""
import contextlib
import importlib.util
import io
import json
import shlex
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"
NS_PATH = ENGINE / "nextstep.py"
LOOP_PATH = ENGINE / "loop.py"


def _load(name, path):
    """按路径加载模块（与本仓既有测试同一套写法）。"""
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ns = _load("_ns_test12", NS_PATH)


# ---------------------------------------------------------------- 夹具小工具

def _write(p: Path, text: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def _yaml(doc) -> str:
    import yaml
    return yaml.safe_dump(doc, allow_unicode=True, sort_keys=False)


def _record(tag, *, decision="ACCEPTED_BITEXACT", cand_ms=0.18, base_ms=0.30,
            significant=True, acc_ok=True, claim_ok=True, **kw):
    """一条最小 run 记录。claim_ok=True 时能过 loop.claim_gate 的四项判据。"""
    r = {"ts": "2026-01-01T00:00:00", "tag": tag,
         "measure_mode": "event_isolated", "decision": decision,
         "cand_ms": cand_ms, "base_ms": base_ms, "mad": 0.0005,
         "significant": significant,
         "acc_ok": acc_ok,
         "evidence_kind": "vendor_library",
         "caliber": {"what": "op_call", "alloc": False, "state": "hot",
                     "shape": "s0", "device": "gpu"}}
    if claim_ok:
        r["acc"] = {"1": {"max_abs": 0.001, "max_ulp": 1.0, "cosine": 0.99999,
                          "nonfinite": 0}}
    r.update(kw)
    return r


def make_card(tmp_path, *, name="op-t12", skeleton=True, definition=False,
              shapes=True, roofline=True, candidates=None, variants=(),
              records=(), methods=None, ablate=None, paired=False, isa_evidence=False,
              knowledge=False, bench_std=False, report=False, base=None,
              roofline_layer="implementation"):
    """造一张只含指定产物的小卡（按参数增删，缺什么由调用方决定）。"""
    card = tmp_path / name
    card.mkdir(parents=True, exist_ok=True)
    if definition:
        _write(card / "definition.json",
               json.dumps({"id": name, "family": "moe", "axes": {}}))
        _write(card / "workload.jsonl",
               json.dumps({"uuid": "pub-2048", "axes": {"M": 2048}}) + "\n")
    if skeleton:
        doc = {"bottleneck": {"bound": "memory", "derive_evidence": "fixture"},
               "directions": [
                   {"id": "occupancy", "statement": "夹具用方向", "status": "open",
                    "refutes": 0},
                   {"id": "baseline", "statement": "基线方向", "status": "open",
                    "refutes": 0}],
               "candidates": list(candidates or []),
               "refuted": []}
        if methods:
            doc["methods"] = [{"id": m, "desc": "夹具改动 %s" % m} for m in methods]
        if base:
            doc["defaults"] = {"base": base}
        _write(card / "candidates.yaml", _yaml(doc))
        src = ("VARIANTS = (%s)\n\ndef get_runner(name, **kw):\n"
               "    return lambda *a, **k: None\n"
               % ", ".join('"%s"' % v for v in variants))
        _write(card / "_common.py", src)
        _write(card / "bench" / "ab.py", "# stub —— 夹具不真的测\n")
    if shapes:
        _write(card / "shapes.yaml",
               _yaml({"pub-2048": {"params": {"M": 2048, "N": 256, "K": 512}}}))
    if roofline:
        _write(card / "roofline.json", json.dumps({
            "schema": 1, "card": name, "shape": "pub-2048",
            "binding": "occupancy", "bound": "memory",
            "layer": roofline_layer, "ceiling": {"kind": "fixture"}},
            ensure_ascii=False))
    if records:
        _write(card / "runs" / "loop" / "20260101.jsonl",
               "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n")
    if ablate:
        _write(card / "runs" / "ablate" / "20260101.jsonl",
               json.dumps({"champion": ablate, "ts": "2026-01-01T00:00:00"},
                          ensure_ascii=False) + "\n")
    if paired:
        _write(card / "runs" / "paired" / "20260101.jsonl",
               json.dumps({"candidate": paired, "status": "improved"},
                          ensure_ascii=False) + "\n")
    if isa_evidence:
        _write(card / "runs" / "isa" / "fixture.json", "{}")
    if knowledge:
        _write(card / "knowledge" / "best_known.json", json.dumps({
            "schema": 1, "card": name,
            "best": {"pub-2048": {"ms": 0.18, "variant": "v-impl"}}},
            ensure_ascii=False))
    if bench_std:
        _write(card / "results" / "bench_std.json", json.dumps({
            "detail": {"card": name, "generated_by": "fixture"},
            "shapes": []}, ensure_ascii=False))
    if report:
        _write(card / "report.md", "# fixture report\n")
    return card


# ---------------------------------------------------------------- 12 类夹具
# 每个夹具 = 「该类的上游产物已就绪、下游产物缺失」。

def _cand(cid="v-impl", variant="v-impl", **kw):
    d = {"id": cid, "direction": "occupancy", "status": "pending", "priority": 1,
         "variant": variant}
    d.update(kw)
    return d


def fix_card(tmp_path):
    """上游：题面 definition.json/workload.jsonl；下游：卡骨架（三件）缺失。"""
    return make_card(tmp_path, skeleton=False, shapes=False, roofline=False,
                     definition=True)


def fix_analyze(tmp_path):
    """上游：卡 + shapes.yaml；下游：roofline.json 缺失。"""
    return make_card(tmp_path, roofline=False)


def fix_direction(tmp_path):
    """上游：roofline.json；下游：candidates.yaml 里没有候选方向。"""
    return make_card(tmp_path)


def fix_implement(tmp_path):
    """上游：候选已登记；下游：变体没实现（不在 _common.VARIANTS）。"""
    return make_card(tmp_path, candidates=[_cand("c-new", "v-new")],
                     variants=("v-impl",))


def fix_ab_test(tmp_path):
    """上游：变体已实现；下游：runs/loop 没有记录。"""
    return make_card(tmp_path, candidates=[_cand()], variants=("v-impl",))


def fix_ablate(tmp_path):
    """上游：冠军记录（ACCEPTED）；下游：runs/ablate 没有归因。"""
    return make_card(tmp_path, candidates=[_cand()], variants=("v-impl",),
                     records=[_record("v-impl")], methods=["m1", "m2"])


def fix_isa(tmp_path):
    """上游：冠军 + 候选声明了 isa_expect；下游：runs/isa 没有证据。"""
    cand = dict(_cand(), isa_expect=["ds_read_b128"],
                isa_target="build/impl.so", isa_kernel="gemm_kernel")
    return make_card(tmp_path, candidates=[cand], variants=("v-impl",),
                     records=[_record("v-impl")], ablate="v-impl")


def fix_paired(tmp_path):
    """上游：有实测记录；下游：runs/paired 没有四轮配对确认（差异在噪声内）。"""
    return make_card(tmp_path, records=[_record(
        "v-impl", decision="INCONCLUSIVE", significant=False)])


def fix_claim(tmp_path):
    """上游：冠军记录；下游：claim 五项没全过（acc_ok=false）。"""
    return make_card(tmp_path, candidates=[_cand()], variants=("v-impl",),
                     records=[_record("v-impl", acc_ok=False, claim_ok=False)],
                     ablate="v-impl")


def fix_promote(tmp_path):
    """上游：claim PASS 的冠军；下游：还没晋升（defaults.base 是别人）。"""
    return make_card(tmp_path, candidates=[_cand()], variants=("v-impl",),
                     records=[_record("v-impl")], ablate="v-impl",
                     base="old-base")


def fix_deliver(tmp_path):
    """上游：冠军 + 已晋升；下游：results/bench_std.json + report.md 缺失。"""
    return make_card(tmp_path, candidates=[_cand()], variants=("v-impl",),
                     records=[_record("v-impl")], ablate="v-impl",
                     base="v-impl")


def fix_sediment(tmp_path):
    """上游：冠军 + 交付物齐；下游：knowledge/best_known.json 缺失。"""
    return make_card(tmp_path, candidates=[_cand()], variants=("v-impl",),
                     records=[_record("v-impl")], ablate="v-impl",
                     base="v-impl", bench_std=True, report=True)


STAGE_BUILDERS = {
    "card": fix_card, "analyze": fix_analyze, "direction": fix_direction,
    "implement": fix_implement, "ab_test": fix_ab_test, "ablate": fix_ablate,
    "isa": fix_isa, "paired": fix_paired, "claim": fix_claim,
    "promote": fix_promote, "deliver": fix_deliver, "sediment": fix_sediment,
}


# =====================================================================
# 1. 12 类：每类一条「上游就绪、下游缺失 → task_type 正确」
# =====================================================================

def test_task_types_are_twelve():
    """防回归：12 类少了/改名了（文档与代码两处漂移的第一道闸）。"""
    assert len(ns.TASK_TYPES) == 12, ns.TASK_TYPES
    assert set(ns.TASK_TYPES) == set(STAGE_BUILDERS), \
        "夹具覆盖的 task_type 与 TASK_TYPES 不一致"


@pytest.mark.parametrize("tt", ns.TASK_TYPES)
def test_each_task_type(tmp_path, tt):
    """上游产物就绪、下游产物缺失 → 必须判成该类（不许跳到后面）。"""
    card = STAGE_BUILDERS[tt](tmp_path)
    plan = ns.plan_next(card)
    assert plan["task_type"] == tt, (tt, plan)
    # 老字段向后兼容：action 是 task_type 的兼容别名（新类同名）。
    assert plan["action"] == ns.ACTION_ALIAS.get(tt, tt), plan
    assert plan["why"], "没有 why 的判定等于没判"
    # 每类都要声明上下游（ARCH §3 的核心：产物关联要机器可检）。
    assert plan["upstream"], "%s 没声明 upstream" % tt
    assert plan["downstream"], "%s 没声明 downstream" % tt
    assert plan["blocked_by"] == [], (tt, plan["blocked_by"])


# =====================================================================
# 2. 上游缺失 → blocked_by 非空（不能跳步）
# =====================================================================

def test_blocked_by_nonempty_when_task_definition_missing(tmp_path):
    """card 的上游是题面：没有 definition.json/workload.jsonl → 不可达。"""
    card = make_card(tmp_path, skeleton=False, shapes=False, roofline=False)
    plan = ns.plan_next(card)
    assert plan["task_type"] == "card", plan
    assert plan["blocked_by"], plan


def test_blocked_by_nonempty_when_shape_input_missing(tmp_path):
    """analyze 的上游是 shapes.yaml：没有形状输入（但有题面）→ 不可达。"""
    card = make_card(tmp_path, roofline=False, shapes=False, definition=True)
    plan = ns.plan_next(card)
    assert plan["task_type"] == "analyze", plan
    assert plan["blocked_by"], plan


def test_analyze_refuses_measured_layer(tmp_path):
    """layer=measured 是「还没分析」—— 未知不许猜，禁止往下走（ARCH §3 ②）。"""
    card = make_card(tmp_path, roofline_layer="measured")
    plan = ns.plan_next(card)
    assert plan["task_type"] == "analyze", plan
    assert plan["blocked_by"], "layer=measured 没标成不可达"


# =====================================================================
# 3. 老字段向后兼容（action/why/cmd 不能删）
# =====================================================================

def test_legacy_fields_kept(tmp_path):
    card = fix_ab_test(tmp_path)
    plan = ns.plan_next(card)
    for k in ("action", "why", "cmd", "detail", "n_records", "n_claimable",
              "n_pending", "n_proposed", "n_refuted"):
        assert k in plan, "老字段 %r 被删了" % k
    assert plan["action"] == "run"          # ab_test 的老名字


def test_iso_legacy_actions(tmp_path):
    """direction 沿用老名字 explore、deliver 沿用老名字 report。"""
    p1 = ns.plan_next(fix_direction(tmp_path / "a"))
    assert p1["action"] == "explore" and p1["task_type"] == "direction"
    p2 = ns.plan_next(fix_deliver(tmp_path / "b"))
    assert p2["action"] == "report" and p2["task_type"] == "deliver"


# =====================================================================
# 4. cmd 可直接执行（至少 --help 不报错）
# =====================================================================

_EXEC_SKIP = {"implement"}     # implement 的 cmd 是「编辑 _common.py」，不是 shell 命令


@pytest.mark.parametrize("tt", [t for t in ns.TASK_TYPES if t not in _EXEC_SKIP])
def test_cmd_is_executable(tmp_path, tt):
    """`cmd` 必须能直接复制执行：解释器存在、参数合法（--help 退出码 0）。"""
    card = STAGE_BUILDERS[tt](tmp_path)
    plan = ns.plan_next(card)
    assert plan["task_type"] == tt, plan
    cmd = plan["cmd"]
    toks = shlex.split(cmd)
    assert toks[0] in ("python3", "python"), "cmd 不是可直接执行的命令：%r" % cmd
    proc = subprocess.run(toks + ["--help"], cwd=str(REPO),
                          capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, (
        "%s 的 cmd 跑 --help 就失败了：%r\nstdout=%s\nstderr=%s"
        % (tt, cmd, proc.stdout[-400:], proc.stderr[-400:]))


def test_implement_cmd_points_at_common(tmp_path):
    """implement 唯一必须模型动手：cmd 必须指向 _common.py 的 VARIANTS。"""
    plan = ns.plan_next(fix_implement(tmp_path))
    assert "_common.py" in plan["cmd"] and "VARIANTS" in plan["cmd"], plan["cmd"]


# =====================================================================
# 5. 变异验证：删掉某一类 → 测试必须红
# =====================================================================

def _mutant_module(name, text):
    """把改过的源码当模块跑（__file__ 指向真文件，_REPO/_LOOP_PY 才能解析对）。"""
    mod = types.ModuleType(name)
    mod.__file__ = str(NS_PATH)
    sys.modules[name] = mod
    exec(compile(text, str(NS_PATH), "exec"), mod.__dict__)
    return mod


def _mutate(src, old, new):
    assert old in src, "变异锚点不存在（nextstep.py 改了？）：%r" % old
    return src.replace(old, new, 1)


def test_mutation_delete_ablate_branch_turns_red(tmp_path):
    """变异①：把 ablate 分支的触发条件改成永不成立 → 判定必须不再是 ablate。

    证明「删掉某一类 → 本文件的 test_each_task_type[ablate] 会红」，
    而不是断言恒真。
    """
    src = NS_PATH.read_text(encoding="utf-8")
    text = _mutate(src, '        if not ab["done"]:',
                   '        if False and not ab["done"]:')
    mut = _mutant_module("_mut_nextstep_ablate", text)
    plan = mut.plan_next(fix_ablate(tmp_path))
    assert plan["task_type"] != "ablate", (
        "删掉 ablate 分支后仍然判成 ablate —— 用例抓不住回归：%r" % plan)


def test_mutation_delete_analyze_gate_turns_red(tmp_path):
    """变异②：把 analyze 闸门删掉 → 缺 roofline 的卡会被直接放行到后续分支。"""
    src = NS_PATH.read_text(encoding="utf-8")
    text = _mutate(src, '    if not rs["done"]:',
                   '    if False and not rs["done"]:')
    mut = _mutant_module("_mut_nextstep_analyze", text)
    plan = mut.plan_next(fix_analyze(tmp_path))
    assert plan["task_type"] != "analyze", (
        "删掉 analyze 闸门后仍然判成 analyze —— 用例抓不住回归：%r" % plan)


# =====================================================================
# 6. `loop.py do`（收口命令）：打印/执行/防递归
# =====================================================================

loop = _load("_t12_loop", LOOP_PATH)


def _fake_plan(cmd, task_type="ab_test", action="run"):
    return {"card": "op-fake", "task_type": task_type, "action": action,
            "why": "夹具判定", "cmd": cmd, "upstream": ["op-fake/_common.py"],
            "downstream": ["op-fake/runs/loop/*.jsonl"], "blocked_by": [],
            "n_records": 0, "n_claimable": 0, "n_pending": 1, "n_proposed": 0,
            "n_refuted": 0, "detail": {}}


@contextlib.contextmanager
def _patched_nextstep(plan):
    nsmod = loop._nextstep()
    old = nsmod.plan_next
    nsmod.plan_next = lambda card: dict(plan)
    try:
        yield nsmod
    finally:
        nsmod.plan_next = old


def _run_do(card, *, do_exec, json_out=True):
    """调 loop._cmd_do 并抓 stdout 的契约行。"""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = loop._cmd_do(SimpleNamespace(card=card, do_exec=do_exec,
                                          json_out=json_out))
    lines = [x for x in buf.getvalue().splitlines() if x.strip().startswith("{")]
    doc = json.loads(lines[-1]) if lines else None
    return rc, doc, buf.getvalue()


def test_do_default_only_prints(tmp_path):
    """`do --json` 默认只判定不执行（executed=false，rc=0；命令没有被跑）。"""
    card = fix_ab_test(tmp_path)
    marker = tmp_path / "should_not_run.txt"
    cmd = "python3 -c \"open(%r,'w').write('ran')\"" % str(marker)
    with _patched_nextstep(_fake_plan(cmd)):
        rc, doc, out = _run_do(card, do_exec=False)
    assert rc == 0, out
    assert doc["executed"] is False and doc["rc"] is None, doc
    assert doc["task_type"] == "ab_test", doc
    assert not marker.exists(), "没加 --exec 却执行了命令"


def test_do_exec_really_runs(tmp_path):
    """`do --exec` 真的执行 cmd，并把子进程退出码透传。"""
    marker = tmp_path / "ran.txt"
    card = fix_ab_test(tmp_path / "card")
    cmd = "python3 -c \"open(%r,'w').write('ok')\"" % str(marker)
    with _patched_nextstep(_fake_plan(cmd)):
        rc, doc, out = _run_do(card, do_exec=True)
    assert rc == 0, out
    assert doc["executed"] is True and doc["rc"] == 0, doc
    assert marker.read_text() == "ok", "do --exec 没真的执行命令"


def test_do_exec_refuses_recursion_into_next_or_do(tmp_path):
    """防递归①：cmd 里再调 loop.py next/do（协调器调协调器）→ 拒绝执行。"""
    card = fix_ab_test(tmp_path / "card")
    for sub in ("next", "do"):
        cmd = "python3 -I %s -C %s %s --json" % (LOOP_PATH, card, sub)
        with _patched_nextstep(_fake_plan(cmd)):
            rc, doc, out = _run_do(card, do_exec=True)
        assert rc == 2, (sub, rc, out)
        assert doc["executed"] is False and doc["refused"], doc
        assert "成环" in doc["refused"] or "协调器" in doc["refused"], doc


def test_do_exec_refuses_non_shell_cmd(tmp_path):
    """implement 的「编辑 _common.py」不是 shell 命令 → --exec 只打印不代跑。"""
    card = fix_implement(tmp_path)
    plan = _fake_plan("编辑 %s/_common.py：把 v-new 加进 VARIANTS" % card,
                      task_type="implement", action="implement")
    with _patched_nextstep(plan):
        rc, doc, out = _run_do(card, do_exec=True)
    assert rc == 2 and doc["executed"] is False, (rc, doc, out)
    assert "不是一条 shell 命令" in doc["refused"], doc


def test_do_exec_depth_guard(tmp_path, monkeypatch):
    """防递归②：子进程环境里的 TOOKIT_LOOP_DO_DEPTH 让重入的 do 拒绝执行。"""
    card = fix_ab_test(tmp_path / "card")
    marker = tmp_path / "nested.txt"
    cmd = "python3 -c \"open(%r,'w').write('x')\"" % str(marker)
    monkeypatch.setenv("TOOKIT_LOOP_DO_DEPTH", "1")
    with _patched_nextstep(_fake_plan(cmd)):
        rc, doc, out = _run_do(card, do_exec=True)
    assert rc == 2 and doc["executed"] is False, (rc, doc, out)
    assert "重入" in (doc["refused"] or ""), doc
    assert not marker.exists(), "深度守卫失效：嵌套 do 真执行了"


def test_do_cli_runs_on_real_card(tmp_path):
    """验收口径：`loop.py -C <卡> do --json` 在真卡上能跑、输出契约行。"""
    real = REPO / "Plugins" / "ops" / "skills" / "op-moe-layer-l1"
    if not (real / "candidates.yaml").is_file():
        pytest.skip("仓库里没有 op-moe-layer-l1（精简部署）")
    proc = subprocess.run(
        [sys.executable, "-I", str(LOOP_PATH), "-C", str(real), "do", "--json"],
        cwd=str(REPO), capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, (proc.stdout[-500:], proc.stderr[-500:])
    lines = [x for x in proc.stdout.splitlines() if x.strip().startswith("{")]
    assert lines, "do --json 没给契约行：%r" % proc.stdout[-500:]
    doc = json.loads(lines[-1])
    assert doc["action"] == "do" and doc["task_type"], doc
    assert doc["executed"] is False, doc
