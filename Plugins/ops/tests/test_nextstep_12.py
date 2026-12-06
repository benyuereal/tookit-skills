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
import yaml

REPO = Path(__file__).resolve().parents[3]
ENGINE = REPO / "Plugins" / "ops" / "engine"
NS_PATH = ENGINE / "nextstep.py"
LOOP_PATH = ENGINE / "loop.py"

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod
ns = _load("_ns_test12", NS_PATH)

def _write(p: Path, text: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p

def _yaml(doc) -> str:
    import yaml
    return yaml.safe_dump(doc, allow_unicode=True, sort_keys=False)

def _record(tag, *, decision="ACCEPTED_BITEXACT", cand_ms=0.18, base_ms=0.30,
            significant=True, acc_ok=True, claim_ok=True, **kw):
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

def _cand(cid="v-impl", variant="v-impl", **kw):
    d = {"id": cid, "direction": "occupancy", "status": "pending", "priority": 1,
         "variant": variant,
         "cost_account": {"saves": "夹具：省一次访存", "adds": "夹具：无",
                          "fits": "夹具：放得下", "verdict": "net_positive",
                          "basis": "夹具构造，非实测"},
         "change_scope": "夹具：只改 %s 一处" % variant,
         "expected_evidence": "runs/loop 里该 tag 的 cand_ms 低于 base",
         "precise_target_evidence": "runs/loop/*.jsonl tag=%s 的 cand_ms 字段" % cid}
    d.update(kw)
    return d

def fix_card(tmp_path):
    return make_card(tmp_path, skeleton=False, shapes=False, roofline=False,
                     definition=True)

def fix_analyze(tmp_path):
    return make_card(tmp_path, roofline=False)

def fix_direction(tmp_path):
    return make_card(tmp_path)

def fix_implement(tmp_path):
    return make_card(tmp_path, candidates=[_cand("c-new", "v-new")],
                     variants=("v-impl",))

def fix_ab_test(tmp_path):
    return make_card(tmp_path, candidates=[_cand()], variants=("v-impl",))

def fix_ablate(tmp_path):
    return make_card(tmp_path, candidates=[_cand()], variants=("v-impl",),
                     records=[_record("v-impl")], methods=["m1", "m2"])

def fix_isa(tmp_path):
    cand = dict(_cand(), isa_expect=["ds_read_b128"],
                isa_target="build/impl.so", isa_kernel="gemm_kernel")
    return make_card(tmp_path, candidates=[cand], variants=("v-impl",),
                     records=[_record("v-impl")], ablate="v-impl")

def fix_paired(tmp_path):
    return make_card(tmp_path, base="v-impl", records=[_record(
        "v-impl", decision="INCONCLUSIVE", significant=False)])

def fix_claim(tmp_path):
    return make_card(tmp_path, candidates=[_cand()], variants=("v-impl",),
                     records=[_record("v-impl", acc_ok=False, claim_ok=False)],
                     ablate="v-impl")

def fix_promote(tmp_path):
    return make_card(tmp_path, candidates=[_cand()], variants=("v-impl",),
                     records=[_record("v-impl")], ablate="v-impl",
                     base="old-base")

def fix_deliver(tmp_path):
    return make_card(tmp_path, candidates=[_cand()], variants=("v-impl",),
                     records=[_record("v-impl")], ablate="v-impl",
                     base="v-impl")

def fix_sediment(tmp_path):
    return make_card(tmp_path, candidates=[_cand()], variants=("v-impl",),
                     records=[_record("v-impl")], ablate="v-impl",
                     base="v-impl", bench_std=True, report=True)
STAGE_BUILDERS = {
    "card": fix_card, "analyze": fix_analyze, "direction": fix_direction,
    "implement": fix_implement, "ab_test": fix_ab_test, "ablate": fix_ablate,
    "isa": fix_isa, "paired": fix_paired, "claim": fix_claim,
    "promote": fix_promote, "deliver": fix_deliver, "sediment": fix_sediment,
}

def test_task_types_are_twelve():
    assert len(ns.TASK_TYPES) == 12, ns.TASK_TYPES
    assert set(ns.TASK_TYPES) == set(STAGE_BUILDERS), \
        "夹具覆盖的 task_type 与 TASK_TYPES 不一致"

@pytest.mark.parametrize("tt", ns.TASK_TYPES)
def test_each_task_type(tmp_path, tt):
    card = STAGE_BUILDERS[tt](tmp_path)
    plan = ns.plan_next(card)
    assert plan["task_type"] == tt, (tt, plan)
    assert plan["action"] == ns.ACTION_ALIAS.get(tt, tt), plan
    assert plan["reason"], "没有 why 的判定等于没判"
    assert plan["upstream"], "%s 没声明 upstream" % tt
    assert plan["downstream"], "%s 没声明 downstream" % tt
    if tt in ("direction", "paired", "analyze"):
        assert isinstance(plan["blocked_by"], list), plan
        if tt in ("direction", "paired") and plan["blocked_by"]:
            assert not (plan.get("cmd") or "").strip(), (
                "%s 声明了做不了（blocked_by=%r）却又给了 cmd —— "
                "fail-closed 的语义就是不给必败命令"
                % (tt, plan["blocked_by"]))
    else:
        assert plan["blocked_by"] == [], (tt, plan["blocked_by"])

def test_blocked_by_nonempty_when_task_definition_missing(tmp_path):
    card = make_card(tmp_path, skeleton=False, shapes=False, roofline=False)
    plan = ns.plan_next(card)
    assert plan["task_type"] == "card", plan
    assert plan["blocked_by"], plan

def test_blocked_by_nonempty_when_shape_input_missing(tmp_path):
    card = make_card(tmp_path, roofline=False, shapes=False, definition=True)
    plan = ns.plan_next(card)
    assert plan["task_type"] == "analyze", plan
    assert plan["blocked_by"], plan

def test_paired_without_base_is_blocked(tmp_path):
    card = make_card(tmp_path, records=[_record(
        "v-impl", decision="INCONCLUSIVE", significant=False)])
    plan = ns.plan_next(card)
    assert plan["task_type"] == "paired", plan
    assert plan["blocked_by"], plan
    assert not (plan.get("cmd") or "").strip(), plan["cmd"]
    assert (plan.get("detail") or {}).get("need"), plan
EXEC_FIRST_TOKENS = ("python3", "python", "sh", "bash")

MANUAL_TT = ("implement", "direction", "paired")

DUAL_SHAPE_TT = ("fix",)

SHELL_TT = tuple(t for t in ns.TASK_TYPES
                 if t not in MANUAL_TT and t not in DUAL_SHAPE_TT)
ARGPARSE_ERROR_MARKERS = (
    "unrecognized arguments",
    "invalid choice",
    "the following arguments are required",
    "no such option",
    "unrecognized option",
    "expected one argument",
    "error: argument",
)

ENGLISH_BUSINESS_MARKERS = (
    "no such file", "not found", "no_champion", "no_methods", "no_record",
    "no changes", "missing", "cannot find", "no card",
)

loop = _load("_t12_loop", LOOP_PATH)
