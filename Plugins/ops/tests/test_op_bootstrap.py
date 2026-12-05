#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""scripts/op_bootstrap.py 的测试：新算子冷启动。

缺口：已有卡的链路是通的（roofline → lang_select → advance），
但**新来的算子第一环就断**——derive.py 只认 sparse-mla，没有建卡入口，
卡片 schema 有 20+ 字段且 additionalProperties=false。

本文件守的核心命题：**bootstrap 算出的 bytes 必须是分母，算错就是结论反。**
所以反向用例全部围绕「什么情况下 bytes 会算错」。
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

from _case_matrix import run_unittest_cases, run_class_cases, run_function_cases

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts" / "op_bootstrap.py"


def _load():
    spec = importlib.util.spec_from_file_location("_bootstrap_t", str(SCRIPT))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


B = _load()


def _case_test_selftest_passes():
    assert B.selftest() == 0


# ---------------------------------------------------------------- bytes 是分母

def _case_test_two_reads_one_write():
    """正向：2 读 1 写 = 3 × M×H×2B。**这是分母**，算错方向就反。"""
    r = B.generate("t1", "t", "elementwise", "y = a + b", "M=1024,H=4096",
                   "a:bf16[M,H], b:bf16[M,H]", "y:bf16[M,H]",
                   "elementwise-2in", write=False)
    assert abs(r["bytes_mb"] - 25.166) < 0.01
    kinds = [d["kind"] for d in r["detail"]]
    assert kinds.count("read") == 2 and kinds.count("write") == 1


def _case_test_missing_dim_is_rejected():
    """**反向**：维度名不在 shape 里必须拒。

    否则 `x:bf16[M,H]` 在 shape={M} 下只乘 M，bytes 少一个数量级，
    分母错 → 结论方向反（本仓已复现多次）。
    """
    with pytest.raises(ValueError, match="不在形状"):
        B.generate("t2", "t", "elementwise", "y=x", "M=1024",
                   "x:bf16[M,H]", "y:bf16[M,H]", "elementwise", write=False)


def _case_test_gemm_pattern_produces_no_bytes():
    """正向：GEMM 不吃 bytes 分母（由 FLOPs 约束）。"""
    r = B.generate("t3", "t", "gemm", "C=A@B", "M=1024,N=1024,K=1024",
                   "A:bf16[M,K], B:bf16[K,N]", "C:bf16[M,N]", "gemm", write=False)
    assert r["bytes_mb"] is None


# ---------------------------------------------------------------- 复合算子

def _case_test_composite_operator_rejected():
    """**核心**：含矩阵乘的 math 不许用 elementwise pattern。

    实测场景：「add + RMSNorm + SwiGLU」既有 elementwise（x+r）、又有归约
    （rmsnorm）、又有两个 GEMM。硬套 elementwise 只算到 201MB，
    漏掉 FLOPs 主导的部分 —— 分母只有一半。
    """
    with pytest.raises(ValueError, match="矩阵乘"):
        B.generate("t4", "t", "activation",
                   "h = rmsnorm(x+residual); y = silu(h @ Wg) * (h @ Wu)",
                   "M=8192,H=4096", "x:bf16[M,H]", "y:bf16[M,H]",
                   "elementwise-2in", write=False)


def _case_test_multi_mechanism_math_rejected():
    """**反向**：math 里三个以上不同机制 ⇒ 多半是复合算子，该拆。"""
    with pytest.raises(ValueError, match="复合算子"):
        B.generate("t5", "t", "activation",
                   "rmsnorm then softmax then topk then reduce",
                   "M=8,H=8", "x:bf16[M,H]", "y:bf16[M,H]",
                   "elementwise", write=False)


def _case_test_family_pattern_mismatch_rejected():
    """**反向**：family 与访问模式不匹配 ⇒ 分母大概率错，拒。"""
    with pytest.raises(ValueError, match="不匹配"):
        B.generate("t6", "t", "gemm", "y=A@B", "M=1024,N=1024,K=1024",
                   "A:bf16[M,K], B:bf16[K,N]", "C:bf16[M,N]",
                   "elementwise", write=False)


# ---------------------------------------------------------------- 不覆盖 / 不猜

def _case_test_refuses_to_overwrite_existing_card():
    """**反向**：bootstrap 不覆盖既有卡 —— 那会毁掉已有实测证据。"""
    with pytest.raises(ValueError, match="已存在"):
        B.generate("rmsnorm-fused", "t", "norm", "y=x", "M=8,H=8",
                   "x:bf16[M,H]", "y:bf16[M,H]", "reduce", write=True)


def _case_test_generated_common_does_not_fake_reference():
    """**核心**：生成的 reference 必须是显式 NotImplementedError。

    参考实现是正确性的唯一锚。猜一个能让整个门禁「通过」一个算错的实现
    —— 因为两边都错。宁可让它跑不了。
    """
    src = B.build_common("t7", [{"name": "x", "dtype": "bf16", "dims": ["M"]}],
                         "y = x")
    assert "NotImplementedError" in src
    assert "正确性的唯一锚" in src


def _case_test_parse_io_handles_commas_inside_brackets():
    """**反向**：`x:bf16[M,H], y:bf16[M,H]` 不能按逗号切分（M,H 里也有逗号）。"""
    out = B.parse_io("x:bf16[M,H], y:bf16[M,H]")
    assert len(out) == 2, out
    assert out[0]["dims"] == ["M", "H"], out[0]
    assert out[1]["name"] == "y", out[1]


# ---------------------------------------------------------------- 建出来就得过仓库级校验
#
# 2026-11-27 实测：第一张 bootstrap 卡（op-gated-add）建出来之后，全仓测试
# 从 13 failed 变成 27 failed —— 多出来的 14 个红**全是仓库级一致性用例**，
# 因为「能进 loop.py status」不等于「仓库认这张卡」。
# 下面每一条都对着一个真实红过的用例，反向钉住「产物清单不许再缩水」。

def _card():
    return B.generate("tcard", "t", "elementwise", "y = x + gate * s",
                      "M=8,H=8", "x:bf16[M,H], gate:bf16[M,H]",
                      "y:bf16[M,H]", "elementwise-2in", write=False)["card"]


def _case_test_card_semantics_are_schema_clean():
    """对着 validate.py 的 E36：semantics 只认五个键，traffic_passes 是 mapping。

    第一版生成的是 `{inputs, outputs, mutates, traffic_passes: 3, note}` ——
    四个错误一次报齐（未知字段两个、traffic_passes 类型错、formula 缺失）。
    """
    sem = _card()["semantics"]
    assert set(sem) <= {"formula", "inputs", "outputs", "traffic_passes",
                        "mutates_inputs"}, sem
    assert isinstance(sem["formula"], str) and sem["formula"].strip()
    tp = sem["traffic_passes"]
    assert isinstance(tp, dict), tp
    assert isinstance(tp["reads"], int) and tp["reads"] > 0
    assert isinstance(tp["writes"], int) and tp["writes"] > 0
    # E36 的核心判据：「产出几个」必须等于「写几份」（201MB vs 268MB 的来源）
    assert tp["writes"] == len(sem["outputs"]), sem
    assert tp["passes"] == tp["reads"] + tp["writes"], tp


def _case_test_card_gemm_semantics_still_has_positive_passes():
    """**反向**：GEMM 的 PATTERNS 是 r=0/w=0，直接抄进 semantics 会撞 E36。

    「不吃 bytes 分母」是 DRAM 口径，不等于「不读不写」——
    语义上仍然读 A、读 B、写 C。
    """
    card = B.generate("tgemm", "t", "gemm", "C=A@B", "M=8,N=8,K=8",
                      "A:bf16[M,K], B:bf16[K,N]", "C:bf16[M,N]",
                      "gemm", write=False)["card"]
    tp = card["semantics"]["traffic_passes"]
    assert tp["reads"] >= 1 and tp["writes"] == 1, tp


def _case_test_card_has_nonempty_variants_with_role():
    """对着 validate.py 的 E6（variants 必须非空）+ E28a（每条都要 role）。"""
    vs = _card()["variants"]
    assert isinstance(vs, list) and vs, vs
    for v in vs:
        assert v.get("role"), v
        for f in ("repo", "file_hint", "tier"):
            assert v.get(f), (f, v)


def _case_test_card_has_baseline_ref():
    """对着 test_baseline_ref 三条 + validate E28b。

    新建卡只可能有 ref-heavy（role=correctness_only），而 baseline-policy.yaml
    既排除 correctness_only、也把 ref-heavy 列进 forbidden_impl_patterns ——
    所以**合法状态是 no_baseline_reason**，不是编一个假基准。
    """
    br = _card()["baseline_ref"]
    assert isinstance(br, dict) and br, br
    assert br.get("no_baseline_reason"), br
    assert "ref-heavy" in str(br["no_baseline_reason"]), br


def _case_test_card_yaml_has_ratio_null_when_unmeasured():
    """对着 test_atlas_content::test_no_fabricated_ratio（按文本匹配，故意）。"""
    import yaml
    text = yaml.safe_dump(_card(), allow_unicode=True, sort_keys=False)
    assert re.search(r"(?m)^  status: none", text), text
    assert re.search(r"(?m)^  ratio: null", text), text


def _case_test_generated_ab_runs_preflight_by_default():
    """对着 test_entry_contract::test_every_bench_runs_preflight_by_default。

    它匹配的是**字面量** `if not a.skip_preflight:`，所以这里也按字面量守。
    """
    src = B.build_ab_py()
    for need in ("bench_preflight", "skip_preflight", "if not a.skip_preflight:"):
        assert need in src, "ab.py 缺 %r" % need
    compile(src, "<ab.py>", "exec")          # 注入后必须还是合法 Python


def _case_test_generated_candidates_mark_prose_expect_low_confidence():
    """对着 check_expect.py：expect 是散文时必须标 expect_confidence: low。"""
    cands = B.build_candidates_yaml("t", "elementwise-2in", 1.0)["candidates"]
    assert cands, cands
    for c in cands:
        assert c.get("expect"), c
        assert c.get("expect_confidence") == "low", c
        assert c.get("expect_basis"), c


def test_register_fills_registry_and_ops_entry(tmp_path):
    """对着 test_card_sync + test_doc_links::test_every_card_is_registered。

    只登记卡、不动别的位置：registry 里多一条、ops/SKILL.md 表格里多一行。
    """
    reg = tmp_path / "registry.json"
    reg.write_text(json.dumps({"schema_version": 1, "updated": "x",
                               "ops": [{"name": "other", "path": "p",
                                        "status": "draft"}]},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    entry = tmp_path / "SKILL.md"
    entry.write_text("| `op-other` | `draft` | 别的卡 |\n\n## 六、别的段\n",
                     encoding="utf-8")
    atlas = tmp_path / "atlas"
    atlas.mkdir()
    marker = tmp_path / "index_called"
    (atlas / "sync_index.py").write_text(
        "from pathlib import Path\n"
        "Path(%r).write_text('1', encoding='utf-8')\n" % str(marker),
        encoding="utf-8")

    card = _card()
    card["id"] = "tcard"
    probs = B.register(card, skill_variants=[{"name": "ref-heavy"}],
                       registry=reg, entry=entry, atlas=atlas)
    assert probs == [], probs

    ops = json.loads(reg.read_text(encoding="utf-8"))["ops"]
    assert [o["name"] for o in ops] == ["other", "tcard"], ops
    assert ops[1]["path"] == "Plugins/ops/skills/op-tcard"
    assert ops[1]["status"] == "draft"
    assert ops[1]["variants"] == ["ref-heavy"]

    text = entry.read_text(encoding="utf-8")
    assert "| `op-tcard` | `draft` |" in text
    assert text.index("op-other") < text.index("op-tcard"), "新行必须插在表内"
    assert text.index("op-tcard") < text.index("## 六"), "新行不许掉到表格外"
    assert marker.is_file(), "没有调用 sync_index.py"


def test_register_is_idempotent(tmp_path):
    """跑两次不许写出第二份 —— 否则每建一次卡就是两行重复。"""
    reg = tmp_path / "registry.json"
    reg.write_text(json.dumps({"schema_version": 1, "updated": "x", "ops": []},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    entry = tmp_path / "SKILL.md"
    entry.write_text("| `op-other` | `draft` | x |\n", encoding="utf-8")
    atlas = tmp_path / "atlas"
    atlas.mkdir()
    (atlas / "sync_index.py").write_text("pass\n", encoding="utf-8")
    card = _card()
    card["id"] = "tcard"
    for _ in range(2):
        B.register(card, skill_variants=[{"name": "ref-heavy"}],
                   registry=reg, entry=entry, atlas=atlas)
    ops = json.loads(reg.read_text(encoding="utf-8"))["ops"]
    assert [o["name"] for o in ops] == ["tcard"], ops
    assert entry.read_text(encoding="utf-8").count("op-tcard") == 1, entry.read_text()


# --------------------------------------------------- 从题面建卡（DISPATCH27）
def _task_dir(tmp_path, uuids=("pub-2048", "pub-4096")):
    """造一个最小 opbench 题面：两个 uuid，M 是变量，H/I/E 是常量。"""
    d = tmp_path / "task-x"
    d.mkdir()
    (d / "definition.json").write_text(json.dumps({
        "id": "task-x", "family": "moe",
        "axes": {"M": {"type": "var", "domain": {"values": [2048, 4096]}},
                 "H": {"type": "const", "value": 1024},
                 "I": {"type": "const", "value": 512},
                 "E": {"type": "const", "value": 8}},
        "inputs": {"x": {"shape": ["M", "H"], "dtype": "bfloat16"},
                   "w1": {"shape": ["E", "I", "H"], "dtype": "bfloat16"}},
        "outputs": {"y": {"shape": ["M", "H"], "dtype": "bfloat16"}},
    }, ensure_ascii=False), encoding="utf-8")
    rows = [{"uuid": u, "axes": {"M": 2048 if "2048" in u else 4096}}
            for u in uuids]
    (d / "workload.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return d


def test_from_task_shapes_are_literal_uuids(tmp_path):
    """uuid 必须逐字来自题面：交付物按 shapes 名出 uuid，改一个字就判无效。"""
    B = _load()
    d = _task_dir(tmp_path)
    t = B.read_task(str(d))
    assert set(t["shapes"]) == {"pub-2048", "pub-4096"}
    # 常量维必须合并进每一档
    assert t["shapes"]["pub-4096"] == {"M": 4096, "H": 1024, "I": 512, "E": 8}
    assert "x:bfloat16[M,H]" in t["inputs_text"]
    assert "y:bfloat16[M,H]" in t["outputs_text"]


def test_from_task_follows_workload_mutation(tmp_path):
    """改题面的 uuid，建卡结果必须跟着变 —— 证明它真在读题面，不是硬编码。"""
    B = _load()
    d = _task_dir(tmp_path, uuids=("pub-2048-MUT",))
    t = B.read_task(str(d))
    assert list(t["shapes"]) == ["pub-2048-MUT"]
    assert "pub-2048" not in t["shapes"]


def _case_test_layer_floor_separates_launch_and_bytes():
    """层的下限要把 launch 与字节分开报：否则 agent 不知道先动哪个。"""
    B = _load()
    segs = B.parse_segments("gate:reduce,gemm_up:gemm,gemm_down:gemm")
    lf = B.layer_floor(segs, bytes_mb=25.0)
    assert lf["n_segments"] == 3
    assert lf["launch_component_us"] == pytest.approx(3 * B.LAUNCH_COST_US)
    assert lf["byte_component_us"] > 0
    assert "launch 主导" in lf["note"]
    assert lf["floor_us"] == pytest.approx(
        lf["launch_component_us"] + lf["byte_component_us"], abs=0.2)


def test_layer_floor_without_segments_is_null_not_zero(tmp_path):
    """没声明分段就不给数：null + why，不许静默 0。"""
    B = _load()
    d = _task_dir(tmp_path)
    t = B.read_task(str(d))
    r = B.generate("zz-noseg", "t", "moe", t["math"], t["shape_text"],
                   t["inputs_text"], t["outputs_text"], "layer",
                   write=False, do_register=False, shapes=t["shapes"])
    assert r["layer_floor"]["floor_us"] is None
    assert "reason" in r["layer_floor"]

# ─────────────────────────────────────────── 生成器与消费方的词表一致性（2026-12-04）
#
# 真断链：bootstrap 建的卡 `directions` 只有 `baseline`，而 `explore` 出的候选
# 用 `occupancy` / `memory-path` 这类 attacks → `loop.py run` 逐条拒：
#   「候选 X 的 direction=occupancy 不在 directions 段里（拼错？）」
# 于是「新卡冷启动 → 探索 → 开跑」这条链在新卡上**永远走不到 run**。
# 根因与 `raise-parallelism` / `methods:` 孤儿契约同构：**生成器产的东西消费方不认**。
#
# 这里不是验「有没有加两行」，是验**两个真源对得上**：
#   bootstrap 预置的方向 ⊆ `surfaces.yaml`（唯一真源）的 id 集合。

SURFACES = REPO / "Plugins" / "ops" / "skills" / "auto-iteration" / "references" / "surfaces.yaml"


def _surface_ids():
    import yaml
    doc = yaml.safe_load(SURFACES.read_text(encoding="utf-8"))
    return {m["id"] for m in doc if isinstance(m, dict) and m.get("id")}


def _case_test_bootstrap_directions_are_in_surfaces_vocabulary():
    """预置方向必须**全部**来自 surfaces.yaml —— 不许自造词。"""
    vocab = _surface_ids()
    assert vocab, "surfaces.yaml 读不出 id，夹具失效"
    for pattern in B._METHODS_BY_PATTERN:
        got = B.build_candidates_yaml("t", pattern, 1.0)["directions"]
        ids = [d["id"] for d in got]
        invented = sorted(set(ids) - vocab - {"baseline"})
        assert not invented, (
            "%s 预置了 surfaces.yaml 里没有的方向 %r —— 这正是 loop.py 拒跑的原因"
            "（真源词表：%s）" % (pattern, invented, sorted(vocab)))


def _case_test_bootstrap_directions_cover_at_least_two_attacks():
    """每个模式至少预置 2 个真攻击面（+ baseline 校准）= 3 条。

    为什么是 2：`ablate` 的 preflight 要求方法数 ≥2 才可信；方向预算也按
    「每个方向 2 次证伪」发额度，只给 1 个方向等于一上手就撞墙。
    """
    for pattern in B._METHODS_BY_PATTERN:
        got = B.build_candidates_yaml("t", pattern, 1.0)["directions"]
        real = [d for d in got if d["id"] != "baseline"]
        assert len(real) >= 2, (pattern, [d["id"] for d in got])
        assert all(str(d.get("statement") or "").strip() for d in got), (
            "%s 的方向缺人读说明（预算/派题时看不到这个面是什么）" % pattern)


def _case_test_every_generated_candidate_direction_is_registered():
    """消费方契约：候选的 `direction` 必须在该卡自己的 `directions` 段里。

    这条是 `loop.py run` 的硬校验（不是建议）。生成器必须自洽 ——
    否则 bootstrap 产出的卡第一次 run 就红。
    """
    for pattern in ("elementwise", "elementwise-2in", "reduce", "gather",
                    "gemm", "layer"):
        doc = B.build_candidates_yaml("t", pattern, 1.0)
        have = {d["id"] for d in doc["directions"]}
        for c in doc["candidates"]:
            assert c["direction"] in have, (pattern, c["id"], c["direction"], have)


def _case_test_unknown_pattern_still_gets_valid_directions():
    """未知访问模式 → 回落 `layer` 那套；回落集也必须是真词表内的。"""
    vocab = _surface_ids()
    got = B.build_candidates_yaml("t", "no-such-pattern", 1.0)["directions"]
    ids = [d["id"] for d in got]
    assert len([i for i in ids if i != "baseline"]) >= 2, ids
    assert not (set(ids) - vocab - {"baseline"}), ids


def test_module_cases():
    run_function_cases([
        ("test_selftest_passes", _case_test_selftest_passes),
        ("test_two_reads_one_write", _case_test_two_reads_one_write),
        ("test_missing_dim_is_rejected", _case_test_missing_dim_is_rejected),
        ("test_gemm_pattern_produces_no_bytes", _case_test_gemm_pattern_produces_no_bytes),
        ("test_composite_operator_rejected", _case_test_composite_operator_rejected),
        ("test_multi_mechanism_math_rejected", _case_test_multi_mechanism_math_rejected),
        ("test_family_pattern_mismatch_rejected", _case_test_family_pattern_mismatch_rejected),
        ("test_refuses_to_overwrite_existing_card", _case_test_refuses_to_overwrite_existing_card),
        ("test_generated_common_does_not_fake_reference", _case_test_generated_common_does_not_fake_reference),
        ("test_parse_io_handles_commas_inside_brackets", _case_test_parse_io_handles_commas_inside_brackets),
        ("test_card_semantics_are_schema_clean", _case_test_card_semantics_are_schema_clean),
        ("test_card_gemm_semantics_still_has_positive_passes", _case_test_card_gemm_semantics_still_has_positive_passes),
        ("test_card_has_nonempty_variants_with_role", _case_test_card_has_nonempty_variants_with_role),
        ("test_card_has_baseline_ref", _case_test_card_has_baseline_ref),
        ("test_card_yaml_has_ratio_null_when_unmeasured", _case_test_card_yaml_has_ratio_null_when_unmeasured),
        ("test_generated_ab_runs_preflight_by_default", _case_test_generated_ab_runs_preflight_by_default),
        ("test_generated_candidates_mark_prose_expect_low_confidence", _case_test_generated_candidates_mark_prose_expect_low_confidence),
        ("test_layer_floor_separates_launch_and_bytes", _case_test_layer_floor_separates_launch_and_bytes),
        ("test_bootstrap_directions_are_in_surfaces_vocabulary", _case_test_bootstrap_directions_are_in_surfaces_vocabulary),
        ("test_bootstrap_directions_cover_at_least_two_attacks", _case_test_bootstrap_directions_cover_at_least_two_attacks),
        ("test_every_generated_candidate_direction_is_registered", _case_test_every_generated_candidate_direction_is_registered),
        ("test_unknown_pattern_still_gets_valid_directions", _case_test_unknown_pattern_still_gets_valid_directions),
    ])
