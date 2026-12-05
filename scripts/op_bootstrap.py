#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""op_bootstrap —— 从「一个算子题目」到「一张能跑的卡」。

## 解决什么问题（冷启动断链）

现在的流程对**已有的卡**是通的：roofline.json → lang_select 判语言 → advance 列候选。
但对**新来的算子**，第一环就断了：

    roofline.json 需要 roofline 分析
      → roofline 分析需要 model（models/*.py）
        → model 需要有人先懂这个算子
    ⇒ 新算子卡在循环的第一环

实测（2026-11-25）：`derive.py` 只认 sparse-mla（参数硬编码）；
`grep "op_card|new_card|建卡" scripts/*.py` = 空；卡片 schema 有 20+ 字段、
`additionalProperties: false` —— 手写必然反复撞 E6。

## 但计算能力其实是通用的

`floor.py` 只要 `bytes_mb` + `pattern` + `t_actual_us` 就能算地板，
不需要专门的 model（实测：`floor.py --card gemm-bf16` 对一张没 roofline 的卡也能算）。
**缺的不是算，是「从题目到这四个数」的入口。**

## 本脚本做四件事

1. **按访问模式分类**，自动算 `bytes_mb` 与 `pattern`
2. **生成最小可跑卡**：atlas 卡 / contract / shapes / candidates / _common / SKILL / variants / bench
3. **把卡登记进仓库**：`data/ops/registry.json`、`Plugins/ops/SKILL.md` 索引表、
   `op-atlas/INDEX.md`（调用 `sync_index.py`）
4. **立刻算第一份 floor**，让语言路由有输入

## 为什么第 3 步必须在建卡时就做（2026-11-27 实测）

第一张 bootstrap 卡（`op-gated-add`）建出来之后，全仓测试从 13 failed 变成
27 failed —— 多出来的 14 个红**全是仓库级一致性用例**：没注册、没
`baseline_ref`、`semantics` 撞 E36、`last_verdict` 缺 `ratio: null`、
`bench/ab.py` 没接 `bench_preflight`……「能进 `loop.py status`」和
「仓库认这张卡」是两件事，只做到前者等于把 14 个红留给下一个人。

**产物清单以「仓库级校验要求什么」为准**，不是以「跑得起来需要什么」为准。

`gaps.md` 例外：它是全局生成物，重算会改写**所有**卡的「连续缺证据批数」
（可能把别人的卡推到「连续 ≥2 批 → 降级 draft」），所以 bootstrap 不碰它，
只在报告里提示。

## 纪律

- **不猜**。题目里给不出的（如参考实现的数学），生成占位符并标 `TODO`，
  同时让 `check_means.py` / 正确性门去拦 —— 不写一个看起来能跑但算错的参考。
- **访问模式决定一切**：它是 bytes 的来源，也是语言路由的依据。
  写错模式会让分母错，而分母错 → 结论方向反（本仓已复现多次）。
"""
import argparse
import os
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ATLAS = REPO / "Plugins/ops/op-atlas"
CARDS = ATLAS / "cards"
SKILLS = REPO / "Plugins/ops/skills"
REGISTRY = REPO / "data/ops/registry.json"
OPS_ENTRY = REPO / "Plugins/ops/SKILL.md"
SYNC_INDEX = ATLAS / "sync_index.py"

# 文本骨架放 scripts/templates/contract.md；本文件只负责拼动态块。
# `-I` 不把脚本目录放进 sys.path（测试还按路径 importlib 加载），这里补一次。
_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.append(str(_SCRIPTS))

from template_render import render as _render_text  # noqa: E402


def _today():
    import datetime
    return datetime.date.today().isoformat()

# 访问模式 → (读几遍输入, 写几遍输出, bw-ladder 档位)
# **这几个数字是 bytes 的唯一来源**，写错就是分母错。
PATTERNS = {
    "elementwise":   {"r": 1, "w": 1, "ladder": "rw_1to1",
                      "note": "逐元素，读一份写一份"},
    "elementwise-2in": {"r": 2, "w": 1, "ladder": "rw_2to1",
                        "note": "两个输入一个输出（如 add）"},
    "reduce":        {"r": 1, "w": 1, "ladder": "rw_1to1",
                      "note": "行内归约，读一份写一份（折扣另计）"},
    "gather":        {"r": 1, "w": 1, "ladder": "rw_1to1",
                      "note": "gather/scatter：搬运算 read+write"},
    "gemm":          {"r": 0, "w": 0, "ladder": None,
                      "note": "GEMM 由 flops 约束，不走 bytes 分母"},
    # 多段组合（MoE 层、融合块）。**不能压成单段**：6 段 3 种访问模式压成
    # 一段会产出一张「单 kernel 形状」的卡，比不建更坏——它看起来权威。
    # 地板由 --segments 的 Σ字节 + 段数×launch 成本给出，两个分量分开报。
    "layer":         {"r": 0, "w": 0, "ladder": None,
                      "note": "多段组合：地板 = Σ段字节 + 段数×launch，不吃单段 bytes 分母"},
}

# 段级 launch 成本（us）：取自 op-moe-gating-curated 的实测归因（~26us/次）。
# 写死在这里是为了可复现；换卡要在报告里显式说明。
LAUNCH_COST_US = 26.0

# family ← → 访问模式的合理对应。写错了要报，不静默接受。
FAMILY_PATTERN = {
    "elementwise": {"elementwise", "elementwise-2in"},
    # activation 也可能带归约：如 norm-act 三合一（rmsnorm 沿 H 归约后再激活）。
    # 规则太窄会误伤真实题目 —— 只把**明显不可能**的组合列为不匹配。
    "activation": {"elementwise", "elementwise-2in", "reduce"},
    "norm": {"reduce", "elementwise-2in"},
    "quant": {"elementwise", "elementwise-2in"},
    "rope": {"elementwise", "elementwise-2in"},
    "kv": {"elementwise", "gather"},
    "moe": {"gather", "gemm", "layer"},
    "gemm": {"gemm", "layer"},
    "attention": {"gemm", "layer"},
    "sampling": {"reduce"},
    "memory": {"gather", "elementwise"},
}


def parse_shape(text):
    """'M=8192,H=4096' → {'M':8192,'H':4096}。

    **支持派生维度**：`I=@H/2` 表示 I 是已解析维度的表达式。
    为什么要它：三合一这类算子里 `I = H/2` 是定义的一部分，
    让人再手填一个数既啰嗦又容易和 H 不一致。
    """
    out = {}
    for kv in str(text).split(","):
        kv = kv.strip()
        if not kv:
            continue
        if "=" not in kv:
            raise ValueError("形状必须写成 NAME=整数，收到 %r" % kv)
        k, v = kv.split("=", 1)
        k, v = k.strip(), v.strip()
        if v.startswith("@"):
            expr = v[1:].replace("/", "//")
            try:
                out[k] = int(eval(expr, {"__builtins__": {}}, dict(out)))   # noqa: S307
            except Exception as e:                                      # noqa: BLE001
                raise ValueError("派生维度 %r=%r 算不出来：%s" % (k, v, e))
            continue
        try:
            out[k] = int(v)
        except ValueError:
            raise ValueError("形状 %r 的值不是整数" % kv)
    if not out:
        raise ValueError("形状为空")
    return out


def parse_io(text):
    """'x:bf16[M,H], y:bf16[M,H]' → [{'name','dtype','dims'}]。"""
    out = []
    # **不能直接按逗号切**：`x:bf16[M,H], y:bf16[M,H]` 里的 `M,H` 也是逗号。
    # 先按 `]` 断句，再补回 —— 张量定义一定以 `]` 结尾。
    raw = str(text)
    parts, buf, depth = [], "", 0
    for ch in raw:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(buf); buf = ""
        else:
            buf += ch
    if buf.strip():
        parts.append(buf)
    for item in parts:
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError("输入必须写成 name:dtype[dims]，收到 %r" % item)
        name, spec = item.split(":", 1)
        dtype, _, dims = spec.partition("[")
        dims = dims.rstrip("]")
        out.append({"name": name.strip(), "dtype": dtype.strip(),
                    "dims": [d.strip() for d in dims.split(",") if d.strip()]})
    return out


def compute_bytes(inputs, outputs, shape, pattern):
    """按访问模式算搬运量（MB）+ 每趟的字节数明细。

    **这是整个卡的分母**。算错就是「分母错 → 结论方向反」。
    所以每一步都记账：哪个张量、读还是写、多少字节。
    """
    p = PATTERNS[pattern]
    detail = []
    reads = []

    def _extent(dims):
        """把 ['M','H'] 解析成元素总数。维度名不在 shape 里就报错。"""
        n = 1
        for d in dims:
            if d not in shape:
                raise ValueError("维度 %r 不在形状 %s 里" % (d, shape))
            n *= shape[d]
        return n

    dsz = {"bf16": 2, "fp16": 2, "fp32": 4, "int8": 1, "fp8": 1, "int32": 4}
    for t in inputs:
        n = _extent(t["dims"])
        b = n * dsz.get(t["dtype"], 2)
        reads.append(b)
        detail.append({"tensor": t["name"], "kind": "read", "bytes": b})
    total_w = 0
    for t in outputs:
        n = _extent(t["dims"])
        b = n * dsz.get(t["dtype"], 2)
        total_w += b
        detail.append({"tensor": t["name"], "kind": "write", "bytes": b})

    if pattern == "gemm":
        return None, detail      # GEMM 不吃 bytes 分母
    total = sum(reads) + total_w
    return round(total / 1e6, 3), detail


def build_semantics(inputs, outputs, pattern, math):
    """atlas 卡的 semantics 块（validate.py 的 E36 只认这五个键）。

    为什么不能沿用第一版的 `{inputs, outputs, mutates, traffic_passes, note}`：
    E36 的白名单是 `{formula, inputs, outputs, traffic_passes, mutates_inputs}`，
    多一个键就是 error —— 第一张 bootstrap 卡就是这么红的。
    另外 E36 要求 `traffic_passes.writes == len(outputs)`：
    「产出几个」与「写几份」不一致正是 201MB / 268MB 结论反转的来源。
    """
    p = PATTERNS[pattern]
    # gemm 的 PATTERNS 里 r/w 都是 0（不吃 bytes 分母），但 semantics 的
    # traffic_passes 记的是**语义张量**读几遍写几份，不是 DRAM 遍数，
    # 所以 GEMM 也得写成「读 A、读 B、写 C」。写 0 会直接撞 E36（要求正整数）。
    reads = p["r"] or len(inputs)
    writes = len(outputs)
    return {
        "formula": str(math or "").strip() or "TODO: 写出数学",
        "inputs": ["%s (%s)" % (t["name"], ",".join(t["dims"])) for t in inputs],
        "outputs": ["%s (%s)" % (t["name"], ",".join(t["dims"])) for t in outputs],
        "traffic_passes": {
            "reads": reads,
            "writes": writes,
            "passes": reads + writes,
            "source": "bootstrap 按访问模式 %s 推定（**未实测，须用 --actual 校正**）"
                      % pattern,
        },
        "mutates_inputs": [],
    }


def build_baseline_ref(inputs, outputs, pattern):
    """atlas 卡的 baseline_ref（validate.py E28b + test_baseline_ref 要它）。

    **新建卡一律先写 no_baseline_reason，不写一个假基准。**
    理由：bootstrap 建出来的卡只可能有一条 ref-heavy（本卡 _common.py 的 fp32
    参考，role=correctness_only）。`baseline-policy.yaml` 既把 correctness_only
    排除在性能基准之外，又把 `ref-heavy` 列进 `forbidden_impl_patterns` ——
    把它写成基准，等于把「3.65×」那个假数再犯一次。

    E28b 与 test_baseline_ref 都把 `no_baseline_reason` 当合法状态
    （「确实没有基准时用 no_baseline_reason 显式声明，比编一个假基准好」），
    所以这里同时给出按 semantics 推定的 traffic_passes：等真有基准时，
    人只要填 impl + role，不用再算一遍读几遍写几份。
    """
    p = PATTERNS[pattern]
    reads = p["r"] or len(inputs)
    writes = len(outputs)
    return {
        "impl": None,
        "role": "unverified",
        "traffic_passes": {
            "reads": reads,
            "writes": writes,
            "passes": reads + writes,
            "source": "按 semantics 推定（**未实测，须用 --actual 校正**）",
        },
        "no_baseline_reason": (
            "本卡目前只有一条实现 ref-heavy（本卡 _common.py 的 fp32 参考，"
            "role=correctness_only）。baseline-policy.yaml 既把 correctness_only "
            "排除在性能基准之外，也把 ref-heavy 列进 forbidden_impl_patterns —— "
            "拿它当基准算出的倍数没有工程意义。等有厂商/第三方实现（或本卡自研"
            "优化版）时回填 impl + role=competitor|best_known，并按实际测量校正 "
            "traffic_passes。"),
        "note": "在补上真基准之前，本卡不许写任何「快多少」",
    }


def build_atlas_variants(name, inputs, outputs, pattern):
    """atlas 卡的 variants（E6 要求非空数组；E28a 要求每条都带 role）。

    只放一条 in-house 的 ref-heavy，`role: correctness_only`。

    **刻意不写 import_path**：`test_import_path_callable` 会 import 每一个
    import_path 并要求它指向可调用对象，而 `_common.py:reference` 这种卡内路径
    既 import 不了也不该冒充库函数。E13/E15（必须落到 库.函数、必须带
    source_ref）只对 `tier: primary` 生效，这里是 reference，所以不适用；
    仍然写 `l1_exempt_reason` 说明为什么没有库函数。
    """
    in_names = [t["name"] for t in inputs]
    return [{
        "repo": "in-house",
        "library_profile_ref": None,
        "file_hint": "本卡 _common.py 的 fp32 参考实现（变体名 ref-heavy）",
        "tier": "reference",
        "role": "correctness_only",
        "best_for": [
            "建立本算子的正确性锚与首个可运行基线（现成库没有同名入口）",
        ],
        "not_for": [
            "算收益：未优化的参考实现打赢了没有工程意义（baseline-policy 明令禁止）",
        ],
        "pros": [
            "与本卡 _common.py 同源，输入构造与语义口径不会漂",
        ],
        "cons": [
            "现成库不支持这个算子：要跑只能自研，参考实现的绝对值不代表库的上限",
        ],
        "source": "Plugins/ops/skills/op-%s/_common.py" % name,
        "l1_exempt_reason": (
            "自研参考实现，不是可 import 的库函数；真实入口是 "
            "op-%s/_common.py 的 reference(%s) 与 get_runner(\"ref-heavy\")"
            % (name, ", ".join(in_names) or "...")),
    }]


def build_card(name, title, family, math, shape, inputs, outputs, pattern):
    """返回卡片 dict（尚未写盘）。字段严格按 validate.py 的 ALLOWED_TOP。

    **产物清单是「仓库级校验要求什么」，不是「loop.py 跑得起来需要什么」。**
    第一版按后者写，于是：`semantics` 撞 E36、`variants` 空数组撞 E6、
    `last_verdict` 缺 `ratio: null` 撞 test_atlas_content（status=none 却有
    ratio 的口子）、没有 `baseline_ref` 撞 E28b。
    """
    p = PATTERNS[pattern]
    return {
        "id": name,
        "title": title,
        "family": family,
        "math": math,
        "status": "draft",          # 新建的卡一律 draft，有实测证据才能升
        "layer": "kernel",
        # 已登记进 registry，op_card 才能非空（E4：registry 无此算子时必须为 null）
        "op_card": "Plugins/ops/skills/op-%s" % name,
        "semantics": build_semantics(inputs, outputs, pattern, math),
        "variants": build_atlas_variants(name, inputs, outputs, pattern),
        "ceiling": {"kind": "missing", "ref": None,
                    "bound": "memory" if pattern != "gemm" else "compute",
                    "note": "bootstrap 生成的空卡：尚无实测天花板，待补"},
        "shapes": ["s0"],
        "floor_inputs": {"bytes_mb": None, "pattern": p["ladder"],
                         "t_actual_us": None, "t_source": "derived",
                         "basis": "bootstrap 预测，未实测"},
        "last_verdict": {
            "status": "none",
            "kb_path": None,
            # status=none 时 ratio 必须是 null：有 status 有 ratio 等于
            # 「没测却有倍数」，test_atlas_content::test_no_fabricated_ratio 守着。
            "ratio": None,
            "conclusion": "bootstrap 新建，尚无实测",
            "verified_on": None,
        },
        "baseline_ref": build_baseline_ref(inputs, outputs, pattern),
        "updated": _today(),
    }


def render_contract(name, math, inputs, outputs, task_tol=None):
    """contract 文本走 scripts/templates/contract.md，本函数只拼动态块。

    **不用 yaml.safe_dump**：它把 shapes 写成块列表（`- M`），而
    `opverify.parse_yaml` 是极简解析器，会报「map/list 混用」。
    实测踩过 —— bootstrap 生成的第一张卡就因为这个让 test_ops_gate 失败。
    其他卡（如 op-fused-add-rmsnorm）用的是行内 `[M, H]`，照做。

    动态块（shapes/dtypes/tolerance）每条自带换行；为空时为空串，
    由模板里的单个换行保持原来的空行/无空行布局。
    """
    def inline(dims):
        return "[" + ", ".join(dims) + "]"

    def block(items):
        return "\n".join(items) + "\n" if items else ""

    # dtype 有两种写法：卡里写 `bf16`，题面 definition 写 `bfloat16`。
    # 只认前者会让 --from-task 建出来的卡落到 fp32 分支（max_abs 1e-5），
    # 于是一个 cos=0.99999 的正确 bf16 实现被判 REJECTED_ACCURACY（2026-12-01 实测）。
    bf16_aliases = {"bf16", "bfloat16"}
    bf16_out = any(str(t["dtype"]).lower() in bf16_aliases for t in outputs)
    shapes_body = block(["  %s: %s" % (t["name"], inline(t["dims"]))
                         for t in inputs + outputs])
    dtypes_body = block(["  %s: %s" % (t["name"], t["dtype"])
                         for t in inputs + outputs])
    if bf16_out and task_tol and (task_tol.get("atol") is not None):
        # **题面给了 atol 就以题面为准**，并且不写 max_ulp。
        # 理由：ULP 是「同一精度下」的判据，而这里参考是 fp32、输出是 bf16，
        # 拿 bf16 的 2 ULP 去卡一个 fp32 累加再舍入的实现，等于量错东西
        # （同一个理由已经写在 judge 里，fp8 卡的 512 ULP 就是它的先例）。
        # 题面自己声明 rtol/atol 时，那个才是「正确」的定义；
        # cosine 仍作为兜底，防止「全对但形状错」这类问题混过去。
        tol_lines = ["    mode: tolerance",
                     "    rtol: %s" % task_tol.get("rtol", 0.0),
                     "    max_abs: %s" % task_tol["atol"],
                     "    cosine: 0.999",
                     '    note: "容差取自题面 definition.json（rtol/atol）；'
                     'ULP 判据不适用于 fp32 参考 vs bf16 输出"']
    elif bf16_out:
        tol_lines = ["    mode: ulp_bound", "    max_ulp: 2",
                     "    max_abs: 3.125e-2", "    cosine: 0.99999",
                     '    note: "bf16 按量级判 ULP；max_abs 仅兜底"']
    else:
        tol_lines = ["    max_abs: 1.0e-5", "    cosine: 0.999999"]

    # **gates 与 floor 是 opverify 的必填项**（REQUIRED_TOP），
    # 模板里已固定；第一版 bootstrap 漏了它们，新卡跑 test_ops_gate 直接失败。
    return _render_text(
        "contract",
        op_name=name,
        math=str(math).replace('"', "'"),
        shapes_body=shapes_body,
        dtypes_body=dtypes_body,
        # tolerance 块后面没有空行：模板占位符行自带换行，这里不再补。
        tolerance_body="\n".join(tol_lines),
    )


def build_common(name, inputs, reference_expr):
    """生成 _common.py 骨架。

    `reference` 里的数学是**显式占位符**：不写一个看起来能跑但算错的参考。
    `check_means.py` 会拦没有 means 的候选，正确性门会拦算错的实现。
    """
    in_names = ", ".join(t["name"] for t in inputs)
    # 生成的是**字符串元组**，必须带引号；原模板写成 INPUT_NAMES = (x, r)
    # 会在 import 时 NameError（实测 2026-11-27 新卡第一次运行就炸）。
    in_names_lit = ", ".join('"%s"' % t["name"] for t in inputs)
    out_names = ", ".join(t["name"] for t in outputs_ref(outputs=None)) \
        if False else "y"
    return '''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""op-%s 的 adapter（bootstrap 生成，**需要人工补齐 reference 的数学**）。

生成时间：2026-11-25
生成器：scripts/op_bootstrap.py

## 必须补的地方（否则正确性门跑不了）

1. `reference()` 里的数学 —— 现在只有形状占位，没有真实计算
2. `VARIANTS` —— 至少要有一个真实实现（库调用或手写）
3. `build_inputs()` 的数值分布 —— 要覆盖真实场景的取值范围

## 为什么 reference 不自动生成

参考实现是**正确性的唯一锚**。猜一个参考等于让整个门禁失去意义 ——
它会「通过」一个算错的实现，因为两边都错。
所以这里留占位符 + 让门禁拦住，而不是写一个能跑但不可信的版本。
"""
import torch

# TODO(必填)：填真实实现名
VARIANTS = ("ref-heavy",)

INPUT_NAMES = (%s,)


def build_inputs(params, seed=0, device=None):
    """构造输入。TODO(必填)：按真实数值分布调整。"""
    g = torch.Generator(device="cpu").manual_seed(seed)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    # TODO：按 --inputs 的语义构造
    raise NotImplementedError(
        "bootstrap 生成的 build_inputs 是空的 —— 必须先按真实分布实现，"
        "否则测出来的数字没有意义")


def reference(%s, params=None):
    """fp32 参考。TODO(必填)：补真实数学。

    %s
    """
    raise NotImplementedError(
        "bootstrap 生成的 reference 是空的。**不要跳过这一步** —— "
        "参考实现是正确性的唯一锚，猜一个会让整个门禁失去意义。")


def load_shape(arg=None):
    """读本卡 shapes.yaml。ab.py / loop.py 都靠它拿形状。

    bootstrap 以前不生成这个函数，新卡第一次 `loop.py run` 就报
    `module '_common' has no attribute 'load_shape'`（实测 2026-11-27）。
    """
    import os as _os
    import sys as _sys
    from pathlib import Path as _P
    _root = next((q for q in _P(__file__).resolve().parents
                  if _os.path.isfile(_os.path.join(str(q), "scripts", "opverify.py"))), None)
    if _root is None:
        raise RuntimeError(
            "卡必须在仓库树内（找不到 <repo>/scripts/opverify.py）：%%s" %% __file__)
    _sys.path.insert(0, str(_root / "scripts"))
    from opverify import parse_yaml

    p = _P(__file__).resolve().parent
    target = (p / str(arg)) if (arg and (p / str(arg)).is_file()) else (p / "shapes.yaml")
    data = parse_yaml(target.read_text(encoding="utf-8"))
    key = arg if arg in data else next(iter(data))
    node = dict(data[key])
    node.setdefault("_name", key)
    return node


def runner_kwargs(params):
    return dict(params)


def get_runner(name, **kwargs):
    if name not in VARIANTS:
        raise ValueError("未知变体 %%r（可选 %%s）" %% (name, " / ".join(VARIANTS)))
    if name == "ref-heavy":
        return lambda *a, **kw: reference(*a, params=kw)
    raise RuntimeError("变体 %%r 的 adapter 尚未实现" %% name)
''' % (name, in_names_lit, in_names, reference_expr)


def outputs_ref(outputs):
    return outputs or []


def build_skill_md(name, title, math, inputs, outputs, pattern, bytes_mb):
    """生成 SKILL.md（卡的自述）。**必须与卡上字段同源**，不另写一份知识。"""
    in_desc = ", ".join("%s:%s[%s]" % (t["name"], t["dtype"], ",".join(t["dims"]))
                        for t in inputs)
    out_desc = ", ".join("%s:%s[%s]" % (t["name"], t["dtype"], ",".join(t["dims"]))
                         for t in outputs)
    sz = ("%.1f MB（pattern=%s）" % (bytes_mb, pattern)) if bytes_mb else \
         "由 FLOPs 约束，不走 bytes 分母"
    return """---
name: %(name)s
description: "%(title)s。输入 %(in_desc)s，输出 %(out_desc)s。用途：(bootstrap 生成，待补真实场景描述)。触发场景：(待补)。不适用：(待补)。"
---

# %(name)s

%(math)s

## 输入输出

- 输入：%(in_desc)s
- 输出：%(out_desc)s
- 搬运量：%(sz)s

## 状态

bootstrap 生成，**尚未实测**。补齐顺序：

1. `_common.py` 里的 `reference()` —— 现在是 `NotImplementedError`。
   参考实现是正确性的唯一锚，不要写一个「看起来能跑」的版本。
2. `build_inputs()` 的数值分布 —— 要覆盖真实场景的取值范围。
3. `VARIANTS` 里填真实实现（库调用或手写 kernel）。
4. 跑一次基线拿到 `t_actual`，再 `floor.py` 出 roofline。
5. `lang_select.py` 判语言路线（**它需要 roofline，所以第 4 步不能省**）。

## 纪律

- 分母来源见 `floor_inputs`，算错方向就反。
- 每次对比必须 base 重测。
- 本卡已登记进 `data/ops/registry.json`、`Plugins/ops/SKILL.md` 索引表、
  `Plugins/ops/op-atlas/INDEX.md`；状态变化要三处一起改，
  `python3 -I scripts/card_sync.py` 会核对。
- `baseline_ref` 现在是 `no_baseline_reason`：只有 ref-heavy 时算不出有意义的倍数。
  补上真基准（competitor / best_known）之前，本卡不许写任何「快多少」。
""" % {"name": name, "title": title, "math": math, "in_desc": in_desc,
       "out_desc": out_desc, "sz": sz}


def build_variants_yaml(name, inputs, outputs, pattern):
    """生成 variants.yaml。只有 ref-heavy —— 真实实现要人补。

    **不自动填一个「看起来能用」的变体**：那会让 `get_runner` 返回一个
    没人验证过的实现，而它可能算错。宁可是空的等人填。
    """
    p = PATTERNS[pattern]
    return {"variants": [{
        "name": "ref-heavy",
        "source": "本卡 _common.py 的 fp32 参考",
        "status": "reference",
        "role": "correctness_only",
        "applies_to": ["s0"],
        "mutates_inputs": False,
        "semantics": {
            "inputs": [t["name"] for t in inputs],
            "outputs": [t["name"] for t in outputs],
            "mutates": [],
            "traffic_passes": p["r"] + p["w"],
            "note": "fp32 参考，只用于正确性对照，不是性能候选"},
        "note": "**不得用于性能对比**：未优化的参考实现",
    }]}


#: 每种访问模式对应的方法 id —— **全部来自 `references/method_registry.json`**（不编造）。
#: 这是 `methods:` 骨架的来源：消融至少要能删两项，骨架必须真的给 ≥2 条，
#: 否则 `ablate.preflight_ablate()` 判「方法数 < 2」→ 冠军链后半段永远不可达。
#: 每种访问模式可能用到的**攻击面 id** —— 必须全部来自
#: `auto-iteration/references/surfaces.yaml`（那是**唯一真源**，词表以它为准）。
#:
#: 为什么按 pattern 而不是全给：`direction` 是「这个算子可能卡在哪」，
#: layer 型算子和 gemm 型的攻击面本来就不同。全给会让预算分母虚高
#: （每加一个 direction 就多一份 2 次证伪的额度）。
_DIRECTIONS_BY_PATTERN = {
    "elementwise": (("occupancy", "块不够多/驻留不足"),
                    ("layout-pack", "向量化与对齐")),
    "elementwise-2in": (("occupancy", "块不够多/驻留不足"),
                        ("gather-path", "多输入流的地址分布")),
    "reduce": (("occupancy", "归约前并行度"),
               ("barrier-width", "跨 lane/wave 的同步代价")),
    "gather": (("gather-path", "间接访问的地址分布"),
               ("layout-pack", "预排布降低随机访存")),
    "gemm": (("occupancy", "tile 大小与驻留"),
             ("table-miss", "是否命中库调优表")),
    "layer": (("occupancy", "各段并行度与驻留"),
              ("fusion-boundary", "段间融合的边界"),
              ("prefetch-depth", "段间流水深度")),
}


_METHODS_BY_PATTERN = {
    "elementwise": (
        ("memory.coalesced_access", "合并全局访问，减少无效事务"),
        ("memory.vectorized_global_access", "向量化 load/store，提高每指令搬运字节"),
    ),
    "elementwise-2in": (
        ("memory.coalesced_access", "合并多输入流的全局访问"),
        ("memory.vectorized_global_access", "向量化多输入 load 与单输出 store"),
    ),
    "reduce": (
        ("memory.vectorized_global_access", "向量化读入，减少归约前的访存次数"),
        ("latency.wavefront_shuffle_ds_bpermute", "用 shuffle/bpermute 做波内归约，少走 LDS"),
    ),
    "gather": (
        ("memory.coalesced_access", "让间接访问的地址分布尽量连续"),
        ("memory.aligned_layout_transform", "预排布索引/数据，降低随机访存代价"),
    ),
    "gemm": (
        ("memory.lds_tiling", "分块进 LDS 复用，降低全局带宽压力"),
        ("compute.thread_coarsening", "线程级粗化/寄存器分块，提高计算密度"),
    ),
    "layer": (
        ("memory.coalesced_access", "合并各段的首尾访存"),
        ("latency.waitcnt_pipeline", "段间流水与等待调度，压 launch 间空隙"),
    ),
}


def build_methods_skeleton(pattern):
    """建卡时生成 `methods:` 骨架（消融用的「改动清单」，**必须 ≥2 条**）。

    ## 为什么 bootstrap 必须生成它（孤儿契约）

    16 张卡的 `candidates.yaml` 里 **0 张**有 `methods:`，bootstrap 也不生成；
    而 `ablate.preflight_ablate()` 硬性要求「方法数 ≥ 2」才允许消融。
    于是冠军一定下来，`plan_next` 就永远推 `ablate`，后面 isa/paired/claim/
    promote/deliver/sediment 六类全部不可达（实测 16/16 张卡）。

    ## 为什么不编造、也不给空表

      · 骨架里的 id **全部来自 `references/method_registry.json`**（31 条方法，
        带 trigger_metric / trigger_direction），不是随手编的名字；
      · `status: todo` 明确标「只是候选改动，还没实测」，等 agent 实测后改。
      · **不能给空 `methods: []`**：`len(methods) < 2` 与「没有这个键」在
        `ablate` 眼里完全等价（都判方法数不足），空表 = 孤儿契约照旧。

    ## 为什么按 pattern 选

    `pattern` 是本函数里唯一**已经决定分母**的量（bytes 由它算出来），
    方法清单跟着访问模式走才有依据 —— 选一个和 bottleneck 无关的方法，
    消融结果必然 all_missing。
    """
    ids = _METHODS_BY_PATTERN.get(pattern) or _METHODS_BY_PATTERN["layer"]
    return [{
        "id": mid,
        "desc": desc,
        # 本卡方法清单的状态（不是 method_registry 的字段）：
        #   todo   还没试（bootstrap 给的就是这个）
        #   tried  试过，等消融判归因
        "status": "todo",
    } for mid, desc in ids[:3]]


#: 建卡阶段**不能**产出 `source=method_options` 候选的实测依据（2026-12-04 核对）。
#:
#: 任务 B1 要求「候选带 source=method_options + trigger_metric 的 PMC 实测值」。
#: 在建卡这一刻，这三样都不存在：
#:   ① **没有 PMC**：还没跑过任何 kernel。`scripts/tools/method_options.py` 在
#:      `metrics=None` 时对全部 31 条方法返回 `trigger_hit=False`，理由逐条是
#:      「未采到该指标（不是命中，只是不知道）」（2026-12-04 实跑核对）。
#:   ② **没有方法→方向的映射**：`method_registry.json` 的 31 个方法 id 与
#:      `surfaces.yaml` 的 17 个方向 id 之间没有任何映射表；全仓 grep 方法 id
#:      在 `surfaces.yaml` / `bottleneck-surfaces.yaml` 命中 **0**。没有它就无法把
#:      方法落成 `candidates.yaml` 的 `direction`（loop.py 只认 surfaces id 或显式 class）。
#:   ③ **没有 pattern 适配信息**：`bottleneck-surfaces.yaml` 的 6 个瓶颈块里
#:      `pattern` / `family` / `level` 字段数均为 **0**
#:      （`grep -cE '^\s+(pattern|family|level):'` 实测 = 0），无法按访问模式筛手法。
#: ⇒ 按硬约束 1「不许用推断代替记录」，建卡时**不编方向**。第一个优化候选必须等
#: roofline + PMC 采集之后，由 direction 阶段用 `method_options --metrics` 产出。
BOOTSTRAP_NO_METHOD_OPTIONS_WHY = (
    "建卡时无 PMC、无方法→方向映射、bottleneck-surfaces 无 pattern 字段；"
    "按硬约束 1 不编方向，等 roofline + PMC 后由 direction 阶段用 "
    "method_options --metrics 产出"
)


def build_candidates_yaml(name, pattern, bytes_mb, shape_names=None):
    """建卡时生成候选队列：**只有一条 calibration**，不产出优化候选。

    唯一一条 `baseline-ref` 的作用是先把参考实现的实测值记下来
    （`purpose: calibration`），不声称任何收益。它显式标三件事，便于统计时排除：
      · `source: bootstrap-calibration` —— 它不是 method_options 的产物；
      · `counts_as_optimization: false` —— 不计入「优化候选」统计；
      · `trigger_metric: null` + `trigger_reading.status: uncollected` ——
        建卡时没有 PMC 读数，不是「采了但为 0」。
    为什么建卡阶段给不出 `source=method_options` 的候选：见
    `BOOTSTRAP_NO_METHOD_OPTIONS_WHY`（三条实测事实，不是判断）。

    为什么必须有这条 calibration：`loop.py run` 会检查 tag 是否登记在
    candidates.yaml，空队列直接拒绝，建完卡连基线都跑不起来。
    """
    bound = {"elementwise": "memory", "elementwise-2in": "memory",
             "gather": "memory", "reduce": "memory",
             "gemm": "compute", "layer": "mixed"}.get(pattern, "mixed")
    action = {"memory": "reduce-bytes", "compute": "reduce-flops",
              "latency": "raise-concurrency", "mixed": "reduce-bytes"}[bound]
    bench_args = ["--base", "ref-heavy", "--measure-mode",
                  "event_isolated", "--rounds", "3"]
    if shape_names:
        # 题面的 uuid 必须一路传到 ab.py：它是交付物 uuid 的来源。
        bench_args = ["--base", "ref-heavy", "--shapes", ",".join(shape_names),
                      "--measure-mode", "event_isolated", "--rounds", "3"]
    return {
        "defaults": {
            "base": "ref-heavy",
            "rounds": 3,
            "bench_args": bench_args,
            # 精度探针的参数**必须显式声明**。不声明时 loop.py 会退回
            # sparse-mla 的 `--qscale 1 10 --skv 32768`（那是 logit 尺度，
            # 逐元素/归约类算子没有这个概念），日志里还会打一句
            # "未声明 defaults.acc_args，退回 sparse-mla 默认" —— 读的人会
            # 误以为这张卡跟 sparse-mla 有关系。
            "acc_args": ["--shape", (shape_names[0] if shape_names else "s0")],
        },
        "bottleneck": {
            "bound": bound,
            "derive_evidence": ("bootstrap 按访问模式 %s 算出的分母：%s"
                                % (pattern, ("%.3f MB" % bytes_mb) if bytes_mb else "未算出")),
        },
        # ★ 2026-12-04 修：**directions 不能只给 baseline**。
        #
        # `surfaces.yaml` 的攻击面词表里没有 `baseline`（只有 residency /
        # layout / memory-path / pipeline / precision / tier / isa-policy），
        # 而 `loop.py run` 会校验 `direction` 必须在卡自己的 directions 段里。
        # 于是 bootstrap 建的卡一旦想跑 baseline 之外的候选，必然被拒：
        #   「候选 X 的 direction=baseline 不在 surfaces.yaml 里」
        #   「候选 X 的 direction=memory-path 不在 directions 段里」
        # 实测连续撞两次（真断链：生成器与消费方词表不一致）。
        #
        # 现在按算子模式预置它**可能用到**的 surfaces 方向（status=open)，
        # baseline 保留作校准口径。方向是「待探索的面」，不是结论 ——
        # 所以不需要实测依据。
        "directions": [{
            "id": "baseline",
            "statement": "先量参考实现/现成实现的基线，作为后续改动的比较口径",
            "status": "open",
            "refutes": 0,
        }] + [{"id": _d, "statement": _s, "status": "open", "refutes": 0}
              for _d, _s in _DIRECTIONS_BY_PATTERN.get(
                  pattern, _DIRECTIONS_BY_PATTERN["layer"])],
        "candidates": [{
            "id": "baseline-ref",
            "direction": "baseline",
            "status": "pending",
            "priority": 1,
            "action_class": action,
            # direction 不在 surfaces.yaml 时，loop.py 要求候选自带 class，
            # 且 class 必须落在 bottleneck.bound 允许的集合里（见 bound-to-class.yaml）。
            "class": {"memory": "residency", "compute": "pipeline",
                      "mixed": "residency"}.get(bound, "residency"),
            "purpose": "calibration",
            # 来源与统计角色：B1 要求「候选带 source + trigger 读数」，而这条是
            # **明确豁免的 calibration**。把三件事写成机器可读字段，统计脚本才能
            # 把 calibration 从「优化候选」分母里剔掉，而不是靠 direction 猜。
            "source": "bootstrap-calibration",
            "counts_as_optimization": False,
            # 没有 PMC 读数 ≠ 读数为 0：status=uncollected 明说「还没采」。
            "trigger_metric": None,
            "trigger_reading": {
                "status": "uncollected",
                "value": None,
                "reason": BOOTSTRAP_NO_METHOD_OPTIONS_WHY,
            },
            "variant": "ref-heavy",
            "expect": "仅取基线；不声称收益",
            # `expect` 是散文，`check_expect.py` 要求它要么是数值、
            # 要么显式 expect_confidence: low + expect_basis。
            # 少了这一行，新卡一登记就多一个红（test_check_expect）。
            "expect_confidence": "low",
            "expect_basis": "calibration-only：baseline 是 correctness_only 的参考实现，"
                            "loop.py 只接受它作校准（CALIBRATION_ONLY），不计收益；"
                            "未实测，给不出数值",
            # ★ 2026-12-04：`run` 的四项纪律字段。bootstrap 一条都不给时，
            # 每张新卡建完第一次 run 必被拒四次（实测 op-silu-mul）：
            #   缺 cost_account / change_scope / expected_evidence /
            #   precise_target_evidence
            # 而候选是 bootstrap 自己生成的 —— 生成器产出不合规的队列，
            # 是流程缺陷，不该让 agent 每张卡手填一遍。
            #
            # calibration 的语义决定了骨架内容：它**不比基线快**，只测一次
            # 拿口径，所以成本账是「零收益、零新增开销」。
            "cost_account": {
                "saves": "校准用途：不声称任何收益",
                "adds": "无（只跑既有参考实现，不引入新改动）",
                "fits": "不适用（不改资源配比）",
                "verdict": "neutral",
                "basis": "bootstrap-calibration：这条候选的 purpose 就是取基线口径",
            },
            "change_scope": "不改代码：直接跑 _common.py 里已登记的 ref-heavy",
            "expected_evidence": ("预期看到 ref-heavy 的 cand_ms 进入 runs/loop，"
                                  "measure_mode=event_isolated"),
            "precise_target_evidence": "runs/loop/*.jsonl 里出现 tag=ref-heavy 且 acc_ok=true 的一行",
        }],
        # `methods:` 是**消融的改动清单**，不是候选队列。缺它时
        # `ablate.preflight_ablate()` 判「方法数 < 2」→ 冠军链后半段全堵死
        # （16 张卡 0 张有它，实测整条后半段不可达）。骨架按本卡的访问模式
        # 从方法登记表里取，标 `status: todo`（还没试过，不是结论）。
        "methods": build_methods_skeleton(pattern),
        # 机读的「本卡现在有没有优化候选」——不是散文，便于统计与门禁消费。
        # count=0 是**设计事实**（建卡时无 PMC），不是「还没人补」。
        "optimization_candidates": {
            "available": False,
            "count": 0,
            "blocked_by": ["no_pmc_reading",
                           "no_method_to_surface_map",
                           "no_pattern_field_in_bottleneck_surfaces"],
            "produced_by": "direction 阶段：scripts/tools/method_options.py --metrics <PMC>",
            "reason": BOOTSTRAP_NO_METHOD_OPTIONS_WHY,
        },
        "refuted": [],
        "note": ("由 op_bootstrap 生成。**建卡阶段只产 calibration，不产优化候选**"
                 "（无 PMC / 无方法→方向映射，见 baseline-ref.trigger_reading.reason）；"
                 "真实候选由 direction 阶段在 roofline + PMC 之后用 "
                 "`method_options --metrics` 产出，写入时带 source 与 trigger 读数。"
                 "统计时用 `counts_as_optimization: false` 把 calibration 剔出分母。"
                 "`methods:` 是消融用的改动清单骨架（status: todo），实测后改成"
                 "这张卡真实做了什么。"),
    }


def _is_optimization_candidate(c):
    """这条候选是不是「声称要优化」（而不是校准/基线参照物）。

    判据只用卡片里已有的字段，不猜：
      · `purpose: calibration` → 不是
      · `direction` / `action_class` 是 `baseline` → 不是（参照物，不是改动）
    其余一律算优化候选 —— 宁可多查，不许漏查（漏查 = 编造的方向混进统计）。
    """
    if not isinstance(c, dict):
        return False
    if str(c.get("purpose") or "") == "calibration":
        return False
    if str(c.get("direction") or "") == "baseline":
        return False
    if str(c.get("action_class") or "") == "baseline":
        return False
    return True


def optimization_candidate_problems(doc):
    """B1 的数据契约：优化候选必须能追溯到 method_options + PMC 读数。

    返回问题清单（空 = 合规）。三类判据，全部机检：

      ① **优化候选**必须 `source: method_options`；
      ② 必须带 `trigger_metric`（方法登记表里的指标名）与
         `trigger_reading.status: measured` + 数值 `value`（PMC 实测）；
          `status: uncollected` 只允许出现在 calibration 上；
      ③ **校准/基线**必须显式 `counts_as_optimization: false`，
         否则统计无法把「只取基线」从「优化候选」分母里剔掉 ——
         这就是 B1 说的「baseline 候选只允许作为 calibration」。

    为什么判据里要区分 measured / uncollected（而不是只看 value 是否为空）：
    `method_options._trigger_hit` 对「没采到指标」返回 False 并明说
    「不是命中，只是不知道」。把 uncollected 当成 0 读会把「没测」写成
    「测了且不命中」，正是硬约束 1 禁止的以推断代替记录。
    """
    problems = []
    cands = [c for c in (doc.get("candidates") or []) if isinstance(c, dict)]
    for c in cands:
        cid = str(c.get("id") or "?")
        tr = c.get("trigger_reading") or {}
        status = str(tr.get("status") or "")
        if _is_optimization_candidate(c):
            if str(c.get("source") or "") != "method_options":
                problems.append(
                    "候选 %s 是优化候选，但 source=%r（必须 method_options）"
                    % (cid, c.get("source")))
            if not str(c.get("trigger_metric") or "").strip():
                problems.append(
                    "候选 %s 是优化候选，但缺 trigger_metric（方法登记表的指标名）"
                    % cid)
            if status != "measured":
                problems.append(
                    "候选 %s 是优化候选，但 trigger_reading.status=%r（必须 measured）"
                    "—— 没有 PMC 实测读数就不许作为优化候选进统计"
                    % (cid, status or "缺"))
            elif not isinstance(tr.get("value"), (int, float)) or isinstance(
                    tr.get("value"), bool):
                problems.append(
                    "候选 %s 的 trigger_reading.status=measured，但 value=%r 不是数值"
                    % (cid, tr.get("value")))
        else:
            if c.get("counts_as_optimization") is not False:
                problems.append(
                    "候选 %s 是校准/基线，但没写 counts_as_optimization: false —— "
                    "统计无法把它剔出「优化候选」分母" % cid)
            if status not in ("uncollected", "measured"):
                problems.append(
                    "候选 %s 的 trigger_reading.status=%r（只允许 uncollected/measured）"
                    % (cid, status or "缺"))
    return problems


def check_candidate_file(card_dir):
    """CLI 入口（`--check-candidates`）：校验一张卡的队列是否合 B1 契约。

    返回 rc：0 = 合规，1 = 不合规，2 = 文件不在 / 解析不了（与既有 CLI 约定一致）。
    读 YAML 的口径走 `engine/card.py`（归一化只在那里发生），不另起一套。
    """
    import yaml
    p = Path(str(card_dir)) / "candidates.yaml"
    if not p.is_file():
        print("找不到 %s" % p, file=sys.stderr)
        return 2
    try:
        doc = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except (OSError, ValueError) as e:
        print("读不了 %s：%s" % (p, e), file=sys.stderr)
        return 2
    if isinstance(doc, list):
        doc = {"candidates": doc}
    probs = optimization_candidate_problems(doc)
    opt = [c for c in (doc.get("candidates") or [])
           if _is_optimization_candidate(c)]
    cal = [c for c in (doc.get("candidates") or []) if isinstance(c, dict)
           and not _is_optimization_candidate(c)]
    print(json.dumps({"card": Path(str(card_dir)).name,
                      "ok": not probs,
                      "optimization_candidates": len(opt),
                      "calibration_candidates": len(cal),
                      "problems": probs}, ensure_ascii=False, indent=2))
    return 0 if not probs else 1


def _reindent(block, prefix):
    return "\n".join(prefix + ln if ln.strip() else ln
                     for ln in block.splitlines())


def _preflight_arg(parser, ind):
    cont = " " * (len(ind) + len(parser) + len(".add_argument("))
    return (ind + parser + '.add_argument("--skip-preflight", action="store_true",\n'
            + cont + 'dest="skip_preflight",\n'
            + cont + 'help="跳过环境前置检查（**只在已手工验过环境时用**）")\n')


def _inject_preflight(text):
    """往通用 A/B 适配器模板里注入 bench_preflight（默认执行）。

    为什么是「注入」而不是改模板：`Plugins/ops/engine/templates/ab_generic.py`
    属于 engine 层（另一拨人在改），建卡脚本不该依赖它的某个版本；
    而「新建的 ab.py 必须默认跑前置检查」是 test_entry_contract 的硬要求
    （连 `if not a.skip_preflight:` 这个字面量都要能匹配到），模板里没有就得在这里补。

    模板结构变了就**大声失败**：静默跳过等于让下一个人的新卡再红一次。
    """
    if "bench_preflight" in text:
        return text
    # 只在 main() 里那一行 `a = p.parse_args(argv)` 上动手，且变量名从文本里取
    # （不写死 a/p）—— 模板换变量名时仍然对，换结构时上面那条 RuntimeError 兜住。
    m = re.search(r"(?m)^(?P<ind>[ \t]*)(?P<args>\w+)[ \t]*=[ \t]*"
                  r"(?P<parser>\w+)\.parse_args\([^)\n]*\)[ \t]*$", text)
    if not m:
        raise RuntimeError(
            "ab 适配器模板里找不到 `<args> = <parser>.parse_args(...)` 这一行 —— "
            "模板结构变了，请同步更新 scripts/op_bootstrap._inject_preflight")
    ind, args, parser = m.group("ind"), m.group("args"), m.group("parser")
    arg_line = _preflight_arg(parser, ind)
    block = _reindent(_render_text("bootstrap_preflight.py", a=args), ind)
    line = text[m.start():m.end()]
    rest = text[m.end():]
    if rest.startswith("\n"):
        rest = rest[1:]
    rest = rest.lstrip("\n")
    return (text[:m.start()] + arg_line + line + "\n\n" + block + "\n\n" + rest)


def build_ab_py(template=None):
    """生成卡内 bench/ab.py：通用 A/B 适配器 + 默认执行的前置检查。"""
    tpl = Path(template) if template else (
        REPO / "Plugins/ops/engine/templates/ab_generic.py")
    if not tpl.is_file():
        raise RuntimeError(
            "找不到 A/B 适配器模板 %s —— loop.py 会以「本卡没有 A/B 适配器」拒绝该卡；"
            "模板缺失时无法生成 bench/ab.py" % tpl)
    return _inject_preflight(tpl.read_text(encoding="utf-8"))


def build_acc_probe(template=None):
    """生成卡内 `bench/acc_probe.py`：通用精度适配器。

    没有这个文件时 `loop.py` 会**静默跳过**精度检查（
    `if not a.no_acc and (card / acc_adapter).exists():`），
    于是新卡的 `acc_ok` 恒 False、永远给不出可 claim 的判定。
    实测 2026-11-28：op-gated-add / op-silu-mul 两张新卡都卡在这。
    """
    tpl = Path(template) if template else (
        REPO / "Plugins/ops/engine/templates/acc_probe_generic.py")
    if not tpl.is_file():
        raise RuntimeError(
            "找不到精度适配器模板 %s —— 没有它生成的卡可以 `run` 但永远 "
            "`acc_ok=False`，拿不出可 claim 的结论" % tpl)
    return tpl.read_text(encoding="utf-8")


# ---------------------------------------------------------------- 登记（5 处一致）

def _load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _save_json(p, d):
    """原样写回：**不加尾随换行**（data/ops/registry.json 本来就没有），
    缩进 2 与仓库现状一致 —— 否则每建一张卡就把整个 registry 重排一遍，
    diff 里再也看不出来「这一张卡加了什么」。"""
    Path(p).write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")


def sync_registry(card, variants=None, registry=None, skills_dir=None):
    """① data/ops/registry.json：卡必须有一条，状态与卡一致。

    `variants` 是**技能层** variants.yaml 里的变体名（ref-heavy / lightop …），
    registry 的 variants 字段记的就是这个，不是 atlas 卡的 repo 名。

    只补缺失、只在状态漂移时改状态。**不覆盖人写字段**
    （best_variant / floor_status / open_questions / evidence）。
    """
    registry = Path(registry or REGISTRY)
    skills_dir = Path(skills_dir or SKILLS)
    if not registry.is_file():
        return ["%s 不存在，跳过 registry 登记" % registry]
    name = card["id"]
    reg = _load_json(registry)
    ops = reg.setdefault("ops", [])
    skill_dir = skills_dir / ("op-%s" % name)
    want_path = ("Plugins/ops/skills/op-%s" % name)
    try:
        want_path = str(skill_dir.relative_to(REPO)).replace("\\", "/")
    except ValueError:
        pass
    for op in ops:
        if op.get("name") != name:
            continue
        if op.get("status") != card.get("status"):
            op["status"] = card.get("status")
            _save_json(registry, reg)
            return []
        return []
    ops.append({
        "name": name,
        "path": want_path,
        "status": card.get("status") or "draft",
        "shapes": list(card.get("shapes") or []),
        "variants": list(variants or []),
        "best_variant": None,
        "floor_status": None,
        "last_verified": card.get("updated"),
        "evidence": None,
        "open_questions": [],
    })
    reg["updated"] = _today()
    _save_json(registry, reg)
    return []


def sync_ops_entry(card, entry=None):
    """② Plugins/ops/SKILL.md 的索引表：`op-<name>` 必须有一行，状态列与卡一致。

    插入位置 = 最后一条 `| \\`op-...\\` |` 行之后（与 card_sync.py 一致），
    保证表格连续、不动别人的行。
    """
    entry = Path(entry or OPS_ENTRY)
    if not entry.is_file():
        return ["%s 不存在，跳过入口索引" % entry]
    name = "op-%s" % card["id"]
    status = card.get("status") or "draft"
    text = entry.read_text(encoding="utf-8")
    row_re = re.compile(r"(?m)^\|\s*`%s`\s*\|\s*([^|]*?)\s*\|" % re.escape(name))
    m = row_re.search(text)
    if m is not None:
        shown = m.group(1).strip().strip("`")
        if shown == status:
            return []
        text = text[:m.start(1)] + " `%s` " % status + text[m.end(1):]
        entry.write_text(text, encoding="utf-8")
        return []
    new_row = "| `%s` | `%s` | %s |" % (name, status,
                                        card.get("title") or name)
    rows = list(re.finditer(r"(?m)^\|\s*`op-[\w-]+`\s*\|.*$", text))
    if rows:
        at = rows[-1].end()
        text = text[:at] + "\n" + new_row + text[at:]
    else:
        text = text.rstrip() + "\n\n" + new_row + "\n"
    entry.write_text(text, encoding="utf-8")
    return []


def sync_index(atlas=None):
    """③ op-atlas/INDEX.md 是生成物（sync_index.py），不在这里重实现格式。"""
    atlas = Path(atlas or ATLAS)
    script = atlas / "sync_index.py"
    if not script.is_file():
        return ["%s 不存在，跳过 INDEX.md 同步" % script]
    p = subprocess.run([sys.executable, "-I", str(script), "--atlas", str(atlas)],
                       capture_output=True, text=True, cwd=str(REPO))
    if p.returncode != 0:
        return ["sync_index.py 失败：%s" % (p.stderr or p.stdout)[-300:]]
    return []


def register(card, skill_variants=None, registry=None, entry=None, atlas=None):
    """把新卡登记进仓库的三个索引位置，返回问题列表（空 = 一致）。

    **这是「建出来就过仓库级校验」和「建出来只能进 loop.py status」的分界线。**
    漏了它，新卡会让 test_card_sync / test_doc_links / test_entry_contract /
    validate 的 E1/E4 一起变红（实测：+14 个红）。
    """
    names = [v.get("name") or v.get("repo")
             for v in (skill_variants or []) if isinstance(v, dict)]
    probs = []
    probs += sync_registry(card, variants=names, registry=registry)
    probs += sync_ops_entry(card, entry=entry)
    probs += sync_index(atlas=atlas)
    return probs


def write_card_index(card_dir):
    """给新建卡生成 `INDEX.md` —— 与 `scripts/gen_card_index.py` 同一实现。

    薄不薄的关键一环：新卡若没有 INDEX.md，下一个 agent 只能通读 SKILL.md，
    建卡时顺手生成才不会在冷启动处重新长出「知识层重」。
    生成失败不阻塞建卡（卡片先落地），错误写进返回值由调用方报告。
    """
    path = Path(__file__).resolve().parent / "gen_card_index.py"
    key = "_op_gen_card_index"
    try:
        mod = sys.modules.get(key)
        if mod is None:
            spec = importlib.util.spec_from_file_location(key, str(path))
            mod = importlib.util.module_from_spec(spec)
            sys.modules[key] = mod
            spec.loader.exec_module(mod)
        return mod.generate_index(card_dir, write=True)
    except Exception as exc:                 # 不因索引失败丢掉整张卡
        return {"path": None, "error": "%s: %s" % (type(exc).__name__, exc)}


def read_task(task_dir):
    """从 opbench 题面推导建卡所需的一切（`--from-task` 的实现）。

    ## 为什么必须读题面，而不是让人再填一遍

    2026-12-01 三臂实测：C 臂建出来的卡里 shapes 叫 `s0/s1`，
    而题面要的是 `pub-2048/pub-4096` —— 交付物 uuid 对不上，直接判无效。
    四环里三环是通的，断的只有「bootstrap 不会读题面」这一环。
    **uuid 必须逐字来自 workload.jsonl**，不许改名、不许加后缀。

    返回：name / family / math / shape_text / inputs_text / outputs_text /
          shapes（uuid → params）/ tolerance
    """
    import json as _json

    d = Path(task_dir)
    defn = _json.loads((d / "definition.json").read_text(encoding="utf-8"))
    rows = [_json.loads(x) for x in
            (d / "workload.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    if not rows:
        raise ValueError("workload.jsonl 是空的：%s" % d)

    consts = {k: int(v["value"]) for k, v in (defn.get("axes") or {}).items()
              if v.get("type") == "const"}
    shapes = {}
    for row in rows:
        params = dict(consts)
        params.update({k: int(v) for k, v in (row.get("axes") or {}).items()})
        shapes[str(row["uuid"])] = params

    def _io(node):
        return ",".join("%s:%s[%s]" % (nm, spec["dtype"], ",".join(spec["shape"]))
                        for nm, spec in node.items())

    first = next(iter(shapes.values()))
    return {
        "name": str(defn.get("id") or d.name),
        "family": str(defn.get("family") or ""),
        "math": str(defn.get("math") or
                    ("TODO: 写出数学（%s）" % (defn.get("id") or d.name))),
        "shape_text": ",".join("%s=%d" % (k, first[k]) for k in (defn.get("axes") or {})),
        "inputs_text": _io(defn.get("inputs") or {}),
        "outputs_text": _io(defn.get("outputs") or {}),
        "shapes": shapes,
        "tolerance": defn.get("tolerance"),
    }


def parse_segments(text):
    """`gate:reduce,dispatch:gather,gemm_up:gemm,...` → [{name, pattern}]。"""
    out = []
    for kv in str(text).split(","):
        kv = kv.strip()
        if not kv:
            continue
        if ":" not in kv:
            raise ValueError("分段要写成 name:pattern，收到 %r" % kv)
        name, pat = [s.strip() for s in kv.split(":", 1)]
        if pat not in PATTERNS:
            raise ValueError("分段 %r 的模式 %r 不认识（可选 %s）"
                             % (name, pat, sorted(PATTERNS)))
        out.append({"name": name, "pattern": pat})
    if not out:
        raise ValueError("--segments 为空")
    return out


def layer_floor(segments, bytes_mb=None, launch_us=LAUNCH_COST_US,
                bw_gb_s=1730.0):
    """层的下限 = Σ段字节/带宽 + 段数 × 单次 launch 成本。**两个分量分开报。**

    为什么分开：A 臂赢我们就是用 CUDA graph 把 6 次发射收成 1 次。
    如果只报一个合成数，agent 看不出「该先消除 launch，还是该调 tiling」。
    分开报之后，结论是可直接执行的：launch 占大头 ⇒ 先融合/收发射。
    """
    n = len(segments)
    launch = n * launch_us
    byte_us = None
    if bytes_mb:
        byte_us = float(bytes_mb) * 1e6 / (bw_gb_s * 1e3)
    total = launch + (byte_us or 0.0)
    note = ("launch 主导：先做融合 / 合并发射 / CUDA graph，别先调 tiling"
            if launch >= max(0.7 * total, 1e-9) else
            "字节主导：先降搬运量（融合边界、布局）")
    return {"floor_us": round(total, 1),
            "byte_component_us": None if byte_us is None else round(byte_us, 1),
            "launch_component_us": round(launch, 1),
            "n_segments": n, "launch_us_per_seg": launch_us,
            "note": note}


def generate(name, title, family, math, shape_text, inputs_text,
             outputs_text, pattern, write=True, do_register=True,
             shapes=None, segments=None, task_tag=None, task_tol=None):
    """完整一步：算 bytes → 建卡 → 建 contract → 建 _common → 算 floor。

    返回报告 dict。**不写一个看起来完整但算错的产物**：
    任何一步算不出来就明说，不猜。
    """
    shape = parse_shape(shape_text)
    inputs = parse_io(inputs_text)
    outputs = parse_io(outputs_text)

    # **复合算子不能用一个 pattern 概括**。实测（2026-11-25）：一个
    # 「add + RMSNorm + SwiGLU」的题目，既有 elementwise（x+r）、又有归约
    # （rmsnorm）、又有两个 GEMM（h@W_gate / h@W_up）。硬套 elementwise
    # 会把 201MB 当成全部成本，漏掉 FLOPs 主导的那部分 —— 分母只有一半。
    multi = [kw for kw in (" @ ", "matmul", "gemm", "rmsnorm", "layernorm",
                           "sum(", "mean(", "reduce", "softmax", "topk")
             if kw in str(math).lower() or kw in str(math)]
    has_gemm = any(k in str(math) for k in (" @ ", "matmul", "gemm"))
    if has_gemm and pattern not in ("gemm", "layer"):
        raise ValueError(
            "math 里有矩阵乘（%s），但 pattern=%r。**复合算子要拆开**："
            "GEMM 由 FLOPs 约束、elementwise 由字节约束，两种分母不能混。"
            "先用 --pattern gemm 建 GEMM 那部分，再单独建 elementwise 部分。"
            % (", ".join(k for k in ("@",) if k in str(math)), pattern))
    if pattern != "layer" and len([k for k in multi if k in str(math).lower()]) >= 3:
        raise ValueError(
            "math 里出现 %d 个不同机制（%s）—— 这多半是**复合算子**，"
            "不该用单一 pattern。请拆成多个子算子分别 bootstrap，"
            "再决定是否值得融合（融合前先问两半的最优 CTA 粒度是否相容）。"
            % (len(multi), multi))
    fam = set(FAMILY_PATTERN.get(family, set()))
    if fam and pattern not in fam:
        raise ValueError(
            "family=%r 与访问模式 %r 不匹配（%r 通常是 %s）。"
            "**访问模式决定分母**，写错会让结论方向反 —— 请确认后重试。"
            % (family, pattern, family, sorted(fam)))

    bytes_mb, detail = compute_bytes(inputs, outputs, shape, pattern)
    card = build_card(name, title, family, math, shape, inputs, outputs, pattern)

    out = {"card": card, "bytes_mb": bytes_mb, "detail": detail,
           "shape": shape, "pattern": pattern, "written": [],
           "shapes": shapes, "segments": segments}

    # layer 的地板：Σ段字节 + 段数×launch，两个分量分开报。
    # **没声明分段就不给数**（null + why），不许静默给 0 也不许假装算过。
    if pattern == "layer":
        if segments:
            lf = layer_floor(segments, bytes_mb)
            card.setdefault("floor_inputs", {})["layer_floor"] = lf
            out["layer_floor"] = lf
            out["floor_note"] = ("layer 地板 %.1fus = 字节 %s + %d 段×%.0fus；%s"
                                 % (lf["floor_us"], lf["byte_component_us"],
                                    lf["n_segments"], lf["launch_us_per_seg"],
                                    lf["note"]))
        else:
            card.setdefault("floor_inputs", {})["layer_floor"] = None
            out["layer_floor"] = {"floor_us": None,
                                  "reason": "未声明分段，无法计算（--segments a:gemm,b:reduce,...）"}
            out["floor_note"] = "layer 但没给 --segments：floor 留空，不猜。"

    # floor：有 bytes 就立刻算，让语言路由有输入
    if bytes_mb:
        card["floor_inputs"].update({
            "bytes_mb": bytes_mb, "t_source": "derived",
            "basis": "bootstrap 按访问模式 %s 算出：%s"
                     % (pattern, " + ".join("%s(%s)=%dB" % (d["tensor"], d["kind"],
                                                            d["bytes"]) for d in detail))})
        out["floor_note"] = ("bytes=%.3f MB（pattern=%s）。**还没有 t_actual**，"
                             "所以 remaining 算不出来 —— 先跑一次实现拿到实测值。"
                             % (bytes_mb, pattern))
    if write:
        CARDS.mkdir(parents=True, exist_ok=True)
        cf = CARDS / ("%s.yaml" % name)
        if cf.exists():
            raise ValueError("卡 %s 已存在 —— bootstrap 不覆盖既有卡" % cf)
        import yaml
        cf.write_text(yaml.safe_dump(card, allow_unicode=True, sort_keys=False),
                      encoding="utf-8")
        out["written"].append(str(cf))

        sd = SKILLS / ("op-%s" % name)
        sd.mkdir(parents=True, exist_ok=True)
        ct = sd / "contract.yaml"
        ct.write_text(render_contract(name, math, inputs, outputs, task_tol),
                      encoding="utf-8")
        out["written"].append(str(ct))
        cm = sd / "_common.py"
        cm.write_text(build_common(name, inputs, math), encoding="utf-8")
        out["written"].append(str(cm))
        sh = sd / "shapes.yaml"
        # **有题面时 key 必须逐字是题面 uuid**：交付物按 shapes 名出 uuid，
        # 名字一变就判 invalid:deliverable_schema（2026-12-01 C 臂翻车点）。
        if shapes:
            sh_doc = {u: {"params": p,
                          "note": "from %s/workload.jsonl" % (task_tag or "task")}
                      for u, p in shapes.items()}
        else:
            sh_doc = {"s0": {"params": shape, "note": "bootstrap 生成"}}
        sh.write_text(yaml.safe_dump(sh_doc, allow_unicode=True, sort_keys=False),
                      encoding="utf-8")
        out["written"].append(str(sh))
        # SKILL.md 与 variants.yaml 也一起生成 —— 少了它们卡是「半张」，
        # 每次都要人补（实测：第一张 bootstrap 卡就是漏了这两个）。
        sk = sd / "SKILL.md"
        sk.write_text(build_skill_md(name, title, math, inputs, outputs,
                                     pattern, bytes_mb), encoding="utf-8")
        out["written"].append(str(sk))
        vf = sd / "variants.yaml"
        vf.write_text(yaml.safe_dump(
            build_variants_yaml(name, inputs, outputs, pattern),
            allow_unicode=True, sort_keys=False), encoding="utf-8")
        out["written"].append(str(vf))

        # ---- 候选队列 + A/B 适配器（2026-11-27 补）----
        # 之前只生成到 variants.yaml 就结束了。后果：`loop.py run` 既没有
        # 队列（拒绝"不在 candidates.yaml 里"）也没有 bench/ab.py（拒绝
        # "本卡没有 A/B 适配器"）——"建卡 → 闭环"必然断在最后一环，
        # 实测 agent 建完卡就退回手搓测量。
        cf2 = sd / "candidates.yaml"
        _cand_doc = build_candidates_yaml(
            name, pattern, bytes_mb,
            shape_names=list(shapes) if shapes else None)
        # B1 数据契约自检：生成的队列必须能过 optimization_candidate_problems。
        # 这里是**反向**用法 —— 如果哪天有人把一条 direction≠baseline 的候选
        # 直接塞进 bootstrap（而没有 source/trigger 读数），建卡当场失败，
        # 而不是等统计时才发现「80% 无方向」。
        _cand_probs = optimization_candidate_problems(_cand_doc)
        if _cand_probs:
            raise RuntimeError(
                "bootstrap 生成的 candidates 违反 B1 数据契约：\n  - "
                + "\n  - ".join(_cand_probs))
        cf2.write_text(yaml.safe_dump(_cand_doc, allow_unicode=True,
                                      sort_keys=False), encoding="utf-8")
        out["written"].append(str(cf2))
        out["candidate_contract"] = {"ok": True,
                                     "optimization_candidates": 0}

        bd = sd / "bench"
        bd.mkdir(parents=True, exist_ok=True)
        ab = bd / "ab.py"
        ab.write_text(build_ab_py(), encoding="utf-8")
        out["written"].append(str(ab))
        # 精度适配器。少了它 loop.py 会静默跳过精度门（文件存在性判断），
        # 新卡永远 acc_ok=False —— 能跑但拿不出结论。
        ap = bd / "acc_probe.py"
        ap.write_text(build_acc_probe().replace("__OP__", name), encoding="utf-8")
        # 基线晋升历史（模板）：每张卡都要有，`loop.py promote` 往里追加、
        # `loop.py run` 用它做防偷换校验、`scripts/baseline_history.py` 聚合跨卡复用。
        bh = sd / "baseline_history.yaml"
        if not bh.is_file():
            tpl = REPO / "Plugins/ops/engine/templates/baseline_history.yaml"
            bh.write_text(tpl.read_text(encoding="utf-8") if tpl.is_file()
                          else "# 基线晋升历史（只追加）\n", encoding="utf-8")
            out["written"].append(str(bh))
        out["written"].append(str(ap))

        # 卡内索引（≤20 行）：agent 进卡只读这一页，不再通读 SKILL.md。
        # 与 scripts/gen_card_index.py 同一实现，幂等（内容没变不重写）。
        idx = write_card_index(sd)
        if idx.get("path"):
            out["written"].append(str(idx["path"]))
        elif idx.get("error"):
            out["index_error"] = idx["error"]

        # ---- 登记进仓库（2026-11-27 补）----
        # 之前到这里就结束了：卡能进 `loop.py status`，但**仓库不认它** ——
        # registry / ops/SKILL.md / op-atlas/INDEX.md 三处全缺，
        # 全仓测试因此多出 14 个红（实测 op-gated-add）。
        if do_register:
            skv = yaml.safe_load(vf.read_text(encoding="utf-8")).get("variants") or []
            probs = register(card, skill_variants=skv)
            out["registered"] = not probs
            out["register_problems"] = probs
        out["gaps_note"] = (
            "gaps.md 是全局生成物：重算会改写**所有**卡的「连续缺证据批数」"
            "（可能把别人的卡推到「连续 ≥2 批 → 降级 draft」），所以 bootstrap "
            "不碰它。需要时手动跑 python3 -I scripts/gen_gaps.py 并单独提交。")
    return out


def adopt(src_dir, do_register=True):
    """把**已存在**的一张卡（通常是沙箱里 pyd 出来的）领养进仓库。

    ## 为什么需要它（2026-12-02，卡了 10 小时）

    `generate()` 只能注册**它自己刚建**的卡：三个 sync_* 全在 generate 内部调用，
    没有外部入口。于是沙箱 `/tmp/e2e/.../op-moe-layer-l1` 跑出 24 条迭代记录后，
    没有任何一条命令能把它搬进仓库 —— 手搬目录 + 手改 registry/SKILL 必然
    漏一处，而 `Plugins/ops/tests/test_doc_links.py` 强制三方一致，漏一处就红。
    代价：这张卡在 /tmp 里躺了 10 小时，24 条记录随时可能随容器重启消失。

    ## 做什么

    1. 读 `contract.yaml` 的 `op:` 得卡名（回退目录名）
    2. 拷卡目录 → `Plugins/ops/skills/<name>`（排除 __pycache__）
    3. 拷 atlas 卡 → `Plugins/ops/op-atlas/cards/<name>.yaml`（向上找源仓的 atlas）
    4. 跑 `register()`：registry.json / ops/SKILL.md / op-atlas/INDEX.md 三处登记
    5. 写卡内索引 `INDEX.md`

    **不覆盖任何已存在的目标**：宁可报错，也不要把仓库里的东西冲掉。
    """
    import shutil

    src = Path(src_dir).resolve()
    if not src.is_dir():
        raise ValueError("不是目录：%s" % src)
    if not (src / "contract.yaml").is_file():
        raise ValueError("没有 contract.yaml，不像一张卡：%s" % src)

    # 1) 卡名：contract 的 op: 优先
    name = None
    for line in (src / "contract.yaml").read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("op:"):
            name = line.split(":", 1)[1].strip().strip("\"'")
            break
    name = name or src.name
    if not name.startswith("op-"):
        name = "op-" + name
    skill_name = name[3:] if name.startswith("op-") else name

    out = {"src": str(src), "name": name, "written": [],
           "registered": None, "register_problems": None, "index_error": None}

    # 2) 拷卡目录
    dst = SKILLS / name
    if dst.exists():
        raise ValueError("目标已存在，不覆盖：%s" % dst)
    shutil.copytree(src, dst,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"))
    out["written"].append(str(dst))

    # 3) 找源仓的 atlas 卡（从 src 向上找 op-atlas/cards/<name>.yaml）
    atlas_src = None
    # atlas 卡文件名**不带 op- 前缀**（cards/moe-pipeline-fusion.yaml 对应
    # skills/op-moe-pipeline-fusion），这是本仓的实际约定，别想当然。
    for p in src.parents:
        cand = p / "op-atlas" / "cards" / ("%s.yaml" % skill_name)
        if cand.is_file():
            atlas_src = cand
            break
    card = None
    if atlas_src is not None:
        import yaml as _yaml
        card = _yaml.safe_load(atlas_src.read_text(encoding="utf-8")) or {}
        # atlas 卡文件名**不带 op- 前缀**（cards/moe-pipeline-fusion.yaml 对应
        # skills/op-moe-pipeline-fusion），这是本仓的实际约定。
        cf = CARDS / ("%s.yaml" % skill_name)
        if not cf.exists():
            CARDS.mkdir(parents=True, exist_ok=True)
            shutil.copy2(atlas_src, cf)
            out["written"].append(str(cf))
    if card is None:
        # 没有 atlas 卡就现造一个最小可注册的
        card = {"id": skill_name, "family": "unknown", "status": "draft",
                "title": name,
                "note": "adopt 生成：源目录没有找到 atlas 卡，字段待人工补全"}
        cf = CARDS / ("%s.yaml" % skill_name)
        if not cf.exists():
            CARDS.mkdir(parents=True, exist_ok=True)
            import yaml as _yaml2
            cf.write_text(_yaml2.safe_dump(card, allow_unicode=True,
                                           sort_keys=False), encoding="utf-8")
            out["written"].append(str(cf))
        out["written"].append("(atlas 卡缺失，已生成最小卡；字段待人工补全)")

    # 4) 登记（registry / ops/SKILL.md / atlas INDEX）
    if do_register:
        import yaml as _yaml
        skv = []
        vf = dst / "variants.yaml"
        if vf.is_file():
            try:
                skv = (_yaml.safe_load(vf.read_text(encoding="utf-8")) or {}).get("variants") or []
            except Exception:                        # noqa: BLE001
                skv = []
        probs = register(card, skill_variants=skv)
        out["registered"] = not probs
        out["register_problems"] = probs

    # 5) 卡内索引
    try:
        idx = write_card_index(dst)
        if idx.get("path"):
            out["written"].append(str(idx["path"]))
        elif idx.get("error"):
            out["index_error"] = idx["error"]
    except Exception as e:                           # noqa: BLE001
        out["index_error"] = str(e)[:200]
    return out


def selftest():
    """**反向优先**：先证明它拦得住那些会让分母出错的输入。"""
    # ① 正常：add 类，2 读 1 写
    r = generate("t-add", "t", "elementwise", "y = x1 + x2", "M=1024,H=4096",
                 "x1:bf16[M,H], x2:bf16[M,H]", "y:bf16[M,H]",
                 "elementwise-2in", write=False)
    # 1024*4096*2B * 3 = 25.166 MB
    assert abs(r["bytes_mb"] - 25.166) < 0.01, r["bytes_mb"]
    print("[ok] 正向：2 读 1 写 = 25.166 MB（1024×4096×2B×3）")

    # ② 反向：family 与 pattern 不匹配 —— 分母会错，必须拒
    try:
        generate("t-bad", "t", "gemm", "y = A@B", "M=1024,N=1024,K=1024",
                 "A:bf16[M,K], B:bf16[K,N]", "C:bf16[M,N]", "elementwise", write=False)
    except ValueError as e:
        assert "不匹配" in str(e), e
        print("[ok] 反向：gemm 配 elementwise 被拒（访问模式决定分母，写错方向就反）")
    else:
        raise AssertionError("family/pattern 不匹配应当被拒")

    # ③ 反向：维度名不在 shape 里 —— 会算出错的 bytes
    try:
        generate("t-bad2", "t", "elementwise", "y = x", "M=1024",
                 "x:bf16[M,H]", "y:bf16[M,H]", "elementwise", write=False)
    except ValueError as e:
        assert "不在形状" in str(e), e
        print("[ok] 反向：维度 H 不在形状里被拒（否则 bytes 会算成只乘 M）")
    else:
        raise AssertionError("维度缺失应当被拒")

    # ④ 反向：不覆盖既有卡
    try:
        generate("rmsnorm-fused", "t", "norm", "y=x", "M=8,H=8",
                 "x:bf16[M,H]", "y:bf16[M,H]", "reduce", write=True)
    except ValueError as e:
        assert "已存在" in str(e), e
        print("[ok] 反向：不覆盖既有卡")
    else:
        raise AssertionError("既有卡应被拒")

    # ⑤ 正向：GEMM 不走 bytes 分母
    r2 = generate("t-gemm", "t", "gemm", "C=A@B", "M=1024,N=1024,K=1024",
                  "A:bf16[M,K], B:bf16[K,N]", "C:bf16[M,N]", "gemm", write=False)
    assert r2["bytes_mb"] is None, r2["bytes_mb"]
    print("[ok] 正向：gemm 不产出 bytes 分母（由 flops 约束）")

    # ⑦ 反向：必须生成 bench/acc_probe.py。
    # 没有它 loop.py 的 `(card / acc_adapter).exists()` 为假，整块精度检查
    # **静默跳过**，新卡 acc_ok 恒 False —— 能跑但永远拿不出可 claim 的结论。
    # 实测 2026-11-28：op-gated-add / op-silu-mul 两张卡都栽在这。
    tpl = REPO / "Plugins/ops/engine/templates/acc_probe_generic.py"
    assert tpl.is_file(), "缺少精度适配器模板 %s" % tpl
    probe = build_acc_probe()
    for must in ("qscale", "ref_absmax", "max_ulp", "nonfinite"):
        assert must in probe, "模板缺字段 %r —— loop.py 的 ADAPTER_ACC 契约不满足" % must
    compile(probe.replace("__OP__", "t"), "<acc_probe>", "exec")
    print("[ok] 反向：生成的卡带 bench/acc_probe.py，且满足 ADAPTER_ACC 契约（可编译）")

    # ⑥ 反向：生成的卡必须过仓库级 schema —— 不是「能跑」就算数
    card = build_card("t-schema", "t", "elementwise", "y = x + gate * s",
                      {"M": 8, "H": 8},
                      parse_io("x:bf16[M,H], gate:bf16[M,H]"),
                      parse_io("y:bf16[M,H]"), "elementwise-2in")
    sem = card["semantics"]
    assert set(sem) <= {"formula", "inputs", "outputs", "traffic_passes",
                        "mutates_inputs"}, sem
    tp = sem["traffic_passes"]
    assert tp["reads"] > 0 and tp["writes"] == len(sem["outputs"]), tp
    assert tp["passes"] == tp["reads"] + tp["writes"], tp
    assert card["variants"] and all(v.get("role") for v in card["variants"])
    assert card["baseline_ref"].get("no_baseline_reason"), card["baseline_ref"]
    assert card["last_verdict"]["ratio"] is None, card["last_verdict"]
    print("[ok] 反向：生成的卡 semantics/variants/baseline_ref/ratio 全部合 schema")

    # ⑦ 反向：ab.py 必须默认跑 bench_preflight（否则新卡又红一条）
    ab = build_ab_py()
    for need in ("bench_preflight", "skip_preflight", "if not a.skip_preflight:"):
        assert need in ab, "ab.py 缺 %r" % need
    compile(ab, "<ab.py>", "exec")     # 注入后必须还是合法 Python
    print("[ok] 反向：bench/ab.py 默认执行 bench_preflight 且可编译")

    # ⑧ 反向：散文 expect 必须带 expect_confidence，否则 check_expect 红
    cand = build_candidates_yaml("t-c", "elementwise", 1.0)["candidates"][0]
    assert cand.get("expect_confidence") == "low" and cand.get("expect_basis"), cand
    print("[ok] 反向：散文 expect 自带 expect_confidence: low + basis")

    # ⑨ B1 数据契约（反向优先）：bootstrap 自己产出的队列必须合规
    doc = build_candidates_yaml("t-b1", "elementwise-2in", 1.0)
    assert not optimization_candidate_problems(doc), \
        optimization_candidate_problems(doc)
    assert doc["optimization_candidates"]["available"] is False
    # 优化候选缺 source/trigger 读数 → 必须报
    bad = {"candidates": [{"id": "x", "direction": "occupancy"}]}
    probs = optimization_candidate_problems(bad)
    assert any("source" in p for p in probs), probs
    assert any("trigger_metric" in p for p in probs), probs
    # 优化候选把「未采到」当读数 → 必须报（不许以推断代替记录）
    half = {"candidates": [{"id": "x", "direction": "occupancy",
                            "source": "method_options",
                            "trigger_metric": "SQ_INSTS_MMOP",
                            "trigger_reading": {"status": "uncollected"}}]}
    assert any("必须 measured" in p
               for p in optimization_candidate_problems(half)), half
    # calibration 不写 counts_as_optimization → 必须报（剔不出分母）
    cal = {"candidates": [{"id": "b", "direction": "baseline",
                           "purpose": "calibration"}]}
    assert any("counts_as_optimization" in p
               for p in optimization_candidate_problems(cal)), cal
    print("[ok] 反向：B1 契约拦得住「无 source / 无 trigger 读数 / calibration 未标记」")

    print("selftest PASS")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", help="算子 id（建卡用）")
    ap.add_argument("--force-new-card", action="store_true",
                    help="卡已存在且带知识资产时仍强制重建（历史会丢）")
    ap.add_argument("--title", default="", help="中文标题")
    ap.add_argument("--family", help="validate.py 的 FAMILIES 之一")
    ap.add_argument("--math", default="TODO: 写出数学", help="数学表达式")
    ap.add_argument("--shape", help="M=8192,H=4096")
    ap.add_argument("--inputs", help="x:bf16[M,H], residual:bf16[M,H]")
    ap.add_argument("--outputs", help="y:bf16[M,H]")
    ap.add_argument("--pattern", default=None, choices=sorted(PATTERNS),
                    help="访问模式；不给时 from-task 按 family 推断，否则 elementwise-2in")
    ap.add_argument("--from-task",
                    help="opbench 题目目录：从 definition.json + workload.jsonl "
                         "推导形状/IO/uuid（uuid 逐字来自题面，这是交付物对得上的前提）")
    ap.add_argument("--segments",
                    help="layer 的分段：gate:reduce,dispatch:gather,gemm_up:gemm,...")
    ap.add_argument("--dry-run", action="store_true", help="只算不写")
    ap.add_argument("--no-register", action="store_true",
                    help="只建卡，不登记进 registry / ops/SKILL.md / op-atlas/INDEX.md"
                         "（会导致全仓一致性测试变红；只在调试时用）")
    ap.add_argument("--adopt", metavar="CARD_DIR",
                    help="把已存在的一张卡领养进仓库（拷目录 + 三处登记）。"
                         "给沙箱里 pyd 出来的卡用；不覆盖已存在目标")
    ap.add_argument("--check-candidates", metavar="CARD_DIR", default=None,
                    help="只校验一张卡的 candidates.yaml 是否满足 B1 数据契约"
                         "（优化候选必须有 source=method_options + PMC trigger 读数；"
                         "校准必须标 counts_as_optimization: false）。rc=1 表示不合规")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if a.check_candidates:
        return check_candidate_file(Path(a.check_candidates))
    if a.adopt:
        try:
            r = adopt(a.adopt, do_register=not a.no_register)
        except (ValueError, OSError) as e:
            print("拒绝：%s" % e, file=sys.stderr)
            return 1
        print(json.dumps(r, ensure_ascii=False, indent=2))
        return 0 if not (r.get("register_problems") or []).__len__() else 1

    shapes, task_tag, tol = None, None, None
    if a.from_task:
        t = read_task(a.from_task)
        task_tag = Path(a.from_task).name
        a.name = a.name or t["name"]
        a.family = a.family or t["family"]
        a.shape = a.shape or t["shape_text"]
        a.inputs = a.inputs or t["inputs_text"]
        a.outputs = a.outputs or t["outputs_text"]
        if not a.math or a.math.startswith("TODO"):
            a.math = t["math"]
        shapes, tol = t["shapes"], t["tolerance"]
        if a.pattern is None:
            # 多段层的题面（moe/attention）默认按 layer 建，不压成单段
            a.pattern = "layer" if a.family in ("moe", "attention") else "gemm"
    if a.pattern is None:
        a.pattern = "elementwise-2in"
    if not (a.name and a.family and a.shape and a.inputs and a.outputs):
        ap.error("需要 --name --family --shape --inputs --outputs"
                 "（或用 --from-task <题目目录>；或 --selftest）")

    segments = parse_segments(a.segments) if a.segments else None
    if segments and a.pattern != "layer":
        ap.error("--segments 只对 --pattern layer 有意义（现在是 %r）" % a.pattern)

    # ── P3（2026-12-05）：卡名冲突守卫 ──
    #
    # 实测 attempt-50：它跑 `--from-task tasks/moe-layer-l1-opt`，
    # bootstrap 按 task 目录名建了**空卡** `op-moe-layer-l1-opt`
    # （knowledge/ 空、无 kernels/、无 memory/ledger.jsonl），
    # 而带全部知识的老卡 `op-moe-layer-l1` 就在同一个 skill 树里。
    # 后果：它花了 20+ 次工具调用去 attempt-26/29 手工搬 champion
    # impl-kpack 的 baseline + adapter，才让 kernel_trace 跑通 ——
    # 整轮预算（2400s）大半花在填自己挖的坑上。
    #
    # 铁律：**同名卡已有知识资产时，不许覆盖成空卡**。
    # 判定依据是「有没有真资产」，不是「目录在不在」：
    #   · knowledge/ 下有文件、或 memory/ledger.jsonl 存在 ⇒ 有资产 ⇒ 拒建
    #   · 只有骨架（SKILL.md/_common.py 等 bootstrap 自己会写的）⇒ 允许重建
    #
    # 逃生口：`--force-new-card`（确实要另起一张干净卡时用）。
    if not a.dry_run and not getattr(a, "force_new_card", False):
        _existing = SKILLS / ("op-%s" % a.name)
        _assets = []
        _kdir = _existing / "knowledge"
        if _kdir.is_dir():
            _assets += ["knowledge/%s" % f.name for f in sorted(_kdir.iterdir())[:3]]
        _ledger = _existing / "memory" / "ledger.jsonl"
        if _ledger.is_file():
            try:
                _n = sum(1 for _ in _ledger.open(encoding="utf-8", errors="replace")
                         if _.strip())
            except OSError:
                _n = 0
            if _n:
                _assets.append("memory/ledger.jsonl（%d 条历史）" % _n)
        _kernels = _existing / "kernels"
        if _kernels.is_dir() and any(_kernels.iterdir()):
            _assets.append("kernels/")
        if _assets:
            print("拒绝：卡 op-%s 已存在且带知识资产 —— 重建会把它清成空卡。\n"
                  "已有资产：%s\n"
                  "该卡的历史（已证伪清单 / champion / 账本）就在这些文件里，"
                  "覆盖掉等于让 agent 从零开始。\n"
                  "怎么办：\n"
                  "  · 要接着优化这张卡 → **不要跑 bootstrap**，直接用现有卡：\n"
                  "      python3 -I <skill>/Plugins/ops/engine/loop.py -C %s status\n"
                  "  · 确实要另起一张干净卡 → 加 --force-new-card（历史会丢）"
                  % (a.name, "、".join(_assets), _existing), file=sys.stderr)
            return 1

    try:
        r = generate(a.name, a.title or a.name, a.family, a.math, a.shape,
                     a.inputs, a.outputs, a.pattern, write=not a.dry_run,
                     do_register=not a.no_register, shapes=shapes,
                     segments=segments, task_tag=task_tag, task_tol=tol)
    except (ValueError, RuntimeError) as e:
        print("拒绝：%s" % e, file=sys.stderr)
        return 1
    print(json.dumps({"bytes_mb": r["bytes_mb"], "pattern": r["pattern"],
                      "detail": r["detail"], "written": r["written"],
                      "shapes": r.get("shapes"),
                      "layer_floor": r.get("layer_floor"),
                      "floor_note": r.get("floor_note"),
                      "registered": r.get("registered"),
                      "register_problems": r.get("register_problems"),
                      "index_error": r.get("index_error"),
                      "gaps_note": r.get("gaps_note")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
