#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""loop.py 的输出契约 + 引擎公共设施（P3.3 从 loop.py 剥出的 L1 层）。

包含：`--json` 契约（stdout 只留契约行、日志走 stderr）、给 agent 的
命令串格式化、仓库/引擎路径解析、按路径加载兄弟模块、卡读取（含单文件
部署的兜底读卡器）、measure_mode / caliber / floor / nextstep 加载。

**纯搬运**：函数体与 loop.py 原实现逐字一致，只是换了物理位置。"""

import datetime
import json
import os
import re
import subprocess
import sys
import traceback
import tempfile
import time
from pathlib import Path

# ---- P3.3：兄弟模块加载（复用 engine/_loader.py 的唯一实现）----
_ENGINE_DIR = Path(__file__).resolve().parent
if str(_ENGINE_DIR) not in sys.path:
    # `python3 -I` 下脚本目录不进 sys.path（同 deliverable.py / yaml_edit.py）
    sys.path.insert(0, str(_ENGINE_DIR))
from _loader import sibling as _loader_sibling  # noqa: E402


def _sibling(name):
    """加载 engine/ 下的兄弟模块；**文件不存在时返回 None**。

    与 loop.py::_engine 同一语义、同一个 sys.modules key（`_ops_engine_<name>`）；
    真正的加载实现只有 `engine/_loader.py::sibling` 一份。
    """
    if not (_ENGINE_DIR / (name + ".py")).is_file():
        return None
    return _loader_sibling(name)


_CARD = None  # 占位；下面按原文搬入（_FallbackCard + _CARD 加载）
_engine = _sibling  # 与 loop.py::_engine 同实现（本模块搬入的代码按原名调用）


OK, WARN = "\033[32m", "\033[33m"  # 两个都被 loop.py::_REEXPORTS 按名 getattr 再导出，不能删


REPO_ROOT = next((p for p in Path(__file__).resolve().parents if (p / ".git").exists()),
                 Path(__file__).resolve().parents[3])



def _agent_cmd(rel_script, args=""):
    """**给 agent 的命令**：脚本路径绝对化。这是唯一入口。

    ## 为什么必须唯一（2026-12-03 真臂实测）

    臂里 cwd = `attempt-1/`，它的 `scripts/` 是 **agent 自己的**（impl_b.py / kernels.py），
    仓库脚本在 `attempt-1/skill/scripts/`。裸相对路径 `scripts/x.py` 必失败。

    实测：`toolbox.render` 修好后，agent 仍试了 `python3 -I scripts/advance.py`
    → 失败 → 放弃 → 注册表工具使用数仍为 0。
    原因是 status 里还有别处打印裸相对路径（「多轮编排」那段）。

    **规则：凡打印给 agent 的命令都必须走这里。**
    """
    try:
        p = (REPO_ROOT / str(rel_script)).resolve()
    except (OSError, ValueError):
        p = REPO_ROOT / str(rel_script)
    a = str(args or "").strip()
    return ("python3 -I %s %s" % (p, a)).strip()



class _FallbackCard:
    """`engine/card.py` 缺失时的最小读卡器 —— **只用于单文件部署**。

    为什么需要它（这不是"再写一份读卡实现"的借口，是一个真实的部署约束）：
    仓库里存在只安装 `engine/loop.py` 的布局 —— `scripts/opgate_checks.py` 的
    方向预算门就是 `python3 -I <装好的>/engine/loop.py -C <卡> queue`，而
    `tests/test_ops_gate.py` 的夹具按这个布局**只拷 loop.py**（它模拟的是
    插件安装后的树）。这两处都不在本轮允许改动的范围内，而让门禁崩掉等于
    让所有 commit 被拦。

    所以 loop.py 必须能单文件跑。口径上它**不是第二套判据**：读的文件、
    归一化规则（裸 list → dict、五段缺省）、报错文案都与 card.py 一致，
    少的只有 `runs/advance/overlay.yaml` 合并 —— 单文件部署里没有 advance，
    也就不存在 overlay。

    它不会悄悄生效：构造时往 stderr 打一行告警。缺少这一行，两个实现哪天
    分叉了没有任何人会发现。
    """

    #: `config` 段缺失时的空容器表（与 card.py::_SECTIONS 同值）
    SECTIONS = (("defaults", dict), ("directions", list), ("candidates", list),
                ("refuted", list), ("stalled", list))

    def __init__(self):
        print("[engine] 警告：engine/card.py 不存在，读卡降级为 loop.py 内置实现"
              "（单文件部署；overlay 不参与合并）", file=sys.stderr)

    def read_yaml(self, path, default=None):
        try:
            import yaml
            d = yaml.safe_load(Path(str(path)).read_text(encoding="utf-8"))
        except (OSError, ValueError, ImportError):
            return {} if default is None else default
        if d is None:
            return {} if default is None else default
        return d

    def load_candidates(self, card):
        p = Path(str(card)) / "candidates.yaml"
        d = self.read_yaml(p, {}) if p.exists() else {}
        if isinstance(d, list):
            d = {"candidates": d}
        if not isinstance(d, dict):
            raise SystemExit(
                "candidates.yaml 必须是 dict 或 list，实际是 %s：%s"
                % (type(d).__name__, p))
        for key, ctor in self.SECTIONS:
            d.setdefault(key, ctor())
        return d

    def load_contract_tol(self, card, default=2e-3):
        p = Path(str(card)) / "contract.yaml"
        if not p.exists():
            return default
        c = self.read_yaml(p, {})
        for path in (("tolerance", "vs_fp32_ref", "max_abs"), ("tolerance", "max_abs")):
            node = c
            for k in path:
                node = node.get(k) if isinstance(node, dict) else None
                if node is None:
                    break
            if isinstance(node, (int, float)):
                return float(node)
        return default

    def load_roofline(self, card):
        p = Path(str(card)) / "roofline.json"
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return d if isinstance(d, dict) else {}

    def load_variants(self, card):
        d = self.read_yaml(Path(str(card)) / "variants.yaml", {})
        vs = d.get("variants") if isinstance(d, dict) else d
        return [v for v in (vs or []) if isinstance(v, dict)]

    def load_directions(self, card):
        return [d for d in (self.load_candidates(card).get("directions") or [])
                if isinstance(d, dict)]



# 读卡的唯一实现搬到了 engine/card.py：`candidates.yaml` 的两种顶层格式
# （dict / 裸 list）与 runs/advance/overlay.yaml 合并都在那里。这里 re-export
# 是**对外契约**——测试、shim、别的插件都直接点名 `loop.load_candidates`。
# 别名用 `_CARD` 而不是 `card`：本文件里 `card` 是一个用了上百次的**参数名**
# （卡片目录），同名会把这个模块对象整个遮住，而这类错只在被调用到的那条分支炸。
_CARD = _sibling("card")

if _CARD is None:                       # 单文件部署（见 _FallbackCard）
    _CARD = _FallbackCard()



def _load_measure_mode():
    """加载 scripts/tools/measure_mode.py —— measure_mode 的**唯一真源**。

    用 importlib 按路径加载，而不是 `import measure_mode`：loop.py 平时以
    `python3 -I .../loop.py` 运行，-I 会把脚本目录（不是仓库根）放进 sys.path，
    直接 import 会落空。加载失败时（例如被人单独拷走）返回 None，
    调用方把「没有真源」判成不可主张，而不是放行。
    """
    import importlib.util
    p = REPO_ROOT / "scripts" / "tools/measure_mode.py"
    try:
        spec = importlib.util.spec_from_file_location("_op_measure_mode", str(p))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_op_measure_mode"] = mod
        spec.loader.exec_module(mod)
        return mod
    except (OSError, AttributeError, ImportError):
        return None



measure_mode = _load_measure_mode()



def _load_caliber():
    """加载 `engine/caliber.py`（五元组）。与 `_load_measure_mode` 同一套路。"""
    import importlib.util as _ilu
    p = Path(__file__).resolve().parent / "caliber.py"
    try:
        spec = _ilu.spec_from_file_location("_op_caliber", str(p))
        mod = _ilu.module_from_spec(spec)
        sys.modules["_op_caliber"] = mod
        spec.loader.exec_module(mod)
        return mod
    except (OSError, AttributeError, ImportError):
        return None



caliber = _load_caliber()



def _c(s, color):
    return s if not sys.stdout.isatty() else color + s + "\033[0m"



# ---------------------------------------------------------------- --json 契约
# 约定：带 `--json` 时 **stdout 只放机器可读的 JSON**，人读日志一律走 stderr。
# 这样 `... --json | python3 -m json.tool` 永远能直接吃（L3「输出默认机器可读」）。
#
# 实现：main() 在 json 模式下把 sys.stdout 临时指向 stderr，并在这里记下真正的
# stdout；命令里所有 `print(...)` 因此自动变成日志（stderr），只有显式走
# `_json_line(...)` 的那一行会回到 stdout。默认（不带 --json）行为完全不变。
_REAL_STDOUT = None

_JSON_EMITTED = False

_JSON_MODE = False



def _want_json(a):
    """命令行是 dest=json_out，少数老调用方/测试用 json= —— 两者都认。"""
    return bool(getattr(a, "json_out", False) or getattr(a, "json", False))



def _json_line(obj):
    """把一段已序列化的 JSON 写到真正的 stdout，并标记「本命令已给过契约行」。"""
    global _JSON_EMITTED
    print(obj, file=(_REAL_STDOUT if _REAL_STDOUT is not None else sys.stdout))
    _JSON_EMITTED = True


def _json_default(o):
    """`json.dumps(default=)`：YAML 日期 → ISO-8601 字符串。

    PyYAML 会把**未加引号**的日期（`2026-12-05` / `2026-12-05 10:00:00`）解析成
    `datetime.date` / `datetime.datetime`。卡内 candidates.yaml 的 refuted/stalled
    段是原样进 `queue --json` 的，于是 `json.dumps` 抛
    `TypeError: Object of type date is not JSON serializable`（C4 实测，FIX3）。

    这里只把日期值转成 ISO-8601 字符串：字段名与结构都不变，非 JSON 输出不变。
    其它无法序列化的类型仍然抛 TypeError —— 不隐藏真问题。
    """
    if isinstance(o, (datetime.date, datetime.datetime)):
        return o.isoformat()
    raise TypeError("Object of type %s is not JSON serializable"
                    % type(o).__name__)


def _json_dumps(obj, **kw):
    """**输出**用 `json.dumps` 的统一入口：默认带 `_json_default`（日期 ISO 化）。

    各调用点的 `ensure_ascii` 等参数不同（不能在这里统一改，否则会改变非 ASCII
    输出的字节），所以其余 kwargs 原样透传；调用处不要再传 `default=`。
    """
    kw.setdefault("default", _json_default)
    return json.dumps(obj, **kw)



def _json_child_stdio():
    """--json 模式下把**子进程**的 stdout 也挪到 stderr。

    `run` 的 bench / acc 子进程是直接继承 fd 1 的，不会经过上面的 sys.stdout
    重定向；不处理的话它们的日志会混进 stdout，破坏「stdout 只有 JSON」。
    测量本身不受影响：子进程的输出本来就是日志，结果写的是文件。
    """
    if not _JSON_MODE:
        return {}
    try:
        sys.stderr.fileno()
        err = sys.stderr
    except (AttributeError, OSError, ValueError):
        err = 2                              # 测试里的 StringIO：退回进程 fd 2
    return {"stdout": err, "stderr": err}



# ---------------------------------------------------------------- 卡片读取

# `load_candidates` 的实现在 engine/card.py（裸 list 卡片的兼容、overlay 合并
# 都在那里，见该模块说明）。这里只保留名字：正文、shim、测试都直接 import 它。
load_candidates = _CARD.load_candidates


# ---- purpose 豁免策略：实现在 engine/purpose_policy.py（P4-B，唯一判据源）----
#
# 为什么在这里 re-export：loop 各层（gates/base/actions/promote/ledger）都从
# `loop_output` 取公共设施，这样「谁判 purpose」只有一个入口；测试也可以直接
# `loop.PURPOSE_WHITELIST` 取白名单，不用自己再抄一份。
_PURPOSE_POLICY = _sibling("purpose_policy")

if _PURPOSE_POLICY is not None:
    NORMAL_PURPOSE = _PURPOSE_POLICY.NORMAL_PURPOSE
    PURPOSE_WHITELIST = _PURPOSE_POLICY.PURPOSE_WHITELIST
    EXEMPT_PURPOSES = _PURPOSE_POLICY.EXEMPT_PURPOSES
    ABLATION_ONLY = _PURPOSE_POLICY.ABLATION_ONLY
    CALIBRATION_ONLY = _PURPOSE_POLICY.CALIBRATION_ONLY
    DELIVERY_ARGS = _PURPOSE_POLICY.DELIVERY_ARGS
    PurposePolicyError = _PURPOSE_POLICY.PurposePolicyError
    purpose_of = _PURPOSE_POLICY.purpose_of
    raw_purpose = _PURPOSE_POLICY.raw_purpose
    is_exempt_purpose = _PURPOSE_POLICY.is_exempt_purpose
    is_normal_purpose = _PURPOSE_POLICY.is_normal_purpose
    exempt_reason_of = _PURPOSE_POLICY.exempt_reason_of
    exempt_decision = _PURPOSE_POLICY.exempt_decision
    candidate_by_tag = _PURPOSE_POLICY.candidate_by_tag
    candidate_for_record = _PURPOSE_POLICY.candidate_for_record
    purpose_problem = _PURPOSE_POLICY.purpose_problem
    document_problems = _PURPOSE_POLICY.document_problems
    normalize_purposes = _PURPOSE_POLICY.normalize_document
    annotate_record_purpose = _PURPOSE_POLICY.annotate_record
    purpose_claim_block_reason = _PURPOSE_POLICY.claim_block_reason
    purpose_delivery_block_reason = _PURPOSE_POLICY.delivery_block_reason
    purpose_run_exempt_notice = _PURPOSE_POLICY.run_exempt_notice







# ---- 运行时路径：实现在 engine/paths.py ----
_PATHS = _sibling("paths")

if _PATHS is not None:
    artifact_dir = _PATHS.artifact_dir
    db_dir = _PATHS.db_dir
else:
    # 单文件部署（只装了 loop.py）：兄弟模块不在，必须自带最小实现，
    # 否则 `read_records` 在 import 期就 NameError（实测 ops-gate 的
    # 临时副本场景）。与 paths.py 的行为保持一致。
    def artifact_dir(card):
        card = Path(str(card))
        if os.environ.get("OPS_ARTIFACTS_LEGACY") == "1":
            return card
        return REPO_ROOT / ".artifacts" / "local" / (card.name + "_local")

    def db_dir(card):
        return artifact_dir(card) / "runs" / "loop"



def _rel_to_card(path, card):
    """机器读输出里的相对路径：能相对卡目录就相对，退不回则原样给绝对路径。"""
    try:
        return os.path.relpath(str(path), str(card))
    except (OSError, ValueError):
        return str(path)



def _load_floor():
    """延迟加载 engine/floor.py（拿 Floor 对象给报告用）。"""
    import importlib.util
    key = "_engine_floor"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, str(Path(__file__).parent / "floor.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod



def _nextstep():
    """延迟加载 engine/nextstep.py（本仓没有 packaging，按路径加载）。"""
    import importlib.util
    key = "_engine_nextstep"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, str(Path(__file__).parent / "nextstep.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod



# ---- candidates.yaml 文本改写：实现在 engine/yaml_edit.py ----
#
# 保留原名（不带下划线的也暴露）是因为 `test_loop.py` / `test_stalled.py`
# 直接点名 `loop._item_block` 等 9 个符号，外部 `persist`/`iterate` 也按
# 路径加载 loop 后取用。这些名字是对外契约，不能因为搬家就消失。
_YAML_EDIT = _engine("yaml_edit")

if _YAML_EDIT is not None:
    _yaml_scalar = _YAML_EDIT.yaml_scalar
    _scalar = _YAML_EDIT.scalar
    _render_field = _YAML_EDIT.render_field
    _field_span = _YAML_EDIT.field_span
    _section_span = _YAML_EDIT.section_span
    _section_item_indent = _YAML_EDIT.section_item_indent
    _entry_indent = _YAML_EDIT.entry_indent
    _item_block = _YAML_EDIT.item_block
    _cand_block = _YAML_EDIT.cand_block
    _write_candidates = _YAML_EDIT.write_candidates
    _drop_refuted = _YAML_EDIT.drop_refuted
    _set_field = _YAML_EDIT.set_field
    _to_refuted = _YAML_EDIT.to_refuted
    _to_stalled = _YAML_EDIT.to_stalled
    _drop_item = _YAML_EDIT.drop_item
    _add_direction = _YAML_EDIT.add_direction
    adopted_text = _YAML_EDIT.adopted_text



# ---- 交付物 + impl 契约：实现在 engine/deliverable.py ----
#
# 保留原名是对外契约：`test_workflow_chain.py` 直接调 `loop.write_bench_std`，
# `iterate.py` 经 importlib 取 `loop.write_bench_std` / `loop._keep_better`。
_DELIV = _engine("deliverable")

if _DELIV is not None:
    BENCH_STD_NOTE = _DELIV.BENCH_STD_NOTE
    ImplContractError = _DELIV.ImplContractError
    _IMPL_RE = _DELIV._IMPL_RE
    _BACKEND_RULES = _DELIV._BACKEND_RULES
    _bench_std_note = _DELIV._bench_std_note
    _shape_name_of = _DELIV._shape_name_of
    _impl_rel_ok = _DELIV._impl_rel_ok
    _same_file_sha_in_card = _DELIV._same_file_sha_in_card
    _agent_impl_candidates = _DELIV._agent_impl_candidates
    _impl_from_variant_runner = _DELIV._impl_from_variant_runner
    _ledger_impl_text = _DELIV._ledger_impl_text
    _impl_locatable = _DELIV._impl_locatable
    _impl_file_for = _DELIV._impl_file_for
    _resolve_impl_file = _DELIV._resolve_impl_file
    _ast_entry_ok = _DELIV._ast_entry_ok
    _split_impl_str = _DELIV._split_impl_str
    _verify_impl_contract = _DELIV._verify_impl_contract
    write_bench_std = _DELIV.write_bench_std
    finalize_bench_std = _DELIV.finalize_bench_std
    is_claimable_decision = _DELIV.is_claimable_decision
    _keep_better = _DELIV._keep_better
    _cand_level = _DELIV._cand_level
    _ceiling_action_problems = _DELIV._ceiling_action_problems
    _variant_backend = _DELIV._variant_backend
    _base_us = _DELIV._base_us


# ---- --json 契约的开关入口（门面 main() 用；状态只有这一份）----
def begin_json():
    """进入 --json 模式：返回真正的 stdout；日志自动改走 stderr。

    真 stdout 由调用方在 finally 里用 end_json() 恢复（这里只负责状态）。
    """
    global _REAL_STDOUT, _JSON_EMITTED, _JSON_MODE
    real = sys.stdout
    _REAL_STDOUT, _JSON_EMITTED, _JSON_MODE = real, False, True
    return real


def json_emitted():
    """本命令是否已经给过契约行（没给的话门面兜底补一条）。"""
    return _JSON_EMITTED


def end_json():
    """退出 --json 模式（恢复默认输出目标）。"""
    global _REAL_STDOUT, _JSON_MODE
    _REAL_STDOUT = None
    _JSON_MODE = False

