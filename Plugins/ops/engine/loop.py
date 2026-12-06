"""算子优化循环的驱动器：队列 → 单实验 → 机器判定 → 落盘记账。

这不是一个「自动调优器」。候选假设仍然要人/模型来想；本脚本负责的是
**不让「我觉得快了」蒙混过关**，以及**不重复探索已经证伪的方向**。

    python3 loop.py -C <算子卡目录> status
    python3 loop.py -C <算子卡目录> queue
    python3 loop.py -C <算子卡目录> run maxn32 [--skv 32768 131072]
    python3 loop.py -C <算子卡目录> report
    python3 loop.py -C <算子卡目录> impl-broken <tag> --reason "锚点只改到一个 body，算错"
    python3 loop.py -C <算子卡目录> direction-refuted <tag> --reason "机制：合并 buffer ⇒ 生命周期重叠 ⇒ 溢出"
    python3 loop.py -C <算子卡目录> direction-refuted --direction fuse-kv-splits --reason "结构上不可能"
    python3 loop.py -C <算子卡目录> verify --tag <tag>

完成判定由**外部命令**裁决，不由模型口述：
  候选的 `done_when`（一条 shell 命令）返回 0 ⇒ `verify` 才把 status 改成 adopted；
  非 0 ⇒ 保持原状态，打印输出尾部 20 行并记 `done_when_rc`。
  `adopt` 是 `verify` 的旧名（等价），保留只为兼容脚本——它同样要跑 done_when，
  不存在「不跑命令就 adopted」的路径。

失败分两类，**不要混**（混了就等于白丢一条路）：
  impl-broken        这次实现没写成 / 没跑对（编译不过、锚点没落上、算错）。
                     留在 optimize 修；**不消耗方向预算**；连挂 3 次该实现判死。
  direction-refuted  跑通了，但结论是「这条攻击面不行」，且 why 写清了会连带杀掉哪一族。
                     回 op-constrain 重定约束；同一方向证伪 2 次 ⇒ 封方向，
                     `run` 拒绝再受理该方向的任何候选。

卡片需要提供（其余由本脚本负责）：
  candidates.yaml      方向（directions）+ 候选队列（candidates）+ 已判死清单（refuted）
                       （见 auto-iteration/SKILL.md §三 的 schema）
  bench/ab.py          卡**自带**的 A/B 适配器（可选）：同进程交替 A/B，支持 --json，输出见
                       ADAPTER_AB。卡片没提供时 `run` 明确拒绝（fail-closed），`status`/`queue` 照常
  bench/acc_probe.py   卡自带的精度适配器（可选；没有就跳过精度门）
  contract.yaml        精度容差（可选；没有就用 --tol 默认值）

状态全部落在 <卡片>/runs/loop/（已被仓库 .gitignore 的 `**/runs/` 覆盖），
所以上下文丢了不会丢进度：`status` 一跑就能接着干。
"""

import argparse
import json
import os
import re
import subprocess
import sys
import traceback
import tempfile
import time
import datetime
from pathlib import Path
from statistics import median

ADAPTER_AB = """bench/ab.py --json 必须输出：
{"shape": {...},
 "runs": [{"skv": 32768, "base_ms": 0.78, "base_mad": 0.004, "fm_ms": 0.40,
           "variants": [{"tag": "maxn32", "ms": 0.69, "mad": 0.003,
                         "delta_pct": -11.7, "maxdiff": 1.9e-3, "rel": 4e-5}]}]}
（base 必须在每轮被重测；只报 base 一次的实现会把漂移算成收益）"""
ADAPTER_ACC = """bench/acc_probe.py --json 必须输出：
{"qscale": {"1": {"ref_absmax": 3.1, "rows": [{"tag": "base", "max_abs": 1.0e-3, "nonfinite": 0},
                                             {"tag": "maxn32", "max_abs": 1.1e-3, "nonfinite": 0}]}}}
"""
MAX_IMPL_FAILS = 3          # 同一实现连挂 N 次 ⇒ 这个实现判死（方向预算不动）
MAX_DIRECTION_REFUTES = 2   # 同一方向**机制上**被证伪 N 次 ⇒ 封方向（stalled 不计）

#: 拒绝文案的 rule_id（P4-C 契约）：拒绝必须带机器可读规则号，agent 才不用
#: 读 engine/ 源码反推。attempt-67 实测 rule_id_coverage=0.5：hook 侧 4/8 有
#: `[gate.xxx]`，引擎侧 3 条拒绝没有 —— metrics 只能按中文文案归类，不稳定。
#: 命名对齐 `engine/plan/blocked.py::RULES` 与 `pipeline/rules.py` 的命名空间
#: （`gate.*`），同一件事在 hook / 引擎 / next --json 里用同一个名字。
RULE_PURPOSE_EXEMPT = "gate.purpose_exempt"
RULE_OUT_OF_QUEUE = "gate.out_of_queue"
RULE_BOTTLENECK = "gate.bottleneck"
RULE_DONE_WHEN = "gate.done_when"
RULE_ESCALATION = "gate.escalation"
RULE_LANGUAGE = "gate.language"
#: FIX16 诊断通道 —— rule_id 与 `engine/deadlock.py::RULE_LANGUAGE_DIAGNOSTIC`
#: 字面一致（测试守着）；**不加进 RULE_* 的 16 条契约集**：那条集数的是
#: 「门函数里的拒绝规则号」，诊断通道是准入/出口面，不是新的门。
RULE_DIAGNOSTIC = "gate.language.diagnostic_optin"
#: FIX16 方向重开（`direction-reopen`）
RULE_DIRECTION_REOPEN = "gate.direction_reopen"
RULE_DIRECTION_BUDGET = "gate.direction_budget"
RULE_IMPL_REFUTED = "gate.impl_refuted"
RULE_ACTION_CLASS = "gate.action_class"
RULE_BASE_ROLE = "gate.base_role"
RULE_SELF_COMPARE = "gate.self_compare"
RULE_CHAMPION_REMEASURE = "gate.champion_remeasure"
RULE_BENCH_ADAPTER = "gate.bench_adapter"
RULE_SELFDEV = "gate.selfdev"
RULE_COST_ACCOUNT = "gate.cost_account"
RULE_VARIANT_MAPPING = "gate.variant_mapping"


def _reject(rule_id, msg):
    """统一拒绝文案：`[rule_id] 拒绝跑：<原文>`（幂等：已带同一前缀不重复加）。

    只加前缀、不改原文 —— 拒绝理由的措辞是给 agent 看的，改文案会让既有
    测试/账本对不上；`[rule_id]` 是给 metrics / status --json 消费的机器字段。
    """
    rid = str(rule_id or "").strip()
    text = str(msg or "")
    if not rid:
        return text
    prefix = "[%s] " % rid
    return text if text.startswith(prefix) else prefix + text

# ══════════════════════════════════════════════════════════════════════
# P3.3 → COMP-ENGINE：loop_*.py 已合并回本文件（单文件承载 loop 主体）。
# 外部按模块名取实现的旧写法由下面的兼容映射兜底，不再有 loop_*.py 文件。
# ══════════════════════════════════════════════════════════════════════
_ENGINE_DIR = Path(__file__).resolve().parent
def _engine(name):
    """按路径加载 engine/ 下的兄弟模块；**文件不存在时返回 None**。

    loop.py 有三种被加载方式，`__package__` 三种都不是 `engine`：
      ① `python3 -I engine/loop.py`            —— __name__ == "__main__"，无包
      ② 测试 `spec_from_file_location("op_loop_under_test", ...)` —— 合成模块名
      ③ shim `runpy.run_path(..., run_name="__main__")` —— 同 ①
    而 `-I` 又保证脚本目录不在 sys.path 上，所以裸 `import card` 同样落空。
    仓库里已有三处（_load_measure_mode / _load_forge / _load_candidates_via_loop）
    各自写了一遍这个动作 —— 那是上一轮为了不改加载方式付出的代价，
    这里不再增加第四种写法：**统一成这一个函数**，改名也只改这里。

    先挂 sys.modules 再 exec 是必须的：模块之间会互相加载（floor 要用 card，
    cli 要用全部），不先挂就会把同一个文件执行两遍，模块级缓存（例如
    `_bound_map()` 的表）跟着分裂成两份。

    返回 None 而不是抛异常：仓库里确实存在**只安装 engine/loop.py 的布局**
    （见 _FallbackCard 的说明），那种布局下兄弟模块缺失是"部署形态"，
    不是程序错误 —— 但也不能静默降级，调用方必须显式处理。
    """
    if name in _LOOP_MODULE_NAMES:
        return _SELF
    key = "_ops_engine_" + name
    if key in sys.modules:
        return sys.modules[key]
    path = _ENGINE_DIR / (name + ".py")
    if not path.is_file():
        return None
    import importlib.util
    spec = importlib.util.spec_from_file_location(key, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod

if str(_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(_ENGINE_DIR))

_SELF = sys.modules[__name__]
_LOOP_MODULE_NAMES = frozenset((
    "loop_output", "loop_ledger", "loop_gates", "loop_base", "loop_impl",
    "loop_promote", "loop_views", "loop_actions", "loop_run_gates",
    "loop_run_measure", "loop_run_eval", "loop_run_final"))
_OUTPUT = _LEDGER = _GATES = _BASE = _IMPL = _PROMOTE = _VIEWS = _ACTIONS = _SELF
_OUT = _SELF
_DEGRADED = False
_MODS = {_k: _SELF for _k in (
    "output", "ledger", "gates", "base", "impl", "promote", "views",
    "actions", "run_gates", "run_measure", "run_eval", "run_final")}


def _sibling(name):
    """兼容旧 loop_*.py 内部的兄弟加载名；实现只剩 _engine 一份。"""
    return _engine(name)


def _missing_module(a):
    print("ERROR: engine/loop.py 缺少依赖模块 —— 单文件部署只支持部分子命令",
          file=sys.stderr)
    return 2


# ══════════════════════════════════════════════════════════════════════
# L1 输出契约 / 引擎公共设施（原 loop_output.py）
# ══════════════════════════════════════════════════════════════════════

_CARD = None  # 占位；下面按原文搬入（_FallbackCard + _CARD 加载）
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
load_candidates = _CARD.load_candidates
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


# ══════════════════════════════════════════════════════════════════════
# L2 账本 / atlas 写回（原 loop_ledger.py）
# ══════════════════════════════════════════════════════════════════════

annotate_record_purpose = globals().get("annotate_record_purpose")
MEMORY_WRITE = True
def direction_table(cands):
    """方向 → {refutes, status, exhausted}。计数只有这一个权威点（本段 yaml）。"""
    out = {}
    for d in cands.get("directions") or []:
        if not isinstance(d, dict) or not d.get("id"):
            continue
        refutes = int(d.get("refutes") or 0)
        status = str(d.get("status") or "open")
        out[str(d["id"])] = {
            "id": str(d["id"]),
            "statement": str(d.get("statement") or ""),
            "refutes": refutes,
            "status": status,
            "exhausted": status == "exhausted" or refutes >= MAX_DIRECTION_REFUTES,
        }
    return out
def read_records(card, include_noise=False):
    """读记录。`include_noise=True` 时**也读 noise/**（测到了但噪声大）。

    为什么需要：噪声轮不是「没测」，而是「测了但判不了」。iterate 与
    smoke 要判断的是「引擎到底出没出数」，把它们当成"没产出"会让整条链
    误报 REVERT（2026-12-01 冒烟实测：baseline MAD 8~12% 时 iterate 报
    「引擎 run 没产出本候选的记录」，而记录其实在 noise/ 里）。

    为什么还要过滤 `record_kind`：iterate 轮次也写进同一个目录
    （`record_kind: iteration` 行），它**没有 `tag` 字段**。调用方普遍
    按 `r["tag"]` 取值，混进来就 KeyError（2026-12-05 实测：op-flash-mla
    的 `queue` 直接崩）。这里统一丢掉非测量行，调用方不必各自防御。
    """
    out = []
    pats = ["*.jsonl"] + (["noise/*.jsonl"] if include_noise else [])
    for f in sorted(p for pat in pats for p in db_dir(card).glob(pat)):
        for line in f.read_text().splitlines():
            line = line.strip()
            if line:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(r, dict) and "tag" not in r:
                    continue
                out.append(r)
    return out
def repeat_measure(cmd, ab_json, card, reps, env, fail_hook=None):
    """同一 job 跑 reps 次，返回首份 ab 并给每个变体附 repeat_ms / repeat_spread。

    R1：噪声底必须是**同一次测量**的重复 spread，不是跨轮比值的 max-min。
    失败返回 None（调用方负责退出码）。

    `fail_hook(rc)`（FIX10，可选）：子进程失败时把 rc 交给调用方**归因**
    （测量层据此区分「窗口脏」与「参数/构建错」并写窗口标记）。默认 None =
    行为与旧实现完全一致；hook 自己抛异常不影响失败返回。
    """
    ab_list = []
    for r in range(max(1, int(reps or 1))):
        out = ab_json if r == 0 else db_dir(card) / ("_ab_r%d.json" % r)
        cmd_r = [x if x != str(ab_json) else str(out) for x in cmd]
        rc = subprocess.call(cmd_r, env=env, **_json_child_stdio())
        if rc != 0 or not out.exists():
            print(_c("A/B 失败（rc=%d，第 %d/%d 次），没有记录" % (rc, r + 1, reps), WARN))
            if fail_hook is not None:
                try:
                    fail_hook(rc)
                except Exception as e:              # noqa: BLE001
                    print("[warn] repeat_measure.fail_hook 失败（不影响退出码）："
                          "%s: %s" % (type(e).__name__, e), file=sys.stderr)
            return None
        ab_list.append(json.loads(out.read_text()))
    ab = ab_list[0]
    # ★ 2026-12-04 修：**repeat 必须按 (tag, shape) 分档聚合**。
    #
    # 实测（attempt-24）：原实现只按 tag 聚合 →
    #   impl-e pub-2048: repeat_ms=[0.18240, 0.30320] spread=0.655
    #   impl-e pub-4096: repeat_ms=[0.18240, 0.30320] spread=0.398
    # 同一个数组！因为 ab.py 每个 run 是一个 shape，2080 和 4096 的 ms
    # 被 append 进同一个 list → spread 变成跨档差（65%/40%），不是噪声底。
    # 业主判据：**两档必须分开存分开算**。
    def _run_shape(run, ab_doc):
        """这个 run 对应哪个 shape（优先级：run.shape > ab.shape > shape_names[i]）。"""
        sh = run.get("shape") or run.get("shape_name") or run.get("uuid")
        if sh:
            return str(sh)
        sh = ab_doc.get("shape")
        if sh:
            return str(sh)
        names = ab_doc.get("shape_names") or []
        idx = run.get("shape_index")
        if isinstance(idx, int) and 0 <= idx < len(names):
            return str(names[idx])
        return ""

    rep = {}
    for x in ab_list:
        for run in x.get("runs") or []:
            shp = _run_shape(run, x)
            for v in run.get("variants") or []:
                if v.get("ms") is not None:
                    rep.setdefault((v["tag"], shp), []).append(float(v["ms"]))
    for i, run in enumerate(ab.get("runs") or []):
        base = run.get("base_ms")
        shp = _run_shape(run, ab)
        for v in run.get("variants") or []:
            ms = rep.get((v["tag"], shp)) or []
            v["repeat_ms"] = ms
            v["repeat_shape"] = shp
            v["repeat_spread"] = ((max(ms) - min(ms)) / base
                                  if len(ms) > 1 and base else None)
    return ab
NOISE_DIR = "noise"
def is_noise_record(rec):
    """这条记录是不是「噪声过大、未形成决策」。"""
    if str(rec.get("decision")) != "INCONCLUSIVE":
        return False
    why = str(rec.get("reason") or "")
    return "本轮不可信" in why and "噪声" not in why or "MAD/median" in why
ATLAS_CARDS = REPO_ROOT / "Plugins/ops/op-atlas/cards"
_ATLAS_OK_DECISIONS = ("CALIBRATION_ONLY", "ACCEPTED_BITEXACT",
                       "ACCEPTED_NUMERICS", "ACCEPTED_NUMERICS_PENDING_E2E")
_MM_MOD = None
def _claimable_mode(mode) -> bool:
    """某个 `measure_mode` 能不能当「可 claim 的结论」。

    ## 为什么要有它（2026-12-04）

    全仓原来有 **10+ 处** 硬编码 `measure_mode != "event_isolated"`，
    而本卡 `defaults.bench_args` 实际用的是 `event_batched`（历史记录
    150 条 batched vs 38 条 isolated）。后果是一整条链上的数据静默作废：

      · atlas `floor_inputs.t_actual_us` 恒 null → 地板算不出 → explore 出不了题
      · atlas `D3 comparison` 永不写
      · `report.md` 把 event_batched 记录渲染成「不可 claim」（与判定相反）
      · `signals.achieved_us` 忽略 150 条记录 → 达成率失真

    **判据必须只有一个**：`scripts/tools/measure_mode.py::claimable()`。
    本函数是它在 loop.py 里的薄封装（带模块缓存，避免热路径反复 import）。

    import 失败时**保守退化**为只认 event_isolated（fail-closed）——
    与 `nextstep._claimable_mode` / `ablate._measure_mode_claimable` 同策略。
    """
    global _MM_MOD
    m = str(mode or "")
    try:
        if _MM_MOD is None:
            import importlib.util as _ilu
            p = Path(__file__).resolve().parents[3] / "scripts" / "tools/measure_mode.py"
            if not p.is_file():
                raise FileNotFoundError(str(p))
            spec = _ilu.spec_from_file_location("_mm_for_loop", str(p))
            mod = _ilu.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _MM_MOD = mod
        return bool(_MM_MOD.claimable(m))
    except Exception:                                 # noqa: BLE001
        return m == "event_isolated"
def sync_atlas_measurement(card, rec):
    """把一条实测写回 atlas 卡的 `floor_inputs`，返回 (是否写了, 说明)。

    没有这一根线，新算子就永远没有地板：`floor.py` 只要
    `bytes_mb + pattern + t_actual_us` 就能算，但 `t_source=derived` 会被它
    拒算，而"实测出来了"这件事只有这里知道。见模块说明。
    """
    if os.environ.get("OPS_NO_ATLAS_SYNC") in ("1", "true", "yes"):
        return False, "OPS_NO_ATLAS_SYNC=1"
    if rec.get("preflight_skipped"):
        # 前置检查（干净卡/设备绑定）没过的数不能当地板：它测的是「争抢下的时间」。
        return False, "--skip-preflight：前置检查未过，数字不进 atlas"
    if "pytest" in sys.modules:
        return False, "pytest 环境不写真实卡"
    # ★ 2026-12-04 修：口径判据调 measure_mode.claimable()（唯一真源）。
    # 原来硬编码 event_isolated，于是 event_batched 记录（本卡实际口径，150 条）
    # 永远进不了 atlas → floor_inputs.t_actual_us 恒为 null → 地板算不出。
    if not _claimable_mode(str(rec.get("measure_mode") or "")):
        return False, "口径 %r 不可 claim" % rec.get("measure_mode")
    if str(rec.get("decision")) not in _ATLAS_OK_DECISIONS:
        return False, "判定 %r 不写回" % rec.get("decision")

    ms = [v for v in (rec.get("base_ms"), rec.get("cand_ms"))
          if isinstance(v, (int, float)) and v > 0]
    if not ms:
        return False, "记录里没有可用的耗时"
    best_ms = min(ms)
    # 哪个实现跑出了这个数：cand 更快就是候选变体，否则是基线
    who = str(rec.get("tag"))
    if isinstance(rec.get("base_ms"), (int, float)) and rec["base_ms"] <= best_ms + 1e-12 \
            and best_ms != rec.get("cand_ms"):
        who = "base"

    cid = card.name[3:] if card.name.startswith("op-") else card.name
    f = ATLAS_CARDS / ("%s.yaml" % cid)
    if not f.is_file():
        return False, "没有 atlas 卡 %s（不新建，建卡是 op_bootstrap 的事）" % f.name

    import yaml
    d = _CARD.read_yaml(f, {})
    fi = d.get("floor_inputs")
    if not isinstance(fi, dict):
        return False, "atlas 卡缺 floor_inputs，不从这里补"
    old = fi.get("t_actual_us")
    if isinstance(old, (int, float)) and fi.get("t_source") not in ("derived", "missing") \
            and old <= best_ms * 1000.0 + 1e-9:
        return False, "已有更快且非反推的 t_actual=%.1fµs，不覆盖" % old

    try:
        rel = str(Path(rec.get("_record_path") or "").relative_to(REPO_ROOT))
    except (ValueError, TypeError):
        rel = "runs/loop/"
    fi["t_actual_us"] = round(best_ms * 1000.0, 1)
    fi["t_source"] = "results"
    fi["t_variant"] = who
    fi["t_measured_at"] = rec.get("ts")
    fi["t_measure_mode"] = "event_isolated"
    fi["evidence"] = rel
    prev = fi.get("t_previous_us")
    if isinstance(old, (int, float)) and old != fi["t_actual_us"]:
        fi["t_previous_us"] = (prev or [])[-3:] + [old]
    d["floor_inputs"] = fi
    f.write_text(yaml.safe_dump(d, allow_unicode=True, sort_keys=False),
                 encoding="utf-8")
    return True, "atlas %s: t_actual_us=%.1f（%s，原 %s）" % (
        cid, fi["t_actual_us"], who, "无" if old is None else old)
_COMPARISON_ROLES = ("competitor", "primary", "fallback", "same_family",
                     "reference", "self")
def _baseline_name(defaults):
    """基线名：`defaults.base`，或 `bench_args` 里的 `--base <name>`。"""
    base = str((defaults or {}).get("base") or "")
    if base:
        return base
    ba = (defaults or {}).get("bench_args") or []
    for i, a in enumerate(ba):
        if a == "--base" and i + 1 < len(ba):
            return str(ba[i + 1])
    return ""
def _baseline_info(card, rec=None):
    """(基线名, role)。**role 只从 variants.yaml 真取**，取不到返回空串。"""
    rec = rec or {}
    d = load_candidates(card).get("defaults") or {}
    name = str(rec.get("base") or rec.get("base_tag") or "") or _baseline_name(d)
    roles = {}
    for v in _CARD.load_variants(card):
        if isinstance(v, dict):
            tag = v.get("tag") or v.get("name") or v.get("id")
            if tag:
                roles[str(tag)] = str(v.get("role") or "")
    role = str(rec.get("base_role") or roles.get(name) or "")
    return name, role
def _baseline_forbidden(name: str) -> bool:
    """基线名是否命中 `baseline-policy.yaml::forbidden_impl_patterns`（E27）。"""
    import fnmatch as _fn
    import yaml as _yaml
    patterns = []
    try:
        pol = _yaml.safe_load(
            (ATLAS_CARDS.parent / "baseline-policy.yaml").read_text(encoding="utf-8"))
        patterns = [str(x) for x in ((pol or {}).get("forbidden_impl_patterns") or [])]
    except (OSError, ValueError, AttributeError):
        # 策略文件读不到 → 用最小硬编码集兜底（宁严勿松）
        patterns = ["ref-heavy", "torch-*", "*fp32*"]
    n = str(name or "").strip().lower()
    return any(_fn.fnmatch(n, str(p).strip().lower()) for p in patterns if str(p).strip())
def sync_atlas_comparison(card, rec, atlas_dir=None):
    """把一条实测写成 atlas 卡 `last_verdict.comparison` —— depth.py 的 D3 只认这个。

    与 `sync_atlas_measurement` 分工：那个写 `floor_inputs`（算地板），
    这个写「跟谁比」。三条 fail-closed（见 `PLAN-D-EXEC` §2）：

      · 口径不是 `event_isolated` → 不写（不可 claim 的数不能进分母）
      · 基线 role 取自 variants.yaml；取不到 / 是 correctness_only → 不写
        （打赢未优化的参考实现没有工程意义，硬写等于把 D3 刷高）
      · 没有 atlas 卡 → 不写（建卡是 op_bootstrap 的事）
    """
    if os.environ.get("OPS_NO_ATLAS_SYNC") in ("1", "true", "yes"):
        return False, "OPS_NO_ATLAS_SYNC=1"
    if atlas_dir is None and "pytest" in sys.modules:
        return False, "pytest 环境不写真实卡"
    # ★ 2026-12-04 修：同上（comparison 门）。
    if not _claimable_mode(str(rec.get("measure_mode") or "")):
        return False, "口径 %r 不可 claim" % rec.get("measure_mode")
    base_ms, cand_ms = rec.get("base_ms"), rec.get("cand_ms")
    if not (isinstance(base_ms, (int, float)) and isinstance(cand_ms, (int, float))):
        return False, "记录缺 base_ms/cand_ms"

    name, role = _baseline_info(card, rec)
    if not name:
        return False, "基线不明（defaults.base 与 bench_args 都没有 --base）"
    if role == "correctness_only":
        return False, "基线 %r 是 correctness_only 参考实现，不写 comparison" % name
    if role not in _COMPARISON_ROLES:
        return False, "基线 %r 的 role=%r 不在 depth 认得的集合里，不写" % (name, role)
    # ★ 2026-12-05（真臂 silu-mul 实测）：E27 的 forbidden_impl_patterns
    #   （torch-* / ref-heavy / *fp32*）在写入口也要拦 —— 打赢未优化参考没有
    #   工程意义。此前 role=competitor 的 torch-native 被写了 comparison，
    #   整套 atlas 校验因此 5 条红。
    if _baseline_forbidden(name):
        return False, ("基线 %r 命中 E27 forbidden_impl_patterns —— "
                       "打赢未优化参考不写 comparison" % name)

    cid = card.name[3:] if card.name.startswith("op-") else card.name
    adir = Path(atlas_dir) if atlas_dir is not None else ATLAS_CARDS
    f = adir / ("%s.yaml" % cid)
    if not f.is_file():
        return False, "没有 atlas 卡 %s（不新建）" % f.name

    import yaml
    d = _CARD.read_yaml(f, {})
    d["last_verdict"] = dict(d.get("last_verdict") or {})
    # **不覆盖已有 comparison**：atlas 卡是人策展的（含 baseline_impl /
    # reproduce_note / 结论文本，有的还是 `|` 块标量）。整文件 safe_dump
    # 会把块标量拉成一行、丢掉注释与字段 —— 实测 2026-11-29 回填时把
    # rmsnorm-fused 的 comparison 从 0.894 覆盖成 1.1591（更差的一次），
    # 那是篡改策展数据。这里只补"从来没有 comparison"的卡。
    if d["last_verdict"].get("comparison"):
        return False, "已有 comparison（策展数据），不覆盖"
    # E27：跨实现比较前必须先对齐访存口径（inputs/outputs）。
    # 从卡的 semantics 块复制（E36 要求 measured 卡必须有），缺就 fail-closed。
    _sem = d.get("semantics") if isinstance(d.get("semantics"), dict) else {}
    _ins = [str(x).strip() for x in (_sem.get("inputs") or []) if str(x).strip()]
    _outs = [str(x).strip() for x in (_sem.get("outputs") or []) if str(x).strip()]
    if not _ins or not _outs:
        return False, ("卡缺 semantics.inputs/outputs —— 跨实现比较没有访存口径，"
                       "不写 comparison（E27）")
    d["last_verdict"]["inputs"] = _ins
    d["last_verdict"]["outputs"] = _outs
    d["last_verdict"]["comparison"] = {
        "baseline": name,
        "baseline_role": role,
        "cand": str(rec.get("tag") or ""),
        "cand_us": round(cand_ms * 1000.0, 1),
        "base_us": round(base_ms * 1000.0, 1),
        "ratio": round(cand_ms / base_ms, 4) if base_ms else None,
        "significant": bool(rec.get("significant")),
        "measure_mode": "event_isolated",
        "verdict": str(rec.get("decision") or ""),
        "ts": str(rec.get("ts") or ""),
    }
    # 原子写：半写文件会让 depth.py 读到坏 YAML，整卡从分母里消失
    tmp = f.with_suffix(".yaml.tmp")
    tmp.write_text(yaml.safe_dump(d, allow_unicode=True, sort_keys=False),
                   encoding="utf-8")
    tmp.replace(f)
    return True, "写 comparison: %s（%s）" % (name, role)
def _mirror_ledger(card, rec, main_path):
    """把权威记录双写一份到 `<卡>/runs/loop/<date>.jsonl`（**兼容副本**）。

    为什么双写（DISPATCH-5）：主账本 P2 之后在
    `.artifacts/<arm>/<op>_<attempt>/runs/loop/`，而旧消费者（评测侧
    `_loop_evidence`、老工具、CLAUDE.md 里的指引）都找 `<卡>/runs/loop/`。
    只留一处就会把"跑了引擎"误判成"没跑"——2026-11-29 实测 C 臂三题全被判
    `invalid:no_loop_evidence`，而账本真实存在（藏在 .artifacts 里，glob 不进隐藏目录）。

    `runs/` 在 `.gitignore`（`**/runs/`）且三臂 copytree ignore 它，所以副本
    不进仓库、也不会让 C 臂"凭空有 loop 证据"。
    """
    try:
        d = Path(card) / "runs" / "loop"
        # 单文件/仓库外部署时主账本本来就在 <卡>/runs/loop —— 不要再套一层 runs/
        if Path(main_path).parent == d:
            return
        d.mkdir(parents=True, exist_ok=True)
        try:
            rel = str(Path(main_path).relative_to(REPO_ROOT))
        except ValueError:
            rel = str(main_path)
        with (d / Path(main_path).name).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(rec, mirror_of=rel), ensure_ascii=False) + "\n")
    except OSError as e:
        print(_c("[ledger] 兼容副本写入失败（不影响主账本）：%s: %s"
                 % (type(e).__name__, e), WARN), flush=True)
def append_record(card, rec):
    """写流水。噪声记录进 `runs/loop/noise/`，不进权威流（`runs/loop/*.jsonl`）。

    隔离而不是丢弃：证据要留，但它不能参与 D4 轮次 / calibrate / recall 的统计。

    ★ P4-B（2026-12-06）：落盘前**强制标注 purpose / exempt_reason**。
    `purpose=ablation/calibration` 的记录只允许跳过语言/层级门执行，其判定在
    这里被归一成不可主张的判定名（`ABLATION_ONLY` / `CALIBRATION_ONLY`），
    不参与冠军链、晋升、方向证伪、层统计与可 claim 交付物。
    判定归一的理由：改「消费者」要改 plan/claim/promote/atlas 十几处且彼此易
    漂移；记录是所有消费者的共同输入，在**唯一写入口**归一一处生效。
    """
    if annotate_record_purpose is not None:
        try:
            annotate_record_purpose(rec, load_candidates(card))
        except Exception as _pe:                 # noqa: BLE001
            # 标注失败不许让实验白跑：降级为不带 purpose 的旧记录，但留告警。
            print("[purpose] 记录标注失败（不影响本轮落盘）：%s: %s"
                  % (type(_pe).__name__, _pe), file=sys.stderr)
    d = db_dir(card)
    if is_noise_record(rec):
        d = d / NOISE_DIR
        d.mkdir(parents=True, exist_ok=True)
        rec = dict(rec, quarantined="baseline MAD 超熔断线，未形成决策（重跑或作废）")
    f = d / (time.strftime("%Y%m%d") + ".jsonl")
    with f.open("a") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    # 兼容副本：旧消费者只找 <卡>/runs/loop/（噪声记录不双写：它被隔离了）
    if not is_noise_record(rec):
        _mirror_ledger(card, rec, f)
    # P0：实测写回 atlas 卡，让 floor.py 对**任意**算子都能算出地板。
    # 放在落盘之后：先用日志留痕，再改卡；卡写失败也不能让这一轮白跑。
    try:
        _ok, _why = sync_atlas_measurement(card, dict(rec, _record_path=str(f)))
        if _ok:
            print("[atlas] " + _why, flush=True)
    except Exception as _e:                     # noqa: BLE001
        print(_c("[atlas] 写回失败（不影响本轮记录）：%s: %s"
                 % (type(_e).__name__, _e), WARN), flush=True)
    # D3 的账：跟谁比（depth.py 只读 last_verdict.comparison）
    try:
        _ok, _why = sync_atlas_comparison(card, dict(rec))
        if _ok:
            print("[atlas] " + _why, flush=True)
    except Exception as _e:                     # noqa: BLE001
        print(_c("[atlas] comparison 写入失败（不影响本轮记录）：%s: %s"
                 % (type(_e).__name__, _e), WARN), flush=True)
    # **memory 索引**（ENGINE.md §二：memory/ 只由 engine 写）。
    # 只索引权威流水里的记录：噪声记录已被隔离，它们没形成决策，索引了会污染检索。
    # 字段 = runs/loop 那份原样 + card，两者可逐字段对账，不做二次加工。
    # 三条闸：① 全局开关（测试可关）② 在 pytest 下自动关（防漏配）
    # ③ 卡片目录必须在仓库内（临时卡绝不进跨卡索引）。
    # 实测教训：只加开关不够 —— 4 个测试文件都会调 append_record，
    # 漏一个就灌 43 条假记录进真实索引。
    _under_pytest = "pytest" in sys.modules
    _card_in_repo = REPO_ROOT in card.resolve().parents
    if MEMORY_WRITE and not _under_pytest and _card_in_repo \
            and not is_noise_record(rec):
        try:
            mf = REPO_ROOT / "memory" / "ledger.jsonl"
            mf.parent.mkdir(parents=True, exist_ok=True)
            with mf.open("a") as fh:
                fh.write(json.dumps(dict(rec, card=card.name), ensure_ascii=False) + "\n")
        except OSError:
            pass        # memory 是索引不是权威：写不进去不该让实验失败
    return f


# ══════════════════════════════════════════════════════════════════════
# L3 六道门与主张判定（原 loop_gates.py）
# ══════════════════════════════════════════════════════════════════════

_POLICY = _sibling("purpose_policy")
MAX_ULP = 2.0
def budget_problems(cands, tags=None):
    """方向预算的前置条件。返回问题清单，空 = 预算可计、没封。

    三条其实是同一件事：**方向预算对这个候选不可计，或它属于已封的方向**
    ⇒ 2 次上限保护不到它 ⇒ 拒绝跑。宁可拦住，也不许「规则对某个候选不生效」。
    """
    table = direction_table(cands)
    probs = []
    for c in cands.get("candidates") or []:
        if not isinstance(c, dict):
            continue
        cid = str(c.get("id") or "?")
        if tags is not None and cid not in tags:
            continue
        if str(c.get("status") or "pending") != "pending":
            continue
        if len(c.get("fails") or []) >= MAX_IMPL_FAILS:
            probs.append("候选 %s 的实现已连挂 %d 次（判死线），它该在 refuted 里"
                         % (cid, MAX_IMPL_FAILS))
            continue
        # ★ 2026-12-05：**消融件不受方向预算约束**。
        # `purpose=ablation` 的候选不探索新方向 —— 它是给已有冠军做归因的
        # 对照组（「删掉某个改动」），跑它是为了知道哪一项真有效。
        # 用方向预算拦它会导致：冠军所在方向一旦 exhausted，就永远算不出
        # attribution（实测 op-silu-mul：vec4 的 fusion.single_pass 无法归因）。
        if str(c.get("purpose") or "") == "ablation":
            continue
        d = c.get("direction")
        if not d:
            probs.append("候选 %s 没声明 direction：方向预算计不了（%d 次上限对它是空转）"
                         % (cid, MAX_DIRECTION_REFUTES))
            continue
        info = table.get(str(d))
        if info is None:
            probs.append("候选 %s 的 direction=%s 不在 directions 段里（拼错？预算同样计不了）"
                         % (cid, d))
        elif info["exhausted"]:
            probs.append("候选 %s 属于方向 %s，该方向已证伪 %d 次（%s）⇒ 回 op-constrain "
                         "重定约束，别再在这个方向上生成候选"
                         % (cid, d, info["refutes"], info["status"]))
    return probs
BOUND_TO_CLASS = None
def _bound_map():
    """读 bound-to-class.yaml（derive 的 bound → 可试的攻击面 class）。"""
    global BOUND_TO_CLASS
    if BOUND_TO_CLASS is not None:
        return BOUND_TO_CLASS
    # references/ 是**知识**，留在 auto-iteration/ 下（见 docs/architecture/ENGINE.md 模块表）；
    # engine 只读它。原先写 Path(__file__).parent 是因为实现和知识同目录，
    # 迁移后 engine 在 Plugins/ops/engine/，必须显式跨目录。
    p = Path(__file__).resolve().parents[1] / "skills" / "auto-iteration" / "references" / "bound-to-class.yaml"
    # 走 card.read_yaml：读 YAML 的容错口径（缺文件 / 坏 YAML / 无 PyYAML）
    # 只该有一份。这张表是**知识**不是卡，但从「怎么读一个 yaml 文件」的角度
    # 它与读卡没有区别，所以复用同一个入口而不是再写一个 try/except。
    try:
        d = _CARD.read_yaml(p, {})
        BOUND_TO_CLASS = d.get("bound_to_class") or {}
    except Exception:                                            # noqa: BLE001
        BOUND_TO_CLASS = {}
    return BOUND_TO_CLASS
def _class_of(direction):
    """direction(surface id) → class。

    ## 真源顺序（2026-12-04 修）
    ① **`surfaces.yaml` 的 `class` 字段** —— 权威。每条手法本来就写了 class，
       而这张表还带 level/check/transform，是完整知识。
    ② `bound-to-class.yaml` 的 `class_members` —— 历史反查表，只作兜底
       （兼容不在 surfaces 里的老 direction id）。

    为什么改成这个顺序：两份定义已经漂移过 —— `class_members` 漏了
    `epilogue-expansion` / `lds-read-form` / `mls-path` / `vmem-vector-width`
    四条，导致这 4 条手法生成的候选被归因门判「不在 surfaces.yaml 里」
    （其实在，只是反查表没收录），**P3/P4 阶梯直接断在这里**。
    现在以 surfaces.yaml 为准，`class_members` 补全并当派生视图（有测试守着一致）。
    """
    base = Path(__file__).resolve().parents[1] / "skills" / "auto-iteration" / "references"
    # ① 权威：surfaces.yaml 自带 class
    try:
        sd = _CARD.read_yaml(base / "surfaces.yaml", {})
        items = sd if isinstance(sd, list) else (sd.get("surfaces") or [])
        for it in items:
            if isinstance(it, dict) and str(it.get("id")) == str(direction):
                cls = str(it.get("class") or "").strip()
                return cls or None
    except Exception:                                            # noqa: BLE001
        pass
    # ② 兜底：class_members（历史 id）
    try:
        d = _CARD.read_yaml(base / "bound-to-class.yaml", {})
    except Exception:                                            # noqa: BLE001
        return None
    for cls, ids in (d.get("class_members") or {}).items():
        if direction in (ids or []):
            return cls
    return None
def bottleneck_problems(cands, tags=None, card=None):
    """第 3 步（定位瓶颈）的机检：没有 bottleneck 记录就不许跑候选。

    2026-11-23 实测：`grep -nE "derive|bound|bottleneck" loop.py` 零结果。
    后果是 agent 可以完全不跑 derive、不知道卡在算力还是内存，
    直接列候选改代码——正是 SKILL.md 自己批评的「凭感觉说快了」。

    两条判据：
      1. candidates.yaml 顶层必须有 bottleneck 块，且含 bound 与 derive_evidence
      2. 每个 pending 候选的 direction 必须属于 bottleneck.bound 允许的 class
    """
    probs = []
    bn = cands.get("bottleneck")
    # 真值优先级：**只静态模型推出来的 bound 不算实测**。
    #
    # 历史：这条门原写「roofline.json 优先于 candidates.yaml 的 bottleneck 块」，
    # 理由是「脚本产出 > 人写的」。实测证伪了这个理由（2026-12-05）：
    # op-flash-mla 的 roofline.json 是 derive.py 的**静态模型**输出（只算
    # 流量地板 / MMA 地板，`result.bound=memory`），而该卡 candidates.yaml 里
    # `bound: mixed` 带 derive_evidence ——「DRAM 348 MB ÷ 1724 GB/s = 202 µs，
    # 只占实耗 693 µs 的 29%（MBU 26.9%，无单元打满）；1 CTA/CU 实测慢 67~69%」
    # 这是 PMC + 同进程 ABBA 的实测。「脚本 > 人写」把实测压掉了，
    # 于是 shorten-max-chain（ledger 实测 −11.7%）这类 pipeline 类候选全被
    # 「bound=memory 只允许 residency/layout/memory-path/isa-policy」拦死。
    #
    # 新优先级：**哪份带实测证据用哪份**。判据是 roofline.json 里是否有
    # 实测时间（t_actual/t_actual_us/measured_us/achieved_tf）。静态模型没有这些，
    # 就只能是「未实测的初判」，不能覆盖手写的实测归因。
    roof = None
    p_roof = (card / "roofline.json") if card else None
    if p_roof is not None and p_roof.is_file():
        # 读 roofline.json 的口径（缺文件 / 坏 JSON ⇒ {}）只在 card 里有一份：
        # 三个调用点各自 json.loads 一遍，就会出现「这里当空、那里当异常」。
        roof = _CARD.load_roofline(card) or None
    if not isinstance(bn, dict) and not roof:
        probs.append("缺 bottleneck 记录：先做第 3 步（derive.py 出 bound + "
                     "按 surfaces 的 check 取证），再列候选")
        return probs
    _MEASURED_KEYS = ("t_actual", "t_actual_us", "measured_us", "achieved_tf")
    _roof_measured = bool(roof) and any(
        isinstance(roof.get(k), (int, float)) for k in _MEASURED_KEYS)
    _bn_measured = isinstance(bn, dict) and bool(
        str(bn.get("derive_evidence") or "").strip())
    # 归一化：bound 允许别名（atlas 的 bandwidth → memory）
    def _norm(b):
        return BOUND_ALIASES.get(str(b or "").strip(), str(b or "").strip())
    if _roof_measured or not isinstance(bn, dict):
        bound = _norm(roof.get("bound") if roof else "")
        ev = str((roof or {}).get("evidence")
                 or (roof or {}).get("derive_evidence")
                 or "roofline.json 的 bound（derive.py 产出）").strip()
    else:
        # 静态模型 vs 实测归因：**实测赢**，并在输出里说明为什么换了源，
        # 免得下一个人又把它改回「脚本优先」。
        bound = _norm(bn.get("bound"))
        ev = str(bn.get("derive_evidence") or "").strip()
        if roof and _norm(roof.get("bound")) != bound:
            ev += ("（覆盖 roofline.json 的静态 bound=%s：该文件无实测时间字段，"
                   "属未实测初判；本卡 bottleneck 块带实测证据）"
                   % _norm(roof.get("bound")))
    # ---- P0-3：remaining 符号门 + 同口径校验
    # floor.py 有三处明写「负 remaining = 判据本身错了（上限估低或流量算多）」，
    # 而 R0 的 roofline.json 里 remaining=-0.0404 照样放行进了 EV。
    # 判据自己定义了「这是错的」，消费方却不查——那就等于没定义。
    r = roof.get("remaining") if roof else None
    # **两种负值必须分开**（2026-11-25）：
    #   A. t_actual 远低于 t_floor（|r| 大）：上限估低或流量算多，判据错了 → 拒跑
    #   B. t_actual 贴着 t_floor（|r| 很小）：地板估得略紧，**这是正常的**，
    #      说明该实现已经在地板附近。当错误处理会让「已到顶」的卡永久停摆。
    #      实测 rmsnorm：lightop 197.0 vs floor 197.3，r=-0.0015。
    #      第一个当错的实现是 R0 的 -0.0404（-4%），那属于 A。
    # 阈值 2%：归约折扣本身的观测区间就有 ±5%，2% 以内的负值不构成判据错误的证据。
    if isinstance(r, (int, float)) and r < -0.02:
        probs.append("remaining=%.4f < -2%% —— floor.py 已把负值定义为「判据本身错了」"
                     "（上限估低或流量算多），不是实现突破物理。先回去查分母，别进决策。"
                     % r)
    if roof:
        m_actual = roof.get("t_actual_mode")
        m_floor = roof.get("t_floor_mode")
        if m_actual and m_floor and m_actual != m_floor:
            probs.append("t_actual 与 t_floor 口径不同（%s vs %s）—— 两个不同口径的量"
                         "相减没有意义，remaining 也不是「剩余空间」"
                         % (m_actual, m_floor))

    if not bound:
        probs.append("bottleneck 缺 bound（应为 compute/memory/mixed，来自 derive.py）")
    if roof is None and not ev:
        probs.append("bottleneck 缺 derive_evidence —— 「卡在 X」必须有 derive 输出或 "
                     "PMC 读数做证据，不许只写结论")
    allowed = set((_bound_map().get(bound) or {}).get("classes") or [])
    if bound and not allowed:
        probs.append("bound=%r 在 bound-to-class.yaml 里没有映射" % bound)
        return probs
    for c in cands.get("candidates") or []:
        if not isinstance(c, dict):
            continue
        cid = str(c.get("id") or "?")
        if tags is not None and cid not in tags:
            continue
        if str(c.get("status") or "pending") != "pending":
            continue
        # ★ 2026-12-05：**消融件不受瓶颈归因门约束**（同方向门/层门/天花板门）。
        # 它不探索新方向，是给冠军做对照的 —— 拿「这个 class 对当前瓶颈无效」
        # 去拦它没有意义（实测 hip-glm-as-ablation 的 pipeline class 被
        # bound=memory 拒）。
        if str(c.get("purpose") or "") == "ablation":
            continue
        d = c.get("direction")
        if not d:
            continue
        # ★ P0 换库豁免（2026-12-04）：它的瓶颈证据在 registry 的 coverage 里，
        # 不在 surfaces.yaml（换库没有对应的攻击面 id，这是 schema 的边界，不是
        # 候选漏写）。三条同时满足才放行：level=P0 + library + coverage 非空。
        # 缺任何一条仍按原规则挡（没有 coverage 的换库才是真没归因）。
        if (str(c.get("level") or "").upper() == "P0"
                and str(c.get("library") or "").strip()
                and isinstance(c.get("coverage"), dict) and c.get("coverage")):
            continue
        cls = _class_of(str(d))
        if cls is None:
            # surfaces.yaml 是**标准攻击面库**，但真实卡可以有更具体的子方向名
            # （如 op-flash-mla 的 bypass-tilelang-codegen）。
            # 只要该卡声明了 parent_surface 就按它归 class；没有则放行但要求显式说明。
            ps = str(c.get("parent_surface") or "")
            if ps:
                cls = _class_of(ps)
            if cls is None:
                # 无 parent_surface 且不在 surfaces 里：不拦，但要求候选自己写 class
                decl = str(c.get("class") or "")
                if decl and decl in allowed:
                    continue
                if decl:
                    probs.append(
                        "候选 %s 的 class=%r 与 bottleneck.bound=%s 不匹配（允许 %s）"
                        % (cid, decl, bound, sorted(allowed)))
                else:
                    probs.append(
                        "候选 %s 的 direction=%s 不在 surfaces.yaml 里，且没写 "
                        "parent_surface 或 class —— 无法判断它属于哪类攻击面"
                        % (cid, d))
                continue
        if cls not in allowed:
            probs.append(
                "候选 %s 的 direction=%s（class=%s）与 bottleneck.bound=%s 不匹配："
                "该 bound 只允许 %s"
                % (cid, d, cls, bound, sorted(allowed)))
    return probs
def done_when_problems(cands, tags=None):
    """`status: adopted` 的候选必须带 `done_when`（一条 shell 命令）。

    理由：adopted 是「做完了」的断言，而**模型说做完不算数**——它必须能被一个
    单独的 evaluator 跑出来（`loop.py verify --tag <id>`）。没有命令的 adopted
    等于没有参照物的自我批准，所以 `run` 拒绝受理它。

    只看 adopted；pending 候选还没有完成判定，不要求（`verify` 会另拦）。
    """
    probs = []
    for c in cands.get("candidates") or []:
        if not isinstance(c, dict):
            continue
        cid = str(c.get("id") or "?")
        if tags is not None and cid not in tags:
            continue
        if str(c.get("status") or "pending") != "adopted":
            continue
        if not str(c.get("done_when") or "").strip():
            probs.append("候选 %s 已是 adopted 但没写 done_when：完成判定没有外部裁决点"
                         "（模型说完成不算数）⇒ 补一条命令，再用 verify 重新裁决" % cid)
    return probs
def stalled_parent_problems(cands):
    """stalled 条目必须真被当过父代 —— 否则「留作父代」只是换了个名字的判死。

    这是 CompoundingKernel 那条机制能否落地的**唯一验收点**：
    如果 stalled 里的条目从来没有后验候选引用它，
    那这套改动就只是把 refuted 改了个名，等于没做。
    判据：`candidates[].parent == <stalled 的 id>`，或记录里有 `parent=<id>`。
    """
    stalled = [r for r in (cands.get("stalled") or []) if isinstance(r, dict)]
    if not stalled:
        return []
    used = set()
    for c in cands.get("candidates") or []:
        if isinstance(c, dict) and c.get("parent"):
            used.add(str(c["parent"]))
    return ["stalled 条目 %s 从未被当过 parent（父代账本名存实亡）" % r.get("id")
            for r in stalled if str(r.get("id")) not in used]
def load_tolerance_json(card):
    """读 judge 冻结容差：<card>/judge/tolerance.json 或 $JUDGE_TOLERANCE。

    返回 dict（含 max_ulp/cosine/atol/evidence_kind/sha256）；没有就返回 {}。
    **完整性**：除 sha256 字段外规范化后重算，对不上直接拒绝 ——
    说明容差在 run 期间被改过（A4）。
    """
    import hashlib
    p = Path(str(card)) / "judge" / "tolerance.json"
    if not p.is_file():
        # P2：judge 产物落在 .artifacts/<arm>/<op>_<id>/judge/
        p = artifact_dir(Path(str(card))) / "judge" / "tolerance.json"
    if not p.is_file():
        # DISPATCH-13 §2：卡注册了 competitor 但从未生成过 tolerance 时，
        # record 里 evidence_kind 会是 None ⇒ claim 永远 FAIL:evidence。
        # 这里**先自动补生成一次**（与 backends.ensure_judge 同一条命令），
        # 仍失败才回落 —— 否则每张新卡第一次跑都要人工补一步，迟早再忘。
        try:
            import subprocess as _sp
            _art = p.parent
            _art.mkdir(parents=True, exist_ok=True)
            _sp.run([sys.executable, "-I", str(Path(__file__).resolve().parent / "judge.py"),
                     "generate", "--card", str(card), "--out", str(_art)],
                    cwd=str(Path(str(card)).resolve().parents[3]),
                    capture_output=True, timeout=300)
        except Exception as _e:                              # noqa: BLE001
            print("[tolerance] 自动生成 judge 失败：%s: %s"
                  % (type(_e).__name__, _e), file=sys.stderr)
    if not p.is_file():
        env = os.environ.get("JUDGE_TOLERANCE")
        if env and Path(env).is_file():
            p = Path(env)
        else:
            return {}
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(d, dict):
        return {}
    want = d.get("sha256")
    if want:
        body = {k: v for k, v in d.items() if k != "sha256"}
        blob = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        got = hashlib.sha256(blob.encode("utf-8")).hexdigest()
        if got != want:
            raise ValueError("tolerance.json 的 sha256 对不上（期望 %s，实际 %s）"
                             "—— 容差在 run 期间被改过" % (want[:16], got[:16]))
    # ★ 补判据快照（2026-12-03）：把「why 判成这个 evidence_kind」带出来。
    # 只读 variants.yaml 的 role，不改判据本身。
    # 目的：记录里固化判据（evidence_kind_source），禁止历史重判。
    try:
        import importlib.util as _ilu
        _j = _ilu.spec_from_file_location(
            "_judge_for_ek", str(Path(__file__).resolve().parent / "judge.py"))
        _jm = _ilu.module_from_spec(_j)
        sys.modules["_judge_for_ek"] = _jm
        _j.loader.exec_module(_jm)
        _kind, _src = _jm._evidence_kind_detail(Path(str(card)))
        d.setdefault("evidence_kind", _kind)
        d["evidence_kind_source"] = _src
    except Exception as e:                            # noqa: BLE001
        print("[warn] load_tolerance_json: 判据快照失败（记录将缺 evidence_kind）："
              "%s: %s" % (type(e).__name__, e), file=sys.stderr)
    return d
def load_contract_tol(card, default=2e-3):
    """读 contract.yaml 的精度容差，缺就退回 default。

    实现搬到 engine/card.py（容差的键路径只该有一处知道）；名字留在这里是因为
    `cmd_run` 与测试都直接点名它。签名与缺省值必须与旧实现完全一致。
    """
    return _CARD.load_contract_tol(card, default)
CALIBER_KEYS = ("what", "alloc", "state", "shape", "device")
_CALIBER_ALIASES = {"thermal": "state"}
def _caliber_get(cal, key):
    """读口径字段，容忍 thermal/state 两种写法与布尔值。"""
    if key in cal:
        return cal[key]
    for alias, canon in _CALIBER_ALIASES.items():
        if canon == key and alias in cal:
            return cal[alias]
    return None
def _record_caliber(rec):
    """把记录里的口径补齐成一个 dict。

    adapter 的写法不统一（有的写 caliber.device，多数把设备信息放在
    env_fingerprint 的 env 里）。这里做一次归一，避免因为位置不同就判
    「口径不全」——那会把合规记录误杀。
    """
    cal = dict(rec.get("caliber") or {})
    env = rec.get("env") or {}
    if _caliber_get(cal, "device") in (None, "", "unstated"):
        dev = env.get("gfx") or env.get("device")
        if dev and dev != "cpu":
            cal["device"] = dev
    if _caliber_get(cal, "shape") in (None, "", "unstated"):
        sh = rec.get("shape")
        if isinstance(sh, dict) and sh:
            cal["shape"] = ",".join("%s=%s" % (k, sh[k]) for k in sorted(sh))
        elif sh:
            cal["shape"] = str(sh)
    return cal
def _least_loaded_gpu(default="7"):
    """没有显式指定卡时，选当前 HCU 占用最低的一张。

    原先写死 `7`（因为卡 0 常被别人的大任务占满）。但在共享机器上，
    「永远用 7」等于把我们的实验都塞到同一张卡上，别人一忙就整轮作废
    （2026-12-01 连续几轮巡检都撞在卡 7）。这里改成按 HCU% 选最闲的一张。

    读不到 hy-smi / 解析失败就退回 default —— 选卡只是尽量避让，
    **不替代前置检查**：真正判「能不能测」的是 ab.py 的 preflight。
    """
    try:
        out = subprocess.run(["hy-smi"], capture_output=True, text=True, timeout=10)
        rows = []
        for line in (out.stdout or "").splitlines():
            parts = line.split()
            if not parts or not parts[0].isdigit() or len(parts) < 7:
                continue
            try:
                rows.append((int(parts[0]), float(parts[6].rstrip("%"))))
            except ValueError:
                continue
        if rows:
            return str(min(rows, key=lambda r: r[1])[0])
    except Exception:                                   # noqa: BLE001
        pass
    return str(default)
def _card_tol_mode(card):
    """卡声明的容差口径（contract.tolerance.vs_fp32_ref.mode），读不到返回 None。

    为什么要它：`mode: tolerance`（题面给 rtol/atol）时，**不能用 ULP 判**。
    ULP 是「同精度比较」的判据；这里是 fp32 参考 vs bf16 输出，
    同一个 bf16 误差在 0.01 处是几百 ULP、在 3.0 处是 1 ULP ——
    固定 ULP 上限必然顾此失彼（judge 里给 fp8 开 512 ULP 的先例就是这个理由）。
    题面自己声明了 atol 时，那个才是「正确」的定义。
    """
    try:
        import yaml as _y
        c = _y.safe_load((Path(card) / "contract.yaml").read_text(encoding="utf-8")) or {}
        return str(((c.get("tolerance") or {}).get("vs_fp32_ref") or {}).get("mode") or "")
    except Exception:                                   # noqa: BLE001
        return ""
def _card_max_ulp(card, default=MAX_ULP):
    """卡自己声明的 ULP 上限（contract.tolerance.vs_fp32_ref.max_ulp），没有就用默认。"""
    try:
        import yaml as _y
        c = _y.safe_load((Path(card) / "contract.yaml").read_text(encoding="utf-8")) or {}
        v = ((c.get("tolerance") or {}).get("vs_fp32_ref") or {}).get("max_ulp")
        return float(v) if v is not None else default
    except Exception:                                   # noqa: BLE001
        return default
def claim_gate(rec):
    """这条记录能不能变成「交付结论」。返回 (claimable, [reasons])。

    **只在「主张结论」的入口调用**（report / verify / adopt / close / distill），
    run 永不拒绝。这是「薄约束」的全部含义：
        约束面 = 断言面，不是动作面。
    探索期任何实验都能跑（包括用 --no-acc 快速筛方向），
    只是它产出的记录不能升级成「快了 x%」。

    三条硬门各封一个谎言：
      caliber_incomplete  封「分母漂移」——本项目最贵的一类错
      not_significant     封「跑两次看着差不多」
      accuracy_missing    封「快了但算错了」
    """
    reasons = []
    # ★ P4-B（2026-12-06）：**豁免 purpose 的记录一律不可 claim**。
    # 豁免只发生在语言/层级两轴；消融对照/校准复测的数字不是「主张」，
    # 进了 claim 就会污染冠军链与交付（attempt-64 后门：用 purpose=ablation
    # 的 ACCEPTED 记录做 claim/promote）。判据只在 purpose_policy 里。
    if _POLICY is not None and str(
            getattr(_POLICY, "purpose_of")(rec) or "") in _POLICY.EXEMPT_PURPOSES:
        reasons.append("purpose_exempt")
    cal = _record_caliber(rec)
    missing = [k for k in CALIBER_KEYS
               if _caliber_get(cal, k) in (None, "", "unstated")]
    if missing:
        reasons.append("caliber_incomplete")
    if not rec.get("significant"):
        reasons.append("not_significant")
    if not rec.get("acc_ok"):
        reasons.append("accuracy_missing")
    # 与 cmd_claim 的第五项同源：只有独立核验（第二实现/厂商库）才能声称
    # 数值正确；self-consistent-only 或缺证据一律不过。
    # 之前 claim_gate 只查三项，导致"evidence 不过也能晋升基线"（实测 2026-11-28）。
    if str(rec.get("evidence_kind") or "") not in ("independent_reference",
                                                   "vendor_library"):
        reasons.append("evidence_unverified")
    return (not reasons), reasons
def decide(base, cand, acc_base, acc_cand, tol, primary, stress_mult,
           record_mode=None, card=None):
    """返回 (decision, why)。

    decision ∈ ACCEPTED_* / REJECTED_* / INCONCLUSIVE。

    精度门分两层，**不能混**（这是本项目踩出来的坑）：
      - 主口径（primary qscale = 生产 logit 尺度）：硬门，max_abs 必须 ≤ contract 容差。
      - 压力档（更高 qscale，故意把 softmax 拉尖）：只判**相对退化的倍数**
        `cand_rel / base_rel`。拿绝对容差去判压力档是错的 —— base 自己在 qscale=10
        就有 1.55e-2，会把正确改动一起否掉。压力档只报警，报警就必须补端到端。
    """
    if "error" in cand:
        return "ERROR", cand["error"]

    # ★ 2026-12-05 WorkBuddy：不劣化硬上限（独立于 judge 的显著性判定）。
    # attempt-46：整层 dense-8x 1.118ms(7.10x)、稀疏换库 0.610ms(2.34x)，
    # 都靠 3×MAD 才判「显著变慢」；而 1.2–1.5x 的中等劣化会落 INCONCLUSIVE，
    # 于是 arm 原样重试同一路线，把整轮预算烧完（46 的 6 条 NO_GAIN 即如此）。
    # 结论：首次测量只要 ≥1.5x base，就按结构性走偏处理，不做统计辩论。
    try:
        _bms = float(base["median_ms"])
        _cms = float(cand["ms"])
    except (KeyError, TypeError, ValueError):
        _bms = _cms = 0.0
    if _bms > 0.0 and _cms / _bms >= 1.5:
        _x = _cms / _bms
        return "REJECTED_NO_GAIN", (
            "**%.1f%% 劣化（%.2fx base）≥ 1.5x 硬上限** —— 不是噪声能解释的差距，"
            "属结构性走偏（整层换库 / dense-N× / 多趟 HBM / 一次 D2H 同步）。"
            "该方向直接封，别微调；换回分段实现（gemm1 单段 __global__ 双缓冲）再测。"
            % ((_x - 1.0) * 100.0, _x))

    warns = []
    if acc_cand:
        nf = sum(r.get("nonfinite", 0) for r in acc_cand.values())
        if nf:
            return "REJECTED_ACCURACY", "出现 nonfinite（%s）" % ", ".join(
                "qscale=%s:%d" % (q, r["nonfinite"]) for q, r in acc_cand.items() if r["nonfinite"])
        p = acc_cand.get(primary)
        if p:
            # **ULP 优先**：适配器报了 max_ulp 就按它判，而不是拿固定绝对容差。
            # bf16 只有 7 位尾数，ULP 随量级变（[0.5,1) 2^-8 / [1,2) 2^-7 /
            # [2,4) 2^-6）。同一个算子输出里 0.1 和 3.0 量级的元素精度差 32 倍，
            # 用统一 max_abs 必然顾此失彼 —— 实测四个变体（含厂商 lightop）
            # 在 max_abs=2e-3 下全 FAIL，而它们的真实误差是「正好 1 ULP」的完美舍入。
            # 每卡可覆盖 ULP 上限：fp8 e4m3 只有 3 位尾数，相对 fp32 参考的误差
            # 天然是几百个 **bf16** ULP（实测 deepgemm 与 hbird 都是 511，且两者
            # 逐位相同）—— 拿 bf16 的 2 ULP 去卡 fp8 是量错东西，不是严格。
            # 卡的 contract 里声明 max_ulp 就以它为准（仍是一个硬上限，不是"不查"）。
            _ulp_max = _card_max_ulp(card, default=MAX_ULP) if card else MAX_ULP
            _mode = _card_tol_mode(card) if card else ""
            if _mode == "tolerance":
                # 题面给的是 rtol/atol：按绝对容差判，不拿 ULP 卡。
                if p.get("max_abs", 0.0) > tol:
                    return "REJECTED_ACCURACY", (
                        "主口径 qscale=%s 对 fp32 参考 max_abs=%.2e > 题面容差 %.1e"
                        % (primary, p["max_abs"], tol))
            elif p.get("max_ulp") is not None and p["max_ulp"] > _ulp_max:
                return "REJECTED_ACCURACY", (
                    "主口径 qscale=%s 对 fp32 参考 max_ulp=%.2f > %s ULP"
                    % (primary, p["max_ulp"], _ulp_max))
            if p.get("max_ulp") is None and p.get("max_abs", 0.0) > tol:
                return "REJECTED_ACCURACY", (
                    "主口径 qscale=%s 对 fp32 参考 max_abs=%.2e > 容差 %.1e"
                    % (primary, p["max_abs"], tol))
        for q, r in acc_cand.items():
            if q == primary:
                continue
            b = (acc_base or {}).get(q)
            if b and b.get("rel"):
                k = r.get("rel", 0.0) / b["rel"]
                if k > stress_mult:
                    warns.append("qscale=%s 相对退化 %.1f×（%.2e vs base %.2e）"
                                 % (q, k, r.get("rel", 0.0), b["rel"]))

    b = {"median_ms": base["median_ms"], "mad_ms": base.get("mad_ms", 0.0)}
    c = {"median_ms": cand["ms"], "mad_ms": cand.get("mad", 0.0)}
    # 显著变慢必须走拒绝分支，不能进「接受」。
    # judge() 把 significant_regression 与 significant 分开返回就是为了这件事；
    # _significant 适配回 bool 时会把两者都算 True —— 所以这里必须先判回归。
    # judge(base_median, base_mad, cand_median, cand_mad) —— 参数顺序：
    # baseline 在前。第一版传反了，导致所有「变快」都被判成 significant_regression。
    # ---- P0-1 前置门：测量模式。**必须独立于 judge()**。
    # judge() 只判噪声（MAD），判不了偏差（bias）。实测：
    #   R0 背靠背   Δ/(3×MAD) = 79 倍  ← 符号是反的
    #   ledger 隔离 Δ/(3×MAD) = 1.01 倍 ← 符号是对的
    # 符号错的口径「显著性」高 78 倍，所以模式判断不能折进显著性。
    if measure_mode is not None and record_mode is not None:
        # 只有**明确声明了**模式才做这个门。record_mode=None 表示调用方
        # 没有测量模式信息（如单元测试直调 decide）——那种情况下
        # 按未知处理会把所有判定打成 INCONCLUSIVE，等于判据把功能关掉。
        # 真实路径（cmd_run）总会传 ab.get("measure_mode")，缺了就是 "unknown"。
        _m = str(record_mode)
        if not measure_mode.claimable(_m):
            return "INCONCLUSIVE", ("测量模式=%s 不可用于主张（可筛方向）—— "
                                    "缺 measure_mode 时结论的符号都不可信" % _m)
    _verdict, _why = judge(b["median_ms"], b["mad_ms"], c["median_ms"], c["mad_ms"])
    if _verdict == "significant_regression":
        return "REJECTED_NO_GAIN", _why
    if _verdict == "noise":
        return "INCONCLUSIVE", _why
    sig, ratio, why = _significant(b, c)
    tail = ("；caveat " + "；".join(warns) + " ⇒ 压力档有退化，端到端必须验") if warns else ""
    if not sig:
        if ratio is not None and ratio < 1.0:
            return "INCONCLUSIVE", why + "（方向对但没过噪声门，别当收益写）"
        return "REJECTED_NO_GAIN", why

    maxdiff = cand.get("maxdiff")
    if maxdiff is None:
        # ab.py 不产精度字段（如 rmsnorm 的 ab.py 只测时间）。
        # **但 acc_probe 可能已经测了** —— 有 acc 结果就先信它，别直接判「没数」。
        # 原实现一到这里就返回 ACCEPTED_NO_NUMERICS，于是 acc_probe 白测：
        # 精度通道接上了，判定却从不看它。这是「接了但没接上」的又一例。
        # 实测（2026-11-25）：acc.json 里明明有 max_ulp=1.0，记录仍写 acc_ok=False。
        if acc_cand:
            pr = acc_cand.get(primary) or next(iter(acc_cand.values()), {})
            ulp = pr.get("max_ulp")
            cos = pr.get("cosine")
            mabs = pr.get("max_abs")
            if ulp is not None:
                if ulp == 0.0:
                    return "ACCEPTED_BITEXACT", (
                        "显著加速 %.1f%%，acc_probe 报 0 ULP（逐位一致）%s"
                        % (-cand.get("delta_pct", 0.0), tail))
                return "ACCEPTED_NUMERICS", (
                    "显著加速 %.1f%%，acc_probe 实测最差 %.2f ULP（≤%d）、cosine=%.7f%s"
                    % (-cand.get("delta_pct", 0.0), ulp, int(MAX_ULP),
                       cos if cos is not None else 1.0, tail))
            # ★ 2026-12-05：**不是所有算子都该用 ULP 判**。
            #
            # bf16/fp16 输出只有 8/10 位尾数，1 ULP 相对差就是 0.4%；对这类实现
            # 报「423 ULP」既不是错也不是退化，而是量纲错了。原实现只认 `max_ulp`，
            # 于是只报 `max_abs`+`cosine` 的适配器（按 contract 的**绝对容差**判）
            # 测了也白测 —— 判定照样落回 ACCEPTED_NO_NUMERICS。
            #
            # 现在接受 `max_abs`（有 cosine 更好），由调用方的契约容差裁决。
            # 判据不放宽：没有容差信息时仍不当「一致性」用。
            if mabs is not None and tol:
                _tol = float(tol)
                _cs = cos if cos is not None else 1.0
                if float(mabs) <= _tol:
                    return "ACCEPTED_NUMERICS", (
                        "显著加速 %.1f%%，acc_probe 实测 max_abs=%.2e（≤契约容差 %.1e）、"
                        "cosine=%.7f%s"
                        % (-cand.get("delta_pct", 0.0), float(mabs), _tol, _cs, tail))
                return "REJECTED_ACCURACY", (
                    "快 %.1f%% 但 max_abs=%.2e > 契约容差 %.1e ⇒ 数值不过，不许采纳"
                    % (-cand.get("delta_pct", 0.0), float(mabs), _tol))
        # 真的一条精度数都没有 —— 保持原判：不许把「没测」读成「一致」。
        return "ACCEPTED_NO_NUMERICS", (
            "显著加速 %.1f%%，但**本卡未产出精度字段**（ab.py 不返回 maxdiff，"
            "acc_probe 也无结果）⇒ 不能声称逐位一致，必须另行过正确性门（done_when）%s"
            % (-cand.get("delta_pct", 0.0), tail))
    if maxdiff == 0.0:
        return "ACCEPTED_BITEXACT", "显著加速 %.1f%%，且输出逐位一致%s" % (-cand.get("delta_pct", 0.0), tail)
    return "ACCEPTED_NUMERICS", ("显著加速 %.1f%%，但**非逐位一致**（maxdiff=%.2e）⇒ 必须过端到端质量门%s"
                                 % (-cand.get("delta_pct", 0.0), maxdiff, tail))
def judge(base_median, base_mad, cand_median, cand_mad,
          noise_cutoff=0.05, k=3.0):
    """**唯一的显著性与噪声判定实现**。文档和代码都指向这一个函数。

    返回 (verdict, reason)。verdict ∈
        "noise"                 噪声过大，本轮不可信（不决策，重跑）
        "significant"           候选显著更快
        "significant_regression"候选显著更慢 —— **比无效更强的证伪信号**
        "insignificant"         差异在噪声内

    三条设计决定，每条都有代价：
      ① 噪声尺度用 **baseline 的 MAD**。用候选自身 MAD 会「越快越容易判显著」：
         优化后耗时降、MAD 可能也降，3×MAD 门槛跟着变小——那是自欺。
      ② `noise_cutoff`：baseline 的 MAD/median > 5% 直接判 noise。
         此时任何 delta 都不可信，判了也是在噪声上做决策。
      ③ `significant_regression` 单列出来，不许并进 significant。
         一个让算子变慢的改动，和让算子变快的改动，在 EV 衰减里必须是两种处理。
    """
    if not base_median or not cand_median:
        return "noise", "缺少数值（base=%r cand=%r）" % (base_median, cand_median)
    base_mad = base_mad or 0.0
    cand_mad = cand_mad or 0.0
    rel = base_mad / base_median
    if rel > noise_cutoff:
        return "noise", ("baseline MAD/median=%.1f%% > %.0f%%，本轮不可信（重跑而不是决策）"
                         % (rel * 100, noise_cutoff * 100))
    delta = abs(cand_median - base_median)
    thr = k * max(base_mad, cand_mad)
    if delta <= thr:
        return "insignificant", ("|Δ|=%.3g ≤ %.0f×max(MAD)=%.3g（噪声内）"
                                 % (delta, k, thr))
    if cand_median < base_median:
        return "significant", ("显著加速 %.1f%%（|Δ|=%.3g > %.0f×MAD=%.3g）"
                               % ((1 - cand_median / base_median) * 100, delta, k, thr))
    return "significant_regression", ("**显著变慢 %.1f%%**（|Δ|=%.3g > %.0f×MAD=%.3g）"
                                      "—— 该方向不仅无效且有害"
                                      % ((cand_median / base_median - 1) * 100, delta, k, thr))
def _significant(base, cand, k=3.0):
    """(significant, ratio, why) —— **委托给 judge()，不再自己算一套**。

    原先这里内联了一份 3×MAD 逻辑，与 decide() 里的那份是两份独立实现。
    两份实现意味着「文档说显著、代码说不显著」这种情况迟早发生（评审指出）。
    现在唯一实现是 judge()，本函数只是把它适配成 (bool, ratio, why) 的旧签名。
    """
    b, bmad = base["median_ms"], base.get("mad_ms", 0.0) or 0.0
    c, cmad = cand["median_ms"], cand.get("mad_ms", 0.0) or 0.0
    if not b or not c:
        return False, None, "缺少数值"
    verdict, why = judge(b, bmad, c, cmad, k=k)
    return verdict in ("significant", "significant_regression"), (c / b), why
BOUND_ALIASES = {
    "bandwidth": "memory",   # atlas 的写法
    "memory": "memory",
    "compute": "compute",
    "latency": "latency",
    "mixed": "mixed",
    "launch": "launch",
}
BOUND_ACTIONS = {
    # 访存受限：只有减字节的改动有意义；调 tile/提高发射率都是白费
    "memory": {"reduce-bytes", "improve-locality", "reuse-across-iter"},
    # 混合受限：两类都可能有意义，放行全集（由 plan.py 的 EV 排序决定）
    "mixed": {"reduce-bytes", "improve-locality", "reuse-across-iter",
              "reduce-flops", "raise-issue-rate", "precision-drop",
              "pipeline-depth", "raise-concurrency"},
    # launch 受限：融合是唯一有效手段
    "launch": {"reduce-bytes", "raise-concurrency"},
    # 算力受限：只有减 FLOP 或提高发射率有意义；减字节没用（已经不是在等数据）
    "compute": {"reduce-flops", "raise-issue-rate", "precision-drop"},
    # 依赖链/并发受限：改流水线与驻留，不是改 tile 大小
    "latency": {"pipeline-depth", "raise-concurrency", "persistent-dispatch"},
}
def load_allowed_actions(card):
    """读卡片的天花板判定，映射成允许的动作类集合。

    产物来源：`<卡>/roofline.json` 里的 `bound` 字段（由 op-roofline 的
    derive.py 产出）。卡里没有这个文件时返回 None —— **不校验**，
    因为不是每张卡都做过 roofline 分析；但有就必须遵守。
    """
    p = card / "roofline.json"
    if not p.is_file():
        return None, None
    d = _CARD.load_roofline(card)
    bound = d.get("bound")
    if not bound:
        return None, "roofline.json 缺 bound 字段"
    canon = BOUND_ALIASES.get(str(bound))
    if canon is None:
        # **fail-closed**：未知 bound 不许静默放行。
        # 第一版 return None 让「不拦」和「拿不到」无法区分，
        # 39 张卡的 bandwidth/mixed 因此全部绕过了天花板约束。
        return None, "未知 bound=%r（只允许 %s）" % (bound, sorted(BOUND_ALIASES))
    allowed = BOUND_ACTIONS.get(canon)
    if allowed is None:
        return None, "bound=%r 已归一为 %r 但 BOUND_ACTIONS 里没有" % (bound, canon)
    return set(allowed), canon


# ══════════════════════════════════════════════════════════════════════
# L4 base 可信性（原 loop_base.py）
# ══════════════════════════════════════════════════════════════════════

_POLICY = _sibling("purpose_policy")   # P4-B：purpose 豁免的唯一判据源
def promote_base(card, best_tag, best_ms, rec, to_card=False, allow_worse=False):
    """把本轮最好的可接受实现晋升为下一轮基线。**必须 claim PASS**（P1）。

    `to_card=True`（`loop.py run --promote-to-card`）时**同时回写用户文件**：
      - `candidates.yaml` 的 `defaults.base`（以及 bench_args 里的 --base）；
      - `variants.yaml` 里补 `role: competitor`（没有该变体就追加一条）。
    这样「发现更快的实现 → 它成为新基线」不再只活在 `.artifacts/.../base.json`
    这个运行态里（换会话就丢）。默认关闭：改用户文件要显式开关。
    """
    if not best_tag:
        return
    # ---- P4-B：豁免 purpose 一律不晋升 ----
    #
    # `purpose=ablation/calibration` 的记录只允许跳过语言/层级门执行，
    # **不参与 claim/promote、不写 best/冠军**。这里不只靠 claim_gate 的
    # `purpose_exempt`（那是第二道），在晋升入口先硬拒一次：
    # 真臂 attempt-64 就是把 ACCEPTED 挂到 ablation 候选上让引擎自己晋升的。
    # 判据以账本记录上落盘的 purpose 为准（loop_ledger.append_record 强制写），
    # 记录缺字段时回落查候选（best_tag 可能是变体名）。
    _purpose = ""
    if _POLICY is not None:
        _purpose = _POLICY.purpose_of(rec) if isinstance(rec, dict) else ""
        if _purpose in _POLICY.EXEMPT_PURPOSES:
            print(_c("不晋升 %s：%s" % (best_tag,
                                      _POLICY.claim_block_reason(rec)), WARN))
            return
        try:
            _cand = _POLICY.candidate_by_tag(load_candidates(card), best_tag)
        except Exception:                                # noqa: BLE001
            _cand = None
        if _cand is not None and _POLICY.is_exempt_purpose(_cand):
            print(_c("不晋升 %s：%s" % (best_tag,
                                      _POLICY.claim_block_reason(_cand)), WARN))
            return
    if os.environ.get("OPS_NO_PROMOTE") == "1":
        print(_c("不晋升 %s：本轮没有 agent 改动（OPS_NO_PROMOTE=1）" % best_tag, WARN))
        return
    ok, reasons = claim_gate(rec)
    if not ok:
        print(_c("不晋升 %s：claim 未通过（%s）—— 先把这几项补齐再晋升"
                 % (best_tag, ", ".join(reasons)), WARN))
        return
    # 只晋升「不慢于当前基线」的（除非显式允许）：把更慢的实现设成基线会让
    # 下一轮拿弱参照当分母，链条越跑越松。
    _cur = None
    try:
        _p = db_dir(card) / "base.json"
        if _p.is_file():
            _cur = json.loads(_p.read_text(encoding="utf-8")).get("base")
    except Exception:                                  # noqa: BLE001
        _cur = None
    _card_base = None
    try:
        _d = load_candidates(card).get("defaults") or {}
        _card_base = _d.get("base")
    except Exception:                                  # noqa: BLE001
        _card_base = None
    if (not allow_worse) and _cur and best_tag == _cur:
        return
    pp = db_dir(card) / "base.json"
    pp.parent.mkdir(parents=True, exist_ok=True)
    pp.write_text(json.dumps({
        "base": best_tag, "ms": best_ms,
        "source_tag": best_tag,
        "evidence_kind": rec.get("evidence_kind"),
        "prev": _cur or _card_base,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }, ensure_ascii=False), encoding="utf-8")
    print("基线晋升：下一轮以 %s 为参照（%s；claim PASS）" % (best_tag, pp))
    if to_card:
        _write_back_base(card, best_tag, trace=rec)
def _write_back_base(card, tag, trace=None):
    """把晋升结果写回卡片（保守：只改 base 那一行 + 补 role，不动别的）。

    为什么用文本改而不是 yaml.load/dump：卡片里有大量注释与顺序，
    dump 一次会全部丢掉（实测过）。这里只做两处**定点替换**。
    """
    import re as _re
    card = Path(card)
    cands = card / "candidates.yaml"
    changed = []
    if cands.is_file():
        s = cands.read_text(encoding="utf-8")
        s2 = _re.sub(r"(?m)^  base: .*$", "  base: %s" % tag, s, count=1)
        # bench_args 里的 --base 值
        s2 = _re.sub(r"(?m)(- '--base'\n\s*- )'[^']*'", r"\1'%s'" % tag, s2, count=1)
        if s2 != s:
            cands.write_text(s2, encoding="utf-8")
            changed.append("candidates.yaml:defaults.base")
    variants = card / "variants.yaml"
    if variants.is_file():
        v = variants.read_text(encoding="utf-8")
        if re.search(r"(?m)^- name: %s$" % _re.escape(tag), v):
            # 已有条目：只补 role（若缺）
            i = v.index("- name: %s" % tag)
            j = v.find("\n- name:", i)
            blk = v[i:j if j != -1 else len(v)]
            if "role:" not in blk:
                new_blk = blk.rstrip("\n") + "\n  role: competitor\n"
                v = v[:i] + new_blk + v[j if j != -1 else len(v):]
                variants.write_text(v, encoding="utf-8")
                changed.append("variants.yaml:role")
        else:
            v = v.rstrip("\n") + (
                "\n\n- name: %s\n  role: competitor\n"
                "  source: \"基线晋升：%s 在 claim PASS 的测量里最快\"\n"
                "  status: baseline\n  mutates_inputs: false\n"
                % (tag, tag))
            variants.write_text(v, encoding="utf-8")
            changed.append("variants.yaml:new-entry")
    if changed:
        print("基线回写卡片：%s（%s）" % (tag, ", ".join(changed)))
    else:
        print(_c("基线回写卡片：没有可改的位置（%s）" % tag, WARN))
_V2C = {}
BASE_PROVENANCE_BEST = "best-known"
BASE_PROVENANCE_OVERRIDE = "agent-override"
BASE_PROVENANCE_PROMOTED = "promoted-base"
BASE_PROVENANCE_TASK = "task-baseline"
BASE_PROVENANCE_NONE = "no-best-known"
DECISION_VS_TASK_BASELINE = "ACCEPTED_VS_TASK_BASELINE"
class BaseContractError(ValueError):
    """base 无法按契约确定（shape 精确匹配失败等）—— fail-closed，不跑实验。"""
def _read_best_known(card):
    """读 `<卡>/knowledge/best_known.json`；读不到 / 格式不认识 → `{}`（不抛）。

    单一真源是 `engine/nextstep.py::read_knowledge`（它定义了 schema=1 与「知识
    不是证据」的边界）；这里优先复用它，只在 nextstep 缺失（单文件部署）时就地
    读 JSON，校验口径保持一致。**knowledge 只用来定 base/判「是不是最强」，绝不
    进本轮 calib** —— 这不是证据，是卡作者的历史最好成绩。
    """
    card = Path(str(card))
    try:
        ns = _engine("nextstep")
        if ns is not None and hasattr(ns, "read_knowledge"):
            know = ns.read_knowledge(card)
            if isinstance(know, dict):
                return know
    except Exception:                                    # noqa: BLE001
        pass
    p = card / "knowledge" / "best_known.json"
    try:
        if not p.is_file():
            return {}
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(d, dict) or d.get("schema") != 1:
        return {}
    if not isinstance(d.get("best"), dict):
        d["best"] = {}
    return d
def _known_bests(know):
    """knowledge → `{shape: {variant, ms, iters, impl_sha256}}`。

    **只收有 variant 且有数值 ms 的档**：`ms: null`（未测）不猜，直接不入表；
    `iters`/`impl_sha256` 原样带出用于追溯，缺失就是 None，不假装有。
    """
    out = {}
    for shape, e in ((know or {}).get("best") or {}).items():
        if not isinstance(e, dict):
            continue
        ms = e.get("ms")
        variant = e.get("variant")
        if isinstance(ms, bool) or not isinstance(ms, (int, float)):
            continue
        if not isinstance(variant, str) or not variant.strip():
            continue
        out[str(shape)] = {"variant": variant.strip(), "ms": float(ms),
                           "iters": e.get("iters"),
                           "impl_sha256": e.get("impl_sha256")}
    return out
def _target_shapes(defaults):
    """本轮 A/B 实际要测的形状档，**从卡声明的 bench_args 读**（不猜）。

    ab.py 的调用形态是 `--shapes a,b`（一档一个 run）或 `--shape a`；两者都没有
    就返回 `[]` —— 此时没法按 shape 精确匹配 knowledge，调用方按「无已知最强」处理。
    """
    ba = [str(x) for x in ((defaults or {}).get("bench_args") or [])]
    shapes, single = [], None
    for i, tok in enumerate(ba):
        if i + 1 >= len(ba):
            break
        if tok == "--shape":
            single = ba[i + 1]
        elif tok == "--shapes":
            shapes = [s.strip() for s in ba[i + 1].split(",") if s.strip()]
    return shapes or ([single] if single else [])
def _task_target_card_warning(card) -> str:
    """**跑错卡**提醒：与 `cwd/tasks/*/task.md` 里写的目标卡不一致时返回警告文案。

    真臂 attempt-14 实测：题面指向 `op-moe-layer-l1`，agent 挑中了同前缀的
    `op-moe-layer-l1-opt-nofeed`（对照卡），在它上面改候选/写实现/跑实验 ——
    跑 25 分钟也不会是本题成绩。引擎不知道「题面」，只能从 cwd 下的题面输入
    （`tasks/<task>/task.md`，由 harness 拷进来）读目标卡；读不到就**不提醒**。
    """
    import glob as _glob
    try:
        hits = []
        for p in _glob.glob(str(Path.cwd() / "tasks" / "*" / "task.md")):
            txt = Path(p).read_text(encoding="utf-8", errors="replace")
            m = re.search(r"Plugins/ops/skills/(op-[A-Za-z0-9._-]+)", txt)
            if m:
                hits.append(m.group(1))
        if not hits:
            return ""
        target = hits[0]
        if str(Path(str(card)).name) == target:
            return ""
        return ("⚠ 跑错卡：题面指定的目标卡是 `Plugins/ops/skills/%s`，"
                "你现在在 `%s` 上工作 —— 在对照卡上的实验不算本题成绩。"
                "请改用 `-C skill/Plugins/ops/skills/%s`。"
                % (target, Path(str(card)).name, target))
    except Exception:                                    # noqa: BLE001
        return ""
def _known_variant_tags(card) -> set:
    """卡的已注册变体名（`_common.py` 的 `VARIANTS` 元组 + `HIP_VARIANTS` 字典）。

    只读、拿不到返回空集 —— 调用方据此决定「能不能按已知变体放行」。
    """
    names = set()
    p = Path(str(card)) / "_common.py"
    try:
        txt = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return names
    for pat in (r"(?m)^VARIANTS\s*=\s*\(([^)]*)\)",
                r"(?m)^HIP_VARIANTS\s*=\s*\{([^}]*)\}"):
        m = re.search(pat, txt)
        if m:
            names.update(re.findall(r"[\"']([A-Za-z0-9_.\-]+)[\"']", m.group(1)))
    return names
def _synth_calibration_candidate(card, cands, tag) -> dict:
    """为「**已注册变体**但不在候选队列」的 tag 合成一个 calibration 候选。

    ## 为什么（真臂 attempt-13 实测，2026-12-05）

    persist 回写写了三件里的两件半：`baselines/<tag>.py` + `variants/<tag>.json`
    + `_common.py` 注册 —— **没写 `candidates.yaml` 条目**。于是引擎拒跑自己的冠军：
    「不在 candidates.yaml 的队列里」；agent 只能现场补 direction/expect/action_class
    才能测（实测花了约 2 分钟）。这是 D25 的第二半。

    ## 语义边界（不越权）

    `purpose=calibration` —— 与 bootstrap 的 `baseline-ref` 同口径：
    **不声称优化收益、不消耗方向预算**，记录里带 `source=engine:known-variant-certify`
    可审计。要当优化候选，仍需正式写进 `candidates.yaml`。
    """
    bound = str((cands.get("bottleneck") or {}).get("bound") or "")
    allowed = BOUND_ACTIONS.get(bound)
    if not allowed:
        allowed = set().union(*BOUND_ACTIONS.values()) if BOUND_ACTIONS else set()
    action = sorted(allowed)[0] if allowed else "improve-locality"
    # 归因门（bottleneck_problems）在「direction 不在 surfaces.yaml」时要求候选自带
    # `class` 且必须是该 bound 允许的类。calibration 候选的 direction 是 baseline
    # （不是标准攻击面）→ **必须带 class**，否则会被判「无法判断属于哪类攻击面」
    # （真臂 attempt-16 实测：run impl-hip 被这条门拒）。
    _classes = ((_bound_map().get(bound) or {}).get("classes") or []) \
        if bound else []
    cls = sorted(_classes)[0] if _classes else "residency"
    dirs = {str(x.get("id")) for x in (cands.get("directions") or [])
            if isinstance(x, dict)}
    direction = "baseline" if "baseline" in dirs else (
        sorted(dirs)[0] if dirs else "baseline")
    return {
        "id": str(tag),
        "status": "pending",
        "priority": 1,
        "direction": direction,
        "class": cls,
        "action_class": action,
        "purpose": "calibration",
        # P4-B：豁免原因**强制记录**（判据见 engine/purpose_policy.py）。
        "exempt_reason": ("engine:known-variant-certify —— 复测已注册变体/冠军，"
                          "只做校准认证，不声称收益、不参与 claim/promote/冠军"),
        "source": "engine:known-variant-certify",
        "counts_as_optimization": False,
        "expect": "certify：复测已持久化的冠军变体（不声称新收益）",
        "cost_account": {
            "saves": "不声称收益（certify 用途）",
            "adds": "无：直接跑已注册变体，不改代码",
            "fits": "不适用",
            "verdict": "neutral",
            "basis": "引擎自动登记：%s 在 _common.VARIANTS 里但不在候选队列" % tag,
        },
        "change_scope": "不改代码：直接跑 _common.VARIANTS 里已登记的 %s" % tag,
        "expected_evidence": "runs/loop 里出现 tag=%s 的同批 A/B 实测" % tag,
        "precise_target_evidence": "runs/loop/*.jsonl 里 tag=%s 的 cand_ms/base_ms" % tag,
        "_auto_synth": True,
    }
_REFUTING_DECISIONS = ("REJECTED_NO_GAIN", "REJECTED_ACCURACY")
def _bump_direction_in_text(text: str, direction: str, max_refutes: int) -> tuple:
    """在 candidates.yaml 文本里把 `direction` 的 refutes+1；达上限改 exhausted。

    返回 `(new_text, new_refutes, sealed, changed)`。支持两种写法（真实卡两种都有）：
      · 内联：`- {id: occupancy, level: P2, status: open, refutes: 0}`
      · 块式：`- id: occupancy` + 若干缩进行（含 `refutes:` / `status:`）
    **只动该方向的计数与状态**；注释、其它方向、其余段落逐字节不动。
    """
    import re as _re
    changed = False
    new_n = 0
    sealed = False
    # ① 内联写法
    pat_inline = _re.compile(
        r"(\{[^}\n]*?\bid:\s*[\"']?%s[\"']?[^}\n]*?\brefutes:\s*)(\d+)"
        % _re.escape(direction))
    m = pat_inline.search(text)
    if m:
        new_n = int(m.group(2)) + 1
        sealed = new_n >= max_refutes
        text = text[:m.start(2)] + str(new_n) + text[m.end(2):]
        if sealed:
            # 同一花括号内把 status: open → exhausted
            end = text.find("}", m.start())
            seg = text[m.start(): end if end != -1 else len(text)]
            seg2 = _re.sub(r"(\bstatus:\s*[\"']?)open", r"\1exhausted", seg, count=1)
            if seg2 != seg:
                text = text[:m.start()] + seg2 + text[(end if end != -1 else len(text)):]
                changed = True
        return text, new_n, sealed, True
    # ② 块式写法：找到 `- id: <direction>` 起始行，改其块内字段
    lines = text.splitlines(keepends=True)
    start = None
    for i, ln in enumerate(lines):
        if _re.match(r"^\s*-\s*id:\s*[\"']?%s[\"']?\s*$" % _re.escape(direction), ln):
            start = i
            break
    if start is None:
        return text, 0, False, False
    end = len(lines)
    for j in range(start + 1, len(lines)):
        if _re.match(r"^\s*-\s", lines[j]) or (lines[j] and not lines[j][0].isspace()):
            end = j
            break
    block = lines[start:end]
    for k, ln in enumerate(block):
        m2 = _re.search(r"(\brefutes:\s*)(\d+)", ln)
        if m2:
            new_n = int(m2.group(2)) + 1
            block[k] = ln[:m2.start(2)] + str(new_n) + ln[m2.end(2):]
            changed = True
            break
    if not changed:
        return text, 0, False, False
    sealed = new_n >= max_refutes
    if sealed:
        for k, ln in enumerate(block):
            if _re.search(r"\bstatus:\s*[\"']?open", ln):
                block[k] = _re.sub(r"(\bstatus:\s*[\"']?)open", r"\1exhausted", ln, count=1)
                break
    lines[start:end] = block
    return "".join(lines), new_n, sealed, True
FAILCLOSED_ENV = "OPS_FAILCLOSED"
def _failclosed_warn(where: str, why: str) -> bool:
    """开关开 → stderr 显式告警并返回 True；默认关 → 静默返回 False（旧行为）。"""
    if str(os.environ.get(FAILCLOSED_ENV) or "").strip().lower() not in (
            "1", "true", "yes", "on"):
        return False
    print("[FAILCLOSED] %s: %s" % (where, why), file=sys.stderr)
    return True
def _bump_direction_refutes(card, cands, declared, recs_by_tag, tags) -> list:
    """把本轮**确证证伪**的候选方向回写入 `<卡>/candidates.yaml`（每 tag 一次）。

    判据：该 tag 的所有 shape 记录都是 `REJECTED_NO_GAIN` / `REJECTED_ACCURACY`
    （只要有一个 ACCEPTED / INCONCLUSIVE 就不算证伪）。`direction` 必须是
    P 层方向（有 level）—— baseline/performance 这类不参与方向预算。
    返回 `[(direction, new_refutes, sealed), ...]`。
    """
    text = None
    path = Path(str(card)) / "candidates.yaml"
    if not path.is_file():
        return []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    bumped = {}
    # ★ `a.tags` 是**候选 id**，而 `recs_by_tag` 按**变体名**索引（ab.py 输出）。
    #   真臂 attempt-18 实测：只遍历 a.tags → 一条都匹配不到 → 回写永远为空。
    #   这里把 record 的实际变体名并进候选集（顺序：候选 id 先，变体名后）。
    _walk = [str(t) for t in (tags or ())]
    for _k in (recs_by_tag or {}).keys():
        if str(_k) not in _walk:
            _walk.append(str(_k))
    for tag in _walk:
        recs = [r for r in (recs_by_tag or {}).get(str(tag), []) if r]
        if not recs:
            continue
        # ★ P4-B（2026-12-06）：**豁免 purpose 不消耗方向证伪**。
        # 消融件 / 校准复测不探索新方向 —— 把它们测出来的 REJECTED_NO_GAIN
        # 记到方向预算上，等于让对照实验替真候选吃 refute（attempt-64 的后门
        # 之一：用 ablation 把想封的方向「试」掉）。判据只认记录上落盘的
        # purpose（loop_ledger.append_record 强制写），不在这里猜比例。
        if _POLICY is not None and any(
                _POLICY.is_exempt_purpose(r) for r in recs):
            continue
        decs = [str(r.get("decision") or "") for r in recs]
        if not decs or any(d not in _REFUTING_DECISIONS for d in decs):
            continue                     # 有非证伪结论 → 不封方向
        cid = _cid_of(str(tag)) or str(tag)
        cand = (declared or {}).get(cid) or (declared or {}).get(str(tag)) or {}
        # 变体名 → direction 的三层回退：候选字段 → variant 匹配 → `auto-<dir>` 前缀
        direction = str(cand.get("direction") or "")
        if not direction:
            for c in (declared or {}).values():
                if isinstance(c, dict) and str(c.get("variant") or "") == str(tag):
                    direction = str(c.get("direction") or "")
                    if direction:
                        cand = c
                        break
        if not direction and str(tag).startswith("auto-"):
            # `auto-<候选id>`（forge 命名）→ 先当候选 id 查；查不到再当 direction
            _id2 = str(tag)[len("auto-"):]
            _c2 = (declared or {}).get(_id2) or {}
            direction = str(_c2.get("direction") or "")
            if direction:
                cand = _c2
            else:
                direction = _id2
        if not direction:
            continue
        # level：候选自身没有时，用同 direction 的候选反查（auto-* 不在 declared 里）
        lvl = str(cand.get("level") or "").strip().upper()
        if lvl not in ("P0", "P1", "P2", "P3", "P4"):
            for c in (declared or {}).values():
                if isinstance(c, dict) and str(c.get("direction") or "") == direction:
                    lvl = str(c.get("level") or "").strip().upper()
                    break
        if lvl not in ("P0", "P1", "P2", "P3", "P4"):
            continue                     # baseline/performance 等不计方向预算
        if direction in bumped:
            continue                     # 同一方向本轮只 +1（多 shape 不重复计）
        # ★ 2026-12-05：**结构性走偏**（整层换库/dense-N×/多趟 HBM/1.5x 硬上限）
        #   不能用来封"分段替换"方向 —— attempt-52 实测：整层 dense 版 1.53x/1.57x
        #   被算成 native-kernel-segment 的 refute，直接把 gemm1 分段路线封死。
        _reasons = " ".join(str(r.get("reason") or "") for r in recs)
        _structural = any(k in _reasons for k in
                          ("整层换库", "dense-N×", "多趟 HBM", "D2H",
                           "1.5x 硬上限", "结构性走偏"))
        if _structural and direction == "native-kernel-segment":
            continue
        new_text, n, sealed, changed = _bump_direction_in_text(
            text, direction, MAX_DIRECTION_REFUTES)
        if not changed:
            continue
        # 写完立刻校验：YAML 可解析且该方向 refutes 真的变了
        try:
            import yaml as _yaml
            old_doc = _yaml.safe_load(text) or {}
            new_doc = _yaml.safe_load(new_text) or {}
            old_n = {str(x.get("id")): int(x.get("refutes") or 0)
                     for x in (old_doc.get("directions") or []) if isinstance(x, dict)}
            new_n = {str(x.get("id")): int(x.get("refutes") or 0)
                     for x in (new_doc.get("directions") or []) if isinstance(x, dict)}
            if new_n.get(direction) != old_n.get(direction, 0) + 1:
                continue
        except Exception as e:                           # noqa: BLE001
            # ★ C 类 #26（P2-C）：yaml 重解析/增量校验失败 → 原来静默跳过该
            #   方向回写（记账可能没生效）。开关开时显式告警；回写语义不变。
            _failclosed_warn(
                "loop._bump_direction_refutes",
                "方向 %r 回写校验失败（%s: %s）—— 跳过该方向回写，"
                "本次方向预算记账可能没生效"
                % (direction, type(e).__name__, e))
            continue
        text = new_text
        bumped[direction] = (n, sealed)
    if bumped:
        _write_candidates(path, text)
    return [(d, n, sealed) for d, (n, sealed) in bumped.items()]
def _backfill_calibration_classes(cands, declared, tags) -> list:
    """给**老卡上已存在的** calibration 候选补 `class`（归因门需要）。

    为什么：persist 早期版本（&lt; ad02a33）写进卡的 calibration 条目没有 `class`，
    而 direction=baseline 不在 surfaces.yaml → `bottleneck_problems` 会拒跑
    （试真臂 attempt-16：手补 class 才跑通）。这里运行时兜底，幂等、只补不改别的字段。
    """
    bound = str((cands.get("bottleneck") or {}).get("bound") or "")
    classes = ((_bound_map().get(bound) or {}).get("classes") or []) if bound else []
    cls = sorted(classes)[0] if classes else "residency"
    fixed = []
    for tag in tags:
        c = declared.get(str(tag))
        if not isinstance(c, dict) or c.get("class"):
            continue
        if str(c.get("purpose") or "") != "calibration":
            continue
        c["class"] = cls
        fixed.append(str(tag))
    return fixed
def _autosynth_known_variants(card, cands, declared, tags, refuted=()) -> list:
    """把 tags 里「已知变体但未登记」的补进 `cands`/`declared`；返回补上的列表。

    幂等：已声明或已判死的 tag 不动。
    """
    added = []
    known = _known_variant_tags(card)
    for tag in tags:
        t = str(tag)
        if t in declared or t in set(refuted or ()):
            continue
        if t not in known:
            continue
        cand = _synth_calibration_candidate(card, cands, t)
        cands.setdefault("candidates", []).append(cand)
        declared[t] = cand
        added.append(t)
    return added
def _champion_remeasure_problem(tags, declared, champion, force=False, e2e=None,
                                recalibrate=False) -> str:
    """重测 **champion**（即使换弱 base）不产生新结论 —— 返回问题文案；空 = 放行。

    ## 为什么（定时巡检 attempt-41 实测，2026-12-05）

    attempt-41 里 agent 仍执行 `run impl-kpack --base-impl lightop-1000-128`：
    champion 对弱基线必然「大幅加速」，但比账本 champion 并不更快 ——
    这正是题面门槛 bug 的另一种活法。原 `_self_compare_problem` 允许
    `--base-impl` 显式指定，于是被用来绕开「自己跟自己比」。
    现在：tag == champion 且候选 purpose != calibration → 拒绝；
    确需认证（复测冠军）时把候选 purpose 设 calibration，或 `--force`。

    ★ FIX7（2026-12-06）：`e2e` 非空 = 本次是 `run <champion> --e2e <端到端门>`
    的**转正**动作（PENDING_E2E → ACCEPTED，rc=0 才算过），只做端到端精度/交付
    校验，不是「重测冠军声称新收益」。原实现先按重测冠军拒，导致 next 给的唯一
    转正命令被引擎自己拒 → 冠军永久无法转正（attempt-66 实测）。

    ★ FIX16（attempt-68 死锁）：冠军转正后已是 ACCEPTED，此时「重测冠军」是
    **结构上唯一还能跑的动作**（新候选全被语言/方向门拒、GPU 又忙）。
    原实现只认 `--force`，而 `--force` 语义是「我硬闯已证伪项」—— 用它做校准
    会让账本看不出「这是校准」。现在补 `--recalibrate`：**允许**重测，但下游
    `_decide_variant` 会把判定归一成 `CALIBRATION_ONLY`（不声称收益、不进 best/
    冠军），并在记录里留 `recalibrate=True`。与 FIX7 不冲突：`--e2e` 优先级更高
    （转正是真交付路径），`--recalibrate` 只在没有 `--e2e` 时生效。
    """
    if not champion:
        return ""
    same = [str(t) for t in (tags or ()) if str(t) == str(champion)]
    if not same:
        return ""
    purposes = {str((declared.get(t) or {}).get("purpose") or "")
                for t in same}
    if "calibration" in purposes or force or e2e or recalibrate:
        return ""
    return ("候选 %s 是当前**冠军**（champion=%s）—— 重测冠军（即使换弱 base）"
            "不产生新结论，只会把「相对弱基线」误当收益。要做就实现新候选/HIP；"
            "确需认证复测请把候选 purpose 设为 calibration（或 --force）。"
            % ("、".join(same), champion))
def _self_compare_problem(tags, base, explicit_base=None) -> str:
    """候选 == 当前 base（且没显式指定对照）时的问题文案；空 = 没问题。

    为什么（真臂 attempt-13 实测）：base 被提升成 impl-hip 后，agent 又跑
    `run impl-hip` —— 自己跟自己比，判 INCONCLUSIVE（−0.24% 在噪声内），
    既不能 claim 也不能交付，白烧一轮。这里提前拦住并给可执行出路。
    """
    if not base or explicit_base:
        return ""
    same = [str(t) for t in (tags or ()) if str(t) == str(base)]
    if not same:
        return ""
    return ("候选 %s 就是**当前基线**（base=%s）—— 自己跟自己比只会得到 "
            "INCONCLUSIVE。要么 `--base-impl <对照>` 明确对照，要么直接做"
            "下一层候选（换结构/换语言/新方向）。" % ("、".join(same), base))
def _card_variant_names(card):
    """卡的已知变体名集合（candidates.yaml 的 `variant` + `defaults.base` +
    `_common.py::VARIANTS`）。拿不到就返回空集（调用方据此不校验）。

    ## 为什么需要（2026-12-03 回归实测）

    `_read_promoted_base` 回落到 `<卡>/baselines/base.json` 后，
    卡改了变体表（删/改名）残留的 base.json 会让后续 run 用**不存在的变体**
    → `run` 阶段失败，报错离根因很远（"未知变体"而不是"base.json 脏了"）。

    所以在回落时校验：base 不在变体表里 → 当作脏状态忽略。
    """
    names = set()
    try:
        d = load_candidates(card)
        for c in (d.get("candidates") or []):
            v = c.get("variant") if isinstance(c, dict) else None
            if v:
                names.add(str(v))
        bs = (d.get("defaults") or {}).get("base")
        if bs:
            names.add(str(bs))
    except Exception:                                   # noqa: BLE001
        pass
    p = Path(str(card)) / "_common.py"
    try:
        if p.is_file():
            txt = p.read_text(encoding="utf-8", errors="replace")
            m = re.search(r"(?m)^VARIANTS\s*=\s*\{([^}]*)\}", txt)
            if m:
                for q in re.findall(r"[\"']([A-Za-z0-9_.\-]+)[\"']\s*:", m.group(1)):
                    names.add(q)
    except (OSError, ValueError):
        pass
    return names
def _read_promoted_base(card):
    """上一轮的晋升基线。两个位置：

    1. `artifact_dir(card)/runs/loop/base.json` —— **同 attempt 内**的上一轮
       （`artifact_dir` 按 attempt 名分目录，所以它**跨 attempt 结构上不可复用**）
    2. `<卡>/baselines/base.json` —— **跨 attempt** 的真状态，
       由 `engine/persist.py` 在 attempt 收尾写回（业主 2026-12-03 批准）。

    ## 为什么必须读 2（实测）

    persist 写 `<卡>/baselines/base.json`，但引擎**从来没有读者**
    （全仓 grep：只有 `guard.py` 的写权白名单提到它）= **死写**。
    于是 attempt-2 永远拿不到 attempt-1 晋升的 base → `carryover=0`。

    顺序：先 1（同 attempt 更新鲜），再回落 2（跨 attempt）。
    """
    known_names = _card_variant_names(card)
    for p in (artifact_dir(card) / "runs" / "loop" / "base.json",
              card / "baselines" / "base.json"):
        try:
            if not p.is_file():
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not (isinstance(d, dict) and d.get("base")):
            continue
        # **校验 base 是已知变体**：卡改了变体表后残留的 base.json 会让后续 run
        # 用不存在的变体（回归实测：impl-b 已删除但 base.json 还写着它）。
        if known_names and str(d.get("base")) not in known_names:
            continue
        return d
    return None
def _base_source_identity(card, known):
    """base 源码身份：knowledge 记了 `impl_sha256` 就核对卡内实现文件。

    借鉴 hygon 的「setup 时冻结 reference/baseline/benchmark」：旧的最好成绩只有
    在**源码还是那一份**时才配当分母。这里不阻塞（knowledge 的 ms 本来就只用于
    「谁是最强」的判断，分母每轮重测），但必须**留痕**：不一致时写
    `base_source_frozen=False` 并提示 remeasure baseline —— 否则读账本的人会拿
    一个已经改过的实现的历史最好值当比较对象。
    """
    import hashlib as _hashlib
    hashes = {str(e.get("impl_sha256")) for e in (known or {}).values()
              if e.get("impl_sha256")}
    out = {"base_source_sha256": None, "base_source_frozen": None,
           "base_source_why": ""}
    if not hashes:
        return out
    cands = []
    for p in (card / "_common.py", card / "baselines" / "impl.py",
              card / "impl.py", card / "kernels.py"):
        if p.is_file():
            cands.append(p)
    if not cands:
        out["base_source_why"] = ("knowledge 记了 impl_sha256，但卡内没有可核对的"
                                  "实现文件")
        return out
    for p in cands:
        try:
            sha = _hashlib.sha256(p.read_bytes()).hexdigest()
        except OSError:
            continue
        if out["base_source_sha256"] is None:
            out["base_source_sha256"] = sha
        if sha in hashes:
            out.update(base_source_sha256=sha, base_source_frozen=True,
                       base_source_why="knowledge 的 impl_sha256 与 %s 一致" % p.name)
            return out
    out["base_source_frozen"] = False
    out["base_source_why"] = (
        "knowledge 记的 impl_sha256=%s 与卡内实现文件不一致（现为 %s）—— "
        "base 源码已变，旧的最好成绩不能直接当分母：start a new run and "
        "remeasure baseline（重测基线后重蒸 knowledge）"
        % (",".join(sorted(h[:12] for h in hashes)),
           str(out["base_source_sha256"])[:12]))
    return out
def _resolve_run_base(card, defaults, explicit=None, promoted=None):
    """解析本轮 base：**默认取 knowledge 的当前最强**，显式覆盖必须留痕。

    这是 2026-12-02「假胜利」的修法。真跑证据：agent 拿题面基线 lightop
    （0.589 ms）当分母，判 ACCEPTED −68%；同一实现对比当前最强 impl-a
    （0.1824 ms）其实慢 +2.4%。**base 由 agent 选，结论就能被选择性地制造。**

    规则：
      ① 不传 `--base-impl` → 引擎从 `knowledge/best_known.json` 取当前最强；
         取不到才退回卡声明的 `defaults.base`（provenance=task-baseline）。
      ② 显式 `--base-impl` 允许覆盖，但 provenance 固定 `agent-override`，
         记录里读账本的人能一眼看出这个 ACCEPTED 是跟谁比的。
      ③ **shape 精确匹配**，不拿别的形状的数顶替（hygon：Shapes are never
         silently resized）。knowledge 有可采纳最好成绩、但本轮 shape 一个都
         对不上 → 抛 `BaseContractError`（重配 bench_args 或补 knowledge，别静默降级）。

    返回 dict；字段经 `_base_record_fields()` 原样写进账本。
    """
    card = Path(str(card))
    defaults = defaults or {}
    known = _known_bests(_read_best_known(card))
    shapes = _target_shapes(defaults)
    matched = {s: known[s] for s in shapes if s in known}
    unknown_shapes = [s for s in shapes if s not in matched]
    declared = _baseline_name(defaults)
    res = {
        "base": None,
        "provenance": BASE_PROVENANCE_NONE,
        "known": matched,
        "shapes": list(shapes),
        "unknown_shapes": unknown_shapes,
        "declared": declared or None,
        "source": None,
        "reason": "",
        "injectable": False,
    }
    if known and shapes and not matched:
        raise BaseContractError(
            "knowledge 里有已知最强（%s），但本轮要测的 shape（%s）在 knowledge "
            "里没有已知最强 —— 拒绝拿别的形状的 base 静默顶替"
            "（Shapes are never silently resized）。请核对卡 bench_args 的 "
            "--shapes/--shape，或给 %s 补该 shape 的 best_known 后再跑"
            % (", ".join(sorted(known)), ", ".join(shapes), card.name))
    variants = sorted({e["variant"] for e in matched.values()})
    if explicit:
        res["base"] = str(explicit).strip()
        res["provenance"] = BASE_PROVENANCE_OVERRIDE
        res["reason"] = ("本轮 base 由 agent 显式指定（--base-impl %s），不是引擎从 "
                      "knowledge 选的最强" % res["base"])
    elif promoted and promoted.get("base"):
        res["base"] = str(promoted["base"]).strip()
        res["provenance"] = BASE_PROVENANCE_PROMOTED
        res["source"] = str(artifact_dir(card) / "runs" / "loop" / "base.json")
        res["reason"] = "本轮 base 取引擎上一轮晋升的基线（runs/loop/base.json）"
    elif len(variants) == 1:
        res["base"] = variants[0]
        res["provenance"] = BASE_PROVENANCE_BEST
        _hit = sorted(matched)[0]
        res["source"] = "knowledge/best_known.json#best.%s" % _hit
        res["reason"] = ("本轮 base 取 knowledge/best_known.json 的当前最强：%s"
                      "（%s, %.4f ms）" % (variants[0], _hit, matched[_hit]["ms"]))
    elif declared:
        res["base"] = declared
        res["provenance"] = BASE_PROVENANCE_TASK
        res["reason"] = ("knowledge 里没有可直接用于本轮各档的单一当前最强 → 退回"
                      "卡声明的题目基线 %s（判定会降级成 %s）"
                      % (declared, DECISION_VS_TASK_BASELINE))
    else:
        res["reason"] = ("既没有 knowledge 当前最强、卡也没声明 base —— 本轮 base "
                      "不明，判定只能记 %s" % DECISION_VS_TASK_BASELINE)
    if unknown_shapes:
        res["reason"] += ("；%s 在 knowledge 里没有已知最强（未测），该档不能声称"
                       "打赢了当前最强" % ", ".join(unknown_shapes))
    # 多档的最强不是同一个实现 → 一个 --base 覆盖不了所有档，退回题目基线并降级。
    if not explicit and not promoted and len(variants) > 1:
        res["base"] = declared or res["base"]
        res["provenance"] = BASE_PROVENANCE_TASK
        res["reason"] = ("本轮各 shape 的当前最强不是同一个实现（%s）—— 单一 base "
                      "无法同时对齐，退回题目基线 %s（判定降级）"
                      % (", ".join("%s=%s" % (s, matched[s]["variant"])
                                   for s in sorted(matched)), res["base"]))
    res.update(_base_source_identity(card, matched))
    return res
def _apply_base_to_defaults(defaults, res):
    """把解析出的 base 写进本轮真正传给 ab.py 的 `defaults`（含 bench_args）。

    返回 `(ok, why)`。`ok=False` 表示卡没声明 `bench_args`，引擎**无法**保证
    ab.py 真的用了这个 base —— 这种轮次不能在记录里声称「对最强」。
    """
    base = (res or {}).get("base")
    if not base:
        return True, "无 base 可注入（记录里会标 no-best-known）"
    ba = (defaults or {}).get("bench_args")
    if ba is None:
        return False, ("candidates.yaml 未声明 bench_args，引擎无法把 base=%s 注入 "
                       "ab.py 调用 —— 本轮不保证 base 是当前最强" % base)
    ba = [str(x) for x in ba]
    hit = False
    for i, tok in enumerate(ba):
        if tok == "--base" and i + 1 < len(ba):
            ba[i + 1] = str(base)
            hit = True
    if not hit:
        ba += ["--base", str(base)]
    defaults["bench_args"] = ba
    defaults["base"] = str(base)
    res["injectable"] = True
    return True, ""
def _base_record_fields(res, shape=None):
    """一条记录里必须留痕的 base 元数据（`--base-impl` 覆盖也要一眼看出来）。"""
    res = res or {}
    shape = str(shape or "")
    known = (res.get("known") or {}).get(shape) or None
    base = str(res.get("base") or "")
    is_best = bool(base) and bool(known) and base == known.get("variant")
    if res.get("provenance") == BASE_PROVENANCE_PROMOTED and base:
        # ★ 2026-12-05：engine 自己晋升的基线**可以压过 stale knowledge**。
        # 实测 attempt-22：knowledge/best_known.json 还写着 impl-a 0.1824（12-02 的），
        # 而 base.json 已晋升 impl-hip 0.16272 —— base≠knowledge.variant → 被误判
        # 「base 不是最强」→ 把 0.15712（比两者都快 -4.1%）降级成 VS_TASK_BASELINE。
        # 判据只认机器可核的 ms：晋升基线的 ms 不差于 knowledge 已知最强，就算最强。
        _kms = (known or {}).get("ms")
        _bms = res.get("ms")
        try:
            if _kms is None or (_bms is not None and float(_bms) <= float(_kms)):
                is_best = True
        except (TypeError, ValueError):
            is_best = True
    if base and not bool(res.get("injectable")):
        is_best = False            # 没注入进 ab.py 调用 = 不能证明对最强
    return {
        "base_variant": base or None,
        "base_provenance": res.get("provenance"),
        "base_is_best": bool(is_best),
        "base_known_best": dict(known) if known else None,
        "base_shapes": list(res.get("shapes") or []),
        "base_provenance_source": res.get("source"),
        "base_source_sha256": res.get("base_source_sha256"),
        "base_source_frozen": res.get("base_source_frozen"),
    }
def _downgrade_decision(decision, is_best):
    """base 不是当前最强 ⇒ `ACCEPTED_*` 一律降级，**不许叫 ACCEPTED**。

    防什么回归：2026-12-02 的假胜利 —— 打赢题目基线（lightop 0.589 ms）判
    ACCEPTED −68%，实际比当前最强 impl-a（0.1824 ms）慢 2.4%。判定名必须
    表达「只是相对题目基线赢了」，否则报告与账本都会被读成真胜利。
    """
    d = str(decision or "")
    if is_best or not d.startswith("ACCEPTED"):
        return d
    if d == DECISION_VS_TASK_BASELINE:
        return d
    return DECISION_VS_TASK_BASELINE
def _is_suspect_inconclusive(decision, delta_pct) -> bool:
    """INCONCLUSIVE 但相对变化 ≥1% → **可疑收益**，必须加采样重测。

    ## 为什么（真臂 attempt-21/24/26 实测，2026-12-05）

    `impl-fastmath` 多次被测：cand 0.1588~0.1595 vs base 0.1628~0.1645
    （−2~−3%，方向一致且不慢），但噪声门判 `INCONCLUSIVE` → 记录被当
    「没测准」放着、不进晋升、下一轮再试一次又 INCONCLUSIVE。
    真收益在噪声里被丢掉了。判据：`INCONCLUSIVE` 且 |Δ| ≥ 1% 就该**加采样**
    （rounds/重复），而不是记一笔了事。
    """
    if str(decision or "") != "INCONCLUSIVE":
        return False
    try:
        return abs(float(delta_pct)) >= 1.0
    except (TypeError, ValueError):
        return False
def _should_downgrade(decision, base_meta, cand_ms) -> bool:
    """base 不是当前最强时是否要降级判定。

    ## 铁律与例外（2026-12-05 attempt-22 实测）

    铁律（防假胜利）：打赢「题目基线/弱参照」不算赢，判定必须降级为
    `ACCEPTED_VS_TASK_BASELINE`。反例：2026-12-02 有人用 lightop 0.589ms 当
    base 判 −68%，实际比当前最强 impl-a 0.1824 慢 2.4%。

    **例外**：候选的 ms **真的打赢 knowledge 记录的最强**（`cand_ms < known.ms`）
    时，降级没有意义 —— 它就是新的最强，只是 base 选得不够好。
    实测 attempt-22：impl-kpack 0.15712 打赢 knowledge 最强 0.1824 和晋升基线
    0.16272，却因 base≠knowledge.variant 被降级，真实 −4.1% 被丢掉。

    返回 True 表示必须降级。
    """
    d = str(decision or "")
    if (base_meta or {}).get("base_is_best"):
        return False
    if not d.startswith("ACCEPTED"):
        return False
    known = (base_meta or {}).get("base_known_best") or {}
    kms = known.get("ms")
    # ── P1（2026-12-05）：例外口子收紧 ──
    #
    # 原实现是「`kms is not None and cand_ms < kms` ⇒ 不降级」，也就是
    # **knowledge 缺该 shape 的 known best 时 kms=None，例外不成立 → 降级**。
    # 这个语义本来是对的，但审计实测 66 条 ACCEPTED 里 27 条（41%）
    # `base_is_best=False`，说明降级在大面积失效。
    #
    # 收紧两点：
    #   ① 例外必须**同时**满足「known 存在」且「cand 真的打赢 known」——
    #      任何一项不成立都降级，绝不因为「比 base 快」就放行；
    #   ② known 缺失（kms is None）时**显式**降级并留痕，不再靠隐式 fallthrough，
    #      让 why 里能看出「是因为没有参照才降级」，而不是「看起来像打赢」。
    if kms is None:
        # 没有可比的最强参照 ⇒ 无法证明「打赢当前最强」⇒ 必须降级。
        return True
    try:
        if cand_ms is not None and float(cand_ms) < float(kms):
            return False
    except (TypeError, ValueError):
        pass
    return True
def _check_base_role(card, defaults, calibration=False):
    """P0-2：基线必须是可作性能对比的角色。

    `correctness_only`（含 ref-heavy / torch-native 这类未优化参考实现）
    可以用于验正确性，但「打赢未优化的参考实现」没有工程意义——
    而 loop.py 原先完全不读这个字段，换张卡就可能把参考实现当基线。
    """
    # variants.yaml 的读法与 schema（`variants:` 列表、元素是 dict）收在 card 里：
    # 这里原先自己 safe_load + `d.get("variants") or []`，于是同一份文件在
    # loop / explore / rank_impls 三处各有一套「不是 dict 怎么办」的分支。
    roles = {}
    for v in _CARD.load_variants(card):
        if isinstance(v, dict):
            tag = v.get("tag") or v.get("name") or v.get("id")
            if tag:
                roles[str(tag)] = str(v.get("role") or "")
    # 基线名可能来自 defaults.base，也可能写在 bench_args 里
    base = str(defaults.get("base") or "")
    if not base:
        ba = defaults.get("bench_args") or []
        for i, a in enumerate(ba):
            if a == "--base" and i + 1 < len(ba):
                base = str(ba[i + 1])
                break
    if base and roles.get(base) == "correctness_only":
        # 新算子还没有 competitor 时，参考实现是**唯一**可用基线；
        # 这时允许跑，但记录里必须标明"对比对象是参考实现"，不能当成
        # "打赢了现成库"。ForgeKernel 的 target 就是"比参考快 x 倍"。
        has_competitor = any(r in ("competitor", "primary", "fallback")
                             for r in roles.values())
        if not has_competitor:
            print(_c("caveat：本卡没有 competitor 变体 —— 以参考实现作基线，"
                     "结论只代表「比参考快」，不代表打赢现成库。", WARN))
            return
        if calibration:
            # 新算子第一次跑：还没有 competitor 基线，先用参考实现**校准**，
            # 只取 t_actual，不声称收益（判定写 CALIBRATION_ONLY）。
            print(_c("caveat：基线 %s 是 correctness_only 参考实现 —— "
                     "本轮只作校准（CALIBRATION_ONLY），不计收益。"
                     % base, WARN))
            return
        print(_c(_reject(RULE_BASE_ROLE,
                         "拒绝跑：基线 %s 的 role=correctness_only —— 它是未优化的参考实现，"
                         "打赢它没有工程意义。换一个 role=competitor 的实现作基线。"
                         % base), WARN))
        raise SystemExit(2)
def _cid_of(variant):
    """变体名 → 候选 id 的反查。没有映射就返回 None。"""
    return _V2C.get(variant)
def _bn_signal(card):
    """从 roofline.json 读 bottleneck signal（M2.5 diagnose.py 的产出位置）。

    没有就返回 None —— 不许编一个。signal 是 diagnose.py 从 PMC 算出来的，
    人写的不算。
    """
    p = card / "roofline.json"
    if not p.is_file():
        return None
    d = _CARD.load_roofline(card)
    sig = d.get("bottleneck_signal")
    return sig if isinstance(sig, str) and sig else None
def _falsified_of(decision):
    """decision → falsified 三态的**唯一映射**（v4 螺栓 B1）。

    true   —— 这条方向被证伪，EV 衰减因子要吃它
    false  —— 方向有效
    null   —— 本轮不可信（noise / 没测出结论），**不计入证伪次数**

    为什么 noise 不能计入证伪：噪声过大时判「没提升」本身就是错的，
    把它算成证伪会让 EV 的 (1 − 0.5×已证伪次数) 因子错误衰减，
    好方向被过早判死。这是 loop.py 早先 impl-broken / direction-refuted
    两分法的延伸：实现级失败（没做成）≠ 方向级失败（做成了但没用）。
    """
    if decision in ("REJECTED_NO_GAIN", "REJECTED_ACCURACY"):
        # 显著变慢、或精度不过 —— 都是「这条路不通」的硬证据
        return True
    if decision in ("INCONCLUSIVE", "ERROR"):
        return None
    if decision in ("ACCEPTED_BITEXACT", "ACCEPTED_NUMERICS",
                    "ACCEPTED_NUMERICS_PENDING_E2E", "ACCEPTED_NO_NUMERICS"):
        return False
    return None


# ══════════════════════════════════════════════════════════════════════
# impl 契约 / 报告渲染（原 loop_impl.py）
# ══════════════════════════════════════════════════════════════════════

_ACTION_OF_CMD = {
    "run": "ab_test",
    "claim": "claim",
    "promote": "promote",
    "report": "deliver",
    "record": "ab_test",
    "ablate": "ablate",
    "paired": "paired",
    "verify": "claim",
}
_REPORT_TPL = (Path(__file__).resolve().parents[1]
               / "instrument" / "prompts" / "report.md")
_REPORT_MARK = re.compile(r"^<!-- (\w+) -->\n", re.M)
_REPORT_PH = re.compile(r"\{\{(\w+)\}\}")
def _report_fragments():
    """`report.md` 的命名片段（`<!-- name -->` 分隔）。"""
    text = _REPORT_TPL.read_text(encoding="utf-8")
    marks = list(_REPORT_MARK.finditer(text))
    frags = {}
    for i, m in enumerate(marks):
        start = m.end()
        if i + 1 < len(marks):
            body = text[start:marks[i + 1].start()]
            if body.endswith("\n"):          # 片段之间的分隔换行
                body = body[:-1]
        else:
            body = text[start:]              # 最后一段：保留文件末尾的原样
        frags[m.group(1)] = body
    return frags
def _report_fill(tpl, **ctx):
    return _REPORT_PH.sub(lambda m: str(ctx.get(m.group(1), "")), tpl)
_TOOL_EVIDENCE_NAMES = ("kernel_trace", "pmc_counters", "isa_probe", "att_trace",
                        "kernel_stack", "where_time_goes", "why_slow")
def _mcp_calls_this_round():
    """扫当前会话 transcript，返回本轮调过的 MCP 工具名集合。

    找 transcript 的路径：claude 把会话写在 `~/.claude/projects/<cwd slug>/*.jsonl`。
    拿不到就返回空集（fail-open：不因为是新环境就把所有 run 判 invalid）。
    """
    import glob as _glob
    import os as _os
    try:
        cwd = _os.getcwd()
        slug = cwd.replace("/", "-")
        cands = _glob.glob(_os.path.expanduser(
            "~/.claude/projects/%s/*.jsonl" % slug))
        if not cands:
            return set()
        newest = max(cands, key=_os.path.getmtime)
        names = set()
        with open(newest, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if '"tool_use"' not in line or "mcp__" not in line:
                    continue
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                content = (d.get("message") or {}).get("content")
                if not isinstance(content, list):
                    continue
                for b in content:
                    if (isinstance(b, dict) and b.get("type") == "tool_use"
                            and str(b.get("name") or "").startswith("mcp__")):
                        names.add(str(b.get("name")).replace("mcp__ops-toolbox__", ""))
        return names
    except Exception:                                 # noqa: BLE001
        return set()
_EVIDENCE_WORDS = ("kernel", "pmc", "占比", "ms", "%", "us", "µs", "vgpr", "lds")
def _evidence_filled(text):
    """evidence 段填了吗。只看非注释、非空的实质行。"""
    if not text:
        return False
    body = []
    in_comment = False
    for line in str(text).splitlines():
        st = line.strip()
        if st.startswith("<!--"):
            in_comment = True
            continue
        if in_comment:
            if "-->" in st:
                in_comment = False
            continue
        if st:
            body.append(st)
    if not body:
        return False
    joined = "\n".join(body)
    if "未调用工具" in joined:                        # 明确声明没调，算合规
        return True
    # ★ 模板占位本身也算「没填」——它是引擎写的提示，不是 agent 的依据。
    # 实测（2026-12-03）：占位文本「（本轮已调用：kernel_trace —— 把关键数字贴这里）」
    # 含 kernel 和 %，会被关键词判据误判成已填 → 门形同虚设。
    if "把关键数字贴在这里" in joined or "本轮已调用：" in joined:
        return False
    return any(w.lower() in joined.lower() for w in _EVIDENCE_WORDS)
def _shape_section(rec, card):
    """B4：逐档耗时表（base vs cand），**每档独立一行，禁止跨档对比**。

    实测踩过：pub-4096 的 0.2886 与 pub-2048 的 0.17 被写成一句
    「0.2886 vs 0.17」—— 那是 §2 shape 混标的同类错误。
    """
    rows = []
    # ① 记录自带逐档数据（shapes）
    shp = (rec or {}).get("shapes")
    if isinstance(shp, list) and shp:
        for s in shp:
            if not isinstance(s, dict):
                continue
            rows.append((str(s.get("uuid") or s.get("shape") or "?"),
                         s.get("base_ms"), s.get("median_ms") or s.get("cand_ms")))
    # ② 单档记录
    if not rows:
        rows.append((str((rec or {}).get("shape") or "?"),
                     (rec or {}).get("base_ms"), (rec or {}).get("cand_ms")))
    out = ["## 3. 逐档耗时（**每档独立，禁止跨档对比**）", "",
           "| 档位 | base (ms) | 本实现 (ms) | Δ |", "|---|---|---|---|"]
    for name, b, c in rows:
        try:
            bf, cf = float(b), float(c)
            d = "%.2f%%" % ((cf / bf - 1.0) * 100.0) if bf else "?"
            out.append("| `%s` | %.4f | %.4f | %s |" % (name, bf, cf, d))
        except (TypeError, ValueError):
            out.append("| `%s` | %s | %s | ? |" % (name, b or "未测", c or "未测"))
    out += ["", "> ⚠️ 各档 base 不同，**只能同档内比 Δ**；不许拿 4096 的数比 2048。", ""]
    return "\n".join(out)
def _check_evidence_gate(report_path, mcp_names):
    """B3：report 的「依据」段填了吗。返回 (ok, why)。

    判据（业主：一个数字 + 一个名字即可）：
      · 本轮没调分析类工具 → 通过（evidence 段会是「未调用工具」）
      · 调了但 evidence 段仍是模板注释/空 → 不过
      · 段里出现 kernel/pmc/占比/ms/% 等 → 通过
    """
    try:
        txt = Path(str(report_path)).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return True, ""                    # 读不到就 fail-open，不误伤
    # 抠出「## 7. 依据（工具输出）」到下一个 ## 之间
    m = re.search(r"##\s*依据（工具输出）\s*(.*?)(?=\n##\s|\Z)", txt, re.S)
    seg = m.group(1) if m else ""
    hits = [n for n in (mcp_names or ()) if n in _TOOL_EVIDENCE_NAMES]
    if not hits:
        return True, ""                    # 没调分析类工具，不要求
    if _evidence_filled(seg):
        return True, ""
    return False, ("本轮调过 %s，但 report 的「依据」段没有数字。"
                   "把工具返回的关键数字（kernel 名 + 耗时/占比）贴进 `## 7. 依据（工具输出）` 段"
                   % ", ".join(sorted(hits)))
def _base_health(card, shape, base_ms):
    """本次 retested 分母健康吗。返回 {ok, deviation_pct, history_ms, why}。

    2026-12-04：attempt-24 的 pub-4096 base 重测成 0.30432，
    历史最好 0.2894（上臂）/ 任务线 0.2880 —— 慢 5%，是坏分母。
    对坏分母算 delta 会把「其实只慢 0.5%」放大成「慢 4.89%」。
    """
    out = {"ok": True, "deviation_pct": None, "history_ms": None, "reason": ""}
    try:
        _b = float(base_ms)
    except (TypeError, ValueError):
        return out
    if not _b:
        return out
    # 历史最好：账本里同 shape 的最快 base_ms。
    # **必须多根查**：真臂的账本在 .artifacts/<arm>/<op>_<attempt>/runs/loop，
    # 卡内 runs/loop 只是拷进去的旧数据（实测 read_records(card) 拿不到本轮）。
    try:
        best = None
        _roots = [Path(str(card)) / "runs" / "loop"]
        try:
            _roots.append(artifact_dir(Path(str(card))) / "runs" / "loop")
        except Exception:                             # noqa: BLE001
            pass
        _roots.append(Path.cwd() / "runs" / "loop")
        for _rd in _roots:
            if not _rd.is_dir():
                continue
            for _f in sorted(_rd.glob("*.jsonl")):
                for _ln in _f.read_text(encoding="utf-8", errors="replace").splitlines():
                    _ln = _ln.strip()
                    if not _ln:
                        continue
                    try:
                        r = json.loads(_ln)
                    except ValueError:
                        continue
                    if str(r.get("shape") or "") != str(shape or ""):
                        continue
                    rb = r.get("base_ms")
                    if isinstance(rb, (int, float)) and not isinstance(rb, bool) and rb > 0:
                        if best is None or rb < best:
                            best = float(rb)
        # ★ 优先用**任务线 must_beat** 作为水位参照（最可靠）：
        # attempt-24 实测：pub-4096 全轮 base 在 0.303–0.306，而任务线 0.2880
        # → 整轮窗口偏慢 5%+，不是单条脏。用账本最快 base（本臂 0.3030）比不出来。
        _must = {}
        try:
            _defn = Path(str(card)).parent.parent.parent / ".." / "tasks"
            for _dp in (Path.cwd() / "tasks", Path(str(card)).parents[3] / "tasks"):
                _f = _dp / str(Path(str(card)).name) / "definition.json"
                if _f.is_file():
                    _must = json.loads(_f.read_text(encoding="utf-8")).get("must_beat") or {}
                    break
        except Exception as e:                        # noqa: BLE001
            print("[warn] _base_health: 读 tasks/definition.json 的 must_beat 失败，"
                  "基准水位只能退回账本最快值：%s: %s" % (type(e).__name__, e),
                  file=sys.stderr)
        _limit = None
        for _k, _v in (_must or {}).items():
            if str(_k) == str(shape or ""):
                try:
                    _limit = float(_v)
                except (TypeError, ValueError):
                    pass
        if _limit:
            out["must_beat"] = _limit
            dev2 = (_b / _limit - 1.0) * 100.0
            out["deviation_vs_must_pct"] = round(dev2, 3)
            if dev2 > 3.0:
                out["ok"] = False
                out["reason"] = ("本次重测分母 %.5f 比任务线 %.4f 慢 %.2f%% —— "
                              "整轮窗口偏慢，Δ 不可信（对任务线算只有 %+.2f%%）"
                              % (_b, _limit, dev2, (_limit / _b - 1.0) * 100.0))
        if best and out["ok"]:
            out["history_ms"] = best
            dev = (_b / best - 1.0) * 100.0
            out["deviation_pct"] = round(dev, 3)
            if dev > 3.0:
                out["ok"] = False
                out["reason"] = ("本次重测分母 %.5f 比历史最好 %.5f 慢 %.2f%% —— "
                              "疑似脏窗口，Δ 不可信" % (_b, best, dev))
    except Exception as e:                            # noqa: BLE001
        print("[warn] _base_health: 分母健康度检查失败，本次按「健康」放行"
              "（fail-open，Δ 可能不可信）：%s: %s" % (type(e).__name__, e),
              file=sys.stderr)
    return out
def write_report(out_path, card, rec, plan=None, floor=None, cmdline=""):
    """按 opbench 题面的六问，用**实测数据**填一份 report.md 骨架。

    为什么要引擎来写：题面要报告，`next` 驱动实验 —— 形状不同，agent 就会
    判定"跑实验答不了题"而去做调研（实测 mla 会话 24 条 Bash 里 0 条执行 run）。
    把报告和实测一起产出，走引擎才不比直接干活贵。

    **文本在 `instrument/prompts/report.md`**（本条注释以上）：这里只负责把
    记录里的数字格式化成模板占位符的值，以及把逐条数据拼成 block。
    """
    d = rec or {}
    nxt = (plan or {}).get("action")
    frags = _report_fragments()
    # 口径可不可 claim 必须走 `measure_mode.claimable()`（唯一真源）。
    # 原实现是**字符串全等** `== "event_isolated"`，而 ab.py 写的是
    # `"event_isolated, per-iter sync"` ⇒ 永远判「不可 claim」，
    # 哪怕数字本身完全可 claim（实测 op-flash-mla 的 report.md）。
    try:
        import sys as _sys_r
        _sys_r.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
        from tools import measure_mode as _mm_r
        _claimable = _mm_r.claimable(str(d.get("measure_mode") or ""))
    except Exception:                                  # noqa: BLE001
        _claimable = str(d.get("measure_mode") or "") == "event_isolated"
    claim_note = _report_fill(
        frags["wr_claimable"] if _claimable else frags["wr_unclaimable"])
    sig_note = _report_fill(
        frags["wr_significant"] if d.get("significant")
        else frags["wr_insignificant"])
    # ★ 2026-12-04 attempt-23：**§4 必须永远渲染**。
    # 原来 floor 为空时 floor_section="" → 整个 `## 4` 标题消失 →
    # 节号跳成 1,2,5,6,3,7,8,9（实测）。
    floor_section = "## 4. 有效流量与达成率\n\n（本轮未采集地板：没跑 judge/atlas 分母，或 floor.ok=False）\n"
    if floor is not None and getattr(floor, "ok", False):
        floor_section = _report_fill(
            frags["wr_floor"],
            floor_us="%.1f" % (getattr(floor, "t_floor_us", 0) or 0),
            floor_source=getattr(floor, "source", "?"),
            actual_us="%.1f" % (getattr(floor, "t_actual_us", 0) or 0),
            eff_pct="%.1f" % ((getattr(floor, "efficiency", 0) or 0) * 100),
            gate=getattr(floor, "gate", "?"),
            basis=(getattr(floor, "basis", "") or "（见 atlas 卡）"))
    acc = d.get("acc") or {}
    if acc:
        lines = []
        for qs, row in acc.items():
            lines.append(_report_fill(
                frags["wr_acc_item"], qscale=qs,
                max_abs="%.3e" % row.get("max_abs", 0),
                max_ulp="%.2f" % row.get("max_ulp", 0),
                cosine="%.7f" % row.get("cosine", 0),
                nonfinite=row.get("nonfinite", 0)))
        acc_block = "\n".join(lines) + "\n" + _report_fill(
            frags["wr_acc_footer"], tolerance=d.get("tolerance"),
            acc_ok=d.get("acc_ok"))
    else:
        acc_block = _report_fill(frags["wr_acc_missing"])
    next_section = ""
    if nxt:
        next_section = _report_fill(
            frags["wr_next"], next_action=nxt,
            next_why=(plan or {}).get("reason", ""),
            next_cmd=(plan or {}).get("cmd", ""))
    # ══ 2026-12-03 B 方案：evidence 段 + 逐档表 ══
    # 证据门从 Write/Edit 挪到这里：report 由引擎写，agent 没有 Write 事件，
    # 原来的 hook 永远不触发。现在引擎自己在生成时报「本轮调过什么工具」。
    _mcp = _mcp_calls_this_round()
    # ★ WB（2026-12-03）：MCP 工具执行时已把输出落盘到 <attempt>/results/tool_evidence.jsonl。
    # 优先用它填「依据」段 —— 否则 agent 没有 Write 事件，占位语会被判「未填」，
    # 每轮必然 invalid:no_evidence 且不可补救。
    _ev_real = ""
    try:
        _te = _engine("tool_evidence")
        if _te is not None:
            _ev_real = _te.format_evidence(Path.cwd())
    except Exception:                       # noqa: BLE001
        _ev_real = ""
    if _ev_real:
        _ev = _ev_real
    elif _mcp:
        _hits = [n for n in _mcp if n in _TOOL_EVIDENCE_NAMES]
        if _hits:
            _ev = ("（本轮已调用：%s —— 把关键数字贴在这里，如 kernel 名 + 占比%%）"
                   % ", ".join(sorted(_hits)))
        else:
            _ev = ("（本轮已调用 MCP：%s，但都不是分析类；"
                   "如无分析数据，写「未调用工具」）" % ", ".join(sorted(_mcp)))
    else:
        _ev = "未调用工具"
    # ★ 2026-12-03 接 tool_evidence（业主补的通道）：
    # 占位语会被 _evidence_filled 判成「没填」→ 有 mcp 调用就必然 invalid 且不可补救。
    # 所以这里用 MCP server 落盘的 `results/tool_evidence.jsonl` 填真数字。
    try:
        import importlib.util as _ilu
        _te_p = Path(__file__).resolve().parent / "tool_evidence.py"
        if _te_p.is_file():
            _spec = _ilu.spec_from_file_location("_te_for_report", str(_te_p))
            _te = _ilu.module_from_spec(_spec)
            sys.modules["_te_for_report"] = _te
            _spec.loader.exec_module(_te)
            _ev_real = _te.format_evidence(Path.cwd())
            if _ev_real:
                _ev = _ev_real
    except Exception as e:                            # noqa: BLE001
        print("[warn] write_report: tool_evidence 证据段填充失败，报告将退回占位语："
              "%s: %s" % (type(e).__name__, e), file=sys.stderr)
    _shape_sec = _shape_section(rec, card)

    text = _report_fill(
        frags["wr_main"],
        card_name=card.name,
        evidence=_ev,
        shape_section=_shape_sec,
        tag=d.get("tag"),
        measure_mode=d.get("measure_mode"),
        claim_note=claim_note,
        base_ms="%.4f" % (d.get("base_ms") or 0),
        base_mad="%.4f" % (d.get("base_mad") or 0),
        cand_ms="%.4f" % (d.get("cand_ms") or 0),
        mad="%.4f" % (d.get("mad") or 0),
        # 纪律 3：base_source=ledger 表示用了账本旧分母 —— Δ 只作参考，
        # **不许写进报告结论**（报告是交付物，跨窗口的 Δ 会被读成收益）。
        delta=("%+.2f%%" % (d.get("delta_pct") or 0)
               if str(d.get("base_source") or "retested") == "retested"
               else "不写（base_source=ledger：账本旧分母，Δ 不进报告结论）"),
        sig_note=sig_note,
        floor_section=floor_section,
        acc_block=acc_block,
        decision=d.get("decision"),
        why=d.get("reason"),
        cmdline=(cmdline or _agent_cmd(
            "Plugins/ops/engine/loop.py",
            "-C %s run %s" % (card, d.get("tag")))),
        next_section=next_section)
    p = Path(out_path)
    if not p.is_absolute():
        p = Path.cwd() / p
    p.parent.mkdir(parents=True, exist_ok=True)
    # ★ 2026-12-04 attempt-22：**合并 agent 已有的依据段**，不许出现两段。
    #
    # 实测：agent 在 report 末尾自己写了一段「## 7. 依据（工具输出）」（内容更好：
    # 带解读 + 改动说明），引擎又在 §5 后写了一段 → 报告里两个同名段。
    # 这里读旧文件，把 agent 段里**引擎段没有的行**并进来，再覆盖写。
    try:
        if p.is_file():
            _old = p.read_text(encoding="utf-8", errors="replace")
            _m = re.search(r"##\s*依据（工具输出）\s*\n(.*?)(?=\n##\s|\Z)", _old, re.S)
            if _m:
                _agent_seg = _m.group(1).strip()
                _eng_m = re.search(r"##\s*依据（工具输出）\s*\n(.*?)(?=\n##\s|\Z)", text, re.S)
                _eng_seg = _eng_m.group(1).strip() if _eng_m else ""
                # 只并入引擎段里没有的行（避免重复）
                _novel = [ln for ln in _agent_seg.splitlines()
                          if ln.strip() and ln.strip() not in _eng_seg]
                if _novel:
                    text = text.replace(
                        _eng_seg,
                        _eng_seg + "\n\n**agent 补充**：\n" + "\n".join(_novel), 1)
                    print("[report] 已并入 agent 手写的依据段（%d 行）" % len(_novel))
    except OSError:
        pass
    p.write_text(text, encoding="utf-8")
    return p


# ══════════════════════════════════════════════════════════════════════
# 基线晋升（原 loop_promote.py）
# ══════════════════════════════════════════════════════════════════════

_POLICY = _sibling("purpose_policy")   # P4-B：purpose 豁免的唯一判据源
BASELINE_HISTORY = "baseline_history.yaml"
def _read_history(card):
    """读 baseline_history.yaml（只追加，不改历史）。没有就返回 []。"""
    p = Path(card) / BASELINE_HISTORY
    if not p.is_file():
        return []
    try:
        import yaml as _y
        d = _y.safe_load(p.read_text(encoding="utf-8")) or []
        return d if isinstance(d, list) else []
    except Exception:                                   # noqa: BLE001
        return []
def current_base(card):
    """卡片声明的当前基线（candidates.yaml defaults.base）。"""
    try:
        return (load_candidates(card).get("defaults") or {}).get("base")
    except Exception:                                   # noqa: BLE001
        return None
def check_baseline_integrity(card):
    """基线变了必须有晋升记录，否则判 tampered（DISPATCH-24 §4）。

    首次（还没有 baseline_history.yaml）允许自由设置 —— 那是初始化。
    """
    cur = current_base(card)
    hist = _read_history(card)
    if not hist:
        return True, ""
    last = ((hist[-1] or {}).get("to") or {}).get("variant")
    if cur != last:
        return False, ("invalid:tampered_baseline —— 基线被手改成 %r，"
                       "但最后一次晋升记录是 %r" % (cur, last))
    return True, ""
def _latest_record_for(card, tag):
    """runs/loop/*.jsonl 里该 tag 的最后一条记录。

    ★ 2026-12-05：**候选 id 与变体名都认**。记录里的 `tag` 存的是变体名
    （run 侧 `_cid_of` 映射后写的），而 promote/verify/ablate 的参数是候选 id。
    只按 id 查 ⇒ 这些命令对「id ≠ variant」的卡永远判「没有记录」
    （实测 flash-mla maxn32 → hip-glm-maxn32：账本 7 条、promote 说 0 条）。
    """
    want = {str(tag)}
    try:
        _c = next((c for c in (load_candidates(card).get("candidates") or [])
                   if isinstance(c, dict) and str(c.get("id")) == str(tag)), None)
        if _c and _c.get("variant"):
            want.add(str(_c["variant"]))
    except Exception:                                  # noqa: BLE001
        pass
    # 只要**测量记录**：verify/adopt 成功会写一条同 tag 的 VERIFY 记录
    # （无 cand_ms），它排在测量记录之后，会把「最新」抢走并从而是
    # claim=FAIL(caliber_incomplete,...) —— 晋升/归因全被这条空记录堵死。
    best = None
    for r in read_records(card):
        if str(r.get("tag")) in want and r.get("cand_ms") is not None:
            best = r
    return best
def _five_tuple_of(card, rec):
    """五元组：记录里有就用记录的，否则回落到卡内 results/bench_std.json。"""
    keys = ("caliber", "code", "env", "window", "denominator")
    have = {k: (rec or {}).get(k) for k in keys}
    # 只看「块在不在」不够：旧记录的 caliber 是 dict 但没有 sha256，
    # code 可能是 {impl_sha256: None}。按**关键字段**判缺，缺了才回落 bench_std。
    _need = {"caliber": "sha256", "code": "impl_sha256", "env": "sclk_mhz",
             "window": "contention", "denominator": "variant"}
    miss = [k for k in keys
            if not isinstance(have.get(k), dict) or have[k].get(_need[k]) in (None, "")]
    for k in miss:
        have[k] = have.get(k) if isinstance(have.get(k), dict) else {}
    if miss:
        # ★ 死锁3 修复（2026-12-03）：**多根查找**
        # 原实现只读 `<卡>/results/bench_std.json`，但 `deliver`/`ab_test` 的 cmd
        # 把交付物写到 **cwd**/results（真臂布局 = attempt 根）→ promote 恒 rc=1
        # 「缺五元组」→ 死循环（实测连跑 4 轮 task_type 不变）。
        for _p in _bench_std_roots(card):
            try:
                bs = json.loads(_p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            for k in list(miss):
                if bs.get(k):
                    have[k] = bs[k]
                    miss.remove(k)
            if not miss:
                break
    return have, miss
def _bench_std_roots(card):
    """`bench_std.json` 的可能位置，**按真臂优先级**排。

    ★ 2026-12-03 死锁3：真臂里交付物写在 **cwd**（attempt 根）/results，
    不在卡内。原实现只找卡内 → promote 永远读不到五元组。

    顺序（先命中先用）：
      ① cwd/results           ← 真臂交付物实际位置（**优先**）
      ② 卡内 results/
      ③ 卡祖先（某些布局）
    """
    out = []
    try:
        cwd = Path.cwd().resolve()
        card_p = Path(card).resolve()
        repo = Path(__file__).resolve().parents[3]
        # ① cwd —— **不再排除仓库根**。
        #
        # 原来写的是 `if cwd not in (card_p, repo)`，本意是「仓库根不是交付物位置」。
        # 但 `next` 给的命令就是 `--bench-std results/bench_std.json`，而 agent
        # 几乎总在仓库根执行 → 文件真落在 `<repo>/results/bench_std.json`，
        # 而这里刚好把它排除掉 ⇒ `_five_tuple_of` 永远读不到 ⇒ 记录缺五元组
        # ⇒ `is_first_champion()` 判 False ⇒ **冠军链不可达**（实测 op-silu-mul）。
        #
        # 保留排除的只有卡目录本身（`--bench-std` 写进卡内时由 ② 覆盖）。
        if cwd != card_p:
            out.append(cwd / "results" / "bench_std.json")
        if repo != cwd and repo != card_p:
            out.append(repo / "results" / "bench_std.json")
    except (OSError, ValueError):
        pass
    # ② 卡内
    out.append(Path(card) / "results" / "bench_std.json")
    # ③ 卡父目录（极少数布局）
    try:
        out.append(Path(card).parent / "results" / "bench_std.json")
    except (OSError, ValueError):
        pass
    return out
def can_promote(card, tag):
    """四道验证（DISPATCH-24 §2）。返回 (ok, why, info)。"""
    rec = _latest_record_for(card, tag)
    if not rec:
        return False, "没有 %s 的记录" % tag, {}
    # ★ 2026-12-05：**已经是 knowledge 当前最强 ⇒ 晋升已完成，不再要求「再赢一次自己」**。
    #
    # 死锁：`sediment` 把冠军写进 knowledge 后，`run` 的 base 取 knowledge 最强
    # ⇒ base_variant 与候选同名 ⇒ 两条记录是同一实现的两次测量 ⇒ 差异必然在
    # 噪声内 ⇒ claim=FAIL(not_significant) ⇒ promote 永远过不了，而 `next`
    # 却一直推 promote（实测 op-flash-mla 的 hip-glm-maxn32）。
    #
    # 判据只看「它是不是已经是最强」这一事实，不放松任何别的门 ——
    # 下方 ②五元组 / ②'端到端 / ④可定位 仍然逐条要走（这里只跳过「必须更快」
    # 与「必须显著」，因为对「自己 vs 自己」这两条没有意义）。
    _kb = None
    try:
        _best = (_read_best_known(card) or {}).get("best") or {}
        for _sh, _e in _best.items():
            _ms = (_e or {}).get("ms")
            if not isinstance(_ms, (int, float)):
                continue
            if _kb is None or float(_ms) < float(_kb["ms"]):
                _kb = {"variant": (_e or {}).get("variant"), "ms": float(_ms),
                       "shape": _sh}
    except Exception:                                  # noqa: BLE001
        _kb = None
    if _kb and str(_kb.get("variant") or "") == str(tag):
        _same = True
    else:
        _same = False
    if _same:
        # 仍要过完整性门（五元组、端到端、impl 可定位），只是不比快慢
        five, miss = _five_tuple_of(card, rec)
        if miss:
            return False, "缺五元组 %s，不可信" % ",".join(miss), {}
        _dm0 = _engine("decisions")
        if _dm0 is not None and _dm0.is_pending_e2e(rec.get("decision")):
            return False, ("记录判定 %s（数对了但端到端未测）—— 先跑 e2e "
                           % rec.get("decision")), {}
        _okd, _whyd = _impl_locatable(card, rec.get("impl"))
        if not _okd:
            return False, "impl 不可定位（%s）—— 这条记录不能作晋升依据" % _whyd, {}
        return True, ("%s 已是 knowledge 当前最强（%.4f ms）—— 晋升已生效，"
                      "无需再以自己为 base 赢一次" % (tag, float(_kb.get("ms") or 0))), {
            "from": _kb.get("variant"), "from_ms": _kb.get("ms"),
            "to": tag, "to_ms": rec.get("cand_ms"), "delta_pct": 0.0}
    # ① claim 必须 PASS：记录里没写 claim 就用引擎自己的 claim_gate 现算
    claim = rec.get("claim")
    if claim is None:
        _ok, _why = claim_gate(rec)
        claim = "PASS" if _ok else "FAIL(%s)" % ",".join(_why)
    if claim != "PASS":
        return False, "%s 的 claim=%s，不是 PASS" % (tag, claim), {}
    # ② 五元组完整
    five, miss = _five_tuple_of(card, rec)
    if miss:
        return False, "缺五元组 %s，不可信" % ",".join(miss), {}
    # ②' 端到端必须转正（交接文档 A1，2026-12-04）
    #
    # 为什么：`ACCEPTED_NUMERICS_PENDING_E2E` 的语义是「数对了、端到端还没测」。
    # 实测漏洞：冠军是这个判定 + claim PASS 时 `plan_next` 直接推 promote，
    # 而 promote 会把一个**端到端没测**的实现写成新基线 —— 与「未转换不许进
    # promote」的纪律相反。这里堵在 promote 这一道，与 nextstep 的 A1 分支
    # 双保险（那边给 e2e 命令，这边拒绝越级）。
    _dm = _engine("decisions")
    if _dm is not None and _dm.is_pending_e2e(rec.get("decision")):
        return False, ("记录判定 %s（数对了但端到端未测）—— 先跑 e2e 验证并"
                       "转正为 ACCEPTED / REJECTED_ACCURACY，再晋升"
                       % rec.get("decision")), {}
    # ③ 必须比当前基线快（3×MAD）
    old_ms = rec.get("base_ms")
    new_ms = rec.get("cand_ms")
    if not isinstance(old_ms, (int, float)) or not isinstance(new_ms, (int, float)):
        return False, "记录里没有 base_ms/cand_ms，无法比较", {}
    mad = max(float(rec.get("mad") or rec.get("base_mad") or 0.0), 1e-6)
    if new_ms > old_ms - 3 * mad:
        return False, "新基线更慢（%.4f → %.4f ms），这是降级" % (old_ms, new_ms), {}
    # ④' 只赢题目基线的记录不许晋升（漏洞1：base≠当前最强时判定已降级，
    #     这里再兜一层 —— 否则手工 promote 能把弱参照写回基线）。
    if rec.get("base_is_best") is False:
        return False, ("记录判定 %s（base=%s 不是该 shape 的当前最强），不许晋升："
                       "先换当前最强作 base 重测"
                       % (rec.get("decision"), rec.get("base_variant"))), {}
    # ④ 记录必须指得出**卡内真实实现**（交接文档 A2 第 4 条硬门，2026-12-04）
    #
    # 为什么加：`impl` 原来被写死成 `<卡>/bench/ab.py:_measure`（计时循环），
    # 全仓 293/293 条都是。于是 impl-b/c/d 在「实现指向无效」的情况下仍被晋升，
    # 污染基线后被追回退到 impl-a（交接文档 §4 问题 2）。
    # 判据见 `_impl_locatable`：不能是 bench/、必须落在卡内、必须是真实现文件。
    _ok_impl, _why_impl = _impl_locatable(card, rec.get("impl"))
    if not _ok_impl:
        return False, ("impl 不可定位（%s）—— 晋升后无法复核「到底跑的哪个实现」，"
                       "拒绝写入基线" % _why_impl), {}
    # ④ 不能是同一份代码（防自己跟自己比）
    hist = _read_history(card)
    new_sha = (five.get("code") or {}).get("impl_sha256")
    if hist:
        prev_sha = ((hist[-1] or {}).get("evidence") or {}).get("impl_sha256")
        if new_sha and prev_sha and new_sha == prev_sha:
            return False, "新基线与旧 base 是同一份代码（md5 %s）" % new_sha[:12], {}
    info = {"from": current_base(card), "from_ms": old_ms,
            "to": tag, "to_ms": new_ms, "delta_pct": (new_ms / old_ms - 1.0) * 100.0,
            "five": five, "record": rec}
    return True, "可晋升 %.4f → %.4f ms（-%.1f%%）" % (
        old_ms, new_ms, (1 - new_ms / old_ms) * 100), info
def _write_variant_promotion(card, tag, info, ts):
    """variants.yaml：给新 base 补 role: competitor + promoted_* 审计字段。"""
    import re as _re
    p = Path(card) / "variants.yaml"
    if not p.is_file():
        return False
    v = p.read_text(encoding="utf-8")
    ts = ts or time.strftime("%Y-%m-%dT%H:%M:%S")
    if _re.search(r"(?m)^- name: %s$" % _re.escape(tag), v):
        i = v.index("- name: %s" % tag)
        j = v.find("\n- name:", i)
        blk = v[i:j if j != -1 else len(v)]
        if "role: competitor" not in blk:
            blk = blk.rstrip("\n") + "\n  role: competitor\n"
        blk = blk.rstrip("\n") + (
            "\n  promoted_at: \"%s\"\n  promoted_from: %s\n"
            % (ts, info.get("from")))
        v = v[:i] + blk + (v[j:] if j != -1 else "")
    else:
        v = v.rstrip("\n") + (
            "\n\n- name: %s\n  role: competitor\n  status: usable\n"
            "  source: \"基线晋升：claim PASS 且比旧基线快\"\n"
            "  mutates_inputs: false\n  promoted_at: \"%s\"\n"
            "  promoted_from: %s\n" % (tag, ts, info.get("from")))
    p.write_text(v, encoding="utf-8")
    return True
def _append_history(card, info, ts):
    """baseline_history.yaml：**缺文件先拷模板**（模板带字段说明），再追加一行。

    为什么先拷模板：这份文件的头部注释就是它的使用说明（字段含义、
    为什么每张卡都要有、防偷换规则）。用 yaml.dump 重写整份会把注释全丢掉，
    下一个人就只剩一堆看不懂的键。
    """
    import yaml as _y
    p = Path(card) / BASELINE_HISTORY
    if not p.is_file():
        tpl = Path(__file__).resolve().parent / "templates" / "baseline_history.yaml"
        p.write_text(tpl.read_text(encoding="utf-8") if tpl.is_file()
                     else "# 基线晋升历史（只追加）\n", encoding="utf-8")
    hist = _read_history(card)
    rec = info.get("record") or {}
    five = info.get("five") or {}
    hist.append({
        "ts": ts,
        "card": Path(card).name,
        "from": {"variant": info.get("from"), "ms": info.get("from_ms")},
        "to": {"variant": info.get("to"), "ms": info.get("to_ms")},
        "delta_pct": round(info.get("delta_pct") or 0.0, 1),
        "evidence": {
            "record": "%s#%s" % (rec.get("_file") or "runs/loop", rec.get("ts")),
            "claim": "PASS",
            "caliber_sha256": (five.get("caliber") or {}).get("sha256"),
            "impl_sha256": (five.get("code") or {}).get("impl_sha256"),
        },
        "promoted_by": "agent",
        "reason": "claim PASS 且比旧基线快",
    })
    # 追加而不是重写：保留模板头部注释与既有条目的原始排布
    with p.open("a", encoding="utf-8") as f:
        f.write(_y.safe_dump([hist[-1]], allow_unicode=True, sort_keys=False))
    # ---- 跨卡索引：面对**新题**时可查「同族/同形状上谁赢过」 ----
    # 只追加；一行一次晋升。仓库级路径（可提交、可被 op_bootstrap / next 查询）。
    try:
        idx = REPO_ROOT / "data" / "ops" / "baseline_history.jsonl"
        idx.parent.mkdir(parents=True, exist_ok=True)
        fam = None
        try:
            import yaml as _y2
            _c = _y2.safe_load((Path(card) / "contract.yaml").read_text(encoding="utf-8")) or {}
            fam = _c.get("family") or (_c.get("op") or "").split("-")[0] or None
        except Exception:                               # noqa: BLE001
            fam = None
        row = dict(hist[-1])
        row["family"] = fam
        with idx.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception as e:                              # noqa: BLE001
        print(_c("跨卡索引写入失败（不影响晋升）：%s" % e, WARN))
def cmd_promote(a):
    """`loop.py promote`：把更快、可 claim 的实现变成新基线（DISPATCH-24）。

    ★ P4-B（2026-12-06）：`purpose=ablation/calibration` 豁免件**硬拒晋升**。
    晋升 = 写 best/冠军链，而豁免用途只允许语言/层级门放行、不参与主张面。
    这里先按候选查一次（记录可能在旧账本里没有 purpose 字段，不能只靠记录）。
    """
    card = a.card
    tag = a.tag
    if _POLICY is not None:
        try:
            _cand = _POLICY.candidate_by_tag(load_candidates(card), tag)
        except Exception:                                # noqa: BLE001
            _cand = None
        if _cand is not None and _POLICY.is_exempt_purpose(_cand):
            _why = _POLICY.claim_block_reason(_cand)
            _out = {"ok": False, "action": "promote",
                    "from": {"variant": None, "ms": None},
                    "to": {"variant": tag, "ms": None},
                    "delta_pct": None, "wrote": [], "reason": _why,
                    "purpose": _POLICY.purpose_of(_cand)}
            if getattr(a, "json_out", False):
                _json_line(json.dumps(_out, ensure_ascii=False))
            else:
                print("✗ 不晋升：%s" % _why, flush=True)
            return 1
    ok, why, info = can_promote(card, tag)
    out = {"ok": bool(ok), "action": "promote",
           "from": {"variant": info.get("from"), "ms": info.get("from_ms")},
           "to": {"variant": info.get("to"), "ms": info.get("to_ms")},
           "delta_pct": round(info.get("delta_pct") or 0.0, 1) if info else None,
           "wrote": [], "reason": why}
    if not ok:
        if getattr(a, "json_out", False):
            _json_line(json.dumps(out, ensure_ascii=False))
        else:
            print("✗ 不晋升：%s" % why)
        return 1
    if getattr(a, "dry_run", False):
        if getattr(a, "json_out", False):
            _json_line(json.dumps(out, ensure_ascii=False))
        else:
            print("（dry-run）%s" % why)
        return 0
    ts = time.strftime("%Y-%m-%dT%H:%M:%S")
    wrote = []
    if _write_variant_promotion(card, tag, info, ts):
        wrote.append("variants.yaml")
    cands = Path(card) / "candidates.yaml"
    if cands.is_file():
        import re as _re
        s = cands.read_text(encoding="utf-8")
        s2 = _re.sub(r"(?m)^  base: .*$", "  base: %s" % tag, s, count=1)
        s2 = _re.sub(r"(?m)(- '--base'\n\s*- )'[^']*'", r"\1'%s'" % tag, s2, count=1)
        if s2 != s:
            cands.write_text(s2, encoding="utf-8")
            wrote.append("candidates.yaml")
    _append_history(card, info, ts)
    wrote.append(BASELINE_HISTORY)
    # 运行态同步（下一轮 run 直接读它）
    pp = db_dir(card) / "base.json"
    pp.parent.mkdir(parents=True, exist_ok=True)
    pp.write_text(json.dumps({"base": tag, "ms": info.get("to_ms"), "source_tag": tag,
                              "promoted_at": ts, "prev": info.get("from")},
                             ensure_ascii=False), encoding="utf-8")
    out["wrote"] = wrote
    if getattr(a, "json_out", False):
        _json_line(json.dumps(out, ensure_ascii=False))
    else:
        print("基线晋升：%s → %s（%s）" % (info.get("from"), tag, why))
        print("已写：%s" % ", ".join(wrote))
    return 0
def _selfdev_precheck(card, cands, tags, forced=()):
    """自研层纪律前置校验（吸收纪律 1/2/4 + §10.5 四字段 + 已知硬结论）。

    判据全在 engine/selfdev.py（单一实现）。这里只做两件 **loop.py 才能做**的事：
      1. cost_account 判 neutral/net_negative 的候选 → **直接写进 refuted 段**，
         依据（basis）一起落账，然后拒绝跑 —— **不消耗实验轮次**
         （opt 否掉「combine 融 gemm2」用的就是这条：一次实验都没浪费）。
      2. 把 forge 生成变体派生出的纪律字段打进日志（_auto=true，事后可审计）。

    返回 (problems, derived, refuted_any)。
    """
    sd = _engine("selfdev")
    if sd is None:
        return [], {}, False
    pre = sd.precheck_run(card, cands, list(tags), forced=forced)
    refuted_any = False
    if pre.get("refutations"):
        p = card / "candidates.yaml"
        if p.is_file():
            text = p.read_text()
            for r in pre["refutations"]:
                text = _to_refuted(
                    text, r["tag"],
                    "cost_account 判 %s，不消耗实验轮次：%s"
                    % (r["verdict"], r["reason"]),
                    "cost_account", r.get("direction"))
            _write_candidates(p, text)
            for r in pre["refutations"]:
                append_record(card, {
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "card": card.name,
                    "tag": r["tag"], "direction": r.get("direction"),
                    "decision": "REFUTED_COST_ACCOUNT",
                    "cost_account": r.get("cost_account"), "reason": r["reason"],
                })
                print(_c("已判 refuted（未跑实验）：%s —— cost_account=%s；依据：%s"
                         % (r["tag"], r["verdict"], r["reason"]), WARN))
            refuted_any = True
    for tag, ks in (pre.get("derived") or {}).items():
        print("note：%s 是 forge 生成的同方法超参变体，派生纪律字段 %s"
              "（_auto=true / verdict=unknown / 不进 knowledge）"
              % (tag, ", ".join(ks)), flush=True)
    return pre.get("problems") or [], pre.get("derived") or {}, refuted_any


# ══════════════════════════════════════════════════════════════════════
# 视图 / 只读子命令（原 loop_views.py）
# ══════════════════════════════════════════════════════════════════════

try:                                             # pragma: no cover - 环境分支
    from plan import blocked as _BLOCKED        # noqa: E402
except Exception:                                # noqa: BLE001
    _BLOCKED = None
_REFS = Path(__file__).resolve().parents[1] / "skills" / "auto-iteration" / "references"
SURFACES_PATH = _REFS / "surfaces.yaml"
SCENARIOS_PATH = _REFS / "scenarios.yaml"
def load_surfaces():
    """读攻击面表。缺文件返回空表（不报错——老卡片环境可能没有）。"""
    d = _CARD.read_yaml(SURFACES_PATH, [])
    return [s for s in d if isinstance(s, dict) and s.get("id")]
def load_scenarios():
    """读场景映射。缺文件返回空列表（老环境兼容）。"""
    d = _CARD.read_yaml(SCENARIOS_PATH, {})
    return [s for s in (d.get("scenarios") or []) if isinstance(s, dict) and s.get("id")]
def _surface_json_rows(rows, table):
    """把 enumerate 的人读行翻成机器读的攻击面列表。

    字段**只取 cmd_enumerate 实际算出来的东西**（id/class/cost/law/statement/
    state/note + 方向预算的 refutes），不额外发明数据。
    """
    out = []
    for state, sid, cls, cost, law, stmt, note in rows:
        info = table.get(sid) or {}
        out.append({
            "id": sid,
            "statement": stmt,
            "class": cls,
            "cost": cost,
            "law": law,
            "status": state,
            "sealed": state == "SEALED",
            "dead_end": state == "DEAD_END",
            "refutes": int(info.get("refutes") or 0),
            "note": note,
        })
    return out
def _scenarios_json(table):
    """scenarios.yaml 的机读形态。`priority` = 场景内给定的优先序（第几条先试）。"""
    out = []
    for s in load_scenarios():
        surfaces = []
        for i, item in enumerate(s.get("surfaces") or [], 1):
            sid = item.get("id")
            info = table.get(sid) or {}
            sealed = bool(info.get("exhausted"))
            surfaces.append({
                "id": sid,
                "priority": i,
                "status": "SEALED" if sealed else "OPEN",
                "sealed": sealed,
                "refutes": int(info.get("refutes") or 0),
                "reason": item.get("reason"),
                "check": item.get("check"),
            })
        entry = {"id": s.get("id"), "statement": s.get("statement"),
                 "detect": s.get("detect"), "bound": s.get("bound"),
                 "surfaces": surfaces}
        if s.get("engine_ref"):
            entry["engine_ref"] = s["engine_ref"]
        if s.get("dead_ends"):
            entry["dead_ends"] = list(s["dead_ends"])
        out.append(entry)
    return out
def cmd_enumerate(a):
    """列出可用攻击面，并标出「已被方向预算封掉」的那些。

    这是给人和 agent 看的候选菜单：direction 只能从这张表里挑，
    不再允许凭空发明。已封的方向直接标出来，避免白跑。

    --new 只打印可以填进 candidates.yaml 的 YAML 片段。
    --scenario <id> 按场景给**优先序**（这是「该先试哪几条」的答案）。
    --list-scenarios 列出所有场景。
    --json 末行输出 `{card, surfaces:[...], scenarios:[...]}`（出题/编排侧取数用）。
    """
    if getattr(a, "list_scenarios", False):
        scs = load_scenarios()
        if not scs:
            if _want_json(a):
                _json_line(_json_dumps({"ok": False, "reason": "没有 scenarios.yaml"},
                                      ensure_ascii=False))
            else:
                print("没有 scenarios.yaml")
            return 2
        for s in scs:
            print("%-22s %s" % (s["id"], s.get("statement", "")))
        if _want_json(a):
            _json_line(_json_dumps({
                "card": a.card.name,
                "scenarios": [{"id": s.get("id"), "statement": s.get("statement"),
                               "detect": s.get("detect"), "bound": s.get("bound")}
                              for s in scs],
            }, ensure_ascii=False))
        return 0

    if getattr(a, "scenario", None):
        return _enumerate_by_scenario(a)

    surfaces = load_surfaces()
    if not surfaces:
        print(_c("找不到 %s" % SURFACES_PATH, WARN), file=sys.stderr)
        if _want_json(a):
            _json_line(_json_dumps({"ok": False,
                                   "reason": "找不到 %s" % SURFACES_PATH},
                                  ensure_ascii=False))
        return 2

    cands = load_candidates(a.card)
    table = direction_table(cands)
    pending_dirs = {str(c.get("direction")) for c in (cands.get("candidates") or [])
                    if isinstance(c, dict) and str(c.get("status") or "pending") == "pending"}

    rows = []
    for s in surfaces:
        sid = str(s["id"])
        # ---- P0-4：dead_end 不进候选推荐
        # surfaces.yaml 里 `verdict: dead_end` 的两条（slc-policy / prefetch-depth-isa）
        # 是**已实测证伪的死路**。bound-to-class.yaml 的注释写着
        # 「留在映射里是为了查得到、别重试，不是推荐去试」，但代码不读 verdict，
        # 于是它们照样出现在候选菜单里。
        if str(s.get("verdict") or "") == "dead_end":
            rows.append(("DEAD_END", sid, str(s.get("class") or ""),
                         str(s.get("cost") or ""), str(s.get("law") or ""),
                         str(s.get("statement") or ""),
                         "已实测证伪，只进 recall 不进推荐"))
            continue
        info = table.get(sid)
        if info and info["exhausted"]:
            state, note = "SEALED", "已证伪 %d 次，回 L1 重定约束" % info["refutes"]
        elif sid in pending_dirs:
            state, note = "QUEUED", "已有 pending 候选挂在这个方向"
        elif info and info["refutes"]:
            state, note = "OPEN*", "已证伪 %d 次（再 1 次封方向）" % info["refutes"]
        else:
            state, note = "OPEN", ""
        rows.append((state, sid, s.get("class", ""), s.get("cost", ""),
                     s.get("law", ""), s.get("statement", ""), note))

    if a.new:
        snippets = []
        for state, sid, cls, cost, law, stmt, _ in rows:
            if state.startswith("OPEN"):
                print("- id: %s" % sid)
                print("  direction: %s" % sid)
                print("  status: pending")
                print("  # %s（%s/%s  %s）" % (stmt, cls, cost, law))
                snippets.append({"id": sid, "direction": sid, "status": "pending"})
        if _want_json(a):
            _json_line(_json_dumps({"card": a.card.name, "new": snippets},
                                  ensure_ascii=False))
        return 0

    print("%-7s %-18s %-12s %-4s %-4s %s" %
          ("状态", "surface", "class", "cost", "law", "说明"))
    for state, sid, cls, cost, law, stmt, note in rows:
        color = {"OPEN": "", "OPEN*": WARN, "QUEUED": "", "SEALED": WARN}.get(state, "")
        line = "%-7s %-18s %-12s %-4s %-4s %s" % (state, sid, cls, cost, law, stmt)
        if note:
            line += "  ← " + note
        print(_c(line, color) if color else line)

    open_n = sum(1 for r in rows if r[0].startswith("OPEN"))
    print("\n可挑 %d 条 / 共 %d 条；已封 %d 条。"
          % (open_n, len(rows), sum(1 for r in rows if r[0] == "SEALED")))
    print("下一步：把选中的 id 填进 candidates.yaml 的 direction（可加 --new 直接出片段）")
    if _want_json(a):
        _json_line(_json_dumps({
            "card": a.card.name,
            "surfaces": _surface_json_rows(rows, table),
            "scenarios": _scenarios_json(table),
        }, ensure_ascii=False))
    return 0
def cmd_resume(a):
    """一句话回答「上下文丢了以后，下一个该跑谁」。

    这是「状态机 ≥ 上下文」的最小实现：所有判断都从落盘状态算出来，
    不依赖任何模型记忆。上下文清空、换人接手、隔天重开，跑这一条就够。

    输出四段：
      next     可以立刻跑的（方向 open、无 claim、未超预算）
      blocked  不该跑的（方向已封 / 被 claim 占着）
      held     跑过但不达主张门槛的（要补口径/轮数/精度，不是重跑）
      counts   总量

    --json 给机器读；默认给人读。
    """
    card = a.card
    cands = load_candidates(card)
    table = direction_table(cands)
    pending = [c for c in cands["candidates"] if isinstance(c, dict)
               and str(c.get("status") or "pending") == "pending"]

    # 每条 tag 的最新记录：用来判 held（最后跑过的那次是否达门槛）
    latest = {}
    for r in read_records(card):
        if r.get("tag") and "cand_ms" in r:
            latest[r["tag"]] = r

    claims = {}
    cdir = card / "runs" / "loop" / "claims"
    if cdir.is_dir():
        for p in cdir.glob("*.claim"):
            try:
                claims[p.stem] = json.loads(p.read_text())
            except (ValueError, OSError):
                claims[p.stem] = {"worker": "?", "pid": 0}

    nxt, blocked, held = [], [], []
    for c in pending:
        tag = str(c.get("id") or "?")
        d = str(c.get("direction") or "")
        rec = latest.get(tag)

        if rec is not None:
            ok, reasons = claim_gate(rec)
            if not ok:
                held.append({"tag": tag, "surface": d, "reasons": reasons})
                continue

        info = table.get(d)
        if info and info["exhausted"]:
            blocked.append({"tag": tag, "reason": "direction exhausted (%s %d/%d)"
                            % (d, info["refutes"], MAX_DIRECTION_REFUTES)})
            continue
        if tag in claims:
            blocked.append({"tag": tag, "reason": "claim held by %s"
                            % claims[tag].get("worker", "?")})
            continue

        surf = {s["id"]: s for s in load_surfaces()}.get(d, {})
        nxt.append({"tag": tag, "surface": d, "law": surf.get("law"),
                    # 方向不在 surfaces.yaml 里 = 本算子特有的方向，没挂定律。
                    # 不隐藏这一点：判死时就没法追溯到机制。
                    "in_table": bool(surf),
                    "priority": c.get("priority"), "status": "open"})

    nxt.sort(key=lambda x: (x.get("priority") is None, x.get("priority") or 0, x["tag"]))

    # 前置检查：run 需要卡内 A/B 适配器。缺了就别建议一条注定失败的命令——
    # 冷启动最伤人的体验就是「照着提示跑，立刻被拒」。
    defaults = cands.get("defaults") or {}
    bench_rel = defaults.get("bench", "bench/ab.py")
    bench_ok = (card / bench_rel).exists()
    if not bench_ok:
        blocked.append({"tag": "(全部)", "reason": "缺 A/B 适配器 %s —— 先补齐再跑"
                        % bench_rel})

    counts = {"pending": len(pending), "refuted": len(cands["refuted"]),
              "next": len(nxt), "blocked": len(blocked), "held": len(held)}

    if _want_json(a):
        _json_line(_json_dumps({"next": nxt, "blocked": blocked, "held": held,
                               "bench_ready": bench_ok,
                               "counts": counts}, ensure_ascii=False))
        return 0

    print("下一个该跑谁（全部从落盘状态算出，不依赖记忆）\n")
    if nxt:
        print("可跑 %d 条%s：" % (len(nxt), "" if bench_ok else "（但当前跑不了，见下）"))
        for x in nxt:
            law = x.get("law") or ("(算子特有方向，无定律)" if not x["in_table"] else "-")
            print("  %-22s direction=%-24s law=%s"
                  % (x["tag"], x["surface"] or "(未声明)", law))
        if bench_ok:
            print("\n  → python3 loop.py -C %s run %s" % (a.card.name, nxt[0]["tag"]))
        else:
            print("\n  ✗ 先补 %s 才能跑（当前卡片没有 A/B 适配器）" % bench_rel)
    else:
        print(_c("没有可跑的候选。", WARN))
        if not pending:
            print("  candidates.yaml 里没有 pending 候选 —— 用 enumerate --new 生成方向片段。")
        print("  → python3 loop.py -C %s enumerate --new" % a.card.name)

    real_blocked = [x for x in blocked if x["tag"] != "(全部)"]
    if real_blocked:
        print("\n不该跑 %d 条：" % len(real_blocked))
        for x in real_blocked:
            print("  %-22s %s" % (x["tag"], x["reason"]))
    if held:
        print("\n跑过但不够格 %d 条（补证据，不是重跑）：" % len(held))
        for x in held:
            print("  %-22s %s" % (x["tag"], ", ".join(x["reasons"])))
        print("  → python3 loop.py -C %s report --all 看逐条补齐方法" % a.card.name)

    print("\n合计：pending %(pending)d / 可跑 %(next)d / 阻塞 %(blocked)d / 待补 %(held)d"
          " / 已判死 %(refuted)d" % counts)
    return 0
def _enumerate_by_scenario(a):
    """按场景列出攻击面优先序——回答「这个场景该先试哪几条」。"""
    scs = {s["id"]: s for s in load_scenarios()}
    s = scs.get(a.scenario)
    if s is None:
        print(_c("未知场景 %r；可用：%s" % (a.scenario, sorted(scs)), WARN))
        if _want_json(a):
            _json_line(_json_dumps({"ok": False, "reason": "unknown scenario",
                                   "scenario": a.scenario,
                                   "available": sorted(scs)}, ensure_ascii=False))
        return 2

    cands = load_candidates(a.card)
    table = direction_table(cands)

    print("场景 %s —— %s" % (s["id"], s.get("statement", "")))
    print("判据   %s" % s.get("detect", ""))
    print("瓶颈   %s\n" % s.get("bound", ""))
    print("%-4s %-18s %-6s %s" % ("序", "surface", "状态", "为什么在这个场景优先"))
    for i, item in enumerate(s.get("surfaces") or [], 1):
        sid = item.get("id")
        info = table.get(sid)
        state = "SEALED" if (info and info["exhausted"]) else "OPEN"
        line = "%-4d %-18s %-6s %s" % (i, sid, state, item.get("reason", ""))
        print(_c(line, WARN) if state == "SEALED" else line)
        if state == "SEALED":
            print("     └ 已封（证伪 %d 次）——本场景跳过它" % info["refutes"])
    er = s.get("engine_ref")
    if er:
        # engine 层结论：pipeline 级决策，不是单算子结论。
        # 指向 op-atlas/cards/<card>.yaml，那里有完整 scope。
        print("\n适用本场景的 engine 层结论（layer: engine，非单算子）：")
        print("  卡       %s（op-atlas/cards/%s.yaml）" % (er.get("card"), er.get("card")))
        if er.get("applies_when"):
            print("  适用条件 %s" % er["applies_when"])
        print("  决策     %s" % er.get("decision", ""))
        if er.get("reason"):
            print("  理由     %s" % er["reason"])
        print("  注意     engine 级数字带 scope，不要当单算子结论引用")

    if s.get("dead_ends"):
        print("\n本场景的已知死路（先排掉，别试）：")
        for d in s["dead_ends"]:
            print("  ✗ %s" % d)
    print("\n下一步：把选中的 surface id 填进 candidates.yaml 的 direction")
    if _want_json(a):
        ordered = []
        for i, item in enumerate(s.get("surfaces") or [], 1):
            sid = item.get("id")
            info = table.get(sid) or {}
            sealed = bool(info.get("exhausted"))
            ordered.append({
                "id": sid,
                "priority": i,
                "status": "SEALED" if sealed else "OPEN",
                "sealed": sealed,
                "refutes": int(info.get("refutes") or 0),
                "reason": item.get("reason"),
                "check": item.get("check"),
            })
        out = {"card": a.card.name,
               "scenario": {"id": s.get("id"), "statement": s.get("statement"),
                            "detect": s.get("detect"), "bound": s.get("bound")},
               "surfaces": ordered}
        if s.get("engine_ref"):
            out["engine_ref"] = s["engine_ref"]
        if s.get("dead_ends"):
            out["dead_ends"] = list(s["dead_ends"])
        _json_line(_json_dumps(out, ensure_ascii=False))
    return 0
def round_stats(recs):
    """**轮次 ≠ 重跑次数**。

    一条 round = (card, shape, direction, tag) 的**首次出现**；
    同 key 之后的行是 rerun（重复测同一个东西，不产生新信息）。

    为什么必须分开：R0 的 5 条记录是同一个 tag 重跑 5 次，不是 5 轮实验。
    如果 DS 的 D4（≥3 轮）按 jsonl 行数算，重跑 3 次就"达标"了——
    那是刷分，不是迭代。所以 D4 只许数 round，且每轮 verdict 必须
    ∈ {adopt, refute, stalled} 之一。
    """
    seen = {}
    rounds, reruns = [], []
    for r in recs:
        key = (r.get("card"), json.dumps(r.get("shape") or {}, sort_keys=True),
               r.get("direction"), r.get("tag"))
        if key in seen:
            reruns.append(r)
        else:
            seen[key] = r
            rounds.append(r)
    return rounds, reruns
def next_step_hint(cands, runnable, card_name=""):
    """没有可跑候选时给下一步。返回 (文案, 是否需要补线)。

    为什么要单独成一个函数：这里是「引擎与使用者的唯一接口」，而它此前在
    「待做 0」时什么都不说。agent 唯一一次执行 loop.py 就是在这一步走掉的。
    """
    pend = [c for c in cands.get("candidates") or []
            if isinstance(c, dict) and c.get("status", "pending") == "pending"]
    prop = [c for c in cands.get("candidates") or []
            if isinstance(c, dict) and c.get("status") == "proposed"]
    cmd = _agent_cmd("scripts/tools/explore.py",
                     "--card %s --apply" % (card_name or "<卡>"))
    if runnable:
        return "", False
    if pend:
        return ("\n下一步：待做的 %d 条都被方向预算或登记门拦住了（见上）。"
                % len(pend)), False
    if prop:
        lines = ["\n下一步：待做 0 条，已有 %d 条**拟做**（status=proposed）。"
                 "它们还没有实现变体，所以 run 会（且应该）拒绝：" % len(prop)]
        for c in sorted(prop, key=lambda x: x.get("priority", 99))[:3]:
            lines.append("  [%s] %s — %s" % (c.get("priority", "-"), c.get("id"),
                                              str(c.get("hypothesis", ""))[:70]))
        lines.append("  推进：实现变体 → 把 status 改成 pending 并补 variant/done_when "
                     "→ loop.py run <id>")
        return "\n".join(lines), False
    return ("\n下一步：待做 0 条、拟做 0 条 —— 这张卡上没有候选了。\n"
            "  从通用信号（roofline / 带宽 / 占用率 / LDS / 串行比）生成拟做候选：\n"
            "    %s\n"
            "  只看不写：去掉 --apply。生成的是**拟做**不是待做：变体实现出来之前\n"
            "  run 仍然会拒，这是设计如此，不是故障。" % cmd), True
def _budget_line():
    """剩余预算一行。harness 注入 `OPBENCH_DEADLINE_TS`（绝对 unix 秒）。

    2026-12-02 实测：引擎里没有任何预算/deadline 概念，C 臂自己在 12:18:49
    用 `date` 手算了一次 60% 线；最后 2 分 8 秒还在等模型响应，被 SIGKILL 收走。
    agent 看不到剩余时间，就没法把"再跑一轮"和"先写结论"排序。
    """
    try:
        _dl = float(os.environ.get("OPBENCH_DEADLINE_TS") or 0)
    except (TypeError, ValueError):
        return ""
    if _dl <= 0:
        return ""
    import time as _t
    _left = int(_dl - _t.time())
    if _left < 0:
        _left = 0
    _m, _s = divmod(_left, 60)
    _warn = "  ← **先写 report.md / 落交付物，别再开新一轮**" if _left < 180 else ""
    return "剩余预算  %d 分 %02d 秒%s" % (_m, _s, _warn)
def _next_v2_block(card):
    """W1（V2-WIRING-PLAN）：`next --json` 的 v2 只读影子块 → (block|None, warning)。

    开关解析 / 构建 / 降级全在 `engine/v2_shadow.py`；这里只做两件兜底：
    模块缺失（单文件裁剪部署）→ 不输出（等同 off）；任何异常 → `{"ok": False}`，
    **绝不改变 rc / 旧字段**。告警文案由调用方打到 stderr（stdout 只留 JSON 契约行）。
    """
    try:
        _v2 = _sibling("v2_shadow")
        if _v2 is None:
            return None, ""
        return _v2.next_block(card)
    except Exception as _exc:  # noqa: BLE001 - 影子块失败不许影响 next
        # 连 v2_shadow 都加载不了时读不到它的开关解析；但 `OPS_V2=off` 是硬承诺：
        # 关了就不许出现 v2 键。这里只做这一个字面量兜底（其余非法值由模块归一）。
        if (os.environ.get("OPS_V2") or "").strip().lower() == "off":
            return None, ""
        return {"ok": False, "error": "%s: %s" % (type(_exc).__name__, _exc)}, ""
#: 名字/取值与 ``stage_prompt._V2_ENV`` / ``_V2_MODE`` 同源（那边是唯一权威）；
#: 这里只做「开没开」的判断，真正的渲染/截断/降级仍在 ``stage_prompt``。
_V2_PROMPT_ENV = "OPS_V2"
_V2_PROMPT_MODE = "prompt"


def _v2_prompt_enabled() -> bool:
    """只有显式 ``OPS_V2=prompt`` 才让 `next` 追加 v2 prompt 段（与 `status` 同一个开关）。

    attempt-67 实测：v2 prompt 只接在 `status`，而 agent 全程 0 次 status / 7 次
    next → v2 段从未进入上下文。默认取任何非 ``prompt`` 值都**不追加**（输出逐字节
    不变）；env 读不到也视为未开启。
    """
    try:
        return (os.environ.get(_V2_PROMPT_ENV) or "").strip().lower() == _V2_PROMPT_MODE
    except Exception:                                    # noqa: BLE001
        return False


def _next_stage_tool(plan, card):
    """`next` 的 stage 工具映射 —— 与 `cmd_status` 的 ``_stg_map`` 取同一套值。

    两处必须一致：同一个 action 在 status 和 next 里出现时，「工具/参数」行
    不许出现两个版本（agent 会两个都读，看到不一致就自己猜）。
    """
    try:
        _act = str((plan or {}).get("action") or "")
        _st = ("no_candidate" if _act in ("explore", "card") else
               "has_champion" if _act in ("ablate", "claim", "promote", "stop") else
               "has_candidate")
        _tid, _ta = {
            "no_candidate":  ("toolbox_list", {}),
            "has_candidate": ("kernel_trace", None),
            "has_champion":  ("pmc_counters", None),
        }.get(_st, ("", {}))
        if _tid and _ta is None:
            try:
                _ta = {"card": str(Path(str(card)).resolve())}
                if _tid == "kernel_trace":
                    _ta.update({"kernel_filter": "", "iters": 1})
            except OSError:
                _ta = {}
        return _tid, _ta
    except Exception:                                    # noqa: BLE001
        return "", {}


def _next_v2_prompt_segment(card, plan):
    """FIX11：`next` 非 JSON 输出末尾要追加的 v2 prompt 段 → ``str``。

    **只在** ``OPS_V2=prompt`` 时被调用（调用方先判 ``_v2_prompt_enabled()``）；
    默认路径连 `stage_prompt` 都不加载，输出逐字节不变。

    复用 `status` 的同一条渲染链（``stage_prompt.render_stage_block`` → Blackboard →
    ``compose.plan_next`` → 整轮 prompt），但**只取 v2 段**（段首 =
    ``stage_prompt._V2_HEADER``）：`next` 已有自己的首屏（决策 + 阻塞 + 性能目标），
    再打一遍 v1 模板块只会重复；v2 段本身的 ≤100 行截断由 `stage_prompt` 负责。

    降级纪律：模块缺失 / 模板缺失 / 渲染异常 / 段没出现 → 返回空串（调用方原样
    输出旧内容），**不抛、不 print、不改 rc**。
    """
    try:
        _sp = _engine("stage_prompt")
        if _sp is None:
            return ""
        _bl = _budget_left_s()
        if _bl is None:
            try:
                _bl = _budget_from_records(card, _status_records(card))
            except Exception:                            # noqa: BLE001
                _bl = None
        _tid, _ta = _next_stage_tool(plan, card)
        _blk = _sp.render_stage_block(
            Path(str(card)), plan, budget_left=_bl, tool_id=_tid, tool_args=_ta)
        if not _blk:
            return ""
        _hdr = str(getattr(_sp, "_V2_HEADER", "") or "")
        if not _hdr:
            return ""
        # 段首定位：只认整行相等，避免正文里引用 header 文案的误判。
        _lines = _blk.splitlines()
        for _i, _ln in enumerate(_lines):
            if _ln == _hdr:
                return "\n".join(_lines[_i:]).rstrip("\n")
        return ""
    except Exception:                                    # noqa: BLE001
        # 降级纪律：任何异常都退回旧输出（不抛、不 print、不改 rc）。
        return ""


#: FIX15（2026-12-06）：`next` 人读首屏的**硬行数上限**（可测常量）。
#:
#: attempt-67 实测：首跑 423.7s，其中 2 次 `next` 占 78.8s（18.6%），人读输出
#: 47 行 —— agent 读完 47 行仍要回源码确认「硬标准/技术轴/性能目标」怎么算。
#: 结论：首屏只留「task_type / why / 可直接复制的 command / 硬约束 / 禁止项」，
#: 明细全部走 `--json`（`detail.escalation` / `route` / `perf_target`）与
#: `status` 全量视图；超过上限由 cmd_next 截断并在 stderr 说明去哪看。
_NEXT_SCREEN_MAX_LINES = 35


def cmd_next(a):
    """打印「下一步做什么」—— 给 agent 和人都只用读这几行。"""
    ns = _nextstep()
    plan = ns.plan_next(a.card)
    # FIX10：上次测量被 GPU 窗口拒过 → blocked[] 里给 gpu.busy +「等 GPU 窗口」。
    # 只读窗口标记、**不现场采样**（否则 next 输出会随机器负载变化，快照/断言 flaky；
    # 为什么这样取舍见 engine/gpu_window.py::plan_blockers 的 docstring）。
    _gwb = _gpu_blockers(a.card, plan)
    if _gwb:
        plan = dict(plan)
        # 放最前：窗口被占是「现在就能解」的阻塞（人读只显示前 4 条）
        plan["blocked"] = _gwb + list(plan.get("blocked") or [])
    if _want_json(a):
        # W1（V2-WIRING-PLAN §3）：附加只读 v2 影子块（默认 shadow，OPS_V2=off 关闭）。
        # 旧字段一字不改：新键加在末尾，除 `v2` 外旧 JSON 逐字节相同；rc 不受影响。
        _v2_block, _v2_warn = _next_v2_block(a.card)
        if _v2_warn:
            print(_v2_warn, file=sys.stderr)
        if _v2_block is not None:
            plan = dict(plan)
            plan["v2"] = _v2_block
        # 单行：调用方常用 `| tail -1 | json.tool` 取契约行。
        _json_line(_json_dumps(plan, ensure_ascii=False))
    else:
        # FIX15（2026-12-06）：**首屏行数硬上限**。
        #
        # 做法：整段人读输出先收集到缓冲区，再按 `_NEXT_SCREEN_MAX_LINES` 落地。
        # 为什么不在每个 print 处瘦身：明细段会随门/状态增减，逐段裁剪既漏又难守；
        # 收口成一次「收集 → 截断」才能用一个**可测的常量**锁住首屏长度。
        # 截断不静默：超过上限时在 stderr 明确指向 `--json` / `status`（详情不丢）。
        _buf = []
        _emit = _buf.append
        _b = _budget_line()
        if _b:
            _emit(_b)
        _emit(ns.render(plan))
        # ★ P4-C（2026-12-06）：阻塞必须**在第一屏说清 rule_id + 满足方式**。
        # attempt-64 实测：agent 读 10 次引擎源码才拼出「为什么被拒」——
        # 因为 `next` 只给散文 reason，不给判据。这里直接给 `blocked`。
        _pb = plan.get("blocked") or []
        if _pb:
            _emit("\n阻塞（报告 rule_id，**不要读 engine/ 源码推规则、不要绕门**）：")
            for _ln in _blocked_lines(_pb):
                _emit(_ln)
            _emit("  （机器读：`loop.py next --json | jq .blocked`）")
        # ★ 强制晋升 / 传统矩阵 / 性能目标明细（2026-12-04/05）：
        #
        # FIX15：这三段从首屏移到「一行硬约束摘要 + --json」。attempt-67 实测：
        # 人读输出 47 行，agent 读完后仍回源码确认；首跑前 2 次 next 占 78.8s。
        # 明细没有删 —— 仍在 `next --json` 的 detail.escalation/route/perf_target
        # 与 `status` 全量视图里。
        _nxt_note = []
        _esc = _engine("escalation")
        if _esc is not None:
            try:
                _rep = _esc.escalation_report(a.card) or {}
            except Exception:                                # noqa: BLE001
                _rep = {}
            _rl = str(_rep.get("required_level") or "")
            _la = str(_rep.get("required_language") or "")
            if _rl:
                _nxt_note.append("最低可做层 **%s**" % _rl)
            if _la and _la != "triton":
                _nxt_note.append("要求语言 **%s**（候选需声明 `language: %s`）"
                                 % (_la, _la))
        _om = _engine("opt_matrix")
        if _om is not None:
            try:
                _omp = _om.traditional_plan(a.card) or {}
            except Exception:                                # noqa: BLE001
                _omp = {}
            if _omp.get("stage"):
                _nxt_note.append("技术轴 **%s**" % _omp["stage"])
        _pt = _engine("perf_targets")
        if _pt is not None:
            try:
                _ev = _pt.evaluate(a.card) or {}
                _hl = str(_pt.headline(_ev) or "") if _ev else ""
            except Exception:                                # noqa: BLE001
                _hl = ""
            if _hl:
                _nxt_note.append("性能目标 " + _hl)
        if _nxt_note:
            _emit("\n硬约束  " + "；".join(_nxt_note))
            _emit("明细    `loop.py next --json`（detail.escalation/route/perf_target）"
                  "；多轮编排 `" + _agent_cmd("scripts/advance.py",
                                              "--card %s --max-rounds 3" % a.card)
                  + "`")
        _text = "\n".join(_buf).rstrip("\n")
        _lines = _text.splitlines()
        if len(_lines) > _NEXT_SCREEN_MAX_LINES:
            _lines = _lines[:_NEXT_SCREEN_MAX_LINES - 1] + [
                "…（首屏 %d 行 > 上限 %d：明细见 `loop.py next --json` / "
                "`loop.py status`）" % (len(_lines), _NEXT_SCREEN_MAX_LINES)]
            sys.stderr.write(
                "[next] 首屏超上限 %d 行（FIX15）；明细请读 `loop.py next --json`。\n"
                % _NEXT_SCREEN_MAX_LINES)
        print("\n".join(_lines))
        # FIX11 的 v2 段**不算首屏**：它是 `OPS_V2=prompt`（非默认档）才追加的
        # 整轮 prompt（≤100 行，由 stage_prompt 自己截断）。所以它排在首屏
        # 截断之后 —— 既不占 35 行预算，也不会被首屏截断吃掉内容。
        if _v2_prompt_enabled():
            _v2_seg = _next_v2_prompt_segment(a.card, plan)
            if _v2_seg:
                print()
                print(_v2_seg)
    # 退出码：能推进=0，已收敛/需收尾=1。脚本化调用靠它判断是否继续。
    return 0 if plan.get("action") in ("run", "baseline", "implement", "explore") else 1
_ONE_SHOT_SUBCMDS = ("status", "queue", "report", "enumerate", "resume", "record",
                     "promote", "claim", "run", "probe", "impl-broken",
                     "direction-refuted", "stalled", "verify", "adopt",
                     "diagnose", "toolbox", "paired", "ablate")
def _chain_cmd_safety(cmd):
    """`do --exec` 执行前检查 → (ok, why)：防递归、防「不是命令的命令」。

    规则（与 _cmd_do 的 docstring 同源）：
      ① 不是 shell 命令（例如 implement 的「编辑 <卡>/_common.py」）→ 不执行，
         只打印。那种步骤必须模型动手，subprocess 代跑没有意义；
      ② 命令里调 `loop.py` 且子命令是 `next` / `do` → 拒绝。**这两个会再次
         进入协调器**，do→next→do 就是环；其它 loop.py 子命令（run/claim/
         promote/... 一次跑完就退出）放行。
    """
    import shlex as _shlx
    text = str(cmd or "").strip()
    if not text:
        return False, "没有可执行的命令（cmd 为空）"
    try:
        toks = _shlx.split(text)
    except ValueError as e:
        return False, "命令解析失败：%s" % e
    if not toks:
        return False, "没有可执行的命令（cmd 为空）"
    if Path(toks[0]).name not in ("python3", "python", "sh", "bash", "env"):
        return False, ("这一步不是一条 shell 命令（%r）—— 需要模型/人动手，"
                       "do --exec 不代跑；命令已打印在上面，照做后重新 do"
                       % text.splitlines()[0][:120])
    for i, tok in enumerate(toks):
        if Path(tok).name != "loop.py":
            continue
        # loop.py 自己的选项（-C/--card/--json/...）不是子命令：跳过它们再找
        # 第一个裸 token。否则 `loop.py -C <卡> next` 会被误读成子命令 "-C"。
        j = i + 1
        while j < len(toks):
            if toks[j] in ("-C", "--card"):
                j += 2                      # 选项 + 它的值
                continue
            if toks[j].startswith("-"):
                j += 1
                continue
            break
        sub = toks[j] if j < len(toks) else ""
        if sub in ("next", "do"):
            return False, ("命令会再次进入协调器（loop.py %s）—— do --exec 拒绝执行，"
                           "防止 next→do 成环；判定已打印，照 cmd 手动跑一次即可"
                           % (sub or "?"))
        if sub and sub not in _ONE_SHOT_SUBCMDS:
            return False, "loop.py 子命令 %r 不在 do 的一次性白名单里，拒绝执行" % sub
    return True, ""
def _cmd_do(a):
    """`loop.py -C <卡> do [--exec] [--json]` —— 把协调器收口成一条命令。

    调 `nextstep.plan_next()` 拿 `{task_type, why, cmd}`：
      · 默认只打印判定（任务类型 / 为什么 / 消费与产出 / 命令），**不执行**；
      · `--exec` 用 subprocess 执行那条命令（引擎自己生成的命令，不是用户输入），
        退出码原样返回；`--json` 输出 `{ok,task_type,why,cmd,blocked_by,executed,rc}`。

    ## 防递归：选择「明确拒绝执行（只打印）」，不静默跳过

    `loop.py` 自己的**一次性**子命令是允许执行的（do --exec → run/claim/promote/
    ablate/paired/...，每个跑完就退出，不会再回来问"下一步"）。会成环的只有两类，
    两条都堵死：
      ① 命令里又调 `loop.py next` / `loop.py do` —— 协调器调协调器。识别方式：
         cmd 里的 loop.py 后面跟的子命令 ∈ {next, do} → 拒绝，rc=2；
      ② `do --exec` 的子进程里再跑 `do --exec`（例如 cmd 是个包装脚本）。识别方式：
         执行时给子进程注入 `TOOKIT_LOOP_DO_DEPTH=<n+1>`；`_cmd_do` 一旦看到该
         环境变量（>0）就拒绝 `--exec`，只打印判定。任何层级的重入都不会真执行。
    拒绝时 plan 仍然完整打印（--json 下仍给契约行），agent 可以决定自己照 cmd 跑。
    """
    ns = _nextstep()
    plan = ns.plan_next(a.card)
    cmd = str(plan.get("cmd") or "")
    want_exec = bool(getattr(a, "do_exec", False))
    try:
        depth = int(os.environ.get("TOOKIT_LOOP_DO_DEPTH") or 0)
    except (TypeError, ValueError):
        depth = 0

    out = {"ok": True, "action": "do",
           "task_type": plan.get("task_type"),
           "next_action": plan.get("action"),
           "reason": plan.get("reason"), "cmd": cmd,
           "upstream": plan.get("upstream") or [],
           "downstream": plan.get("downstream") or [],
           "blocked_by": plan.get("blocked_by") or [],
           "executed": False, "rc": None, "refused": None}

    refuse = None
    if want_exec:
        if depth > 0:
            refuse = ("检测到 TOOKIT_LOOP_DO_DEPTH=%d：do --exec 的递归重入被拒绝，"
                      "只打印判定（防环）" % depth)
        else:
            _ok, _why = _chain_cmd_safety(cmd)
            if not _ok:
                refuse = _why

    if want_exec and not refuse:
        out["executed"] = True
        env = dict(os.environ)
        env["TOOKIT_LOOP_DO_DEPTH"] = str(depth + 1)
        sys.stdout.flush()
        sys.stderr.flush()
        proc = subprocess.run(cmd, shell=True, env=env,
                              **_json_child_stdio())     # --json 时子进程日志走 stderr
        out["rc"] = int(proc.returncode)
        out["ok"] = proc.returncode == 0
        rc = int(proc.returncode)
    else:
        out["refused"] = refuse
        rc = 2 if refuse else 0
        if not _want_json(a):
            print(ns.render(plan))
            print("\n任务类型  %s（action=%s）"
                  % (plan.get("task_type"), plan.get("action")))
            if plan.get("upstream"):
                print("消费      %s" % ", ".join(plan["upstream"]))
            if plan.get("downstream"):
                print("产出      %s" % ", ".join(plan["downstream"]))
            if plan.get("blocked_by"):
                print(_c("不可达    %s；%s" % ("；".join(plan["blocked_by"]),
                                              "先补上游再 next"), WARN))
            if refuse:
                print(_c("不执行    %s" % refuse, WARN))
            else:
                print("\n执行      %s" % ("已执行（--exec）" if want_exec
                                          else "未执行（加 --exec 才跑）"))
    if _want_json(a):
        _json_line(_json_dumps(out, ensure_ascii=False))
    return rc
def _knowledge_lines(know):
    """`status` 的知识层行：每形状一行，形如

        已知最好  pub-2048 0.1824 ms（impl-a, 50 iters, sclk 1200）
                   pub-4096 未测

    `ms: null` 的形状必须显示「未测」—— 不许把没测过的形状说成有数。
    没有 knowledge 文件时返回空列表（`status` 保持原样，不打印噪声）。

    为什么 status 要单独报它：2026-12-02 实测，C 臂工作目录里 `runs/` 被
    排除（证据门要求），引擎于是报「共记录 0 条 / 先跑 baseline-ref」，
    而这张卡历史上已经做到 0.1824 ms。知识层让「本轮没账本」不再等于
    「这张卡没有历史」。
    """
    best = (know or {}).get("best") or {}
    if not isinstance(best, dict) or not best:
        return []
    names = [str(n) for n in best]
    width = max(len(n) for n in names) + 1
    out, first = [], True
    for name in names:
        e = best.get(name)
        e = e if isinstance(e, dict) else {}
        head = "已知最好  " if first else "          "
        first = False
        ms = e.get("ms")
        if isinstance(ms, bool) or not isinstance(ms, (int, float)):
            out.append("%s%-*s未测" % (head, width, name))
            continue
        bits = []
        if e.get("variant"):
            bits.append(str(e["variant"]))
        if e.get("iters") is not None:
            bits.append("%s iters" % e["iters"])
        if e.get("sclk_mhz") is not None:
            bits.append("sclk %s" % e["sclk_mhz"])
        out.append("%s%-*s%.4f ms（%s）"
                   % (head, width, name, float(ms),
                      ", ".join(bits) or "口径未记录"))
    return out
def _knowledge_json(know):
    """`status --json` 的 knowledge 段：只给数，**不参与证据/轮次判定**。"""
    best = (know or {}).get("best") or {}
    if not isinstance(best, dict):
        return {}
    return {str(k): {"ms": (v or {}).get("ms"), "variant": (v or {}).get("variant"),
                     "iters": (v or {}).get("iters"),
                     "sclk_mhz": (v or {}).get("sclk_mhz")}
            for k, v in best.items() if isinstance(v, dict)}
def _brief_line(card) -> str:
    """status 第一屏的「简报」一行：**先读这个再动手**。

    ## 为什么必须在第一屏（2026-12-03 真臂实测）

    wave3（budget 900s）把 67% 的预算花在读文件（必读 1410 行），第一次 `run`
    出现在起跑 10 分钟后。同一天 `status` 的教训是：**agent 只读第一屏**
    （C 臂唯一一次执行 loop.py 就是 `status`，读到「待做 0」就走了）。

    所以「有一份 60 行的简报，先读它」这件事必须出现在第一屏；写在第二屏
    等于没说。简报路径优先看 attempt 根（harness 落位的 `BRIEF.md`），
    其次卡内 `knowledge/brief.md`（直接对着仓库卡跑时）。
    """
    import os
    cands = [os.path.join(os.getcwd(), "BRIEF.md"),
             str(Path(card) / "knowledge" / "brief.md")]
    for p in cands:
        try:
            if os.path.isfile(p):
                with open(p, encoding="utf-8", errors="replace") as f:
                    n = len(f.read().splitlines())
                rel = os.path.relpath(p, os.getcwd())
                return "简报      %s（约 %d 行，先读这个再动手）" % (rel, n)
        except OSError:
            continue
    return "简报      无（卡里还没有 knowledge/brief.md；先按 SKILL.md 走）"
def _ctxmod():
    """惰性加载 `engine/ctx.py`。失败返回 None，**绝不抛**。"""
    try:
        import importlib.util as _ilu
        import sys as _sys
        p = Path(__file__).resolve().parent / "ctx.py"
        if not p.is_file():
            return None
        if "_ctxmod" in _sys.modules:
            return _sys.modules["_ctxmod"]
        spec = _ilu.spec_from_file_location("_ctxmod", str(p))
        m = _ilu.module_from_spec(spec)
        _sys.modules["_ctxmod"] = m
        spec.loader.exec_module(m)
        return m
    except Exception:
        return None
def _ctx_line(card):
    """status 第一屏的进度行。失败返回空串（**绝不因为 ctx 崩 status**）。"""
    m = _ctxmod()
    if m is None:
        return ""
    try:
        return m.summary_line(card) or ""
    except Exception:
        return ""
def _ctx_failed_line(card):
    m = _ctxmod()
    if m is None:
        return ""
    try:
        return m.failed_plans_text(card) or ""
    except Exception:
        return ""
def _budget_from_records(card, recs):
    """从账本最近一条的 ts 推「这一轮已过了多少秒」→ 余量。

    注：拿不到总预算时返回 None（模板会写「—」，不编造）。
    """
    import os as _os
    import time as _t
    try:
        tot = float(_os.environ.get("OPBENCH_BUDGET_S") or 0)
    except (TypeError, ValueError):
        tot = 0
    if tot <= 0 or not recs:
        return None
    try:
        last = recs[-1]
        ts = str(last.get("ts") or "")
        if len(ts) >= 19:
            started = _t.mktime(_t.strptime(ts[:19], "%Y-%m-%dT%H:%M:%S"))
            return max(0, int(tot - (_t.time() - started)))
    except (ValueError, OverflowError):
        pass
    return None
def _budget_left_s():
    """剩余预算秒数（读 OPBENCH_DEADLINE_TS 环境变量）。拿不到返回 None。"""
    import os as _os
    import time as _t
    try:
        dl = float(_os.environ.get("OPBENCH_DEADLINE_TS") or 0)
        if dl > 0:
            return max(0, int(dl - _t.time()))
    except (TypeError, ValueError):
        pass
    return None
_BLOCKED_SHOW = 4
def _blocked_entry(rule_id, current="", **kw):
    """造一条阻塞；`plan.blocked` 不可用时返回 None（调用方过滤）。"""
    if _BLOCKED is None:
        return None
    return _BLOCKED.entry(rule_id, current, **kw)
def _blocked_merge(items):
    """去重合并（`plan.blocked` 不可用时原样返回非空项）。"""
    if _BLOCKED is None:
        try:
            from plan.blocked import merge as _m
            return _m(items)
        except Exception:                        # noqa: BLE001
            return [x for x in items if x]
    return _BLOCKED.merge(items)
def _blocked_lines(items, limit=_BLOCKED_SHOW):
    """人读行；`plan.blocked` 不可用时给一行兜底（不许静默消失）。"""
    if not items:
        return []
    if _BLOCKED is None:
        return ["  - " + str(x) for x in items[:limit]]
    return _BLOCKED.render_lines(items, limit=limit)
def _gpu_blockers(card, plan):
    """FIX10：GPU 窗口标记 → `gpu.busy` 五字段（next/status 共用；失败返回 []）。"""
    mod = _engine("gpu_window")
    if mod is None:
        return []
    try:
        return mod.plan_blockers(Path(str(card)), plan)
    except Exception:                                    # noqa: BLE001
        return []                                        # 窗口提示坏了不许让 next/status 崩
def _gate_blockers(card, plan, recs, cands):
    """`status` 的阻塞全量 = plan 的阻塞 + **运行期才会撞到的门**（P4-C）。

    ## 为什么 status 要比 next 多算一步（attempt-64 实测）

    attempt-64 的 `next` 打印「六道门·方向预算 通过」，agent 照做却被
    `run` 的语言门/性能证据门拒；因为 `next` 的 preflight 与 `run` 的门不是
    同一套。它于是 08:26:52 / 08:36:35 两次去 `grep engine/loop.py` 反推。
    这里把「run 前会被哪道门拒」提前算出来，agent 读一次 `status --json` 就有
    rule_id + 满足方式，不必读源码。

    额外三类（next 看不到，因为它们在测量/交付时刻才成立）：
      · 性能证据缺项（perf_evidence.check：direction → 必需 pmc/isa/trace）；
      · 脏窗口（最近一条记录 window.contention=dirty / 脏分母熔断）；
      · 预算（剩余秒数低于收尾阈值）。
    """
    items = list((plan or {}).get("blocked") or [])
    det = (plan or {}).get("detail") or {}
    _cands = [c for c in (cands or {}).get("candidates") or []
              if isinstance(c, dict)]
    # ① 性能证据门：run 前会被拒的缺项（与 run 的判据同源）
    try:
        _pe = _engine("perf_evidence")
        _tag = str(det.get("tag") or "")
        if not _tag and recs:
            _tag = str(recs[-1].get("tag") or "")
        _cand = None
        for _c in _cands:
            if _tag and str(_c.get("id") or "") == _tag:
                _cand = _c
                break
            if _tag and str(_c.get("variant") or "") == _tag:
                _cand = _c
                break
        _dirn = str((_cand or {}).get("direction") or "")
        if _pe is not None and _dirn:
            _probs = [p for p in _pe.check(Path(str(card)), _dirn, _tag)
                      if not p.get("soft")]
            for _p in _probs[:3]:
                _e = _blocked_entry(
                    _p.get("rule_id") or "gate.perf_evidence",
                    current=_p.get("why") or "缺必需性能证据",
                    how_to_satisfy=_p.get("hint") or "")
                if _e:
                    items.append(_e)
    except Exception:                            # noqa: BLE001
        pass                                     # 门判定坏了不许让 status 崩
    # ② 窗口脏 / 脏分母熔断（最近一条记录的 window）
    if recs:
        _last = recs[-1]
        _win = _last.get("window") or {}
        _why = str(_last.get("reason") or "")
        _cont = str(_win.get("contention") or "")
        if _cont == "dirty" or "脏分母" in _why:
            _e = _blocked_entry(
                "gate.dirty_denominator" if "脏分母" in _why else "env.gpu_contended",
                current="%s %s：%s" % (_last.get("tag") or "?",
                                      _last.get("decision") or "?",
                                      _why or "窗口不 clean"))
            if _e:
                items.append(_e)
    # ③ 预算：低于 3 分钟时先收尾，不再开新方向（与 L4 预算门同阈值口径）
    _bl = _budget_left_s()
    if _bl is not None and _bl <= 180:
        _e = _blocked_entry("budget.exhausted", current="剩余 %ds" % _bl)
        if _e:
            items.append(_e)
    # ④ 非 normal purpose 的队列候选：只可诊断，不可 claim/交付（P4-B 白名单）
    _diag = [str(c.get("id") or "?") for c in _cands
             if str(c.get("status") or "pending") in ("pending", "todo", "proposed")
             and str(c.get("purpose") or "performance").lower()
             in ("ablation", "calibration", "ablate", "debug")]
    if _diag:
        _e = _blocked_entry(
            "gate.purpose_exempt",
            current="队列里 %d 条诊断件（%s）—— 只出诊断数，不进 claim/交付"
                    % (len(_diag), ", ".join(_diag[:4])))
        if _e:
            items.append(_e)
    # ⑤ FIX10：GPU 窗口忙（上次测量被快速拒测过）→ 给「等 GPU 窗口」的机器可读阻塞。
    # 与 run 的快速拒测同源（engine/gpu_window.py）；只读窗口标记，不现场采样。
    # 放最前：窗口被占是「现在就能解」的阻塞（status 人读只显示前 4 条）。
    items = _gpu_blockers(card, plan) + items
    return _blocked_merge(items)
def _status_records(card):
    """`status` 的账本视图：**与 `next` 同源**（本轮 `.artifacts` + 卡内历史）。

    ## 为什么不能直接用 `read_records`（2026-12-05 实测）

    `read_records()` 只读 `db_dir(card)`（本轮运行账），而 `next` 走
    `nextstep.read_records()`（本轮 + 卡内历史，去重）。两个消费者读两个
    路径 → 同一屏两个数：

        op-moe-layer-l1: `status` 共记录 24 条 / `next` 记录 365 条

    agent 以 `status` 为准就会以为「没跑过」，以 `next` 为准又会看到历史
    混进本轮。这里统一到 `nextstep.read_records()`（`_run_ledger_dir` 那条路）。

    ## 仍然丢掉无 `tag` 的行

    `read_records()` 的既有契约（2026-12-05 op-flash-mla 实测：`queue` 按
    `r["tag"]` 取值直接 KeyError）。`nextstep.read_records()` 不做这个过滤，
    所以这里补上 —— 视图对齐不等于把 iteration 行也当测量。

    取不到 nextstep（单文件部署）时退回原 `read_records()`，行为与改动前一致。
    """
    try:
        ns = _nextstep()
        if ns is not None:
            return [r for r in ns.read_records(Path(str(card)))
                    if isinstance(r, dict) and "tag" in r]
    except Exception:                                 # noqa: BLE001
        pass
    return read_records(card)
#: FIX15（2026-12-06）：`status` 人读首屏的**硬行数上限**（可测常量）。
#:
#: attempt-67 实测：`status` 人读输出 86 行（moe 卡）。首屏超过 60 行后 agent
#: 不会再读 —— 而它真正要的只有五行：下一步 / 命令 / 阻塞 / 已知最好 / 可跑候选。
#: 明细（方向预算全表、工具全表、逐条 caveat、roofline 口径）走 `--json`
#: 与 `queue` / `toolbox --all`；超过上限时 status 自己截断并指向它们。
_STATUS_SCREEN_MAX_LINES = 60


#: `status` 首屏必须**保住**的段头（agent 的必读行；顺序即渲染顺序）。
_STATUS_KEEP = (
    "第 ", "卡片", "下一步", "命令", "阻塞", "候选", "可跑候选", "已知最好",
    "最近一次", "最强", "简报",
)

#: 可删段的删除顺序（越靠前越先删）。不在表里 = 永不主动删。
#:
#: 为什么是这个顺序：先删「有更详细入口的重复信息」（可用工具 / 多轮编排 /
#: 方向 / 轮次 / 口径 —— `queue` 与 `toolbox --all` 都有），**caveat 放最后**：
#: 它是「这条候选为什么被拦」的唯一就地解释，删了 agent 会去重试死路。
#: 核心五行（下一步/命令/阻塞/已知最好/可跑候选）永不动。
_STATUS_DROP_ORDER = (
    "可用工具", "工具", "参数", "另有", "多轮编排", "方向", "轮次", "口径",
    "简报", "caveat",
)


def _status_blocks(lines):
    """切块：非缩进行 = 段头，其后缩进行 = 段体。"""
    blocks, cur = [], None
    for ln in lines:
        if ln[:1].strip() and not ln.startswith((" ", "\t")):
            if cur:
                blocks.append(cur)
            cur = [ln]
        elif cur is None:
            cur = [ln]
        else:
            cur.append(ln)
    if cur:
        blocks.append(cur)
    return blocks


def _status_trim(lines, budget):
    """`status` 首屏收敛：**按段整块删，从信息密度最低的段开始**，保证不超预算。

    为什么按段：status 的渲染是「段头 + 缩进条目」，逐行删会把段头留下、条目
    删光（实测出现「可跑候选（11 条）」下面一行没有的坏输出）。

    为什么要保证：attempt-67 实测 `status` 人读输出 86 行，而 agent 只读前几十
    行就行动 —— 首屏超过 60 行等于「后面的段落没写」。删掉的明细没有丢：
    `status --json` / `queue` / `toolbox --all` 都有更完整的版本。

    算法（确定、可测）：反复删「可删段里删序最靠前 + 最长的那一块」，直到
    ≤ `budget-1`（预留 1 行给末尾指引）；可删段删空仍超才截断尾部。
    """
    if len(lines) <= budget:
        return lines
    blocks = _status_blocks(lines)

    def _head(block):
        return block[0].strip()

    def _protected(block):
        return _head(block).startswith(_STATUS_KEEP)

    def _drop_rank(block):
        h = _head(block)
        for i, prefix in enumerate(_STATUS_DROP_ORDER):
            if h.startswith(prefix):
                return i
        return -1                                   # -1 = 不在可删表里

    alive = [True] * len(blocks)
    total = sum(len(b) for b in blocks)
    _budget = budget - 1                            # 预留指引行
    while total > _budget:
        cand = [i for i, b in enumerate(blocks)
                if alive[i] and not _protected(b) and _drop_rank(b) >= 0]
        if not cand:
            break
        # 先删「删序最靠前」的；同档里先删最长的（腾出最多空间）
        i = max(cand, key=lambda k: (-_drop_rank(blocks[k]), len(blocks[k])))
        alive[i] = False
        total -= len(blocks[i])
    out = [ln for i, b in enumerate(blocks) if alive[i] for ln in b]
    if len(out) > _budget:
        out = out[:_budget] + [
            "…（首屏已截断到 %d 行：明细见 `loop.py status --json` / `queue` / "
            "`toolbox --all`）" % budget]
    elif len(out) < len(lines):
        out.append("…（已省 %d 行明细：`loop.py status --json` / `queue` / "
                   "`toolbox --all`）" % (len(lines) - len(out)))
    return out


def cmd_status(a):
    """`status` 人读入口（FIX15：首屏行数上限；`--json` 路径逐字节不变）。"""
    if _want_json(a):
        return _cmd_status_impl(a)          # JSON 契约不许被截断：原样直出
    import contextlib as _ctx
    import io as _io
    _buf = _io.StringIO()
    _rc = None
    with _ctx.redirect_stdout(_buf):
        _rc = _cmd_status_impl(a)
    _lines = _status_trim(_buf.getvalue().rstrip("\n").splitlines(),
                          _STATUS_SCREEN_MAX_LINES)
    print("\n".join(_lines))
    if len(_lines) >= _STATUS_SCREEN_MAX_LINES:
        sys.stderr.write("[status] 首屏已压到 %d 行（FIX15）：明细见 "
                         "`loop.py status --json`。\n" % _STATUS_SCREEN_MAX_LINES)
    return _rc


def _cmd_status_impl(a):
    card, cands = a.card, load_candidates(a.card)
    recs = _status_records(card)
    pend = [c for c in cands["candidates"]
            if isinstance(c, dict) and c.get("status", "pending") == "pending"]
    _blk_printed = False
    # 兜底：模板块不可用时，退回原单行（至少告诉它「第几步」）
    if not _blk_printed:
        _sl = _ctx_line(a.card)
        if _sl and not _want_json(a):
            print(_sl)
            _fl = _ctx_failed_line(a.card)
            if _fl:
                print(_fl)
            print()
    print("卡片      %s" % card)
    # **第一行就说下一步**。实测（2026-11-28）：C 臂唯一一次执行 loop.py 就是
    # `status`，读到「待做 0」就走了。它不会再读第二屏 —— 所以下一步必须在这儿。
    _plan = None
    _ns = None
    _blocked = []
    try:
        _ns = _nextstep()
        _plan = _ns.plan_next(card)
        _blocked = _gate_blockers(card, _plan, recs, cands)
        _lbl = {"run": "跑实验", "implement": "实现变体", "explore": "出题",
                "baseline": "先测基线", "stop": "停止"}.get(_plan.get("action"),
                                                           _plan.get("action"))
        print("下一步    %s —— %s" % (_lbl, str(_plan.get("reason", ""))[:100]))
        print("命令      %s" % _plan.get("cmd", ""))
        if _blocked and not _want_json(a):
            print("\n阻塞（机器读 `loop.py status --json | jq .blocked`；"
                  "报告 rule_id，不要读 engine/ 源码、不要绕门）：")
            for _ln in _blocked_lines(_blocked):
                print(_ln)
        # ★ stage 模板块（2026-12-03，业主设计）：role/rules/context/next 四段。
        # 必须传真实 _plan —— 传 None 会让字段全变「—」且 stage 误判 blocked（已实测）。
        # 注意：禁止写进 harness prompt（三臂必须逐字相同），只在这里渲染。
        # 2026-12-03：预算。status 由部分场景拿不到 OPBENCH_DEADLINE_TS
        # （agent 手动跑、或 staging 没传），此时从记录里的 started_at 推。
        _bl = _budget_left_s()
        if _bl is None:
            try:
                _bl = _budget_from_records(card, recs)
            except Exception:                         # noqa: BLE001
                _bl = None
        try:
            _sp = _engine("stage_prompt")
            if _sp is not None and not _want_json(a):
                # tool_id/tool_args 用与工具行相同的 stage 映射（保证两处一致）
                _stg_map = {
                    "no_candidate":  ("toolbox_list", {}),
                    "has_candidate": ("kernel_trace", None),
                    "has_champion":  ("pmc_counters", None),
                }
                _act0 = str((_plan or {}).get("action") or "")
                _st0 = ("no_candidate" if _act0 in ("explore", "card") else
                        "has_champion" if _act0 in ("ablate", "claim", "promote", "stop") else
                        "has_candidate")
                _tid0, _ta0 = _stg_map.get(_st0, ("", {}))
                if _tid0 and _ta0 is None:
                    try:
                        _ta0 = {"card": str(Path(str(card)).resolve())}
                        if _tid0 == "kernel_trace":
                            _ta0.update({"kernel_filter": "", "iters": 1})
                    except OSError:
                        _ta0 = {}
                _blk = _sp.render_stage_block(
                    Path(str(card)), _plan, budget_left=_bl,
                    tool_id=_tid0, tool_args=_ta0)
                if _blk:
                    print(_blk)
                    print()
                    _blk_printed = True
        except Exception:                             # noqa: BLE001
            pass
        # ★ 工具指令（2026-12-03 实测）：只列"可用工具"无效（34 次调用 0 次 MCP），
        # 但明确命令会让模型真的调用。把工具写成「下一步的必做前置」，紧跟命令之后。
        _stage_tool = {
            "no_candidate":  ("toolbox_list",  "先看清这张卡能用哪些工具，再动手"),
            "has_candidate": ("kernel_trace",  "先看时间花在哪个 kernel 上，再决定改哪里"),
            "has_champion":  ("pmc_counters",  "先看为什么慢（带宽/算力/延迟/寄存器），再决定下一步"),
        }
        _act = str(_plan.get("action") or "")
        _st = ("no_candidate" if _act in ("explore", "card") else
               "has_champion" if _act in ("ablate", "claim", "promote", "stop") else
               "has_candidate")
        if _st in _stage_tool:
            _tid, _twhy = _stage_tool[_st]
            # 2026-12-03 attempt-17 实测：工具选对了，但**目标卡跑不了** ——
            # `pmc_kernel_driver.py` 硬要求 `baselines/impl.py`（否则拒绝退回临时 matmul，
            # 因为"采的是这个 kernel"会变成假话）。nofeed 卡没有它 → rc=1 白调。
            # 所以这里做可行性判断：不满足就换成不需要 impl 的工具，并说明原因。
            # 自己判（不复用下面的 _real_card_dir，它在此处还未定义）
            _rc_tmp = Path(str(card))
            try:
                _rc_tmp = _rc_tmp.resolve()
                if not ((_rc_tmp / "baselines" / "impl.py").is_file()):
                    for _b in (_rc_tmp / "skill" / "Plugins" / "ops" / "skills",
                               _rc_tmp / "Plugins" / "ops" / "skills"):
                        try:
                            if _b.is_dir():
                                for _d in sorted(_b.iterdir()):
                                    if (_d / "baselines" / "impl.py").is_file():
                                        _rc_tmp = _d
                                        break
                        except OSError:
                            pass
            except OSError:
                pass
            _need_impl = _tid in ("kernel_trace", "pmc_counters", "att_trace", "kernel_stack")
            _has_impl = (_rc_tmp / "baselines" / "impl.py").is_file()
            if _need_impl and not _has_impl:
                _tid, _twhy = ("toolbox_list",
                               "本卡**没有 baselines/impl.py**，照不出真实 kernel —— "
                               "先看工具清单/补实现，别调 kernel_trace（会 rc=1）")
                _st = "no_impl"
            # 2026-12-03 attempt-15 实测：工具行生效（MCP 0→1），但**参数传错** ——
            # card 传了 attempt 目录而不是卡目录，那次返回是错的，等于白调。
            # 所以这里把「可直接粘贴的参数」写死，别让模型自己猜 card 是什么。
            # 2026-12-03 attempt-16 实测：agent 会用 `loop.py -C . status`（把卡内容
            # cp 到 attempt 根），此时 a.card 是 attempt 目录 → 工具参数给错位置，
            # 那次调用返回的东西根本不对。所以这里要**找出真卡目录**。
            def _real_card_dir(_c):
                _c = Path(str(_c)).resolve()
                # ① 自己就是卡
                try:
                    if (_c / "candidates.yaml").is_file() and (_c / "contract.yaml").is_file():
                        return _c
                except OSError:
                    pass
                # ② 下面的 skill/Plugins/ops/skills/<卡>
                for _base in (_c / "skill" / "Plugins" / "ops" / "skills",
                              _c / "Plugins" / "ops" / "skills"):
                    try:
                        if _base.is_dir():
                            _cands = [d for d in sorted(_base.iterdir())
                                      if (d / "candidates.yaml").is_file()]
                            if _cands:
                                return _cands[0]
                    except OSError:
                        pass
                # ③ 向上找
                for _p in [_c] + list(_c.parents):
                    try:
                        if ((_p / "candidates.yaml").is_file()
                                and (_p / "contract.yaml").is_file()):
                            return _p
                    except OSError:
                        continue
                return _c
            try:
                _card_abs = str(_real_card_dir(card))
            except OSError:
                _card_abs = str(card)
            _args = {"card": _card_abs}
            if _tid == "toolbox_list":
                _args = {}          # toolbox_list 不接 card
            elif _tid == "pmc_counters":
                _args["bottleneck_hint"] = ""
            elif _tid == "kernel_trace":
                _args["kernel_filter"] = ""
                _args["iters"] = 1
            import json as _json
            print("工具      mcp__ops-toolbox__%s —— %s" % (_tid, _twhy))
            print("参数      %s" % _json.dumps(_args, ensure_ascii=False))
            print("          ★ 跑上面的命令之前，先调用这个工具（**照上面的参数原样传**）；")
            print("            把返回的关键数字（如 kernel 名 + 耗时占比）贴进报告的 evidence")

    except Exception as _e:                      # noqa: BLE001
        print(_c("下一步    算不出来（%s: %s）" % (type(_e).__name__, _e), WARN))
    # **单轮视图之外还有「多轮编排」**：scripts/advance.py 是唯一入口
    # （plan → 前提门 → 批量 run top-K → replan → 停，队列空还能 --forge 自动造候选）。
    # 必须放第一屏：2026-12-02 实测 C 臂只读到「待做 7 / 共记录 0」就走了 ——
    # 因为从没人告诉它「还能一条命令跑完整多轮」（REVIEW-3-ADVANCE-2026-12-02.md）。
    print("多轮编排（推荐）")
    print("  单轮实验之外，还有多轮自动编排：计划 → 前提门 → 批量跑 top-K → 复规划 → 停")
    print("  命令  " + _agent_cmd("scripts/advance.py",
                                    "--card %s --max-rounds 3" % card))
    # 知识层：卡作者维护的已知最好成绩。**不是本轮证据** —— 只显示，
    # 不进 read_records/calib/轮次统计/claim 门（那些只认 runs/loop 账本）。
    _know = {}
    try:
        _know = _ns.read_knowledge(card) if _ns is not None else {}
    except Exception as _e:                      # noqa: BLE001
        print(_c("已知最好  读 knowledge 失败（%s: %s）"
                 % (type(_e).__name__, _e), WARN))
    _rounds, _reruns = round_stats(recs)
    _b = _budget_line()
    if _b:
        print(_b)
    # 简报：**先读这个再动手**。放在「候选」之前 —— agent 读到「共记录 N 条」
    # 之前就知道有一份 60 行的沉淀，不用通读 1400 行（wave3 实测 67% 预算在读）。
    print(_brief_line(card))
    prop = [c for c in cands["candidates"]
            if isinstance(c, dict) and c.get("status") == "proposed"]
    print("候选      待做 %d / 拟做 %d / 已判死 %d / 停滞可作父代 %d / 共记录 %d 条"
          % (len(pend), len(prop), len(cands["refuted"]),
             len(cands.get("stalled") or []), len(recs)))
    # 紧跟着「共记录 N 条」报知识层：两者是两个独立的数（本轮证据 vs 卡的历史），
    # 并排放才能一眼看出「本轮 0 条，但卡里知道 0.1824」。
    for _ln in _knowledge_lines(_know):
        print(_ln)
    # 轮次与重跑分开报：同一 tag 反复测不算多轮（P0-6）
    print("轮次      独立实验 %d 轮 / 重跑 %d 次（D4 只数前者）"
          % (len(_rounds), len(_reruns)))
    table = direction_table(cands)
    if table:
        print("方向      " + " · ".join(
            "%s %d/%d%s" % (k, v["refutes"], MAX_DIRECTION_REFUTES,
                            "（已封）" if v["exhausted"] else "")
            for k, v in sorted(table.items())))
    for prob in budget_problems(cands):
        print(_c("caveat " + prob, WARN))
    for prob in stalled_parent_problems(cands):
        print(_c("caveat " + prob, WARN))
    if recs:
        last = recs[-1]
        print("最近一次  %s %s → %s" % (last.get("ts"), last.get("tag"), last.get("decision")))
    best = {}
    _vs_task = []
    for r in recs:
        # 漏洞1：ACCEPTED_VS_TASK_BASELINE 只赢了题目基线，**不是**当前最强 ——
        # 不能混进「最强」（混进去就等于把假胜利再展示一遍）。
        if r.get("decision") == DECISION_VS_TASK_BASELINE:
            _vs_task.append(r)
            continue
        if r.get("decision", "").startswith("ACCEPTED") and r.get("decision") != "ACCEPTED_NUMERICS_PENDING_E2E":
            key = r["skv"]
            if key not in best or r["cand_ms"] < best[key]["cand_ms"]:
                best[key] = r
    for skv in sorted(best):
        r = best[skv]
        print("最强      SKV=%-7d %-14s %.4f（base %.4f，%+.1f%%）"
              % (skv, r["tag"], r["cand_ms"], r["base_ms"], r["delta_pct"]))
    if _vs_task:
        print(_c("caveat  有 %d 条记录判定 %s（只赢了题目基线，不是当前最强）——"
                 "不进「最强」列表、不可晋升；要声称打赢最强，请换当前最强作 base 重测"
                 % (len(_vs_task), DECISION_VS_TASK_BASELINE), WARN))
    runnable = [c for c in pend if not budget_problems(cands, tags={c.get("id")})]
    # A1（2026-12-03）：**「下一步」只有一个** —— 以第一行的 plan_next 为准。
    # 原来这里也打印 "下一步：" + 候选列表，与第一行的 "下一步 ablate" 打架。
    # 真臂实测：agent 读完这一屏就放弃引擎循环（scripts/moe_impl.py + /tmp/sweep.py）。
    # 但候选列表**本身是有用的信息**（哪些能跑、被预算/登记门拦住的是哪些），
    # 所以不删，改成独立标签「可跑候选」——与「下一步」分开读，不再有两个下一步。
    if runnable:
        print("\n可跑候选（%d 条，按优先级；被拦住的见上面 caveat）：" % len(runnable))
        for c in sorted(runnable, key=lambda x: x.get("priority", 99))[:3]:
            print("  [%s] %s — %s" % (c.get("priority", "-"), c.get("id"),
                                      str(c.get("hypothesis") or "")[:70]))
    # 工具清单：引擎里已有的检查器（check_means / design_space / ablate …）。
    # **能力不可见 = 没有**（REVIEW-2-WIRING-2026-12-02.md）：status 是 agent
    # 的唯一入口，这里不提它就等于不存在 —— C 臂读完「共记录 0 条」就走、
    # opt 手写 7 个脚本，根因都是这个。按当前状态只露 3–5 条（多了不看）。
    # A3（2026-12-03）：**roofline 摘要进第一屏**。
    # 真臂实测：agent 不会主动去 cat roofline.json（它决定"改什么"恰恰依赖这个），
    # 而 `status` 里原来只在工具命令的参数里出现过一次路径。
    # 若 A2 的自洽门判矛盾，把 blocked_by 也打出来 —— 别让 agent 照错的叙述动手。
    try:
        if _ns is not None:
            _rs = _ns.roofline_state(card)
            if isinstance(_rs, dict) and _rs.get("done"):
                _d = _rs.get("diag") or {}
                _ro = _d.get("roofline") if isinstance(_d.get("roofline"), dict) else {}
                _gaps = _ro.get("gaps") if isinstance(_ro.get("gaps"), dict) else {}
                _gs = " ".join("%s=%.2f" % (k, v) for k, v in _gaps.items()
                               if isinstance(v, (int, float))) if _gaps else ""
                print("口径      roofline: binding=%s limiter=%s%s%s"
                      % (_d.get("binding") or "-",
                         _rs.get("real_limiter") or "-",
                         ("  " + _gs) if _gs else "",
                         ("  confidence=" + str(_d.get("binding_confidence")))
                         if _d.get("binding_confidence") else ""))
                if _rs.get("blocked_by"):
                    print(_c("          ⛔ %s" % _rs["blocked_by"], WARN))
                if _rs.get("selfcheck") == "unknown":
                    print(_c("          (roofline 无 pmc_crosscheck，无法自洽校验)",
                             WARN))
    except Exception:                                   # noqa: BLE001
        pass

    _toolbox = _engine("toolbox")
    if _toolbox is not None:
        # **stage 与「下一步」同源**（2026-12-03 修）：
        # 原来 stage 由 `best` 算（只认 ACCEPTED、排除 NUMERICS_PENDING_E2E），
        # 「下一步」由 plan_next 算（从 knowledge 看冠军）—— 两套冠军判定，
        # 实测出现 stage=has_candidate 却推 ablate（has_champion 的工具）。
        # 现在优先按「下一步的 action」反查注册表 → 两边必然一致。
        # **以「实际显示出来的下一步」为准**（2026-12-03 真臂实测）：
        # 上面 `if runnable: print 候选列表` 这个分支不走 `_plan`，
        # 只对齐 `_plan` 仍会出现「下一步 run 候选 + 工具推 ablate」的矛盾。
        _act = (_plan or {}).get("action") if isinstance(_plan, dict) else None
        _stage_by_plan = (_toolbox.stage_for_tool(_act, None)
                          if (_act and hasattr(_toolbox, "stage_for_tool")) else None)
        # A1（2026-12-03）：**`_stage` 只由 plan 反查**，不许被 runnable 覆盖。
        # 原来 `if runnable: _stage="has_candidate"` 会盖掉 plan 给的 ablate
        # （has_champion 工具），造成「下一步 ablate + 工具推 check_means」矛盾。
        if _stage_by_plan:
            _stage = _stage_by_plan
        elif runnable:
            _stage = "has_candidate"
        else:
            _stage = ("has_champion" if best
                      else "has_candidate" if pend else "no_candidate")
        try:
            _tools_txt = _toolbox.render(card, _stage)
        except Exception as _e:                  # noqa: BLE001
            _tools_txt = ""
            print(_c("工具清单  渲染失败（%s: %s）" % (type(_e).__name__, _e), WARN))
        if _tools_txt:
            print("\n" + _tools_txt)
    if _want_json(a):
        # 机器读的摘要：调 status 的人（driver/CI）不用解析上面那些中文行。
        _json_line(_json_dumps({
            "card": card.name,
            "next": ({"action": _plan.get("action"), "reason": _plan.get("reason"),
                      "cmd": _plan.get("cmd"),
                      # 结构化阻塞（五字段：rule_id/threshold/current/
                      # how_to_satisfy/retry_hint）。P4-C 起是**契约字段**。
                      "blocked": _blocked} if _plan else None),
            "candidates": {"pending": len(pend), "proposed": len(prop),
                           "refuted": len(cands["refuted"]),
                           "stalled": len(cands.get("stalled") or [])},
            "records": {"total": len(recs), "rounds": len(_rounds),
                        "reruns": len(_reruns)},
            # 顶层也放一份（`next.blocked` 之外，status 才有「运行期阻塞」）。
            "blocked": _blocked,
            # 知识层（卡作者维护的已知最好）。**不是本轮证据**，不进上面
            # records/rounds/best 任何一项 —— 调用方要区分「本轮」与「历史」。
            "knowledge": _knowledge_json(_know),
            # 简报是**辅助材料**，不是证据：这里的行数只是「有没有 / 多长」，
            # 不进 records/rounds/best 任何一项。
            "brief": _brief_line(card),
            "directions": {k: {"refutes": v["refutes"],
                               "exhausted": bool(v["exhausted"])}
                           for k, v in sorted(table.items())},
            "best": {str(k): {"tag": r.get("tag"), "cand_ms": r.get("cand_ms"),
                              "base_ms": r.get("base_ms"),
                              "delta_pct": r.get("delta_pct")}
                     for k, r in sorted(best.items())},
        }, ensure_ascii=False))
def cmd_queue(a):
    d = load_candidates(a.card)
    done = {r["tag"] for r in read_records(a.card)}
    table = direction_table(d)
    if table:
        print("# 方向预算（证伪 %d 次封方向 ⇒ 该方向的候选一律不再受理）" % MAX_DIRECTION_REFUTES)
        for k, v in sorted(table.items()):
            print("%-26s %d/%d  %-9s %s" % (k, v["refutes"], MAX_DIRECTION_REFUTES,
                                           v["status"], v["statement"]))
        print()
    print("# 待做（按 priority）")
    for c in sorted([c for c in d["candidates"]
                     if isinstance(c, dict) and c.get("status", "pending") == "pending"],
                    key=lambda x: x.get("priority", 99)):
        mark = "已跑过" if c["id"] in done else ""
        print("%-3s %-22s [%s] %s" % (c.get("priority", "-"), c["id"],
                                      c.get("direction", "无方向"), c.get("hypothesis", "")))
        for k in ("expect", "reason", "evidence"):
            if c.get(k):
                print("      %-8s %s" % (k, c[k]))
        fails = c.get("fails") or []
        if fails:
            print("      %-8s %d/%d 次实现失败；最近：%s"
                  % ("fails", len(fails), MAX_IMPL_FAILS, fails[-1]))
        if mark:
            print("      %-8s %s" % ("note", mark))
    if d.get("stalled"):
        print("\n# 停滞（变慢但结构变了 —— 可以当父代，方向未封）")
        for r in d["stalled"]:
            print("%-22s %-28s %s" % (r["id"], r.get("what_changed", ""), r.get("reason", "")))
    if d["refuted"]:
        print("\n# 已判死（别重开；机制比结论重要）")
        for r in d["refuted"]:
            print("%-22s %-10s %s" % (r["id"], r.get("kind", "impl"), r.get("reason", "")))
    dw = done_when_problems(d)
    if dw:
        print()
        for prob in dw:
            print(_c("caveat " + prob, WARN))
    probs = budget_problems(d)
    if probs:
        print()
        for prob in probs:
            print(_c("caveat " + prob, WARN))
        if _want_json(a):
            _json_line(_json_dumps(_queue_json(d, done), ensure_ascii=False))
        return 2
    if _want_json(a):
        _json_line(_json_dumps(_queue_json(d, done), ensure_ascii=False))
    return 0
def _queue_json(d, done):
    """`queue --json` 的形状：方向预算 + 待做 + 停滞 + 已判死。"""
    def _cand(c):
        return {"id": c.get("id"), "priority": c.get("priority"),
                "direction": c.get("direction"), "status": c.get("status", "pending"),
                "variant": c.get("variant"), "expect": c.get("expect"),
                "ran": c.get("id") in done,
                "fails": len(c.get("fails") or [])}
    return {
        "directions": {k: {"refutes": v["refutes"], "status": v["status"],
                           "exhausted": bool(v["exhausted"]),
                           "statement": v["statement"]}
                       for k, v in sorted(direction_table(d).items())},
        "candidates": [_cand(c) for c in d["candidates"] if isinstance(c, dict)],
        "stalled": d.get("stalled") or [],
        "refuted": d["refuted"],
    }


# ══════════════════════════════════════════════════════════════════════
# 一次性动作子命令（原 loop_actions.py）
# ══════════════════════════════════════════════════════════════════════

_POLICY = _sibling("purpose_policy")   # P4-B：purpose 豁免的唯一判据源
VERIFY_TIMEOUT_S = 3600     # done_when 是外部命令，最长给 1 小时（跑真 bench 也够）
VERIFY_TAIL_LINES = 20      # 失败时只回显输出尾部 20 行，别把整份日志灌进上下文
def _five_tuple(card, doc, ab):
    """五元组行。实现在 engine/caliber.py 的 `FiveTuple`（口径的东西归口径管）。"""
    mod = _engine("caliber")
    if mod is None:                       # 单文件部署：没有兄弟模块
        return {}
    return mod.FiveTuple.of(card, doc, ab)
def _env_fingerprint():
    """环境指纹：复现的前提。取不到就写 unknown，不编。"""
    import json as _json
    import platform
    fp = {"python": platform.python_version(), "host": platform.node()}
    try:
        import torch
        fp["torch"] = torch.__version__
        fp["hip"] = getattr(torch.version, "hip", None)
        fp["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:                            # noqa: BLE001
        fp["torch"] = "unavailable"
    try:
        import subprocess as _sp
        r = _sp.run(["hy-smi"], capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            fp["hy_smi_head"] = " ".join(r.stdout.split())[:200]
    except Exception:                            # noqa: BLE001
        pass
    return fp
PROBE_NOTE = "probe 数字只用于探索；要下结论请用 run + claim"
def _probe_log(msg):
    """probe 的日志一律走 stderr：`--json` 时 stdout 必须只有一段 JSON。"""
    print(msg, file=sys.stderr)
def _probe_set_opt(args, opt, value):
    """把 `--opt value` 写进 argv 列表：有就替换值，没有就追加。"""
    if opt in args:
        i = args.index(opt)
        if i + 1 < len(args):
            args[i + 1] = value
        else:
            args.append(value)
    else:
        args += [opt, value]
    return args
def _probe_drop_opt(args, opt):
    """从 argv 列表里摘掉 `--opt value`（probe 自己决定 json/rounds）。"""
    out = []
    i = 0
    while i < len(args):
        if args[i] == opt:
            i += 2
            continue
        out.append(args[i])
        i += 1
    return out
def _probe_env(defaults):
    """选卡环境（与 cmd_run 同一套优先级，但不改 cmd_run）。

    优先级：OPS_GPU 环境变量 > 卡的 defaults.gpu > 7；外层若已用
    HIP_VISIBLE_DEVICES 限制进程，则把逻辑索引映射回物理卡号。
    """
    req = str(os.environ.get("OPS_GPU") or defaults.get("gpu", "7"))
    vis = (os.environ.get("HIP_VISIBLE_DEVICES")
           or os.environ.get("CUDA_VISIBLE_DEVICES"))
    if vis and req.isdigit():
        ids = [x.strip() for x in vis.split(",") if x.strip()]
        if int(req) < len(ids):
            req = ids[int(req)]
    return dict(os.environ, HIP_VISIBLE_DEVICES=str(req))
def _probe_floor(card, shape):
    """尝试算地板；算不出返回 None（**不编**）。"""
    try:
        f = _load_floor().resolve(card, shape=shape)
        v = getattr(f, "t_floor_us", None)
        return float(v) if v is not None else None
    except Exception:                        # noqa: BLE001
        return None
_PROBE_SKIP_LINE_RE = re.compile(
    r"variant=(?P<name>[^\s:：,]+)\s*跳过[:：]\s*(?P<reason>.+?)\s*$")
def _probe_skip_notes(raw, stderr):
    """收集 ab.py **主动声明**的跳过说明，返回 {变体名: 原因}。

    两个来源：JSON 里的 `skipped` 字段（顶层或每个 run），以及 stderr 的
    `variant=<name> 跳过: <reason>` 行。取不到就留空，由调用方再按 .so 判定。
    """
    notes = {}

    def _add(name, reason):
        name = str(name or "").strip()
        reason = str(reason or "").strip()
        if name and reason and name not in notes:
            notes[name] = reason

    def _take(items):
        for it in items or []:
            if isinstance(it, dict):
                _add(it.get("name") or it.get("tag") or it.get("variant"),
                     it.get("reason") or it.get("reason") or it.get("message"))
            elif isinstance(it, str):
                m = re.match(r"^\s*(.+?)\s*(?:[:：]|——)\s*(.+)$", it)
                if m:
                    _add(m.group(1), m.group(2))
                else:
                    _add(it, "ab.py 报告该变体被跳过（未给原因）")

    if isinstance(raw, dict):
        _take(raw.get("skipped"))
        for run in raw.get("runs") or []:
            if isinstance(run, dict):
                _take(run.get("skipped"))
    for line in (stderr or "").splitlines():
        m = _PROBE_SKIP_LINE_RE.search(line)
        if m:
            _add(m.group("name"), m.group("reason"))
    return notes
def _probe_hip_variants(card):
    """AST 读 <卡>/_common.py 的 `HIP_VARIANTS`：{变体名: .so 文件名}。

    只读字面量，**不执行卡片代码**（执行会 import torch / 加载 .so）。
    读不出返回空 dict（调用方退回「未返回该变体」）。
    """
    import ast
    common = Path(str(card)) / "_common.py"
    try:
        tree = ast.parse(common.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError, ValueError):
        return {}
    got = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        names = {getattr(t, "id", None) for t in node.targets}
        if "HIP_VARIANTS" not in names or not isinstance(node.value, ast.Dict):
            continue
        for k, v in zip(node.value.keys, node.value.values):
            try:
                key = str(ast.literal_eval(k))
            except (ValueError, SyntaxError):
                continue
            so = None
            if isinstance(v, (ast.Tuple, ast.List)) and v.elts:
                try:
                    so = ast.literal_eval(v.elts[0])
                except (ValueError, SyntaxError):
                    so = None
            if isinstance(so, str):
                got[key] = so
    return got
def _probe_skipped(card, variants, found, notes):
    """`请求集合 − 返回集合`，逐个给出**具体、可执行**的原因。

    判定顺序（不猜）：ab.py 自己的跳过说明 → kernels/<x>.so 是否缺失 →
    兜底「ab.py 未返回」。返回顺序与 `--variants` 一致。
    """
    hip_sos = _probe_hip_variants(card)
    out = []
    for t in variants:
        if t in found:
            continue
        reason = notes.get(t)
        if not reason:
            so = hip_sos.get(t)
            if so is None:
                # 变体名后缀（fa-rms-mr4 → mr4）只在卡里真有同名 .hip 源时才算数，
                # 免得把库变体（lightop-*）误报成「缺 .so」。
                suffix = t.rsplit("-", 1)[-1]
                if (Path(str(card)) / "kernels" / ("%s.hip" % suffix)).is_file():
                    so = "%s.so" % suffix
            if so and not (Path(str(card)) / "kernels" / so).is_file():
                reason = "kernels/%s 不存在（需先编译）" % so
        if not reason:
            reason = "ab.py 未返回该变体（可能未实现/编译失败，看 stderr）"
        out.append({"name": t, "reason": reason})
    return out
def cmd_probe(a):
    """探索性测量：一次 bench 出数，**不进账本、不走六道门、永不可 claim**。

    与 `run`（正式测量）的区别：

    ==========  ==============================  =============================
                run                             probe
    ==========  ==============================  =============================
    进账本      是（runs/loop/*.jsonl）          否（本命令不写账本）
    六道门      全走                            不走（不查候选登记/方向预算/
                                                base role/done_when/天花板）
    可 claim    可以                            永不（输出 claimable=false）
    用途        要下结论/进报告                 探索、选型、试参数
    耗时        数十秒 + 流程                   一次 bench，秒级
    ==========  ==============================  =============================

    测量仍复用卡自己的 `bench/ab.py`（与 run 相同的 argv 构造），只是把
    `--rounds` 设小（默认 3）。`--json` 时 stdout 只有一段 JSON，日志走 stderr。
    """
    card = a.card
    variants = [v.strip() for v in (a.variants or "").split(",") if v.strip()]
    if not variants:
        _probe_log("probe 需要 --variants（逗号分隔的变体名，例如 --variants a,b）")
        return 2
    if not a.shape:
        _probe_log("probe 的 --shape 不能为空（shapes.yaml 里的档位名）")
        return 2

    cands = load_candidates(card)
    d = dict(cands.get("defaults") or {})
    bench = card / d.get("bench", "bench/ab.py")
    if not bench.exists():
        _probe_log("probe 拒绝：本卡没有 A/B 适配器 %s" % bench)
        return 2

    # 复用 run 的 argv 构造：卡片自己声明 bench_args（形状/base/口径），
    # probe 只覆盖本次要测的 variants 与 shape，并把 rounds 设小。
    bench_args = [str(x) for x in (d.get("bench_args") or [])]
    # 输出路径与轮数由 probe 掌控：卡片 bench_args 里若也写了，摘掉免得覆盖。
    bench_args = _probe_drop_opt(bench_args, "--json")
    bench_args = _probe_drop_opt(bench_args, "--rounds")
    _probe_set_opt(bench_args, "--shape", str(a.shape))
    _probe_set_opt(bench_args, "--variants", ",".join(variants))
    env = _probe_env(d)

    # ab.py 的中间产物放临时目录：**不碰 runs/loop/**（那会让 probe 污染账本）。
    import tempfile
    with tempfile.TemporaryDirectory(prefix="loop-probe-") as td:
        ab_json = Path(td) / "_ab.json"
        cmd = [sys.executable, str(bench), "--json", str(ab_json),
               "--rounds", str(int(a.rounds or 3)), *bench_args]
        _probe_log("$ HIP_VISIBLE_DEVICES=%s %s"
                   % (env.get("HIP_VISIBLE_DEVICES"), " ".join(cmd)))
        # ab.py 自己也会往 stdout/stderr 打进度。probe 的 stdout 只能是那段
        # JSON，所以整份子进程输出都转过去给 stderr。
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        for stream in (proc.stdout, proc.stderr):
            if stream and stream.strip():
                _probe_log(stream.rstrip())
        rc = proc.returncode
        if not ab_json.exists():
            _probe_log("probe 失败：ab.py rc=%d（未产出 %s）" % (rc, ab_json))
            return 1
        try:
            raw = json.loads(ab_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            _probe_log("probe 失败：读不懂 ab.py 的 JSON：%s: %s" % (type(e).__name__, e))
            return 1
        # 真 ab.py 在「一个变体都没测到」时就是 rc=1，但 JSON 照样写全。
        # 不能仅凭 rc 判失败——那等于又一次静默丢变体。继续解析，rc 由结果裁决。
        if rc != 0:
            _probe_log("probe 注意：ab.py rc=%d，但已产出 JSON，按其中结果继续" % rc)
        ab_stderr = proc.stderr or ""

    # ab.py 输出契约：{"caliber": {..., "rounds": N}, "measure_mode": ...,
    #                   "runs": [{"variants": [{"tag","ms","mad",...}]}]}
    found = {}
    for run in raw.get("runs") or []:
        for v in run.get("variants") or []:
            tag = v.get("tag")
            if tag in variants and tag not in found and v.get("ms") is not None:
                found[tag] = v
    # `iters` 必须是**单轮内的真实迭代次数**（bench_fn 的 iters_per_round），
    # 不是 AB 的轮数。原实现取 `caliber.rounds`（默认 3）⇒ 交付物永远被判
    # 「iters=3 < 下限 50」而写不出来 ⇒ 五元组不完整 ⇒ can_promote 永远 False
    # （2026-12-05 实测 flash-mla：每次都说"用 --iters 50 重跑"，但 run 根本没有
    #  --iters 这个参数 —— 提示与接口自相矛盾）。
    _cal = raw.get("caliber") or {}
    # 与 `deliverable.py` / 本文件 cmd_run 的取值顺序**保持一致**：
    # `iters` 优先，再 `iters_per_round`。原先这里反着写，同一条记录两处
    # 能算出不同的 iters（交付物与账本不一致的隐患）。
    iters = int(_cal.get("iters") or _cal.get("iters_per_round")
                or _cal.get("rounds") or a.rounds or 3)
    measure_mode = (raw.get("measure_mode")
                    or ("event_isolated" if "event_isolated" in bench_args
                        else "back_to_back"))
    floor_us = _probe_floor(card, a.shape)
    # **薄不能丢信息**：请求了 N 个、只回来 M 个，剩下 N−M 个必须逐个说明
    # 为什么没回来（判定见 _probe_skipped，不靠猜）。
    skipped = _probe_skipped(card, variants, found, _probe_skip_notes(raw, ab_stderr))

    out = {
        "card": card.name,
        "shape": a.shape,
        "measure_mode": measure_mode,
        "claimable": False,
        "note": PROBE_NOTE,
        "variants": [
            {"name": t, "ms": found[t].get("ms"), "mad": found[t].get("mad"),
             "iters": iters}
            for t in variants if t in found
        ],
        "skipped": skipped,
        "floor_us": floor_us,
    }

    if _want_json(a):
        _json_line(json.dumps(out, ensure_ascii=False))
    else:
        print("probe · %s · shape=%s · mode=%s · claimable=false"
              % (out["card"], out["shape"], out["measure_mode"]))
        print("  %-28s %12s %12s %6s" % ("variant", "ms", "mad", "iters"))
        for v in out["variants"]:
            print("  %-28s %12.6f %12.6f %6d"
                  % (v["name"], float(v["ms"]),
                     float(v["mad"]) if v["mad"] is not None else float("nan"),
                     v["iters"]))
        if skipped:
            if len(skipped) == 1:
                print("跳过 1 个：%s —— %s"
                      % (skipped[0]["name"], skipped[0]["reason"]))
            else:
                print("跳过 %d 个：%s"
                      % (len(skipped),
                         "；".join("%s —— %s" % (s["name"], s["reason"])
                                   for s in skipped)))
        print("  floor: %s"
              % ("%.1f µs" % floor_us if floor_us is not None else "算不出（null）"))
        print("  note: %s" % PROBE_NOTE)

    if not out["variants"]:
        _probe_log("probe 一个都没测到：%s"
                   % "；".join("%s（%s）" % (s["name"], s["reason"])
                               for s in skipped))
        return 2
    return 0
def cmd_record(a):
    """把**agent 自己做的**实验记进账本。不判定快慢，只保证可审计。

    这是"自由迭代 + 强制留痕"：agent 用自己喜欢的方式测，
    但要想让结论成立，必须能通过 `claim` 的五项审计。
    """
    card = a.card

    def _fail(why):
        print(_c(why, WARN))
        if _want_json(a):
            _json_line(json.dumps({"ok": False, "reason": why}, ensure_ascii=False))
        return 2

    if not a.command:
        return _fail("拒绝记录：缺 --command（复跑命令）。没有复跑方式的结果不可复现，"
                     "不能进账本。")
    if not a.impl:
        return _fail("拒绝记录：缺 --impl（`<文件>:<入口>`）。复测方靠它找到实现。")
    if a.mode not in ("event_isolated", "event_batched", "end_to_end", "back_to_back"):
        return _fail("拒绝记录：--mode 必须是 event_isolated / event_batched / end_to_end / back_to_back。")
    if a.ms is None or a.ms <= 0:
        return _fail("拒绝记录：缺 --ms（实测中位耗时，毫秒）。")
    delta = None
    if a.base_ms:
        delta = (a.ms - a.base_ms) / a.base_ms * 100.0
    rec = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "card": card.name,
        "tag": a.tag,
        "skv": a.skv or 0,
        "direction": a.direction,
        "shape": {"shape": a.shape} if a.shape else {},
        "base_ms": a.base_ms, "base_mad": 0.0,
        # 纪律 3：record 的 base_ms 来自账本（没有同窗口重测）⇒ ledger，
        # 此时 Δ 只作参考、不许写进报告结论。
        "base_source": ("ledger" if a.base_ms else None),
        "cand_ms": a.ms, "mad": a.mad or 0.0,
        "delta_pct": delta,
        "decision": "RECORDED_EXTERNAL",
        "reason": "由 agent 自行测量后经 `record` 记账；快慢与合理性由 `claim` 审计",
        "measure_mode": a.mode,
        "impl": a.impl,
        "command": a.command,
        # ---- B2（2026-12-04）：与 cmd_run 同三个字段 ----
        # backend 从 impl 路径/变体名判；level 由 record 不产候选，
        # 只能 unknown（不猜层）；action 明确是 ab_test（record 就是补记一次测量）。
        "level": "unknown",
        "action": "ab_test",
        "backend": _variant_backend(card, a.tag),
        "env": _env_fingerprint(),
        "acc_ok": bool(a.max_ulp is not None and a.max_ulp <= (a.tol_ulp or 2)),
        "acc": ({"1": {"tag": a.tag, "max_ulp": a.max_ulp,
                       "cosine": a.cosine}} if a.max_ulp is not None else {}),
        "notes": a.notes,
        "recorded_by": "agent",
    }
    written = append_record(card, rec)
    print("已记账：%s / %s  %.4f ms（口径 %s）" % (card.name, a.tag, a.ms, a.mode))
    print("下一步：`loop.py -C %s claim --tag %s` 审计五项性质" % (card, a.tag))
    if _want_json(a):
        _json_line(json.dumps({
            "ok": True,
            "tag": a.tag,
            "path": _rel_to_card(written, card),
            "decision": "RECORDED_EXTERNAL",
        }, ensure_ascii=False))
    return 0
CLAIM_CHECK_KEYS = {
    "口径可 claim": "caliber",
    "可复现": "reproducible",
    "实现可定位": "impl",
    "环境已冻结": "env",
    "有精度证据": "evidence",
}
CLAIM_CHECKS = (
    # `event_batched` = 与 opbench/harness 完全同协议（每轮 event、循环外同步、
    # L2 flush 在 event 对之外）。它同样量的是 GPU 时间，可 claim；
    # 而 event_isolated（每次调用同步）会把 Python 派发算进去，两者不可混比。
    ("口径可 claim",
     lambda r: str(r.get("measure_mode")) in ("event_isolated", "event_batched"),
     "measure_mode=event_isolated / event_batched（back_to_back 永远不可 claim）"),
    ("可复现", lambda r: bool(r.get("command")),
     "记录里有完整复跑命令（--command）"),
    ("实现可定位", lambda r: bool(r.get("impl")),
     "记录里有 `<文件>:<入口>`（--impl），复测方不必猜"),
    ("环境已冻结", lambda r: isinstance(r.get("env"), dict) and bool(r.get("env"))
     and r["env"].get("torch") not in (None, "unavailable"),
     "记录里有环境指纹（torch/hip/device）"),
    ("有精度证据", lambda r: str(r.get("evidence_kind") or "") in
     ("independent_reference", "vendor_library"),
     "证据种类必须是 independent_reference / vendor_library；"
     "self-consistent-only（只有模型自写 judge）判 FAIL：无独立核验，不能声称数值正确"),
)
def cmd_claim(a):
    """审计一条记录是否满足五项性质。**任一项不过就 FAIL。**

    `--json` 输出 `{tag, found, verdict, exit_code, checks:[{key,name,passed,why}],
    reasons:[key...]}` —— 会话控制流（driver/iterate）只许读它，不再解析中文文案。
    """
    want_json = _want_json(a)
    recs = [r for r in read_records(a.card) if r.get("tag") == a.tag]
    if not recs:
        if want_json:
            _json_line(json.dumps({"tag": a.tag, "found": False, "verdict": "NO_RECORD",
                                   "exit_code": 1, "checks": [], "reasons": ["no_record"]},
                                  ensure_ascii=False))
        else:
            print(_c("没有 tag=%r 的记录 —— 先 run 或 record" % a.tag, WARN))
        return 1
    rec = recs[-1]
    # ★ P4-B（2026-12-06）：**豁免 purpose 的记录硬拒 claim**。
    # 判据只在 purpose_policy；这里不重复写 == "ablation"/"calibration"。
    # 输出与正常 FAIL 同一 JSON 契约（{tag,found,verdict,exit_code,checks,reasons}），
    # 调用方的控制流不用为它分叉。
    _pblock = ""
    if _POLICY is not None:
        _pblock = _POLICY.claim_block_reason(rec)
        if not _pblock:
            try:
                _pc = _POLICY.candidate_for_record(load_candidates(a.card), rec)
            except Exception:                            # noqa: BLE001
                _pc = None
            if _pc is not None:
                _pblock = _POLICY.claim_block_reason(_pc)
    if _pblock:
        if want_json:
            _json_line(json.dumps({
                # verdict 沿用既有契约值 FAIL：调用方按「FAIL + reasons」分流，
                # 新增一个 verdict 值等于改契约（P4-B 只加 reason，不改形状）。
                "tag": a.tag, "found": True, "verdict": "FAIL",
                "exit_code": 1, "checks": [], "reasons": ["purpose_exempt"],
                "purpose": _POLICY.purpose_of(rec) if _POLICY is not None else None,
                "why": _pblock}, ensure_ascii=False))
        else:
            print(_c("✗ 不可 claim：%s" % _pblock, WARN))
            print("（消融对照/校准复测只产出归因与认证数据；要 claim 请把它登记成 "
                  "purpose: performance 的候选并跑出新记录）")
        return 1
    checks, reasons, ok = [], [], True
    for name, fn, why in CLAIM_CHECKS:
        try:
            passed = bool(fn(rec))
        except Exception:                        # noqa: BLE001
            passed = False
        key = CLAIM_CHECK_KEYS.get(name, name)
        checks.append({"key": key, "name": name, "passed": passed, "reason": why})
        if not passed:
            reasons.append(key)
            ok = False
    # ★ 死锁2 修复（2026-12-03）：**单一真源**。
    # 原来 cmd 的 VERDICT 只由 CLAIM_CHECKS 决定，而 plan_next/claim_state/
    # promote 用的是 claim_gate —— 两份判据不同源，于是「审计 PASS，但 next 仍
    # 推 claim」（agent 重跑同一条命令永远 PASS，出不去，实测死循环）。
    # 现在 VERDICT = CLAIM_CHECKS 全过 **且** claim_gate 过；
    # gate 的 reason（caliber_incomplete / not_significant / accuracy_missing /
    # evidence_unverified）并进 reasons，人读/机器读两份输出一致。
    # CLAIM_CHECKS 保留：它给出五项**逐项可读**的细目（业主点名的五件事），
    # 但它不再单独有否决/放行权。
    try:
        _gate_ok, _gate_why = claim_gate(rec)
    except Exception as _e:                      # noqa: BLE001
        _gate_ok, _gate_why = False, ["claim_gate 跑不起来: %s" % _e]
    if not _gate_ok:
        ok = False
        for _r in _gate_why:
            if _r not in reasons:
                reasons.append(_r)
        # 五项细目里哪一项被 gate 判负：把 gate 的 reason 打进对应行的 why。
        # **不加新 check 行**：checks 的 key 集合是既有契约
        # （test_claim_gate.py::test_json_shape 钉死「五项 + stamp」），
        # 只在已有行上补说明，verdict 由 gate 决定。
        _row_explain = {
            "caliber_incomplete": ("caliber", "claim_gate：口径五问不全"),
            "not_significant": ("evidence", "claim_gate：差异不显著（significant=false）"),
            "accuracy_missing": ("evidence", "claim_gate：无精度证据（acc_ok=false）"),
            "evidence_unverified": ("evidence", "claim_gate：证据不是独立核验"),
        }
        for _r in _gate_why:
            _pair = _row_explain.get(str(_r))
            if not _pair:
                continue
            for _row in checks:
                if _row.get("key") == _pair[0]:
                    _row["gate_reason"] = _pair[1]
    # 五元组（PLAN-CALIBER-STAMP §4.2）：**不阻断 claim，但必须可见** ——
    # claim 回答「这个数能不能用」，五元组回答「它能不能进比较表」，两件事。
    try:
        stamp_problems = caliber.stamp_problems if caliber else (
            lambda doc: ["caliber.py 加载失败"])
        _bs = None
        for _cand in (getattr(a, "bench_std", None),
                      getattr(a, "card", None) and Path(a.card) / "results" / "bench_std.json"):
            if _cand and Path(_cand).is_file():
                _bs = json.loads(Path(_cand).read_text(encoding="utf-8"))
                break
        _probs = ["未找到 bench_std.json"] if _bs is None else stamp_problems(_bs)
    except Exception as e:                       # noqa: BLE001
        _probs = ["五元组检查异常: %s" % e]
    checks.append({"key": "stamp", "name": "数字五元组完整",
                   "passed": not _probs,
                   "reason": ("齐全，可进比较表" if not _probs
                           else "缺：%s —— 不阻断 claim，但不可进入比较表"
                           % "; ".join(_probs)),
                   "blocking": False})

    # ★ 性能交付门（2026-12-05 业主口径）：**交付 = 达到 roofline 指标，不是跑赢基线。**
    #
    # 真实失败（真 Claude 臂 attempt-8，2026-12-05 20:50）：性能目标已经印在
    # `loop.py next` 首屏（「达成率 41.9% / 目标 70% → 未达标，还有 1 项」），
    # agent 仍然在踩过 `must_beat` 后收工，而 `claim` 给它 **PASS** ——
    # 根因是这道门只做到「显示」，没做到「拦截」。`claim` 是「这条记录能不能
    # 算数」的唯一机器裁决，所以性能未达标必须在这里 FAIL。
    #
    # 三种放行，两条纪律：
    #   · `met` / `ceiling`  → 达标或已到物理极限，正常放行；
    #   · `unknown`          → **不拿未知当未达标**（会把缺数据的卡永久锁死），
    #                          也不拿它当达标（next 首屏文案已写明缺什么）；
    #   · `perf_targets` 不可用 → 不阻断（保持原行为，别把流程锁死）。
    #
    # ★ **没有例外开关**（业主 2026-12-05 裁定）：真臂 attempt-11 实测 agent 会
    #   读源码翻出 `--allow-short` 自己写理由绕过。我们做性能优化，交付判据就是
    #   达标/触顶；认为目标本身不可达 → 修卡内 roofline/contract（数据错就修数据），
    #   不在 claim 层开口子。
    #
    # **不新增 check 行**：`checks` 的 key 集合是既有契约（五项 + stamp，
    # test_claim_gate.py::test_json_shape 钉死）。性能结论走 `reasons`，
    # 与 claim_gate 失败的机制一致 —— verdict 由门决定，reasons 说明为什么。
    _perf_blocked, _perf_why, _perf_ev = False, "", {}
    try:
        _pt = _engine("perf_targets")
    except Exception:                                # noqa: BLE001
        _pt = None                                   # 模块加载失败 → 不阻断
    if _pt is not None:
        try:
            _perf_blocked, _perf_why, _perf_ev = _pt.gate(a.card)
        except Exception as _e:                      # noqa: BLE001
            _perf_blocked, _perf_why, _perf_ev = (
                False, "性能目标评估失败(%s)" % _e, {})
    _perf_note = ""
    if _perf_blocked:
        # **没有例外开关**：short 一律 FAIL。见上方注释（attempt-11 实证）。
        ok = False
        if "perf_target_not_met" not in reasons:
            reasons.append("perf_target_not_met")
        _perf_note = str(_perf_why)
    if want_json:
        _json_line(json.dumps({"tag": a.tag, "found": True,
                               "verdict": "PASS" if ok else "FAIL",
                               "exit_code": 0 if ok else 1,
                               "checks": checks, "reasons": reasons},
                              ensure_ascii=False))
        return 0 if ok else 1
    print("审计 %s / %s（记录时间 %s）" % (a.card.name, a.tag, rec.get("ts")))
    print("")
    for c in checks:
        print("  %s %-12s %s" % ("✓" if c["passed"] else "✗", c["name"], c["reason"]))
    print("")
    if _perf_note:
        print("  " + _c("性能交付门：%s" % _perf_note, WARN))
        print("  交付判据是 roofline 指标（带宽 / 算力 / 达成率），不是「跑赢基线」：")
        print("    · 把 next 首屏标 `short` 的项压到目标，或压到物理触顶（ceiling）；")
        print("    · **没有例外开关**：认为目标本身不可达 → 修卡内 roofline/contract"
              "（数据错就修数据），不要在 claim 层绕。")
    if ok:
        print("结论：**PASS** —— 这条结论可以进报告（五项性质齐全）")
        return 0
    print(_c("结论：**FAIL** —— 缺项不能靠文字补，补完重新 record", WARN))
    return 1
def cmd_report(a):
    # 只渲染性能实验记录：verify 记录没有 skv/cand_ms，混进来会把交付表打崩
    recs = [r for r in read_records(a.card) if "skv" in r and "cand_ms" in r]
    # ★ P4-B（2026-12-06）：豁免 purpose 的记录**硬拒进入交付表**。
    # 它们只允许跳过语言/层级门做对照/校准，不构成「快了 x%」的主张；
    # 混进 report 会让读交付表的人（和 harness）把它们当真实收益。
    _exempt = [r for r in recs
               if _POLICY is not None
               and _POLICY.is_exempt_purpose(_POLICY.purpose_of(r))]
    if _exempt:
        recs = [r for r in recs if r not in _exempt]
        print(_c("[report] 已排除 %d 条 purpose 豁免记录（ablation/calibration 的"
                 "数字不参与交付主张）" % len(_exempt), WARN))
        if not recs:
            print("（没有可交付的性能记录：豁免记录不进交付表）", flush=True)
            if _want_json(a):
                _json_line(json.dumps({"rows": [], "held": []}, ensure_ascii=False))
            return 1
    frags = _report_fragments()
    if not recs:
        print(_report_fill(frags["cr_empty"]))
        if _want_json(a):
            _json_line(json.dumps({"rows": [], "held": []}, ensure_ascii=False))
        return 1
    # 每个 (skv, tag) 取**可 claim 的记录里最快的一条**；一条都不可 claim 时
    # 才退回"最快的"（那是给 held 表展示原因用的）。
    #
    # ★ 2026-12-05：原实现只按 cand_ms 最小选，于是把一条**不可 claim** 的
    # INCONCLUSIVE（0.1955 ms）选出来，而真正满足 claim_gate 的 ACCEPTED
    # 记录（0.2262 ms）被盖住 ⇒ report 永远显示 accuracy_missing，
    # 冠军链据此判"没有可 claim 的冠军"（实测 flash-mla maxn32）。
    best = {}
    best_ok = {}
    for r in recs:
        key = (r["skv"], r["tag"])
        if key not in best or r["cand_ms"] < best[key]["cand_ms"]:
            best[key] = r
        if claim_gate(r)[0] and (key not in best_ok
                                 or r["cand_ms"] < best_ok[key]["cand_ms"]):
            best_ok[key] = r
    for key, r in best_ok.items():
        best[key] = r                      # 可 claim 的优先，哪怕不是最快
    rows, held = [], []
    for (skv, tag), r in sorted(best.items()):
        ok, reasons = claim_gate(r)
        (rows if ok or getattr(a, "all", False) else held).append((skv, tag, r, reasons))

    if rows:
        print(_report_fill(frags["cr_table"]))
        for skv, tag, r, reasons in rows:
            tail = r["decision"] if not reasons else "%s (held: %s)" % (
                r["decision"], ",".join(reasons))
            print(_report_fill(
                frags["cr_row"],
                skv=skv, tag=tag,
                base="%.4f" % r["base_ms"], cand="%.4f" % r["cand_ms"],
                delta="%+.1f%%" % r["delta_pct"],
                fm="%.2fx" % r["fm_ratio"] if r.get("fm_ratio") else "-",
                maxdiff="%.2e" % (r.get("maxdiff") or 0.0),
                tail=tail))

    if held:
        print(_report_fill(frags["cr_held"], n=len(held)))
        for skv, tag, r, reasons in held:
            print(_report_fill(frags["cr_held_item"],
                               tag=tag, skv=skv, reasons=", ".join(reasons)))
        print(_report_fill(frags["cr_help"]))
    if _want_json(a):
        def _row(t):
            skv, tag, r, reasons = t
            return {"skv": skv, "tag": tag, "decision": r.get("decision"),
                    "base_ms": r.get("base_ms"), "cand_ms": r.get("cand_ms"),
                    "delta_pct": r.get("delta_pct"), "measure_mode": r.get("measure_mode"),
                    "acc_ok": r.get("acc_ok"), "held": list(reasons or [])}
        _json_line(json.dumps({"rows": [_row(t) for t in rows],
                               "held": [_row(t) for t in held]}, ensure_ascii=False))
    return 0
def cmd_impl_broken(a):
    """实现级失败：留在 optimize 修，**不消耗方向预算**；连挂 N 次该实现判死。"""
    card = a.card
    p = card / "candidates.yaml"
    cands = load_candidates(card)
    cand = next((c for c in cands["candidates"]
                 if isinstance(c, dict) and c.get("id") == a.tag), None)
    if cand is None:
        print(_c("拒绝：%s 不在 candidates 段里（先把它写进队列，再谈失败次数）" % a.tag, WARN))
        return 2
    fails = list(cand.get("fails") or [])
    fails.append("%s %s" % (time.strftime("%Y-%m-%d"), a.reason))
    n = len(fails)
    direction = cand.get("direction")
    text = p.read_text()
    text = _set_field(text, _cand_block(text, a.tag),
                      _entry_indent(text, "candidates", a.tag), "fails", fails)
    dead = n >= MAX_IMPL_FAILS
    if dead:
        text = _to_refuted(text, a.tag, "连挂 %d 次：%s" % (n, "；".join(fails)), "impl", direction)
    _write_candidates(p, text)
    append_record(card, {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "card": card.name, "tag": a.tag,
        "direction": direction, "decision": "IMPL_BROKEN", "n": n,
        "exhausted": dead, "reason": a.reason,
    })
    if dead:
        print("%s 连挂 %d 次 ⇒ 这个实现判死（已进 refuted，kind=impl）。" % (a.tag, n))
        if direction:
            print("方向 %s 的预算**没有**被消耗 —— 换个实现重来，别换方向。" % direction)
    else:
        print("%s 记一次实现失败（%d/%d）：修实现；方向预算没动。"
              % (a.tag, n, MAX_IMPL_FAILS))
        if n + 1 >= MAX_IMPL_FAILS:
            print(_c("下一次再挂就判死这个实现。", WARN))
    return 0
def cmd_direction_refuted(a):
    """方向级失败：回 op-constrain 重定约束；证伪 N 次封方向，拒绝再受理同类候选。

    **证否需要两条独立证据**（§10.8.1，opt 的实际做法）：
      · A gather：「单 kernel −0.84%」+「端到端 +3.2%」= 两条独立口径
      · combine 融 gemm2：流量账（cost_account，0 次实验）= 结构性证据
    单一口径的「更慢」不足以否掉一个方向 —— 今天三条无效负结论就是这么来的。
    """
    card = a.card
    p = card / "candidates.yaml"
    cands = load_candidates(card)
    cand = None
    if a.tag:
        cand = next((c for c in cands["candidates"]
                     if isinstance(c, dict) and c.get("id") == a.tag), None)
    # ★ P4-B（2026-12-06）：**豁免 purpose 不消耗方向预算**。
    # 消融对照/校准复测不是「这个方向不行」的证据；拿它 direction-refuted
    # 一次就吃掉 1/2 次预算，等于用对照实验替真候选封方向（attempt-64 后门）。
    if _POLICY is not None and cand is not None and _POLICY.is_exempt_purpose(cand):
        print(_c("拒绝：%s 是 purpose=%s 豁免件（%s）—— 豁免用途不消耗方向预算，"
                 "也不参与方向证伪；证伪请用负责该方向的 performance 候选"
                 % (a.tag, _POLICY.purpose_of(cand), _POLICY.exempt_reason_of(cand)),
                 WARN))
        return 2
    dir_id = a.direction or (cand or {}).get("direction")
    if not dir_id:
        if a.tag and cand is None:
            print(_c("拒绝：%s 不在 candidates 段里，且没给 --direction" % a.tag, WARN))
        else:
            print(_c("拒绝：这个候选没声明 direction，方向预算无从计。"
                     "补 direction: 或直接给 --direction <id>", WARN))
        return 2

    # 证否要两条独立证据（§10.8.1）。放在方向解析之后：先把「方向都没声明」这类
    # 用法错误报出来，再谈证据 —— 否则错误提示会指向错的地方。
    _sd = _engine("selfdev")
    if _sd is not None:
        _evp = _sd.refutation_evidence_problems(getattr(a, "evidence", None))
        if _evp:
            for _p in _evp:
                print(_c(_p, WARN))
            return 2
    table = direction_table(cands)
    text = p.read_text()
    info = table.get(str(dir_id))
    if info is None:
        text = _add_direction(text, dir_id, statement=a.reason)
        refutes, status = 0, "open"
        print("directions 段里没有 %s，已建条目（statement 待补）" % dir_id)
    else:
        refutes, status = info["refutes"], info["status"]
    refutes += 1
    if refutes >= MAX_DIRECTION_REFUTES:
        status = "exhausted"
    _ind = _entry_indent(text, "directions", str(dir_id))
    text = _set_field(text, _item_block(text, "directions", str(dir_id)), _ind, "refutes", refutes)
    text = _set_field(text, _item_block(text, "directions", str(dir_id)), _ind, "status", status)
    if cand is not None:
        text = _to_refuted(text, a.tag, a.reason, "direction", str(dir_id))
    _write_candidates(p, text)
    append_record(card, {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "card": card.name, "tag": a.tag,
        "direction": str(dir_id), "decision": "DIRECTION_REFUTED",
        "refutes": refutes, "exhausted": refutes >= MAX_DIRECTION_REFUTES, "reason": a.reason,
        # 两证据门的原始证据随记录落账（事后能查「凭什么否的」）
        "evidence": [str(x) for x in (getattr(a, "evidence", None) or [])],
    })
    print("方向 %s 已证伪 %d/%d —— %s" % (dir_id, refutes, MAX_DIRECTION_REFUTES, a.reason))
    if refutes >= MAX_DIRECTION_REFUTES:
        print(_c("方向 %s 已封：loop.py 不再受理 direction=%s 的任何候选。"
                 "下一个候选必须来自 op-constrain 重定后的约束。" % (dir_id, dir_id), WARN))
    else:
        print("回 op-constrain：这条约束不成立，重定一个再开候选。")
    return 0
def cmd_direction_reopen(a):
    """FIX16：用**新机制证据**把 `exhausted` 方向重开（**不自动重开**）。

    ## 为什么（attempt-68 死锁）

    HIP 侧 5 个方向全 exhausted（refutes≥2）后，`budget_problems` 会拒该方向的
    **任何**候选，包括「跑过但当时判死的机制前提其实不成立」的那些。旧结论没错，
    但**前提可能过期**：PMC 显示当时的 limiter 已换、ISA 显示当时吐不出的指令族
    现在可用。没有重开通道时，agent 只能换方向——而方向已经全封，于是死锁。

    重开是**人工举证**，不是自动放行：
      · 必须 `--evidence` ≥1 条**新机制**证据（pmc/isa/profile/source/cost_account），
        判据在 `engine/deadlock.py::reopen_problems`（唯一实现）；
      · `refutes` 归零、`status: open`；
      · 旧 `DIRECTION_REFUTED` 记录**不删**（账本留痕），新记录标
        `DIRECTION_REOPENED` + 证据。
    """
    card = a.card
    p = card / "candidates.yaml"
    if not p.is_file():
        print(_c(_reject(RULE_DIRECTION_REOPEN,
                         "拒绝：%s 没有 candidates.yaml" % card), WARN))
        return 2
    cands = load_candidates(card)
    dir_id = str(getattr(a, "direction", None) or "").strip()
    if not dir_id and getattr(a, "tag", None):
        cand = next((c for c in cands["candidates"]
                     if isinstance(c, dict) and c.get("id") == a.tag), None)
        dir_id = str((cand or {}).get("direction") or "")
    if not dir_id:
        print(_c(_reject(RULE_DIRECTION_REOPEN,
                         "拒绝：必须给 `--direction <id>`（或 --tag 一个已登记候选）"), WARN))
        return 2
    _dl = _engine("deadlock")
    if _dl is None:
        print(_c(_reject(RULE_DIRECTION_REOPEN,
                         "拒绝：重开判据需要 engine/deadlock.py（唯一实现），"
                         "当前部署缺失"), WARN))
        return 2
    _ev = list(getattr(a, "evidence", None) or [])
    _probs = _dl.reopen_problems(_ev)
    if _probs:
        for _pr in _probs:
            print(_c(_reject(RULE_DIRECTION_REOPEN, "拒绝重开：" + _pr), WARN))
        print("要求：新机制证据必须**推翻旧证伪的前提**，不是「再试一次」。"
              "例：`--evidence pmc:arch_vgpr=64（旧结论按 80 判死）` "
              "`--evidence isa:runs/isa/moe.ISA 出现 v_mfma`")
        return 2
    table = direction_table(cands)
    info = table.get(str(dir_id))
    if info is None:
        print(_c(_reject(RULE_DIRECTION_REOPEN,
                         "拒绝重开：方向 %r 不在 candidates.yaml 的 directions 段里"
                         "（拼错？先用 `loop.py queue` 看 # 方向预算表）" % dir_id), WARN))
        return 2
    text = p.read_text(encoding="utf-8")
    _ind = _entry_indent(text, "directions", str(dir_id))
    _blk = _item_block(text, "directions", str(dir_id))
    if _blk is None:
        print(_c(_reject(RULE_DIRECTION_REOPEN,
                         "拒绝重开：方向 %r 的条目块定位不到（YAML 结构异常）" % dir_id),
                 WARN))
        return 2
    text = _set_field(text, _blk, _ind, "refutes", 0)
    _blk = _item_block(text, "directions", str(dir_id))
    text = _set_field(text, _blk, _ind, "status", "open")
    # 重开留痕：写进方向条目（下一次读卡的人知道它被重开过、凭什么）
    _blk = _item_block(text, "directions", str(dir_id))
    _note = "重开 %s：%s" % (time.strftime("%Y-%m-%dT%H:%M:%S"),
                             "；".join(str(x) for x in _ev))
    text = _set_field(text, _blk, _ind, "reopen_note", _note)
    _write_candidates(p, text)
    append_record(card, {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "card": card.name,
        "tag": getattr(a, "tag", None), "direction": str(dir_id),
        "decision": "DIRECTION_REOPENED",
        "previous_refutes": info.get("refutes"),
        "previous_status": info.get("status"),
        "evidence": [str(x) for x in _ev],
        "reason": str(getattr(a, "reason", "") or ""),
        "rule_id": RULE_DIRECTION_REOPEN,
    })
    print(_dl.reopen_notice(str(dir_id), _ev))
    print("下一步：`loop.py queue` 看方向表（refutes=0/open），再 run 该方向的分段候选。")
    if _want_json(a):
        _json_line(json.dumps({
            "ok": True, "action": "direction-reopen", "direction": str(dir_id),
            "previous_refutes": info.get("refutes"),
            "previous_status": info.get("status"),
            "evidence": [str(x) for x in _ev],
            "rule_id": RULE_DIRECTION_REOPEN}, ensure_ascii=False))
    return 0


def cmd_stalled(a):
    """候选变慢但结构变了：留作父代，**不耗方向预算、不封方向**。

    要求 `--what-changed` 写清结构上变了什么。没有它，「变慢」就退化成
    「试过，慢」——既违反本仓库的结论纪律，也没法被后续候选当父代复用。
    """
    card = a.card
    p = card / "candidates.yaml"
    cands = load_candidates(card)
    what_changed = str(getattr(a, "what_changed", "") or "").strip()
    if not what_changed:
        print(_c("拒绝：stalled 必须带 --what-changed（结构上变了什么）。"
                 "只写「变慢」等于「试过，慢」，既不能当父代也没法迁移。", WARN))
        return 2
    cand = None
    if a.tag:
        cand = next((c for c in cands["candidates"]
                     if isinstance(c, dict) and c.get("id") == a.tag), None)
    direction = a.direction or (cand or {}).get("direction")

    text = p.read_text()
    text = _to_stalled(text, a.tag, a.reason, what_changed, direction,
                       ratio=getattr(a, "ratio", None))
    _write_candidates(p, text)
    append_record(card, {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "card": card.name, "tag": a.tag,
        "direction": direction, "decision": "STALLED",
        "what_changed": what_changed, "reason": a.reason,
        "ratio_vs_parent": getattr(a, "ratio", None),
    })
    print("候选 %s 已记入 stalled（结构变了：%s）" % (a.tag, what_changed))
    print("  → 不耗方向预算。它可以被当成后续候选的 parent："
          "loop.py 不限制从 stalled 节点再出发。")
    if direction:
        table = direction_table(load_candidates(card))
        info = table.get(str(direction)) or {}
        print("  → 方向 %s 的计数不变（仍是 %s/%d）"
              % (direction, info.get("refutes", "?"), MAX_DIRECTION_REFUTES))
    return 0
def cmd_refute(a):
    print(_c("refute 已拆成两条（P0-3）：", WARN))
    print("  impl-broken <tag>        这次实现没写成/没跑对，留在 optimize 修，不耗方向预算")
    print("  direction-refuted <tag>  跑通了但这套攻击面不行，回 constrain 重定约束")
    return 2
def execute_done_when(cmd, card):
    """执行候选的 done_when。返回 (rc, 合并后的 stdout+stderr)。

    cwd = 仓库根（`scripts/opcheck.py` 这类共享脚本按仓库根相对路径写才对）；
    卡片目录用环境变量 `OPS_CARD` 暴露给命令，仓库根是 `OPS_REPO_ROOT`。
    超时按失败算（rc=124）——「跑不完」不能读成「通过」。
    """
    env = dict(os.environ)
    env["OPS_CARD"] = str(card)
    env["OPS_REPO_ROOT"] = str(REPO_ROOT)
    try:
        cp = subprocess.run(cmd, shell=True, cwd=str(REPO_ROOT), env=env,
                            capture_output=True, text=True, timeout=VERIFY_TIMEOUT_S)
    except subprocess.TimeoutExpired as e:
        def _s(x):
            if isinstance(x, bytes):
                return x.decode("utf-8", "replace")
            return x or ""
        return 124, ("done_when 超过 %ss 未结束：%s\n%s"
                     % (VERIFY_TIMEOUT_S, cmd, _s(e.stdout) + _s(e.stderr)))
    return cp.returncode, (cp.stdout or "") + (cp.stderr or "")
E2E_TAIL_LINES = 20
def evaluate_e2e_gate(card, cmd, variant=""):
    """执行**端到端质量门**命令。返回 (ok, info)。

    ## 它解决什么问题（A1）

    `ACCEPTED_NUMERICS_PENDING_E2E` = 「微基准数对了、端到端还没测」。
    这类记录永远停在「疑似赢了」：没有下一步、也没有任何证据能把它变成可晋升的
    判定。实测真卡冠军 impl-b 就是 PENDING_E2E，且 `plan_next` 反复推 `deliver`
    却永远转不了正（deliver 只是重跑微基准，`decide()` 仍返回 PENDING_E2E）。

    本函数是**唯一的转正执行器**：跑卡声明的 e2e 命令，rc=0 才算过。

    ## 执行口径（刻意与 `execute_done_when` 完全一致，避免第二套）
    · cwd = 仓库根（共享脚本按仓库根相对路径写才对）
    · `OPS_CARD` / `OPS_REPO_ROOT` / `OPS_VARIANT` 三个环境变量给命令用
    · 超时按失败算（rc=124）—— 「跑不完」不能读成「通过」
    · 返回的 tail 只留最后 E2E_TAIL_LINES 行（账本不该塞整份日志）

    ## 为什么 info 里要记 cmd 全文
    转正结论必须可复核：看到 `decision=ACCEPTED` 的人要能知道「它凭什么过的」。
    所以账本里存的是**命令原文 + rc + 耗时 + 输出尾部**，不是一句「已通过」。
    """
    env = dict(os.environ)
    env["OPS_CARD"] = str(card)
    env["OPS_REPO_ROOT"] = str(REPO_ROOT)
    if variant:
        env["OPS_VARIANT"] = str(variant)
    t0 = time.time()
    try:
        cp = subprocess.run(cmd, shell=True, cwd=str(REPO_ROOT), env=env,
                            capture_output=True, text=True, timeout=VERIFY_TIMEOUT_S)
        rc = cp.returncode
        out = (cp.stdout or "") + (cp.stderr or "")
    except subprocess.TimeoutExpired as e:
        def _s(x):
            return x.decode("utf-8", "replace") if isinstance(x, bytes) else (x or "")
        rc = 124
        out = "e2e 超过 %ss 未结束：%s\n%s" % (VERIFY_TIMEOUT_S, cmd,
                                            _s(e.stdout) + _s(e.stderr))
    except OSError as e:                                  # noqa: BLE001
        rc = 127
        out = "e2e 命令起不来：%s: %s" % (type(e).__name__, e)
    tail = "\n".join(str(out).splitlines()[-E2E_TAIL_LINES:])
    return rc == 0, {
        "cmd": cmd, "rc": rc, "ok": rc == 0,
        "duration_s": round(time.time() - t0, 1),
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "tail": tail,
    }
def apply_e2e_decision(decision, e2e_cmd, card, variant=""):
    """把 `ACCEPTED_NUMERICS_PENDING_E2E` 按端到端门结果转正。

    返回 `(new_decision, e2e_info, why_suffix)`：
      · 不是 PENDING_E2E、或没给命令 → 原样返回，info=None，suffix=""
        （**绝不自动转正** —— 不许把「没测」读成「过了」）
      · e2e rc=0 → ("ACCEPTED", info, "；端到端质量门通过…")
      · e2e rc≠0 → ("REJECTED_ACCURACY", info, "；端到端质量门失败…")

    抽成纯函数是为了可单测：`evaluate_e2e_gate` 会起子进程，但**判定规则**本身
    不依赖 GPU/bench，喂 `true` / `false` 就能验证三种分支。
    """
    d = str(decision or "")
    cmd = str(e2e_cmd or "").strip()
    if d != "ACCEPTED_NUMERICS_PENDING_E2E" or not cmd:
        return d, None, ""
    ok, info = evaluate_e2e_gate(card, cmd, variant=variant)
    if ok:
        # 判定名从 decisions 取（单点定义）—— 不在两处各写一遍字面量
        _dm = _engine("decisions")
        _verified = str(getattr(_dm, "E2E_VERIFIED", "ACCEPTED")) if _dm else "ACCEPTED"
        return (_verified, info,
                "；端到端质量门通过（e2e rc=0，%.1fs）—— 已转正"
                % (info.get("duration_s") or 0))
    return ("REJECTED_ACCURACY", info,
            "；**端到端质量门失败**（e2e rc=%s）—— 转正被拒" % (info.get("rc"),))
def cmd_verify(a):
    """完成判定：**只有 done_when 返回 0 才允许 adopted**。

    失败时保持原状态（不改 YAML），只回显尾部 20 行 + 记 `done_when_rc`——
    「我看日志觉得它没问题」不是通过条件。
    """
    card = a.card
    cands = load_candidates(card)
    cand = next((c for c in cands["candidates"]
                 if isinstance(c, dict) and c.get("id") == a.tag), None)
    if cand is None:
        print(_c("拒绝：%s 不在 candidates 段里（没有候选就没有完成判定可谈）" % a.tag, WARN))
        return 2
    # ★ P4-B（2026-12-06）：豁免 purpose 不得 adopted（完成判定=交付主张）。
    # 消融件/校准复测不是「可交付的改动」，把它们标成 adopted 就是绕交付门。
    if _POLICY is not None and _POLICY.is_exempt_purpose(cand):
        print(_c("拒绝 adopted：%s 是 purpose=%s 豁免件（%s）—— 豁免用途不参与"
                 "完成判定/交付主张；要 adopted 请把它登记成 purpose: performance "
                 "的候选并跑出可 claim 记录"
                 % (a.tag, _POLICY.purpose_of(cand), _POLICY.exempt_reason_of(cand)),
                 WARN))
        return 2
    cmd = str(cand.get("done_when") or "").strip()
    if not cmd:
        print(_c("拒绝：%s 没有 done_when —— 完成判定不能由模型口述。先在 candidates.yaml "
                 "给它写一条命令（写法见 auto-iteration/SKILL.md §七）" % a.tag, WARN))
        return 2

    # 主张门：adopted 是在主张「这个改动可交付」，必须有够格的记录支撑
    #
    # ★ 2026-12-05：记录里的 `tag` 是**变体名**，而 verify 的参数是**候选 id**。
    # 两者不等（如 candidates:maxn32 → variant:hip-glm-maxn32），原来只按 id 查
    # ⇒ 跑了满账本的实测也判「没有任何 run 记录」，导致 verify/adopt 对这类卡
    # 永远不可达。`run` 侧早就用 `_cid_of` 做了映射，这里补齐同一条路。
    _rec_tags = {str(a.tag), str(cand.get("variant") or a.tag)}
    recs = [r for r in read_records(card)
            if str(r.get("tag")) in _rec_tags and "cand_ms" in r]
    if recs:
        ok, reasons = claim_gate(recs[-1])
        if not ok:
            print(_c("拒绝 adopted：%s 的最新记录未达主张门槛（%s）。"
                     "用 report --all 看补齐方法；补齐后重跑 verify。"
                     % (a.tag, ", ".join(reasons)), WARN))
            return 2
    elif not getattr(a, "allow_no_record", False):
        print(_c("拒绝 adopted：%s 没有任何 run 记录 —— adopted 是「已测且够格」，"
                 "不是「我觉得行」。先 loop.py run %s。" % (a.tag, a.tag), WARN))
        return 2

    print("$ " + cmd, flush=True)
    rc, out = execute_done_when(cmd, card)
    tail = "\n".join(out.splitlines()[-VERIFY_TAIL_LINES:])
    if rc != 0:
        if tail:
            print(tail)
        print(_c("verify 失败（done_when rc=%d）：%s **保持原状态**（%s）。"
                 "完成判定没通过，不许写 adopted。"
                 % (rc, a.tag, cand.get("status") or "pending"), WARN))
        if str(cand.get("status") or "") == "adopted":
            print(_c("caveat 它现在是 adopted 但自己的 done_when 不过 —— 这条 adopted 不成立，"
                     "该降级并查为什么之前判过了。", WARN))
        append_record(card, {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "card": card.name, "tag": a.tag,
            "direction": cand.get("direction"), "decision": "VERIFY_FAILED",
            "done_when": cmd, "done_when_rc": rc,
            "status": str(cand.get("status") or "pending"),
        })
        return 1

    cur = str(cand.get("status") or "pending")
    if cur == "verified":
        # verified 是另一个终结态（知识卡/事实条目），复验通过只留记录，不改状态词
        print("%s 已是 verified；done_when 返回 0（复验通过），状态保持 verified" % a.tag)
    else:
        p = card / "candidates.yaml"
        _write_candidates(p, adopted_text(p.read_text(), a.tag))
        cur = "adopted"
        print("%s 的 done_when 返回 0 ⇒ status=adopted（完成判定由命令裁决）" % a.tag)
    append_record(card, {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "card": card.name, "tag": a.tag,
        "direction": cand.get("direction"), "decision": "VERIFIED",
        "done_when": cmd, "done_when_rc": 0, "status": cur,
    })
    return 0
def cmd_adopt(a):
    """旧名，等价于 verify：不跑命令就 adopted 的路已经关掉。"""
    print(_c("adopt 已并入 verify（同一个动作）：完成判定由 done_when 裁决，不由模型口述。", WARN))
    return cmd_verify(a)
def _cmd_toolbox(a):
    """`loop.py toolbox` —— 工具清单的唯一入口（实现在 engine/toolbox.py）。"""
    tb = _engine("toolbox")
    if tb is None:
        print(_c("toolbox 模块加载失败", WARN))
        return 2
    if getattr(a, "selfcheck", False):
        # 逐条验证：脚本存在 + `--help` 能跑。**给 agent 的命令必须条条能跑。**
        r = tb.selfcheck(getattr(a, "card", None))
        if r["ok"]:
            print("[ok] selfcheck：%d 条工具全部存在且 --help 可执行" % r["n"])
            return 0
        print("[bad] selfcheck：%d/%d 条不通：" % (len(r["bad"]), r["n"]),
              file=sys.stderr)
        for b in r["bad"]:
            print("  ✗ %-20s %s" % (b.get("id"), b.get("reason")), file=sys.stderr)
            if b.get("tail"):
                print("      %s" % b["tail"], file=sys.stderr)
        return 1
    if getattr(a, "check", False):
        try:
            tb.check()
        except AssertionError as e:
            print("toolbox: %s" % e, file=sys.stderr)
            return 1
        print("[ok] TOOLS %d 条，path 全部存在" % len(tb.TOOLS))
        return 0
    if getattr(a, "show", None):
        # 单条工具：给 MCP tool 调的（见 argparse 处的说明）。
        # 找不到 id 时 show_one 返回报错文本 → 退非 0，让调用方看得见「拼错了」。
        txt = tb.show_one(a.show, getattr(a, "card", None))
        print(txt)
        return 0 if tb.by_id(a.show) is not None else 2
    if getattr(a, "all", False):
        print(tb.detail())
        return 0
    txt = tb.render(a.card, getattr(a, "stage", None))
    print(txt if txt else "（没有可渲染的工具）")
    return 0


# ══════════════════════════════════════════════════════════════════════
# run 阶段：门（原 loop_run_gates.py）
# ══════════════════════════════════════════════════════════════════════

_POLICY = _sibling("purpose_policy")   # P4-B：purpose 豁免的唯一判据源
def _norm_scope(raw) -> str:
    """change_scope 归一（只用于比较异同）：list 拼成分号串，压连续空白。"""
    if isinstance(raw, (list, tuple)):
        return "；".join(" ".join(str(x).split()) for x in raw if str(x).strip())
    return " ".join(str(raw or "").split())


def direction_refuted_index(refuted, direction_ids=()) -> dict:
    """`direction → [refuted 条目]`（**方向级**证伪的反查索引）。

    ## 为什么必须按 direction 反查（FIX12 的核心缺陷）

    `direction-refuted` 落盘时写的是 `- id: <被证伪的那个候选 id>` + `direction: X`
    （见 yaml_edit.to_refuted）。所以方向级证伪的 id **不是方向 id**：
    op-moe-layer-l1 的条目是 `id: p2-grid-tail` / `direction: grid-tail`。

    而旧 `precheck` 只做 `refuted = {r["id"]: r}`、只按 **tag 同名**判死 —— 于是
    同一份数据在两种情况下都会出错：

      · 同方向新候选（id 不同）→ 本该「方向有历史证伪，需说明为什么不同」，
        旧实现**完全看不见**（连 caveat 都没有）；
      · id 撞上（attempt-67：候选块被 append 进 `refuted:` 段）→ 被当成
        「这个实现已判死」，而它其实既没有 kind=impl 也没有 reason。

    `direction_ids` 还收「refuted 条目的 id 本身就是某个已声明 direction id」
    的情况（把方向 id 当 tag 落账的历史数据）：此时 kind 缺省按 direction 解释，
    否则一次方向级结论会永久封死同 id 的实现。

    返回 `{direction: [entry, ...]}`；`entry` 原样保留（不改卡片数据）。
    """
    out = {}
    _dirs = {str(x) for x in (direction_ids or ()) if str(x)}
    for entry in (refuted or {}).values():
        if not isinstance(entry, dict):
            continue
        kind = str(entry.get("kind") or "").strip().lower()
        d = str(entry.get("direction") or "").strip()
        eid = str(entry.get("id") or "").strip()
        if kind == "direction":
            key = d or (eid if eid in _dirs else "")
        elif not kind and eid in _dirs:
            # 老数据：方向 id 被当成 tag 落进 refuted，且没写 kind
            key = eid
        else:
            continue
        if not key:
            continue
        out.setdefault(key, []).append(entry)
    return out


def refuted_verdicts(refuted, declared, tags, force=False, dir_table=None,
                     direction_ids=()):
    """refuted 段的**判死裁决**（唯一实现）：区分实现级与方向级证伪。

    ## 为什么（FIX12 / attempt-67 实测）

    `impl-gate32`（pending、direction=grid-tail、change_scope 明确不同于
    `p2-grid-tail` 证伪的两个 grouped GEMM grid）被拒
    「拒绝重跑 impl-gate32：实现已判死 —— 」（reason 为空），而 refuted 里
    并没有它的实现级判死记录。两个缺陷叠在一起：

    ① **命中只按 id、不看 kind**：只看 id 同名就判死，而 `direction-refuted`
       写下的条目 id 本来就是「那个被证伪的候选 id」⇒ 同方向新候选一旦
       同名/复用 id，就被当成「这个实现已判死」。
    ② **判死记录不校验机制**：attempt-67 里 agent 把候选块 append 到文件末尾，
       正好落进 `refuted:` 段（YAML 缩进错位，refuted 是最后一个顶层键）。
       引擎把这块**候选形状、reason 为空**的记录当成 `kind=impl` 判死 ⇒
       给出「实现已判死 —— 」这种既不可执行、也无法反驳的判决。

    裁决表（判据只此一份，`precheck` 不再内联）：

    | 条目形状 | 裁决 |
    |---|---|
    | `kind=impl`（含老卡 kind 缺省）且 reason 非空 | 实现级判死：拒跑；`--force` 覆盖 |
    | `kind=direction` 且 reason 非空 | **不判死**：方向预算仍由 `budget_problems` 管；change_scope 不同 → 放行 + caveat |
    | id 未命中，但候选 `direction` 有方向级证伪条目 | 同上（按方向反查，避免「同方向历史」对 agent 不可见） |
    | `kind=claim`/其它未知 kind | 保持旧行为（拒跑，`--force` 覆盖）—— 不是候选实现，避免误放 |
    | reason 为空 | 不是判据：不判死；带候选字段则指出 YAML 落错段 |

    返回 `(blocks, forced, caveats)`：`blocks` 是拒跑文案（非空即 rc=2），
    `forced` 是显式 `--force` 覆盖的 tag（下游方向预算门据此放行），
    `caveats` 是 `(tag, 文案)` —— 放行时必须打给 agent 的警告，同时按 tag
    写进账本记录（`refute_caveats`），事后能查「为什么放它进实测队列」。
    """
    blocks, caveats, forced = [], [], set()
    _max = int(getattr(_GATES, "MAX_DIRECTION_REFUTES", 2) or 2)
    _dir_ref = direction_refuted_index(refuted, direction_ids)
    for tag in list(tags or ()):
        entry = (refuted or {}).get(str(tag))
        if not isinstance(entry, dict):
            # ★ 按 id 没命中 ⇒ 再按**候选的方向**反查方向级证伪（同方向历史）。
            #   这是 attempt-67 的另一半：id 不同的同方向新候选，旧实现连
            #   「方向有历史证伪」都不告诉 agent，等于把结论藏起来。
            _cand = (declared or {}).get(str(tag)) or {}
            _d = str(_cand.get("direction") or "").strip()
            _hits = _dir_ref.get(_d) or []
            if not _hits:
                continue
            _hi = (dir_table or {}).get(_d) or {}
            # 判据只用 dir_table（与 budget_problems 同源）——同一件事不许两套阈值。
            if _hi.get("exhausted"):
                caveats.append((str(tag),
                                "caveat %s 的 direction=%s 已**封方向**（refutes=%s/%s，"
                                "历史条目 %s）—— 由 budget_problems 拒（方向预算单一实现），"
                                "不是实现级判死。换了实现也仍须先 op-constrain 重定约束。"
                                % (tag, _d, _hi.get("refutes", "?"), _max,
                                   "、".join(str(x.get("id")) for x in _hits[:3]))))
                continue
            # change_scope 对比：refuted 条目里有 scope 时才比（老数据没写就无法比，
            # 不能拿「没记录」当成「一样」或「不一样」——如实说明）。
            _cur = _norm_scope(_cand.get("change_scope"))
            _known = [(str(x.get("id")), _norm_scope(x.get("change_scope")))
                      for x in _hits if _norm_scope(x.get("change_scope"))]
            if _known:
                _same = [i for i, sc in _known if sc == _cur] if _cur else []
                if _same:
                    if not force:
                        caveats.append((str(tag),
                                        "caveat %s 的 direction=%s 有**方向级**证伪，且 "
                                        "change_scope 与已证伪对象 %s 逐一相同（%r）—— "
                                        "这次不是新候选；--force 可覆盖，但必须在报告里"
                                        "写清为什么重跑同一个改动。"
                                        % (tag, _d, "、".join(_same), _cur)))
                        continue
                    forced.add(str(tag))
                    caveats.append((str(tag),
                                    "caveat --force 重跑方向级证伪的同改动：%s" % tag))
                    continue
                _diff = "本次=%r；已证伪=%s" % (
                    _cur or "<未声明>",
                    "；".join("%s=%r" % (i, sc) for i, sc in _known[:2]))
            else:
                _diff = "已证伪条目没写 change_scope，无从比对"
            caveats.append((str(tag),
                            "caveat %s 的 direction=%s 有**方向级**历史证伪（%s）—— "
                            "不判死本次实现（kind=direction 只约束方向预算：%s/%s）。"
                            "change_scope 与已证伪对象**不同**（%s）⇒ 放行，但报告必须"
                            "写清 why different。"
                            % (tag, _d,
                               "、".join(str(x.get("id")) for x in _hits[:3]),
                               _hi.get("refutes", "?"), _max, _diff)))
            continue
        kind = str(entry.get("kind") or "impl").strip().lower() or "impl"
        why = str(entry.get("reason") or "").strip()
        if not why:
            # 没有机制 = 不是判据。「结论不能迁移、机制才能」是本仓的硬纪律，
            # 而 attempt-67 的误判正是被一条 reason 为空的记录触发的。
            _keys = candidate_only_keys(entry)
            _where = ("；该条目还带着候选字段 %s" % "/".join(_keys)) if _keys else ""
            caveats.append((str(tag),
                "caveat refuted 段里的 %s 没有 reason/mechanism%s —— 这不是判据，"
                "本次**不按判死处理**。若它是候选块被追加到了 `refuted:` 段末尾"
                "（YAML 缩进错位，refuted 是最后一个顶层键），把它移回 "
                "`candidates:` 段（或直接用 loop.py 的父命令登记）再跑。"
                % (tag, _where)))
            continue
        if kind == "direction":
            # 方向级证伪**只约束方向预算**（budget_problems），不判死同方向新实现。
            _dir = str(entry.get("direction") or "").strip()
            _cand = (declared or {}).get(str(tag)) or {}
            _scope = _norm_scope(entry.get("change_scope"))
            _cur = _norm_scope(_cand.get("change_scope"))
            if _scope and _cur and _scope == _cur:
                # change_scope 逐字相同 = 同一个改动再跑一遍，不是新候选
                if not force:
                    # kind=direction 的 block 归方向轴（gate.direction_budget）：
                    # 它不是「这个实现判死」，而是「方向已被证伪 + 改动逐字相同」，
                    # 消费方按 rule_id 归类时不该把它算成 impl 级判死。
                    blocks.append(
                        _reject(RULE_DIRECTION_BUDGET,
                                "拒绝重跑 %s：方向已证伪，且 change_scope 与已证伪对象逐一相同"
                                "（%r）—— %s" % (tag, _cur, why)))
                    continue
                forced.add(str(tag))
                caveats.append((str(tag),
                                 "caveat --force 重跑方向级证伪的同改动：%s（这次不一样"
                                 "的理由必须写进报告）" % tag))
                continue
            _info = (dir_table or {}).get(_dir) or {}
            if _info.get("exhausted"):
                # 方向预算已封：**由 budget_problems 单一实现来拒**（这里不重复判据），
                # 只提前把原因说清，免得 agent 以为是实现级判死。
                caveats.append((str(tag),
                                "caveat %s 的 direction=%s 已**封方向**（refutes=%s/%d）"
                                "—— 这条不是实现级判死，但方向预算门会拒；要么换方向，"
                                "要么按 op-constrain 重定约束后再登记新方向。"
                                % (tag, _dir or "?", _info.get("refutes", "?"), _max)))
                continue
            caveats.append((str(tag),
                "caveat %s 的 direction=%s 已有**方向级**证伪（%s）—— 方向预算按 "
                "%s/%d 计，不按实现判死、不拦本次实现。change_scope 与已证伪对象"
                "不同（本次=%r；已证伪=%r）⇒ 放行，但报告必须写清 why different。"
                % (tag, _dir or "?", str(entry.get("id") or ""),
                   _info.get("refutes", "?"), _max, _cur, _scope or "<未记录>")))
            continue
        # 实现级判死（含老卡 kind 缺省）+ claim/未知 kind：保持旧行为
        if not force:
            label = {"impl": "实现已判死", "claim": "主张已判死"}.get(kind, "已判死")
            blocks.append(_reject(RULE_IMPL_REFUTED,
                                  "拒绝重跑 %s：%s —— %s" % (tag, label, why)))
            continue
        forced.add(str(tag))
    return blocks, forced, caveats


#: refuted 条目里出现这些键 ⇒ 它是**候选块**（被追加到了 `refuted:` 段），不是判死记录。
#: 真判死记录只写 id/kind/direction/reason/mechanism/pmc_evidence/on/true。
_CANDIDATE_ONLY_KEYS = (
    "variant", "status", "priority", "action_class", "change_scope", "expect",
    "expect_basis", "expect_confidence", "means", "hypothesis", "transform",
    "legality", "precondition", "precondition_check", "cost_account",
    "expected_evidence", "precise_target_evidence", "parent_surface",
)


def candidate_only_keys(entry) -> list:
    """refuted 条目里带了几个人 candidate 专属字段（诊断 YAML 落错段用）。"""
    if not isinstance(entry, dict):
        return []
    return [k for k in _CANDIDATE_ONLY_KEYS if k in entry]


def precheck(a, ctx):
    """门·一（状态/队列/预算/天花板）：bump 轮次、任务卡守卫、analysis 模板、基线完整性、候选载入与回归校验、已证伪拒绝、瓶颈/done_when/层/预算/天花板门。"""
    # ★ 状态累积（2026-12-03）：run 一进来就 bump 轮次，**agent 不需要知道**。
    # 放在入口而不是末尾：cmd_run 有 20+ 个 early return，放末尾只覆盖成功路径。
    try:
        _cm0 = _ctxmod()
        if _cm0 is not None:
            _cm0.bump_iteration(a.card)
    except Exception as e:
        print("[warn] cmd_run: 状态累积（bump_iteration）失败，不影响本次 run："
              "%s: %s" % (type(e).__name__, e), file=sys.stderr)
    card = a.card
    _wrong = _task_target_card_warning(card)
    if _wrong:
        print(_c(_wrong, WARN), flush=True)
    # `_doc`（bench_std 内容）只在「写了交付物」那条分支里赋值；记录里回填五元组
    # 却是无条件的。不给默认值的话，`run` 不带 --bench-std 会在记账前
    # UnboundLocalError 崩掉 —— 数测出来了、账本没有，等于白跑（2026-12-02 实测）。
    # 退化成空 dict = 五元组全 None，和「缺失就写 None，不假装完整」一致。
    _doc = {}
    # 纪律 5（软校验）：--analysis 走五段式模板；缺段 → WARN 并写进记录，不拦跑。
    _analysis_probs = []
    if getattr(a, "analysis", None):
        _sd_mod0 = _engine("selfdev")
        if _sd_mod0 is not None:
            _analysis_probs = _sd_mod0.template_problems(a.analysis, "analysis")
        if _analysis_probs:
            print(_c("analysis 模板缺段（软校验，已写进记录）："
                     + "；".join(_analysis_probs), WARN))
    _okb, _whyb = check_baseline_integrity(card)
    if not _okb:
        print(_c(_whyb, WARN))
        return 2
    cands = load_candidates(card)
    refuted = {r["id"]: r for r in cands["refuted"]}
    declared = {c.get("id"): c for c in cands["candidates"] if isinstance(c, dict)}
    # 老卡兜底：已存在的 calibration 候选缺 class → 运行时回填（归因门需要）
    _bf = _backfill_calibration_classes(cands, declared, a.tags)
    if _bf:
        print("[calibration] 已为老条目补 class（归因门需要）：%s" % "、".join(_bf),
              flush=True)
    # ---- P4-B（2026-12-06）：purpose 豁免的**显式登记 + 交付硬拒** ----
    #
    # 背景（attempt-64）：agent 发现「消融件不受层/语言门约束」，随后把想做的
    # 实现挂到 purpose=ablation/calibration 上绕门，还让这些记录进 claim/promote
    # /冠军链。豁免只允许发生在**语言/层级**两轴；证据与主张面一个口子都没有。
    #
    # 这里做两件事（判据全部来自 engine/purpose_policy.py，不在这里重写）：
    #   ① 把 purpose/exempt_reason **强制打给 agent**（它必须知道这次记录不可主张）；
    #   ② 带交付类参数（--bench-std/--deliver/--report/--e2e/--promote-to-card）
    #      一律拒跑 —— 豁免件不进 bench_std 可 claim 列表、不写 best。
    _exempt_tags = []
    if _POLICY is not None:
        for _t in list(a.tags or ()):
            _cc = _POLICY.candidate_by_tag(cands, _t)
            if _cc is None:
                continue
            if _POLICY.is_exempt_purpose(_cc):
                _exempt_tags.append(str(_t))
                print(_POLICY.run_exempt_notice(str(_t), _cc), flush=True)
        if _exempt_tags:
            _deliv = [k for k in _POLICY.DELIVERY_ARGS
                      if getattr(a, k, None) not in (None, False, "", [])]
            _denied = _POLICY.delivery_denied(_exempt_tags, declared, _deliv)
            if _denied:
                _why = _POLICY.delivery_block_reason(_exempt_tags, declared)
                if not _why:
                    _why = ("purpose=calibration 的认证复测不允许这些交付参数："
                            "它们会写 best/主张（report/e2e/promote-to-card）；"
                            "认证数字只能走 bench_std 且会被对账成不可 claim")
                print(_c(_reject(RULE_PURPOSE_EXEMPT, "拒绝跑：" + _why + "（本次带了 %s）")
                         % "、".join("--" + k.replace("_", "-") for k in _denied),
                         WARN))
                return 2
            if _deliv:
                _note = _POLICY.delivery_notice(_exempt_tags, declared)
                if _note:
                    print(_note, flush=True)
    # ---- FIX16（attempt-68 死锁）：诊断通道准入 ----
    #
    # `--diagnostic` 是「强制 HIP 卡上 Triton 候选只产诊断数」的唯一合法入口。
    # 准入判据在 engine/deadlock.py（purpose: calibration + diagnostic_only: true，
    # 两条缺一不可）—— 这里只消费，不重写（否则又是一份会漂移的判据）。
    _diag_mode = bool(getattr(a, "diagnostic", False))
    if _diag_mode:
        _dl = _engine("deadlock")
        if _dl is None:
            print(_c(_reject(RULE_DIAGNOSTIC,
                             "拒绝跑：--diagnostic 需要 engine/deadlock.py"
                             "（诊断通道判据的唯一实现），当前部署缺失"), WARN))
            return 2
        _denied = _dl.diagnostic_arg_problems(
            [k for k in _dl.DIAGNOSTIC_DENIED_ARGS
             if getattr(a, k, None) not in (None, False, "", [])])
        if _denied:
            print(_c(_reject(RULE_DIAGNOSTIC,
                             "拒绝跑：--diagnostic 只产诊断数，不允许交付类参数"
                             "（本次带了 %s）—— 诊断件的数字不进 claim/bench_std/"
                             "best；要交付请走正常 purpose: performance 候选"
                             % "、".join("--" + k.replace("_", "-") for k in _denied)),
                     WARN))
            return 2
        for _t in list(a.tags or ()):
            _c0 = _POLICY.candidate_by_tag(cands, _t) if _POLICY is not None else None
            if _c0 is None:
                _c0 = declared.get(str(_t))
            _prob = _dl.diagnostic_problems(_c0)
            if _prob:
                print(_c(_reject(RULE_DIAGNOSTIC,
                                 "拒绝跑 %s：%s" % (_t, _prob)), WARN))
                return 2
            print(_dl.diagnostic_notice(str(_t), _c0), flush=True)
        ctx["diagnostic"] = True
    elif _POLICY is not None and any(
            declared.get(str(t)) is not None
            and declared[str(t)].get("diagnostic_only") is True
            for t in (a.tags or ())):
        # 反向护栏：写了 diagnostic_only 却忘了 --diagnostic → 拒跑，
        # 否则这条候选会被当成**正常候选**进 claim/冠军链（后门）。
        print(_c(_reject(RULE_DIAGNOSTIC,
                         "拒绝跑：候选声明了 `diagnostic_only: true`，但命令没带 "
                         "`--diagnostic` —— 诊断件不能走正常交付通道（它会被当收益）"),
                 WARN))
        return 2
    # ---- FIX12（2026-12-06）：方向级证伪 ≠ 实现级判死 ----
    #
    # attempt-67 实测：`impl-gate32`（pending、direction=grid-tail、change_scope
    # 明确不同于 p2-grid-tail 证伪的 grouped GEMM grid）被拒「实现已判死 —— 」
    # （reason 为空）。两个缺陷叠加：
    #   ① 命中只按 id、不看 kind：`direction-refuted` 落盘 id 是「被证伪的候选 id」，
    #      方向级结论被当实现级判死；id 不同的同方向新候选则连 caveat 都看不到；
    #   ② 不校验机制：候选块被 append 到 `refuted:` 段（YAML 末键）→ 空 reason 的
    #      候选形状记录被当成 kind=impl 判死。
    # 裁决收敛到 `refuted_verdicts()`（判据只此一份，见本文件上方函数 docstring）。
    _dir_table = {}
    try:
        _dir_table = {str(d.get("id")): d for d in (cands.get("directions") or [])
                      if isinstance(d, dict)}
    except Exception:                                    # noqa: BLE001
        _dir_table = {}
    _dir_ids = set(_dir_table)
    _rblocks, _rforced, _rcaveats = refuted_verdicts(
        refuted, declared, list(a.tags or ()), force=bool(getattr(a, "force", False)),
        dir_table=_dir_table, direction_ids=_dir_ids)
    if _rblocks:
        for _b in _rblocks:
            print(_c(_b, WARN))
        if not getattr(a, "force", False):
            print("（确实有理由就加 --force，并在记录里写清楚为什么这次不一样）")
        return 2
    for _tag, _msg in _rcaveats:
        print(_c(_msg, WARN))
    # FIX12 接线：caveat 按 tag 落进 ctx，记录阶段写 refute_caveats（事后可审计
    # 「为什么放这条进实测队列」）；forced 供下游方向预算门放行。
    try:
        ctx["refute_caveats"] = {}
        for _tag, _msg in _rcaveats:
            ctx["refute_caveats"].setdefault(str(_tag), []).append(str(_msg))
        ctx["forced"] = set(_rforced)
    except Exception:                                    # noqa: BLE001
        pass
    forced = set(_rforced)
    for tag in a.tags:
        if tag in refuted or tag in forced:
            # 判死/放行已在 refuted_verdicts() 里裁决；这里只做「不在队列」的后续分支。
            if tag in forced:
                continue
        elif tag not in declared:
            _added = _autosynth_known_variants(card, cands, declared, [tag], refuted)
            if _added:
                print("[calibration] %s 是卡的**已注册变体**（_common.py::VARIANTS），"
                      "但不在 candidates.yaml 队列里 → 本次已按 **calibration** 自动登记："
                      "不声称优化收益、不消耗方向预算（与 bootstrap 的 baseline-ref 同口径）。"
                      "要把它当优化候选，仍需正式写进 candidates.yaml。"
                      % "、".join(_added), flush=True)
                continue
            print(_c(_reject(RULE_OUT_OF_QUEUE,
                             "拒绝跑 %s：不在 candidates.yaml 的队列里。先把它写进队列"
                             "（带 direction + expect），再跑 —— 没登记的实验记账无从谈起。"
                             % tag), WARN))
            return 2
    # 第 3 步（定位瓶颈）没做 ⇒ 拒跑。这是 6 步循环里唯一原本零机检的一步，
    # 不拦的话 agent 可以直接列候选改代码，跳过「卡在算力还是内存」的判断。
    for prob in bottleneck_problems(cands, tags=set(a.tags), card=card):
        print(_c(_reject(RULE_BOTTLENECK, "拒绝跑：" + prob), WARN))
        return 2
    # 已 adopted 但没写 done_when ⇒ 它的「完成」没有任何外部裁决点，不许再跑
    for prob in done_when_problems(cands, tags=set(a.tags)):
        print(_c(_reject(RULE_DONE_WHEN, "拒绝跑：" + prob), WARN))
        return 2
    # 方向预算不可计 / 已封 ⇒ 这个 tag 的「2 次封方向」约束保护不到它，fail-closed
    # ★ 强制晋升门（2026-12-04）：已判走完的层不许再跑；该换语言就换语言。
    #
    # 为什么必须硬拦：真 arm 实测——引擎给 10 次 P0 指令，Claude 一次没做，
    # 自己在 P2 上调参。靠「建议」永远摸不到 P0/P4。
    #
    # ★ 2026-12-05：**只写交付物 / 只复测已 adopted 候选**不算新探索，不受层门约束。
    #   实测死锁：flash-mla 的 maxn32 被 adopt 后 P2 池空、路由升到 P3，
    #   于是连「带上 --bench-std 把五元组补进账本」这一步都被拒 ——
    #   而没有交付物 ⇒ 五元组不完整 ⇒ can_promote 永远 False ⇒ 冠军链断死。
    #   取交付物是**把已有实测记全**，不产生新结论，也不消耗任何方向预算。
    _esc = _engine("escalation")
    _deliver_only = bool(getattr(a, "bench_std", None) or getattr(a, "deliver", None))
    _adopted = {t for t in a.tags
                if str((declared.get(t) or {}).get("status") or "") == "adopted"}
    _esc_tags = (set(a.tags) - forced) - (_adopted if _deliver_only else set())
    if _esc is not None:
        for _t in _esc_tags:
            for _p in _esc.gate_problems(card, str(_t)):
                # 晋升门两个轴分属不同规则：语言轴有自己的 rule_id（gate.language，
                # 与 blocked.py 目录 / hooks 同一名字），P 轴（强制晋升/跳级）用
                # gate.escalation。按文本前缀判，判据单一实现留在 escalation.py。
                _rid = (RULE_LANGUAGE if "【语言轴" in str(_p)
                        else RULE_ESCALATION)
                print(_c(_reject(_rid, "拒绝跑：" + _p), WARN))
                return 2
    if _deliver_only and _adopted:
        print("[gate] %s 已是 adopted 且本次只取交付物（--bench-std/--deliver）"
              "⇒ 不受层门约束：补账不产生新结论" % "、".join(sorted(_adopted)),
              flush=True)
    # ★ FIX16（attempt-68 死锁）：**诊断通道不占方向预算**。
    #   死锁的卡上，非 HIP 候选的 direction 往往正是已封方向（它就是想验证那条
    #   被判死的路）—— 方向预算门会把诊断通道一并堵死。诊断轮不产 claim、
    #   不写 best、不消耗 refute（purpose=calibration 已在 purpose_policy 收口），
    #   所以它「不属于方向探索」，可以排除在预算计次之外。
    #   **只对 `--diagnostic` + 合法诊断候选生效**，普通 run 的预算语义不变。
    _budget_tags = set(a.tags) - forced
    if ctx.get("diagnostic"):
        _diag_exempt = {str(t) for t in (a.tags or ())
                        if str((declared.get(str(t)) or {}).get("purpose") or "")
                        == "calibration"
                        and (declared.get(str(t)) or {}).get("diagnostic_only") is True}
        if _diag_exempt:
            _budget_tags -= _diag_exempt
            print("[%s] 诊断通道：%s 不占方向预算（不产 claim/不写 best/不计 refute）"
                  % (RULE_DIAGNOSTIC, "、".join(sorted(_diag_exempt))), flush=True)
    for prob in budget_problems(cands, tags=_budget_tags):
        print(_c(_reject(RULE_DIRECTION_BUDGET, "拒绝跑：" + prob), WARN))
        return 2
    if forced:
        print(_c("caveat --force 重跑已判死项：%s（这次不一样的理由必须写进记录）"
                 % ", ".join(sorted(forced)), WARN))

    # 天花板约束：卡里有 roofline 判定时，候选的动作类必须落在允许集合内。
    # 这一步此前是断的——allowed_actions 只有提示语，没有读取和拦截，
    # 于是越界的改法照样能跑，薄约束在最后一步漏了。
    allowed, bound = load_allowed_actions(card)
    if allowed is not None:
        offenders, undeclared = _ceiling_action_problems(declared, a.tags, allowed)
        if offenders:
            for tag, cls in offenders:
                print(_c(_reject(RULE_ACTION_CLASS,
                                 "拒绝跑 %s：动作类 %r 不在允许集合 %s 内"
                                 % (tag, cls, sorted(allowed))), WARN))
            print("原因：本卡 roofline 判定天花板为 %r ⇒ 只有 %s 类改动可能有效。"
                  % (bound, sorted(allowed)))
            print("要越界请先改 roofline.json 的 bound（需附新的推导），"
                  "或在候选里把 action_class 改成允许集合内的值。")
            return 2
        # calibration 候选豁免 action_class（helper 内已处理）；
        # P0 换库候选同样豁免（库自带实现栈，动作类模型不适用）。
        if undeclared:
            # **拦，不是警告**。不声明 action_class 就等于绕过了天花板约束，
            # 而"绕过"和"没约束"在结果上无法区分——那条约束就等于不存在。
            # 原实现只打 caveat 然后放行（测试名也写着 warns_but_does_not_block），
            # 那是把"没填"当成"不需要填"。
            # ── P6（2026-12-05）：给可照抄的 YAML，不只是「补 action_class」──
            #
            # 实测 attempt-52：这道门拒了之后，agent 不知道 action_class 该填什么
            # 值、从哪个集合里选（消息里只有 `sorted(allowed)` 的列表，没有语义）。
            # 补三件事：① 当前 bound 允许哪些值；② 每个值大概对应什么改动；
            # ③ 可直接复制的 YAML 片段。
            _hint = {
                "reduce-flops": "减少计算量（融合消除重复计算、剪枝）",
                "reduce-bytes": "减少访存量（融合省中间张量、原地复用）",
                "improve-locality": "改善局部性（LDS 复用、swizzle、预转置）",
                "raise-concurrency": "提高并发（更多 CTA 驻留、占满 CU）",
                "raise-issue-rate": "提高发射率（减少依赖链、双缓冲）",
                "pipeline-depth": "加深流水（多 stage 预取）",
                "reuse-across-iter": "跨迭代复用（persistent kernel、workspace 缓存）",
                "precision-drop": "降精度（契约允许时）",
            }
            _opts = "\n".join(
                "      %-22s # %s" % (a, _hint.get(a, "（见 docs）"))
                for a in sorted(allowed))
            print(_c(_reject(RULE_ACTION_CLASS,
                             "拒绝跑 %s：未声明 action_class，天花板约束无法生效。\n"
                             "  bound=%r 允许这些值：\n%s\n"
                             "  照抄这个形状（选**一个**最贴近本候选的）：\n"
                             "    - id: %s\n"
                             "      action_class: %s\n"
                             "  不声明 = 绕过天花板约束，而「绕过」和「没约束」在结果上"
                             "无法区分 —— 那条约束就等于不存在。"
                             % (", ".join(undeclared), bound, _opts,
                                undeclared[0], sorted(allowed)[0])), WARN))
            return 2
    ctx.update({
        'card': card,
        '_analysis_probs': _analysis_probs,
        '_doc': _doc,
        'cands': cands,
        'refuted': refuted,
        'declared': declared,
        'forced': forced,
        'bound': bound,
        'exempt_tags': _exempt_tags,
    })
    return None
def resolve_base(a, ctx):
    """门·二（base 角色/自测/冠军/自研预检）+ 测量计划：base 解析与注入、自比/冠军重测守卫、校准角色、bench 适配器、selfdev 预检、变体映射、bench 参数、GPU/env/命令构造。"""
    card = ctx['card']
    cands = ctx['cands']
    declared = ctx['declared']
    refuted = ctx['refuted']
    forced = ctx['forced']
    # ---- P0-2：基线角色校验
    # variants.yaml 里 correctness_only 的变体写着「不得用于性能对比：
    # 它是未优化的参考实现，打赢它没有工程意义」，而 loop.py 一个字不读。
    # R0 是靠 candidates.yaml 手写 --base lightop-fused 才躲过这条。
    d = dict(cands["defaults"])
    # ---- 漏洞1 修复：base 由引擎定，默认取 knowledge 当前最强 ----
    # 2026-12-02 真跑证据：agent 用题面基线 lightop（0.589 ms）当分母判 ACCEPTED
    # −68%，实际比当前最强 impl-a（0.1824 ms）慢 2.4%。**base 不能由 agent 选**：
    # 不指定时引擎从 knowledge/best_known.json 取当前最强；显式 --base-impl
    # 允许覆盖，但 provenance 记 agent-override，且 ACCEPTED 会降级。
    # 晋升链（runs/loop/base.json）仍然优先：它是引擎自己 claim PASS 后写下的
    # 当前最强，换会话也不会丢。
    try:
        _base_res = _resolve_run_base(card, d,
                                      explicit=getattr(a, "base_impl", None),
                                      promoted=_read_promoted_base(card))
    except BaseContractError as _e:
        print(_c(_reject(RULE_BASE_ROLE, "拒绝跑：%s" % _e), WARN))
        return 2
    _inj_ok, _inj_why = _apply_base_to_defaults(d, _base_res)
    if not _inj_ok:
        print(_c("caveat：" + _inj_why, WARN))
    if _base_res.get("provenance") == BASE_PROVENANCE_PROMOTED:
        print(_c("基线晋升：本轮以 %s 为参照（runs/loop/base.json）"
                 % _base_res.get("base"), WARN))
    elif _base_res.get("provenance") == BASE_PROVENANCE_OVERRIDE:
        print(_c("base 覆盖：--base-impl=%s（agent-override）—— base 不是当前最强时 "
                 "ACCEPTED 会降级成 %s"
                 % (_base_res.get("base"), DECISION_VS_TASK_BASELINE), WARN))
    print("base：%s（provenance=%s）—— %s"
          % (_base_res.get("base") or "未定", _base_res.get("provenance"),
             _base_res.get("reason") or ""), flush=True)
    # 自己跟自己比 = 必然 INCONCLUSIVE（真臂 attempt-13 实测）
    _selfcmp = _self_compare_problem(a.tags, _base_res.get("base"),
                                     getattr(a, "base_impl", None))
    if _selfcmp:
        print(_c(_reject(RULE_SELF_COMPARE, "拒绝跑：" + _selfcmp), WARN))
        return 2
    # ★ champion 重测守卫（换弱 base 也不行）
    _promoted = _read_promoted_base(card) or {}
    _champ_tag = str(_promoted.get("base") or "")
    # ★ FIX7（2026-12-06）：冠军 e2e 转正（`run <champion> --e2e …`）不是「重测
    #   冠军声称新收益」，而是 next 给出的唯一转正路径（PENDING_E2E → ACCEPTED）。
    #   不豁免 ⇒ 引擎拒掉自己给的指令，冠军永久无法转正（attempt-66 实测）。
    _champ_prob = _champion_remeasure_problem(
        a.tags, declared, _champ_tag, force=bool(getattr(a, "force", False)),
        e2e=getattr(a, "e2e", None),
        recalibrate=bool(getattr(a, "recalibrate", False)))
    if _champ_prob:
        print(_c(_reject(RULE_CHAMPION_REMEASURE, "拒绝跑：" + _champ_prob), WARN))
        return 2
    _calib = bool(a.tags) and all(
        (declared.get(t) or {}).get("purpose") == "calibration" for t in a.tags)
    _check_base_role(card, d, calibration=_calib)

    bench = card / d.get("bench", "bench/ab.py")
    if not bench.exists():
        print(_c(_reject(RULE_BENCH_ADAPTER,
                         "拒绝跑：本卡没有 A/B 适配器 %s（卡片需自带 `bench/ab.py`，"
                         "契约见本文件 ADAPTER_AB）。"
                         "改用卡片自己的 bench/opcheck 命令跑，再用 `impl-broken` / "
                         "`direction-refuted` 记账。"
                         % bench), WARN))
        return 2
    # ---- 自研层纪律前置校验（吸收纪律 1/2/4 + §10.5 四字段）
    # cost_account 判负的候选在这里就被判 refuted，**不消耗实验轮次**。
    _sd_problems, _sd_derived, _sd_refuted = _selfdev_precheck(
        card, cands, list(a.tags), forced)
    if _sd_problems:
        for _p in _sd_problems:
            # 自研层纪律里 cost_account 有自己的规则号（blocked.py 同名），
            # 其余（fusion 五问 / change_scope / 字段完整性）归 gate.selfdev。
            _rid = (RULE_COST_ACCOUNT if "cost_account" in str(_p)
                    else RULE_SELFDEV)
            print(_c(_reject(_rid, "拒绝跑：" + _p), WARN))
        return 2
    if _sd_refuted:
        print(_c(_reject(RULE_COST_ACCOUNT,
                         "本批含 cost_account 判负项：已判 refuted，未跑实验。"), WARN))
        return 2
    # skv 是 sparse-mla 的扫描维度，不是所有卡的必需项。
    # 没声明 sweep 的卡（rmsnorm 等）用 [None]，适配器自己输出 skv: 0 占位。
    skv = a.skv or d.get("skv") or ([] if d.get("no_sweep") else [32768]) or [None]
    ab_json = db_dir(card) / "_ab.json"
    # bench 参数必须由卡片自己声明，不能硬编码某一个卡的形状。
    # 原先这里写死了 --s/--topk/--nvalid/--heads/--skv（sparse-mla 的形状），
    # 结果 rmsnorm 的 ab.py 直接报 `ambiguous option: --s`——每张卡都被
    # 按 sparse-mla 的口径调用。loop.py 是从单卡演化来的，这层没抽象出来。
    bench_args = d.get("bench_args")
    if bench_args is None:
        # 没声明就退回旧行为（sparse-mla 兼容），但显式打印出来
        bench_args = ["--s", str(a.s or d.get("s", 128)),
                      "--topk", str(a.topk or d.get("topk", 2048)),
                      "--nvalid", str(a.nvalid or d.get("nvalid", 2000)),
                      "--heads", str(a.heads or d.get("heads", 64)),
                      "--skv", *[str(x) for x in skv]]
        print("note: candidates.yaml 未声明 bench_args，退回 sparse-mla 默认参数"
              "（其他卡应在 defaults.bench_args 里声明自己的）", flush=True)
    else:
        bench_args = [str(x) for x in bench_args]
        if a.s is not None:
            bench_args += ["--s", str(a.s)]
    # **前置检查被跳过时，这次数字不能写进 atlas。**
    # 2026-12-01 端到端实测：8 张卡 HCU 73–100%，只能 --skip-preflight 跑通管道，
    # 结果 t_actual_us 照样被写进 atlas 卡（争抢窗口的数被当成实测）。
    # 这里把它记进 record，并由 sync_atlas_measurement 拒绝；别的判定不受影响。
    _skip_pf = "--skip-preflight" in bench_args
    # tag（候选 id）≠ variant（已实现的变体名）。原先直接把 tag 当位置参数传给
    # ab.py，而 ab.py 只认 --variants。候选应声明它对应哪个变体。
    vmap = {}
    _by_variant = {}          # 变体名 → 候选 id（反查）
    for c in cands["candidates"]:
        if isinstance(c, dict) and c.get("variant"):
            vmap[c.get("id")] = str(c["variant"])
            _by_variant.setdefault(str(c["variant"]), c.get("id"))
    # ★ 2026-12-05：**变体名也当合法入口**。
    # `run hip-glm-maxn32` 传的是变体名，而 vmap 只按候选 id 建索引
    # ⇒ 报「候选 hip-glm-maxn32 没声明 variant」（实测 op-flash-mla 交付报告）。
    # 候选 id ≠ 变体名是常态，两个方向都该认。
    tags = list(a.tags)
    for _i, _t in enumerate(tags):
        if _t not in vmap and _t in _by_variant:
            tags[_i] = _by_variant[_t]
    a.tags = tags
    unmapped = [t for t in tags if t not in vmap]
    if unmapped:
        print(_c(_reject(RULE_VARIANT_MAPPING,
                         "拒绝跑：候选 %s 没声明 variant（候选 id ≠ 变体名，"
                         "在 candidates.yaml 里加 `variant: <已实现的变体名>`）"
                         % ",".join(unmapped)), WARN))
        return 2
    variants_arg = ",".join(vmap[t] for t in tags)
    # 变体名 → 候选 id。**只登记本次要跑的 tag**：同一变体可能被多个候选复用
    # （fuse-residual 与 inplace-residual 都指向 fused-3pass-triton），
    # 若按整个 vmap 反查，字典后写者覆盖前者，跑 A 会记成 B 的预期收益。
    _v2c_run = {}
    for _t in tags:
        _prev = _v2c_run.get(vmap[_t])
        if _prev is not None and _prev != _t:
            print(_c("警告：变体 %s 同时被候选 %s 与 %s 指向，本次只跑 %s，"
                     "record 归因按后者，语义可疑——建议一次只跑一个共享变体的候选。"
                     % (vmap[_t], _prev, _t, _t), WARN), flush=True)
        _v2c_run[vmap[_t]] = _t
    # _V2C 真源赋值留在门面 cmd_run（保持 loop._V2C 可观察状态与旧实现一致）
    # `--rounds` 只能出现一次。CLI 显式传的赢：摘掉卡里的，再把自己的放前面。
    # 都不传时才回落到 3（和原来 argparse 默认一致）。
    # probe 那条路径早就用 _probe_drop_opt 处理过（2026-11-xx），run 这条漏了。
    _explicit_rounds = a.rounds is not None
    if _explicit_rounds:
        _dropped = _probe_drop_opt(bench_args, "--rounds")
        if _dropped != bench_args:
            print(_c("note：卡的 bench_args 里也有 --rounds，已按命令行传的 %d 覆盖"
                     % a.rounds, WARN), flush=True)
        bench_args = _dropped
    cmd = [sys.executable, str(bench),
           "--json", str(ab_json), "--rounds", str(a.rounds if _explicit_rounds else 3),
           *bench_args]
    if "--variants" not in bench_args:
        cmd += ["--variants", variants_arg]
    # 选一张空闲卡：不设 HIP_VISIBLE_DEVICES 会默认落到卡 0，
    # 而卡 0 常常被别人的大任务占满（实测 "0 bytes free"）。
    # **优先级：OPS_GPU 环境变量 > 卡的 defaults.gpu > 7**。
    # 环境变量优先是刻意的：评测/多任务并行时由外层调度器分配卡
    # （实测 2026-11-27：卡里写死 gpu: 7，会把并行实验全赶到卡 7，
    #  外层怎么绑卡都没用，跨臂对照直接混进卡差）。
    _req = str(os.environ.get("OPS_GPU") or d.get("gpu") or _least_loaded_gpu())
    # 逻辑索引 → 物理卡：外层若已用 HIP_VISIBLE_DEVICES 把进程限制到一张卡，
    # 模型看到的设备号是 0。直接把 0 写回 HIP_VISIBLE_DEVICES 会选中**物理卡 0**
    # （实测 2026-11-27：C 臂自己加 OPS_GPU=0，而它的进程可见的是物理卡 1，
    #  一跑就会落到 A 臂的卡上，跨臂污染）。
    _vis = os.environ.get("HIP_VISIBLE_DEVICES") or os.environ.get("CUDA_VISIBLE_DEVICES")
    if _vis and _req.isdigit():
        _ids = [x.strip() for x in _vis.split(",") if x.strip()]
        if int(_req) < len(_ids):
            _req = _ids[int(_req)]
    gpu = _req
    env = dict(os.environ, HIP_VISIBLE_DEVICES=gpu)
    print("$ HIP_VISIBLE_DEVICES=%s %s" % (gpu, " ".join(cmd)), flush=True)
    ctx.update({
        'd': d,
        '_base_res': _base_res,
        '_skip_pf': _skip_pf,
        'bench': bench,
        'skv': skv,
        'ab_json': ab_json,
        'cmd': cmd,
        'gpu': gpu,
        'env': env,
        'vmap': vmap,
        'tags': tags,
        '_v2c_run': _v2c_run,
    })
    return None


# ══════════════════════════════════════════════════════════════════════
# run 阶段：测量/交付（原 loop_run_measure.py）
# ══════════════════════════════════════════════════════════════════════

_GW = _sibling("gpu_window")   # FIX10：GPU 窗口前置检查（缺失=单文件部署，跳过检查）
def measure(a, ctx):
    """测量：GPU 窗口前置检查 + HCU 采样 + repeat_measure 起 bench 子进程。

    返回 None = 继续下一阶段；1 = A/B 子进程失败；2 = **快速拒测**
    （GPU 窗口被占：没有启动 bench、没有写账本、不计方向 refute，见 FIX10）。
    """
    card = ctx['card']
    cmd = ctx['cmd']
    ab_json = ctx['ab_json']
    gpu = ctx['gpu']
    env = ctx['env']
    # ---- 同一 job 重复测量（R1）----
    # 噪声底必须是**同一次测量的重复 spread**，不是跨轮比值的 max-min：
    # 后者在出现一次大改善后会把噪声底抬到几十个百分点，真实收益被 NEUTRAL。
    reps = max(1, int(getattr(a, "repeat", 1) or 1))
    # ---- 五元组的窗口与占用（PLAN-CALIBER-STAMP §2.3）----
    from datetime import datetime as _dt
    _cal_mod = caliber
    hcu_sample = _cal_mod.hcu_sample if _cal_mod else (lambda *_: None)
    make_stamp = (_cal_mod.make_stamp if _cal_mod else
                  (lambda **kw: {'caliber': {}, 'code': {}, 'env': {},
                                 'window': {'contention': 'dirty',
                                            'reason': 'caliber.py 加载失败'},
                                 'denominator': {}}))
    _t0 = _dt.now()
    _hcu_before = [hcu_sample(gpu) for _ in range(3)]
    # ---- FIX10：测量前 GPU 窗口检查（被占 → 快速拒测，不进长测量）----
    #
    # 位置**必须在 repeat_measure 之前**：attempt-66 的 0 记录就是因为等 bench
    # 子进程起来才被 ab.py 前置检查拒（HCU 100%），白花 35s 且没有重试提示。
    # 这里命中时直接返回 2：不写 runs/loop、不写 bench_std、不记 receipt、
    # 不 consume 方向 refute；安静窗口（采样 ≤ 阈值）自动放行。
    _gw = _GW
    _skip_pf = bool(ctx.get('_skip_pf'))
    if _gw is not None:
        _verdict = _gw.judge(card=card, device=gpu, samples=_hcu_before)
        if _verdict.get("busy") and not _skip_pf:
            _gw.write_mark(card, kind="engine_preflight",
                           samples=_verdict.get("samples"), device=gpu,
                           reason=_verdict.get("reason") or "")
            _gw.print_reject(_verdict)
            # `--json` 模式下给机器一条带 rule_id 的契约行（日志一律 stderr）：
            # 命令自己没 emit 时 loop.py 的兜底契约没有 rule_id，agent 拿不到拒绝码。
            if getattr(_OUTPUT, "_JSON_MODE", False):
                print(json.dumps({"ok": False, "action": "run",
                                  "rule_id": _gw.RULE_ID,
                                  "retry_after_s": int(_verdict.get("retry_after_s") or 0),
                                  "retry_hint": _verdict.get("retry_hint") or "",
                                  "why": _verdict.get("reason") or ""},
                                 ensure_ascii=False), file=sys.stderr, flush=True)
            return 2
        if _verdict.get("busy") and _skip_pf:
            print("[gpu.busy] 显式 --skip-preflight：跳过快速拒测"
                  "（窗口脏时数字不可进 atlas；建议等窗口）——%s"
                  % (_verdict.get("reason") or ""), flush=True)
        elif _verdict.get("cleared_mark"):
            _gw.print_quiet_note(_verdict)
    _fail_rc = {}

    def _on_fail(rc):
        _fail_rc['rc'] = rc

    ab = repeat_measure(cmd, ab_json, card, reps, env, fail_hook=_on_fail)
    _t1 = _dt.now()
    _hcu = _hcu_before + [hcu_sample(gpu) for _ in range(2)]
    if ab is None:
        # A/B 失败归因：rc=2 + 采样超 ab 前置阈值 → 写窗口标记并给 retry_hint；
        # 采样干净 → 明说「不是窗口问题」。两种情况都不写账本记录。
        if _gw is not None:
            _gw.record_ab_failure(card, rc=_fail_rc.get('rc'), samples=_hcu,
                                  device=gpu)
        return 1
    # 成功测量 → 上次的窗口脏标记作废（下次不用再等）
    if _gw is not None:
        _gw.clear_mark(card)
    ctx.update({
        'ab': ab,
        '_t0': _t0,
        '_t1': _t1,
        '_hcu': _hcu,
        'make_stamp': make_stamp,
    })
    return None
def deliver(a, ctx):
    """交付/口径：收据 + bench_std（判定前先落盘）+ 精度探针 + 容差/主口径参数。"""
    card = ctx['card']
    d = ctx['d']
    ab = ctx['ab']
    vmap = ctx['vmap']
    tags = ctx['tags']
    gpu = ctx['gpu']
    cmd = ctx['cmd']
    _t0 = ctx['_t0']
    _t1 = ctx['_t1']
    _hcu = ctx['_hcu']
    make_stamp = ctx['make_stamp']
    _doc = ctx['_doc']
    skv = ctx['skv']
    # ---- 交付物落盘（--bench-std）----
    # 放在判定之前：一个变体被拒不代表这次测量无效，已测到的数仍应成为交付物。
    # 这是「引擎在主路上」的关键一环：评分只读 results/bench_std.json，
    # 而 loop.py 原先只写 runs/loop/*.jsonl，两者是两套 —— agent 自然先手搓
    # 一份能得分的，再把 loop.py 当打卡（2026-11-28 读 C 臂对话实证）。
    _deliver = getattr(a, "deliver", None)
    _bench_std = _deliver or getattr(a, "bench_std", None)
    if _deliver:
        # 交付位置：建父目录，并在测量前先声明"这个文件要由引擎写"
        _dp = Path(_deliver)
        if not _dp.is_absolute():
            _dp = Path.cwd() / _dp
        _dp.parent.mkdir(parents=True, exist_ok=True)
        print("[deliver] 引擎将把 bench_std 写到：%s" % _dp, flush=True)
        a.bench_std = str(_dp)
    if _bench_std:
        _den = None
        try:
            _roof = card / "roofline.json"
            if _roof.is_file():
                _r = json.loads(_roof.read_text())
                _pb = (_r.get("ridge") or {}).get("peak_bw") or {}
                if _pb.get("id") and _pb.get("value") is not None:
                    _den = {"peak_id": _pb["id"], "value_gbs": _pb["value"]}
        except (OSError, json.JSONDecodeError, TypeError):
            _den = None
        # rounds 是本次实际测量轮数，交给交付物当 iters；
        # 不传的话 write_bench_std 只能写 1，读的人会以为是单次测的。
        ab["rounds"] = int(getattr(a, "rounds", 0) or 1)
        _cal = (ab.get("caliber") or {})
        # 分母名：优先命令行 --base，其次卡自己声明的 defaults.base（含晋升后的值）。
        # 不能只读 a.base —— 多数卡不传 --base，分母会变成 None（V2 实测）。
        _base_name = (getattr(a, "base", None)
                      or (d.get("base") if isinstance(d, dict) else None))
        _stamp = make_stamp(
            mode=(ab.get("measure_mode") or "unknown"),
            iters=(_cal.get("iters") or _cal.get("iters_per_round") or ab["rounds"]),
            warmup=10,
            flush="outside_event_pair",
            sync="end_only",
            wrapper=str(_cal.get("wrapper") or "as-is"),
            impl_path=_impl_file_for(card, getattr(a, "impl_str", None)),
            bench_path=card / "bench" / "ab.py",
            variant=vmap.get(str(_base_name), _base_name),
            base_value_us=_base_us(ab),
            host=None, device=str(gpu), t0=_t0, t1=_t1, hcu_samples=_hcu)
        _umap = None
        if getattr(a, "bench_uuid_map", None):
            _umap = {}
            for part in str(a.bench_uuid_map).split(","):
                if "=" in part:
                    k, v = part.split("=", 1)
                    _umap[k.strip()] = v.strip()
        # ---- L2：**先发收据，再写交付物** ----
        # 顺序是硬要求：write_bench_std 里的 L3 校验要能查到本次的收据，
        # 否则一律 `receipts_missing`（实测：0.186079 ms 无收据被拒）。
        _rcpt_mod = _engine("receipts")
        if _rcpt_mod is not None:
            _mode_r = ab.get("measure_mode")
            _stdout_json = json.dumps(ab, ensure_ascii=False, sort_keys=True)
            _env_r = {**(ab.get("env") or {}), **_env_fingerprint()}
            for _run in ab.get("runs") or []:
                _shp_r = (_run.get("shape") or (ab.get("shape") or {}).get("shape")
                          or (ab.get("shape") or {}).get("_name") or "")
                for _v in _run.get("variants") or []:
                    if _v.get("tag") not in tags:
                        continue
                    _ms_r = _v.get("ms")
                    if not isinstance(_ms_r, (int, float)):
                        continue
                    try:
                        _rcpt_mod.write(card, _rcpt_mod.build(
                            issued_by="loop.py::run", card=card.name,
                            measure_mode=_mode_r,
                            base_ms=_run.get("base_ms"), cand_ms=float(_ms_r),
                            iters=(_cal.get("iters") or _cal.get("iters_per_round")
                                   or ab.get("rounds")),
                            warmup=10, shape=str(_shp_r),
                            base_variant=_base_name, cand_variant=_v["tag"],
                            env=_env_r, run_stdout=_stdout_json))
                    except Exception as _e:          # noqa: BLE001
                        print(_c("警告：收据写失败（%s: %s）—— 交付物将被 L3 拒绝"
                                 % (type(_e).__name__, _e), WARN), flush=True)
        # ---- L3：写交付物之前，自检本次每档的 ms 都有收据（fail-closed）----
        # 放在 cmd_run 而不是 write_bench_std：后者也被单测直接调用来测「impl 契约」
        # 「五元组」等别的性质，那里没有真实测量、不该要求收据。
        # **生产路径（这里）永远检查。**
        _rcpt_chk = _engine("receipts")
        if _rcpt_chk is not None:
            _mode_chk = ab.get("measure_mode")
            _bad_chk = []
            for _run_c in ab.get("runs") or []:
                for _v_c in _run_c.get("variants") or []:
                    if _v_c.get("tag") not in tags:
                        continue
                    _ms_c = _v_c.get("ms")
                    if not isinstance(_ms_c, (int, float)):
                        continue
                    _r_c = _rcpt_chk.check_number(
                        card, float(_ms_c), measure_mode=_mode_chk,
                        what="%s" % _v_c.get("tag"))
                    if not _r_c["ok"]:
                        _bad_chk.append((_v_c.get("tag"), float(_ms_c), _r_c))
            if _bad_chk:
                for _t_c, _m_c, _r_c in _bad_chk:
                    print(_c(
                        "unbacked_number: %.6g ms（%s）\n"
                        "这个数没有引擎收据（runs/receipts/ 找不到同值 ±0.50%%）。\n"
                        "  reason=%s：%s"
                        % (_m_c, _t_c, _r_c["reason"], _r_c["reason"]), WARN), flush=True)
                print(_c("[bench_std] ✗ 交付物拒写（fail-closed）：%d 个变体的数无收据"
                         % len(_bad_chk), WARN), flush=True)
                return 2
        _doc = {}
        try:
            _p = write_bench_std(a.bench_std, card, ab,
                                 {vmap[t] for t in tags}, denominator=_den,
                                 stamp=_stamp, uuid_map=_umap,
                                 impl_str=getattr(a, "impl_str", None))
        except ImplContractError as _e:
            # 漏洞2 fail-closed：impl 契约不过 → 整轮不算完成，**不写交付物、
            # 不记账**。写一份 harness 解析不了的交付物等于给下游一个假产物。
            print(_c("[bench_std] ✗ 交付物契约不满足（fail-closed，未写出）：%s"
                     % _e, WARN), flush=True)
            return 2
        if _p:
            _doc = json.loads(Path(_p).read_text())
            if _deliver:
                # 标记"这份交付物是引擎直接写出的" —— 闭环 ④（信任环）据此判 PASS：
                # 只有一份数字，不存在"agent 自量 vs 引擎"的分歧。
                _doc.setdefault("detail", {})["delivered_by"] = "loop.py run --deliver"
                Path(_p).write_text(json.dumps(_doc, ensure_ascii=False, indent=2))
            _sh = _doc.get("shapes") or []
            print("[bench_std] 交付物已生成：%s（%d 个形状档）"
                  % (_p, len(_sh)), flush=True)
            if _deliver:
                # --deliver 是交付路径：形状名不能是 default（opbench 会判形状不符）
                _bad = [s0.get("uuid") for s0 in _sh if str(s0.get("uuid")) == "default"]
                if _bad:
                    print(_c("[deliver] ✗ 有 %d 个形状档的 uuid 落成 \"default\" ——"
                             "卡的 shapes.yaml 里没有匹配 params 的形状名。"
                             "请给 shapes.yaml 补该形状，或让 ab.py 带上 shape 名。"
                             % len(_bad), WARN), flush=True)
                    return 2
                print("[deliver] ✓ 交付就位，generated_by=%s"
                      % ((_doc.get("detail") or {}).get("generated_by")), flush=True)
        else:
            print(_c("[bench_std] 没写出来：ab 结果里没有可用的实测耗时"
                     "（所有变体都被跳过？）—— 交付物缺失，本轮不算完成", WARN), flush=True)

    acc = {}
    # 精度门是**可选适配器**。它的参数同样由卡片声明（acc_args），
    # 不能把 sparse-mla 的 --qscale/--skv 写死——那张卡的 qscale 是 logit 尺度，
    # 别的算子没有这个概念。原实现让 rmsnorm 这类卡要么报参数错、要么跑到错的档位。
    acc_adapter = d.get("acc", "bench/acc_probe.py")
    if not a.no_acc and (card / acc_adapter).exists():
        acc_json = db_dir(card) / "_acc.json"
        acc_args = d.get("acc_args")
        if acc_args is None:
            acc_args = ["--qscale", *[str(x) for x in (a.qscale or d.get("acc_qscale") or [1, 10])],
                        "--skv", str(skv[0])]
            print("note: 未声明 defaults.acc_args，退回 sparse-mla 默认（--qscale/--skv）",
                  flush=True)
        else:
            acc_args = [str(x) for x in acc_args]
        # **传变体名，不传候选 id**（2026-11-25 修）。记录里 acc 的键是
        # v["tag"]（变体名），而 a.tags 是候选 id —— 两者不同（候选 id ≠ 变体名，
        # 这个区别本文件 1340 行已经写过一次）。原来这里直接传 a.tags，
        # 于是 acc_probe 报的 tag 都对不上，acc 永远为空，acc_ok 恒 False。
        # 这和「全仓 0 条 acc_ok=true」是同一个根因：不是没测，是测了没接上。
        acc_tags = [vmap.get(t, t) for t in a.tags]
        cmd = [sys.executable, str(card / acc_adapter), *acc_tags,
               "--json", str(acc_json), *acc_args]
        print("$ " + " ".join(cmd), flush=True)
        if subprocess.call(cmd, **_json_child_stdio()) == 0 and acc_json.exists():
            raw = json.loads(acc_json.read_text())
            for qs, node in (raw.get("qscale") or {}).items():
                for row in node.get("rows", []):
                    acc.setdefault(row["tag"], {})[qs] = row

    _tol_meta = load_tolerance_json(card)
    tol = a.tol or _tol_meta.get("atol") or load_contract_tol(card)
    primary = "%g" % float(a.primary_qscale or d.get("acc_primary_qscale") or 1.0)
    stress_mult = float(a.stress_mult or d.get("acc_stress_mult") or 1.5)
    ctx.update({
        '_doc': _doc,
        'acc': acc,
        'cmd': cmd,
        '_tol_meta': _tol_meta,
        'tol': tol,
        'primary': primary,
        'stress_mult': stress_mult,
    })
    return None


# ══════════════════════════════════════════════════════════════════════
# run 阶段：判定/记账（原 loop_run_eval.py）
# ══════════════════════════════════════════════════════════════════════

_CALIBER = _sibling("caliber")
INCONCLUSIVE_DIRTY = "INCONCLUSIVE_DIRTY"
DIRTY_CONTENDED = "contended"
DIRTY_BASE_DRIFT = "base_drift"
DIRTY_BASE_NOISY = "base_noisy"
BASE_DRIFT_PCT = 3.0
BASE_HISTORY_WINDOW = 8
BASE_MAD_CUTOFF = 0.05
CONTENTION_PCT = getattr(_CALIBER, "CONTENTION_PCT", 20)
def _ensure_dirty_order(order):
    """把 `INCONCLUSIVE_DIRTY` 插进判定序，返回**新 list**（不改 loop.py 的 order 表）。

    P4-A 只允许改本文件（+ 新测试），而 `order.index(decision)` 遇到表外值会
    ValueError。这里在判定本地扩展顺序，并写回 `ctx['order']`，让同一轮后续
    比较看到一致的表。位置放在 `INCONCLUSIVE` **之前**：脏采样的结论比
    「噪声内没测清」更弱（连数字都不可信），worst 应优先报它。
    """
    seq = list(order or [])
    if INCONCLUSIVE_DIRTY in seq:
        return seq
    if "INCONCLUSIVE" in seq:
        seq.insert(seq.index("INCONCLUSIVE"), INCONCLUSIVE_DIRTY)
    else:
        seq.insert(0, INCONCLUSIVE_DIRTY)
    return seq
def _ledger_roots(card):
    """候选账本根（按优先级去重）。

    真臂把账本放在 `.artifacts/<arm>/<op>_<run>/runs/loop`（paths.db_dir 已处理），
    但单测/出仓卡/迁移期还可能在 `<card>/runs/loop`、`<cwd>/runs/loop` —— 与旧
    `_base_health()` 的多根策略保持一致，避免「历史查不到」误判成无历史。
    """
    roots = []
    try:
        roots.append(Path(str(db_dir(card))))
    except Exception:                                   # noqa: BLE001
        pass
    roots.append(Path(str(card)) / "runs" / "loop")
    roots.append(Path.cwd() / "runs" / "loop")
    out = []
    for r in roots:
        if r not in out:
            out.append(r)
    return out
def _read_ledger_records(card):
    """读本卡账本（旧→新、去重）。坏行/读不到一律跳过（fail-open，不拦跑）。"""
    out, seen, seq = [], set(), 0
    for rd in _ledger_roots(card):
        if not rd.is_dir():
            continue
        try:
            files = sorted(rd.glob("*.jsonl"))
        except OSError:
            continue
        for f in files:
            try:
                lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            for i, ln in enumerate(lines):
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue
                if not isinstance(r, dict) or "tag" not in r:
                    continue
                key = (str(f), i)
                if key in seen:
                    continue
                seen.add(key)
                seq += 1
                r = dict(r)
                r["_ledger_seq"] = seq
                out.append(r)
    out.sort(key=lambda r: (str(r.get("ts") or ""), r.get("_ledger_seq") or 0))
    return out
def _base_history(card, shape, base_variant, measure_mode=None):
    """**该 base 自己**在同 shape / 同口径下的历史 base_ms（旧→新）。

    过滤规则（缺一不可）：
      · shape 全等（hygon：Shapes are never silently resized）；
      · `base_variant` 全等 —— 这正是 P4-A 的修复点：旧 `_base_health()` 不区分
        base 是谁，拿全 shape 最快值（通常是冠军水位）当基准；
      · measure_mode 全等（同口径；任一侧缺 measure_mode 时不卡这条）；
      · `base_health.ok is False` 的脏窗口记录**不进历史**（不能把坏数当基准）。
    `base_variant` 未知 / 老记录缺该字段 ⇒ 返回空历史（改用同轮方差兜底），
    **绝不拿「不知道是谁的 base」去比** —— 那正是无解死锁的来源。
    """
    empty = {"n": 0, "values": [], "best": None, "median": None, "source": "none"}
    want_shape = str(shape or "")
    want_base = str(base_variant or "").strip()
    if not want_base:
        return empty
    vals = []
    for r in _read_ledger_records(card):
        if str(r.get("shape") or "") != want_shape:
            continue
        if str(r.get("base_variant") or "") != want_base:
            continue
        if measure_mode and r.get("measure_mode"):
            if str(r.get("measure_mode")) != str(measure_mode):
                continue
        bh = r.get("base_health")
        if isinstance(bh, dict) and bh.get("ok") is False:
            continue
        try:
            rb = float(r.get("base_ms"))
        except (TypeError, ValueError):
            continue
        if rb > 0:
            vals.append(rb)
    window = vals[-BASE_HISTORY_WINDOW:]
    if not window:
        return empty
    return {"n": len(window), "values": window, "best": min(window),
            "median": float(median(window)), "source": "ledger"}
def _contended_evidence(ctx, ab, run):
    """本轮采样是否落在 contended 窗口。返回原因列表（空 = 没发现争用证据）。

    证据来源（只要一条命中就算 contended —— 都是「这个数不能当结论」的硬信号）：
      · ab.py / 卡适配器自报的 preflight.idle=False 或 contended=True；
      · 五元组 stamp 的 `window.contention == "dirty"`（caliber 按 HCU 采样算的）；
      · 测量前后 HCU 采样 > CONTENTION_PCT（与 caliber 同阈值，不另起一套）。
    """
    ctx = ctx or {}
    ev = []
    if isinstance(ab, dict):
        pf = ab.get("preflight")
        if isinstance(pf, dict) and pf.get("idle") is False:
            ev.append("ab.preflight.idle=False")
        if ab.get("contended") is True:
            ev.append("ab.contended=True")
        win = ab.get("window")
        if isinstance(win, dict) and str(win.get("contention") or "") == "dirty":
            ev.append("ab.window.contention=dirty")
    if isinstance(run, dict):
        win = run.get("window")
        if isinstance(win, dict) and str(win.get("contention") or "") == "dirty":
            ev.append("run.window.contention=dirty")
    doc = ctx.get("_doc")
    if isinstance(doc, dict):
        win = doc.get("window")
        if isinstance(win, dict) and str(win.get("contention") or "") == "dirty":
            ev.append("bench_std.window.contention=dirty（%s）"
                      % (win.get("reason") or "HCU 采样超阈"))
    try:
        hcu = list(ctx.get("_hcu") or [])
    except TypeError:
        hcu = []
    for s in hcu:
        try:
            v = float(s)
        except (TypeError, ValueError):
            continue
        if v > CONTENTION_PCT:
            ev.append("测量前后 HCU 采样 %d%% > %d%%" % (int(v), CONTENTION_PCT))
            break
    return ev
def _dirty_retry_hint(kind):
    """脏采样 → 可执行的重测提示（写进记录 retry_hint，next/人读都用得上）。"""
    if kind == DIRTY_CONTENDED:
        return ("等 GPU 安静（HCU≤%d%%；别与其它 arm/任务并行）后重测 base 与候选；"
                "本轮 INCONCLUSIVE_DIRTY 不消耗方向 refute、不写 best、"
                "不撤已有 claimable 记录。" % CONTENTION_PCT)
    if kind == DIRTY_BASE_DRIFT:
        return ("先查卡是否被别的任务占用 / 频率是否掉档，再在安静窗口**重测 base**；"
                "重测结果与该 base 自身历史中位数差 ≤%.1f%% 后再测候选"
                "（本轮不出结论）。" % BASE_DRIFT_PCT)
    return ("本轮 base 重复测量方差过大（MAD 超阈）：加采样（--rounds/--repeat）"
            "后重测 base 与候选，别拿这一轮下结论。")
def base_trust(card, shape, base_variant, run, ctx=None, measure_mode=None):
    """本轮 base 可信性（P4-A 新基准）。返回 dict（ok/kind/reason/retry_hint/…）。

    判据顺序（先归因，再比较）：
      ① contended 采样 → 本轮所有结论不可信（INCONCLUSIVE_DIRTY），重测即可；
      ② 有该 base 自身历史 → 与**自己的近期中位数**比，偏离 >3% 熔断；
      ③ 无历史 → 用同轮重复测量方差（base_mad/median > 5% 熔断）；
      ④ 都没有 → fail-open（不误伤首轮 / 新 base）。
    **不与冠军/全局最好比** —— 校准/复测允许 base 慢于冠军。
    """
    out = {"ok": True, "kind": "clean", "source": "none", "n": 0,
           "history_ms": None, "median_ms": None, "deviation_pct": None,
           "deviation_vs_best_pct": None, "mad_rel_pct": None,
           "reason": "", "retry_hint": "", "evidence": []}
    if not isinstance(run, dict):
        return out
    try:
        base_ms = float(run.get("base_ms"))
    except (TypeError, ValueError):
        return out
    if base_ms <= 0:
        return out
    # 同轮方差：无论有没有历史都算出来（写记录，供审计/重测建议）
    try:
        mad = float(run.get("base_mad") or 0.0)
    except (TypeError, ValueError):
        mad = 0.0
    if mad > 0:
        out["mad_rel_pct"] = round(mad / base_ms * 100.0, 3)
    # ① contended 优先：数字都不可信，先别谈 base 漂不漂
    ev = _contended_evidence(ctx, (ctx or {}).get("ab") if isinstance(ctx, dict) else None, run)
    if ev:
        out.update({"ok": False, "kind": DIRTY_CONTENDED, "evidence": ev,
                    "reason": "测量窗口有争用证据（%s）" % "；".join(ev),
                    "retry_hint": _dirty_retry_hint(DIRTY_CONTENDED)})
        return out
    # ② 该 base **自己**的历史（同 variant / 同 shape / 同口径）
    hist = _base_history(card, shape, base_variant, measure_mode)
    out.update({"source": hist["source"], "n": hist["n"],
                "history_ms": hist["best"], "median_ms": hist["median"]})
    if hist["n"]:
        ref = hist["median"]
        if ref and ref > 0:
            out["deviation_pct"] = round((base_ms / ref - 1.0) * 100.0, 3)
        if hist["best"] and hist["best"] > 0:
            out["deviation_vs_best_pct"] = round(
                (base_ms / hist["best"] - 1.0) * 100.0, 3)
        if (out["deviation_pct"] is not None
                and out["deviation_pct"] > BASE_DRIFT_PCT):
            out.update({
                "ok": False, "kind": DIRTY_BASE_DRIFT,
                "reason": ("本次 base %.5f ms 比**它自己**近期中位数 %.5f ms"
                           "（同 base/同 shape/同口径，近 %d 条）慢 %.2f%% > %.1f%%"
                           % (base_ms, ref, hist["n"],
                              out["deviation_pct"], BASE_DRIFT_PCT)),
                "retry_hint": _dirty_retry_hint(DIRTY_BASE_DRIFT)})
        return out
    # ③ 无历史 → 同轮重复测量方差（R1：噪声底必须是同一次测量的重复 spread）
    if (out["mad_rel_pct"] is not None
            and out["mad_rel_pct"] > BASE_MAD_CUTOFF * 100.0):
        out.update({
            "ok": False, "kind": DIRTY_BASE_NOISY,
            "reason": ("该 base 无历史，且本轮 base MAD/median=%.1f%% > %.0f%% —— "
                       "重复测量方差过大，分母不可信"
                       % (out["mad_rel_pct"], BASE_MAD_CUTOFF * 100.0)),
            "retry_hint": _dirty_retry_hint(DIRTY_BASE_NOISY)})
    return out
def _base_trust_for_run(card, shape, base_variant, run, ctx):
    """`base_trust` 的本轮缓存（同 shape/base_ms/口径 只扫一次账本）。"""
    ab = (ctx or {}).get("ab") if isinstance(ctx, dict) else None
    measure_mode = (ab or {}).get("measure_mode") if isinstance(ab, dict) else None
    key = (str(shape or ""), str(base_variant or ""),
           str((run or {}).get("base_ms")), str(measure_mode))
    if not isinstance(ctx, dict):
        return base_trust(card, shape, base_variant, run, ctx,
                          measure_mode=measure_mode)
    cache = ctx.setdefault("_base_trust_cache", {})
    if key in cache:
        return cache[key]
    out = base_trust(card, shape, base_variant, run, ctx,
                     measure_mode=measure_mode)
    cache[key] = out
    return out
def _decide_variant(a, ctx, run, v, state):
    """单变体判定（搬自 cmd_run 判定段）：decide/脏分母熔断/降级/e2e/best 跟踪 + 表格行。"""
    ab = ctx['ab']
    acc = ctx['acc']
    tol = ctx['tol']
    primary = ctx['primary']
    stress_mult = ctx['stress_mult']
    # P4-A：本文件新增 INCONCLUSIVE_DIRTY；order 表定义在 loop.py（本轮不改文件），
    # 在判定入口本地扩展并写回 ctx，保证 order.index() 不 ValueError。
    order = _ensure_dirty_order(ctx['order'])
    if order is not ctx['order']:
        ctx['order'] = order
    _base_res = ctx['_base_res']
    declared = ctx['declared']
    card = ctx['card']
    worst = state['worst']
    _best_tag = state['_best_tag']
    _best_ms = state['_best_ms']
    decision, why = decide(
        {"median_ms": run["base_ms"], "mad_ms": run.get("base_mad", 0.0)},
        v, acc.get("base"), acc.get(v["tag"]), tol, primary, stress_mult,
        record_mode=ab.get("measure_mode"), card=card)
    # 显著性：与 decide 内部同一判据（3×max(MAD)），只是单独取出来给主张门用
    _sig, _ratio, _why = _significant(
        {"median_ms": run["base_ms"], "mad_ms": run.get("base_mad", 0.0)},
        {"median_ms": v.get("ms"), "mad_ms": v.get("mad", 0.0)})
    sig = bool(_sig)
    # shape_key 原先写死 "s%dk%d"（sparse-mla 的 S 与 KV）。
    # 改成：优先用适配器自报的 shape_key，否则用 sweep 值，都没有就用 "default"。
    shape_key = (ab.get("shape", {}).get("shape_key")
                 or ("s%dk%d" % (ab.get("shape", {}).get("S") or a.s or 0, run.get("skv", 0))
                     if run.get("skv") is not None else "default"))
    if decision == "ACCEPTED_NUMERICS":
        decision = "ACCEPTED_NUMERICS_PENDING_E2E"
    _cal = (declared.get(_cid_of(v["tag"])) or {}).get("purpose") == "calibration"
    # ★ FIX16：`--recalibrate`（冠军重测）同样归一成 CALIBRATION_ONLY ——
    #   冠军已经是 ACCEPTED，重测只提供校准数字，不许当新收益/写 best。
    _recal = bool(getattr(a, "recalibrate", False))
    if _cal or _recal:
        why = ("%s：不声称收益（原判定 %s，Δ=%.1f%%）"
               % ("冠军重测校准（--recalibrate）" if _recal and not _cal
                  else "校准口径：base=correctness_only 参考实现",
                  decision, v.get("delta_pct") or 0.0))
        if _recal and not _cal:
            why += "；判定标 CALIBRATION_ONLY，不进 best/冠军/claim"
        decision = "CALIBRATION_ONLY"
    # ---- 漏洞1 修复：base 不是该 shape 的当前最强 ⇒ ACCEPTED 降级 ----
    # 防的是 2026-12-02 的假胜利：判 ACCEPTED −68%，实际比当前最强慢 2.4%。
    # 维度是 shape：knowledge 按档存最好成绩，pub-2048 的最强不能给
    # pub-4096 的结论背书（不在场的档一律不能声称「打赢最强」）。
    # `run.shape` 可能是 dict（部分 ab.py 直接回 dict），也可能空串。
    # 原实现 `str(run.get("shape") or ...)` 遇到空串会**短路**掉后面的
    # `_name` —— 实测 flash-mla 的 ab.py 顶层 shape 带 `_name` 但
    # runs[].shape 是 ''，于是记录里 shape 恒为空，distill 认不出形状，
    # best_known 永远「未测」⇒ promote 不可达（2026-12-05）。
    _rs = run.get("shape")
    _rs = (_rs.get("_name") or _rs.get("shape")) if isinstance(_rs, dict) else _rs
    _as = ab.get("shape")
    _as = (_as.get("_name") or _as.get("shape")) if isinstance(_as, dict) else _as
    _run_shape = str(_rs or _as or "")
    _base_meta = _base_record_fields(_base_res, _run_shape)
    # ── P4-A（2026-12-06）：脏采样硬阻断 —— 基准 = **该 base 自己的历史** ──
    #
    # 旧实现（P0）读 `_base_health()`：基准是「同 shape **全部**记录里最快的
    # base_ms」，通常是**冠军当分母**时的数 ⇒ 弱 base 永远超 3%、永远熔断；
    # 而「冠军不能当 base（防重测）」又让 agent 换不回去 ⇒ 无解死锁
    # （attempt-64 实测：agent 算出 base 必须落在冠军 3% 内，写
    #  "circuit breaker compares base measurement to the CHAMPION's best,
    #   not the base's own best. That's a bug/mismatch"）。
    #
    # 新基准见 `base_trust()`：contended → INCONCLUSIVE_DIRTY；否则只跟该 base
    # **自己**同 variant / 同 shape / 同口径的近期中位数比（无历史才用同轮
    # 重复测量方差 base_mad）。三条硬约束：
    #   · 不消耗方向 refute：`_falsified_of(INCONCLUSIVE_DIRTY)` 为 None，
    #     且 `_bump_direction_refutes()` 只认 REJECTED_*；
    #   · 不写 best：best 跟踪只认 ACCEPTED_*；
    #   · 不撤已有 claimable bench_std 记录：本轮脏数不是新 claim，旧 claimable
    #     行按「对不上本轮记录 ⇒ unmatched ⇒ 保留」处理（见 deliverable 模块）。
    # 校准轮不再被冠军水位卡住 —— 校准本来就不声称收益，弱但稳定的 base 校准
    # 是合法产出（P4-A 要求 ③）。
    _trust = _base_trust_for_run(card, _run_shape,
                                 (_base_res or {}).get("base"), run, ctx)
    if _trust.get("ok") is False:
        _dec0 = decision
        _kind = _trust.get("kind") or "dirty"
        decision = INCONCLUSIVE_DIRTY
        why = ("脏采样熔断[%s]：%s —— Δ=%.1f%% 不可信，本轮不出结论（原判定 %s）。%s"
               % (_kind, _trust.get("reason") or "",
                  v.get("delta_pct") or 0.0, _dec0,
                  _trust.get("retry_hint") or ""))
        print(_c("  [脏采样:%s] %s：%s"
                 % (_kind, v["tag"], _trust.get("reason") or ""), WARN))
    _dec0 = decision
    if not _cal and _should_downgrade(_dec0, _base_meta, v.get("ms")):
        _known = _base_meta["base_known_best"]
        why = ("%s；base=%s（%s）不是该 shape(%s) 的当前最强%s —— 这个赢只是"
               "相对题目基线，**不是打赢当前最强**，判定降级为 %s（原判定 %s）"
               % (why, _base_res.get("base") or "未定",
                  _base_res.get("provenance"), _run_shape or "?",
                  ("（knowledge 当前最强=%s）" % _known["variant"]
                   if _known else "（knowledge 无该 shape 的已知最强）"),
                  DECISION_VS_TASK_BASELINE, _dec0))
        decision = _downgrade_decision(_dec0, False)
    # ── A1：端到端转正（2026-12-04）──
    #
    # 位置刻意选在**降级之后、worst 之前**：
    #   · 降级之后 —— 若 base 不是当前最强，判定已变 VS_TASK_BASELINE，
    #     不该再转正（那不是真胜利，跑 e2e 也没意义）；
    #   · worst 之前 —— worst 与 _best_tag 都必须看到**最终**判定，
    #     否则「e2e 过了」的变体仍被当成 PENDING_E2E 排除出冠军候选。
    #
    # 触发条件严格三条，缺一不转：
    #   ① 判定正是 PENDING_E2E（别的判定不需要 e2e）
    #   ② 命令行给了 --e2e（没给就保持原判，绝不自动转正）
    #   ③ 命令真的跑完且 rc=0
    _decision, _e2e_info, _e2e_suffix = apply_e2e_decision(
        decision, getattr(a, "e2e", None), card, variant=v["tag"])
    if _e2e_info is not None:
        decision = _decision
        why = why + _e2e_suffix
        if _e2e_info.get("tail"):
            print(_c("  [e2e] rc=%s 尾部：\n%s"
                     % (_e2e_info.get("rc"), _e2e_info["tail"]), WARN))
    # 校准记录一般不参与 worst（它不声称收益）；但**脏采样**是「这一轮没测准」，
    # 必须让合计判定看见（否则脏校准轮会被误报成 CALIBRATION_ONLY）。
    # ★ FIX16：`--recalibrate`（冠军重测校准）与 `purpose=calibration` 同一处置 ——
    #   它的判定也是 CALIBRATION_ONLY，同样不声称收益，不该占 worst。
    if ((not (_cal or _recal) or decision == INCONCLUSIVE_DIRTY)
            and (worst is None or order.index(decision) < order.index(worst))):
        worst = decision
    # 记录本轮最好的可接受实现，跑完后晋升为下一轮基线。
    # **降级判定不晋升**：只赢题目基线的实现不能当下一轮的分母，
    # 否则链条会拿弱参照滚动（和 promote_base 的「不慢于当前基线」同一原则）。
    if (not _cal and str(decision).startswith("ACCEPTED")
            and decision not in ("ACCEPTED_NO_NUMERICS",
                                  DECISION_VS_TASK_BASELINE)):
        if _best_ms is None or (v.get("ms") or 1e9) < _best_ms:
            _best_tag, _best_ms = v["tag"], v.get("ms")
    _skv_disp = run.get("skv")
    print("%-14s %-9s %+8.1f %s  %s" % (v["tag"],
          _skv_disp if _skv_disp is not None else "-", v.get("delta_pct", 0.0),
                                        decision, why))
    state.update({
        'worst': worst,
        '_best_tag': _best_tag,
        '_best_ms': _best_ms,
    })

    return {
        'decision': decision,
        'why': why,
        'sig': sig,
        'shape_key': shape_key,
        '_run_shape': _run_shape,
        '_base_meta': _base_meta,
        '_base_trust': _trust,
        '_e2e_info': _e2e_info,
        '_dec0': _dec0,
        '_cal': _cal,
    }
def _record_variant(a, ctx, run, v, _dec, _recs_by_tag):
    """单变体记账（搬自 cmd_run 记账段）：记录装配 + 五元组回填 + append_record。"""
    card = ctx['card']
    ab = ctx['ab']
    acc = ctx['acc']
    tol = ctx['tol']
    tags = ctx['tags']
    refuted = ctx['refuted']
    declared = ctx['declared']
    _tol_meta = ctx['_tol_meta']
    _base_res = ctx['_base_res']
    _skip_pf = ctx['_skip_pf']
    _doc = ctx['_doc']
    bound = ctx['bound']
    cmd = ctx['cmd']
    _analysis_probs = ctx['_analysis_probs']
    # FIX12：refuted 命中但被判**放行**的 caveat（方向级证伪 / 缺机制）。
    # 必须在记录里留痕：caveat 只打 stdout 的话，事后无法回答「这条同方向新
    # 实现凭什么进实测队列」。ctx 由 precheck 按 tag 分组填。
    _refute_caveats = ctx.get('refute_caveats') or {}
    decision = _dec['decision']
    why = _dec['why']
    sig = _dec['sig']
    shape_key = _dec['shape_key']
    _run_shape = _dec['_run_shape']
    _base_meta = _dec['_base_meta']
    _e2e_info = _dec['_e2e_info']
    _dec0 = _dec['_dec0']
    _cal = _dec['_cal']
    _base_trust = _dec.get('_base_trust') or {}
    _rec = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "card": card.name,
        "tag": v["tag"], "skv": run.get("skv"),
        # ★ 2026-12-05：候选 id 与被跑的变体名**不是一回事**，两者都要记。
        # `tag` 一直是变体名（历史原因，下游按它建索引）；而 `ablate`
        # 要找的是候选 id（`<冠军>-no-<方法>`）。只记变体名时，消融件
        # 跑过也认不出来（实测 op-silu-mul 的 split-2）。
        "candidate": _cid_of(v["tag"]) or v["tag"],
        "direction": (declared.get(_cid_of(v["tag"])) or {}).get("direction"),
        # 2026-12-03 修：原来写 `ab.get("shape", {})` 是整个 dict，
        # 但账本 schema 的 `shape` 是**字符串档位名**（见 4747 行的 shape_key）。
        # 后果：`_best_ms` 按 shape 建索引时拿到 dict 的 repr，
        # 与 knowledge/bench_std 的 "pub-2048" 永远对不上 → brief 按错档统计。
        "shape": _run_shape,
        "base_ms": run["base_ms"], "base_mad": run.get("base_mad", 0.0),
        # 纪律 3：基线必须**同窗口重测**。ab.py 每轮重测 base（retested）；
        # ledger 表示用了账本旧分母（此时 Δ 不许写进报告结论）。
        "base_source": "retested",
        # ★ 2026-12-04 修：retested 分母可能落在脏窗口。
        # 实测（attempt-24）：pub-4096 重测成 0.30432，而任务线 0.2880、
        # 上臂 0.2894 —— 慢了 5%，属于坏分母。对它算出的 -4.89% 无意义
        # （对 0.2880 实际是 -0.5%，只能 inconclusive）。
        # 这里记下「本次 base 相对历史最好偏离多少」，超 3% 标 suspect。
        "base_health": _base_health(card, _run_shape, run["base_ms"]),
        # ★ P4-A（2026-12-06）：`base_health` 是旧口径（基准=冠军水位，只作历史
        # 诊断保留）；**熔断实际依据**是 `base_trust`（基准=该 base 自己历史 +
        # contended 分类）。下游读「这一轮 base 可不可信」请用 base_trust。
        "base_trust": _base_trust,
        "fm_ms": run.get("fm_ms"), "fm_ratio": run.get("fm_ratio"),
        "cand_ms": v.get("ms"), "mad": v.get("mad"),
        "delta_pct": v.get("delta_pct"), "ratio_vs_base": v.get("ratio_vs_base"),
        "maxdiff": v.get("maxdiff"), "rel": v.get("rel"),
        "repeat_ms": v.get("repeat_ms"),
        "repeat_spread": v.get("repeat_spread"),
        "acc": acc.get(v["tag"], {}), "tolerance": tol,
        # ★ 2026-12-03 impl-j 事故：evidence_kind 是**卡级**判定
        # （judge._evidence_kind 读 variants.yaml 的 role），而 variants.yaml
        # 每次 attempt staging 可能不同 → 历史记录语义会翻转（同一份 acc
        # 数字 max_ulp 423/cos 0.99999446 一字未变，16:25 self →
        # 16:28 vendor）。等于换口径过关。
        # 这里把**判据本身**固化进记录，并打 frozen 标记：
        # 以后任何重判都不许改它（`_frozen_evidence_kind` 只读不写）。
        "evidence_kind": _tol_meta.get("evidence_kind"),
        "evidence_kind_source": _tol_meta.get("evidence_kind_source"),
        "evidence_kind_frozen": True,
        "tolerance_sha256": _tol_meta.get("sha256"),
        "decision": decision, "reason": why,
        # A1：端到端质量门的完整证据（命令原文 + rc + 耗时 + 输出尾部）。
        # None = 本轮没跑 e2e（不是「跑过且通过」）—— 消费方据此区分。
        "e2e": _e2e_info,
        # 降级前的原判定（有 ACCEPTED_* 被降级时留痕；没降级为 None）。
        "decision_original": (_dec0 if _dec0 != decision else None),
        # ---- 漏洞1 的账本留痕：这一轮到底跟谁比、为什么算/不算「当前最强」----
        **_base_meta,
        "base_role": ("correctness_only" if _cal else None),
        "forced": bool(a.force and v["tag"] in refuted),
        # 完成判定的裁决码：run 不跑 done_when（那是 verify 的事），记 None 让
        # 流水里字段恒在，消费方不必按记录类型分叉。
        "done_when_rc": None,
        # P0-1：测量模式必填。ab.py 的值原样搬运，缺失写 "unknown"。
        # 缺这个字段，结论的符号都不可信（R0 就是这么翻车的）。
        "measure_mode": str(ab.get("measure_mode") or "unknown"),
        # 前置检查被跳过 ⇒ 这数不进 atlas（见 sync_atlas_measurement）
        "preflight_skipped": bool(_skip_pf),
        # **五元组回填**：record 自己的 `caliber` 是 ab.py 报的薄口径
        # （只有 what/alloc/state/shape/device），完整五元组在 bench_std 里。
        # 不回填的话，「每轮五元组完整」按 record 判不过、按交付物判过，
        # 同一轮两种说法（2026-12-01 实测）。缺失的键就是 None，不假装完整。
        #
        # ★ 2026-12-05：**引擎自己能算的就地算，不等交付物**。
        # 原实现五项**全部**从 `_doc`（bench_std.json）取，而 `_doc` 只在
        # 「带了 --bench-std 且 cwd 有 results/」时才生成 ⇒ 普通 `run`
        # 五元组恒空 ⇒ `is_first_champion()` 判 False ⇒ `champ=None`
        # ⇒ 冠军链永久断 ⇒ 每轮都推 explore（实测 op-silu-mul 反复触发）。
        #
        # 其中三项本就不依赖交付物：
        #   · impl_sha256 —— 读卡内实现文件的 hash
        #   · sclk_mhz    —— hy-smi 当场读
        #   · contention  —— 测量期间卡占用（preflight 已判过空闲）
        # 只有 `caliber_sha256`（口径指纹）与 `denominator_variant`
        # 必须来自交付物 —— 它们是「这份数按什么口径量」的承诺，
        # 引擎没有资格替交付物作保，缺就保持 None。
        "five_tuple": _five_tuple(card, _doc, ab),
        # ---- 迭代链的 4 个字段（v4 §3）。少了它们，下一轮无法回读：
        # 不知道该方向预期多少（expected_effect）、为什么试（root_cause_signal）、
        # 按什么键检索（trigger_pattern）、算不算证伪（falsified）。
        # declared 的键是「候选 id」，而这里 v["tag"] 是「变体名」。
        # 所以先按 vmap 反查候选 id，否则 direction/expect 永远是 None
        # （第一版就是这样，字段进了 record 但全是空——比没进更糟，
        #  因为它看起来像"记录了"）。
        **({"expected_effect": (declared.get(_cid_of(v["tag"])) or {}).get("expect"),
            "root_cause_signal": _bn_signal(card),
            "trigger_pattern": {
                "bound": bound,
                "signal": _bn_signal(card),
                "direction": (declared.get(_cid_of(v["tag"])) or {}).get("direction"),
            }}),
        "falsified": _falsified_of(decision),
        # ---- 主张门的三项输入（run 只记录，不拒绝）
        "caliber": {
            # adapter（bench/ab.py）的输出优先；它没写的才标 unstated。
            # 字段名沿用 op-bench 契约：what / alloc / state / shape / device
            "what": _caliber_get(ab.get("caliber") or {}, "what") or "unstated",
            "alloc": _caliber_get(ab.get("caliber") or {}, "alloc"),
            "state": _caliber_get(ab.get("caliber") or {}, "state") or "unstated",
            "shape": shape_key,
            "device": (ab.get("caliber") or {}).get("device") or "unstated",
        },
        "significant": bool(sig),
        # --no-acc 时 acc_ok 恒为 False：比较可以跑，主张不许下
        "acc_ok": bool(acc.get(v["tag"])) and not a.no_acc,
        # ---- B2（2026-12-04）：三个**统计维度**字段 ----
        #
        # 为什么（交接文档 §5 B2 + DATA-CONTRACT-AUDIT §二 缺失 1-2）：
        # 293 条记录里 level/backend/action 全空，于是
        #   · P0–P4 五层覆盖统计不出来（只能事后按关键词猜）
        #   · 语言选择（triton / hip / vendor-lib）无法审计
        #   · 分段 attempt 无法按 action 统计覆盖率
        # 判据原文：新记录 100% 含这三个字段。
        #
        # 取值来源（**不猜**）：
        #   level    ← 候选的 `level`（generator 写的 P0–P4）；
        #             候选没写 → "unknown"（不是编一个 P2）
        #   action   ← 本次调用的**动作**：`run` 是 ab_test，
        #             其它子命令各自对应（见 _ACTION_OF_CMD）
        #   backend  ← 变体实现的技术栈；从 impl 路径/变体名判，
        #             判不出 → "unknown"
        "level": _cand_level(declared, v["tag"]),
        "action": "ab_test",
        "backend": _variant_backend(card, v["tag"]),
        # ---- 五项审计需要的三个字段（claim 会用）----
        # 实测 2026-11-28：`claim` 一上来就判引擎自己的记录 FAIL ——
        # 缺复跑命令 / 实现定位 / 环境指纹。我们要求 agent 留痕，
        # 自己的账本先得可审计。
        #
        # ★ 2026-12-04 修：原来写死 `%s/bench/ab.py:_measure` —— 那是
        # **计时循环**，不是算子实现。全仓 293 条记录 100% 是这个值，
        # 于是 promote 没有任何办法判断「这条记录到底跑的哪个实现」
        # （交接文档 §4 问题 2：impl-b/c/d 因此被晋升成基线 → 污染）。
        # 现在按变体 runner 反解真实实现（与交付物 `impl` 同一个解析器
        # `_impl_from_variant_runner`）；反解不出来就**如实写反解失败**，
        # 不再谎报成 bench/ab.py。
        "impl": _ledger_impl_text(card, v["tag"]),
        "command": " ".join(cmd),
        # adapter 的环境指纹原样保留：claim_gate 在 caliber 缺 device 时
        # 从这里回落取 gfx/device，避免位置不同就误判口径不全。
        "env": {**(ab.get("env") or {}), **_env_fingerprint()},
    }
    _rec["base_measured_at"] = _rec["ts"]
    # §10.7 三状态（unconfirmed / not_improved / unverified_methods）
    _sd_mod = _engine("selfdev")
    _rec["candidate_state"] = (_sd_mod.candidate_state(_rec)
                               if _sd_mod is not None else None)
    if _analysis_probs:
        _rec["analysis_problems"] = _analysis_probs
    # FIX12：候选 id 与变体名都认（记录里 tag 是变体名，caveat 按候选 id 存）
    _cv = (_refute_caveats.get(str(v["tag"]))
           or _refute_caveats.get(str(_cid_of(v["tag"]) or "")) or [])
    if _cv:
        _rec["refute_caveats"] = list(_cv)
    # ★ 2026-12-04 attempt-22：写入前把五元组从 bench_std.json 补进记录。
    #
    # 实测：bench_std.json 有 code={impl_sha256:"5276da17..."}，
    # 但账本记录的 code/caliber/window/denominator 全是 None →
    # 记录不可追溯，claim 永远 FAIL:evidence。
    # _five_tuple_of 只在**读取时**补（promote 用），写入时没补。
    # 这里写前补齐：缺哪项从 bench_std.json（多根）拿。
    try:
        _ft, _ft_miss = _five_tuple_of(card, _rec)
        for _fk in ("caliber", "code", "env", "window", "denominator"):
            if (_fk not in _ft_miss) or _ft.get(_fk):
                if not isinstance(_rec.get(_fk), dict) or not _rec.get(_fk):
                    if _ft.get(_fk):
                        _rec[_fk] = _ft[_fk]
        if _ft_miss:
            print("[record] 五元组仍缺：%s" % ", ".join(_ft_miss), file=sys.stderr)
    except Exception as _fe:                  # noqa: BLE001
        print("[record] 五元组合并失败：%s" % _fe, file=sys.stderr)
    # ★ P4-A：脏采样（INCONCLUSIVE_DIRTY）→ 机器可读的重测提示 + 明确不可 claim。
    #   · `falsified` 映射里 INCONCLUSIVE_DIRTY → None（不消耗方向 refute）；
    #   · best 跟踪只认 ACCEPTED_*（不会写 best）；
    #   · 已有 claimable bench_std 记录不动（本轮脏数不是新 claim；对不上本轮
    #     记录的旧档由 deliverable.finalize_bench_std 按 unmatched 保留）。
    if decision == INCONCLUSIVE_DIRTY:
        _dk = _base_trust.get("kind") if isinstance(_base_trust, dict) else None
        _rec["needs_remeasure"] = True
        _rec["dirty_kind"] = _dk
        _rec["retry_hint"] = (_base_trust.get("retry_hint")
                              if isinstance(_base_trust, dict) else None)
        _rec["claimable"] = False
        print(_c("脏采样不产出结论：%s（%s）→ INCONCLUSIVE_DIRTY，不计 refute / "
                 "不写 best；%s"
                 % (v["tag"], _dk or "?", _rec["retry_hint"] or ""), WARN),
              flush=True)
    # ★ 可疑 INCONCLUSIVE：标 needs_remeasure，next 会生成重测动作；
    #   记录里留痕（不伪造结论，只是把"必须加采样"写成机器可读）。
    if _is_suspect_inconclusive(decision, _rec.get("delta_pct")):
        _rec["needs_remeasure"] = True
        print(_c("噪声内可疑收益：%s Δ%+.2f%% → INCONCLUSIVE 不算结论，"
                 "需加采样重测（next 会给 remeasure 动作）"
                 % (v["tag"], float(_rec.get("delta_pct") or 0)), WARN),
              flush=True)
    append_record(card, _rec)
    _recs_by_tag.setdefault(v["tag"], []).append(_rec)
def evaluate(a, ctx):
    """判定+记账驱动：按 ab 结果逐变体判定（_decide_variant）并写账本（_record_variant）。"""
    ab = ctx['ab']
    print("\n%-14s %-9s %-8s %s" % ("tag", "skv", "Δ%", "判定"))
    _best_tag, _best_ms = None, None
    _recs_by_tag = {}
    _state = {"worst": None, "_best_tag": None, "_best_ms": None}
    for run in ab["runs"]:
        for v in run["variants"]:
            _dec = _decide_variant(a, ctx, run, v, _state)
            _record_variant(a, ctx, run, v, _dec, _recs_by_tag)
    ctx.update({
        'worst': _state["worst"],
        '_best_tag': _state["_best_tag"],
        '_best_ms': _state["_best_ms"],
        '_recs_by_tag': _recs_by_tag,
    })
    return None


# ══════════════════════════════════════════════════════════════════════
# run 阶段：交付/归因（原 loop_run_final.py）
# ══════════════════════════════════════════════════════════════════════

def finalize(a, ctx):
    """交付/归因：bench_std 判定对账、方向证伪回写、合计判定、基线晋升、报告+证据门、下一步提示、JSON 契约行。"""
    card = ctx['card']
    worst = ctx['worst']
    _best_tag = ctx['_best_tag']
    _best_ms = ctx['_best_ms']
    _recs_by_tag = ctx['_recs_by_tag']
    cands = ctx['cands']
    declared = ctx['declared']
    # ---- P1-C：交付物与最终判定对账（bench_std 写在判定前，这里按判定收回）----
    # 为什么（attempt-62 实测）：REJECTED_ACCURACY 那版（max_abs=5.13 / cos=0.783）
    # 的 0.2232/0.3837 ms 照样写进了交付物；agent 回退实现后 harness 精度门跑
    # **回退后的代码**是过的 → 「数值正确 + 数字来自错实现」的假账。脏分母的
    # INCONCLUSIVE 同理。只有 ACCEPTED* 的实测数字可 claim（见 deliverable 模块）。
    # 归属说明：本块随共享工作树被 p1-e 的 b406074 一起提交（内容未变），
    # P1-C 这里显式补归属与交接记录，见 updates/handoff/P1-C-NOTES.md。
    if getattr(a, "bench_std", None):
        _bs_fin = Path(str(a.bench_std))
        if not _bs_fin.is_absolute():
            _bs_fin = Path.cwd() / _bs_fin
        try:
            _fin = _DELIV.finalize_bench_std(
                _bs_fin, [r for _rs in (_recs_by_tag or {}).values()
                          for r in (_rs if isinstance(_rs, list) else [_rs])])
            for _d in _fin.get("dropped") or []:
                print(_c(
                    "[bench_std] ✗ %s（%.6g ms）判定 %s —— 数字不可 claim，已从"
                    "交付物撤下：%s" % (_d.get("uuid"), _d.get("median_ms") or 0.0,
                                        _d.get("decision"), _d.get("why")),
                    WARN), flush=True)
            if _fin.get("removed"):
                print(_c(
                    "[bench_std] ✗ 没有可 claim 的形状 → results/bench_std.json 已改名"
                    "为 %s（本轮无可交付数字；请先拿到 ACCEPTED 记录）"
                    % Path(_fin.get("audit_path") or "").name, WARN), flush=True)
        except Exception as _fe:                       # noqa: BLE001
            # fail-closed：对账不了就把交付物撤下（宁可没有，也不交假账）
            print(_c("[bench_std] ✗ 判定对账失败（%s: %s）—— 按 fail-closed 撤下交付物"
                     % (type(_fe).__name__, _fe), WARN), flush=True)
            try:
                if _bs_fin.is_file():
                    _bs_fin.unlink()
            except OSError:
                pass
    # ★ 2026-12-05（①）：方向证伪回写 —— 把本轮 REJECTED_* 的候选方向
    #   累加进 candidates.yaml 的 direction.refutes；达 MAX_DIRECTION_REFUTES
    #   即封方向，budget_problems 会拒跑，配合动态选层升级到其它层。
    try:
        _bk = _bump_direction_refutes(card, cands, declared, _recs_by_tag, a.tags)
        if _bk:
            print("[direction] 已回写方向证伪计数：%s"
                  % "、".join("%s refutes=%d%s" % (d, n, "（已封）" if sealed else "")
                             for d, n, sealed in _bk), flush=True)
    except Exception as _be:                             # noqa: BLE001
        print("[direction] 回写失败（不影响本轮）：%s" % _be, file=sys.stderr)
    print("\n合计判定：%s" % (worst or "CALIBRATION_ONLY（只有校准记录，没有可声称的收益）"))
    # `_recs_by_tag` 的值是**列表**（同一变体可能有多条）；`promote_base`
    # 要的是单条记录 ⇒ 取最后一条。直接传列表会让 `claim_gate` 报
    # `'list' object has no attribute 'get'`（实测 hip-glm-as-ablation）。
    _best_recs = _recs_by_tag.get(_best_tag) or []
    _best_rec = (_best_recs[-1] if isinstance(_best_recs, list) and _best_recs
                 else (_best_recs if isinstance(_best_recs, dict) else {}))
    promote_base(card, _best_tag, _best_ms, _best_rec,
                 to_card=bool(getattr(a, "promote_to_card", False)),
                 allow_worse=bool(getattr(a, "allow_promote_worse", False)))
    # ---- 报告（--report）：用最后一条记录 + 地板 + 下一步填成题面六问 ----
    if getattr(a, "report", None):
        _last = None
        try:
            _recs = [r for r in read_records(card) if "cand_ms" in r]
            _last = _recs[-1] if _recs else None
        except Exception:                       # noqa: BLE001
            _last = None
        _fl = None
        try:
            _fl = _nextstep().floor_state(card)  # 只为拿 floor 对象
        except Exception:                       # noqa: BLE001
            _fl = None
        if _last is not None:
            _plan = None
            try:
                _plan = _nextstep().plan_next(card)
            except Exception:                   # noqa: BLE001
                _plan = None
            try:
                _floor_obj = None
                try:
                    _floor_obj = _load_floor().resolve(card)
                except Exception:               # noqa: BLE001
                    _floor_obj = None
                _cmd = "python3 -I " + " ".join(
                    [p for p in sys.argv if p != "-I"])
                _p = write_report(a.report, card, _last, plan=_plan,
                                  floor=_floor_obj, cmdline=_cmd)
                # ══ B3：证据门检查（写 report 之后、写账本之前）══
                # 有 mcp 调用但 evidence 段没填 → 判 invalid:no_evidence
                _ev_ok, _ev_why = _check_evidence_gate(_p, _mcp_calls_this_round())
                if not _ev_ok:
                    _last = dict(_last or {})
                    _last["decision"] = "invalid:no_evidence"
                    _last["reason"] = _ev_why
                    print(_c("⚠️ 证据门：%s" % _ev_why, WARN))
                print("[report] 已生成 %s" % _p, flush=True)
            except Exception as _e:              # noqa: BLE001
                print(_c("[report] 写失败：%s: %s" % (type(_e).__name__, _e), WARN),
                      flush=True)
    if worst is None:
        # 全是校准记录：没有可声称的收益，下一步是补一条真实候选
        print("下一步：这只是校准。按瓶颈与方向补一条**真实候选**"
              "（期望收益 > 噪声），再 loop.py run。")
    elif worst == DECISION_VS_TASK_BASELINE:
        # 漏洞1 的提示语：这不是「赢了」，只是「相对题目基线赢了」。
        print("下一步：这个赢只相对于题目基线，**不是**打赢当前最强 —— "
              "先把 base 换到 knowledge 的当前最强（或显式 --base-impl 指定）重测，"
              "再决定要不要 claim / 晋升；knowledge 过期就先重蒸 knowledge。")
    elif worst.startswith("ACCEPTED_NUMERICS"):
        print("下一步：这个改动不是逐位一致的，必须补端到端质量门（GPQA/HumanEval 一档）才能进生产。")
    elif worst == "ACCEPTED_BITEXACT":
        print("下一步：先给候选补 done_when，再 loop.py verify --tag <tag>（rc=0 才算完成），"
              "然后把它落进生产文件并复测。")
    # S2：机器读的结论走 JSON，驱动方不再解析中文文案、也不 glob 账本目录。
    # 放在**最后一行**：前面的中文输出是给人看的，这一行是契约。
    if _want_json(a):
        _json_line(json.dumps({
            "card": card.name,
            "worst": worst,
            "ledger_dir": str(db_dir(card)),
            "records": _recs_by_tag,
        }, ensure_ascii=False))
def record_state(a, ctx):
    """状态累积：轮次/阶段/失败门槛记账（失败不影响 rc）。"""
    _recs_by_tag = ctx['_recs_by_tag']
    # ★ 状态累积（2026-12-03）：每次 run 自动产生状态，**agent 不需要知道**。
    # 设计依据：跨 115 个真臂统计 run 45% / status 44% / state 0%，
    # 所以状态必须挂在 run/status 上，不能是独立命令。
    # 包在 try/except：状态记失败绝不能影响 run 的返回值/退出码。
    try:
        _cm = _ctxmod()
        if _cm is not None:
            _cm.bump_iteration(a.card)
            _ph = _cm.derive_phase(a.card)
            # ★ 2026-12-05：**只有真的没达标才记失败**。
            # 原实现无条件记「本轮未达标」—— 成功的 run（ACCEPTED_*）也被记成失败，
            # 于是 status 报「EVALUATING 已失败 7 次（上限 3）」把一个已 adopted、
            # 且已是 knowledge 当前最强的变体标成「别再试」（实测 flash-mla maxn32：
            # 7 次里有 2 次 ACCEPTED_VS_TASK_BASELINE）。
            # 判据用最终决策的 accepted 结果，而不是「跑过一次」这个事实。
            _dec_all = [r.get("decision") for r in (_recs_by_tag or {}).values()
                        if isinstance(r, dict)]
            _ok_done = any(str(d or "").startswith(("ACCEPTED", "CALIBRATION_ONLY"))
                           for d in _dec_all if isinstance(d, str))
            if _ph.get("phase") not in ("ABLATING", "DELIVER") and not _ok_done:
                _cm.record_failure(
                    a.card, phase="EVALUATING",
                    plan=str(getattr(a, "tags", None) and a.tags[0] or "run"),
                    why="本轮未达标")
    except Exception as e:
        print("[warn] cmd_run: 状态累积/失败门槛记账失败，不影响本次 run："
              "%s: %s" % (type(e).__name__, e), file=sys.stderr)


if _DELIV is not None:
    _DELIV.set_cid_of(lambda v: _cid_of(v))

def cmd_run(a):
    """跑一个实验：门 → 测量 → 交付 → 判定/记账 → 交付对账/归因（P3.3b 拆阶段）。

    本函数**只做编排**：7 个阶段函数在 `engine/loop_run_*.py`，函数体是从旧
    cmd_run 逐段搬出的原语句（门顺序、短路语义、stdout 文案一字未改，仅把阶段
    之间的变量改成显式 `ctx` 传参、跨模块名字改成显式兄弟模块引用）。
    拆分前后对账见 `updates/handoff/P3.3b-WIP-NOTES.md`。

    阶段与旧行段对应：
      1. `precheck`      状态/模板/基线完整性/候选队列/回归拒绝/瓶颈·done_when·
                             层·预算·天花板门（旧 168–322）
      2. `resolve_base`  base 角色/自比/冠军/校准/bench 适配器/自研预检 +
                             变体映射/bench 参数/GPU 选择（旧 324–487）
      3. `measure`       HCU 采样 + repeat_measure 起 bench 子进程（旧 488–507）
      4. `deliver`       收据 + bench_std（判定前落盘）+ 精度探针/容差（旧 509–692）
      5. `evaluate`      逐变体判定 `_decide_variant` + 记账 `_record_variant`（旧 695–996）
      6. `finalize`      bench_std 判定对账/方向证伪回写/晋升/报告/JSON（旧 997–1116）
      7. `record_state`  轮次/阶段/失败门槛状态累积（旧 1117–1144）
    """
    _gates = _MODS["run_gates"]
    _measure = _MODS["run_measure"]
    _eval = _MODS["run_eval"]
    _final = _MODS["run_final"]
    ctx = {}
    # 判定的「好坏」排序。ACCEPTED_NO_NUMERICS 必须排在 ACCEPTED_NUMERICS 之前
    # （没测精度 ≠ 精度合格，更不能和逐位一致同级）。
    # ACCEPTED_VS_TASK_BASELINE 排在 INCONCLUSIVE 之后、ACCEPTED_NO_NUMERICS 之前：
    # 它是「赢了，但只赢过题目基线」——比没结论好，但不是可声称的胜利。
    # **留在 cmd_run**：test_a1_e2e_gate 直接 inspect 本函数源码检查 ACCEPTED 在表里。
    ctx["order"] = ["ERROR", "REJECTED_ACCURACY", "REJECTED_NO_GAIN", "INCONCLUSIVE",
                    DECISION_VS_TASK_BASELINE,
                    "ACCEPTED_NO_NUMERICS", "ACCEPTED_NUMERICS_PENDING_E2E",
                    # A1（2026-12-04）：端到端已验证 —— 比 PENDING_E2E 强、比 BITEXACT 弱。
                    # 必须进 order：下面 `order.index(decision)` 遇到表外值会 ValueError。
                    "ACCEPTED",
                    "ACCEPTED_BITEXACT"]
    rc = _gates.precheck(a, ctx)
    if rc is not None:
        return rc
    rc = _gates.resolve_base(a, ctx)
    if rc is not None:
        return rc
    # `_V2C`（变体→候选 id 反查表）的真源赋值仍发生在门面：旧实现是在这段门里
    # 写 `globals()["_V2C"]`，搬走后改由这里写回，loop._V2C 的可观察状态不变。
    globals()["_V2C"] = ctx["_v2c_run"]
    if not _DEGRADED:
        # P3.3 回归修复（集成分支单独 commit 合并而来）：_cid_of 在 loop_base.py，
        # 读 loop_base._V2C；只写门面 globals() 会让候选反查恒 None。
        _MODS["base"]._V2C = ctx["_v2c_run"]
    rc = _measure.measure(a, ctx)
    if rc is not None:
        return rc
    rc = _measure.deliver(a, ctx)
    if rc is not None:
        return rc
    rc = _eval.evaluate(a, ctx)
    if rc is not None:
        return rc
    rc = _final.finalize(a, ctx)
    if rc is not None:
        return rc
    rc = _final.record_state(a, ctx)
    if rc is not None:
        return rc
    return 0


def _fake_card_dir_problem(card):
    """`-C` 指向"任务名当卡目录"的自建卡 → 返回问题文案；空 = 正常卡。

    真臂 attempt-50 实测：agent 在 attempt 里自建 skills/op-moe-layer-l1-opt
    （任务名），并在那里跑 run —— 卡内 candidates/force_language/性能门全绕过。
    PreToolUse 已拦；这里做**引擎侧兜底**（防直接 python 调用/其它入口绕过 hook）。
    """
    try:
        card = Path(str(card))
    except (TypeError, ValueError):
        return ""
    if card.name.endswith("-opt") and card.parent.name == "skills":
        canonical = card.parent / card.name[:-4]
        if canonical.is_dir():
            return ("卡目录不能用任务名：`%s` 不是卡（自建/复制卡）。正确卡目录是 `%s`；"
                    "在别处跑会绕过 candidates/force_language/性能门，属无效交付。"
                    % (card.name, canonical))
    return ""


def _flush_purpose_warnings():
    """把读卡层登记的 purpose 补登提示投递到 stderr（真实运行路径唯一输出口）。

    读卡层（engine/card.py）在纯函数调用链里只登记、不打印（见
    engine/purpose_policy.py::warn_once）；CLI 进程结束前在这里统一打一次，
    保证 arm 里仍然看得见「豁免件缺 exempt_reason，已自动登记」的提示。
    `OPS_PURPOSE_WARN=0` 静音输出（不影响判据）。
    """
    mod = sys.modules.get("_ops_engine_card")
    if mod is None:                       # 本命令没读卡：没有待发提示
        return
    flush = getattr(mod, "flush_purpose_warnings", None)
    if flush is None:                     # 旧版 card：没有投递 API
        return
    try:
        flush(sys.stderr)
    except Exception:                     # noqa: BLE001
        pass                              # 诊断提示投递失败不许影响命令退出码


def _retired_paired(a):
    """paired（四轮 AB/BA 配对测量）已随 COMP-ENGINE 压缩下线；CLI 形状保留一版。"""
    print("ERROR: paired 能力已下线（engine/paired.py 删除）；"
          "需要配对复测请用 `loop.py run --repeat N` + claim 口径", file=sys.stderr)
    return 2


def _retired_ablate(a):
    """ablate（冠军 top-2 归因）已随 COMP-ENGINE 压缩下线；CLI 形状保留一版。"""
    print("ERROR: ablate 能力已下线（engine/ablate.py 删除）；"
          "归因请用 attribution 记录/人工 analysis.md", file=sys.stderr)
    return 2


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-C", "--card", required=True, help="算子卡目录（含 candidates.yaml）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    st = sub.add_parser("status", help="当前最强 + 待做 + 记录数")
    st.add_argument("--json", action="store_true", dest="json_out",
                    help="末行输出结构化摘要（AUDIT-STRUCTURE S3）")
    qp = sub.add_parser("queue", help="打印候选队列与已证伪清单")
    qp.add_argument("--json", action="store_true", dest="json_out",
                    help="末行输出队列结构化 JSON（出题/编排侧取数用）")
    rp = sub.add_parser("report", help="从记录渲染交付表（默认只出 claimable）")
    rp.add_argument("--all", action="store_true", help="也显示未达主张门槛的记录")
    rp.add_argument("--json", action="store_true", dest="json_out",
                    help="末行输出交付表的结构化 JSON（三臂报告等取数用）")

    e = sub.add_parser("enumerate", help="列出攻击面（direction 只能从这挑），标出已封的")
    e.add_argument("--new", action="store_true", help="只打印可用的 candidates.yaml 片段")
    e.add_argument("--scenario", default=None, help="按场景给攻击面优先序")
    e.add_argument("--list-scenarios", action="store_true", help="列出所有场景")
    e.add_argument("--json", action="store_true", dest="json_out",
                   help="末行输出 {card, surfaces, scenarios}（出题/编排侧取数用）")

    rs = sub.add_parser("resume", help="上下文丢了以后：下一个该跑谁")
    rs.add_argument("--json", action="store_true", dest="json_out", help="机器可读输出")

    rd = sub.add_parser("record", help="把 agent 自己测的实验记进账本（带口径/命令/环境）")
    rd.add_argument("--tag", required=True)
    rd.add_argument("--impl", required=True, help="`<文件>:<入口>`")
    rd.add_argument("--ms", type=float, required=True, help="实测中位耗时（毫秒）")
    rd.add_argument("--base-ms", type=float, default=None, dest="base_ms")
    rd.add_argument("--mad", type=float, default=None)
    # ★ 2026-12-04 修：choices 缺 event_batched → `record --mode event_batched`
    # 被 argparse 直接拒（而 6086 行的校验却允许它）。CLAUDE.md 明确叫 agent
    # 用它，等于「文档说能用、命令跑不了」。
    rd.add_argument("--mode", default="event_isolated",
                    choices=["event_isolated", "event_batched",
                             "end_to_end", "back_to_back"])
    rd.add_argument("--command", required=True, help="完整复跑命令")
    rd.add_argument("--max-ulp", type=float, default=None, dest="max_ulp")
    rd.add_argument("--tol-ulp", type=float, default=2.0, dest="tol_ulp")
    rd.add_argument("--cosine", type=float, default=None)
    rd.add_argument("--shape", default=None)
    rd.add_argument("--skv", type=int, default=None)
    rd.add_argument("--direction", default=None)
    rd.add_argument("--notes", default=None)
    rd.add_argument("--json", action="store_true", dest="json_out",
                    help="末行输出 {ok,tag,path,decision}（失败时为 {ok:false,why}）")

    pr = sub.add_parser("promote", help="把更快且 claim PASS 的实现晋升为新基线")
    pr.add_argument("--tag", required=True)
    pr.add_argument("--dry-run", action="store_true", dest="dry_run")
    pr.add_argument("--json", action="store_true", dest="json_out",
                    help="机器可读输出（{ok,action,from,to,delta_pct,wrote,why}）")

    cl = sub.add_parser("claim", help="审计一条记录是否满足五项性质")
    # 不给 --tag 时也允许进入（--json 下输出 NO_RECORD 契约行）；
    # 人读路径仍会明说「没有 tag=None 的记录」。
    cl.add_argument("--tag", default=None)
    cl.add_argument("--json", action="store_true", dest="json_out",
                    help="机器可读输出（{tag,found,verdict,exit_code,checks,reasons}）")

    nx = sub.add_parser("next", help="下一步做什么（给 agent 的决策参考，不是命令）")
    nx.add_argument("--json", action="store_true", dest="json_out", help="机器可读输出")

    dop = sub.add_parser(
        "do",
        help="判定 + 执行一步（12 类 task_type 收口；默认只打印，--exec 才执行）")
    dop.add_argument("--exec", action="store_true", dest="do_exec",
                     help="真的执行判定出来的命令（默认只打印；会让 loop.py "
                          "next/do 重入的命令一律拒绝，防递归）")
    dop.add_argument("--json", action="store_true", dest="json_out",
                     help="机器可读输出（{ok,task_type,why,cmd,blocked_by,"
                          "executed,rc}）")

    r = sub.add_parser("run", help="跑一个实验并判定")
    r.add_argument("tags", nargs="+")
    r.add_argument("--skv", type=int, nargs="+")
    r.add_argument("--s", type=int)
    r.add_argument("--topk", type=int)
    r.add_argument("--nvalid", type=int)
    r.add_argument("--heads", type=int)
    r.add_argument("--qscale", type=float, nargs="+")
    # 默认 None 而不是 3：要区分"用户没传"和"用户传了 3"。
    # 卡的 bench_args 里常也写 --rounds；两份拼一起时后者静默覆盖前者
    # （2026-12-02 实测：CLI 传 8，卡里写 3，跑成 3 轮，iters=21 被下限门拒收）。
    r.add_argument("--rounds", type=int, default=None,
                   help="每变体测量轮数；不传则用卡里 bench_args 的 --rounds，"
                        "再没有就 3。传了就以这里为准（会摘掉卡里的，不重复传）")
    r.add_argument("--repeat", type=int, default=1,
                   help="同一 job 重复测量几次；噪声底取这几次的 spread（R1）")
    r.add_argument("--tol", type=float, help="对 fp32 参考的 max_abs 容差（默认读 contract.yaml）")
    r.add_argument("--primary-qscale", type=float, help="主口径 logit 尺度（默认 1；压力档只报退化倍数）")
    r.add_argument("--stress-mult", type=float, help="压力档允许的相对退化倍数（默认 1.5）")
    r.add_argument("--no-acc", action="store_true", help="跳过精度探针（只在你确定逐位一致时用）")
    r.add_argument("--report", default=None, metavar="PATH",
                   help="按题面六问生成实测报告 report.md（用实测数据填，不编）")
    r.add_argument("--bench-std", default=None, metavar="PATH",
                   help="把本次实测写成 opbench 口径的 results/bench_std.json。"
                        "**这是交付物的唯一合法来源**：手写的同形状文件不满足"
                        "「由引擎驱动」的可复现契约")
    r.add_argument("--deliver", default=None, metavar="PATH",
                   help="引擎生成的 bench_std.json **直接写到交付位置**"
                        "（= --bench-std + 建父目录 + 形状名校验）。"
                        "这是「信任环」的落点：交付的数字就是引擎测的数字，"
                        "agent 不需要也不应该另写一份（2026-11-29）。")
    r.add_argument("--force", action="store_true", help="允许重跑已证伪的变体")
    # ★ FIX16（attempt-68 死锁）：诊断通道 —— 非 HIP 候选在强制 HIP 卡上只产
    #   诊断数的唯一合法入口。准入判据在 engine/deadlock.py；交付类参数硬拒。
    r.add_argument("--diagnostic", action="store_true", dest="diagnostic",
                   help="诊断模式：只产诊断数（判定归成 CALIBRATION_ONLY，不进 "
                        "claim/bench_std/best）。候选须写 purpose: calibration + "
                        "diagnostic_only: true（rule_id gate.language.diagnostic_optin）")
    # ★ FIX16：冠军重测的第二个合法开关（与 --force 同一判据轴）。
    #   冠军转正后已是 ACCEPTED，重测只作校准 → 标 CALIBRATION_ONLY。
    #   FIX7 的 `--e2e` 转正优先级更高（真交付路径不受影响）。
    r.add_argument("--recalibrate", action="store_true", dest="recalibrate",
                   help="冠军重测（校准）：允许重测当前冠军，判定标 CALIBRATION_ONLY"
                        "（不声称收益、不进 best/冠军）")
    r.add_argument("--bench-uuid-map", default=None, metavar="A=B,C=D",
                   help="把卡内形状名映射成题面 uuid（如 prefill-8k=pub-8192）。"
                        "不映射时 bench_std 用的是卡内名字，**不合题面**")
    r.add_argument("--base-impl", default=None, dest="base_impl", metavar="VARIANT",
                   help="显式指定本轮 base（变体名）。默认由引擎取 "
                        "knowledge/best_known.json 的当前最强；显式覆盖会在记录里标 "
                        "`base_provenance=agent-override`，且 base≠当前最强时 "
                        "ACCEPTED 降级为 ACCEPTED_VS_TASK_BASELINE")
    r.add_argument("--e2e", default=None, metavar="CMD",
                   help="端到端质量门命令（A1）。微基准判定为 "
                        "ACCEPTED_NUMERICS_PENDING_E2E 时执行它：rc=0 → 转正为 "
                        "ACCEPTED；rc≠0 → REJECTED_ACCURACY。不传则不转正"
                        "（不会把「没测」读成「过了」）")
    r.add_argument("--impl-str", default=None, metavar="TEXT",
                   help="写进 bench_std 的 impl 字段（agent 指定自己的入口；"
                        "默认写成卡的 ab.py）")
    r.add_argument("--promote-to-card", action="store_true", dest="promote_to_card",
                   help="晋升基线时**同时回写卡片**（candidates.yaml 的 defaults.base "
                        "与 variants.yaml 的 role）。默认只写 runs/loop/base.json "
                        "（运行态），加这个开关才改用户文件")
    r.add_argument("--allow-promote-worse", action="store_true", dest="allow_promote_worse",
                   help="允许把比当前基线更慢的实现晋升（默认只晋升不慢于基线的）")
    r.add_argument("--json", action="store_true", dest="json_out",
                   help="末行输出本次记录的结构化 JSON（驱动方只读它，"
                        "不再 glob runs/loop/*.jsonl —— AUDIT-STRUCTURE S2）")
    r.add_argument("--analysis", default=None, metavar="PATH",
                   help="analysis.md（五段式模板，见 engine/templates/analysis.md）；"
                        "缺段 → WARN 并写进记录（软校验，不拦跑）")

    pb = sub.add_parser(
        "probe",
        help="探索性测量：一次 bench 出数，不进账本、不走六道门、永不可 claim")
    pb.add_argument("--variants", default=None, metavar="A,B",
                    help="逗号分隔的变体名（必填）")
    pb.add_argument("--shape", default="s0", metavar="S",
                    help="shapes.yaml 档位名（默认 s0）")
    pb.add_argument("--rounds", type=int, default=3,
                    help="每变体测量轮数（默认 3；probe 只要秒级）")
    pb.add_argument("--json", action="store_true", dest="json_out",
                    help="stdout 只输出一段 JSON（日志走 stderr）")

    i = sub.add_parser("impl-broken", help="实现级失败：修实现，不耗方向预算")
    i.add_argument("tag")
    i.add_argument("--reason", required=True)
    i.add_argument("--json", action="store_true", dest="json_out",
                   help="末行输出 {ok,action,tag,why}")

    d = sub.add_parser("direction-refuted", help="方向级失败：回 constrain 重定约束")
    d.add_argument("tag", nargs="?")
    d.add_argument("--direction", help="直接点名方向（候选已不在队列里时用）")
    d.add_argument("--reason", required=True)
    d.add_argument("--evidence", action="append", default=[], metavar="TYPE:TEXT",
                   help="证否证据，可重复；至少两条**不同口径**（kernel:/e2e:/pmc:/isa:）"
                        "或一条 cost_account: 流量账。单一口径「更慢」不足以否方向")
    d.add_argument("--json", action="store_true", dest="json_out",
                   help="末行输出 {ok,action,tag,why}")

    dr = sub.add_parser(
        "direction-reopen",
        help="用新机制证据重开已封方向（不自动重开；旧证伪记录保留）")
    dr.add_argument("--direction", default=None, help="要重开的方向 id")
    dr.add_argument("--tag", default=None,
                    help="或给一个已登记候选，按它的 direction 重开")
    dr.add_argument("--reason", default="", help="为什么旧证伪的前提已不成立")
    dr.add_argument("--evidence", action="append", default=[], metavar="TYPE:TEXT",
                    help="新机制证据，≥1 条；type 只能是 pmc/isa/profile/source/"
                         "cost_account（「再慢一次」这类旧口径不算）")
    dr.add_argument("--json", action="store_true", dest="json_out",
                    help="末行输出 {ok,action,direction,previous_refutes,evidence}")

    st = sub.add_parser("stalled",
                        help="变慢但结构变了：留作父代，不计方向预算、不封方向")
    st.add_argument("tag")
    st.add_argument("--reason", required=True, help="为什么这次更慢（机制）")
    st.add_argument("--what-changed", required=True, dest="what_changed",
                    help="结构上变了什么（父代复用要看这个）")
    st.add_argument("--ratio", help="相对 parent 的耗时比（>1 表示更慢），有就写")
    st.add_argument("--direction", help="候选已不在队列里时直接点名方向")
    st.add_argument("--json", action="store_true", dest="json_out",
                    help="末行输出 {ok,action,tag,why}")

    f = sub.add_parser("refute", help=argparse.SUPPRESS)   # 已拆分，保留只为给出迁移提示
    f.add_argument("tag", nargs="?")
    f.add_argument("--reason")
    f.add_argument("--json", action="store_true", dest="json_out",
                   help="末行输出 {ok,action,tag,why}")

    v = sub.add_parser("verify", help="跑候选的 done_when；rc=0 才允许 adopted")
    v.add_argument("--tag", required=True)
    v.add_argument("--allow-no-record", action="store_true",
                   help="允许没有 run 记录也 verify（仅用于纯构建/契约类候选）")
    v.add_argument("--json", action="store_true", dest="json_out",
                   help="末行输出 {ok,action,tag,why}")

    a2 = sub.add_parser("adopt", help="旧名，等价于 verify（完成判定由命令裁决）")
    a2.add_argument("tag")
    a2.add_argument("--json", action="store_true", dest="json_out",
                    help="末行输出 {ok,action,tag,why}")

    dg = sub.add_parser(
        "diagnose",
        help="explore/advance 之前的决策门：roofline.json 的 layer → tune/structure/补分析")
    dg.add_argument("--json", action="store_true", dest="json_out",
                    help="机器可读输出（{ok,action,diagnose}）")

    pd = sub.add_parser(
        "paired",
        help="4 轮 AB/BA 配对测量：四轮全过噪声门才算 improved（单次 3×MAD 之外的复测门）")
    pd.add_argument("--control", required=True, help="对照组 tag（候选 id 或已实现变体名）")
    pd.add_argument("--candidate", required=True, help="候选组 tag")
    pd.add_argument("--rounds", type=int, default=4,
                    help="轮数（默认 4 = hygon 配对门；少于 4 拒绝）")
    pd.add_argument("--max-regression-pct", type=float, default=5.0,
                    dest="max_regression_pct",
                    help="每 case 允许的最大退化百分比（默认 5%%）")
    pd.add_argument("--noise-pct", type=float, default=2.0, dest="noise_pct",
                    help="噪声门百分比（默认 2%%：四轮比值都要 > 1/(1-noise)）")
    pd.add_argument("--shape", default=None, help="adapter 的形状名（默认用卡的 bench_args）")
    pd.add_argument("--measure-mode", default=None, dest="measure_mode")
    pd.add_argument("--allow-busy", action="store_true", dest="allow_busy",
                    help="窗口 HCU≥20%% 时仍要跑（默认拒跑；脏窗口的数不能进结论）")
    pd.add_argument("--timeout", type=int, default=600)
    pd.add_argument("--json", action="store_true", dest="json_out",
                    help="机器可读输出（{ok,action,control,candidate,status,...}）")

    tb = sub.add_parser(
        "toolbox",
        help="引擎工具清单：按状态给出可复制的检查器命令（真源 engine/toolbox.py）")
    tb.add_argument("--stage", default=None,
                    help="按状态渲染（no_candidate / has_candidate / has_champion）")
    tb.add_argument("--all", action="store_true", help="全部工具明细（含 when）")
    # ★ 2026-12-05 修：`--show <id>` 曾不存在，导致 `scripts/mcp_toolbox_server.py`
    #   里 10 个 MCP tool 全部 rc=2（unrecognized arguments）。它们在 agent 的
    #   CLAUDE.md 工具表上排第 5–11 位，真臂实测因此 0–1 次 MCP 调用。
    #   这里补回，并用 `toolbox.by_id` 做**精确匹配**（不模糊猜 id）。
    tb.add_argument("--show", default=None, metavar="TOOL_ID",
                    help="只打印一条工具的明细与可复制命令（MCP tool 的入口）")
    tb.add_argument("--check", action="store_true",
                    help="自检：TOOLS 的 path 全存在 + STAGE_ORDER 与 TOOLS 一致")
    tb.add_argument("--selfcheck", action="store_true", dest="selfcheck",
                    help="逐条验证每条工具的脚本存在且 `--help` 可执行"
                         "（给 agent 的命令必须条条能跑；2026-12-03 路径基准事故）")

    ab = sub.add_parser(
        "ablate",
        help="冠军 top-2 归因：attribution=ms_ablated−ms_champion；缺消融件=None（unknown）")
    ab.add_argument("--champion", required=True, help="冠军 tag（要有 run 记录）")
    ab.add_argument("--changes", default=None,
                    help="逗号分隔的改动名（candidates.yaml 的 methods.id）")
    ab.add_argument("--baseline", default=None,
                    help="归因基准 tag（默认从冠军记录/方法推断）")
    ab.add_argument("--limit", type=int, default=2,
                    help="只做 top-2 改动（硬上限 2，控制成本）")
    ab.add_argument("--json", action="store_true", dest="json_out",
                    help="机器可读输出（{ok,action,champion,status,changes,...}）")

    a = ap.parse_args()
    a.card = Path(a.card).resolve()
    _fake = _fake_card_dir_problem(a.card)
    if _fake:
        print("拒绝跑：" + _fake)
        return 2
    if _DEGRADED:
        return _missing_module(a)
    # claim 的 --tag 在 --json 下可以缺省（输出 NO_RECORD 契约行）；人读路径
    # 仍按原来的必填处理（argparse 式报错、rc=2），默认行为不变。
    if a.cmd == "claim" and a.tag is None and not _want_json(a):
        ap.error("the following arguments are required: --tag")
    handler = {"status": cmd_status, "next": cmd_next, "do": _cmd_do,
               "record": cmd_record,
               "claim": cmd_claim, "promote": cmd_promote, "queue": cmd_queue, "run": cmd_run,
               "probe": cmd_probe,
               "report": cmd_report, "enumerate": cmd_enumerate,
               "resume": cmd_resume,
               "impl-broken": cmd_impl_broken,
               "direction-refuted": cmd_direction_refuted,
               "stalled": cmd_stalled,
               "direction-reopen": cmd_direction_reopen,
               "refute": cmd_refute, "verify": cmd_verify,
               "adopt": cmd_adopt,
               # 自研层（判据/实现分别在 engine/selfdev.py / engine/paired.py /
               # engine/ablate.py；这里只做注册，不写第二份判据）
               "diagnose": lambda x: _engine("selfdev").cmd_diagnose(x),
               "toolbox": lambda x: _cmd_toolbox(x),
               "paired": _retired_paired,
               "ablate": _retired_ablate}[a.cmd]
    if not _want_json(a):
        try:
            return handler(a) or 0
        finally:
            _flush_purpose_warnings()
    # --json 契约：日志走 stderr，stdout 只留契约行。命令自己没给契约行时，
    # 兜底给一条 `{ok,action,tag,why}`（写命令的失败路径就是这么来的）。
    real = _OUT.begin_json()
    sys.stdout = sys.stderr
    rc, why = 0, ""
    try:
        rc = handler(a) or 0
    except Exception as exc:                     # noqa: BLE001
        # 命令内部炸了也要守住契约：traceback 走 stderr，stdout 末行仍是结构化失败。
        traceback.print_exc(file=sys.stderr)
        rc, why = 1, "%s: %s" % (type(exc).__name__, exc)
    finally:
        if not _OUT.json_emitted():
            _json_line(json.dumps({"ok": rc == 0, "action": a.cmd,
                                   "tag": getattr(a, "tag", None), "reason": why},
                                  ensure_ascii=False))
        sys.stdout = real
        _OUT.end_json()
        _flush_purpose_warnings()
    return rc

if __name__ == "__main__":
    sys.exit(main())
