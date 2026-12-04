#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""branch —— K-Branch 运行器的**生成骨架**：空间 → 生成 → 体检。

它是什么、不是什么
------------------
是：把「同一方法 × K 组超参」变成一个**可落盘、可体检、可交给引擎去测**的分支列表：
    1. **展开空间**：`--space` 的笛卡尔积 → 组合列表；超 `--max-branches` 截断并告警
    2. **生成分支**：triton 走**基准实现源码的文本参数替换**；hip 走 `forge_step`
       （kernel_scaffold 模板 → hipcc 编译 → inspect_so 体检）；每个分支落在
       `<卡>/../branch-<tag>/<组合hash>/`（**不写进卡目录**，不污染卡）
    3. **体检**：Triton 分支必须过 `python3 -m py_compile`；HIP 分支必须过
       `inspect_so` 的 private==0 / VGPR<=256 / threads 与 `__launch_bounds__` 一致，
       不过的分支 `status=failed`，**不进入候选**

不是（这是本文件与 loop.py 的分工，不要在这里补）：
    - **不实现计时**。选优必须复用 `loop.py run` 的同口径（event_batched、同批 base
      重测、50 iters、L2 flush 在 event 对之外、acc_probe、3×MAD），另写计时器就是
      重犯 `/tmp/sweep.py` 那次「12 组全平」的口径错误。
    - **不调 loop.py**：本文件只产出「可测的东西 + 体检证据」，不跑实验、不判定。
    - **不写 runs/**：账本/交付物只能由引擎写（见 engine/receipts.py 的写权边界）。
    - 不选优、不排序、不宣布结论。`design_space.py` 的模型预测不准，这里也**不用它选优**。

为什么 Triton 分支用「文本参数替换」而不是重新生成
------------------------------------------------
上一轮 agent 的真实 baseline 是 `baselines/impl.py` 里手写的 Triton kernel + `CFG`
dict；`BM`/`BK`/`num_warps` 这些旋钮就写在源码文本里（如 `g1=dict(BM=128, ...)`）。
从零生成一个 Triton 骨架（kernel_scaffold 的 triton 模板只有 reduce-lastdim）会得到
**另一个实现**，测出来的差异里混着结构差异，不是「同方法 × K 超参」。
所以这里只做**最小、可审计**的替换：把 `<参数>=<数字>` 换成新值，其余一个字不动。
找不到锚点（参数名根本不在源码里）→ `Unsplittable`，明确失败，绝不糊弄一个假分支。

用法
----
    python3 -I scripts/branch.py --card <卡目录> --tag <候选tag> \\
        --space '{"g1.BM":[64,128,256],"backend":["triton"],"threads":[128,256]}' \\
        --max-branches 6 [--dry-run] [--json]

空间语义
--------
- `backend` 是**维度**（必须是 `triton` 或 `hip`），不写默认 `["triton"]`；
  它不进分支的 `params`，但进组合 hash（同参数不同 backend 是两个分支）。
- 其它键是**参数轴**，值必须是整数；键支持 `作用域.参数` 形式（如 `g1.BM`），
  只替换该作用域（`g1=dict(...)`）里的锚点；不带作用域表示替换源码中**全部**
  同名锚点（如 `BM` 会把 g1/g2/comb 的 `BM=` 一起换掉）。
- 名字大小写敏感（`BM` ≠ `bm`），因为它是源码里的字面量。

交付给 loop.py 接线的契约（本文件**只保证**这些）
----------------------------------------------
- 分支目录：`<卡>/../branch-<tag>/<组合hash>/`
- 每分支落 `branch.json`（id/backend/params/status/failed_why/impl_path/entry/health）
- Triton：`<分支目录>/<基准文件名>`（如 `impl.py`），兄弟 `.py`（如 `kernels.py`）原样复制
- HIP：`<分支目录>/<hash>.hip` + `<分支目录>/<hash>.so`
- `entry`：Triton 分支用 `_common.py` 里 `m.<fn>` 的引用 + AST 推断（如 `moe_layer`）；
  HIP 分支用模板的 host 入口（fused-add-reduce → `fused_rms_launch`）
- 选优留给 loop.py：`loop.py run <branch-tag> --impl-str <impl_path>:<entry>` 同口径测

退出码
------
0  至少一个分支 `ready`（或 fatal 之前的正常完成）
1  所有分支都 `failed`（JSON 仍会完整打印，**不崩**）
2  参数/卡/空间非法（fatal）
"""
import argparse
import ast
import hashlib
import itertools
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:          # `-I` 不把脚本目录放进 sys.path
    sys.path.append(str(SCRIPTS))

# 与 forge_step 同口径的体检门限。不是可调参数：private>0 是「慢 3.3 倍且不报错」，
# VGPR>256 是溢出前兆，两者都属于「跑得动但算错/慢得莫名」，没有放松的余地。
MAX_VGPR = 256

VALID_BACKENDS = ("triton", "hip")


class BranchError(RuntimeError):
    """分支生成失败（带可读原因，写进 failed_why）。"""


class Unsplittable(BranchError):
    """文本替换找不到锚点 —— 该空间在这个实现上不可切成同方法分支。"""


class FatalError(RuntimeError):
    """参数/卡/空间非法：CLI 直接失败（exit 2），不产出分支。"""


# ---------------------------------------------------------------- 空间展开

def parse_space(text):
    """`--space` JSON → (axes, backends)。axes 保持 JSON 插入顺序（确定性）。

    反向要求（fatal，不静默吞）：
      - 不是 JSON 对象 / 空对象 → 报错
      - 轴值不是非空 list → 报错
      - 非 backend 轴的每个值必须是 int（bool 不算 int）
      - backend 只接受 triton/hip
    """
    try:
        raw = json.loads(text)
    except ValueError as e:
        raise FatalError("--space 不是合法 JSON：%s" % e)
    if not isinstance(raw, dict) or not raw:
        raise FatalError("--space 必须是 {参数: [值...]} 形式的 JSON 对象")
    axes, backends, has_backend = [], [], False
    for name, vals in raw.items():
        if not isinstance(vals, list) or not vals:
            raise FatalError("空间轴 %r 的值必须是非空 list，收到 %r"
                             % (name, vals))
        if name == "backend":
            bad = [v for v in vals if v not in VALID_BACKENDS]
            if bad:
                raise FatalError("backend 只支持 %s，收到 %r"
                                 % ("/".join(VALID_BACKENDS), bad))
            backends = [str(v) for v in vals]
            has_backend = True
        else:
            for v in vals:
                if isinstance(v, bool) or not isinstance(v, int):
                    raise FatalError(
                        "参数 %r 的值必须是整数（源码里替换的是字面量），收到 %r"
                        % (name, v))
        axes.append((name, vals))
    if not has_backend:
        # 不写 backend 时的默认：只造 Triton 分支。C1 要求卡里的 branch_space
        # 显式写 backend 维度（否则攻击不到 VGPR），这里是 CLI 的兜底默认。
        axes.append(("backend", ["triton"]))
        backends = ["triton"]
    return axes, backends


def expand_space(axes, max_branches):
    """笛卡尔积 → 组合列表（截断到 max_branches）。返回 (combos, space_size, truncated)。

    `space_size` 是**截断前**的完整空间大小 —— 只有它才能说明「这次只看了几成」。
    """
    space_size = 1
    for _, vals in axes:
        space_size *= len(vals)
    combos = []
    for prod in itertools.product(*(vals for _, vals in axes)):
        row = dict(zip((name for name, _ in axes), prod))
        backend = row.pop("backend")
        combos.append({"backend": backend, "params": row})
        if len(combos) >= max_branches:
            break
    return combos, space_size, space_size > len(combos)


def combo_hash(combo):
    """组合 hash（backend + params 的规范 JSON 的 sha256 前 10 位）。

    只由语义决定：同一组合永远同一个目录，重跑是幂等覆盖而不是堆目录。
    """
    canon = json.dumps({"backend": combo["backend"], "params": combo["params"]},
                       ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:10]


# ---------------------------------------------------------------- 基准实现定位

def _read_yaml(path):
    """读 yaml；坏文件返回 {}（生成器不能因为一张卡的 yaml 格式问题就崩）。"""
    try:
        import yaml
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return data if isinstance(data, dict) else {}
    except Exception:                               # noqa: BLE001
        return {}


def _decl_impl(card):
    """`candidates.yaml::defaults.impl`（`path:entry — 说明`）→ (path, entry)。"""
    decl = str((_read_yaml(card / "candidates.yaml").get("defaults") or {})
               .get("impl") or "").strip()
    if not decl:
        return None, None
    head = decl.split("—", 1)[0].strip()
    if ":" in head:
        path, entry = head.split(":", 1)
        return path.strip(), entry.strip() or None
    return head, None


def resolve_base(card, tag, impl_override, warnings):
    """定位 `--tag` 对应的**基准实现源码**。返回 {path, source, via, entry}。

    优先级（每一步都写清来源，便于审计「这个分支是从哪份源码切出来的」）：
      ① `--impl` 显式覆盖
      ② variants.yaml：candidate.tag → candidate.variant → variant.source 里的 .py 路径
      ③ candidates.yaml::defaults.impl 的 `path`
      ④ `<卡>/baselines/impl.py`
      ⑤ `<卡>/_common.py`
    找不到就抛 BranchError —— 让 Triton 分支逐个 failed，而不是编一个来源。
    """
    if impl_override:
        p = Path(impl_override)
        for q in ([p] if p.is_absolute() else
                  [Path.cwd() / p, card / p, REPO / p]):
            if q.is_file():
                path = q.resolve()
                return {"path": path,
                        "source": path.read_text(encoding="utf-8"),
                        "via": "--impl 显式指定", "entry": None}
        raise BranchError("--impl %r 不是存在的文件" % impl_override)

    cand = _read_yaml(card / "candidates.yaml")
    var = _read_yaml(card / "variants.yaml")
    variants = {v.get("name"): v for v in (var.get("variants") or [])
                if isinstance(v, dict) and v.get("name")}
    # tag 既可能是 variant 名，也可能是 candidate id（后者通过 candidates.yaml.variant 映射）
    names = [tag]
    for c in cand.get("candidates") or []:
        if isinstance(c, dict) and c.get("id") == tag and c.get("variant"):
            names.insert(0, str(c["variant"]))
            break

    found = None
    for vn in names:
        v = variants.get(vn)
        if not v:
            continue
        src = str(v.get("source") or "")
        m = re.search(r"([A-Za-z0-9_][A-Za-z0-9_./-]*\.py)", src)
        if not m:
            continue
        rel = m.group(1)
        for q in (card / rel, REPO / rel, Path.cwd() / rel):
            if q.is_file():
                found = {"path": q.resolve(), "via": "variants.yaml:%s.source" % vn}
                break
        if found:
            break

    decl_path, decl_entry = (None, None)
    if not found:
        decl_path, decl_entry = _decl_impl(card)
        if decl_path:
            for q in (card / decl_path, REPO / decl_path,
                      Path.cwd() / decl_path):
                if q.is_file():
                    found = {"path": q.resolve(),
                             "via": "candidates.yaml:defaults.impl"}
                    break

    if not found:
        for rel in ("baselines/impl.py", "_common.py"):
            q = card / rel
            if q.is_file():
                found = {"path": q.resolve(), "via": "回落:%s" % rel}
                warnings.append("tag %r 没有可解析的 variants.source，"
                                "回落基准实现 %s（来源：%s）"
                                % (tag, rel, found["via"]))
                break
    if not found:
        raise BranchError(
            "卡 %s 里找不到基准实现源码（试过 variants.yaml→candidates.yaml"
            "→baselines/impl.py→_common.py）；用 --impl 显式给一个 .py"
            % card)

    found["source"] = found["path"].read_text(encoding="utf-8")
    found["entry"] = decl_entry
    if found["path"].name not in ("impl.py", "_common.py"):
        warnings.append("基准实现是 %s（非 impl.py/_common.py），"
                        "后续 loop.py 接线时注意入口约定" % found["path"].name)
    return found


def detect_entry(card, base_path, src, explicit, decl_entry, warnings):
    """推断分支入口（branch.json / loop.py --impl-str 用）。

    顺序：
      ① `--entry` / candidates.yaml::defaults.impl 里声明的入口
      ② `_common.py` 里 `m.<fn>` / `impl.<fn>` 的引用（A 臂交付卡的真实入口就在这里，
         如 `lambda *a, **kw: m.moe_layer(*a)` → `moe_layer`）
      ③ 若基准是 `_common.py` 本身 → `get_runner`（loop.py 的变体工厂入口）
      ④ AST 里最后一个非下划线顶层函数（兜底；不确定时只告警，不假装确定）
    """
    if explicit:
        return explicit
    if decl_entry:
        return decl_entry
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    funcs = [n.name for n in tree.body
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
             and not n.name.startswith("_")]
    common = card / "_common.py"
    if common.is_file():
        try:
            text = common.read_text(encoding="utf-8")
        except OSError:
            text = ""
        for m in re.finditer(r"\b(?:m|impl|mod|module)\.([A-Za-z_]\w*)\s*\(", text):
            nm = m.group(1)
            if nm in funcs:
                return nm
    if base_path.name == "_common.py" and "get_runner" in funcs:
        return "get_runner"
    if funcs:
        warnings.append("入口是 AST 兜底推断的（%r），不确定时用 --entry 显式指定"
                        % funcs[-1])
        return funcs[-1]
    return None


# ---------------------------------------------------------------- Triton 生成

def _replace_anchors(text, pname, value):
    """把文本里的 `<pname>=<数字>` 全部换成 `<pname>=<value>`。返回 (新文本, 命中数)。

    `(?<![\\w.])` 防止把 `num_warps` 里的 `warps` 当成锚点、也防止改 `x.BM=...`
    这种属性赋值（那是别的语义，不该被参数扫描改）。
    """
    pat = re.compile(r"(?<![\w.])" + re.escape(pname) + r"\s*=\s*-?\d+(?![\w.])")

    def _sub(_m):
        return "%s=%d" % (pname, value)

    return pat.subn(_sub, text)


def _scope_span(src, scope):
    """找 `scope = dict(...)` / `scope = {...}` 的作用域区间 [start, end)。

    返回 None 表示源码里没有这个作用域（→ Unsplittable，而不是退化成全局替换：
    全局替换一个拼错的作用域名会悄悄改错地方）。
    """
    for opener, closer in (("dict(", ")"), ("{", "}")):
        pat = re.compile(r"(?<![\w.])" + re.escape(scope)
                         + r"\s*=\s*" + re.escape(opener))
        m = pat.search(src)
        if not m:
            continue
        start = m.end() - 1          # opener 的最后一个字符：`(` / `{`
        depth = 0
        for i in range(start, len(src)):
            ch = src[i]
            if ch == opener[-1]:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    return (m.start(), i + 1)
        return None
    return None


def apply_substitutions(src, params):
    """按 params 顺序做文本替换。返回 (新源码, {参数: 命中次数})。

    找不到锚点 → Unsplittable（带「试过什么」的原因，便于人判断是参数名写错、
    还是这份实现本来就没有这个旋钮）。
    """
    hits = {}
    for name, value in params.items():
        if "." in name:
            parts = name.split(".")
            if len(parts) != 2 or not all(parts):
                raise Unsplittable(
                    "Unsupported: 参数 %r 形式不支持（只支持 `参数` 或 "
                    "`作用域.参数`）" % name)
            scope, pname = parts
            span = _scope_span(src, scope)
            if span is None:
                raise Unsplittable(
                    "Unsplittable: 参数 %r 找不到作用域 %r（源码里没有 "
                    "`%s = dict(...)` / `%s = {...}`）"
                    % (name, scope, scope, scope))
            head, region, tail = src[:span[0]], src[span[0]:span[1]], src[span[1]:]
            new_region, n = _replace_anchors(region, pname, value)
            if n == 0:
                raise Unsplittable(
                    "Unsplittable: 参数 %r 在作用域 %r 里找不到 `%s=<数字>` 形式的锚点"
                    % (name, scope, pname))
            src = head + new_region + tail
        else:
            src, n = _replace_anchors(src, name, value)
            if n == 0:
                raise Unsplittable(
                    "Unsplittable: 参数 %r 在基准实现里找不到 `%s=<数字>` 形式的锚点"
                    "（参数名大小写敏感；实现里没这个旋钮就是不可切）"
                    % (name, name))
        hits[name] = n
    return src, hits


def anchor_hits(src, name):
    """参数轴在源码里能命中几个锚点（0 = 不可切）。只用于**预检告警**，
    真正的替换仍走 apply_substitutions（那里失败会带完整原因）。"""
    if "." in name:
        parts = name.split(".")
        if len(parts) != 2 or not all(parts):
            return 0
        span = _scope_span(src, parts[0])
        if span is None:
            return 0
        return _replace_anchors(src[span[0]:span[1]], parts[1], 0)[1]
    return _replace_anchors(src, name, 0)[1]


def copy_siblings(base_path, outdir):
    """把基准实现同目录的兄弟 .py 一起复制（如 impl.py 依赖 kernels.py）。

    不复制的原因不是省事：Triton 分支要做 `py_compile` 之后被 loop.py 真正 import，
    少了 kernels.py 会「编译过、一跑就 ImportError」，那是最难查的失败。
    """
    copied = []
    for sib in sorted(base_path.parent.glob("*.py")):
        if sib.resolve() == base_path.resolve():
            continue
        dst = outdir / sib.name
        if not dst.exists():
            shutil.copy2(sib, dst)
        copied.append(sib.name)
    return copied


def make_triton_branch(card, tag, combo, base, branch_root, dry_run,
                       entry_override, warnings, branch_id=None):
    """生成一个 Triton 分支（文本替换 + py_compile 体检）。不测量。"""
    params = combo["params"]
    digest = combo_hash(combo)
    outdir = branch_root / digest
    impl_path = outdir / base["path"].name
    rec = {
        "id": branch_id,
        "backend": "triton",
        "params": dict(params),
        "dir": str(outdir),
        "status": "ready",
        "failed_why": None,
        "impl_path": str(impl_path),
        "entry": None,
        "health": None,
    }
    try:
        new_src, hits = apply_substitutions(base["source"], params)
        entry = detect_entry(card, base["path"], new_src, entry_override,
                             base.get("entry"), warnings)
        rec["entry"] = entry
        rec["substitutions"] = hits
        if dry_run:
            # 与 py_compile 等价的语法检查，但**不落盘**：dry-run 的契约是「只报告
            # 会不会成功，不产生任何文件」，而不是「先写一半再说」。
            compile(new_src, str(impl_path), "exec")
            rec["health"] = {"syntax": "ok", "py_compile": "skipped(dry-run)"}
            return rec
        outdir.mkdir(parents=True, exist_ok=True)
        impl_path.write_text(new_src, encoding="utf-8")
        rec["siblings"] = copy_siblings(base["path"], outdir)
        rc, msg = _py_compile(impl_path)
        if rc != 0:
            raise BranchError("HealthCheck: python3 -m py_compile 失败：%s"
                              % _tail(msg))
        rec["health"] = {"py_compile": "ok"}
    except BranchError as e:
        rec["status"] = "failed"
        rec["failed_why"] = str(e)
        # 诚实标注体检走到了哪一步：替换失败时 py_compile 根本没跑，不能写成 failed
        if rec.get("health") is None:
            rec["health"] = ({"generated": False, "reason": "替换失败，未进入编译"}
                             if isinstance(e, Unsplittable) else
                             {"py_compile": "failed"})
        if not dry_run:
            outdir.mkdir(parents=True, exist_ok=True)
            _write_branch_json(outdir, rec)
    except (SyntaxError, ValueError) as e:
        # 内存编译（dry-run）失败也走失败分支，不抛到顶层
        rec["status"] = "failed"
        rec["failed_why"] = "HealthCheck: 语法检查失败：%s: %s" % (type(e).__name__, e)
        rec["health"] = {"syntax": "failed"}
        if not dry_run:
            outdir.mkdir(parents=True, exist_ok=True)
            _write_branch_json(outdir, rec)
    else:
        if not dry_run:
            _write_branch_json(outdir, rec)
    return rec


def _py_compile(path):
    """真跑 `python3 -m py_compile`（不是等价物）——验收要求的就是这个口径。

    py_compile 会写 __pycache__；测完删掉，分支目录只留源码 + branch.json。
    """
    p = subprocess.run([sys.executable, "-m", "py_compile", str(path)],
                       capture_output=True, text=True, timeout=120)
    pycache = path.parent / "__pycache__"
    if pycache.is_dir():
        shutil.rmtree(pycache, ignore_errors=True)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def _tail(text, n=600):
    return (text or "").strip()[-n:]


def _write_branch_json(outdir, rec):
    """原子写 branch.json（给 loop.py 接线读；也让人能复盘失败原因）。"""
    tmp = outdir / ".branch.json.tmp"
    tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    tmp.replace(outdir / "branch.json")


# ---------------------------------------------------------------- HIP 生成

def _load_forge_step():
    """延迟 import：只跑 Triton 分支时不需要 forge_step/hipcc 这一套。"""
    try:
        import forge_step
        return forge_step
    except Exception as e:                          # noqa: BLE001
        raise BranchError("forge_step 不可用：%s: %s" % (type(e).__name__, e))


def _load_kernel_scaffold():
    try:
        import kernel_scaffold
        return kernel_scaffold
    except Exception as e:                          # noqa: BLE001
        raise BranchError("kernel_scaffold 不可用：%s: %s"
                          % (type(e).__name__, e))


def infer_hip_template(card_name):
    """从卡名推断 kernel_scaffold 模板。**只是默认值**，不确定就用 --template。"""
    name = card_name.lower()
    if "rmsnorm" in name and "add" in name:
        return "fused-add-reduce"
    if "norm" in name or "reduce" in name:
        return "reduce-lastdim"
    return "reduce-lastdim"


def pick_H(card):
    """从 shapes.yaml 选一个 H：优先 prefill-8k，否则取最大 H。取不到返回 None。"""
    data = _read_yaml(card / "shapes.yaml")
    hs = []
    for name, node in data.items():
        params = (node or {}).get("params") if isinstance(node, dict) else None
        if isinstance(params, dict) and isinstance(params.get("H"), int):
            hs.append((name, params["H"]))
    if not hs:
        return None
    for name, h in hs:
        if name == "prefill-8k":
            return h
    return max(h for _, h in hs)


def normalize_hip_params(card, template, raw_params, H):
    """空间参数 → kernel_scaffold 的完整参数 dict（缺的按 forge_step 的依据补）。

    这里复用 forge_step 的两条实测规则，不另立一套：
      - `choose_params(H)`：H 决定 (THREADS, WARPS, VEC) 的合法起点
      - `expected_vec(H, threads)`：H 必须恰好等于 THREADS*8*VEC（否则越界读/漏读，
        能编译、能跑、但算错 —— 这是本仓库反复踩过的坑，必须在生成前拦）
    """
    fs = _load_forge_step()
    ks = _load_kernel_scaffold()
    spec = ks.PARAM_SPECS.get(template) or {}
    if not spec:
        raise BranchError("ParamError: 模板 %r 不支持 --params（可选 %s）"
                          % (template, sorted(ks.PARAM_SPECS)))
    params = {}
    for k, v in raw_params.items():
        if k not in spec:
            raise BranchError("ParamError: 模板 %s 不认识参数 %r；支持 %s"
                              % (template, k, ", ".join(sorted(spec))))
        params[k] = v

    if "THREADS" in spec:
        if "THREADS" not in params and "WARPS" in params:
            params["THREADS"] = params["WARPS"] * 64
        if "THREADS" in params and "WARPS" not in params and "WARPS" in spec:
            if params["THREADS"] % 64:
                raise BranchError("ParamError: THREADS=%d 必须是 64 的倍数"
                                  "（threads = WARPS*64）" % params["THREADS"])
            params["WARPS"] = params["THREADS"] // 64

    if "VEC" in spec and "VEC" not in params:
        if "THREADS" in params:
            vec = fs.expected_vec(H, params["THREADS"]) if H else None
            if vec is None:
                raise BranchError(
                    "IllegalParams: H=%r 与 THREADS=%r 不匹配（需要 "
                    "H == THREADS*8*VEC, VEC∈1..8）；换 THREADS 或用 --shape 选档"
                    % (H, params.get("THREADS")))
            params["VEC"] = vec
        else:
            if H is None:
                raise BranchError(
                    "找不着 H：卡的 shapes.yaml 里没有 params.H，且空间没给 "
                    "THREADS/VEC；用 --template 前先确认形状，或用 --impl 手动给"
                    "分支")
            params.update(fs.choose_params(H))

    if "VEC" in params and H is not None:
        need = int(params.get("THREADS", 0)) * 8 * int(params["VEC"])
        if need != H:
            raise BranchError(
                "IllegalParams: H=%d != THREADS*8*VEC=%d（THREADS=%s, VEC=%s）。"
                "不等就是越界读或漏读：**能编译、能跑、但算错**，必须生成前拦。"
                % (H, need, params.get("THREADS"), params["VEC"]))

    try:
        return ks.resolve_params(template, params)
    except Exception as e:                          # ParamError 等
        raise BranchError("ParamError: %s: %s" % (type(e).__name__, e))


HIP_ENTRY = {"fused-add-reduce": "fused_rms_launch",
             "reduce-lastdim": "rmsnorm_kernel"}


def make_hip_branch(card, combo, branch_root, dry_run, template_override,
                    entry_override, branch_id=None):
    """生成一个 HIP 分支（kernel_scaffold → hipcc → inspect_so 体检）。

    dry-run 只验证「能生成 .hip 源码」（不落盘、不编译），因为验收明确不许在
    GPU 被占时真跑 HIP 编译；真生成模式下若 hipcc 不可用，本分支 failed，不崩。
    """
    params_raw = {str(k).upper(): v for k, v in combo["params"].items()}
    digest = combo_hash(combo)
    outdir = branch_root / digest
    template = template_override or infer_hip_template(card.name)
    rec = {
        "id": branch_id,
        "backend": "hip",
        "params": dict(combo["params"]),
        "dir": str(outdir),
        "status": "ready",
        "failed_why": None,
        "impl_path": str(outdir / ("%s.hip" % digest)),
        "entry": entry_override or HIP_ENTRY.get(template),
        "health": None,
        "template": template,
    }
    try:
        H = pick_H(card)
        params = normalize_hip_params(card, template, params_raw, H)
        rec["H"] = H
        rec["forge_params"] = params
        if dry_run:
            # 只验证到「源码能生成」：用临时目录走 forge_step.generate 的真实代码
            # 路径，随后临时目录被删 —— 分支目录不落盘。
            with tempfile.TemporaryDirectory(prefix="branch-hip-") as td:
                hip, src = fs_generate(template, params, Path(td) / ("%s.hip" % digest))
            rec["health"] = {"compiled": False, "checked": "dry-run: 仅生成",
                             "hip_lines": len(src.splitlines())}
            rec["impl_path"] = str(outdir / hip.name)
            return rec
        fs = _load_forge_step()
        outdir.mkdir(parents=True, exist_ok=True)
        hip, _src = fs.generate(template, params, outdir / ("%s.hip" % digest))
        so = outdir / ("%s.so" % digest)
        fs.compile_so(hip, so, params)
        prof = fs.inspect(so, threads=params.get("THREADS"))
        ok, probs = fs.health_check(prof, expect_threads=params.get("THREADS"))
        rec["health"] = {k: prof.get(k) for k in
                         ("vgpr", "private", "threads", "lds_used",
                          "cta_per_cu", "sgpr_spill")}
        rec["impl_path"] = str(hip)
        rec["so_path"] = str(so)
        if not ok:
            raise BranchError("HealthCheck: 体检不通过：\n  - " + "\n  - ".join(probs))
    except BranchError as e:
        rec["status"] = "failed"
        rec["failed_why"] = str(e)
        # 参数/形状问题会死在编译之前，health 必须空着而不是冒充「编译失败」
        rec["health"] = rec.get("health") or {"checked": "not-run"}
        if not dry_run:
            outdir.mkdir(parents=True, exist_ok=True)
            _write_branch_json(outdir, rec)
    except Exception as e:                          # noqa: BLE001
        # forge_step/hipcc/inspect_so 的异常一律变成「这一支 failed」，不让一个
        # 分支的编译失败带崩整个 K 分支生成。
        rec["status"] = "failed"
        rec["failed_why"] = "%s: %s" % (type(e).__name__, _tail(str(e), 900))
        rec["health"] = rec.get("health") or {"checked": "failed"}
        if not dry_run:
            outdir.mkdir(parents=True, exist_ok=True)
            _write_branch_json(outdir, rec)
    else:
        if not dry_run:
            _write_branch_json(outdir, rec)
    return rec


def fs_generate(template, params, out_hip):
    """薄封装：forge_step.generate（dry-run 里也走真实生成代码）。"""
    fs = _load_forge_step()
    return fs.generate(template, params, out_hip)


# ---------------------------------------------------------------- 汇总/输出

def build_branches(args):
    """跑完整条链：展开 → 逐分支生成 → 返回 (result, fatal)。"""
    card = Path(args.card).expanduser().resolve()
    if not card.is_dir():
        raise FatalError("--card %r 不是目录" % str(args.card))
    if not (card / "candidates.yaml").is_file() \
            and not (card / "shapes.yaml").is_file():
        raise FatalError("%s 不像算子卡（candidates.yaml 与 shapes.yaml 都不存在）"
                         % card)
    if args.max_branches < 1:
        raise FatalError("--max-branches 必须 >= 1")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", args.tag or ""):
        raise FatalError("--tag 只允许字母/数字/._-（它会进目录名）：%r" % args.tag)

    warnings = []
    axes, _backends = parse_space(args.space)
    combos, space_size, truncated = expand_space(axes, args.max_branches)
    if truncated:
        warnings.append(
            "空间共 %d 组，超过 --max-branches=%d，只生成前 %d 组（截断）；"
            "未列出的组合没有被生成/评估"
            % (space_size, args.max_branches, len(combos)))

    branch_root = card.parent / ("branch-%s" % args.tag)
    base = None
    base_err = None
    if any(c["backend"] == "triton" for c in combos):
        try:
            base = resolve_base(card, args.tag, args.impl, warnings)
        except BranchError as e:
            base_err = str(e)
    if base is not None:
        # 预检：空间里有轴在这份 Triton 基准实现里根本没有锚点 → 该轴上的分支
        # 注定 Unsplittable。提前告警，免得人看到「全 failed」还以为生成器坏了。
        dead = [name for name, _ in axes
                if name != "backend" and anchor_hits(base["source"], name) == 0]
        if dead:
            warnings.append(
                "参数轴 %s 在 Triton 基准实现 %s 里找不到锚点：这些轴上的 "
                "triton 分支会 Unsplittable（核对参数名大小写/作用域名，"
                "或从空间里去掉该轴）"
                % ("、".join(repr(x) for x in dead), base["path"].name))

    branches = []
    for i, combo in enumerate(combos):
        branch_id = "b%d" % i
        if combo["backend"] == "triton":
            if base is None:
                rec = _failed_record(combo, branch_root,
                                     "BaseSource: %s" % base_err, branch_id)
            else:
                rec = make_triton_branch(card, args.tag, combo, base, branch_root,
                                         args.dry_run, args.entry, warnings,
                                         branch_id)
        elif combo["backend"] == "hip":
            rec = make_hip_branch(card, combo, branch_root, args.dry_run,
                                  args.template, args.entry, branch_id)
        else:                                       # parse_space 已拦，防御性兜底
            rec = _failed_record(combo, branch_root,
                                 "UnknownBackend: %r" % combo["backend"],
                                 branch_id)
        rec["params"] = dict(rec.get("params") or combo["params"])
        rec["dir"] = str(rec.get("dir") or (branch_root / combo_hash(combo)))
        branches.append(rec)

    ready = sum(1 for b in branches if b["status"] == "ready")
    failed = len(branches) - ready
    result = {
        "ok": ready > 0,
        "tag": args.tag,
        "card": str(card),
        "dry_run": bool(args.dry_run),
        "space_size": space_size,
        "max_branches": args.max_branches,
        "truncated": truncated,
        "base_source": str(base["path"]) if base else None,
        "base_via": base["via"] if base else None,
        "entry_hint": base.get("entry") if base else None,
        "ready": ready,
        "failed": failed,
        "branches": branches,
        "warnings": warnings,
    }
    return result


def _failed_record(combo, branch_root, why, branch_id=None):
    digest = combo_hash(combo)
    outdir = branch_root / digest
    return {
        "id": branch_id,
        "backend": combo["backend"],
        "params": dict(combo["params"]),
        "dir": str(outdir),
        "status": "failed",
        "failed_why": why,
        "impl_path": None,
        "entry": None,
        "health": None,
    }


def print_human(result):
    print("card      %s" % result["card"])
    print("tag       %s%s" % (result["tag"],
                              "   [dry-run：不落盘，只做内存生成检查]"
                              if result["dry_run"] else ""))
    if result["base_source"]:
        print("基准实现  %s  （来源：%s；入口提示：%s）"
              % (result["base_source"], result["base_via"],
                 result["entry_hint"] or "待推断"))
    print("空间      组合 %d 组 × backend → %d 个分支（max %d%s）"
          % (result["space_size"], len(result["branches"]),
             result["max_branches"],
             "，已截断" if result["truncated"] else "，未截断"))
    print()
    print("%-4s %-7s %-38s %-7s %-7s %s"
          % ("id", "backend", "params", "status", "entry", "证据/原因"))
    for b in result["branches"]:
        params = json.dumps(b["params"], ensure_ascii=False, sort_keys=True)
        if len(params) > 36:
            params = params[:35] + "…"
        if b["status"] == "ready":
            if b["backend"] == "triton":
                ev = "py_compile ok" if not result["dry_run"] else "语法 ok(dry)"
            else:
                h = b.get("health") or {}
                ev = ("dry-run 仅生成 %d 行" % h["hip_lines"]
                      if h.get("checked") else
                      "vgpr=%s private=%s cta/cu=%s threads=%s"
                      % (h.get("vgpr"), h.get("private"),
                         h.get("cta_per_cu"), h.get("threads")))
        else:
            ev = (b["failed_why"] or "").splitlines()[0][:88]
        print("%-4s %-7s %-38s %-7s %-7s %s"
              % (b["id"], b["backend"], params, b["status"],
                 b["entry"] or "-", ev))
    print()
    print("汇总      ready %d / failed %d（空间 %d 组，%s）"
          % (result["ready"], result["failed"], result["space_size"],
             "截断" if result["truncated"] else "完整"))
    if result["failed"]:
        print("下一步    失败分支见 failed_why；可换参数名/作用域，或用 --impl "
              "指向含该旋钮的基准实现")
    if result["ready"]:
        print("下一步    选优**不要**在这里做：把分支交给 loop.py run 同口径实测"
              "（event_batched、同批 base、3×MAD），本脚本不计时")
    for w in result["warnings"]:
        print("告警      %s" % w)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="K-Branch 运行器骨架：空间 → 生成 → 体检（不测量）",
        epilog="示例：python3 -I scripts/branch.py --card <卡> --tag impl-a "
               "--space '{\"BM\":[64,128]}' --dry-run --json")
    ap.add_argument("--card", required=True, help="算子卡目录（含 candidates.yaml）")
    ap.add_argument("--tag", required=True,
                    help="候选 tag（决定输出目录 branch-<tag>/，也用于定位基准实现）")
    ap.add_argument("--space", required=True,
                    help='空间 JSON，如 \'{"g1.BM":[64,128],"backend":["triton"]}\'')
    ap.add_argument("--max-branches", type=int, default=6,
                    help="最多生成几个分支（默认 6；超出截断并告警）")
    ap.add_argument("--dry-run", action="store_true",
                    help="只做内存生成检查，**不落盘、不编译 HIP**")
    ap.add_argument("--json", action="store_true", help="机器可读输出")
    # 以下为接线用的可选覆盖（规格里没要求，但没有它们推断失败时只能硬编码）
    ap.add_argument("--impl", default=None,
                    help="显式指定 Triton 分支的基准实现源码（默认按 tag 推断）")
    ap.add_argument("--entry", default=None,
                    help="显式指定分支入口名（默认自动推断）")
    ap.add_argument("--template", default=None,
                    help="HIP 分支的 kernel_scaffold 模板（默认按卡名推断）")
    args = ap.parse_args(argv)

    try:
        result = build_branches(args)
    except FatalError as e:
        if args.json:
            print(json.dumps({"ok": False, "tag": args.tag, "error": str(e)},
                             ensure_ascii=False))
        else:
            print("ERROR: %s" % e, file=sys.stderr)
        return 2

    for w in result["warnings"]:
        print("WARN: %s" % w, file=sys.stderr)
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print_human(result)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
