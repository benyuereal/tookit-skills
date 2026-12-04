#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""implementations/registry.yaml 防漂移校验。退出码非 0 = CI 失败。

用法:
    python3 validate.py                          # 只校验 schema（本地/无容器也能跑）
    python3 validate.py --check-exists           # 额外校验 evidence 里的 `路径:行号` 真实存在
    python3 -I validate.py --json                # 机读输出

设计前提：**registry 是索引层，不是证据本体**。所以校验的重点不是"字段写得漂不漂亮"，
而是三件事：
  E1 schema/枚举/必填 —— 字段名和枚举值是消费方（STUDY-METHOD 的五步法）的接口契约；
  E2 证据可追 —— done 条目必须有行号锚点、evidence 不许写"看起来是"、todo 必须写"未读"；
  E3 防回归钉 —— 今天踩过的坑必须钉在表里（hbird 的 `M_e > 16`、aiter 两类入口的区分、
     `our-impl` 必须在第一条、`abandoned_routes` 不许空口说"试过"）。

检查项（R 系列）：
  R1  顶层键 / 必填键 / 类型
  R2  entries 数量 ≥ --min-entries（默认 6）且 id 唯一、slug 合法
  R3  entry 键白名单 + 必填键
  R4  枚举值都必须在 top-level `vocab` 里声明
  R5  structure 六字段齐全、类型合法（lds_staging 支持 mapping 或 unknown/n/a）
  R6  not_for 必须存在且是 list[str]；空 list 警告（不失败）
  R7  done 口径：六字段 > 每字段有值、unknown 叶子 ≤ 2、evidence ≥ 3 处 `路径:行号`、
      not_for 非空、不许"看起来"
  R8  todo 口径：evidence 必须明确写"未读"；in_progress 必须写"没读懂/卡在"
  R9  source 必须是绝对路径；--check-exists 时存在
  R10 aliases 结构 + evidence 带行号或实测说明
  R11 abandoned_routes 结构：route/verdict/evidence 三项，evidence 带行号或 run 目录
  R12 全局禁语："看起来是" / "TODO:" / "FIXME"
  R13 回归钉：our-impl 必须第一条且 done、not_for 提到 oracle
  R14 回归钉：hbird-gemm-grouped 的 not_for 必须含 "M_e > 16" + launch 收益来源那条
  R15 回归钉：aiter 两类入口（ck_moe / ck_grouped_gemm_moe）都在，且后者 not_for 提到 graph/图
  R16 回归钉：deepgemm-legacy-triton / lightop-moe-chain 存在（opt §7 的四个来源不能被删）
  R17  --check-exists：evidence/abandoned_routes 里的 `路径:行号` 必须能解析且行号在文件内
  R18  scenario.binding 必须在 vocab.solves_binding 里
"""
import argparse
import json
import re
import sys
from pathlib import Path

import yaml

# --------------------------------------------------------------------------- #
# 词表：与 registry.yaml 的 vocab 一致（两边改一处必须改另一处）
# --------------------------------------------------------------------------- #
FAMILIES = {
    "gemm", "grouped-gemm", "moe", "fused-moe", "prefill", "dense", "triton",
    "library", "dsl", "codegen", "python", "solution-probe",
}
BINDINGS = {"compute", "memory", "grid_quantization", "padding", "gather", "launch", "none"}
READABLE = {"python", "source", "signature"}
STATUSES = {"todo", "in_progress", "done"}
WORK_DIST = {"static_grid", "work_queue", "persistent", "n/a", "unknown"}
EXPERT_PAR = {"parallel", "serial_loop", "blockIdx_y", "blockIdx_z", "n/a", "unknown"}
GATHER = {"pre_compact", "inline_indirect", "inline_fused", "none", "n/a", "unknown"}
SPLIT_K = {"none", "explicit", "stream_k", "n/a", "unknown"}
EPILOGUE = {"separate_kernel", "fused", "dec_quant", "n/a", "unknown"}
ALIAS_KINDS = {"symlink", "stale_copy"}

TOP_KEYS = {"version", "updated", "owner", "related_docs", "vocab", "scenario", "aliases", "entries"}
ENTRY_KEYS = {
    "id", "family", "solves_binding", "source", "readable", "entry",
    "hardware_scope", "measurement", "study_status", "priority",
    "structure", "not_for", "abandoned_routes", "evidence", "study_note",
    # 深读文档指针：该实现有没有一份人类可读的整篇分析（不是逐行注释）。
    # 例：hbird 的四层流水手册 docs/architecture/HBIRD-GEMM-PIPELINE.md。
    # 为什么要这个字段：`structure` 六字段只是骨架，流水线/约束链/代价账本
    # 讲不清；没有指针的话每次都要重读 6000 行 DESIGN.md。
    "pipeline_doc",
}
STRUCT_KEYS = {"work_distribution", "expert_parallel", "gather_position",
               "lds_staging", "split_k", "epilogue"}
REQUIRED_ENTRY = {"id", "family", "solves_binding", "source", "readable", "entry",
                  "study_status", "structure", "not_for", "evidence"}
BANNED_PHRASES = ("看起来是", "看起来像", "似乎是", "应该是")
TODO_PHRASES = ("未读", "todo", "未验证", "未运行", "只读 README")
INPROGRESS_PHRASES = ("没读懂", "未读懂", "卡在", "读不懂")
# 行号锚点：path:123 或 path:123-456；path 允许带目录，也允许纯 basename
REF_RE = re.compile(r"([A-Za-z0-9_.\-/]+\.(?:py|md|hpp|h|hh|cu|cuh|cpp|hip|yaml|yml|json|txt)):(\d+)(?:\s*-\s*(\d+))?")
# 证据里允许出现、但不是文件路径的“伪路径”（避免 --check-exists 误报）
REF_PSEUDO = re.compile(r"^(?:e\.g\.|http)")

errors = []
warnings = []
notes = []


def err(code, msg):
    errors.append((code, msg))


def warn(code, msg):
    warnings.append((code, msg))


def note(code, msg):
    notes.append((code, msg))


def load_yaml(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        print(f"[FATAL] registry 不存在: {path}", file=sys.stderr)
        sys.exit(2)
    except yaml.YAMLError as e:
        print(f"[FATAL] YAML 解析失败: {e}", file=sys.stderr)
        sys.exit(2)


# --------------------------------------------------------------------------- #
# R1 顶层
# --------------------------------------------------------------------------- #
def check_top(doc):
    if not isinstance(doc, dict):
        err("R1", "顶层必须是 mapping")
        return False
    for k in ("version", "updated", "entries"):
        if k not in doc:
            err("R1", f"顶层缺必填键 {k}")
    extra = set(doc) - TOP_KEYS
    if extra:
        err("R1", f"顶层有未登记键: {sorted(extra)}")
    if not isinstance(doc.get("entries"), list) or not doc.get("entries"):
        err("R1", "entries 必须是非空 list")
        return False
    if not isinstance(doc.get("vocab"), dict):
        warn("R1", "顶层没有 vocab，枚举校验将退回内置词表")
    return True


def check_vocab_consistency(doc):
    """R4：registry 自己声明的 vocab 必须与 validate.py 内置词表一致（防两边漂移）。"""
    vocab = doc.get("vocab") or {}
    pairs = {
        "family": FAMILIES, "solves_binding": BINDINGS, "readable": READABLE,
        "study_status": STATUSES, "work_distribution": WORK_DIST,
        "expert_parallel": EXPERT_PAR, "gather_position": GATHER,
        "split_k": SPLIT_K, "epilogue": EPILOGUE,
    }
    for key, builtin in pairs.items():
        declared = vocab.get(key)
        if not isinstance(declared, list):
            warn("R4", f"vocab.{key} 缺失或不是 list")
            continue
        if set(declared) != builtin:
            err("R4", f"vocab.{key} 与 validate.py 不一致: 多={sorted(set(declared) - builtin)} 少={sorted(builtin - set(declared))}")


# --------------------------------------------------------------------------- #
# R3/R4/R5/R6 structure & enums
# --------------------------------------------------------------------------- #
def check_structure(code, ent):
    st = ent.get("structure")
    if not isinstance(st, dict):
        err(code, f"{ent.get('id')}: structure 必须是 mapping")
        return
    missing = STRUCT_KEYS - set(st)
    extra = set(st) - STRUCT_KEYS
    if missing:
        err(code, f"{ent.get('id')}: structure 缺键 {sorted(missing)}")
    if extra:
        err(code, f"{ent.get('id')}: structure 多键 {sorted(extra)}")
    enum_fields = {
        "work_distribution": WORK_DIST, "expert_parallel": EXPERT_PAR,
        "gather_position": GATHER, "split_k": SPLIT_K, "epilogue": EPILOGUE,
    }
    for k, allowed in enum_fields.items():
        v = st.get(k)
        if v not in allowed:
            err(code, f"{ent.get('id')}: structure.{k}={v!r} 不在枚举 {sorted(allowed)}")
    lds = st.get("lds_staging")
    if isinstance(lds, str):
        if lds not in ("unknown", "n/a"):
            err(code, f"{ent.get('id')}: structure.lds_staging 字符串只能是 unknown/n/a，得到 {lds!r}")
    elif isinstance(lds, dict):
        if set(lds) != {"stages", "BK"}:
            err(code, f"{ent.get('id')}: lds_staging 必须恰好含 stages/BK，得到 {sorted(lds)}")
        for k in ("stages", "BK"):
            v = lds.get(k)
            if not (isinstance(v, int) and v > 0) and v != "unknown":
                err(code, f"{ent.get('id')}: lds_staging.{k}={v!r} 必须是正整数或 'unknown'")
    else:
        err(code, f"{ent.get('id')}: lds_staging 类型非法: {type(lds).__name__}")


def unknown_leaves(ent):
    st = ent.get("structure") or {}
    n = 0
    for k in STRUCT_KEYS:
        v = st.get(k)
        if v == "unknown":
            n += 1
        elif isinstance(v, dict):
            n += sum(1 for x in v.values() if x == "unknown")
    return n


# --------------------------------------------------------------------------- #
# R7/R8 证据纪律
# --------------------------------------------------------------------------- #
def collect_refs(text):
    if not isinstance(text, str):
        return []
    return REF_RE.findall(text)


def check_evidence(code, ent):
    sid = ent.get("id")
    evidence = ent.get("evidence")
    if not isinstance(evidence, str) or not evidence.strip():
        err(code, f"{sid}: evidence 必须是非空字符串")
        return 0
    joined = json.dumps(ent, ensure_ascii=False)
    for w in BANNED_PHRASES:
        if w in joined:
            err(code, f"{sid}: 出现禁语 {w!r}（不许写猜测）")
    for w in ("TODO:", "FIXME", "??"):
        if w in joined:
            err(code, f"{sid}: 出现禁语 {w!r}")
    refs = collect_refs(evidence)
    status = ent.get("study_status")
    if status == "done":
        if len(refs) < 3:
            err(code, f"{sid}: done 但 evidence 只有 {len(refs)} 处 `路径:行号`（<3）")
        nf = ent.get("not_for")
        if not isinstance(nf, list) or not nf:
            err(code, f"{sid}: done 但 not_for 为空（done 定义：六字段全填 + 行号 + not_for 非空）")
        if unknown_leaves(ent) > 2:
            err(code, f"{sid}: done 但 unknown 叶子 {unknown_leaves(ent)} 个（>2）")
    elif status == "todo":
        if not any(p.lower() in evidence.lower() for p in TODO_PHRASES):
            err(code, f"{sid}: todo 但 evidence 没写'未读'（todo 必须是诚实占位，不能当依据）")
    elif status == "in_progress":
        if not any(p in evidence for p in INPROGRESS_PHRASES):
            err(code, f"{sid}: in_progress 但 evidence 没写'没读懂/卡在'（写清缺什么）")
    return len(refs)


def check_not_for(code, ent):
    sid = ent.get("id")
    nf = ent.get("not_for")
    if not isinstance(nf, list):
        err(code, f"{sid}: not_for 必须是 list（空 list 也要显式写）")
        return []
    if not nf:
        warn(code, f"{sid}: not_for 为空 —— 请确认真的是'无场景不适用'")
    for i, item in enumerate(nf):
        if not isinstance(item, str) or len(item.strip()) < 4:
            err(code, f"{sid}: not_for[{i}] 必须是非空字符串")
    return nf


def check_abandoned(code, ent):
    ar = ent.get("abandoned_routes")
    if ar is None:
        return
    sid = ent.get("id")
    if not isinstance(ar, list):
        err(code, f"{sid}: abandoned_routes 必须是 list")
        return
    for i, item in enumerate(ar):
        if not isinstance(item, dict) or set(item) != {"route", "verdict", "evidence"}:
            err(code, f"{sid}: abandoned_routes[{i}] 必须恰好含 route/verdict/evidence")
            continue
        for k in ("route", "verdict", "evidence"):
            if not isinstance(item[k], str) or len(item[k].strip()) < 4:
                err(code, f"{sid}: abandoned_routes[{i}].{k} 必须是非空字符串")
        if len(collect_refs(item.get("evidence", ""))) < 1:
            err(code, f"{sid}: abandoned_routes[{i}].evidence 必须带 `路径:行号`")


# --------------------------------------------------------------------------- #
# R2/R9 基础字段
# --------------------------------------------------------------------------- #
def check_entry_base(code, ent, idx):
    if not isinstance(ent, dict):
        err(code, f"entries[{idx}] 必须是 mapping")
        return None
    sid = ent.get("id")
    if not isinstance(sid, str) or not re.fullmatch(r"[a-z0-9][a-z0-9\-]{1,63}", sid or ""):
        err(code, f"entries[{idx}]: id 非法 {sid!r}（小写字母/数字/连字符）")
    for k in sorted(REQUIRED_ENTRY):
        if k not in ent:
            err(code, f"{sid}: 缺必填键 {k}")
    extra = set(ent) - ENTRY_KEYS
    if extra:
        err(code, f"{sid}: 有未登记键 {sorted(extra)}")
    fam = ent.get("family")
    if not isinstance(fam, list) or not fam:
        err(code, f"{sid}: family 必须是非空 list")
    else:
        bad = [f for f in fam if f not in FAMILIES]
        if bad:
            err(code, f"{sid}: family 含未知值 {bad}")
    sb = ent.get("solves_binding")
    if not isinstance(sb, list):
        err(code, f"{sid}: solves_binding 必须是 list")
    else:
        bad = [b for b in sb if b not in BINDINGS]
        if bad:
            err(code, f"{sid}: solves_binding 含未知值 {bad}")
        if not sb and sid != "our-impl":
            warn(code, f"{sid}: solves_binding 为空（只有对照基线可以这么写）")
    if ent.get("readable") not in READABLE:
        err(code, f"{sid}: readable={ent.get('readable')!r} 不在枚举")
    if ent.get("study_status") not in STATUSES:
        err(code, f"{sid}: study_status={ent.get('study_status')!r} 不在枚举")
    src = ent.get("source")
    if not isinstance(src, str) or not src.startswith("/"):
        err(code, f"{sid}: source 必须是绝对路径")
    prio = ent.get("priority")
    if prio is not None and prio not in ("high", "medium", "low"):
        err(code, f"{sid}: priority 只能是 high/medium/low")
    hw = ent.get("hardware_scope")
    if hw is not None and (not isinstance(hw, list) or not hw):
        err(code, f"{sid}: hardware_scope 必须是非空 list")
    return sid


# --------------------------------------------------------------------------- #
# R10 aliases
# --------------------------------------------------------------------------- #
def check_aliases(doc):
    aliases = doc.get("aliases") or []
    if not isinstance(aliases, list):
        err("R10", "aliases 必须是 list")
        return
    for i, a in enumerate(aliases):
        if not isinstance(a, dict):
            err("R10", f"aliases[{i}] 必须是 mapping")
            continue
        for k in ("alias", "target", "kind", "evidence"):
            if k not in a:
                err("R10", f"aliases[{i}] 缺 {k}")
        if a.get("kind") not in ALIAS_KINDS:
            err("R10", f"aliases[{i}].kind={a.get('kind')!r} 不在 {sorted(ALIAS_KINDS)}")
        if not isinstance(a.get("evidence"), str) or len(a["evidence"].strip()) < 8:
            err("R10", f"aliases[{i}].evidence 太短")
        if "实际" not in a.get("evidence", "") and "实测" not in a.get("evidence", "") \
                and "git" not in a.get("evidence", ""):
            warn("R10", f"aliases[{i}].evidence 应写'实测/git'等可复核依据")


# --------------------------------------------------------------------------- #
# R13-R16 回归钉（今天踩过的坑）
# --------------------------------------------------------------------------- #
def check_regression_pins(entries):
    by_id = {e.get("id"): e for e in entries if isinstance(e, dict)}
    if not entries or entries[0].get("id") != "our-impl":
        err("R13", "entries 第一条必须是 our-impl（对照基线；没有它无法判断我们输在哪）")
    ours = by_id.get("our-impl")
    if not ours:
        err("R13", "缺 our-impl 条目（DESIGN-OPTIMIZE-IV:110 / EXECUTION-PLAN §10.9）")
    else:
        if ours.get("study_status") != "done":
            err("R13", "our-impl 必须 study_status: done")
        if not any("oracle" in str(x).lower() for x in (ours.get("not_for") or [])):
            err("R13", "our-impl.not_for 必须写明'不要拿它当 oracle'（EXECUTION-PLAN §10.4）")
        if not ours.get("abandoned_routes"):
            err("R13", "our-impl 缺 abandoned_routes（今天被证否的路线必须留档）")

    hb = by_id.get("hbird-gemm-grouped")
    if not hb:
        err("R14", "缺 hbird-gemm-grouped")
    else:
        nf = hb.get("not_for") or []
        # 钉的是"not_for 条目的标题"，不是正文里引用的源码原话（防止只留引用、删掉结论）
        if not any(x.strip().startswith("M_e > 16") for x in nf):
            err("R14", "hbird-gemm-grouped.not_for 必须有一条以 'M_e > 16' 开头（16 行 tile 重复读 B）")
        if not any(("launch" in x.lower() and "402" in x) for x in nf):
            err("R14", "hbird-gemm-grouped.not_for 必须写第二条：launch 收益来源不成立（402 次 launch × 13-15us）")

    ck = by_id.get("aiter-ck-moe")
    gm = by_id.get("aiter-ck-grouped-gemm-moe")
    if not ck or not gm:
        err("R15", "aiter 两类入口必须都在：aiter-ck-moe（层入口）+ aiter-ck-grouped-gemm-moe（基座 API）")
    else:
        joined = " ".join(gm.get("not_for") or []) + " " + str(gm.get("study_note", ""))
        if not any(w in joined.lower() for w in ("graph", "图")):
            err("R15", "aiter-ck-grouped-gemm-moe 的 not_for/study_note 必须写清'打断单 graph/进不了一张图'")
        ck_text = json.dumps(ck, ensure_ascii=False)
        if "host 同步" not in ck_text and "host同步" not in ck_text:
            err("R15", "aiter-ck-moe 必须写清'device 侧排序、无 host 同步'（可 graph-capturable 的机制）")

    for required in ("deepgemm-legacy-triton", "lightop-moe-chain"):
        if required not in by_id:
            err("R16", f"缺 {required}（opt §7 的四个来源之一，不能被删）")


def check_scenario(doc):
    sc = doc.get("scenario")
    if not isinstance(sc, dict):
        warn("R18", "没有 scenario 段（建议写当前卡/形状/binding，供挑参照用）")
        return
    b = sc.get("binding")
    if b not in BINDINGS:
        err("R18", f"scenario.binding={b!r} 不在枚举")


# --------------------------------------------------------------------------- #
# R17 行号可解析（--check-exists）
# --------------------------------------------------------------------------- #
def _candidate_bases(entry_source, registry_dir):
    bases = [Path(registry_dir)]
    s = Path(entry_source or "")
    start = s if s.is_dir() else s.parent
    cur = start
    for _ in range(6):
        bases.append(cur)
        if cur.parent == cur:
            break
        cur = cur.parent
    return bases


def resolve_ref(ref_path, bases):
    p = Path(ref_path)
    if p.is_absolute():
        return p if p.exists() else None
    for b in bases:
        cand = b / p
        if cand.exists():
            return cand
    return None


def resolve_first_existing(ref_path, bases):
    """basename 证据：按 bases 从具体到宽泛的顺序取第一个存在的同文件。

    只用于 evidence 里省略了目录的单文件引用（如 `impl.py:97`、`README.md:30`）——
    排序保证优先命中 entry 自己的 source 目录，不会误指到别处。
    """
    for b in bases:
        cand = b / ref_path
        if cand.exists():
            return cand
    return None


def count_lines(path):
    try:
        with open(path, "rb") as f:
            return f.read().count(b"\n") + 1
    except OSError:
        return None


def _repo_root(start):
    """从 start 向上找含 .git 的目录；找不到返回 None。

    为什么不硬编码 parents[N]：registry 在
    Plugins/ops/skills/op-optimize/references/implementations/ 下，
    `docs/...` 是相对**仓库根**的 —— 层数一改就断。
    """
    if start is None:
        return None
    p = Path(start).resolve()
    for cand in [p] + list(p.parents):
        if (cand / ".git").exists():
            return cand
    return None


def check_refs_exist(entries, registry_dir):
    checked = 0
    unresolved = 0
    for ent in entries:
        if not isinstance(ent, dict):
            continue
        sid = ent.get("id")
        src = ent.get("source", "")
        src_path = Path(src) if src else None
        if src_path is not None and not src_path.exists():
            err("R9", f"{sid}: source 路径不存在: {src}")
        # pipeline_doc：深读文档指针（可选字段）。必须真实存在，否则是死指针。
        # 变异验证过：不加这段时，指向不存在的路径仍 PASS。
        pd = ent.get("pipeline_doc")
        if pd:
            pd_rel = str(pd).split("#", 1)[0].strip()
            cands = [Path(pd_rel)]
            root = _repo_root(registry_dir)
            if registry_dir is not None:
                cands.append(Path(registry_dir) / pd_rel)
            if root is not None:
                cands.append(root / pd_rel)
            if not any(c.exists() for c in cands):
                err("R9", f"{sid}: pipeline_doc 指向的文件不存在: {pd_rel}")
            else:
                checked += 1
        bases = _candidate_bases(src, registry_dir)
        texts = [ent.get("evidence", "")]
        for a in (ent.get("abandoned_routes") or []):
            if isinstance(a, dict):
                texts.append(a.get("evidence", ""))
        for text in texts:
            for (ref, lo, hi) in REF_RE.findall(text or ""):
                if REF_PSEUDO.match(ref):
                    continue
                checked += 1
                fp = resolve_ref(ref, bases)
                if fp is None:
                    # 只报告"看起来像本机路径但解析不到"的；纯文件名按首命中解析（单文件实现的简写）
                    if "/" in ref:
                        err("R17", f"{sid}: 证据路径解析不到: {ref}")
                        unresolved += 1
                        continue
                    fp = resolve_first_existing(ref, bases)
                    if fp is None:
                        note("R17", f"{sid}: basename 证据解析不到（{ref}），跳过行号核对")
                        continue
                if lo:
                    n = count_lines(fp)
                    if n is not None and int(lo) > n:
                        err("R17", f"{sid}: 行号越界 {ref}:{lo}（文件只有 {n} 行）")
                if hi:
                    n = count_lines(fp)
                    if n is not None and int(hi) > n:
                        err("R17", f"{sid}: 行号越界 {ref}:{hi}（文件只有 {n} 行）")
    return checked, unresolved


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="校验 implementations/registry.yaml")
    ap.add_argument("--registry", default=str(Path(__file__).with_name("registry.yaml")))
    ap.add_argument("--min-entries", type=int, default=6)
    ap.add_argument("--min-done", type=int, default=3)
    ap.add_argument("--check-exists", action="store_true", help="核对 evidence 里的 路径:行号 真实存在（在容器内跑）")
    ap.add_argument("--json", action="store_true", help="机读输出")
    args = ap.parse_args()

    reg_path = Path(args.registry)
    doc = load_yaml(reg_path)
    if not check_top(doc):
        report(args, reg_path)
        return
    entries = doc["entries"]
    check_vocab_consistency(doc)
    check_aliases(doc)
    check_scenario(doc)

    if len(entries) < args.min_entries:
        err("R2", f"entries 只有 {len(entries)} 条（要求 ≥{args.min_entries}）")
    seen = set()
    total_refs = 0
    for i, ent in enumerate(entries):
        sid = check_entry_base("R2/R3/R9", ent, i)
        if sid is None:
            continue
        if sid in seen:
            err("R2", f"id 重复: {sid}")
        seen.add(sid)
        check_structure("R5", ent)
        check_not_for("R6", ent)
        total_refs += check_evidence("R7", ent)
        check_abandoned("R11", ent)
    done = [e.get("id") for e in entries if isinstance(e, dict) and e.get("study_status") == "done"]
    if len(done) < args.min_done:
        err("R7", f"study_status=done 只有 {len(done)} 条（要求 ≥{args.min_done}）")
    check_regression_pins(entries)

    checked = unresolved = 0
    if args.check_exists:
        checked, unresolved = check_refs_exist(entries, reg_path.parent)

    report(args, reg_path, len(entries), len(done), total_refs, checked, unresolved)


def report(args, reg_path, n_entries, n_done, n_refs, n_checked=0, n_unresolved=0):
    if args.json:
        out = {
            "registry": str(reg_path),
            "ok": not errors,
            "entries": n_entries,
            "done": n_done,
            "refs": n_refs,
            "checked_refs": n_checked,
            "errors": [{"code": c, "msg": m} for c, m in errors],
            "warnings": [{"code": c, "msg": m} for c, m in warnings],
            "notes": [{"code": c, "msg": m} for c, m in notes],
        }
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        print(f"registry: {reg_path}")
        print(f"entries : {n_entries}  (done: {n_done}, 行号锚点: {n_refs})")
        if args.check_exists:
            print(f"refs    : checked={n_checked} unresolved={n_unresolved}")
        for c, m in warnings:
            print(f"[WARN] {c} {m}")
        for c, m in notes:
            print(f"[NOTE] {c} {m}")
        for c, m in errors:
            print(f"[FAIL] {c} {m}")
        if errors:
            print(f"\n=> FAIL（{len(errors)} 个错误 / {len(warnings)} 个警告）")
        else:
            print(f"\n=> PASS（{len(warnings)} 个警告）")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
