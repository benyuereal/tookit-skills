#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""scaffold_p0_variant —— 给 P0（换库）候选生成**可直接填的实现脚手架**。

## 为什么需要它

P0 候选（换库/换后端）按设计**没有 `variant`**：换库不是改 kernel，
是换实现栈。但 `nextstep` 的 implement 分支原来只会说
「实现这个变体并登记进 VARIANTS」——agent 拿到这句话，很容易
**把换库做成又一个 Triton tile 调参**（那是 P2），把最便宜的一层浪费掉。

本脚本把「换库怎么写」变成**可执行的第一步**：
  · 在 `baselines/impl_p0_<lib>.py` 生成骨架（带库名/覆盖判据/预期/三步 TODO）
  · 打印出**两处精确的注册改动**（VARIANTS + get_runner 分支）
  · 不自动改 `_common.py`（改坏一张卡比省一步更贵）

## 用法

    python3 -I scripts/scaffold_p0_variant.py --card <卡> --candidate <候选 id>
    python3 -I scripts/scaffold_p0_variant.py --card <卡> --list     # 列出所有 P0 候选

退出码：0 = 生成/已存在；1 = 参数或数据问题；2 = 用法错误。
"""
import argparse
import re
import sys
from pathlib import Path

import yaml

_REPO = Path(__file__).resolve().parents[1]

_TEMPLATE = '''"""P0 换库适配器：{lib}

候选：`{cid}`（level={level}，direction={direction}）
覆盖判据：{coverage}
预期：{expect}

## 你要做什么（三步）

1. **把 `moe_layer(...)` 换成调 `{lib}` 的真实 API**
   —— 保留数值契约（容差见卡内 `contract.yaml`），别改语义
2. **在 `_common.py` 的 `VARIANTS` 里加 `{variant!r}`**
3. **在 `get_runner()` 里加分支**：`if name == {variant!r}: return {loader}()`

## 为什么不能照抄 Triton 实现

换库是**换实现栈**，不是改 kernel。照抄等于又在 tile 调参（那是 P2），
把这一层（P0）最便宜的机会浪费掉 —— 这是卡里实测踩过的坑
（`method_catalog` §八：Triton tile 已到顶时继续调参是已知死路）。

## 判据

跑完 `loop.py run {cid}` 后：
  · 比当前 base 快 >=3% → 换库有效，继续
  · <3% → **瓶颈不在实现栈**，回到 P1+ 层，别再在换库上耗
"""

LIB = {lib!r}
VARIANT = {variant!r}


def moe_layer(*args, **kwargs):
    """MoE 整层前向（用 {lib} 实现）。

    TODO: 换成调 {lib} 的真实入口。签名对齐 `_common.get_runner({variant!r})`
    的调用约定；输出必须与 `_common.reference()` 在 contract.yaml 容差内一致。
    """
    raise NotImplementedError(
        "P0 换库适配器还没实现：把这里换成调 " + LIB + " 的 API（见文件头三步）")
'''


def _slug(text: str) -> str:
    out = re.sub(r"[^0-9a-zA-Z]+", "_", str(text or "")).strip("_").lower()
    return out or "lib"


def _is_p0(c: dict) -> bool:
    return (str(c.get("level") or "").upper() == "P0"
            or "swap" in str(c.get("direction") or "").lower())


def _load_candidates(card: Path) -> dict:
    p = card / "candidates.yaml"
    if not p.is_file():
        raise SystemExit("✗ 卡里没有 candidates.yaml：%s" % card)
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--card", required=True)
    ap.add_argument("--candidate", default=None, help="候选 id")
    ap.add_argument("--list", action="store_true", help="列出所有 P0 候选")
    ap.add_argument("--force", action="store_true", help="覆盖已存在的脚手架")
    a = ap.parse_args(argv)

    card = Path(a.card).expanduser().resolve()
    if not card.is_dir():
        print("✗ 卡目录不存在：%s" % card, file=sys.stderr)
        return 1
    doc = _load_candidates(card)
    cands = [c for c in (doc.get("candidates") or []) if isinstance(c, dict)]
    p0 = [c for c in cands if _is_p0(c)]

    if a.list or not a.candidate:
        if not p0:
            print("本卡没有 P0 候选。生成方法："
                  "`python3 -I scripts/gen_p0_candidates.py --apply`")
            return 0
        print("P0 候选（%d 条）：" % len(p0))
        for c in p0:
            print("  %-34s library=%-26s variant=%s"
                  % (str(c.get("id")), str(c.get("library") or "-"),
                     str(c.get("variant") or "（待实现）")))
        return 0

    cand = next((c for c in cands if str(c.get("id")) == str(a.candidate)), None)
    if cand is None:
        print("✗ 候选 %r 不在 candidates.yaml 里" % a.candidate, file=sys.stderr)
        return 1
    if not _is_p0(cand):
        print("✗ 候选 %r 不是 P0（level=%s, direction=%s）—— 本脚本只管换库候选"
              % (a.candidate, cand.get("level"), cand.get("direction")),
              file=sys.stderr)
        return 1

    lib = str(cand.get("library") or "").strip()
    if not lib:
        print("✗ 候选 %r 没有 `library` 字段 —— 不知道换哪个库，"
              "先补上再生成脚手架（gen_p0_candidates.py 会自动写）"
              % a.candidate, file=sys.stderr)
        return 1
    variant = str(cand.get("variant") or ("p0-" + _slug(lib)))
    loader = "_load_" + _slug(variant)
    target = card / "baselines" / ("impl_p0_%s.py" % _slug(lib))

    if target.exists() and not a.force:
        print("已存在：%s（要覆盖加 --force）" % target)
        body = target.read_text(encoding="utf-8", errors="replace")
        if "NotImplementedError" not in body:
            print("✓ 这个文件看起来**已经实现过**了（没有 NotImplementedError）")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        cov = cand.get("coverage")
        target.write_text(_TEMPLATE.format(
            lib=lib, cid=cand.get("id"), level=cand.get("level") or "P0",
            direction=cand.get("direction") or "swap-library",
            coverage=("%s" % cov) if cov else "（候选未记覆盖判据）",
            expect=cand.get("expect") or "未声明",
            variant=variant, loader=loader,
        ), encoding="utf-8")
        print("✓ 脚手架：%s" % target)

    print()
    print("下一步（两处注册，**别自动改** —— 改坏一张卡比省一步更贵）：")
    print("  ① 在 %s 的 VARIANTS 里加 %r" % (card / "_common.py", variant))
    print("  ② 在 get_runner() 里加分支：")
    print("       if name == %r:" % variant)
    print("           return %s()" % loader)
    print("  ③ 然后在 _common.py 里补这个加载函数：")
    print("       def %s():" % loader)
    print("           import importlib.util as _i, sys as _s")
    print("           from pathlib import Path as _P")
    print("           _b = _P(__file__).resolve().parent / 'baselines'")
    print("           _spec = _i.spec_from_file_location('_p0_%s',"
          " _b / 'impl_p0_%s.py')" % (_slug(lib), _slug(lib)))
    print("           _m = _i.module_from_spec(_spec);"
          " _s.modules['_p0_%s'] = _m" % _slug(lib))
    print("           _spec.loader.exec_module(_m)")
    print("           return _m.moe_layer")
    print("  ④ 重跑 next → `loop.py run %s`" % a.candidate)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
