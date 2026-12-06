# op_bootstrap - module notes (verbatim from scripts/op_bootstrap.py module docstring)

op_bootstrap —— 从「一个算子题目」到「一张能跑的卡」。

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
