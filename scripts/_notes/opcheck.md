# opcheck - module notes (verbatim from scripts/opcheck.py module docstring)

opcheck — 算子卡的共用检查模板（一个文件三套流程，别再给每张卡抄一份测试）。

    python3 opcheck.py correctness --contract <card>/contract.yaml --shape decode-s128 --variants tilelang,flash_mla
    python3 opcheck.py invariants  --contract <card>/contract.yaml --variant tilelang --tilelang-root <tl>
    python3 opcheck.py padding     --contract <card>/contract.yaml --shape decode-s128

每个子命令对应 `contract.yaml:gates` 里一条 `template: <子命令>`。**判据全部来自卡片的 YAML**
（`tolerance` / `invariants[].mode` / `variants.yaml` 的 `padding_support`+`mutates_inputs`），
流程、报告字段、退出码在本文件里只有一份 —— 改口径只改这里。

── adapter 契约（卡目录下的模块，默认 `_common.py`，用 `--adapter` 改名）──
必需（缺一个即退出码 2）：
  build_inputs(params, seed=, device=) -> (inp..., meta)   造输入；inp... 原样传给 run/run_isolated
  reference(*inp, params, chunk=) -> out                   高精度 oracle（fp32 或更高，不得用另一个 GPU 实现）
  runner_kwargs(params) -> dict                            传给 get_runner 的形状参数
  get_runner(name, tilelang_root=None, **kwargs) -> fn    变体注册表；fn(*inp) -> out
  run_isolated(fn, *inp) -> (out, [被原地改写的输入名])      可信调用：输入副本 + 输出毒化，必须可只给 inp 调用
可选：
  load_shape(arg) -> {params:…}                            缺省时本文件直接读 shapes.yaml
  compare(a, b) -> {max_abs, mean_abs, cosine}              缺省时本文件用 torch 现算
  split_runner(tilelang_root, params, num_split) -> fn      split_invariance 探针
  permute_valid(indices, seed=) -> indices                  index_permutation 探针（要懂本项目哨兵语义）
  head_layout(indices) -> indices                           把「无效槽位」从队尾挪到队首，供 padding 门

退出码：0 通过；1 失败；2 adapter 契约不满足。
