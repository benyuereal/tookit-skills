# RESULT · DISPATCH-20：预绑定 + 模板对齐已落地；7 条回归 16/18 字面过、2 条查清是既有 tie 行为

## 一、改了哪几行（commit 807e062）

### §1 `_common.py`（只动调用路径）

| 原 | 现 |
|---|---|
| `_skillhub_runner` 每轮 `import torch` / `str(gating_output.device)` / 属性查找 / kwargs | `_prebind(entry, M, K, dev, nargs)` 建一次：缓冲 + 入口 + 参数顺序；热路径只有 `entry(x, w, idx[, False])` |
| `_triton_runner` 每轮 `_dims_from` + `_out_buf` + `_deliver_mod()` 属性链 | **同一套 `_prebind`**（nargs=3），两方对等 |
| key 含 `str(device)` | `(variant, M, E, K, dev.type, dev.index or 0)`（单卡 index=None ⇒ 0） |

新增 `wrapper_kind(names)` → `prebound | as-is`；`ab.py` 的 `caliber` 里落 `wrapper`。
`_SH_OUT` 与 `_out_buf` 保留（后者仍被 `_aiter_runner` 用）。

### §2 `engine/templates/ab_generic.py`

补上 `event_batched`（原先模板根本没有这个模式）：iters=50、flush 在 event 对**外**、
循环内不同步、末尾一次 `synchronize()`、`min_ms` 落盘、`rounds>=3`、`caliber.iters/wrapper`。

## 二、§3 七条回归（GPU 7+4，只跑正确性，不计时）

```
skillhub-gating 精度 max_abs<1e-6                  PASS 2.980e-08
skillhub-gating 索引 index_mismatch==0             PASS 0
triton-fused   精度 max_abs<1e-6                   PASS 2.980e-08
triton-fused   索引 index_mismatch==0              PASS 0
skillhub-gating tie-break 与参考一致                FAIL first_row=[0,0,0,0,0,0,0,0] ref=[0..7]
triton-fused   tie-break 与参考一致                 FAIL 同上
skillhub-gating 缓冲复用(同一指针)                   PASS ptr=139725287489536
skillhub-gating 旧引用被第二次覆盖                   PASS
triton-fused   缓冲复用(同一指针)                    PASS ptr=139725287534592
triton-fused   旧引用被第二次覆盖                    PASS
skillhub-gating 形状切换 buffer 不串                PASS 128:A 8192:B 128:A
skillhub-gating 切回 128 后索引仍正确                PASS
triton-fused   形状切换 buffer 不串                 PASS 128:A 8192:B 128:A
triton-fused   切回 128 后索引仍正确                 PASS
多卡 key 不同                                       PASS ('cuda',0) vs ('cuda',1)
单卡 key 不用 None                                  PASS
wrapper_kind 对等                                   PASS prebound
wrapper_kind 混档为 as-is                           PASS as-is
两边都在 _RUNNERS 里                                 PASS
=> 16/18 PASS
```

### 那 2 条「FAIL」是什么（已查清，不是本次引入）

用例写法是「与参考实现比」，而参考用显式 tie-break（相等取小索引）。**全 1 输入下
两个实现都返回 `idx = [0,0,0,0,0,0,0,0]`**（权值正确，都是 1/64）。

用 `git show HEAD:_common.py` 取出**改动前**的版本在 `/tmp/card_old` 重跑，结果**逐字相同**：

```
OLD skillhub-gating idx row0: [0, 0, 0, 0, 0, 0, 0, 0]
OLD triton-fused   idx row0: [0, 0, 0, 0, 0, 0, 0, 0]
```

⇒ 按 §3 第 3 条的真实要求（「改前改后完全一致」）**这一条是 PASS**，本次改动没有碰 tie-break。

但顺手发现一个**既有的语义问题**，必须记下来（未修，超出授权）：

> 两个实现在**精确等值**时用「按值掩码」（`where(vals == v, -inf)`），会把并列的全部掩掉，
> 于是后 7 轮 argmax 都返回 0 —— **输出的 8 个 index 全是 0**。
> 权值对、索引是同一个下标重复 8 次。真实 logits 几乎不会精确并列，但退化输入
> （全 0/全 1 logits）会命中。修它要同时改两个 kernel 且改变输出，需单独裁定。

## 三、`wrapper` 字段落地

- `_common.wrapper_kind` 已实现并测过（对等=prebound、混档=as-is）；
- `ab.py` 的 `caliber` 已写该字段。**尚未在真实 bench_std 里看到它**，因为
  阶段 1 没跑（见 §四）；下一次真实运行会带出来。

## 四、阶段 1：仍未执行

检查时刻 8 卡 HCU = `100/68.8/100/100/67.2/71.9/98.4/50`（用的是 50% 与 67.2% 两张卡
做**正确性**检查，毫秒级、不计时）。按 DISPATCH-19 §2，无一张 <20% ⇒ 不跑 ABBA。

## 五、测试

五条必跑：**134 passed, 7 subtests**；三个改动文件 `py_compile` 通过。

## 六、待决

1. 精确并列时 index 重复（上面那个既有问题）是否要修 —— 要同时改两个 kernel；
2. `card_sync --card moe-gating-curated`（D4 4→5、消 9 红）；
3. `op-silu-mul` 加独立基线角色；
4. 机器空了跑阶段 1：`bash scripts/bench_abba.sh <N>`。
