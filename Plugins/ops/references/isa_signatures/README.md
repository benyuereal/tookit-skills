# ISA 方法签名判据表（dcu_isa_signatures.json）

一句话：**「我认为的优化」→「产物里该出现的指令」的可机检映射。**
消费方：`scripts/tools/isa_probe.py --method <id> --kernel <sym>`。

## 来源与许可

| 项 | 值 |
|---|---|
| 上游仓库 | https://github.com/yuguo-Jack/cuda-optimized-skill |
| commit | `5e4d1a7` |
| 原文件 | `skills/hygon-hip-kernel-optimizer/references/dcu_isa_signatures.json`（258 行） |
| 第二原文件 | `skills/hygon-hip-kernel-optimizer/references/method_registry.json`（483 行） |
| 许可 | MIT（Copyright (c) 2026 aa24aa，见上游 `LICENSE`） |
| 搬入日期 | 2026-12-02 |

本文件把两张上游表**合并**：

- `dcu_isa_signatures.json` 提供 `isa_patterns` / `require_any` / `note`（指令匹配层）；
- `method_registry.json` 提供 `description`（原 `name`）/ `axis` / `priority` /
  `required_features` / `trigger_metric` / `trigger_direction` / `evidence_scope`
  （方法元数据层）。

**指令模式与 `require_any` 语义未改。** 新增字段：`method_id` / `description` /
`not_applicable` / `feature_probes` / `verdict_rules` / `_provenance`。
逐方法新增 `not_applicable`：哪些场景下该方法的**静态 ISA 判据**不适用
（空 pattern、精度域不符、目标 arch 超出条目范围、需要采集器产物等）。

上游原话保留在 `$note`：

> Non-exhaustive heuristic instruction discovery, not a target capability matrix. …
> Symbol/target/build identity, data hazards and semantic mechanism require separate
> review; missing patterns are inconclusive.

## 结构

```jsonc
{
  "$note": "…上游免责声明…",
  "$version": "2.1-merged",
  "license": {"spdx": "MIT", "source_repo": "...", "source_commit": "5e4d1a7"},
  "_provenance": {"upstream_files": {"<path>": "<sha256>"}, ...},
  "verdict_rules": {"effective": "...", "implementation_failed": "...", "not_applicable": "..."},
  "feature_probes": {"hcu_mmac": ["\\bv_mmac"], "wave64": null, ...},
  "discipline": ["…"],
  "methods": {
    "<method_id>": {
      "method_id": "compute.mmac_tensor_core",
      "description": "HCU MMOP / MMAC matrix core utilization",
      "axis": "compute",
      "isa_patterns": ["\\bv_mmac(?:_[a-z0-9]+)+\\b"],
      "require_any": true,
      "not_applicable": [{"id": "precision_scope_mismatch", "reason": "..."}],
      "required_features": ["hcu_mmac"],
      "trigger_metric": "SQ_INSTS_MMOP",
      "evidence_scope": "candidate strategy; … not a compatibility or speedup promise",
      "note": "…"
    }
  }
}
```

## verdict 三态（**not_applicable 永不等于 pass**）

| verdict | 什么时候 | 含义 |
|---|---|---|
| `effective` | `require_any=true` 且 ≥1 条 `isa_patterns` 在 **`--kernel` 符号块内**命中 | 声称的方法**确实以对应指令出现在这份产物里**。仅证据存在，**不证明性能收益**（定级靠 PMC + A/B） |
| `implementation_failed` | 有待匹配签名，但符号块内 0 命中 | 声称的优化没走那条指令路径（实现失败 / 没生效），**不是「方法无效」** |
| `not_applicable` | `isa_patterns` 为空，或命中声明的不适用场景 | 静态反汇编**判不了**（launch 配置、wave64、SQTT 等）。需要 PMC/资源/时序/采集证据 |

`feature_probes` 把 `required_features` 映射成可静态匹配的指令探针；
**没有直接指令探针的特性显式写 `null`**（`wave64` / `ck_tile` / `sqtt`），
输出里记 `features_not_probeable` —— 判不了就是判不了，不糊弄。

## 与指令签名互补的「代价证据」：kernel 资源用量

`isa_probe --method` 的落盘 JSON 里还有 `resources` / `kernel_resources`：
从 `.ISA` 尾部的 AMDHSA kernel descriptor 读每 kernel 的
`lds_bytes`（`group_segment_fixed_size`）/ `vgpr` / `sgpr` / `private_bytes` / `wavefront_size32`。

- 指令签名回答「**走没走** LDS」，资源用量回答「LDS **代价多大** / 驻留几个 CTA」；
- hbird 实测：2×32KB=64KB LDS → 2 CTA/CU；1 CTA/CU 慢 27.5%。
  所以「声称降 LDS 提驻留，但 `lds_bytes` 没降」= `implementation_failed` 的硬证据；
- `dccobjdump --show-resource-usage` 在本机（dcc 25.10.0）不吐内容，
  但 AMDHSA descriptor 就在 `.ISA` 里 —— 直接解析，不依赖那个开关。

## 用法

```sh
# 单个方法（必须绑符号块；结果落盘 {matched, missing, verdict}）
python3 -I scripts/tools/isa_probe.py k.so --kernel my_kernel \
    --method memory.lds_tiling --json --out runs/isa/isa_check.json

# 一次校验多个方法（或 all = 全表）
python3 -I scripts/tools/isa_probe.py k.so --kernel my_kernel --method all --json

# 未知 method id → exit 2 并列出有效 id
```

exit code：`0` = 无 implementation_failed；`1` = 有 implementation_failed；
`2` = 用法/结构错误（未知 id、`--method`/`--expect` 无 `--kernel`、身份不符、反汇编失败）。

## 纪律（写进输出，防误读）

1. **静态出现 ≠ 动态权重**：本表回答「代码长什么样 / 走没走那条指令」，不回答「占多少时间」。
2. **符号作用域**：只在 `--kernel` 指定符号块内匹配；匹配不到唯一符号 → exit 2，
   **不扫整文件**（否则别人的 `ds_read` 会算到你头上）。
3. **测量物身份**：源码 sha / 产物 sha 与构建收据不符 → `measured_binary_missing_or_changed`；
   「旁边同名 .so 不是证据」。
4. **三态语义**：`not_applicable` 不是 pass；`effective` 不是「变快了」。
   方法有效性 = PMC 定级 + A/B 裁决。
