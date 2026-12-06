# pmc_counters - module notes (verbatim from scripts/tools/pmc_counters.py module docstring)

pmc_counters —— **本卡可用 PMC 计数器清单**（从 XML 定义解析 + 可选与真机核对）。

## 为什么需要这个文件

写 PMC 采集配置（`rocprof -i pmc.txt`）时，第一件事是「这卡到底有哪些计数器」。
以前只能靠人翻 `/opt/dtk/rocprofiler/lib/rocprofiler/metrics.xml` 或跑
`rocprof --list-basic`（输出 176 KB，人看不完）。本脚本把它变成一条命令：

    python3 -I scripts/pmc_counters.py --list
    python3 -I scripts/pmc_counters.py --list --filter SQ_INSTS
    python3 -I scripts/pmc_counters.py --list --json

## 数据来源（每条都带 `source_file`，不猜）

| 文件 | 内容 | 角色 |
|---|---|---|
| `lib/rocprofiler/gfx_metrics.xml` | 基础计数器（按 gfx 家族分段，`base=` 继承） | 权威定义 |
| `lib/rocprofiler/metrics.xml` | 派生指标（`expr=` 公式，`gfx*_expr` 段） | 权威定义 |
| `libexec/rocprofiler/counters/basic_counters.xml` | rocprofv2 侧（`ROCPROFILER_METRICS_PATH`） | 旁证 |
| `libexec/rocprofiler/counters/derived_counters.xml` | rocprofv2 侧派生 | 旁证 |
| `rocprof --list-basic` / `--list-derived` | **本卡真机枚举** | 实测核对 |

## 本机实测的两个硬事实（2026-12-03，gfx938）

1. **四个 XML 里都没有 `gfx938` 段**（`grep -c gfx938` 全为 0）。所以「gfx938 的
   官方定义段」不存在，只能按家族回退：`gfx938 → gfx9`（`gfx9` 段真实存在）。
   回退事实写进输出的 `notes` 与每条的 `section`，**不当成 gfx938 原生定义**。
2. 真机权威是 `rocprof --list-basic`：gfx938 上有 **1645 个唯一基础计数器名**
   （含 `[0-31]` 之类分块实例），远多于 XML 家族段的 28 条。所以本脚本默认
   `--source xml`（快、离线、可读），需要「本卡到底有没有」时用 `--source live`
   或 `--verify`（后者逐条核对 XML 名是否出现在真机枚举里）。

## 用法

    python3 -I scripts/pmc_counters.py --list                 # XML 家族回退清单
    python3 -I scripts/pmc_counters.py --list --filter LDS
    python3 -I scripts/pmc_counters.py --list --source live   # 真机枚举（~3 s，需 GPU 工具）
    python3 -I scripts/pmc_counters.py --list --verify        # XML ∩ 真机
    python3 -I scripts/pmc_counters.py --json --filter SQ

退出码：0 成功；2 用法错误；3 找不到任何计数器定义；4 XML 与真机核对不上（`--verify` 时）。
