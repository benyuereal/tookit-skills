# 硬件卡（per-host，运行时生成）

> 本目录的 `*.json` **不入库**（见 `.gitignore`）—— 它是每台机器的实测数据：
> sclk 随 DPM 漂、卡型号/驱动版本各不相同，入库会把一台机器的状态带给另一台。

## 生成

```bash
python3 -I Plugins/ops/skills/op-roofline/tools/hw_card.py        # 生成/更新
python3 -I Plugins/ops/skills/op-roofline/tools/hw_card.py --print    # 只看不落盘
python3 -I Plugins/ops/skills/op-roofline/tools/hw_card.py --check    # 与 constants.yaml 对账
```

## 内容（每项带 source/caliber/provenance）

| 段 | 内容 |
|---|---|
| `device` | DID / arch / 产品名（torch 与规格表并列）/ CU / wave / L2 / LDS / 显存 / 驱动 / VBIOS |
| `clock` | 当前 sclk（DPM 档，未锁频）/ 峰值档 sclk / 支持档列表 / mclk |
| `compute_tiers` | `nominal_matrix_peak`（峰值档推导）/ `at_current_clock`（按当前 DPM 折算）/ `achievable_measured`（实测标定）/ `owner_claim`（业主口径，unverified） |
| `bandwidth` | 探针读不到的项**写 null + 原因**，不猜 |
| `conflicts` | 与 constants/业主口径的冲突，并列记录（不取平均、不覆盖） |

## 为什么（2026-12-05）

同一天出现过三个 bf16 峰值：`279`（1.35 GHz 实测）、`280`（由 fp8 560÷2 推导，
被当成 nominal）、业主口径「300 多」。**根因是常数手抄且没记时钟档。**
本机探针给出：nominal **330.3 TF @1.6 GHz**；按 1.35 GHz 折算 278.7 TF
（与实测 279 偏差 0.1%）→ 三个数其实自洽，缺的只是「时钟」这一维。
