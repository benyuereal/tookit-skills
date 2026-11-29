# op-fused-add-rmsnorm · 索引（agent 只读这一页）

## 只需要看这 3 个文件
- `_common.py` — 变体注册 + get_runner
- `bench/ab.py` — 测量适配器
- `shapes.yaml` — 形状档位（tiny / decode-m1 / decode-m32 / prefill-8k）

## 3 条判据
- 口径：`event_isolated`
- 地板：116.4 µs（来源 floor.py）
- 验收：`claim` 五项全过

## 不要读
`ledger.md` / `runs/` / 其它卡 / `references/` —— 引擎会处理，读了浪费时间。
