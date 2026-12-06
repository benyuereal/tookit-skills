# tasks/ —— 12 类 task 的机器契约（P5-A）

> 唯一真源：每个 task 一个目录，`task.py` 只放 `SPEC = TaskSpec(...)`（机器契约）；
> prompt/instrument 文本在 `Plugins/ops/prompts/tasks/<task>.md`（front-matter 6 字段）。
> 执行归 P5-B 的统一 executor；本目录不跑任何东西。

## 目录约定

```
Plugins/ops/tasks/
  README.md             # 本索引
  <task>/task.py        # 只声明 SPEC；禁止 run/execute、I/O、副作用
```

## 索引（12 task）

| task | phase（展示） | upstream | downstream | gate（过渡） | executor | tools | command |
|---|---|---|---|---|---|---|---|
| `card` | intake | `spec` | `spec`, `baseline_receipt` | `s0_intake_gate` | auto | `card_doctor` `measure_mode` `check_expect` | `python3 -I scripts/op_bootstrap.py -C <card> --from-task <task>` |
| `analyze` | profile | `spec` | `roofline_snapshot`, `pmc`, `trace`, `isa` | `s1_profile_gate` | auto | `kernel_trace` `pmc_counters` `isa_probe` | `python3 -I Plugins/ops/skills/op-roofline/derive.py <model> -C <card> --shape <shape>` |
| `direction` | route | `roofline_snapshot/pmc` | `design`, `route_decision` | `s2_route_gate` | agent | `explore` `design_space` `method_options` | `编辑 candidates.yaml 后 `python3 -I Plugins/ops/engine/loop.py -C <card> next`` |
| `implement` | implement | `route_decision/plan` | `impl_code`, `build`, `isa_sidecar` | `s4_implement_gate` | agent | `derive_hip_plan` `isa_probe` `ablate` | `写 impl/注册 variant → `bash kernels/build.sh` → `loop.py run <tag>`` |
| `ab_test` | verify | `impl_code/plan` | `receipts`, `bench`, `verdict` | `s5_verify_gate` | auto | `compare_bench` `measure_mode` `kernel_trace` | `python3 -I Plugins/ops/engine/loop.py -C <card> run <tag>` |
| `ablate` | verify | `receipts/impl_code` | `ablation` | `s5_verify_gate` | auto | `ablate` `att_trace` | `python3 -I Plugins/ops/engine/loop.py -C <card> ablate` |
| `isa` | implement | `impl_code/build` | `isa`, `isa_sidecar` | `s4_implement_gate` | mcp | `isa_probe` | `MCP `isa_probe(so_path, kernel)`` |
| `paired` | verify | `receipts` | `verdict` | `s5_verify_gate` | auto | `compare_bench` `pmc_counters` | `python3 -I Plugins/ops/engine/loop.py -C <card> paired` |
| `claim` | sediment | `receipts/verdict` | `verdict` | `s6_sediment_gate` | auto | `check_closed_loop` `check_diagnosis` | `python3 -I Plugins/ops/engine/loop.py -C <card> claim` |
| `promote` | sediment | `verdict` | `baseline_receipt` | `s6_sediment_gate` | auto | `compare_bench` | `python3 -I Plugins/ops/engine/loop.py -C <card> promote` |
| `deliver` | sediment | `verdict/bench` | `bench` | `s6_sediment_gate` | auto | `compare_bench` `measure_mode` | ``loop.py run <tag> --bench-std --report`` |
| `sediment` | sediment | `verdict/receipts` | `closed_loop` | `s6_sediment_gate` | mcp | `distill_knowledge` `check_closed_loop` | `MCP `distill_knowledge(card=<card>)`` |

## 相关文件

- prompt/instrument：`Plugins/ops/prompts/tasks/<task>.md`（front-matter：objective/steps/acceptance/prohibited/output_contract）
- 状态模板：`Plugins/ops/prompts/states/`（5 份，P5-B）
- 全局硬规则：`Plugins/ops/prompts/global.md`（P5-B）
- loader：`Plugins/ops/pipeline/task_registry.py`
- 设计：`docs/design/P5-TASK-MODEL.md`
