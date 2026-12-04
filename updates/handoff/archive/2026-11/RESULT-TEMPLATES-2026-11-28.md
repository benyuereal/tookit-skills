# 结果 · 模板化收尾 + HEALTHCHECK 前三件（2026-11-28 23:55）

> 对应：业主「判断和提示文本都走模板/playbook，不要代码里随写」、
> `AUDIT-CODE-2026-11-28.md` 附录、`HEALTHCHECK-2026-11-28.md` 第六节。

## 一、模板位置变了：`instrument/` 上移到 `Plugins/ops/`

```
Plugins/ops/instrument/                 ← 从 engine/instrument/ 移来
    __init__.py                         render / command（{{key}} 占位）
    claude_agent.sh
    prompts/
        session_start.md                新增：SessionStart 开场白（整段）
        judge_runner.py                 新增：judge 生成物源码（整段 Python）
        calibration.md                  新增：CALIBRATION.md 骨架
        calibration_note_self_consistent_only.md  新增
        calibration_note_vendor_library.md        新增
        commands.yaml                   playbook（新增 judge_generate）
        student / system_student / next_step / explore / ablate / report
```

理由：`instrument` 不是测量层内部实现 —— hook（`Plugins/ops/hooks/`）与
`engine/` 都要用；放在 `engine/` 下逼着 hook 去 `../engine/instrument` 找模板。
现在 hook 只依赖插件根（`parents[1]`）。

**验收**（已跑）：

```bash
# judge 生成物逐字节不变（vendor 卡）
python3 -I Plugins/ops/engine/judge.py generate --card Plugins/ops/skills/op-fused-add-rmsnorm --out /tmp/after
diff /tmp/judge_before/judge.py /tmp/after/judge.py      # 空
# self-consistent 卡也能生成（此前只有 vendor 卡能跑）
python3 -I Plugins/ops/engine/judge.py generate --card Plugins/ops/skills/op-gated-add --out /tmp/j
# SessionStart 文本只在这一行变化（修了 {root} 字面量 + 少两级目录的 bug）
python3 Plugins/ops/hooks/ops_session_start.py </dev/null | python3 -m json.tool
```

## 二、`judge.py` 不再拼文本

| 之前 | 现在 |
|---|---|
| `_JUDGE_TMPL`（100 行 `.format` 模板，`{{}}` 转义） | `instrument/prompts/judge_runner.py`（`{{key}}`，普通 `{}` 原样） |
| `CALIBRATION.md` 手拼 5 行 `%` | `calibration.md` + 按证据种类选结论句模板 |
| `calibration_cmd` 手拼字符串 | `commands.yaml::judge_generate`（playbook） |

`instrument.render` 支持带后缀的模板名（`.py` 按原名读），`name` 改为
仅位置参数，避免模板自己的 `{{name}}` 与函数参数撞车（与 `scripts/template_render.py` 同约定）。

## 三、结构化输出：S2 / S3 落地

| 命令 | 末行 JSON | 消费方 |
|---|---|---|
| `run --json` | `{card, worst, ledger_dir, records:{tag:记录}}` | `EngineEvaluator.evaluate`：不再 glob 账本目录；旧引擎树（不认 `--json`）自动去掉参数重试 |
| `status --json` | `{card, next:{action,why,cmd}, candidates, records, directions, best}` | 人/CI；`next` 与 `nextstep.plan_next` 同源 |
| `claim --json`（已有） | `{tag,found,verdict,checks[],reasons[]}` | `_claim_for`（S1，已合入 10b0ba7） |

文档：`docs/architecture/ENGINE.md` 新增「十一、机器可读契约与模板位置」。

## 四、HEALTHCHECK P1-4：同一候选不再连派

**症状**（lead 实测）：候选的 `variant` 与 agent 新起的变体名不同 ⇒
`next_candidate()` 每轮都返回同一条 ⇒ 第 2/3 轮仍然叫 agent，空转 20 分钟。

**修法**：driver 在本次运行内持有"已派候选 id"集合，`next_candidate(exclude=...)`
跳过它们；record 新增 `candidate` 字段留痕。**没有**往 `candidates.yaml` 写
`status: done` —— 那是人维护的活文档（含注释），引擎的写范围只到 `runs/`。

单测：`test_same_candidate_is_never_dispatched_twice`（队列 1 条 → 只 1 次 agent
调用，第 2 轮 NO_WORK）、`test_records_carry_candidate_id`。

## 五、P2-5：13 条基线红灯分诊

见 `TRIAGE-BASELINE-TESTS-2026-11-28.md`：**13 条全部是数据/文档漂移**，
改动前后失败集合逐条相同（1122 → 1124 passed，失败不变）。不 xfail：
把红改成黄只是换个地方失去信息量。

## 六、scripts 侧（并行子 agent）

`forge_step._ADAPTER` → `scripts/templates/adapter.py`（输出逐字节相同，md5 一致）；
`kernel_scaffold` / `probe_pattern` / `env_probe` / `bw_calibrate` 的大段生成物源码
同步迁入 `scripts/templates/`（同一 renderer，逐字节验证）。

## 七、仍未做

| 项 | 为什么没做 |
|---|---|
| **沙箱（HEALTHCHECK P0-2）** | agent 仍能改 `engine/loop.py`（现在是检测 + 回滚 + TAMPERED 停）。真隔离要改 driver 起进程的方式，单独一轮 |
| 消融流水线接线（`--task-kind ablate`） | 方案已写（`PLAN-ABLATE-PIPELINE`），卡里还缺 `methods:` 段 |
| 3 卡 × 3 轮 | 需要空卡 + 20 分钟/轮的 agent 预算；当前卡只有 `op-fused-add-rmsnorm` 有队列 |
| `except Exception` 分类 lint | 只加了清单口径（`AUDIT-CODE` 第三节），未改行为 |

## 八、补记（00:20）

- **`queue --json` / `report --json`**（AUDIT-STRUCTURE-2 §四 剩下的两个）：
  末行 JSON；`report` 空账本时也输出 `{"rows":[],"held":[]}` 而不是只打中文。
- **`op_bootstrap._PREFLIGHT_BLOCK`** → `scripts/templates/bootstrap_preflight.py`
  （`{{a}}` 占位；注入点在 `_inject_preflight`）。
- **agent 搬家留下的一个真断点（已修）**：`TEMPLATES` 从「源码字符串」改成
  「文件名」后，`variant_forge.load_template()` 仍把 `entry["triton"]` 当源码解析
  ⇒ 锚点全部消失，25 个用例 ERROR（正是 AUDIT-STRUCTURE-2 §五 看到的那 10 条）。
  修法：`kernel_scaffold.template_source(name)` 作为对外契约，variant_forge
  兼容两种布局（含换行的当源码，否则当文件名）。`test_variant_forge` 55 passed。
- **逐字节复核**：`hip_reduce.hip` / `hip_fused.hip` / `triton_reduce.py` /
  `bwcal_triton_kernels.py` / `env_one_card.py` / `probe_pattern_kernels.cu`
  与 `git show HEAD` 里的原常量逐字符相同（占位符还原后比较）。
- **未迁**：`op_bootstrap` 的 adapter 模板（2216 字符）与 SKILL.md 模板（844 字符）、
  `fmla_patch.PATCHES` 内的补丁片段 —— 下一轮做，理由：它们带 `%%` 转义与
  多分支拼接，需要单独 golden。
