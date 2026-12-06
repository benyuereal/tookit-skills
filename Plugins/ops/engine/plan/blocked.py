# -*- coding: utf-8 -*-
"""
阻塞可解释（P4-C）：`next --json` / `status --json` 的 `blocked` 结构。
"""
from __future__ import annotations

SCHEMA = 1

#: 五字段（顺序即 JSON 里的顺序，快照测试按这个顺序比）。
FIELDS = ("rule_id", "threshold", "current", "how_to_satisfy", "retry_hint")

#: 通用兜底：未知 rule_id 时也不许输出空话。
_GENERIC = {
    "threshold": "见 next --json 的 upstream/detail；补不齐上游产物这条任务不可达",
    "how_to_satisfy": ("按 next --json 的 cmd / upstream 补齐上游产物；"
                       "仍有疑问用 `loop.py status --json` 的 knowledge/records 对账"),
    "retry_hint": "补齐后重跑 `loop.py next --json`；**不要读 engine/ 源码推断规则**",
}

#: 规则目录。每条只放**与代码同源**的判据与满足方式（真臂里出现过的门）。
RULES = {
    # ── 上游产物 / 任务可达性 ───────────────────────────────────────
    "task.spec_missing": {
        "threshold": "卡骨架必须有 definition.json + workload.jsonl（题面输入）",
        "how_to_satisfy": ("把题面两件套放进卡目录：definition.json（axes/inputs/"
                           "tolerance）与 workload.jsonl（uuid + 各轴取值）"),
        "retry_hint": "补齐后重跑 `loop.py next`（它会给出 op_bootstrap 命令）",
    },
    "task.upstream_missing": {
        "threshold": "该 task 的 upstream 产物必须存在/有效（产物存在性判据）",
        "how_to_satisfy": "先执行 next --json 的 `cmd`（它就是补上游的操作），或按 need 补齐",
        "retry_hint": "补齐后重跑 `loop.py next --json`；**别直接跑下游 task**",
    },
    "analyze.inputs_missing": {
        "threshold": "roofline.json 必须存在且 layer/binding 可判定",
        "how_to_satisfy": ("补 shapes.yaml 形状档位 → 跑 next 给的 analyze/derive 命令 → "
                           "把实测类字段（pmc/floor）采一轮"),
        "retry_hint": "跑完 derive 后重跑 `loop.py next`；analysis 没过不许进实现",
    },
    "analyze.roofline_mismatch": {
        "threshold": "roofline 自洽门 selfcheck != mismatch（叙述与 PMC 判据不许打架）",
        "how_to_satisfy": ("按 next --json 的 diagnose 重采 PMC：`pmc_collect` 落 "
                           "`runs/pmc/<ts>.json` → 重跑 derive 让 binding 与实测同源"),
        "retry_hint": "重跑 analyze 命令后再 `loop.py next`；**不许带着矛盾往下做**",
    },
    "analyze.binding_missing": {
        "threshold": "roofline.json 必须给出 bound 或 binding（卡在哪个资源）",
        "how_to_satisfy": "补 roofline_inputs.json 的实测分母后重跑 derive；缺数据先采 PMC",
        "retry_hint": "`loop.py next` 会给 analyze 命令；补完再看 blocked 是否消失",
    },
    "analyze.derive_unavailable": {
        "threshold": "derive 命令必须能由引擎拼出来（缺卡内输入时拼不出）",
        "how_to_satisfy": "按 next --json 的 need 补 roofline_inputs.json / deriv 模型输入",
        "retry_hint": "补完重跑 `loop.py next`；不要手写 roofline.json 冒充分析",
    },
    "direction.no_proposal": {
        "threshold": "explore 出题需要 shapes 档位 + 至少一个已实现变体 + 地板来源",
        "how_to_satisfy": "按 next --json 的 need 三选一补齐（档位/变体/地板来源），或在 candidates.yaml 手写一条方向",
        "retry_hint": "补齐后重跑 `loop.py next`；**不要在缺输入时硬跑 explore（必 rc=1）**",
    },
    # ── 冠军链 ─────────────────────────────────────────────────────
    "champ.weak_baseline": {
        "threshold": "冠军必须来自本轮账本、且满足首轮冠军四判据（判定名/五元组/显著/精度）",
        "how_to_satisfy": ("跑一条 **赢过 knowledge 当前最强** 的记录（同口径、五元组齐全）："
                           "先 `loop.py run <tag> --base-impl <当前最强变体>`，别重测旧基线"),
        "retry_hint": "跑完看 records 的 decision 是否 ACCEPTED*；仍是弱基线就继续换结构",
    },
    "champ.chain_blocked": {
        "threshold": "冠军链的每一步都要求上游 task 产物存在（ablate/isa/promote/deliver/sediment）",
        "how_to_satisfy": "按 next --json 的 cmd 先补冠军链头部（ablate / isa 证据 / promote），再往下走",
        "retry_hint": "补齐后重跑 `loop.py next`；**不要跳步直接 claim/deliver**",
    },
    "ablate.debt": {
        "threshold": "ablate 要求 methods 数量足够（欠账会挡后续 promote/deliver）",
        "how_to_satisfy": "按 next --json 的 cmd 跑 ablate（`loop.py ablate ...`），补足必需消融项",
        "retry_hint": "跑完 `loop.py next`；gate 不会因为你有成绩就免掉归因",
    },
    "promote.deadlock": {
        "threshold": "promote 要求冠军 + 五元组 + 显著 + 精度（首轮冠军也有前置条件）",
        "how_to_satisfy": "按 next --json 的 cmd 走 promote；被拒就看 blocked[].current 的缺项",
        "retry_hint": "补完再 promote；**别用 purpose 字段绕 promote**",
    },
    "isa.target_missing": {
        "threshold": "候选声明 isa_expect 时必须有 isa_target + isa_kernel（反汇编对象/符号名）",
        "how_to_satisfy": "编译出产物后在 candidates.yaml 该候选上补 `isa_target: <so/co 路径>` 与 `isa_kernel: <符号名>`",
        "retry_hint": "补完重跑 `loop.py next`；ISA 证据由 `isa_probe` 真执行产出，不要手写",
    },
    "gate.preflight": {
        "threshold": "候选必须过 run 前 preflight（变体可跑/适配器存在/reference 非占位符/瓶颈可归因）",
        "how_to_satisfy": "按 next --json 的 manual_steps / need 修登记或实现变体（fix 分支已给出可执行步骤）",
        "retry_hint": "修完重跑 `loop.py next`；不要带着 preflight 问题硬跑 run（六道门会拒）",
    },
    "gate.premise": {
        "threshold": "候选硬前提必须成立（cost_account 不判 neutral/净负、不撞已知硬结论）",
        "how_to_satisfy": "换掉撞硬结论的改法（split-K/persistent/combine 融合等已证伪结构），或补 cost_account 后再登记",
        "retry_hint": "改完重跑 `loop.py next`；「没有前提成立的候选」是合法 stop，但要先把可修的修掉",
    },
    "paired.control_missing": {
        "threshold": "paired 必须有与候选同源、可运行的对照变体（自比/缺失都会 rc=2）",
        "how_to_satisfy": "按 next --json 的 need 指一个已实现、非同名同源的对照变体，或在 candidates.yaml 补 `defaults.base`",
        "retry_hint": "补完重跑 `loop.py next`；不要用同一个变体当 control",
    },
    # ── 性能目标 / 门禁 ─────────────────────────────────────────────
    "perf.target_not_met": {
        "threshold": "perf_targets 判定 must be met 或 ceiling（默认口径 achieved_ratio_target=70%）",
        "how_to_satisfy": ("按 next --json 的 manual_steps 换结构继续压（抬驻留/换指令/换语言）；"
                           "若确认分母/结构上限写错，修**卡内数据**（roofline_inputs/perf_targets 输入），"
                           "**不要绕门**"),
        "retry_hint": "跑一条新变体再 `loop.py run`；`loop.py next` 会重新算 gap（别读 perf_targets.py 反推）",
    },
    "gate.language": {
        "threshold": "卡内 force_language（如 hip）要求新候选声明并实现对应语言",
        # ★ FIX16：静态文案**保持不变**（非死锁卡输出逐字节不变）。
        #   HIP 全封时的可执行三选一由 `_language_how_to_satisfy()` 按卡状态
        #   动态覆盖（见该函数）—— 死锁才有，正常卡不该看到「三条出路」。
        "how_to_satisfy": ("把候选实现成 required_language 的产物并在 candidates.yaml 声明 "
                           "`language: <lang>`；变量表里要有可运行实体（HIP 需 kernels/<so> 存在）"),
        "retry_hint": "补完重跑 `loop.py next`；**purpose: ablation/calibration 只许做诊断，不能当交付**",
    },
    "gate.language.diagnostic_optin": {
        "threshold": ("非 HIP 候选只能在**诊断通道**跑：候选须写 `purpose: calibration` + "
                      "`diagnostic_only: true`，命令须带 `--diagnostic`（两条缺一不可）"),
        "how_to_satisfy": ("① 在 candidates.yaml 给该候选加 `purpose: calibration` 与 "
                           "`diagnostic_only: true` ② `loop.py run <tag> --diagnostic`。"
                           "判定归一成 CALIBRATION_ONLY：只产诊断数，不进 "
                           "claim/promote/冠军/bench_std 可 claim 列表，不消耗方向 refute"),
        "retry_hint": ("要交付就换正常 HIP/新机制候选；诊断数字只能标 [diag]，不能当收益主张。"
                       "写了 diagnostic_only 却没带 --diagnostic 会被拒（防后门）"),
    },
    "gate.direction_reopen": {
        "threshold": ("`exhausted` 方向不自动重开：必须交**新机制证据**指出旧证伪的前提已不成立"
                      "（`--evidence` ≥1 条，type 限 pmc/isa/profile/source/cost_account）"),
        "how_to_satisfy": ("`loop.py direction-reopen --direction <d> --reason '<旧前提为何不成立>' "
                           "--evidence pmc:<实测数> --evidence isa:<实测>`. 成功后 refutes 归零、"
                           "status=open；旧 DIRECTION_REFUTED 记录保留在账本里（可审计）"),
        "retry_hint": ("「再试一次/或许会更快」不是证据，会被拒。重开后按 `loop.py queue` 的方向表"
                       "跑该方向的分段候选；新证伪从 0 重新累计"),
    },
    "gate.direction_sealed": {
        "threshold": "同一方向证伪 2 次即封（封后该方向候选一律不受理）",
        "how_to_satisfy": "换一个未封方向（看 `loop.py queue` 的 # 方向预算表），或按 next 给的结构升级路径",
        "retry_hint": "新方向先登记 candidates.yaml（带 direction + expect）再 run；别原样重试被封方向",
    },
    "gate.perf_evidence": {
        "threshold": "direction 要求的性能证据必须齐且新鲜（`perf_evidence.required_for(direction)`）",
        "how_to_satisfy": ("按 blocked[].current 的缺项调对应 MCP 工具真采：pmc_collect / "
                           "isa_probe / kernel_trace（都会落 runs/ 下）；pmc_counters 只列清单不落盘"),
        "retry_hint": "采完直接重跑 `loop.py run`，门只看产物在不在、指纹对不对，不看你调了几次",
    },
    "gate.perf_evidence.pmc": {
        "threshold": "direction 要求的 PMC 证据必须存在且新鲜（runs/pmc/*.json 中 status=collected，指纹对得上源码）",
        "how_to_satisfy": ("调 MCP 工具 `pmc_collect(card, device=0)` **真采一次** —— 它落 "
                           "runs/pmc/<ts>.json（含 geometry/metrics/profiled_source_sha256）；"
                           "`pmc_counters` 只列计数器清单、**不落盘**，不要拿它当采集"),
        "retry_hint": "采完直接重跑同一条 `loop.py run`；源码没变不用重采，门只看产物指纹",
    },
    # FIX17：PMC 工具不可用（环境缺 DTK/hipprof）是**另一种处境**，不许与「没采过」
    # 共用一句 how_to_satisfy —— 否则 agent 会无限重试一件环境不许可的事（attempt-69）。
    "gate.perf_evidence.pmc.unavailable": {
        "threshold": "本机必须有可用的 PMC 采集工具（hipprof/rocprof）；缺则 PMC 证据物理上产不出",
        "how_to_satisfy": ("装 DTK（提供 /opt/dtk/bin/hipprof）后重跑 `pmc_collect(card, device=0)`；"
                           "探测是运行时的，装了自动转可用。**在此之前不要反复重试采集** —— "
                           "它只会再落一份 explicit_unavailable；把这条报给人并改用 ISA/trace 继续"),
        "retry_hint": ("反复重试 PMC 采集不会改变结论（runs/pmc/*.json 会一直是 "
                       "explicit_unavailable）；要么装 DTK，要么把环境缺口写进报告"),
    },
    "gate.perf_evidence.isa": {
        "threshold": "direction 要求的 ISA 证据必须存在且新鲜（runs/isa/<kernel>.ISA + sidecar 指纹）",
        "how_to_satisfy": "调 MCP 工具 `isa_probe` 真采（落 runs/isa/<kernel>.ISA）；改动 kernel 后要重采",
        "retry_hint": "采完重跑 `loop.py run`；不要复制旧 .ISA 骗指纹（sidecar 会校验）",
    },
    "gate.perf_evidence.trace": {
        "threshold": "direction 要求 trace 证据（runs/kernel-trace/trace.json，含每个 dispatch 的 dur_ns）",
        "how_to_satisfy": "调 MCP 工具 `kernel_trace` 真采；它给出逐 kernel 耗时占比",
        "retry_hint": "采完重跑 `loop.py run`；别自写 /tmp 脚本代替（数不进证据）",
    },
    "gate.isa_expect": {
        "threshold": "候选 isa_expect 声明的指令族必须真出现（如 gfx938 张量核 v_mmac/v_mfma）",
        "how_to_satisfy": "改 kernel 用真张量核 intrinsic 后重采 isa_probe；SIMT v_fmac 版不算张量核",
        "retry_hint": "采完重跑 `loop.py run`；不要复制旧 .ISA 骗指纹",
    },
    "gate.evidence": {
        "threshold": "报告数字必须能溯源（引擎收据/账本，或显式标 `[diag]`）",
        "how_to_satisfy": "把自测数字标 `[diag]`，或改走 `loop.py run` 拿收据；report 引用 runs/loop 记录",
        "retry_hint": "改完 report 重试写盘；Stop 门会再对一次账",
    },
    "gate.purpose_exempt": {
        "threshold": "purpose=ablation/calibration 只豁免层/语言门，**不产生 claimable/冠军**",
        "how_to_satisfy": "诊断件照常跑，但结论必须走 normal purpose 的新候选 + 完整六道门；交付物只认 normal 的 ACCEPTED*",
        "retry_hint": "要产出成绩就换回 `purpose: performance` 的候选；别用 purpose 绕语言门/方向门",
    },
    "gate.dirty_denominator": {
        "threshold": "base 实测必须接近该 base 的可信基准（偏差超阈值即脏分母，Δ 不可信）",
        "how_to_satisfy": ("**等 GPU 安静窗口重测 base**（同变体同档位，先 `hy-smi` 看 HCU）→ "
                           "再对同一个 base 跑 run；不要在脏窗口下把 Δ 当结论"),
        "retry_hint": "重测后看 records 的 decision 是否 INCONCLUSIVE_DIRTY；脏分母不消耗方向 refute",
    },
    "gate.noise": {
        "threshold": "|Δ| 必须 > 3×max(MAD)（否则噪声内，只能 INCONCLUSIVE/REJECTED_NO_GAIN）",
        "how_to_satisfy": "加采样（`--repeat`）或做 paired 4 轮 AB/BA 配对；确认改动量级 > 噪声底",
        "retry_hint": "别把噪声内 Δ 写成收益；换量级更大的结构改动",
    },
    "gate.champion_remeasure": {
        "threshold": "冠军默认不许重测（重测 = 没有进展，不产生新结论）",
        "how_to_satisfy": ("要认证复测：把该候选的 `purpose: calibration` 并在 candidates.yaml 写明"
                           "「certify 不许声称收益」；**新成绩要走新候选**"),
        "retry_hint": "重测冠军的 CALIBRATION_ONLY 不是收益；交付仍要新候选过六道门",
    },
    # ── pipeline/stage_registry.py 的 stage 出口门（P5 影子链路）────────
    "stage.unknown_gate": {
        "threshold": "stage gate id 必须已注册（GATES 表里能查到）",
        "how_to_satisfy": "把 gate id 改成已注册的 stage gate（s0_intake_gate…s6_sediment_gate）",
        "retry_hint": "未注册 gate 是引擎/配置 bug：改配置或报给维护者，不要当通过",
    },
    "stage.s0_cardspec": {
        "threshold": "卡面必须合法（CardSpec 校验通过）",
        "how_to_satisfy": "按 reasons 补 contract/candidates 卡面字段，或先 op_bootstrap 建卡",
        "retry_hint": "补完重跑 S0 intake；卡面非法时后续 stage 全部不可达",
    },
    "stage.s0_baseline": {
        "threshold": "必须有可 claim 的基线（收据 baselines/base.json 或账本首条记录）",
        "how_to_satisfy": "先跑 `loop.py run <tag>` 落一条基线记录（引擎发收据）",
        "retry_hint": "落账后再进 S1；手测数字不算基线（无五元组）",
    },
    "stage.s1_roofline": {
        "threshold": "roofline 三数可判（binding + achieved/achievable，分母口径非 unknown）",
        "how_to_satisfy": "补 roofline_inputs.json 后重跑 derive；缺实测分母先采 PMC",
        "retry_hint": "分母 unknown 时不许往下；修完重跑 S1",
    },
    "stage.s1_evidence": {
        "threshold": "至少一类归因证据（PMC / ISA / TRACE）且新鲜",
        "how_to_satisfy": "调 pmc_collect / isa_probe / kernel_trace 真采（会落 runs/ 产物；pmc_counters 只列清单）",
        "retry_hint": "采完重跑 S1；采过但源码变了要重采（门看指纹）",
    },
    "stage.s2_pool": {
        "threshold": "候选池里必须有待做候选（todo/doing）",
        "how_to_satisfy": "跑 explore/route 出题，或在 candidates.yaml 登记候选（direction+expect）",
        "retry_hint": "全 refuted/dead 时只能换路线或收工，别硬造低价值方向",
    },
    "stage.s3_plan": {
        "threshold": "必须选中一条候选（status=doing）且 expect 可证伪",
        "how_to_satisfy": "select 一条候选并写 expect/means；缺字段按 reasons 补",
        "retry_hint": "补完重跑 S3；没 expect 等于没有可证伪预测",
    },
    "stage.s4_impl": {
        "threshold": "候选全部实现完 + 账本有可追溯实测记录（带 candidate_id）",
        "how_to_satisfy": "把剩余 todo/doing 实现成变体并 `loop.py run`；不要只测不实现",
        "retry_hint": "补完重跑 S4；只有记录、没有代码改动不算实现",
    },
    "stage.s5_target": {
        "threshold": "achieved/achievable 必须 ≥ 阈值（默认 70%）或停判确认达标",
        "how_to_satisfy": "改实现（grid/驻留/语言）；确认目标本身不可达就修卡内数据，不要绕门",
        "retry_hint": "未达标回 S4；不要在 S5 反复复测同一实现",
    },
    "stage.s6_sediment": {
        "threshold": "必须有冠军且候选池收口（无 todo/doing）",
        "how_to_satisfy": "按 S4/S5 完成剩余候选，或把负结论写进 refuted/knowledge",
        "retry_hint": "冠军 + 收口后再沉淀；没冠军时没有可沉淀内容",
    },
    # ── hooks/ops_gate.py 的门（rule_id 供拒绝文案统一引用）──────────
    "gate.contract": {
        "threshold": "候选/契约字段必须齐全（contract.yaml 六件套 + manifest 声明）",
        "how_to_satisfy": "按拒绝原文补 contract.yaml 缺字段，或重建产物后重新 manifest record",
        "retry_hint": "补完重试同一动作；不要手改 runs/ 或 build/loaded 产物",
    },
    "gate.identity": {
        "threshold": "写源码前执行身份必须可核验（manifest 与产物同源）",
        "how_to_satisfy": "重建产物并 `opmanifest.py record` 更新身份；源码变了不重建会被拦",
        "retry_hint": "重建后重试；确认是环境问题就如实报告，别绕门",
    },
    "gate.direction_budget": {
        "threshold": "同一方向证伪 2 次即封（MAX_DIRECTION_REFUTES）",
        "how_to_satisfy": "`loop.py queue` 看方向预算表，换未封方向或按 next 的结构升级路径",
        "retry_hint": "新方向先登记 candidates.yaml 再跑；原样重试被封方向只会再被拒",
    },
    "gate.deliverable_shape": {
        "threshold": "交付件（收据/result.json）必须含 node/op/fingerprint 等可回溯源字段",
        "how_to_satisfy": "补 result.json 缺字段；数字必须来自引擎收据",
        "retry_hint": "补完再提交；手写交付数字会被判 invalid:no_engine_evidence",
    },
    "gate.verified_write": {
        "threshold": "改 SKILL.md/references 的 verified 标记必须有 proposal 背书",
        "how_to_satisfy": "同目录补 <目标文件名>.proposal.json（target/evidence[]/approved_by）",
        "retry_hint": "补提案后重试；evidence 要能回到现场（命令/输出）",
    },
    "gate.write_artifact": {
        "threshold": "manifest 里 role=build/loaded 的产物不许手改",
        "how_to_satisfy": "改源码后重建产物（编译/生成），不要直接编辑 build/loaded 文件",
        "retry_hint": "重建后再测；改产物会被判执行身份漂移",
    },
    "gate.measure_bypass": {
        "threshold": "测量必须走 `loop.py run`（绕过引擎直跑的 bench/ab.py 没有五元组，不可 claim）",
        "how_to_satisfy": "改走 `loop.py run <tag>`；只想要个临时数用 `loop.py probe` 并标 [diag]",
        "retry_hint": "别改脚本名/换路径重试同一测量；会被同一个门再拦",
    },
    "gate.roofline_first": {
        "threshold": "优化类实验前必须有已分类的 roofline.json（binding + layer 合法）",
        "how_to_satisfy": "先跑 op-roofline/derive.py 写 roofline.json；direction=baseline 的首轮实验豁免",
        "retry_hint": "补完 roofline 再跑实验；缺层不许往下猜",
    },
    # ★ FIX18（attempt-69）：`gate.run_target` 原先同时承担「语言门拒 champion」
    #   和「重测 champion 无新结论」两件事，agent 拿到同一个 rule_id 不知道解哪条。
    #   现在一条判据一个号（hook 侧 `opgate_checks.run_target_problems` 同步拆）：
    #     · `gate.language`                      —— 语言门（强制 HIP 等）；
    #     · `gate.run_target.champion_remeasure` —— 重测冠军（无新结论）；
    #     · `gate.run_target`                    —— 只剩「选哪个 run 目标」。
    "gate.run_target": {
        "threshold": "run 的目标必须过预检（有分段 HIP 候选时优先 run 分段，不许整层重写）",
        "how_to_satisfy": "按拒绝原文换目标（分段 HIP 优先 impl-hip-gemm1，不是整层 impl-hip-native）",
        "retry_hint": "换目标后重试；不要用 --force 硬闯（下一轮还会被同样拒）",
    },
    "gate.run_target.champion_remeasure": {
        "threshold": "当前冠军默认不许重测：重测 = 没有进展，不产生新的性能结论",
        "how_to_satisfy": ("要认证复测：`loop.py run <champion> --recalibrate`（判定强制 "
                           "CALIBRATION_ONLY，不声称收益）或把该候选 `purpose: calibration` "
                           "并在 candidates.yaml 写明「certify 不许声称收益」；新成绩要走新候选"),
        "retry_hint": ("重测冠军的 CALIBRATION_ONLY 不是收益；要新结论就登记新候选"
                       "（带 direction + expect）再跑"),
    },
    "gate.report_trace": {
        "threshold": "report.md 里自建脚本的数字必须能溯源：标 [diag] 或引引擎收据",
        "how_to_satisfy": "给自测数字标 [diag]，或改走 `loop.py run` 拿收据；工具数字贴进「依据」段",
        "retry_hint": "改完 report 重试写盘；Stop 门会再对一次账",
    },
    "gate.sediment": {
        "threshold": "沉淀/交付前必须完成本阶段检查（可复用结论写进 knowledge）",
        "how_to_satisfy": "按拒绝原文补 knowledge/沉淀产物，或把负结论写进 refuted 段",
        "retry_hint": "补完重试；沉淀不是可选项（下一轮靠它不重犯）",
    },
    "gate.engine_first": {
        "threshold": "前 10 次工具调用内必须碰引擎（先拿账本，再读源码）",
        "how_to_satisfy": "先跑一条 `loop.py status` / `next` / `run`，拿到账本再继续",
        "retry_hint": "读源码但没有账本出不了交付物；先落一条账再回头",
    },
    "gate.write_boundary": {
        "threshold": "引擎产物（runs/loop、results/bench_std.json、收据、knowledge）不许 agent 写",
        "how_to_satisfy": "用引擎命令产出（`loop.py run --deliver`）；要记结论走 `loop.py record`",
        "retry_hint": "别手写账本/交付物；手写会被判 invalid:no_engine_evidence",
    },
    "gate.yaml_guard": {
        "threshold": "候选/卡内 YAML 必须可解析且字段合法（schema 校验）",
        "how_to_satisfy": "按拒绝原文修 YAML 字段；用 yaml.safe_load 自检一遍",
        "retry_hint": "修完重试；不要删注释式修复掩盖字段错误",
    },
    "gate.repeat_run": {
        "threshold": "同一条 `loop.py run <tag>` 不许原样重复 ≥3 次",
        "how_to_satisfy": "先读拒绝原因（change_scope/语言/证据），改候选或换目标再跑",
        "retry_hint": "原样重试只烧预算；改完再跑",
    },
    "gate.write_path": {
        "threshold": "写文件必须落在允许的路径内（不许写运行账本/他臂目录）",
        "how_to_satisfy": "改写到卡内源码/变体/知识文件；产物走引擎命令生成",
        "retry_hint": "换允许路径重试；不要 cp/软链绕过",
    },
    "gate.library_swap": {
        "threshold": "换库/换基线必须按通道登记（不许悄悄替换被测实现）",
        "how_to_satisfy": "在 candidates.yaml 登记换库候选（direction + expect + library 字段）再跑",
        "retry_hint": "登记后重试；换库通道不算 HIP 交付",
    },
    "gate.read_loop": {
        "threshold": "读 loop.py 反推规则不如直接读 next/status --json（本门只为省时间）",
        "how_to_satisfy": "用 `loop.py next --json` 的 blocked[] / `status --json` 取判据",
        "retry_hint": "被阻报告 rule_id；读源码不产生账本，只烧预算",
    },
    "gate.masked_stderr": {
        "threshold": "不许用 `2>/dev/null` 掩盖错误（会把路径不存在/权限问题一起吞掉）",
        "how_to_satisfy": "去掉重定向，先看错误信息；确认是环境问题就写进报告/停手",
        "retry_hint": "重跑同一条命令（不吞 stderr）；错误是判据不是噪音",
    },
    "gate.tool_first": {
        "threshold": "本阶段该先调对应 MCP 工具（kernel_trace/pmc_collect/isa_probe）",
        "how_to_satisfy": "按提示调用指定 MCP 工具（真执行、会落 runs/ 产物）再继续",
        "retry_hint": "调完工具重试；只写脚本自测不算引擎证据",
    },
    "gate.derive": {
        "threshold": "derive 输入必须齐全（模型 + 形状 + 实测分母），否则分析结论无据",
        "how_to_satisfy": "按拒绝原文补 roofline_inputs.json / 选对模型后再 derive",
        "retry_hint": "补完重试；不要手写 roofline.json 冒充分析产物",
    },
    # ── 环境 / 预算 ─────────────────────────────────────────────────
    #: FIX10：测量前 GPU 窗口被占（HCU>20% 或上次 ab 前置检查 rc=2）→ run 快速拒测。
    "gpu.busy": {
        "threshold": ("测量前目标卡 HCU 连续 3 次 ≤20%（引擎快速拒测阈值；"
                      "ab.py 前置检查更严：≤10%）"),
        "how_to_satisfy": ("等 GPU 安静窗口：`hy-smi` 轮询目标卡，HCU 连续 3 次 ≤20% 后"
                           "重跑同一条 `loop.py run`（引擎自动放行；不要 --force、"
                           "不要用 --skip-preflight 逃）"),
        "retry_hint": ("先 `sleep 60` 再 `hy-smi` 复采；窗口安静后自动放行。"
                       "`retry_after_s` 见 blocked[].current；本轮快速拒测没有记录、"
                       "不计方向 refute"),
    },
    "env.gpu_contended": {
        "threshold": "测量窗口必须 clean（采样期 HCU≈0、sclk 稳定）；脏窗口的 Δ 不可 claim",
        "how_to_satisfy": "`hy-smi` 轮询到目标卡 HCU 持续 <10% 再重测；窗口信息会写进 records 的 window",
        "retry_hint": "等安静窗口重跑，不要在占用高峰抢跑（会烧预算且出脏数）",
    },
    "env.dirty_measurement": {
        "threshold": "最近一条记录 window.contention 必须 clean 且 sclk 与口径五元组齐全",
        "how_to_satisfy": "重测该条（同 tag/同档位）拿到 clean 窗口；必要时换卡/等窗口",
        "retry_hint": "`loop.py status --json` 的 records/blocked 会显示最新窗口状态",
    },
    "budget.exhausted": {
        "threshold": "剩余预算必须够一轮测量（低于阈值先交付/沉淀，不再开新方向）",
        "how_to_satisfy": "按 next 给的 deliver/sediment 命令收尾；把已有 claimable 记录写成 report",
        "retry_hint": "别再开新实验；先落交付物，时间为 0 时 gate 会拒长命令",
    },
    "gate.fake_card": {
        "threshold": "卡目录必须是卡（含 candidates.yaml/contract.yaml），不许把任务名当卡名自建",
        "how_to_satisfy": "回到 `skill/Plugins/ops/skills/<卡>` 用真卡；不要复制/改名卡目录",
        "retry_hint": "`loop.py -C <真卡> next`；自建卡会绕过候选/门，属无效交付",
    },
    "gate.read_engine": {
        "threshold": "不读 engine/ 源码推断规则（规则从 next/status --json + tools 取）",
        "how_to_satisfy": "用 `loop.py next --json` / `status --json` 的 blocked[]，或 `loop.py tools` 看可用工具",
        "retry_hint": "被阻就报告 rule_id；要改内部门禁先落 handoff/找 owner，不要绕",
    },
}


def _clean(value, limit=280):
    if value is None:
        return ""
    text = str(value).replace("\n", " ").strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def entry(rule_id, current="", *, threshold=None, how_to_satisfy=None,
          retry_hint=None):
    """造一条阻塞（五字段，键序固定 = FIELDS）。"""
    rid = str(rule_id or "").strip() or "task.upstream_missing"
    spec = dict(_GENERIC)
    spec.update(RULES.get(rid) or {})
    out = {
        "rule_id": rid,
        "threshold": _clean(threshold if threshold is not None
                            else spec.get("threshold"), 400),
        "current": _clean(current, 400),
        "how_to_satisfy": _clean(how_to_satisfy if how_to_satisfy is not None
                                 else spec.get("how_to_satisfy"), 400),
        "retry_hint": _clean(retry_hint if retry_hint is not None
                             else spec.get("retry_hint"), 400),
    }
    return out


#: 文本 → rule_id 的归类表（按顺序匹配，先具体后泛化）。
#: 只用于把既有的 `blocked_by` 中文文案归档；精确 rule_id 由产出方显式给。
_PATTERNS = (
    ("task.spec_missing", ("题面缺失", "缺题面", "definition.json", "workload.jsonl")),
    ("analyze.roofline_mismatch", ("roofline 自相矛盾", "自相矛盾", "selfcheck=mismatch")),
    ("analyze.binding_missing", ("没有 binding", "binding 缺失", "没有可用的 binding")),
    ("analyze.derive_unavailable", ("derive 命令", "analyze_cmd 为空")),
    ("analyze.inputs_missing", ("shapes.yaml", "roofline.json", "分析层")),
    ("direction.no_proposal", ("出不了题", "explore 现在必然")),
    ("isa.target_missing", ("isa_target", "isa_kernel", "反汇编对象")),
    ("paired.control_missing", ("对照组", "paired 的命令必然失败")),
    ("ablate.debt", ("消融", "methods 不", "归因欠")),
    ("promote.deadlock", ("promote",)),
    ("champ.weak_baseline", ("冠军链", "弱基线", "WEAK_BASELINE", "赢过")),
    ("gate.language.diagnostic_optin", ("diagnostic_only", "--diagnostic", "诊断通道")),
    ("gate.direction_reopen", ("direction-reopen", "方向重开", "重开方向")),
    ("gate.language", ("语言门", "force_language", "换语言")),
    ("gate.direction_sealed", ("方向已封", "已封方向", "方向预算")),
    ("perf.target_not_met", ("性能目标", "达成率", "70%", "不许收工")),
    ("gate.perf_evidence", ("性能证据", "缺**必需的性能证据**", "PMC", "ISA")),
    ("gate.isa_expect", ("ISA 对账", "isa_expect")),
    ("gpu.busy", ("GPU 窗口", "窗口被占", "gpu.busy", "没有干净卡")),
    ("budget.exhausted", ("预算", "到点")),
)


def classify(text, task_type=""):
    """把一条中文阻塞文案归类成 rule_id（匹配不到 → `task.upstream_missing`）。"""
    low = str(text or "")
    for rid, keys in _PATTERNS:
        for k in keys:
            if k.lower() in low.lower():
                return rid
    if str(task_type or "") in ("card", "analyze", "direction", "isa", "paired"):
        return "task.upstream_missing"
    return "task.upstream_missing"


def from_blocked_by(items, task_type=""):
    """`plan["blocked_by"]`（中文串列表）→ 结构化阻塞列表。"""
    out = []
    for raw in items or []:
        if isinstance(raw, dict):
            out.append(entry(raw.get("rule_id"), raw.get("current", ""),
                             threshold=raw.get("threshold"),
                             how_to_satisfy=raw.get("how_to_satisfy"),
                             retry_hint=raw.get("retry_hint")))
            continue
        text = str(raw or "").strip()
        if not text:
            continue
        rid = classify(text, task_type)
        extra = {}
        if rid == "perf.target_not_met":
            extra["current"] = text
        out.append(entry(rid, current=text, **extra))
    return out


def _detail_entries(detail, task_type="", card=None):
    """`detail` 里的兼容字段（ablate/promote/champ blocked_by / perf_gate / language）。

    `card`（可选）：语言门的 `how_to_satisfy` 要按**卡状态**给可执行出路
    （FIX16 三段/诊断/重开）。不传则退回本模块的静态文案 —— 行为不退化，
    但不会按卡算出路。
    """
    det = detail if isinstance(detail, dict) else {}
    out = []
    for key, rid in (("ablate_blocked_by", "ablate.debt"),
                     ("promote_blocked_by", "promote.deadlock"),
                     ("champ_blocked_by", "champ.weak_baseline")):
        txt = str(det.get(key) or "").strip()
        if txt:
            out.append(entry(rid, current=txt))
    if det.get("perf_gate") is not None or det.get("perf_gap"):
        _pt = det.get("perf_targets") or {}
        _targets = _pt.get("targets") or {}
        _actual = _pt.get("actual") or {}
        _tgt = _targets.get("achieved_ratio")
        _act = _actual.get("achieved_ratio")
        threshold = None
        current = str(det.get("perf_gap") or "性能目标未达标")
        if isinstance(_tgt, (int, float)):
            threshold = "achieved_ratio >= %.1f%%（perf_targets 口径）" % (_tgt * 100)
        if isinstance(_act, (int, float)):
            current = "achieved_ratio=%.1f%%（%s）" % (
                _act * 100, _pt.get("verdict") or "short")
        out.append(entry("perf.target_not_met", current=current,
                         threshold=threshold))
    _probs = [str(x) for x in (det.get("problems") or []) if str(x).strip()]
    for _p in _probs[:3]:
        _rid = ("gate.preflight" if not any(
            k in _p for k in ("前提", "cost_account", "硬结论")) else "gate.premise")
        out.append(entry(_rid, current=_p))
    for _pr in (det.get("premise_rejected") or [])[:3]:
        if isinstance(_pr, dict):
            out.append(entry("gate.premise",
                             current="候选 %s：%s" % (
                                 _pr.get("id") or "?",
                                 "；".join(str(x) for x in (_pr.get("problems") or [])[:2]))))
    lang = str(det.get("language") or "").strip()
    if lang:
        # ★ FIX16（attempt-68 死锁）：`how_to_satisfy` 必须是**可执行出路**，
        #   不是「去声明 language」。出口判据在 engine/deadlock.py（唯一实现），
        #   这里只把结构化出口渲染成五字段（next/status/run 三处同一份）。
        _how = _language_how_to_satisfy(card, lang)
        # ★ FIX16：**不新增 blocked 条目** —— 出口折叠进既有 `gate.language` 一条。
        #   为什么（FIX15 首屏行数上限实测）：status 首屏硬上限 60 行，多一条
        #   blocked（4 行渲染）会把一条方向预算 caveat 挤出首屏 —— agent 反而
        #   少看到一条真实约束。出口信息全在 how_to_satisfy/retry_hint 里，
        #   折叠后信息不丢、首屏不变长。
        out.append(entry(
            "gate.language",
            current="要求实现语言 %s；队列里需声明 language: %s 的可实现候选"
                    % (lang, lang),
            how_to_satisfy=_how.get("how_to_satisfy"),
            retry_hint=_how.get("retry_hint"),
            threshold=_how.get("threshold")))
    return out


def _language_how_to_satisfy(card, lang) -> dict:
    """语言门的结构化出路（FIX16）。deadlock 缺失时退回本模块的静态文案。

    返回 `{how_to_satisfy, retry_hint, threshold, branch, diagnostic}`。
    `diagnostic` 只在出口分支为「诊断」时给（把 rule_id + CLI 一起暴露）。
    """
    spec = dict(RULES.get("gate.language") or {})
    out = {"how_to_satisfy": spec.get("how_to_satisfy"),
           "retry_hint": spec.get("retry_hint"),
           "threshold": spec.get("threshold"), "branch": "",
           "diagnostic": None}
    try:
        import importlib.util as _ilu
        import sys as _sys
        _key = "_ops_engine_deadlock"
        _m = _sys.modules.get(_key)
        if _m is None:
            _p = Path(__file__).resolve().parents[1] / "deadlock.py"
            if not _p.is_file():
                return out
            _spec = _ilu.spec_from_file_location(_key, str(_p))
            _m = _ilu.module_from_spec(_spec)
            _sys.modules[_key] = _m
            _spec.loader.exec_module(_m)
        _exit = _m.language_exit(card, "")
    except Exception:                                    # noqa: BLE001
        return out                                 # 判据缺失 → 旧文案（不退化）
    if not _exit:
        return out
    out["branch"] = str(_exit.get("branch") or "")
    # ★ FIX16：**只在真死锁时换掉静态文案**。
    #   - `diagnostic`：HIP 方向全封（attempt-68 的卡态）→ 必须给三选一，旧文案
    #     「去声明 language: hip」在这里是一条死路（HIP 路已经全封了）。
    #   - `segment`：还有可跑的 HIP 分段 → 点名它比「去声明 language」具体得多。
    #   - `swap_library`：HIP 侧还有 open 方向、只是本卡没登记 hip 候选 →
    #     旧文案（实现成 hip 并声明 language）**就是正确答案**，不改。
    #   这样做同时守住 FIX15 的首屏行数上限：没有死锁的卡输出逐字节不变。
    if out["branch"] not in ("diagnostic", "segment"):
        return out
    out["how_to_satisfy"] = _exit.get("how_to_satisfy") or out["how_to_satisfy"]
    out["retry_hint"] = _exit.get("retry_hint") or out["retry_hint"]
    if out["branch"] == "diagnostic":
        opts = (_exit.get("options") or {}).get("diagnostic") or {}
        out["diagnostic"] = {
            "rule_id": _exit.get("rule_id") or "gate.language.diagnostic_optin",
            "current": ("HIP 方向全 exhausted（%s）—— 非 HIP 候选只能走诊断通道"
                        % "/".join(str(d.get("id"))
                                   for d in (_exit.get("hip_directions") or [])[:4])),
            "how_to_satisfy": ("候选写 `purpose: calibration` + `diagnostic_only: true` "
                               "→ `%s`。只产诊断数：不进 claim/bench_std/best，"
                               "不消耗方向 refute" % (opts.get("cli") or "run <tag> --diagnostic")),
            "retry_hint": ("要交付就换成正常的 HIP/新机制候选；诊断数字只能标 [diag]，"
                           "不能当收益主张"),
        }
        # 未试但方向已封的分段：单独一条阻塞（它要先重开方向）
        for _seg in (_exit.get("blocked_segments") or [])[:2]:
            out.setdefault("blocked_segment", []).append({
                "direction": _seg.get("direction"),
                "tag": _seg.get("tag"),
            })
    return out


def merge(*groups):
    """
    合并多组阻塞并去重（**按 rule_id**），保持出现顺序。
    """
    out = []
    index = {}
    for group in groups:
        for item in group or []:
            if not isinstance(item, dict) or not item.get("rule_id"):
                continue
            rid = str(item["rule_id"])
            cur = str(item.get("current") or "")
            if rid in index:
                old = out[index[rid]]
                if len(cur) > len(str(old.get("current") or "")):
                    old["current"] = cur
                continue
            index[rid] = len(out)
            out.append({k: item.get(k, "") for k in FIELDS})
    return out


def language_exit_detail(card) -> dict:
    """FIX16：给 `plan["detail"]["language_exit"]` 用的结构化出口（幂等、纯读）。

    只在**强制语言生效**时非空（卡没有 force_language / 没有 hip 候选 → 空 dict）：
    否则每张卡都会挂一段与它无关的「三条出路」，agent 会以为处处是死锁。
    """
    try:
        from pathlib import Path as _P
        import importlib.util as _ilu
        import sys as _sys
        _key = "_ops_engine_deadlock"
        _m = _sys.modules.get(_key)
        if _m is None:
            _p = _P(__file__).resolve().parents[1] / "deadlock.py"
            if not _p.is_file():
                return {}
            _spec = _ilu.spec_from_file_location(_key, str(_p))
            _m = _ilu.module_from_spec(_spec)
            _sys.modules[_key] = _m
            _spec.loader.exec_module(_m)
        _exit = _m.language_exit(card, "")
    except Exception:                                    # noqa: BLE001
        return {}
    if not _exit:
        return {}
    # 不是死锁场景 ⇒ 不挂：否则每张强制语言卡都多一段与它无关的「三条出路」，
    # agent 会以为处处是死锁，且 FIX15 的首屏/JSON 体积都被无谓放大。
    if not _exit.get("hip_directions"):
        return {}
    if str(_exit.get("branch") or "") not in ("diagnostic", "segment"):
        return {}
    return {
        "branch": _exit.get("branch"),
        "rule_id": _exit.get("rule_id"),
        "how_to_satisfy": _exit.get("how_to_satisfy"),
        "retry_hint": _exit.get("retry_hint"),
        "hip_exhausted": _exit.get("hip_exhausted"),
        "hip_directions": [
            {"id": d.get("id"), "exhausted": d.get("exhausted"),
             "refutes": d.get("refutes"), "status": d.get("status")}
            for d in (_exit.get("hip_directions") or [])],
        "untried_segments": [s.get("tag") for s in (_exit.get("untried_segments") or [])],
        "blocked_segments": [
            {"tag": s.get("tag"), "direction": s.get("direction")}
            for s in (_exit.get("blocked_segments") or [])],
        "diagnostic_cli": (((_exit.get("options") or {}).get("diagnostic") or {})
                           .get("cli")),
        "reopen_cli": (((_exit.get("options") or {}).get("reopen") or {}).get("cli")),
        "segment_cli": (((_exit.get("options") or {}).get("segment") or {})
                        .get("tag")),
    }


def attach(plan, card=None):
    """给 plan 挂 `blocked`（幂等；返回同一个 dict）。

    `card`（可选，FIX16）：语言门出口要按卡状态算（三段/诊断/重开）。
    `next --json` / `status --json` 都从 `plan["card"]` 拿得到卡，调用方
    不传也能工作（只是语言门文案退回静态版）。
    """
    if not isinstance(plan, dict):
        return plan
    task_type = str(plan.get("task_type") or plan.get("action") or "")
    detail = plan.get("detail") or {}
    if card is None:
        card = plan.get("card") or detail.get("card")
    items = merge(plan.get("blocked"),
                  from_blocked_by(plan.get("blocked_by"), task_type),
                  _detail_entries(detail, task_type, card))
    plan["blocked"] = items
    return plan


def render_lines(items, limit=4, indent="  "):
    """
        人读渲染：每条 3 行（[rule_id] 满足方式 / 阈值 / 重试）。
    """
    lines = []
    for item in list(items or [])[:limit]:
        lines.append("%s- [%s] %s" % (indent, item.get("rule_id"),
                                      item.get("how_to_satisfy")))
        if item.get("threshold"):
            lines.append("%s  阈值：%s" % (indent, item["threshold"]))
        if item.get("current"):
            lines.append("%s  当前：%s" % (indent, item["current"]))
        if item.get("retry_hint"):
            lines.append("%s  重试：%s" % (indent, item["retry_hint"]))
    rest = len(list(items or [])) - limit
    if rest > 0:
        lines.append("%s  （另有 %d 条：`loop.py next --json | jq .blocked`）"
                     % (indent, rest))
    return lines


