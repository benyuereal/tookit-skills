# FLOW · 一个需求进来，我们怎么运转

> 2026-12-02。**这份文件只回答一个问题：给一个算子优化需求，从进入到交付，实际走哪些步。**
> 不列文件清单（那在 `CODE_MAP.md`），不讲设计意图（那在 `ENGINE.md`）。
> 所有步骤名都能对到真实命令。

**目录**

- [0. 一张图看懂](#0-一张图看懂)
- [1. 谁做什么（agent vs 引擎）](#1-谁做什么agent-vs-引擎)
- [2. 一轮迭代内部（时序）](#2-一轮迭代内部时序)
- [3. 多轮 vs 单轮：两种用法](#3-多轮-vs-单轮两种用法)
- [4. 现在这条流程在哪断（三个断点）](#4-现在这条流程在哪断三个断点)
- [5. 一句话记住这条流程](#5-一句话记住这条流程)
- [6. 每一步对应哪个命令（速查）](#6-每一步对应哪个命令速查)

---

## 0. 一张图看懂

```mermaid
flowchart TD
    START(["需求进来<br/>题面 task.md + workload.jsonl + reference.py"])

    START --> HAS{"有现成的卡吗?"}
    HAS -->|没有| BOOT["op_bootstrap.py<br/>从题目生成一张卡<br/>（6 件套：candidates / variants / shapes /<br/>contract / bench/ab.py / baselines）"]
    HAS -->|有| CARD
    BOOT --> CARD["卡就绪"]

    CARD --> FRONT["**loop.py status**（前门）<br/>① 现在什么状态<br/>② 下一步做什么 + 命令<br/>③ 想跑多轮 → advance.py<br/>④ 当前该用的工具 3-5 条<br/>⑤ 卡的历史最好成绩"]

    FRONT --> ANALYZE["① 分析<br/>derive.py → roofline.json<br/>binding（慢在哪）+ layer（哪一层）+ ceiling"]
    ANALYZE --> DIRECTION["② 定方向<br/>candidates.yaml 里挑 direction<br/>来源：实测证据 > 结构推理 > 外部经验<br/>没头绪 → 查 implementations/registry.yaml"]
    DIRECTION --> BUILD["③ 造实现<br/>variant_forge.py（Triton 超参自动生成）<br/>forge_step.py（编译 + 体检）<br/>或 agent 手写（候选标 forge: manual）"]
    BUILD --> RUN["④ 跑实验<br/>loop.py run &lt;tag&gt;<br/>六道门 → bench/ab.py（同进程 A/B）→ judge"]
    RUN --> LEDGER[("runs/loop/*.jsonl<br/>本轮证据（权威）")]
    LEDGER --> DECIDE{"⑤ 判定"}
    DECIDE -->|ACCEPTED| ABLATE["⑥ 归因<br/>ablate.py（消融：哪个改动真有用）<br/>isa_probe.py（ISA：优化真进指令了吗）"]
    DECIDE -->|REJECTED / INCONCLUSIVE| DIRECTION
    ABLATE --> CLAIM["⑦ 审计<br/>loop.py claim（五项）<br/>不过 → 进不了结论"]
    CLAIM --> PROMOTE["⑧ 晋升<br/>loop.py promote<br/>base.json + baseline_history.jsonl"]
    PROMOTE --> MORE{"⑨ 还有空间吗?"}
    MORE -->|有| ANALYZE
    MORE -->|没有| DELIVER["⑩ 交付<br/>write_bench_std → results/bench_std.json<br/>+ report.md"]
    DELIVER --> SEDIMENT["⑪ 沉淀<br/>distill_knowledge.py → knowledge/best_known.json"]
    SEDIMENT --> SCORE["⑫ 评分<br/>scorecard.py（D/C/Q）· depth.py（DS）"]

    style FRONT fill:#dff,stroke:#099,stroke-width:2px
    style RUN fill:#ffe,stroke:#990
    style LEDGER fill:#efe,stroke:#090
    style CLAIM fill:#ffe,stroke:#990
```

**三个高亮节点是引擎不可绕过的地方**：
- `status` —— 唯一入口（agent 只记这一个命令）
- `run` —— **唯一会跑 bench 的地方**，六道门都在这里
- `claim` —— 唯一能让数字变成结论的关口

---

## 1. 谁做什么（agent vs 引擎）

```mermaid
flowchart LR
    subgraph AGENT["agent 做（判断类）"]
        A1["分析瓶颈、读 registry"]
        A2["定方向、写 hypothesis"]
        A3["写实现（HIP / 结构改动）"]
        A4["读失败原因、决定下一步"]
    end
    subgraph ENGINE["引擎做（判定类，不可绕过）"]
        E1["status / next<br/>给出下一步 + 命令"]
        E2["run 的六道门<br/>登记/归因/完成判定/方向预算/已证伪/天花板"]
        E3["bench + judge<br/>同进程 A/B、3×MAD、精度门"]
        E4["记账 runs/loop<br/>五元组 caliber"]
        E5["claim 五项审计"]
        E6["promote 晋升"]
        E7["write_bench_std 交付物"]
    end
    A1 --> A2 --> A3 --> E2
    E2 --> E3 --> E4 --> E5 --> E6 --> E7
    E4 --> A4 --> A2
    E1 -.指路.-> A1
```

**分工铁律**：agent 只做判断和写实现；**测量、判定、记账、交付物一律由引擎做**。
`engine/guard.py` 会拦「直接跑 bench/ab.py」的命令。

---

## 2. 一轮迭代内部（时序）

```mermaid
sequenceDiagram
    autonumber
    participant AG as agent
    participant LP as loop.py run
    participant AB as bench/ab.py
    participant JG as judge
    participant LG as runs/loop/*.jsonl

    AG->>LP: run <tag> --bench-std results/bench_std.json
    LP->>LP: 六道门（candidates 登记 / bottleneck 归因 / done_when /<br/>方向预算 / refuted 拒跑 / allowed_actions）
    Note over LP: 任何一道不过 → rc=2，不跑
    LP->>AB: 同进程交替 A/B（base 每轮重测）
    AB-->>LP: base/cand ms + MAD + maxdiff + measure_mode
    LP->>JG: 精度主口径 + 3×MAD 显著性 + measure_mode 前置门
    JG-->>LP: ACCEPTED_* / REJECTED_* / INCONCLUSIVE
    LP->>LG: append 一条记录（含五元组 caliber）
    LP->>LP: write_bench_std（若带 --bench-std）
    LP-->>AG: 终端表 + 判定
    AG->>LP: claim --tag <tag>
    LP-->>AG: 五项 PASS / FAIL
```

**读图要点**：
- `run` **永不拒绝**（没精度数据也能跑，用于筛方向）；拦人的是 `claim` 和 `promote`
- `measure_mode` 是独立前置门，不能折进显著性
- 判定只有一份实现（`judge.py`），`scripts/ablate.py` 也复用它，不另起一套

---

## 3. 多轮 vs 单轮：两种用法

```mermaid
flowchart TD
    subgraph SINGLE["单轮（loop.py run）"]
        S1["agent 自己决定下一步"] --> S2["loop.py run 一个 tag"] --> S3["看判定"] --> S1
    end
    subgraph MULTI["多轮（advance.py）"]
        M1["build_plan 按 expected_gain 排序"] --> M2["gate 前提门"] --> M3["**批量** top-K 交给 loop.py run<br/>（base 只测一次，各变体同口径）"]
        M3 --> M4["读判定 → replan"] --> M5{"停?<br/>贴地板 / 预算耗尽 / 连续 refuted"}
        M5 -->|继续| M1
        M5 -->|停| M6["出 summary"]
        M7["队列空 + --forge"] --> M8["forge_next 自动造候选"] --> M1
    end
```

**关键差别**：
- 单轮：agent 每次只跑一个，靠人/agent 决定顺序
- 多轮：`advance.py` 一次批跑 K 个，**base 只测一次**（同口径更准），且队列空能自动 forge

---

## 4. 现在这条流程在哪断（三个断点）

```mermaid
flowchart TD
    R(["需求"]) --> C["卡就绪"]
    C --> F["loop.py status"]
    F --> X1{{"断点 1<br/>status 只说单轮<br/>不提 advance.py"}}
    X1 --> RUN["agent 自己写 bench<br/>自己出数"]
    RUN --> X2{{"断点 2<br/>口径会骗人<br/>小 kernel 用 event_isolated 高估 4 倍<br/>@triton.jit 在函数体内 = 217 倍"}}
    X2 --> X3{{"断点 3<br/>错了的结论进不了账本<br/>（opt 的 -4.52% 全程无记录）"}}
    X3 --> BAD(["结论不可追溯"])

    F -.已修 12-02.-.-> G1["status 第一屏加<br/>「多轮编排」+ 工具清单"]
    RUN -.待修.-.-> G2["口径硬规则<br/>+ 4 轮配对"]
    X3 -.已修部分.-.-> G3["成果必须入账<br/>（规则 A）"]

    style X1 fill:#fdd
    style X2 fill:#fdd
    style X3 fill:#fdd
    style G1 fill:#dfd
    style G3 fill:#dfd
    style G2 fill:#ffd
```

**断点 1 已修**（12-02 `c58ec5b`：status 第一屏加了多轮编排 + 工具清单）。
**断点 2、3 在修**（`selfdev-c` 的口径闸门 / `gates-d` 的判别层）。

---

## 5. 一句话记住这条流程

> **需求 → 有卡吗 → status 看下一步 → 分析(binding) → 定方向 → 造实现 → run → 判 →
> 归因 → claim → 晋升 → 还有空间就回到分析 → 交付 → 沉淀 → 评分**

**agent 只需要记一个命令：`loop.py status`。** 其余都是它从开始的输出里抄下来的。

---

## 6. 每一步对应哪个命令（速查）

| 步 | 命令 | 谁做 |
|---|---|---|
| 建卡 | `python3 -I scripts/op_bootstrap.py` | engine |
| **看下一步** | **`loop.py -C <卡> status`** | **agent 第一步** |
| 单步命令 | `loop.py -C <卡> next` | engine 给 |
| 分析 | `python3 -I Plugins/ops/skills/op-roofline/derive.py grouped-gemm -C <卡> --shape <形状>` | engine |
| 查参照 | `Plugins/ops/skills/op-optimize/references/implementations/registry.yaml` | agent 读 |
| 造变体 | `scripts/variant_forge.py` / `scripts/forge_step.py` | engine |
| **跑实验** | **`loop.py -C <卡> run <tag>`** | **engine 唯一入口** |
| 多轮编排 | `scripts/advance.py --card <卡> --max-rounds 3` | engine |
| 归因 | `scripts/ablate.py` / `scripts/isa_probe.py` | engine |
| 审计 | `loop.py -C <卡> claim --tag <tag>` | engine |
| 晋升 | `loop.py -C <卡> promote --tag <tag>` | engine |
| 交付 | `run` 时带 `--bench-std` 自动写 | engine |
| 沉淀 | `scripts/distill_knowledge.py` | engine |
| 评分 | `scripts/scorecard.py` / `scripts/depth.py` | 评测方 |
