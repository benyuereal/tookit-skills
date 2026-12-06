# 判定表对照结果（2026-12-04）

> 来源：只读审计 agent 对 `docs/judgment/JUDGMENT-TABLE.md` 19 行逐行核对 + 实测。
> 两条 commit：`1f6d60a`（行 0）、`3a8ed49`（行 8 + 行 2 + 可达性用例）。

**目录**

- [一、★ 最重要的结论：19 行里真实可达只有 8 行](#一-最重要的结论19-行里真实可达只有-8-行)
- [二、已修的两条](#二已修的两条)
- [三、决定不修的 5 处（每条都有理由）](#三决定不修的-5-处每条都有理由)
- [四、可达性用例](#四可达性用例)
- [五、给接手人的提醒](#五给接手人的提醒)

---

## 一、★ 最重要的结论：19 行里真实可达只有 8 行

| 行 | 900s 一轮能否走到 | 证据 |
|---|---|---|
| 0 地板 stop | ❌ 几乎不会 | 9 张有 roofline 的卡只有 3 张能算出 remaining，其中仅 `op-rmsnorm-fused=-0.0015` 命中，且它 0 条记录 |
| 1 card | ✅ | 新卡 |
| 2 analyze | ✅ | 8 张卡里 7 张 `layer=measured` → 一直卡这 |
| 3/4 预算收尾 | ✅ | harness 注入 deadline，最后一轮必命中 |
| 5 direction | ✅ | — |
| 6/7 sediment/stop | ⚠️ 只有**无冠军**的卡 | 有冠军的被 promote 抢走 |
| 8 fix | ✅（修完才可达）| 改前 `has_history` 短路 → 永不 |
| 9 implement | ✅ | — |
| **10 ab_test** | ✅ **唯一真实跑到的** | 293 条记录全由 run 产生 |
| 11 ablate | ❌ **结构性不可达** | `runs/ablate/` 全仓 **0 个 jsonl** |
| 12 isa | ❌ **结构性不可达** | 全仓 `isa_expect` **0 处** → `applicable=False` 永远 |
| 13 paired | ⚠️ 少见 | 需冠军 `significant=false`；`champion_of` 只认 ACCEPTED |
| 14 claim | ❌ 900s 内走不到 | 293 条里 claim PASS 85 条，**没有一个走到下一步** |
| 15 promote | ❌ 同上 | 且全局冠军是 PENDING_E2E，A1 后会挡回 deliver |
| 16 deliver | ⚠️ | 有 bench_std 的 1 张、有 report.md 的 1 张，**同卡两者都有的 0 张** |

**⇒ 真实可达 1/2/3/4/5/8/9/10（8 行）；11/12/14/15/16 结构性走不到。**

这印证交接文档 §9 的「真实覆盖 1/14」，也印证 `check_reachability.py` 的
26/26 只是「构造状态能触发」，**不代表真臂会走到**。

---

## 二、已修的两条

| commit | 修了什么 | 实测 |
|---|---|---|
| `1f6d60a` | 行 0 地板判定去掉 `if calib:` 前置（表要求无条件）| `op-rmsnorm-fused`：改前 direction，改后 **stop** |
| `3a8ed49` | 行 8 预检门恢复（`5a7e0ac` 的性能提交把 `has_history` 提前 return 放在六道门之前 → 有记录的卡 `preflight().ok` 恒 True）；行 2 补 `selfcheck`/`binding` 拦截 | 行 8：改前 direction，改后 **fix**；行 2：真卡 selfcheck=mismatch → 改前 implement，改后 **analyze+blocked_by** |

**行 8 那条是真回归** —— 我提交的 `5a7e0ac`（性能优化）意外短路了预检门。已修。

---

## 三、决定不修的 5 处（每条都有理由）

### 1. 行 6/7 排在冠军链之后 —— **表本身有洞**

表写「队列空 + **有记录**」，没声明**冠军存在时**怎么办。
代码在 `2919` 显式去掉 `champ is None`，但冠军链 `2556` 的更早 return 已把有冠军的卡吃掉。

实测：队列空 + 冠军 + knowledge 空 + 交付物缺 → **promote**（不是 sediment，也不是 deliver）。
语义上**是对的**（冠军没晋升，先晋升），但表里没这一行。

**判断：表要补一行「有冠军 + 队列空 → 走冠军链」，不是代码要改。**

### 2. 行 11 的两道额外前置 —— 刻意的设计

表说「`measurable_n == 0` → ablate」，代码要求 `methods >= 2`。
而全仓 16 张卡 **0 张有完整 methods**，硬堵会死整条链。

**另发现一个真 bug（未修）**：`ablate_state` 的 `done` 判据含
```python
bool(recs and not any(r.get("champion") for r in recs))
```
只要 `runs/ablate/` 里有任意一条**没有 champion 字段**的记录就判 `done=True`，
**绕过 `measurable_n` 判据** —— 与表行 11「不许把没做归因当做完了」直接冲突。

未修原因：修它会把 `test_plan_cmd_contract` 的夹具判成「未完成」（那是对的），
但需同时改夹具期望值，**超出该 agent 的授权**。

### 3. 行 1「6 件套」vs 代码「3 件」

`CARD_FILES = ("candidates.yaml", "_common.py", "bench/ab.py")`。
若按表字面判 6 件，**9/12 张卡会被判 card**（包括正在跑的 5 张有账本的卡）。

**判断：表的措辞要改**（代码注释已说明「只列跑 nextstep 必需的三件」）。

### 4. 行 2 的 binding 判据是「透传」不是「校验」

`selfdev.diagnose` 把 `d.get("binding") or d.get("bound")` 直接塞进返回值。
**副作用**：只有 `bound` 没有 `binding` 的卡仍能过（如 `op-rmsnorm-fused`）。

符合表「binding 不可用」的字面（bound 也是 bound），但若要严格只认 `binding` 字段需再改。

### 5. 行 3/4 的 `OPBENCH_BUDGET_S` 完全没用到

代码只读 `OPBENCH_DEADLINE_TS` 算剩余；`_budget_low`（20% 版本）**是死变量**。
实测伪造 `DEADLINE_TS=now+10` 不设 `BUDGET_S` → 仍正确判 deliver。

**⇒ 交接文档 D2 的判据已满足，D2 不需要再做。**

---

## 四、可达性用例

```
python3 -I scripts/check_reachability.py          → 可达 26/26
python3 -I scripts/check_reachability.py --rows   → 可达 20/20（新增，逐行）
```

**构造不到/不单独覆盖的**：
- 行 6/7 与冠军链的冲突 —— **不是构造不出来，是代码顺序与表不一致**（如实记为 MISS）
- 行 11 的 `methods<2` 子情况 —— 期望值取决于对表的解释
- `stop` 的两条表外出口（缺题面 / premise 全不成立）—— 表里没行号

---

## 五、给接手人的提醒

1. **A1 的 e2e 门位置**已确认正确（冠军链最前面，`2559` 之前）——
   若放 promote 分支（`2843`）会被 ablate/claim 永久短路。
2. **`check_reachability.py::_clone` 现在会摘掉 `pmc_crosscheck`** ——
   因为克隆源 `op-moe-layer-l1` 本身是 mismatch，不摘的话行 5–8 全部先命中行 2。
   这是夹具中性化，**没改任何期望值**。
3. **`test_code_map.py` 会红** —— `scripts/check_data_contract.py` 未登记进
   `gen_code_map.py` 的列表。

---

**版本**：v1 / 2026-12-04
