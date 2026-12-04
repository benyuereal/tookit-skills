# 方案 · 数字五元组（caliber_stamp）：让"跨天比较"第一次成为可能

> 今天 4 个数据伪影，**每个都缺五元组里的一元**。这不是巧合 —— 缺了它，任何篡改都无声无息。
> 本文件给实现规格，每条带验收。**核心原则：缺字段 = 不可比较 = 拒收，不是警告。**

---

## §0 四个伪影 ↔ 缺哪一元（映射是精确的）

| 伪影 | 缺哪一元 | 现象 |
|---|---|---|
| `write_bench_std` 多档 uuid 撞车 | **口径** | 同一 uuid 两条数，无法区分是哪个形状档 |
| `note` 写死 `event_isolated` 与字段矛盾 | **口径** | 口径自相矛盾，读的人不知道信哪个 |
| `iters` 取 `rounds(5)` 而非真迭代数 | **口径** | 分母未知，无法判断置信度 |
| A 臂 JSON 被 `final_stats` 覆盖成 8.64 常数 | **代码 md5** | 跑的是两份不同文件，md5 一对就露馅 |

**3/4 是口径，1/4 是代码身份。所以五元组的核心是「口径 + 代码 md5」。**

---

## §1 五元组定义（写进 `bench_std.json` 顶层 `caliber`）

```json
{
  "task": "op-moe-gating-curated",
  "shapes": [ ... ],
  "impl": "...",

  "caliber": {
    "mode": "event_batched",          // event_batched | event_isolated | back_to_back
    "iters": 50,                       // 真实计时次数（不是 rounds）
    "warmup": 10,
    "flush": "outside_event_pair",     // outside | inside | none
    "sync": "end_only",                // end_only | per_call
    "wrapper": "prebound",             // prebound | as-is
    "time_source": "cuda_event",       // cuda_event | wall_clock
    "sha256": "<上述字段的规范化 sha256>"   // ← 口径指纹，比较只认这个
  },

  "code": {
    "impl_file": "impl_gating_topk_softmax.py",
    "impl_sha256": "c29a8849...",      // 被测算子的源码哈希
    "bench_sha256": "...",             // 计时脚本的哈希
    "card_sha256": "..."               // contract+variants 的哈希（可选）
  },

  "env": {
    "host": "node3",
    "device": "BW1101",
    "sclk_mhz": 1200,                  // 测量期间实测（不是标称）
    "sclk_source": "hy-smi",
    "hcu_samples": [0, 1, 0, 0, 1],    // 采样到的占用率
    "torch": "2.11.0", "hip": "6.3.26113"
  },

  "window": {
    "start": "2026-12-01T07:57:00+08:00",
    "end":   "2026-12-01T08:05:12+08:00",
    "duration_s": 492,
    "contention": "clean",              // clean | dirty（HCU 任一次 >20% 即 dirty）
    "reason": "5/5 采样 HCU<2%"
  },

  "denominator": {
    "variant": "skillhub-gating",       // 跟谁比
    "value_us": 25.84,
    "stamp_sha256": "..."               // 分母自己的五元组摘要（防分母被换）
  }
}
```

---

## §2 写入实现（改 `loop.py::write_bench_std`，约 60 行）

### 2.1 新模块 `Plugins/ops/engine/caliber.py`

```python
"""五元组读写与比较。任何比较必须走这里。"""
import hashlib, json, re, subprocess
from datetime import datetime

def sclk_mhz(device="0"):
    """读实测 sclk。复用 scripts/rank_impls.py:67 的实现。"""
    ...

def hcu_sample(device="0"):
    """读一次 HCU%，失败返回 None。"""
    ...

def file_sha256(p) -> str:
    h = hashlib.sha256()
    h.update(open(p, "rb").read())
    return h.hexdigest()

def caliber_fingerprint(cal: dict) -> str:
    """口径指纹：只对**影响可比性**的字段做 sha，不含时间/sclk。"""
    keys = ("mode", "iters", "warmup", "flush", "sync", "wrapper", "time_source")
    body = {k: cal.get(k) for k in keys}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()

def make_stamp(*, mode, iters, warmup, flush, sync, wrapper,
               impl_path, bench_path, variant, base_value_us,
               base_stamp_sha=None, host, device, t0, t1, hcu_samples):
    cal = {...}   # 按 §1 填
    cal["sha256"] = caliber_fingerprint(cal)
    ...
    return {"caliber": cal, "code": {...}, "env": {...},
            "window": {...}, "denominator": {...}}
```

### 2.2 `write_bench_std` 里加一段

```python
def write_bench_std(out_path, card, ab, variants, denominator=None,
                    stamp=None):          # ← 新增参数
    ...
    doc = {..., "task": ..., "shapes": rows, "impl": ..., "detail": {...}}
    if stamp:
        doc["caliber"] = stamp["caliber"]
        doc["code"] = stamp["code"]
        doc["env"] = stamp["env"]
        doc["window"] = stamp["window"]
        doc["denominator"] = stamp["denominator"]
    else:
        doc["comparable"] = False         # 缺 stamp ⇒ 显式标不可比
        doc["comparable_reason"] = "no caliber stamp"
    ...
```

**注意 `detail.caliber` 已经存在（旧字段）** —— 新的是顶层 `caliber`（结构化），旧的保留但标注 `deprecated`。

### 2.3 调用点（`loop.py run`）

```python
from caliber import make_stamp, sclk_mhz, hcu_sample

_t0 = datetime.now(); _hcu = [hcu_sample(dev) for _ in range(3)]
... 跑 ab ...
_t1 = datetime.now()
stamp = make_stamp(
    mode=..., iters=..., warmup=10, flush="outside_event_pair",
    sync="end_only", wrapper=_wrapper_kind(variants),
    impl_path=impl_file, bench_path=card/"bench"/"ab.py",
    variant=tags[0], base_value_us=..., base_stamp_sha=...,
    host=socket.gethostname(), device=dev,
    t0=_t0, t1=_t1, hcu_samples=_hcu,
)
write_bench_std(..., stamp=stamp)
```

---

## §3 比较器 `scripts/compare_bench.py`（新文件，约 100 行）

```bash
python3 -I scripts/compare_bench.py a.json b.json
# 输出：COMPARABLE | 拒绝原因
```

### 拒收规则（任一不满足 → `NOT_COMPARABLE`）

```python
def comparable(a, b) -> tuple[bool, str]:
    if "caliber" not in a or "caliber" not in b:
        return False, "缺 caliber（旧文件或不完整）"
    if a["caliber"]["sha256"] != b["caliber"]["sha256"]:
        return False, "口径指纹不同：%s vs %s" % (a["caliber"]["mode"], b["caliber"]["mode"])
    if a["code"]["impl_sha256"] != b["code"]["impl_sha256"]:
        return False, "实现代码 md5 不同（不是同一份代码）"
    sa, sb = a["env"]["sclk_mhz"], b["env"]["sclk_mhz"]
    if abs(sa - sb) / max(sb, 1) > 0.05:
        return False, "sclk 差 %.1f%%（>5%%）" % (abs(sa-sb)/sb*100)
    if a["window"]["contention"] != "clean" or b["window"]["contention"] != "clean":
        return False, "测量窗口不干净（HCU 超标）"
    if a["denominator"]["variant"] != b["denominator"]["variant"]:
        return False, "分母不同：%s vs %s" % (...)
    return True, "OK"
```

**`--strict`**：额外要求 `window.duration_s <= 1800`（同窗口 = 30 分钟内）。

---

## §4 守门（两道）

### 4.1 `card_doctor.py` 加第 12 项

```
"bench_std 有完整五元组"：读 `results/bench_std.json`，断言
  caliber.sha256 / code.impl_sha256 / env.sclk_mhz / window.contention / denominator.variant
  五项齐全；缺任一项 → FAIL
```

### 4.2 给 `claim` 加一道

`loop.py claim` 读记录时，若 `bench_std` 缺五元组 → 在 `checks` 里加一条
`{"key":"stamp","passed":false,"why":"缺五元组，数字不可进入比较表"}`。
**不阻断 claim（claim 是"能不能用"），但报告里必须可见。**

---

## §5 存量处理（不许改历史数）

```bash
python3 -I scripts/caliber_stamp.py --backfill --dry-run     # 看会标哪些
python3 -I scripts/caliber_stamp.py --backfill               # 只加 "comparable": false
```

**规则**：
- 旧文件**只标记不改数**（`comparable: false`, `comparable_reason: "pre-stamp"`）
- 三臂历史数据无法回填五元组（sclk/窗口没记）→ **全部标不可比**
- **D4/分数不受影响**（scorecard 不看五元组），但**任何对比表必须拒收它们**

---

## §6 验收（必须含变异验证）

```bash
# V1 新跑一次，五元组齐全
python3 -I Plugins/ops/engine/loop.py -C <卡> run <tag> --rounds 1
python3 - <<'PY'
import json; d=json.load(open("<卡>/results/bench_std.json"))
for k in ("caliber","code","env","window","denominator"):
    assert k in d, "缺 %s" % k
assert d["caliber"]["sha256"] and d["code"]["impl_sha256"]
print("✓ 五元组齐全")
PY

# V2 比较器能拒收（造 4 个变异）
python3 -I scripts/compare_bench.py a.json a.json                    # 期望 COMPARABLE
python3 -I scripts/compare_bench.py a.json mutated_mode.json         # 期望拒：口径不同
python3 -I scripts/compare_bench.py a.json mutated_code.json         # 期望拒：md5 不同
python3 -I scripts/compare_bench.py a.json mutated_sclk.json         # 期望拒：sclk 差>5%
python3 -I scripts/compare_bench.py a.json mutated_denom.json        # 期望拒：分母不同

# V3 变异验证脚本（关键）
python3 -m pytest scripts/tests/test_caliber_stamp.py -q
# 必须断言：把 make_stamp 的 iters 改成 5 → caliber.sha256 变化 → 比较器拒绝

# V4 card_doctor 新项能红
python3 -I scripts/card_doctor.py --card <卡>   # 删掉 bench_std 的 caliber 字段后应 FAIL
```

---

## §7 明确不做

- ❌ 不把五元组写进 `scorecard`（计分只看轮次，别混）
- ❌ 不给旧数据编造 sclk/窗口（宁可标不可比）
- ❌ 不做"缺字段自动补默认值"（那等于没有）
- ❌ 不在比较器里做"差不多就算可比"（差 5% 就是不可比）

---

## §8 一句话

> **今天 4 个伪影里 3 个缺口径、1 个缺代码 md5。五元组不是"更多字段"，是"缺一就拒收"。**
> **做完之后：任何两次测量要么可比较（五元组一致），要么明确不可比 —— 不会再出现"悄悄替换还照样排名"。**
