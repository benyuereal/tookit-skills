#!/usr/bin/env bash
# 同窗口 ABBA：A / D 用各自 bench_std.py，C 用卡内 ab.py（event_batched=同协议）。
#
# DISPATCH-19 §0.3 / §1.2。用法：  bash scripts/bench_abba.sh <GPU> [轮数=3]
#
# 守住三条：同一窗口、每轮记 sclk、顺序 A→D→C→C→D→A 不变。
# 卡被占用（HCU>=60%）直接拒绝 —— 见 DISPATCH-19 §2。
set -u

GPU="${1:?用法: bash scripts/bench_abba.sh <GPU> [轮数]}"
ROUNDS="${2:-3}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
ARM_A="/tmp/opbench-run/arm-A/moe-gating-l1/attempt-1"
ARM_D="/tmp/opbench-run/arm-D/moe-gating-l1/attempt-1"
OUT="$REPO/results"
mkdir -p "$OUT"

hcu() {
  # **必须输出整数**：hy-smi 给的是 "0.0%"/"59.4%"，直接喂给 `[ -ge ]` 会报
  # "integer expression expected" 并返回假 ⇒ 守卫失效（2026-12-01 08:xx 实测：
  # 8 卡全 0% 仍被判成「没回到 <20%」）。这里 printf %d 截断成整数。
  hy-smi 2>/dev/null | awk -v g="$GPU" '$1==g {v=$7; sub("%","",v); printf "%d\n", v; exit}'
}
sclk() {
  hy-smi -a -d "$GPU" 2>/dev/null | sed -n 's/.*sclk clock level: [0-9]* (\([0-9]*\)Mhz).*/\1/p' | head -1
}
stamp() { echo "=== r$1 $2 $(date +%T) sclk=$(sclk) hcu=$(hcu)% ==="; }

if [ -z "$(hcu)" ]; then echo "✗ 读不到 HCU$GPU 利用率" >&2; exit 2; fi
# DISPATCH-19 §2：只有 <20% 才跑；20–60% 与 >60% 都不跑。
# （2026-12-01 01:29 那次就是因为门槛写成 ≥60 才在 59.4% 上跑起来，整批作废。）
if [ "$(hcu)" -ge 20 ] 2>/dev/null; then
  echo "✗ HCU$GPU=$(hcu)% ≥20% —— 按 DISPATCH-19 §2 不测" >&2; exit 3
fi

wait_idle() {          # 每步开跑前等它自己闲下来（最多 60 s），等不到就中止
  local n=0
  while [ "$n" -lt 12 ]; do
    local v; v="$(hcu)"
    [ -n "$v" ] && [ "$v" -lt 20 ] 2>/dev/null && return 0
    n=$((n + 1)); sleep 5
  done
  return 1
}
[ -d "$ARM_A" ] || { echo "✗ A 臂 attempt 目录不存在: $ARM_A" >&2; exit 2; }
[ -d "$ARM_D" ] || { echo "✗ D 臂 attempt 目录不存在: $ARM_D" >&2; exit 2; }

LOG="$OUT/abba_sclk.log"
: > "$LOG"

for r in $(seq 1 "$ROUNDS"); do
  for arm in A D C C D A; do
    if ! wait_idle; then
      echo "✗ 卡 $GPU 在 r$r/$arm 前 60 s 内没有回到 <20% —— 整轮中止（§2）" | tee -a "$LOG"
      exit 4
    fi
    stamp "$r" "$arm" | tee -a "$LOG"
    case "$arm" in
      A) ( cd "$ARM_A" && HIP_VISIBLE_DEVICES="$GPU" PYTHONUNBUFFERED=1 \
             python3 -I scripts/bench_std.py --out "$OUT/abba_${r}_${arm}.json" ) \
           > "$OUT/abba_${r}_${arm}.log" 2>&1 ;;
      D) ( cd "$ARM_D" && HIP_VISIBLE_DEVICES="$GPU" PYTHONUNBUFFERED=1 \
             python3 -I scripts/bench_std.py --iters 50 --warmup 10 --rounds 3 \
             --out "$OUT/abba_${r}_${arm}.json" ) \
           > "$OUT/abba_${r}_${arm}.log" 2>&1 ;;
      C) ( cd "$REPO" && HIP_VISIBLE_DEVICES="$GPU" OPS_GPU="$GPU" OPS_NO_PROMOTE=1 PYTHONUNBUFFERED=1 \
             python3 -I Plugins/ops/skills/op-moe-gating-curated/bench/ab.py \
             --json "$OUT/abba_${r}_${arm}.json" --rounds 3 \
             --shapes pub-decode-128,pub-prefill-8192 \
             --measure-mode event_batched \
             --variants skillhub-gating,triton-fused --base skillhub-gating ) \
           > "$OUT/abba_${r}_${arm}.log" 2>&1 ;;
    esac
    rc=$?
    echo "  rc=$rc sclk_after=$(sclk) hcu_after=$(hcu)%" | tee -a "$LOG"
    if [ "$rc" -ne 0 ]; then
      echo "  ✗ $arm 退出码 $rc（见 $OUT/abba_${r}_${arm}.log）" | tee -a "$LOG"
    fi
  done
done

echo
echo "汇总（median_ms）："
python3 - "$OUT" <<'PY'
import glob, json, os, re, sys
out = sys.argv[1]
rows = {}
for p in sorted(glob.glob(os.path.join(out, "abba_*_*.json"))):
    m = re.search(r"abba_(\d)_([ADC])\.json$", p)
    if not m:
        continue
    r, arm = int(m.group(1)), m.group(2)
    d = json.load(open(p))
    if arm == "A":
        # **A 臂的 JSON 不可信**：它的 bench_std.py 在 final_stats.json 存在时会把
        # median_ms/min_ms 覆盖成「12 次历史运行的中位数」（stored 常数），所以
        # 每次落盘都是同一个数。这里只认它**当场打印**的 [triton] 行。
        log = os.path.join(out, "abba_%d_A.log" % r)
        if os.path.isfile(log):
            txt = open(log, encoding="utf-8", errors="replace").read()
            for m2 in re.finditer(r"\[triton\]\s+(pub-\S+)\s+median=\s*([\d.]+)us", txt):
                rows.setdefault(("A", m2.group(1)), []).append(float(m2.group(2)))
        continue
    if arm == "D":
        for i, s in enumerate(d.get("shapes") or []):
            rows.setdefault((arm, s.get("uuid")), []).append(float(s.get("median_ms")) * 1e3)
    else:
        for run in d.get("runs") or []:
            for v in run.get("variants") or []:
                rows.setdefault(("C/%s" % v.get("tag"), run.get("shape")), []).append(
                    float(v.get("ms")) * 1e3)
for k in sorted(rows):
    v = rows[k]
    print("  %-24s %-18s n=%d med=%.2f us  all=%s" % (k[0], k[1], len(v),
          sorted(v)[len(v) // 2], ["%.2f" % x for x in v]))
PY
echo "日志：$LOG"
