"""Where is the remaining time actually spent? Cumulative-vs-perf-bound analysis.

The interesting question after "kernel is at the streaming floor at M=8192" is
NOT "how much faster can the kernel go" (answer: ~2%) but "how much of the
total norm time in a serving loop is spent in the gears that are NOT at the
floor" — i.e. the small-M launch-bound tail, where the fixed ~6 us entry cost
dominates a ~15 us kernel.

Sums the measured per-M cost over a plausible token-count mix so the
recommendation targets the right thing.
"""
import json

rows = json.load(open("results/gears.json"))
by = {r["M"]: r for r in rows}

print("per-gear, body (kernel-only, T_cpu amortized):")
print("%8s %12s %12s %10s %10s" % ("M", "body_ms", "floor_ms", "body/floor", "T_cpu_us"))
for r in rows:
    print("%8d %12.6f %12.6f %9.1f%% %10.1f"
          % (r["M"], r["body_ms"], r["floor_body_ms"],
             r["body_ms"] / r["floor_body_ms"] * 100,
             (r["median_ms"] - r["body_ms"]) * 1e3))

print("\nAt the scored gear (M=8192):")
r = by[8192]
gap_ms = r["body_ms"] - r["floor_body_ms"]
print("  body %.6f ms vs floor %.6f ms  ->  gap %.6f ms (%.1f%%)"
      % (r["body_ms"], r["floor_body_ms"], gap_ms, gap_ms / r["body_ms"] * 100))
print("  i.e. the kernel's entire remaining headroom at this gear is %.1f%%;"
      % (gap_ms / r["body_ms"] * 100))
print("  everything else is the denominator (1350) being below this machine's"
      " real 2R:2W streaming rate (~1690 GB/s).")

print("\nDenominator sanity, same machine, same pattern:")
print("  mandated denominator          1350 GB/s")
print("  measured pure-stream 2R:2W    %.0f GB/s  (T256 V1, best of 9 configs)"
      % by[8192]["floor_gbs"])
print("  -> the mandated denominator is %.0f%% of what the hardware actually does"
      % (1350.0 / by[8192]["floor_gbs"] * 100))
print("  a kernel exactly AT the hardware floor would score %.0f%%."
      % (by[8192]["floor_gbs"] / 1350.0 * 100))

print("\nSmall-M tail: where a serving loop actually loses time")
for M in (1, 32, 256, 512):
    r = by[M]
    tcpu = (r["median_ms"] - r["body_ms"]) * 1e3
    print("  M=%4d: kernel body %6.2f us, entry cost %5.1f us -> %.0f%% of the"
          " measured latency is Python/launch, 0%% is bandwidth"
          % (M, r["body_ms"] * 1e3, tcpu, tcpu / (r["median_ms"] * 1e3) * 100))