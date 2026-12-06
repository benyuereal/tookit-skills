# opverify - module notes (verbatim from scripts/opverify.py module docstring)

opverify — 按算子契约（contract.yaml）判定一次 run 是否通过。

三闸：正确性 / 不变量 / 性能；四档结论：ACCEPTED / REJECTED / INCONCLUSIVE / DIAGNOSTIC-ONLY。
纪律（硬性）：任何 required 项缺数据一律判 REJECTED，不许默认放行。

用法：
    python3 scripts/opverify.py --contract <card>/contract.yaml --check-contract
    python3 scripts/opverify.py --contract <card>/contract.yaml --run runs/auto-iteration/<id> [--json] [--allow-missing perf]
    python3 -I scripts/opverify.py --selftest

退出码：0=ACCEPTED，2=INCONCLUSIVE，1=REJECTED/契约错误。

run 目录里的 result.json 期望字段：
{
  "op": "sparse-mla", "shape": "decode-s128", "variant": "tilelang",
  "env": {"gfx": "gfx938", "dtk": "...", "torch": "..."},
  "correctness": {"max_abs": 6.8e-4, "cosine": 0.999998, "n_compared": 1024},
  "invariants": {"determinism": true, "padding_invariance": true},
  "metrics":  {"median_ms": 1.00, "mad_ms": 0.01},
  "baseline": {"median_ms": 1.10, "mad_ms": 0.02}
}
