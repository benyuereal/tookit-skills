# **默认跑前置检查**（scripts/bench_preflight.py）。
# 2026-11-25 的 5 小时根因是「设备绑定方式」问题 —— 纯 torch 探活查不出，
# 必须用自定义 kernel 试。默认检查是为了不依赖「谁记得跑」。
# 想跳过必须显式 --skip-preflight，且那时测出的数字不可信。
if not {{a}}.skip_preflight:
    try:
        from bench_preflight import preflight
    except ImportError:                                      # 没装检查器不阻塞
        preflight = None
    if preflight is not None and not preflight(
            device=getattr({{a}}, "device", None)):
        print("✗ 前置检查未全过 —— 加 --skip-preflight 可强制继续，"
              "但测出的数字不可信", file=sys.stderr)
        return 2