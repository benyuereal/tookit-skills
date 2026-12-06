import os
import sys
from pathlib import Path
CARD = Path(__file__).resolve().parents[1]
_root = next((q for q in CARD.parents
              if os.path.isfile(os.path.join(str(q), "scripts", "opverify.py"))), None)
if _root is None:
    raise RuntimeError(
        "卡必须在仓库树内（找不到 <repo>/scripts/opverify.py）：%s —— "
        "把卡放到 <repo>/Plugins/ops/skills/ 下再跑" % CARD)
_SHARED = CARD.parent / "_shared"
for _p in (str(_SHARED), str(_root / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bench_ab as _ab  # noqa: E402
#: card_doctor 静态判据：本适配器有可 claim 的测量模式（协议在 _shared/bench_ab.py）
_CLAIMABLE_MODES = ("event_isolated", "event_batched", "end_to_end")
def main(argv=None):
    a = _ab.parse_args(argv, description="op-fusion-add-rmsnorm-quant A/B 适配器")
    if not a.skip_preflight:
        try:
            from bench_preflight import preflight
        except ImportError:                                  # 没装检查器不阻塞
            preflight = None
        if preflight is not None and not preflight(device=getattr(a, "device", None)):
            print("✗ 前置检查未全过 —— 加 --skip-preflight 可强制继续，"
                  "但测出的数字不可信", file=sys.stderr)
            return 2
    return _ab.run(a, CARD)
if __name__ == "__main__":
    sys.exit(main())