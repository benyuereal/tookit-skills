import pathlib
import runpy
import sys
_HERE = pathlib.Path(__file__).resolve()
_TARGET = _HERE.parents[2] / "engine" / "loop.py"   # parents[2]=Plugins/ops（2026-12-05 搬进 skills/，深一层）
if not _TARGET.is_file():
    sys.exit("ERROR: 找不到 %s —— ENGINE 迁移未完成" % _TARGET)
if __name__ == "__main__":
    print("[deprecated] 已迁到 engine/loop.py；本 shim 保留 3 个版本", file=sys.stderr)
    runpy.run_path(str(_TARGET), run_name="__main__")
else:
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("op_optimize_engine", str(_TARGET))
    _mod = _ilu.module_from_spec(_spec)
    sys.modules["op_optimize_engine"] = _mod
    _spec.loader.exec_module(_mod)
    globals().update(_mod.__dict__)