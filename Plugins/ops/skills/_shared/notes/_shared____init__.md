# _shared/__init__.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/_shared/__init__.py:1

skills 公共库：17 张卡的重复 helper / bench / accuracy / trace 模板只留这一份。

设计纪律（改这里之前先读）：
  * 本目录**不是**卡；卡目录只留数据 + 薄适配（_common.py 的 maths 与变体 runner、
    bench/ab.py 与 bench/acc_probe.py 的 CLI 入口）。
  * 卡必须能被 harness 整仓拷贝（`shutil.copytree(skills)` 进 agent 工作目录）：
    所有模块只按相对路径向上找 `<repo>/scripts/opverify.py`，不依赖安装、不写死绝对路径。
  * 计时/精度口径只有一份。卡的 bench 文件是 shim，改口径改这里。

