# _shared/card.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/_shared/card.py:1

卡内共享 helper —— load_shape / 计时中位数 / 比较 / 隔离调用 / 带宽达成率。

这些函数原来在 17 张卡的 `_common.py` 里各抄一份（合计 ~1,100 行），
口径漂移过一次（ULP 判据、输出份数、噪音地板），所以只留这一份。

用法（卡内 `_common.py`）：

    from _shared.card import load_shape_for, compare, run_isolated

    def load_shape(arg=None):
        return load_shape_for(__file__, arg)


### Plugins/ops/skills/_shared/card.py:19

往上找 `<repo>/scripts/opverify.py`（用 os.path.isfile：抗不可读祖先目录）。

    为什么不用 Path.is_file()：臂工作目录在深路径时，祖先目录对臂用户不可搜索，
    pathlib 的 is_file() 不吞 EACCES，会抛裸 PermissionError 把「卡放错位置」
    放大成整轮 0 记录（真臂 attempt-10 实测）。
    

### Plugins/ops/skills/_shared/card.py:49

读本卡 shapes.yaml 的某个档位，返回 dict（带 `_name`）。

    arg 可以是档位名或直接是文件相对路径；空则取第一个档位。
    

### Plugins/ops/skills/_shared/card.py:115

可信调用：输入副本 + 输出 clone + 检测输入被原地改写。

    返回 (out, [被原地改写的输入名])。输入副本是必须的：变体之间共享同一份
    buffer 时，先跑的那个把输入改了，后跑的就测不出问题。
    
