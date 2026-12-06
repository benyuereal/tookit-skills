# opmanifest - module notes (verbatim from scripts/opmanifest.py module docstring)

opmanifest — 执行身份冻结（T10 / P0-1，原 T2，缺陷 D9）。

问题
----
结论说「这个 kernel 是 219.9µs」。但没人能证明 219.9µs 是**这份源码编出来的产物**跑出来的。
三种错配都会让数字变成别的代码的，而且事后看不出来：

  1. 源码改了没重建        -> 测的是旧产物
  2. 产物被另一次构建覆盖  -> 测的是别人的产物
  3. 进程加载的不是这个产物 -> 测的是缓存里另一个

做法
----
把「源码 source / 编译产物 build / 进程实际加载的产物 loaded」三者都钉上 sha256 + mtime：
采集时 `record` 落一份 manifest.json，判定时 `validate` 复核。

契约只声明**要哪些 role、哪些 env 键**；路径由命令行显式给，不扫全盘、不把机器路径写进仓库。

刻意不做
--------
- **不猜路径**：`--artifact role=path` 显式给；glob 必须唯一匹配，否则报错而不是随便挑一个
  （`~/.tilelang/cache` 下有 1700+ 个 `executable.so`，猜必错）
- **不 fail-open**：本工具自身异常 -> 转成问题并按失败处理。
  反过来 `sys.exit(0)  # don't block if the check itself is broken` 会让判定门静默退化
  （坏了也放行、没人察觉，能悄悄退化一个月），我们不抄。
- **不验数字对不对**：只验「这份数字配这份代码」。数字本身归 opverify / op-roofline。

退出码
------
record   : 0=写入成功，1=参数或 IO 问题
validate : 0=一致，1=不一致或无法判定（问题逐条打印）
