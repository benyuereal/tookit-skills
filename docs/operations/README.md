# 使用与运维

> **怎么把它跑起来、跑完怎么交出去、发版前还要人做什么。** 这一区是给「用的人」的，改引擎看架构区。

← [文档站首页](../README.md) · 浏览器版：[index.html](index.html) · 全局索引：[../INDEX.html](../INDEX.html)

**目录**

- [本区收什么](#本区收什么)
- [另外两个「仪表盘」](#另外两个仪表盘)
- [本区规矩](#本区规矩)

## 本区收什么

| 文档 | 给谁看 | 一句话 |
|---|---|---|
| [`HOW-TO-USE.md`](HOW-TO-USE.md) | 第一次用的人 | 三种驱动方式、六个常见坑、什么时候该找别的 skill |
| [`OPBENCH-USAGE.md`](OPBENCH-USAGE.md) | 评测方 | 三臂 / 多臂对照怎么跑，怎么让分数反映能力而不是反映接口没对上 |
| [`TMP-DIRS.md`](TMP-DIRS.md) | 所有要跑批的人 | 临时文件落点；**`/tmp` 在根盘上，写满会连累所有人** |
| [`GPU-WINDOW.md`](GPU-WINDOW.md) | 要跑 GPU 的任何人 | 真臂独占标记 / 可用窗口判据（2 次 HCU<10%）/ `gpu_window.py --status--wait--hold` / 测试自动避让 |
| [`RELEASE-CHECKLIST.md`](RELEASE-CHECKLIST.md) | 要发版的人 | 框架不背、但发版前必须人做一遍的清单 |

## 另外两个「仪表盘」

| 入口 | 说明 |
|---|---|
| [`../STATE.md`](../STATE.md) | 阶段分布看板，机器生成：`python3 -I scripts/state.py --write` |
| [`../CODE_MAP.md`](../CODE_MAP.md) | 代码地图，机器生成：`python3 -I scripts/gen_code_map.py` |

这两个文件**不要手改** —— 手改的内容下次重生成就没了。

## 本区规矩

- 命令必须能复制粘贴直接跑（相对仓库根），路径不许写死机器名。
- 涉及上机 / 付费的步骤，要写清「不跑会怎样」，让人能判断能不能跳过。
- 每条坑都要带一次真实事故（哪一天、哪个现象、损失是什么）。
