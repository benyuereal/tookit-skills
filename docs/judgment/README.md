# 判据与规范

> **什么算过、什么算没过。** 这一区的文档都有「可执行判据」的要求：判据要么是一条命令，要么是一个测试，否则不算判据。

← [文档站首页](../README.md) · 浏览器版：[index.html](index.html) · 全局索引：[../INDEX.html](../INDEX.html)

**目录**

- [本区收什么](#本区收什么)
- [三条容易搞反的](#三条容易搞反的)
- [本区规矩](#本区规矩)

## 本区收什么

| 文档 | 判什么 | 判据长什么样 |
|---|---|---|
| [`JUDGMENT-TABLE.md`](JUDGMENT-TABLE.md) | 当前状态该返回哪个 action | 17 行有序判定；行号被 `scripts/check_reachability.py` 的用例引用 |
| [`DATA-CONTRACT-AUDIT.md`](DATA-CONTRACT-AUDIT.md) | 数据契约有没有打架 / 缺失 / 结构化不良 | §五 10 条判据，可执行版是 `scripts/check_data_contract.py` |
| [`TESTING.md`](TESTING.md) | 一个检查该放 L0 还是 L3 | 唯一分层判据：**要不要花 token 让模型回答** |
| [`EVALS.md`](EVALS.md) | skill 该不该被拉起、回答里该有什么 | 静态门 `run_evals.py`（零成本进 CI）+ 动态门 `skill_eval.py`（烧 token，按需） |
| [`STANDARDS.md`](STANDARDS.md) | 命名 / 结构 / 脱敏合不合规 | 前缀例外清单 + `scripts/skill_lint.py` |
| [`DEBT.md`](DEBT.md) | 哪些债还没还 | D1 起每条都带「怎么查出来」 |
| [`ABLATION-BY-STAGE.md`](ABLATION-BY-STAGE.md) | 消融该按哪层做、怎么才是可信归因 | 六族 × 运行阶段 × 消融轴 + 结构化归因；与 `P0–P4` 正交 |

## 三条容易搞反的

1. **「登记」不是「许愿」** —— 进 `DEBT.md` 的每一条都必须能被机器发现（命令或测试），否则删掉。
2. **判据先于实现** —— 与判定表不一致时，以判定表为准改代码；要改判定表，先改文档再改代码。
3. **测试层级不要越级** —— 拿 L3（真跑模型）去测一个 `assert os.path.isfile` 能回答的问题，就是烧钱。

## 本区规矩

- 新增判据必须同时给出：**判据文字**、**执行命令**、**失败长什么样**。
- `DEBT.md` 允许超过 400 行（登记册例外），其余文档超过就按章节边界拆。
