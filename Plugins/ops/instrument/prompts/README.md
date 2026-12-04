# `prompts/` —— 提示词模板目录

**这里的每个文件都是对外文本**：它们会被原样喂给被测 agent / 打印给人看。
改一个字就是改 benchmark，所以有 `tests/test_prompt_templates.py` 的**逐字节快照**守着。

新增/改动流程见文末「加一个模板的四步」。

---

## 1. 两套模板，别拿混

| | 本层平铺的 `*.md` | `<子目录>/<名>.txt` |
|---|---|---|
| 渲染器 | `instrument/__init__.py::render`（老） | **`instrument/render.py`（新，严格）** |
| 缺键行为 | 静默渲染成空串 | **抛 `TemplateError`** |
| 现有调用方 | `prompt.py`、`iterate.py`、`propose.py`、`ablate.py`、`task_split.py`、`hooks/ops_session_start.py` | `toolbox.py`、`tool_evidence.py`、`task_split.py`（2026-12-04 起） |
| 状态 | 历史资产，逐步迁移 | **新代码一律用这个** |

新代码统一写：

```python
from instrument import render_strict
text = render_strict("toolbox/detail", count=3, max_tools=5, tools=[...])
```

为什么宽松的那个不能用于新代码：它缺键只是**少一行**，对「模板与代码漂移」是瞎的。
提示词少一行 = 悄悄改了 benchmark，必须炸。（详见 `../render.py` 顶部。）

> ⚠️ **不要写 `from instrument.render import render`**：那会把包属性 `instrument.render`
> 覆盖成模块对象，上面 6 个老调用方会静默拿到模块、一调就 TypeError，且只在
> 特定 import 顺序下才炸。`tests/test_prompt_templates.py` 里有守卫用例钉这件事。

---

## 2. 语法

心智模型一句话：**模板 = 逐行行模板，输出 = 渲染后的行用 `\n` 连接。**
空行就是空行；不写 `\n`；不会多出尾换行（原来的 `"\n".join(lines)` 也没有）。

| 标签 | 语义 |
|---|---|
| `{{name}}` | 变量；可点号取嵌套 `{{sig.card}}`；**缺失 / 值为 None → 抛异常** |
| `{{if:key}}`<br>`…`<br>`{{endif}}` | 条件段：假 → 整段行消失（标签必须独占一行） |
| `{{if:key}}整行正文{{endif}}` | **可选行**：独占一整行，条件假时连行尾换行一起消失 |
| `{{loop:key}}`<br>`…`<br>`{{endloop}}` | 循环段：每个元素把段内的行展开一遍 |

- 循环体内的 `{{name}}` 先查当前元素，再查外层上下文；元素必须带齐契约里声明的**全部**字段。
- **只支持行级条件**：行内半句拼接（`"前" + ("中" if c else "") + "后"`）不支持 ——
  那正是「拼接」本身。
- 占位符用**双**花括号：正文里的 `{card}`、JSON 字面量、`%s` 才能原样抄进模板。
- 文件必须以**恰好一个**换行结尾，行尾不许有多余空白（都会被逐字节带进输出）。

---

## 3. 模板清单

| 模板 | 用途 | 占位符 | 调用方 | 快照用例 |
|---|---|---|---|---|
| `toolbox/detail.txt` | `toolbox --all` 全量工具明细（11 行/工具） | `count` `max_tools`；`loop:tools{id,what,when,stages,paths,tool,maps_to,known_issue,cmd}` | `engine/toolbox.py::detail()` | `toolbox_detail` |
| `toolbox/list.txt` | `status` 的「可用工具」段（2 行/工具） | `stage_label` `stage_when` `hidden` `loop_py`；`loop:tools{id,what,cmd}` | `engine/toolbox.py::render()` | `toolbox_render_*` ×3 |
| `evidence/list.txt` | report 的「## 依据（工具输出）」 | `loop:rows{tool,mark,ts,text}` | `engine/tool_evidence.py::format_evidence()` | `evidence_*` ×5 |
| `task/register.txt` | D2 任务块：只注册，不测性能 | `variant` | `engine/task_split.py::_body()` | `task_register` |
| `task/implement.txt` | D2 任务块：只实现这一条候选 | `variant` `means` | 同上 | `task_implement*` ×2 |
| `task/tune.txt` | D2 任务块：只调一个旋钮 | `variant` | 同上 | `task_tune` |
| `task/ablate.txt` | D2 任务块：没候选时用消融找方向 | `champion` | 同上 | `task_ablate` |

契约（谁用、要哪些键）**唯一真源**是 `../render.py::CONTRACT`，上表只是人读副本；
两者不一致时 `--check` 会红。

---

## 4. 加一个模板的四步

1. 写 `prompts/<域>/<名>.txt`（照上表选域；新域直接建目录，`--check` 会认）；
2. 在 `../render.py::CONTRACT` 里登记：`caller`（文件 + 函数）、`vars`、`loops`；
3. 调用方改成 `render_strict("<域>/<名>", 键=值, …)`，**关键字实参必须和契约完全一致**；
4. 在 `tests/test_prompt_templates.py::CASES` 加用例 → 生成快照：

```bash
OPS_PROMPT_SNAPSHOT=regen python3 -m pytest Plugins/ops/tests/test_prompt_templates.py -q
python3 -I Plugins/ops/instrument/render.py --check
```

四条缺一条，`--check` 或快照会红（模板没登记、键对不上、死契约、用例缺失）。

---

## 5. 已知边界（刻意不做的）

| 边界 | 为什么 |
|---|---|
| 行内条件 / 行内拼接 | 那就是「拼接」本身；硬套模板只是把 `if` 搬进模板文件 |
| 截断后缀（`tool_evidence._TRUNC_NOTE`）留在代码里 | 它接在「按字符切片」的位置后面，不是一整行/一整段 |
| 数值表格、列宽对齐（`positional`/`%.3f`） | 那是计算不是文案（`opt_matrix.utilizations`、`bench/ab.py` 的表） |
| 诊断/错误消息（`*_problems` 系列） | 每条一个判据、措辞一次性；见 `../PROMPT-INVENTORY.md` §2.3 |

盘点与排期台账在 `../PROMPT-INVENTORY.md`。