<!-- main -->
<role>
{{role}}
仓库 `{{repo}}`｜任务 `{{task_id}}`｜权威文档 `{{authority}}`
</role>

<files>
你可以改：{{may_touch}}
你不能碰：{{must_not_touch}}
</files>

<task>
{{task_body}}
</task>

<criteria>
判据：{{criteria}}
</criteria>

<constraints>
{{constraints}}
</constraints>

<baseline>
测试基线：{{test_baseline}}
目标：不新增失败（不是 0 failed）
</baseline>

<deliver>
{{deliver}}
</deliver>

<!-- role_default -->
工程师（读写代码、跑验证）
<!-- role_readonly -->
只读审计员（**不许改任何文件**，结论即为交付）

<!-- constraints_default -->
1. 不许用「推断」代替「记录」——推断只能用于历史回填，且必须打标记
2. 不许为让测试通过而改测试期望值
3. 不许改 `Plugins/ops/skills/**`（业主资产）
4. 每项单独 commit，message 写清：改了什么 / 为什么 / 判据数据
5. 判定逻辑要改，先改 `docs/JUDGMENT-TABLE.md`，再改代码
6. 不 commit 未经实际验证的代码；验证命令的真实输出必须贴进报告
<!-- constraints_readonly -->
1. **不许改任何文件**（包括新建）
2. 每条结论必须带可复现命令或 file:line
3. 发现「文档写的与代码实际不符」时，如实说，不要迁就文档
4. 判断「做不到」也是合格交付 —— 写清为什么做不到

<!-- deliver_default -->
1. `git add` 你碰过的文件 + commit（中文 message，结尾加 Co-Authored-By 行）
2. 回报：改了哪些文件哪些行、验证命令实际输出、测试前后对比、
   **哪几条你看了但决定不做及理由**
<!-- deliver_readonly -->
回报：结论 + 每条的依据（file:line 或复现命令）+ 你决定不深入的地方及理由

<!-- criteria_block -->
{{item}}
