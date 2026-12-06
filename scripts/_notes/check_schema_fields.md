# check_schema_fields - module notes (verbatim from scripts/check_schema_fields.py module docstring)

加字段前先问一句：这个字段 schema 认不认。

## 为什么有这个脚本

2026-11-24/25 同一个错误犯了 **三次**：
  ① rmsnorm-fused.yaml 加 `comparison_note` → E6 未知字段
  ② 5 张降级卡加 `downgrade_reason`/`downgraded_on` → E6 未知字段
  ③ 同一次里把 `last_verdict.status` 写成 `draft`（枚举里只有 none/predicted/
     measured/refuted/at_floor）→ E6 非法值

三次都是"我以为可以加"，而答案就在 `validate.py` 的常量里。
30 行的检查器比第四次犯错便宜 —— 这是巡检给的规则，本文件实现它。

## 判据从哪来

不自己维护一份白名单（那会变成第三处记账），而是**从 validate.py 的常量读**：
  STATUSES / VERDICT_STATUSES / REQUIRED_TOP / 各子结构允许的键。
读不到就退化成"只检查已知的三个枚举"，并在输出里说明。

用法：
    python3 -I scripts/check_schema_fields.py <卡.yaml> --field <字段名>
    python3 -I scripts/check_schema_fields.py <卡.yaml> --list      # 列出所有合法字段
    python3 -I scripts/check_schema_fields.py --selftest
