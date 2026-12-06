# json_schema_mini - module notes (verbatim from scripts/json_schema_mini.py module docstring)

零依赖 JSON Schema 子集校验器（技能库快照数据自校验用）。

支持关键字子集：type（含多类型数组/["x","null"]）、required、properties、
items、enum、const、minLength、minimum、maximum、minItems、pattern、
additionalProperties(bool)。不实现的键一律忽略（宽松降级，不误报）。

用法: python json_schema_mini.py <schema.json> <data.json> [data2.json ...]
退出码: 0=全部通过  1=存在校验错误  2=用法/文件错误
