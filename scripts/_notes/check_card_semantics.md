# check_card_semantics - module notes (verbatim from scripts/check_card_semantics.py module docstring)

卡片与源文件语义一致性检查（D8 的机器判据）。

## 这条债是什么

`mhc-fused.yaml` 的 `math` 写「conv1d + hadamard + norm 的融合链」，
但它的 `variants[0].source_ref.path` 指向的 `mhc_fused.hip` 头注释写的是
「Post + next-layer-projection fusion: the step-3 experiments.」——
两个完全不同的算子。D5（`mlp-gelu-geglu`）是同一类错。

## 判据怎么定，为什么这样定

**不能**用「卡上的词必须出现在源文件里」这种朴素判据 —— 中文 `math` 与
英文注释不会有共同词。也不能让模型判断（那等于没判据）。

实际可机检的只有一件事：**卡的 `math` 声称的算子族，必须能在源文件的
标识符（kernel 名 / extern "C" 符号 / 宏名）里找到对应**。

所以判据是：从 `math` 抽出**算子族关键词**（conv1d / hadamard / norm /
sinkhorn / post / projection / rmsnorm / softmax ...），再去源文件里找
同名 token。**一个都找不到 → 可疑**，报出来人工裁决。

这不是「一定会抓对」的判据，是「一定会报出来」的判据。
误报可接受（人看一眼就知道），**漏报不可接受**（那正是 D8 的成因）。
