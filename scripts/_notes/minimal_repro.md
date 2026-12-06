# minimal_repro - module notes (verbatim from scripts/minimal_repro.py module docstring)

minimal_repro —— kernel 崩了/算错了，用递减实验定位到根因。

## 为什么需要它（D24 的 90 分钟）

2026-11-25 FlashMLA 崩了，我花了 90 分钟才想到「做一个 5 行最小 kernel 试试」。
那次递减实验的走向：

```
① 完整 kernel                    -> 崩
② 35 行 __shfl_down 归约         -> 崩
③ 空 kernel，64 线程             -> 崩
④ 空 kernel，32/128/256 线程     -> 全崩
⑤ 换成别的算子预编译的 .so       -> 崩   ← 到这里会误判成「平台坏了」
⑥ 换设备绑定方式                 -> **好了**
```

**关键在第 ⑦ 层：递减只减了「被测对象」，没减「怎么调用它」。**
第 ⑤ 层之后我已经证明了「不是我的代码」，但没证明「不是我的用法」。
又花了 40 分钟。

## 这个工具做什么

它不「自动找出根因」——那不可能。它做两件事：

1. **强制你按固定顺序做递减实验**，每一层只改一个变量。
   顺序是按「最可能翻转」排的：先减计算，再减尺寸，再换实现，
   **最后换调用方式**（那是最容易被忘掉的一层）。

2. **记录每一层的结果**，并**在最后两层特意提示**：
   「你已经证明了不是被测对象的问题 —— 现在该怀疑调用方式了。」
   这句话是 D24 的教训变成的机器判据。

## 用法

    # 层的定义写在 JSON 里，工具负责跑、记录、并在该提醒时提醒
    python3 -I scripts/minimal_repro.py --plan plan.json
    python3 -I scripts/minimal_repro.py --init > plan.json   # 生成模板
    python3 -I scripts/minimal_repro.py --selftest

plan.json 结构：
    {
      "what": "FlashMLA H=64 崩",
      "layers": [
        {"id": "L1", "desc": "完整 kernel", "cmd": "python3 probe.py", "expect": "crash"},
        ...
      ]
    }

每层跑完记 ok / crash / timeout。**工具会在「所有层都崩」时
明确提示去查调用方式** —— 这是它存在的唯一理由。
