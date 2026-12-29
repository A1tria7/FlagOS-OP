# tanh 精度分册

## 判据

| dtype | atol | rtol |
|---|---:|---:|
| float16 | 1e-3 | 1e-3 |
| bfloat16 | 8e-3 | 8e-3 |
| float32 | 2e-6 | 2e-5 |

NaN/Inf 检查位置与符号；`±0.0` 额外检查 signbit。反向黄金使用
`dy.float() * (1 - y.float()²)` 后转换到目标 dtype。

## 已完成结果

- 小边界烟测 9/9，前向最大绝对误差 `1.7881e-7`，反向为 0；
- kernel 层 75 个前向、9 个反向用例全部通过，最大绝对误差
  `2.4414e-4`；
- 非连续、整数、bool、空张量和标量语义通过；
- 候选 CPU 黄金设备回读 57/57 PASS，最坏项为 bf16 backward，绝对误差
  `0.015625`，满足相对误差判据；
- native 对照 54/57：三个 dtype 的 special case 均因 `-0.0` signbit
  丢失而失败，数值误差为 0。候选路径保留 signed zero，三项均通过。

当前逐项结果：`accuracy_p800_20261223.json` 和
`accuracy_native_p800_20261223.json`。12 月 19 日的原始复测结果继续保留，
用于历史交叉核验。
