# 精度分册: efficient_attention（2026-12-10, issue #73 收尾）

判卷: CPU fp64 参考（attention GEMM/乘加放大档 rel 5e-2；LSE 自然对数）。

| 项 | fp16 | bf16 | fp32 |
|---|---|---|---|
| output rel（无 mask/causal） | 3.3e-4 / 3.2e-4 | 3.2e-3 | 3.7e-7 |
| LSE rel（自然对数） | ~1.1e-7 | ~1.2e-7 | ~1.1e-7 |
| 反向 dq/dk/dv（vs fp64） | ≤1e-2 档 | — | ≤1e-5 档 |

哨兵: 同输入确定性 + 输入敏感 ✅；scale 参数生效 ✅。
