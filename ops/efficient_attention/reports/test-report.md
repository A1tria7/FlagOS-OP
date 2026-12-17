# 测试报告: efficient_attention（2026-12-10, issue #73 收尾）

| 层级 | 结果 |
|---|---|
| kernel | ✅ 六返回值契约 / 三 dtype + causal / 反向 fp64 对拍 / 哨兵 / 边界拒绝（dropout、packed、window、SQ≠SK br）/ scale 生效 |
| op | ✅ 双键三口径拦截（grad/no_grad/inference 各命中）；调度路径记录；注册前原生 `NotImplementedError` 对照保留 |
| framework | ✅ mini self-attention 直接消费六返回值入口（out_rel 4.3e-4，续写 4.2e-4），梯度链路有限 |
| 探针 | ✅ `probes/ascend910_attention_probe.py::a1_registered` fp16/bf16/fp32/causal 全部数值通过（rel≤5e-2） |

命令见 README。原始 JSON: `probes/out/ascend910_attention_probe.json`
（`a1_registered` 项；`native` 项保留适配前 NotImplementedError 基线）。
