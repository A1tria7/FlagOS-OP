# 性能回归对比: ascend910
生成时间: 2026-12-10T07:04:37.823033+00:00

- 阈值: WARN ≥ 20% · FAIL ≥ 30%（仅对 latency_ms 门禁）
- 基线: /root/FlagOS-OP/perf/baselines/ascend910.json（commit `78d630b04589`，更新于 2026-12-10T06:31:35）
- 环境: 一致（仅提示，不阻断）

| case | 基线 ms | 本次 ms | Δ | 判定 | 附加指标 |
|---|---|---|---|---|---|
| ops.efficient_attention.a1 | 0.294 | 0.257 | -12.6% | **OK** |  |

**本次未运行的基线用例**（不判失败）: ops._softmax.native, ops._softmax.reference, ops.gelu.native, ops.gelu.reference, ops.gelu.torch, ops.gelu.triton, ops.layer_norm.native, ops.layer_norm.reference, ops.layer_norm.torch, ops.linear.native, ops.linear.reference, ops.linear.torch, ops.matmul.native, ops.matmul.reference, ops.native_layer_norm.native, ops.native_layer_norm.reference, ops.native_layer_norm.torch, ops.sdpa_math.reference, ops.sdpa_math.torch, ops.sdpa_math.triton, ops.softmax.native, ops.softmax.reference, ops.spmm.index_add, ops.spmm.reference

## 结论: OK
FAIL 0 · WARN 0 · NEW 0 · 共 1 条