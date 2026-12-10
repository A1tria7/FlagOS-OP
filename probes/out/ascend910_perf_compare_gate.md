# 性能回归对比: ascend910
生成时间: 2026-12-09T13:40:16.269999+00:00

- 阈值: WARN ≥ 20% · FAIL ≥ 30%（仅对 latency_ms 门禁）
- 基线: /root/FlagOS-OP/perf/baselines/ascend910.json（commit `f0fcee5c2d3b`，更新于 2026-12-09T13:33:03）
- 环境: 一致（仅提示，不阻断）

| case | 基线 ms | 本次 ms | Δ | 判定 | 附加指标 |
|---|---|---|---|---|---|
| ops._local_scalar_dense.reference | — | 0.017 | — | NEW |  |
| ops._local_scalar_dense.torch | — | 0.021 | — | NEW |  |
| ops._softmax.native | 19.079 | 19.066 | -0.1% | **OK** | GBps=112.634 |
| ops._softmax.reference | 19.074 | 19.072 | -0.0% | **OK** | GBps=112.596 |
| ops.clone.reference | — | 0.426 | — | NEW |  |
| ops.clone.torch | — | 0.425 | — | NEW |  |
| ops.contiguous.reference | — | 0.612 | — | NEW |  |
| ops.contiguous.torch | — | 0.613 | — | NEW |  |
| ops.copy_.reference | — | 0.424 | — | NEW |  |
| ops.copy_.torch | — | 0.425 | — | NEW |  |
| ops.detach.reference | — | 0.002 | — | NEW |  |
| ops.detach.torch | — | 0.004 | — | NEW |  |
| ops.detach_.reference | — | 0.001 | — | NEW |  |
| ops.detach_.torch | — | 0.001 | — | NEW |  |
| ops.dropout.reference | — | 0.538 | — | NEW |  |
| ops.dropout.torch | — | 0.539 | — | NEW |  |
| ops.embedding.ascend910.forward | — | 0.106 | — | NEW | GBps=80.329 |
| ops.embedding.native.forward | — | 0.069 | — | NEW | GBps=122.981 |
| ops.empty.reference | — | 0.008 | — | NEW |  |
| ops.empty.torch | — | 0.012 | — | NEW |  |
| ops.empty_like.reference | — | 0.006 | — | NEW |  |
| ops.empty_like.torch | — | 0.012 | — | NEW |  |
| ops.empty_strided.reference | — | 0.006 | — | NEW |  |
| ops.empty_strided.torch | — | 0.011 | — | NEW |  |
| ops.gelu.native | 0.234 | 0.239 | +1.9% | **OK** | GBps=1124.326 |
| ops.gelu.reference | 5.613 | 5.616 | +0.1% | **OK** | GBps=47.798 |
| ops.gelu.torch | 0.234 | 0.239 | +2.4% | **OK** | GBps=1121.332 |
| ops.gelu.triton | 0.839 | 0.840 | +0.1% | **OK** | GBps=319.491 |
| ops.item.reference | — | 0.017 | — | NEW |  |
| ops.item.torch | — | 0.022 | — | NEW |  |
| ops.layer_norm.native | 0.457 | 0.479 | +4.9% | **OK** | GBps=140.046 |
| ops.layer_norm.reference | 0.494 | 0.490 | -0.8% | **OK** | GBps=136.893 |
| ops.layer_norm.torch | 0.469 | 0.473 | +1.0% | **OK** | GBps=141.731 |
| ops.linear.native | 0.427 | 0.427 | -0.1% | **OK** | TFLOPS=322.114 |
| ops.linear.reference | 1.780 | 1.797 | +1.0% | **OK** | TFLOPS=76.477 |
| ops.linear.torch | 0.428 | 0.426 | -0.3% | **OK** | TFLOPS=322.37 |
| ops.matmul.native | 0.426 | 0.426 | +0.0% | **OK** | TFLOPS=322.636 |
| ops.matmul.reference | 1.796 | 1.795 | -0.1% | **OK** | TFLOPS=76.583 |
| ops.native_layer_norm.native | 0.489 | 0.468 | -4.3% | **OK** | GBps=143.487 |
| ops.native_layer_norm.reference | 0.480 | 0.487 | +1.5% | **OK** | GBps=137.85 |
| ops.native_layer_norm.torch | 0.470 | 0.471 | +0.2% | **OK** | GBps=142.413 |
| ops.result_type.reference | — | 0.001 | — | NEW |  |
| ops.result_type.torch | — | 0.001 | — | NEW |  |
| ops.sdpa_math.reference | 0.892 | 0.870 | -2.4% | **OK** | TFLOPS=4.936 |
| ops.sdpa_math.torch | 0.569 | 0.585 | +2.7% | **OK** | TFLOPS=7.348 |
| ops.sdpa_math.triton | 0.504 | 0.542 | +7.6% | **OK** | TFLOPS=7.923 |
| ops.softmax.native | 19.080 | 19.079 | -0.0% | **OK** | GBps=112.557 |
| ops.softmax.reference | 6.144 | 6.151 | +0.1% | **OK** | GBps=349.109 |
| ops.spmm.index_add | 0.464 | 0.462 | -0.4% | **OK** | GFLOPS=1.453 |
| ops.spmm.reference | 1.359 | 1.342 | -1.2% | **OK** | GFLOPS=0.5 |
| ops.type_as.reference | — | 0.317 | — | NEW |  |
| ops.type_as.torch | — | 0.317 | — | NEW |  |

## 结论: OK
FAIL 0 · WARN 0 · NEW 28 · 共 52 条