# 性能回归对比: ascend910
生成时间: 2026-12-09T12:38:19.596071+00:00

- 阈值: WARN ≥ 20% · FAIL ≥ 30%（仅对 latency_ms 门禁）
- 基线: /root/FlagOS-OP/perf/baselines/ascend910.json（commit `a02c210b5b00`，更新于 2026-12-09T12:30:06）
- 环境: 一致（仅提示，不阻断）

| case | 基线 ms | 本次 ms | Δ | 判定 | 附加指标 |
|---|---|---|---|---|---|
| ops._local_scalar_dense.reference | — | 0.017 | — | NEW |  |
| ops._local_scalar_dense.torch | — | 0.021 | — | NEW |  |
| ops._softmax.native | 19.113 | 19.082 | -0.2% | **OK** | GBps=112.537 |
| ops._softmax.reference | 19.107 | 19.081 | -0.1% | **OK** | GBps=112.544 |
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
| ops.gelu.native | 0.234 | 0.240 | +2.6% | **OK** | GBps=1117.722 |
| ops.gelu.reference | 5.611 | 5.614 | +0.1% | **OK** | GBps=47.812 |
| ops.gelu.torch | 0.239 | 0.241 | +0.6% | **OK** | GBps=1116.125 |
| ops.gelu.triton | 0.841 | 0.842 | +0.2% | **OK** | GBps=318.718 |
| ops.item.reference | — | 0.017 | — | NEW |  |
| ops.item.torch | — | 0.022 | — | NEW |  |
| ops.layer_norm.native | 0.491 | 0.458 | -6.8% | **OK** | GBps=146.447 |
| ops.layer_norm.reference | 0.501 | 0.493 | -1.5% | **OK** | GBps=136.127 |
| ops.layer_norm.torch | 0.491 | 0.458 | -6.7% | **OK** | GBps=146.597 |
| ops.linear.native | 0.430 | 0.428 | -0.5% | **OK** | TFLOPS=321.09 |
| ops.linear.reference | 1.801 | 1.799 | -0.1% | **OK** | TFLOPS=76.378 |
| ops.linear.torch | 0.428 | 0.426 | -0.3% | **OK** | TFLOPS=322.344 |
| ops.matmul.native | 0.426 | 0.427 | +0.3% | **OK** | TFLOPS=321.786 |
| ops.matmul.reference | 1.789 | 1.794 | +0.2% | **OK** | TFLOPS=76.618 |
| ops.native_layer_norm.native | 0.490 | 0.460 | -6.0% | **OK** | GBps=145.793 |
| ops.native_layer_norm.reference | 0.492 | 0.493 | +0.3% | **OK** | GBps=136.034 |
| ops.native_layer_norm.torch | 0.486 | 0.466 | -4.1% | **OK** | GBps=144.04 |
| ops.result_type.reference | — | 0.001 | — | NEW |  |
| ops.result_type.torch | — | 0.001 | — | NEW |  |
| ops.sdpa_math.reference | 0.892 | 0.870 | -2.4% | **OK** | TFLOPS=4.936 |
| ops.sdpa_math.torch | 0.569 | 0.585 | +2.7% | **OK** | TFLOPS=7.348 |
| ops.sdpa_math.triton | 0.504 | 0.542 | +7.6% | **OK** | TFLOPS=7.923 |
| ops.softmax.native | 19.071 | 19.100 | +0.2% | **OK** | GBps=112.431 |
| ops.softmax.reference | 6.144 | 6.145 | +0.0% | **OK** | GBps=349.47 |
| ops.spmm.index_add | 0.464 | 0.455 | -2.0% | **OK** | GFLOPS=1.476 |
| ops.spmm.reference | 1.633 | 1.332 | -18.4% | **OK** | GFLOPS=0.504 |
| ops.type_as.reference | — | 0.317 | — | NEW |  |
| ops.type_as.torch | — | 0.317 | — | NEW |  |

## 结论: OK
FAIL 0 · WARN 0 · NEW 28 · 共 52 条