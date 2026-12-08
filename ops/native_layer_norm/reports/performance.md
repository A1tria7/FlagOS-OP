# 性能分册: native_layer_norm（2026-11-25/26, 真机 卡 6）

## 测量口径

warmup 20 + iters ≤100（known-issues #10 分配器陷阱: 不用长循环）·
计时区段前后 synchronize · 多用例独立口径 · 数字可由
`script/bench_perf.py` 复现（JSON: reports/perf_*.json）。

## 结果（原始 JSON 为准）

```
{"case": "{'tokens': 4096, 'hidden': 4096}", "native_impl_ms": 0.039, "native_impl_GBps": 1721.28, "native_direct_ms": 0.0388, "native_direct_GBps": 1728.83, "reference_ms": 0.5713, "reference_GBps": 117.47}
{"case": "{'tokens': 4096, 'hidden': 4096}", "native_impl_ms": 0.0392, "native_impl_GBps": 1713.4, "native_direct_ms": 0.0388, "native_direct_GBps": 1730.12, "reference_ms": 0.5844, "reference_GBps": 114.83}
{"case": "{'tokens': 4096, 'hidden': 4096}", "native_impl_ms": 0.0756, "native_impl_GBps": 1775.51, "native_direct_ms": 0.0754, "native_direct_GBps": 1780.06, "reference_ms": 0.4388, "reference_GBps": 305.89}
```

## 判读

对照口径详见 reports/perf_*.json; 复现命令见 README。


## Ascend 910（2026-12-08, issue #72）

- 1024×1024 fp16: A1 0.158ms vs 原生 0.025ms（约 6.3x）。
- 口径: warmup 10 + iters 30 + `torch.npu.synchronize`（短采样; 共享卡绝对
  延迟有扰动）。
- 明细: `reports/perf_native_layer_norm_ascend910.json`（rows 含 native/reference 对照）。
- 说明: 归约族/gelu 的 A1 组合路径慢于厂商 fused kernel, 精度达标；
  后续优化方向为厂商 fused 或 FlagGems kernel 替换。
