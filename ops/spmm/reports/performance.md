# 性能分册: spmm（2026-11-25/26, 真机 卡 6）

## 测量口径

warmup 20 + iters ≤100（known-issues #10 分配器陷阱: 不用长循环）·
计时区段前后 synchronize · 多用例独立口径 · 数字可由
`script/bench_perf.py` 复现（JSON: reports/perf_*.json）。

## 结果（原始 JSON 为准）

```
{"M": 8192, "K": 64, "N": 64, "nnz": 5349, "index_add_ms": 0.1195, "index_add_GFLOPS": 5.73, "native_ms": 0.014, "native_GFLOPS": 49.03, "reference_fp64_ms": 0.1261, "reference_fp64_GFLOPS": 5.43}
{"M": 16384, "K": 64, "N": 512, "nnz": 5122, "index_add_ms": 0.1189, "index_add_GFLOPS": 44.13, "native_ms": 0.0538, "native_GFLOPS": 97.43, "reference_fp64_ms": 0.2299, "reference_fp64_GFLOPS": 22.81}
{"M": 4096, "K": 128, "N": 64, "nnz": 10537, "index_add_ms": 0.1178, "index_add_GFLOPS": 11.45, "native_ms": 0.0141, "native_GFLOPS": 95.53, "reference_fp64_ms": 0.1264, "reference_fp64_GFLOPS": 10.67}
```

## 判读

原生 fp32 暖进程可用时更快, 但冷启动失败/fp16 缺口/C++ abort（probes/thead_dense_p0_report.md §三）使其不可作生产路径; index_add 组合为稳定基线。

## p800-kunlunxin-gems5（2026-11-30, 真机物理 XPU2, 暖态）

`script/bench_perf.py --profile p800-kunlunxin`（原始 JSON:
[perf_spmm_p800-kunlunxin.json](perf_spmm_p800-kunlunxin.json)）:

- native `torch.sparse.mm`: **全 dtype 失败**（cusparseCreate 初始化错误;
  与前置取证一致, 见 PLATFORM.md §2）
- index_add 组合: 8192×64×0.01×64 等 CASES 全部可用（如 M=16384,K=64,N=512,
  nnz 5135: 0.47 ms / 11.3 GFLOPS; M=4096,K=128,N=64: 0.53 ms）

三方对照（暖态, 前置探针 `sparse_upstream_triton` 项, 原始 JSON 在
probes/out/, PR for issue #65 分支）:

| shape | 上游 Triton（519ea4f3） | index_add 组合 | 稠密 mm |
|---|---|---|---|
| 4096², nnz 336321, N=64, fp32 | 32.5 ms（峰值 1 MiB） | 10.7 ms（168 MiB） | 6.8 ms（65 MiB） |
| 65536², nnz 2147575, N=64, fp32 | 编译期 OSError | 67.1 ms（1.08 GiB） | 1894 ms（16 GiB） |

Gowalla 形态训练步 replica（16384 节点 × 64 维, 20 步）: baseline
（index_add 显式）与 injected（A1 注册）步时 54.6 / 56.4 ms, 峰值显存相同,
loss 轨迹逐值一致（JSON: gowalla_replica_*.json）。
