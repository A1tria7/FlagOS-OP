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

### P800 小规模训练步（2026-12-01 复测）

固定图、权重和种子，在三个独立进程中分别训练 20 步。图含 16384 个节点，特征宽度 64，密度 0.004。峰值显存从构图完成、释放临时张量并同步后开始统计。

| 运行方式 | 平均步时 | 峰值显存 | 原始记录 |
|---|---:|---:|---|
| 基线（显式 index_add） | 134.3 ms | 827.7 MiB | [基线 JSON](gowalla_p800_base.json) |
| A1 注入，分 2 块 | 137.9 ms | 812.7 MiB | [分块 JSON](gowalla_p800_inj_chunked.json) |
| A1 注入，不分块 | 137.6 ms | 831.6 MiB | [不分块 JSON](gowalla_p800_inj_full.json) |

三组 loss 轨迹逐值一致，两组注入各命中 40 次。两组注入相比，分块少用 18.9 MiB 峰值显存，平均每步多用 0.3 ms。[测试报告](test-report.md)


## Ascend 910（2026-12-08, issue #74）

- 短采样（warmup 20 + iters ≤100 + `torch.npu.synchronize`），
  **2026-12-08 修订轮（searchsorted 优化后）**:
  `(8192,64,64,d=0.01)` **0.460ms / 1.45 GFLOPS**;
  `(16384,64,512,d=0.005)` **0.516ms / 10.26 GFLOPS**;
  `(4096,128,64,d=0.02)` **0.267ms / 5.01 GFLOPS**。
  旧轮（优化前）1.13/4.76/2.05ms 保留于 git 历史；当前分册与
  `perf_spmm_ascend910.json` 一致（同一轮原始数据）。
- 原生对照: 三项均 `NotImplementedError (SparseCsrnpu addmm.out)`（归档）。
- 训练步（16384×64, 10 步，修订 SHA `86f67b4`）: baseline（历史
  index_add 回退, repeat_interleave）693.1ms / injected（searchsorted +
  index_add, need_dense 裁剪）75.2ms；分块峰值 646.5MB，不分块
  2756.0MB（步时 75.4ms）。原始数据:
  `gowalla_ascend_closure_20261208.json` / `..._full.json`（完整命令/
  分块环境/源码 SHA 已入 meta）。
