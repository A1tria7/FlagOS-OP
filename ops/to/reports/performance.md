# 性能分册: to

## 1. 口径与环境

环境：`Ascend 910_9382`（64 GB HBM，CANN 9.0.0）· Python 3.11.15 · `torch 2.10.0+cpu` · `torch_npu 2.10.0` · FlagTree `triton 3.5.1`；独占空闲物理 NPU 评测。
主门禁用例登记于 `common/perf_registry.py`（`ops.to`，`8192×8192 float16 -> float32` 连续转换，读写总量 `384 MiB`）。

```bash
python3 ops/to/script/bench_perf.py --device npu:0 --impl triton
python3 scripts/perf_run.py --device ascend910 --pattern "ops.to." --update-baseline
python3 scripts/perf_run.py --device ascend910 --pattern "ops.to."
python3 scripts/perf_compare.py --device ascend910
```

## 2. 与 `torch_npu` 原生 `Tensor.to`（`NPUNativeFunctions::_to_copy`）及上游 FlagGems 对比

在昇腾 910C（`torch_npu 2.10.0` + `CANN 9.0.0`）上，原生 `Tensor.to` 在 `copy=False` 且属性匹配时于 C++ `CompositeImplicitAutograd` 层直接返回 `self`，需要拷贝/转换时落入 `PrivateUse1` 上的 `NPUNativeFunctions::_to_copy`。

| 场景与重载 | 用例（读写总量） | `NPUNative` (`Tensor.to`) 延迟 / 带宽 | 自研 Triton 延迟 / 带宽 | 自研 / `NPUNative` | 上游 FlagGems `to_copy` |
|---|---|---:|---:|---:|---|
| 零拷贝别名快路径 (`copy=False`) | `4096×4096 fp16 -> fp16` (`0 B` DMA) | `0.0145 ms` (`14.48 µs`) | **`0.0143 ms` (`14.29 µs`)** | **1.01x（持平）** | 无公开 `to` 别名入口 |
| 连续升精度 (`to.dtype`，HBM) | `16384×8192 fp16 -> fp32` (`768 MiB`) | `0.6315 ms` / `1275.19 GB/s` | `0.8356 ms` / **`963.75 GB/s`** | **0.76x** | 编译失败（`No module named 'shmem'`） |
| 连续升精度（主门禁，HBM） | `8192×8192 fp16 -> fp32` (`384 MiB`) | `0.3182 ms` / `1265.41 GB/s` | `0.5054 ms` / **`796.67 GB/s`** | **0.63x** | 编译失败（`No module named 'shmem'`） |
| 连续降精度 (`to.dtype`，HBM) | `8192×8192 fp32 -> bf16` (`384 MiB`) | `0.3311 ms` / `1215.96 GB/s` | `0.5063 ms` / **`795.35 GB/s`** | **0.65x** | 编译失败（`No module named 'shmem'`） |
| **2D 转置 `preserve_format`（HBM）** | `8192×8192 .t() fp16 -> fp32` (`384 MiB`) | `1.3111 ms` / `307.10 GB/s` | **`0.4975 ms` / `809.32 GB/s`** | **`2.64x`（反超原生）** | 编译失败（`No module named 'shmem'`） |
| **2D 转置 `contiguous_format`（HBM）** | `8192×8192 .t() bf16 -> fp32` (`384 MiB`) | `0.7064 ms` / `569.98 GB/s` | `0.8477 ms` / **`474.97 GB/s`** | **0.83x** | 编译失败（`No module named 'shmem'`） |
| 连续升精度（L2 命中） | `4096×4096 fp16 -> fp32` (`96 MiB`) | `0.0425 ms` / `2368.55 GB/s` | `0.2121 ms` / `474.51 GB/s` | `0.20x` | 编译失败（`No module named 'shmem'`） |

### 性能归因与 A1 分发开销

- **零拷贝别名与转置 `preserve_format` 优势**：`copy=False` 同属性快路径与 C++ 原生延迟一致（`~14 µs`）；转置/重排张量在 `preserve_format` 下通过 1D 物理存储跨度折叠直接跑出 **`809.32 GB/s`**，较 `NPUNative` 反超 **`2.64x`**。
- **大尺寸 HBM 带宽效率**：连续转换达 **`795–964 GB/s`**（原生的 **`63%–76%`**），单遍 `tl.trans` 融合转置+转换达原生的 **`83.3%`**；L2 驻留中小尺寸受 Python+Triton 固定启动开销约束。
- **A1 分发开销**：双键注册 `aten::to.*`（`AutogradPrivateUse1 + PrivateUse1`）单次拦截无重复分发，Python A1 分发额外开销约 `+13~23 µs`。

基线已写入 [perf/baselines/ascend910.json](../../../perf/baselines/ascend910.json)；`python3 scripts/perf_compare.py --device ascend910` → **OK**（FAIL 0 / WARN 0 / NEW 0）。
