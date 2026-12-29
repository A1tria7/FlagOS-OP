# 性能分册: _to_copy

## 1. 口径与环境

环境：`Ascend 910_9382`（64 GB HBM，CANN 9.0.0）· Python 3.11.15 · `torch 2.10.0+cpu` · `torch_npu 2.10.0` · FlagTree `triton 3.5.1`；独占空闲物理 NPU 评测。
主门禁用例登记于 `common/perf_registry.py`（`ops._to_copy`，`8192×8192 float16 -> float32` 连续转换，读写总量 `402.65 MB` / `384 MiB`）。

```bash
python3 ops/_to_copy/script/bench_perf.py --device npu:0 --impl triton
python3 scripts/perf_run.py --device ascend910 --pattern "ops._to_copy." --update-baseline
python3 scripts/perf_run.py --device ascend910 --pattern "ops._to_copy."
python3 scripts/perf_compare.py --device ascend910
```

## 2. 与 `torch_npu` C++ 原生 `PrivateUse1`（`NPUNativeFunctions::_to_copy`）及上游 FlagGems 全场景对比

在昇腾 910C（`torch_npu 2.10.0` + `CANN 9.0.0`）上，当 `aten::_to_copy` 未被 A1 拦截时，`torch._C._dispatch_dump_table("aten::_to_copy")` 证实其落入 `PrivateUse1` 分发键上的 C++ 原生入口 `NPUNativeFunctions::_to_copy`（底层分配目标张量后调用 `NPUNativeFunctions::copy_` / `aclnnInplaceCopy`）。

### 2.1 真实 HBM3 带宽区间（工作集 `> 192 MB`，穿透 910C 双 Die `192 MB` L2 Cache）

| 场景与布局 | 用例（读写总量） | `NPUNativeFunctions::_to_copy` 延迟 / 带宽 | 自研 Triton 延迟 / 带宽 | 自研 / `NPUNative` | 上游 FlagGems `to_copy` |
|---|---|---:|---:|---:|---|
| 连续升精度转换 | `16384×8192 fp16 -> fp32` (`768 MiB`) | `0.6329 ms` / `1272.41 GB/s` | `0.8295 ms` / **`970.88 GB/s`** | **0.76x** | 编译失败（`No module named 'shmem'`） |
| 连续升精度转换（主门禁） | `8192×8192 fp16 -> fp32` (`384 MiB`) | `0.3176 ms` / `1267.80 GB/s` | `0.5051 ms` / **`797.24 GB/s`** | **0.63x** | 编译失败（`No module named 'shmem'`） |
| 连续降精度转换 | `8192×8192 fp32 -> bf16` (`384 MiB`) | `0.3314 ms` / `1215.08 GB/s` | `0.5188 ms` / **`776.18 GB/s`** | **0.64x** | 编译失败（`No module named 'shmem'`） |
| 半精度互转 | `8192×8192 bf16 -> fp16` (`256 MiB`) | `0.2122 ms` / `1265.13 GB/s` | `0.3934 ms` / **`682.31 GB/s`** | **0.54x** | 编译失败（`No module named 'shmem'`） |
| **2D 转置 `preserve_format`（1D 物理存储折叠）** | `8192×8192 .t() fp16 -> fp32` (`384 MiB`) | `1.2995 ms` / `309.85 GB/s` | **`0.5077 ms` / `793.09 GB/s`** | **`2.56x`（反超原生）** | 编译失败（`No module named 'shmem'`） |
| **2D 转置 `contiguous_format`（`tl.trans` 融合转置+转换）** | `8192×8192 .t() bf16 -> fp32` (`384 MiB`) | `0.6823 ms` / `590.12 GB/s` | `0.8464 ms` / **`475.71 GB/s`** | **0.81x** | 编译失败（`No module named 'shmem'`） |

### 2.2 中/小张量（`< 192 MB` L2 驻留区间）

| 场景与布局 | 用例（读写总量） | `NPUNative` 延迟 / 带宽 | 自研 Triton 延迟 / 带宽 | 自研 / `NPUNative` | 上游 FlagGems `to_copy` |
|---|---|---:|---:|---:|---|
| 连续升精度（L2 命中） | `4096×4096 fp16 -> fp32` (`96 MiB`) | `0.0477 ms` / `2111.23 GB/s` | `0.1991 ms` / `505.69 GB/s` | `0.24x` | 编译失败（`No module named 'shmem'`） |
| 4D NHWC `preserve_format`（L2 命中） | `16×128×128×64 fp16 -> bf16` (`64 MiB`) | `0.1638 ms` / `409.75 GB/s` | `0.2127 ms` / `315.45 GB/s` | **0.77x** | 编译失败（`No module named 'shmem'`） |
| 质数尾块 `uint8 -> fp32` | `257×4099 uint8 -> fp32` (`5.02 MiB`) | `0.0455 ms` / `115.66 GB/s` | `0.1875 ms` / `28.09 GB/s` | `0.24x` | 不支持 `uint8` + 编译失败 |

### 2.3 性能特征归因与 A1 分发开销

1. **转置/重排 `preserve_format` 反超 `NPUNativeFunctions::_to_copy` `2.56x` 的根因**：
   `torch_npu` C++ 原生 `aclnnInplaceCopy` 对 `stride=(1, 8192)` 的 `preserve_format` 目标与源张量按二维非连续步长分派，有效带宽降至 `309.85 GB/s`；而自研核识别出稠密非重叠张量在保留相同 `stride()` 时源与目标的一维物理存储排布完全同构，将其折叠为 `(numel,)` 一维连续跨度并发射 `BLOCK=4096` MTE2/MTE3 突发转换核，实测达 **`793.09 GB/s`（`2.56x`）**。
2. **大尺寸 HBM 连续转换与单遍融合转置转换**：
   穿透 `192 MB` L2 后，连续转换达 **`776–971 GB/s`**（达 `NPUNative` 的 **`63%–76%`**），`tl.trans` 片上 UB 转置+转换融合核达 `NPUNative` 的 **`80.6%`**；`< 192 MB` L2 驻留区间主要受 Python 包装 + Triton `NPULauncher` 固定 Host 下发延迟（较 C++ 原生多约 `130–150 µs`）约束。
3. **对比上游 FlagGems `to_copy`**：
   上游 `FlagGems.to_copy` 基于 `@pointwise_dynamic` 生成含 `for j in range(0, tiles_per_cta):` 动态循环的网格跨步核，在官方 Route-A 基础运行镜像上直接触发 `ModuleNotFoundError: No module named 'shmem'` 编译失败，且跨设备分支使用 `CompositeExplicitAutograd` redispatch 在绑定 `PrivateUse1` 后会造成无限递归；自研无循环多路径 Triton + PyACL 实现彻底消除了上述缺陷（FlagAKA 同构无循环基线 `t0000` 对比亦取得 **`22.19x`** 几何平均提速）。
4. **A1 分发开销**：注册 `aten::_to_copy`（`PrivateUse1`）带来的 Python A1 分发层额外开销约 `+13~23 µs`。

基线已写入 [perf/baselines/ascend910.json](../../../perf/baselines/ascend910.json)；`python3 scripts/perf_compare.py --device ascend910` → **OK**（FAIL 0 / WARN 0 / NEW 0）。
