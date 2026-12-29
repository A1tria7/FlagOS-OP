# 性能分册: copy_

## 1. 口径

8192×8192 fp32 同形原地拷贝；warmup 20 + iters 100 + `torch.mlu.synchronize`。
用例登记 `common/perf_registry.py`（`ops.copy_`）。

```bash
python3 script/bench_perf.py --device mlu --impl triton
python3 scripts/perf_run.py --device cambricon --pattern ops.copy_
```

## 2. 结果（MLU590-M9）

| 实现 | 延迟 | 有效带宽 | 相对自研 |
|---|---|---|---|
| 自研 Triton | 0.242 ms | 2215 GB/s | 1.00x |
| torch 级 | 0.237 ms | 2261 GB/s | 1.02x |
| reference（原生） | **0.237 ms** | 2261 GB/s | 1.02x |

- 内存带宽受限，自研与原生持平（差 ~2%）。
- 2D 转置型（如 dst 连续、src 转置）走 `_copy_2d_swiz` 分块，避免逐元素
  gather（与 contiguous 的优化同源）。

## 3. 基线

入库基线 `ops.copy_.triton` 写入
[perf/baselines/cambricon.json](../../../perf/baselines/cambricon.json)。

## P800（p800-kunlunxin）复验（2026-10-26）

环境：torch 2.9.0+cu129 / torch_xmlir 1.0.0.1 / Triton 3.6.0 / FlagGems 4.2.1rc0；benchmark 使用空闲物理 P800（逻辑 `cuda:1`），run C 建基线、run D 复核，所有用例偏差 ≤5.9%（0.005 ms 级分配/元数据用例绝对差 <2 µs）。口径与 MLU 相同（warmup 20 + iters 100 + 设备同步）。

| 实现 | 延迟 (ms) |
|---|---:|
| reference | 0.245 |
| torch | 0.365 |
| triton | 0.482 |

自研 Triton 0.482 ms / 原生 0.245 ms（约 0.51x）；bf16 写出兜底路径功能正确，性能瓶颈同 clone。

基线已写入 `perf/baselines/p800-kunlunxin.json`；`python3 scripts/perf_compare.py --device p800-kunlunxin` → **OK**（FAIL 0 / WARN 0 / NEW 0）。

## Ascend 910C（ascend910）验证（2026-12-24）

环境：`Ascend 910_9382`（64 GB HBM，CANN 9.0.0）· Python 3.11.15 · `torch 2.10.0+cpu` · `torch_npu 2.10.0` · FlagTree `triton 3.5.1`；测试独占空闲物理 NPU，口径与 MLU / P800 一致（`8192×8192 float32` 同形原地拷贝，读写总量 `536.87 MB`，`warmup=20, iters=100` + `torch.npu.synchronize()`）。

```bash
python3 ops/copy_/script/bench_perf.py --device npu:0 --impl triton
python3 scripts/perf_run.py --device ascend910 --pattern "ops.copy_." --update-baseline
python3 scripts/perf_run.py --device ascend910 --pattern "ops.copy_."
python3 scripts/perf_compare.py --device ascend910
```

### 1. 主门禁基准（8192×8192 fp32，`perf_run` 独立子进程）

| 用例 | 基线延迟 (ms) | 复测延迟 (ms) | Δ | 有效带宽 (GB/s) | 相对原生 |
|---|---:|---:|---:|---:|---:|
| `ops.copy_.reference`（原生 `aclnnInplaceCopy`） | 0.424 | 0.424 | -0.1% | 1266.0 | 1.00x |
| `ops.copy_.torch` | 0.424 | 0.424 | +0.0% | 1265.0 | 1.00x |
| `ops.copy_.triton`（FlagAKA 晋升核） | 0.494 | 0.491 | -0.7% | **1093.7** | **0.86x** |

### 2. 与 `torch_npu` C++ 原生 `PrivateUse1`（`NPUNativeFunctions::copy_`）及上游 FlagGems 全路径对比

在昇腾 910C（`torch_npu 2.10.0` + `CANN 9.0.0`）上，当 `aten::copy_` 未被 FlagGems / FlagOS-OP A1 拦截（或回退原生）时，`torch._C._dispatch_dump_table("aten::copy_")` 证实其命中 `PrivateUse1` 分发键上的 C++ 原生入口 `NPUNativeFunctions::copy_`（`../torch_npu/csrc/aten/RegisterNPU.cpp:33542`）：
- **同卡同 dtype 连续 D2D**：走 `copy_d2d_by_memcpy` → CANN Runtime 硬件异步 DMA（`aclrtMemcpyAsync` / SDMA）；
- **同卡跨 dtype Cast / 广播 / 2D 转置 / 跨步切片**：走 `copy_d2d_dtype` → CANN 算子库 `aclnnInplaceCopy`；
- **跨设备 H2D / D2H**：走 `copy_h2d_baseformat` / `copy_d2h_baseformat` → `aclrtMemcpyAsync`。

#### 2.1 真实 HBM3 带宽区间（工作集 `> 192 MB`，穿透 910C 双 Die `192 MB` L2 Cache）

| `NPUNativeFunctions::copy_` 子路径 | 用例（读写总量） | `NPUNative` 延迟 / 带宽 | 自研 Triton / 带宽 | 自研 / `NPUNative` | 上游 FlagGems `copy_` | 自研 vs FlagGems |
|---|---|---:|---:|---:|---:|---:|
| 连续同形 (`aclrtMemcpyAsync`) | `8192×8192 fp16` (`268.4 MB`) | `0.2162 ms` / `1241.4 GB/s` | `0.2552 ms` / `1051.9 GB/s` | **0.85x** | `0.710 ms` | **2.78x** |
| 连续同形 (`aclrtMemcpyAsync`) | `8192×8192 bf16` (`268.4 MB`) | `0.2152 ms` / `1247.6 GB/s` | `0.2506 ms` / `1071.4 GB/s` | **0.86x** | `1.087 ms` | **4.34x** |
| 连续同形 (`aclrtMemcpyAsync`，主门禁) | `8192×8192 fp32` (`536.9 MB`) | `0.4246 ms` / `1264.3 GB/s` | `0.4902 ms` / `1095.2 GB/s` | **0.87x** | `0.830 ms` | **1.69x** |
| 连续同形 (`aclrtMemcpyAsync`) | `16384×8192 fp32` (`1073.7 MB`) | `0.8466 ms` / `1268.2 GB/s` | `0.9056 ms` / `1185.7 GB/s` | **0.93x** | `1.515 ms` | **1.67x** |
| 跨类型 Cast (`aclnnInplaceCopy`) | `8192×8192 fp16 -> fp32` (`402.7 MB`) | `0.3248 ms` / `1239.7 GB/s` | `0.5275 ms` / `763.3 GB/s` | **0.62x** | `0.606 ms` | **1.15x** |
| 跨类型 Cast (`aclnnInplaceCopy`) | `8192×8192 fp32 -> bf16` (`402.7 MB`) | `0.3359 ms` / `1198.7 GB/s` | `0.5941 ms` / `677.8 GB/s` | **0.57x** | `0.789 ms` | **1.33x** |
| 2D 转置 (`aclnnInplaceCopy`) | `8192×8192 <- .t() fp16` (`268.4 MB`) | `0.4316 ms` / `622.0 GB/s` | `0.6437 ms` / `417.0 GB/s` | **0.67x** | `6.216 ms` | **9.66x** |
| 2D 转置 (`aclnnInplaceCopy`) | `8192×8192 <- .t() fp32` (`536.9 MB`) | `0.6196 ms` / `866.5 GB/s` | `1.7757 ms` / `302.3 GB/s` | **0.35x** | `6.707 ms` | **3.78x** |
| 3D 广播 (`aclnnInplaceCopy`) | `128×1024×1024 <- 1024×1 fp32` (`536.9 MB` W) | `0.3669 ms` / `1463.5 GB/s` | `0.7414 ms` / `724.2 GB/s` | **0.49x** | `1.032 ms` | **1.39x** |
| 3D 广播 (`aclnnInplaceCopy`) | `256×1024×1024 <- 1024×1 fp16` (`536.9 MB` W) | `0.3666 ms` / `1464.6 GB/s` | `1.3562 ms` / `395.9 GB/s` | **0.27x** | `1.808 ms` | **1.33x** |

#### 2.2 中/小张量（`< 192 MB` L2 驻留 · Host 下发开销敏感区间）与跨设备 H2D/D2H

| `NPUNativeFunctions::copy_` 子路径 | 用例 | `NPUNative` (ms) | 自研 Triton (ms) | 自研 / `NPUNative` | 上游 FlagGems (ms) | 自研 vs FlagGems |
|---|---|---:|---:|---:|---:|---:|
| 连续小张量 (`aclrtMemcpyAsync`) | `64×1024 fp16` (`128 KB`) | `0.0154` | `0.0760` | `0.20x` | `0.1309` | **1.72x** |
| 连续非对齐尾块 (`aclrtMemcpyAsync`) | `127×4099 fp32` (`2.08 MB`) | `0.0067` | `0.0754` | `0.09x` | `0.1335` | **1.77x** |
| 连续中大张量（L2 命中） | `4096×4096 fp16` (`32 MB`) | `0.0171` | `0.0887` | `0.19x` | `0.2288` | **2.58x** |
| 连续中大张量（L2 命中） | `4096×4096 fp32` (`64 MB`) | `0.0274` | `0.0928` | `0.30x` | `0.2284` | **2.46x** |
| 跨类型 Cast（L2 命中） | `4096×4096 fp16 -> fp32` | `0.0198` | `0.1569` | `0.13x` | `0.2277` | **1.45x** |
| 2D 转置（L2 命中） | `4096×4096 <- .t() fp16` | `0.0496` | `0.1625` | **0.31x** | `1.5568` | **9.58x** |
| 2D 转置（L2 命中） | `4096×4096 <- .t() fp32` | `0.0911` | `0.1675` | **0.54x** | `1.6143` | **9.64x** |
| 3D 广播（L2 命中） | `64×128×256 <- 128×1 fp32` | `0.0165` | `0.1787` | `0.09x` | `0.1737` | `0.97x` |
| 跨步切片 (`aclnnInplaceCopy`) | `dst(4096²)[::2,1::2] fp32` | `8.3580` | `13.4432` | **0.62x** | `4.5103` | `0.34x` |
| 跨设备 H2D (`copy_h2d`) | `4096×4096 cpu -> npu fp32` (`64 MB`) | `1.1878` (`56.5 GB/s`) | `1.2557` (`53.4 GB/s`) | **0.95x** | 不支持（重入递归） | — |
| 跨设备 D2H (`copy_d2h`) | `4096×4096 npu -> cpu fp32` (`64 MB`) | `1.6673` (`40.2 GB/s`) | `1.7146` (`39.1 GB/s`) | **0.97x** | 不支持（重入递归） | — |

#### 2.3 性能特征归因与 A1 分发开销

- **C++ `NPUNativeFunctions::copy_` vs Python+Triton 的性能边界**：
  1. `NPUNativeFunctions::copy_` 位于 C++ `PrivateUse1` 层（Host 下发仅 `~7–15 µs`），同 dtype 连续拷贝直接驱动硬件异步 DMA（`aclrtMemcpyAsync`），在 `< 192 MB` L2 Cache 驻留热循环下直接跑满片上 L2 带宽；而 Triton 路径含固定 Python 包装 + `NPULauncher` → `OpCommand` 启动开销（约 `65–75 µs`，`64×1024 fp16` `76.0 µs` 与 `4096² fp32` `92.8 µs` 仅差 `16.8 µs`），故中小张量受限于 Host 启动固定成本。
  2. 当工作集穿透 `192 MB` L2 Cache 进入真实 HBM3 带宽区间（`8192²` ~ `16384×8192`），启动开销被摊薄，自研连续核有效带宽达 **`1052–1186 GB/s`**（达 `NPUNativeFunctions::copy_` 的 **`85%–93%`**），`fp16` 2D 转置与 Cast 达 **`57%–67%`**，跨设备 PyACL `H2D`/`D2H` 达 **`95%–97%`**。
  3. **对比同为 Python+Triton 路线的上游 FlagGems `copy_`**：FlagAKA 多分支晋升核在连续 HBM 搬运上快 **`1.66x–4.34x`**，在 2D 转置上快 **`3.78x–9.66x`**，在跨 dtype Cast / 大广播上快 **`1.15x–1.45x`**（相较 FlagAKA 初版 `t0000` 1D 扁平核，2D 转置与 3D 广播分别提速 `34.4x` 与 `17.6x`）。
- **A1 分发开销**：注册 `aten::copy_`（`PrivateUse1`）后，`64×1024 fp16` A1 分发额外开销 `+5.3~8.9 µs`；`8192×8192 fp32` 额外开销仅 `+9.9~14.2 µs`（约 `2%`）。

基线已写入 [perf/baselines/ascend910.json](../../../perf/baselines/ascend910.json)；`python3 scripts/perf_compare.py --device ascend910` → **OK**（FAIL 0 / WARN 0 / NEW 0）。
