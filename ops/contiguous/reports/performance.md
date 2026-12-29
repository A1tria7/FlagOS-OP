# 性能分册: contiguous

## 1. 口径

非连续输入（8192×8192 fp32 转置）→ 连续输出；warmup 20 + iters 100 +
`torch.mlu.synchronize`。用例登记 `common/perf_registry.py`（`ops.contiguous`）。

```bash
python3 script/bench_perf.py --device mlu --impl triton
python3 scripts/perf_run.py --device cambricon --pattern ops.contiguous
```

## 2. 结果（MLU590-M9）

| 实现 | 延迟 | 有效带宽 | 相对自研 |
|---|---|---|---|
| 自研 Triton（含 2D swiz） | 0.305 ms | 1762 GB/s | 1.00x |
| torch 级 | 0.254 ms | 2112 GB/s | 1.20x |
| reference（原生） | **0.254 ms** | 2116 GB/s | 1.20x |

## 3. 关键优化

初版 rank-2 strided kernel 逐元素 `i%N`/`i//N` + gather，8192² 转置仅
**21 GB/s（24.7ms）**。端口 `copy_r3` 的 `_contig_2d_swiz` 分块 kernel
（src/dst 最内维都连续 → burst 访存）后 **1762 GB/s（0.305ms）**，
提升 **~80x**，与原生差距从 100x 缩到 1.2x。

## 4. 局限

- rank≥3 非连续仍走逐元素路径，未分块。
- channels_last 等 memory_format 走原生回退（无自研覆盖）。

## 5. 基线

入库基线 `ops.contiguous.triton` 写入
[perf/baselines/cambricon.json](../../../perf/baselines/cambricon.json)。

## P800（p800-kunlunxin）复验（2026-10-26）

环境：torch 2.9.0+cu129 / torch_xmlir 1.0.0.1 / Triton 3.6.0 / FlagGems 4.2.1rc0；benchmark 使用空闲物理 P800（逻辑 `cuda:1`），run C 建基线、run D 复核，所有用例偏差 ≤5.9%（0.005 ms 级分配/元数据用例绝对差 <2 µs）。口径与 MLU 相同（warmup 20 + iters 100 + 设备同步）。

| 实现 | 延迟 (ms) |
|---|---:|
| reference | 0.367 |
| torch | 0.366 |
| triton | 59.244 |

连续性用例 0.367 ms 与原生持平；转置路径 59.24 ms（约 9.1 GB/s），正确性无损，后续可按 XMLIR 重调 2D swizzle。

基线已写入 `perf/baselines/p800-kunlunxin.json`；`python3 scripts/perf_compare.py --device p800-kunlunxin` → **OK**（FAIL 0 / WARN 0 / NEW 0）。

## Ascend 910C（ascend910）验证（2026-12-25）

环境：`Ascend 910_9382`（64 GB HBM，CANN 9.0.0）· Python 3.11.15 · `torch 2.10.0+cpu` · `torch_npu 2.10.0` · FlagTree `triton 3.5.1`；独占空闲物理 NPU 评测。

```bash
python3 ops/contiguous/script/bench_perf.py --device npu:0 --impl triton
python3 scripts/perf_run.py --device ascend910 --pattern "ops.contiguous." --update-baseline
python3 scripts/perf_run.py --device ascend910 --pattern "ops.contiguous."
python3 scripts/perf_compare.py --device ascend910
```

### 与 `torch_npu` C++ 原生 `PrivateUse1`（`NPUNativeFunctions::contiguous`）及上游 FlagGems 全路径对比

当 `aten::contiguous` 未被 A1 拦截时，在昇腾 910C 上由 `torch_npu` 的 `NPUNativeFunctions::contiguous` 处理（已连续返回 `self`，非连续分配目标张量后走 `aclnnInplaceCopy`）。

| 场景与布局 | 用例（读写总量） | `NPUNativeFunctions::contiguous` 延迟 / 带宽 | 自研 Triton 延迟 / 带宽 | 自研 / `NPUNative` | 上游 FlagGems `contiguous` |
|---|---|---:|---:|---:|---|
| 已连续零拷贝别名 | `4096×4096 fp32` (`0 B` DMA) | `0.0121 ms` (`12.11 µs`) | `0.0139 ms` (`13.89 µs`) | **0.87x（持平）** | `0.014 ms`（仅别名判定） |
| 2D 转置→连续（HBM） | `16384×8192 fp32 .t()` (`1024 MiB`) | `1.5198 ms` / `706.51 GB/s` | `1.7712 ms` / **`606.22 GB/s`** | **0.86x** | 编译失败（`No module named 'shmem'`） |
| 2D 转置→连续（主门禁，HBM） | `8192×8192 fp32 .t()` (`512 MiB`) | `0.6188 ms` / `867.57 GB/s` | `0.9221 ms` / **`582.21 GB/s`** | **0.67x** | 编译失败（`No module named 'shmem'`） |
| 2D 转置→连续（HBM） | `8192×8192 bf16 .t()` (`256 MiB`) | `0.4183 ms` / `641.73 GB/s` | `0.4969 ms` / **`540.24 GB/s`** | **0.84x** | 编译失败（`No module named 'shmem'`） |
| 2D 转置→连续（HBM） | `8192×8192 fp16 .t()` (`256 MiB`) | `0.4123 ms` / `651.01 GB/s` | `0.5110 ms` / **`525.36 GB/s`** | **0.81x** | 编译失败（`No module named 'shmem'`） |
| 2D 转置→连续（L2 命中） | `4096×4096 fp32 .t()` (`128 MiB`) | `0.0936 ms` / `1433.34 GB/s` | `0.2094 ms` / **`640.96 GB/s`** | **0.45x** | 编译失败（`No module named 'shmem'`） |
| 4D NCHW→NHWC 批量转置（L2 命中） | `16×128×128×64 fp16 .permute(0,2,3,1)` (`64 MiB`) | `0.0587 ms` / `1142.47 GB/s` | `0.1750 ms` / **`383.44 GB/s`** | **0.34x** | 编译失败（`No module named 'shmem'`） |
| 2D 质数尾块转置（L2 命中） | `257×4099 fp16 .t()` (`4.02 MiB`) | `0.0439 ms` / `96.07 GB/s` | `0.1646 ms` / `25.59 GB/s` | `0.27x` | 编译失败（`No module named 'shmem'`） |

### 关键优化与 A1 分发开销

- **`tl.trans` 硬件 UB 双端连续突发转置**：直接以 `(BM, BN)` 按逻辑坐标读取转置源张量会在最内维触发跨步 `stride=M` 散射（`8192² fp32` 仅 `290.7 GB/s` / `1.847 ms`）；改按 `(BN, BM)` 连续突发加载至 AIV UB、执行 `tl.trans(tile)` 片上转置（`<=2B` `256×64`、`4B` `128×64`）后再按 `(BM, BN)` 连续突发写出后，带宽跃升至 **`582–606 GB/s`（提速 `2.05x`）**，在大尺寸 HBM 区间达 `NPUNativeFunctions::contiguous` 的 **`81%–86%`**。
- **批量 2D 转置折叠**：4D `NCHW -> NHWC` `.permute(0, 2, 3, 1)` 在折叠连续空间维后自动落入批量 2D 单位步长转置核，在 FlagAKA ABBA 评测中较逐元素 gather 提速 **`29.95x`**。
- **A1 分发开销**：双键注册 `aten::contiguous`（`AutogradPrivateUse1 + PrivateUse1`）单次拦截额外开销约 `+13.0 µs`。

基线已写入 [perf/baselines/ascend910.json](../../../perf/baselines/ascend910.json)；`python3 scripts/perf_compare.py --device ascend910` → **OK**（FAIL 0 / WARN 0 / NEW 0）。
