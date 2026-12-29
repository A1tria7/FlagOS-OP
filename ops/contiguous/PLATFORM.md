# 平台绑定清单（Platform Binding）— contiguous

> 当前交付包含三个平台：**cambricon**（MLU590）、**p800-kunlunxin**（昆仑芯 P800 / XMLIR）与 **ascend910**（华为昇腾 Ascend 910C / `Ascend 910_9382`）。
> 本文件记录不可凭直觉搬运的绑定结论；跨平台移植时逐项重验。

## 1. 可直接复用（平台无关）

| 内容 | 位置 |
|---|---|
| 语义参考 | `reference.py` |
| 黄金规格与数据 | `goldendata/`（CPU 生成，天然跨平台） |
| 三层测试与性能脚本 | `test/`、`script/` |
| A1 注册选择器 | `register.py`（`_BACKENDS` + `_DEVICE_PROBE`） |

## 2. cambricon（MLU590）绑定

| 项 | 结论 |
|---|---|
| A1 拦截 key | `AutogradPrivateUse1`（兼容 `PrivateUse1`） |
| 设备探测 | `import torch_mlu` + `torch.mlu.is_available()` |
| 实现路径 | A1 · Triton |
| 黄金 | 114/114，0 fail |
| 性能基线 | `perf/baselines/cambricon.json` |

## 3. p800-kunlunxin 绑定

| 项 | 结论 |
|---|---|
| 设备呈现 | XMLIR 将 XPU 呈现为 CUDA；`device.type == "cuda"` |
| A1 拦截 key | `AutogradCUDA`（兼容 `CUDA`；profile `dispatch_key=CUDA`） |
| 设备探测 | `import torch_xmlir` + `torch.cuda.is_available()` |
| 实现路径 | Triton |
| 黄金 | 114/114，0 fail |
| 性能基线 | `perf/baselines/p800-kunlunxin.json` |

**P800 绑定结论**：转置路径在 P800 较慢（约 60.2 ms / 8.9 GB/s），正确性无损；后续可针对 XMLIR 重调 2D swizzle。

## 4. ascend910（Ascend 910C / Ascend 910_9382）绑定

| 项 | 结论 |
|---|---|
| 设备呈现 | `torch_npu 2.10.0`（CANN 9.0.0）；`device.type == "npu"` |
| A1 拦截 key | 双键同时绑定 `AutogradPrivateUse1` + `PrivateUse1`（`torch_npu` 的 `AutogradPrivateUse1` 包装直调 C++ `NPUNativeFunctions::contiguous` 不再下发 `PrivateUse1`，双键注册可同时覆盖 `eager` / `autograd` / `inference_mode` 且单次计数、零告警） |
| 设备探测 | `import torch_npu` + `torch.npu.is_available()`；与 `cambricon` 同享 `PrivateUse1` 家族时按活跃栈自动路由 |
| 实现路径 | A1 · FlagAKA 多路径 Triton（[kernel/ascend910.py](kernel/ascend910.py)：批量化 2D `tl.trans` 硬件 UB 片上转置分块 + 多行打包尾轴 MTE 采集 + 1D~8D gather） |
| 黄金 | **114/114**，0 fail（`max_abs_err = 0.00e+00`，`view` 用例在 NPU 上还原非连续步长真实覆盖拷贝核） |
| 性能基线 | [perf/baselines/ascend910.json](../../perf/baselines/ascend910.json) |

**Ascend 910C 绑定结论**：
1. `torch_npu` 原生 `t.contiguous(memory_format=torch.channels_last)` 抛出 `RuntimeError("NPU contiguous operator only supported contiguous memory format.")`，本实现严格对齐该契约。
2. 对 `<=4B` 元素采用 `(BN, BM)` MTE2 连续突发加载 → AIV UB `tl.trans(tile)` 硬件片上转置（`<=2B` `256×64`、`4B` `128×64`）→ `(BM, BN)` MTE3 连续突发写回，大尺寸 HBM 转置达 `NPUNativeFunctions::contiguous` 的 **`81%–86%`**（`16384×8192 fp32 .t()` `606.2 GB/s` = `85.8%`，`8192² bf16 .t()` `540.2 GB/s` = `84.2%`）；对 `64-bit`（`int64`）自动旁路 `tl.trans` 改走 `32×32` 二维索引，规避 DaVinci V220 `hivm.hir.vtranspose` 64 位半字错位。

## 5. 新平台接入

按 `MERGE.md` 七步走；`register.py` 的 `_BACKENDS` 加一行，补该平台的
`_DEVICE_PROBE` 与 kernel/实现选择即可。
