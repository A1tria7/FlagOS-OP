# 算子总体报告: to

| 项 | 值 |
|---|---|
| 算子名称 | `to`（覆盖 `to.dtype` / `to.device` / `to.other` / `to.dtype_layout` 四重载） |
| 语义 | [reference.py](reference.py)（原生 `Tensor.to`：`copy=False` 同属性零拷贝返回 `self` 别名，否则新分配存储转换/跨设备搬运） |
| 硬件平台 | **1 个**：Huawei Ascend 910C（profile `ascend910`，`Ascend 910_9382` / `torch_npu 2.10.0` + `CANN 9.0.0`；A1 双键 `AutogradPrivateUse1 + PrivateUse1`） |
| 目标设备 / 路线 | `ascend910`（Ascend 910C）/ **A1 · Triton** |
| 日期 / 状态 | 2026-12-25 交付 |

## ascend910（Ascend 910C / Ascend 910_9382）接入（2026-12-25 交付）

| 项 | 结论 |
|---|---|
| 硬件与软件栈 | `Ascend 910_9382`（64 GB HBM，CANN 9.0.0）· Python 3.11.15 · `torch 2.10.0+cpu` · `torch_npu 2.10.0` · FlagTree `triton 3.5.1` |
| A1 拦截 key | 双键绑定 `AutogradPrivateUse1 + PrivateUse1` 覆盖 `to.dtype` / `to.device` / `to.other` / `to.dtype_layout` 四重载（单次精确计数、`autograd` 零告警、`inference_mode` 精确命中） |
| 实现路径 | 零拷贝别名快路径 + `_ToAutogradFn` 解析反向 + 函数级直调同源 FlagAKA 多路径 Triton/PyACL 内核（[kernel/triton_level.py](kernel/triton_level.py)） |
| 三层验证 | `python3 example.py ascend910` 全绿（kernel `max_err=0.0` + 哨兵通过；op 层四重载 + `autograd` + `inference_mode` 全绿；framework 混合精度 RMSNorm 子进程消费 `.float()` / `.to(w)` / `copy=False` 命中 3 次、输出逐位一致，等级 C1） |
| 黄金与多算子共存 | 黄金 **126/126**（0 fail，`abs=0.00e+00`，同时校验别名与新存储契约）；7 算子同进程（`copy_:1, contiguous:1, _to_copy:3, to:8, embedding:1, linear:1, gelu:1`）零递归、梯度误差 `0.0` |
| 性能门禁 | 空闲物理 NPU 两轮复测：`perf_compare --device ascend910` = **OK**（FAIL 0 / WARN 0 / NEW 0） |

| 性能门禁用例（`perf_run`，8192×8192 fp16 -> fp32 连续，402.7 MB） | 基线延迟 (ms) | 复测延迟 (ms) | 有效带宽 (GB/s) |
|---|---:|---:|---:|
| `ops.to.reference`（`torch_npu` 原生 `Tensor.to` → `NPUNativeFunctions::_to_copy`） | 0.318 | 0.318 | 1266.2 |
| `ops.to.torch` | 0.318 | 0.318 | 1266.2 |
| `ops.to.triton`（自研 [kernel/triton_level.py](kernel/triton_level.py)） | 0.448 | 0.454 | 898.9 |

**与 `torch_npu` 原生 `Tensor.to`（`NPUNativeFunctions::_to_copy`）及上游 FlagGems 核心对比结论**（全形状表见 [reports/performance.md](reports/performance.md)）：
- **零拷贝别名快路径**（`copy=False` 同属性）：自研 `14.29 µs` vs 原生 `14.48 µs`（**`1.01x` 持平**）；
- **转置 `preserve_format` 转换**（`8192² fp16 -> fp32 .t() preserve_format`）：自研 1D 物理存储折叠核达 **`0.4975 ms` / `809.32 GB/s`**，较原生 `1.3111 ms` / `307.10 GB/s` **反超提速 `2.64x`**；
- **大尺寸 HBM 连续转换与融合转置转换**：`16384×8192 fp16 -> fp32` 达 **`963.75 GB/s`**（原生的 **`75.6%`**），`8192² bf16 -> fp32 .t() contiguous_format` 达原生的 **`83.3%`**；上游 `FlagGems.to_copy` 在 Route-A 标准镜像上因动态循环缺失 `shmem` 模块而编译失败。

## 实现矩阵（三级）

| 开发级别 | 文件 | 状态 |
|---|---|---|
| torch 级 | [kernel/torch_level.py](kernel/torch_level.py) | ✅ |
| Triton 级 | [kernel/triton_level.py](kernel/triton_level.py) | ✅ |
| 硬件级 | [kernel/hardware_level/README.md](kernel/hardware_level/README.md) | ⬜ 置空 |

## 验证矩阵（三层）

| 层级 | 入口 | 结果 | 详细 |
|---|---|---|---|
| 一键三层 | `python3 example.py ascend910` | ✅ | — |
| kernel 层 | `test/kernel_level.py` | ✅ | [reports/accuracy.md](reports/accuracy.md) |
| 框架层 | `test/op_level.py` | ✅ | [reports/test-report.md](reports/test-report.md) |
| 应用层 | `test/framework_level.py` | ✅（等价 torch API，C1） | [reports/test-report.md](reports/test-report.md) |
| 黄金 | `script/gen_golden.py` + `check_accuracy.py` | ✅ 126/126 | [goldendata/README.md](goldendata/README.md) |
| 性能 | perf 门禁 | ✅ | [reports/performance.md](reports/performance.md) |

## 交付物清单

| 交付物 | 位置 |
|---|---|
| 平台绑定清单 | [PLATFORM.md](PLATFORM.md) |
| 开发报告 | [reports/development.md](reports/development.md) |
| 测试报告 | [reports/test-report.md](reports/test-report.md) |
| 精度分册 | [reports/accuracy.md](reports/accuracy.md) |
| 性能分册 | [reports/performance.md](reports/performance.md) |
