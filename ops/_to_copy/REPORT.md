# 算子总体报告: _to_copy

| 项 | 值 |
|---|---|
| 算子名称 | `_to_copy`（含 `_to_copy.out`） |
| 语义 | [reference.py](reference.py)（原生 `aten::_to_copy.default`，始终新分配存储，完成类型/布局转换或跨设备搬运） |
| 硬件平台 | **1 个**：Huawei Ascend 910C（profile `ascend910`，`Ascend 910_9382` / `torch_npu 2.10.0` + `CANN 9.0.0`；A1 绑定 `PrivateUse1`） |
| 目标设备 / 路线 | `ascend910`（Ascend 910C）/ **A1 · Triton** |
| 日期 / 状态 | 2026-12-25 交付 |

## ascend910（Ascend 910C / Ascend 910_9382）接入（2026-12-25 交付）

| 项 | 结论 |
|---|---|
| 硬件与软件栈 | `Ascend 910_9382`（64 GB HBM，CANN 9.0.0）· Python 3.11.15 · `torch 2.10.0+cpu` · `torch_npu 2.10.0` · FlagTree `triton 3.5.1` |
| A1 拦截 key | `register_a1("AutogradPrivateUse1", platform="ascend910")` 底层绑定 `PrivateUse1`（覆盖 `_to_copy` 与 `_to_copy.out`；保留 `ToCopyBackward0` 与 `BackendSelect` `H2D` 路由，覆盖 `eager` / `no_grad` / `inference_mode` / `autograd`） |
| 实现路径 | FlagAKA 生成多路径 Triton + PyACL（[kernel/triton_level.py](kernel/triton_level.py)：1D 物理存储折叠突发转换 + `tl.trans` 硬件 UB 片上转置融合转换 + 打包多行尾轴 MTE 转换 + PyACL `H2D`/`D2H` 防递归） |
| 三层验证 | `python3 example.py ascend910` 全绿（kernel `max_err=0.0` + 哨兵通过；op 层全路径拦截 + `autograd` 零告警；framework 混合精度 RMSNorm 子进程命中 2 次、输出逐位一致，等级 C1） |
| 黄金与扩展精度 | 黄金 **126/126**（0 fail，`abs=0.00e+00`）；9×9×2 全 dtype×布局矩阵 **162/162** 通过；7 算子同进程（`copy_ + contiguous + _to_copy + to + embedding + linear + gelu`）零递归共存通过 |
| 性能门禁 | 空闲物理 NPU 两轮复测：`perf_compare --device ascend910` = **OK**（FAIL 0 / WARN 0 / NEW 0） |

| 性能门禁用例（`perf_run`，8192×8192 fp16 -> fp32 连续，402.7 MB） | 基线延迟 (ms) | 复测延迟 (ms) | 有效带宽 (GB/s) |
|---|---:|---:|---:|
| `ops._to_copy.reference`（`NPUNativeFunctions::_to_copy`） | 0.318 | 0.318 | 1266.2 |
| `ops._to_copy.torch` | 0.317 | 0.318 | 1266.2 |
| `ops._to_copy.triton`（自研 [kernel/triton_level.py](kernel/triton_level.py)） | 0.446 | 0.448 | 902.5 |

**与 `NPUNativeFunctions::_to_copy` 及上游 FlagGems `to_copy` 核心对比结论**（全形状表见 [reports/performance.md](reports/performance.md)）：
- 在转置/重排张量 `preserve_format` 类型转换场景（`8192² fp16 -> fp32 .t() preserve_format`，`384 MB`），自研 1D 物理存储折叠核达 **`0.5077 ms` / `793.09 GB/s`**，较 `NPUNativeFunctions::_to_copy`（`1.2995 ms` / `309.85 GB/s`）**反超提速 `2.56x`**；
- 在穿透 192 MB L2 的大张量连续转换（`16384×8192 fp16 -> fp32`，`768 MB`）达 **`970.88 GB/s`**（`NPUNative` 的 **`76.3%`**），单遍融合转置+转换（`8192² bf16 -> fp32 .t() contiguous_format`）达 `NPUNative` 的 **`80.6%`**；
- 上游 `FlagGems.to_copy` 在 Route-A 标准算子运行镜像上因 `@pointwise_dynamic` 生成动态 `range` 循环触发 `ModuleNotFoundError: No module named 'shmem'` 编译失败，且不支持 `uint8`、`bf16 <-> int/bool`、`pin_memory=True` 及跨设备防递归。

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
