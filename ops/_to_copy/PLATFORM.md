# 平台绑定清单（Platform Binding）— _to_copy

> 当前交付平台：**ascend910**（华为昇腾 Ascend 910C / `Ascend 910_9382`）。
> 本文件记录经真机实测核实的 ATen 分发键表、与公开算子 `ops/to` 的调用边界及昇腾硬件约束。

## 1. ascend910（Ascend 910C / Ascend 910_9382）绑定

| 项 | 结论 |
|---|---|
| 设备呈现 | `torch_npu 2.10.0`（CANN 9.0.0）；`device.type == "npu"` |
| 覆盖重载 | `aten::_to_copy`（`default`）与 `aten::_to_copy.out`（`out`） |
| A1 拦截 key | `register_a1` 接收 `AutogradPrivateUse1`（兼容 `PrivateUse1`），底层绑定 `PrivateUse1` |
| 设备探测 | `import torch_npu` + `torch.npu.is_available()` |
| 实现路径 | A1 · FlagAKA 多路径 Triton + PyACL 跨设备直传（[kernel/triton_level.py](kernel/triton_level.py)） |
| 黄金与全矩阵精度 | 黄金 **126/126**（0 fail，`max_abs_err = 0.00e+00`）+ 9×9×2 全 dtype×布局矩阵 **162/162** 通过 |
| 性能基线 | [perf/baselines/ascend910.json](../../perf/baselines/ascend910.json) |

## 2. 分发键机制与 `ops/to` 职责边界

1. **`PrivateUse1` 单键全覆盖原理**：
   `torch._C._dispatch_dump_table("aten::_to_copy")` 真机实测表明：
   - `BackendSelect`（`RegisterBackendSelect.cpp:792`）：当源张量在 CPU 而参数 `device="npu:0"`（`H2D`）时，`BackendSelect` 直接按目标设备路由至 `PrivateUse1`；
   - `AutogradPrivateUse1`：由 PyTorch 内置 `VariableType_0.cpp:18396`（`ToCopyBackward0`）接管，建立反向转换节点后向 `PrivateUse1` 下发；
   - `PrivateUse1`：原生注册 `NPUNativeFunctions::_to_copy`（`RegisterNPU.cpp:33542`）。
   因此绑定 `PrivateUse1` 即可一次性覆盖 `eager`、`no_grad`、`torch.inference_mode()`、`autograd`（零 `VariableFallbackKernel` 告警）以及跨设备 `H2D` / `D2H`。
2. **与公开算子 [ops/to](../to/PLATFORM.md) 的协同边界**：
   - 未注册 `ops.to` 时：所有 `Tensor.to(...)` / `.float()` / `.half()` 在未命中零拷贝别名时均经 `CompositeImplicitAutograd` 分解落入 `ops._to_copy`；
   - 同时注册 `ops.to` 与 `ops._to_copy` 时：NPU 驻留张量的 `x.to(...)`（含 `npu -> npu` 与 `npu -> cpu` `D2H`）由 `ops.to` 直接拦截并函数级直调同源内核（不二次进入 ATen `_to_copy`，不重复计数）；CPU 驻留张量的 `cpu_x.to("npu:0")` 按源张量 CPU 分发键走 `CompositeImplicitAutograd` 分解后经 `BackendSelect` 落入 `ops._to_copy`。7 算子同进程实测（`copy_ + contiguous + _to_copy + to + embedding + linear + gelu`）零递归、计数归因清晰。
3. **`memory_format` 平台差异契约**：
   - `torch_npu` 原生不支持 `torch.channels_last` / `torch.channels_last_3d`（抛出 `RuntimeError("Only contiguous_format or preserve_format is supported.")`），本实现保持一致报错契约；
   - 当 `memory_format=None` 时，`NPUNativeFunctions::_to_copy` 对 NPU 目标张量默认归一化为 `contiguous_format`，对 CPU 目标张量默认 `preserve_format`；显式指定 `memory_format=torch.preserve_format` 时在 NPU 上完整保留稠密非重叠输入步长。
