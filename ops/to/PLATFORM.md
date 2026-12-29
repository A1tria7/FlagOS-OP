# 平台绑定清单（Platform Binding）— to

> 当前交付平台：**ascend910**（华为昇腾 Ascend 910C / `Ascend 910_9382`）。
> 本文件记录 `aten::to` 四重载 schema、双键注册机制及与 `ops/_to_copy` 的协同边界。

## 1. ascend910（Ascend 910C / Ascend 910_9382）绑定

| 项 | 结论 |
|---|---|
| 设备呈现 | `torch_npu 2.10.0`（CANN 9.0.0）；`device.type == "npu"` |
| 覆盖重载 | `aten::to.dtype` · `aten::to.device` · `aten::to.other` · `aten::to.dtype_layout` |
| A1 拦截 key | 双键同时注册 **`AutogradPrivateUse1` + `PrivateUse1`**（遵循 `ops/softmax/register.py` 范式） |
| 设备探测 | `import torch_npu` + `torch.npu.is_available()` |
| 实现路径 | A1 · 零拷贝别名判定 + `_ToAutogradFn` 自定义反向 + 同源 FlagAKA Triton/PyACL 内核直调（[kernel/triton_level.py](kernel/triton_level.py)） |
| 黄金与共存 | 黄金 **126/126**（0 fail，`max_abs_err = 0.00e+00`）；7 算子同进程零递归共存通过 |
| 性能基线 | [perf/baselines/ascend910.json](../../perf/baselines/ascend910.json) |

## 2. 四重载 Schema 与前端 API 映射（真机实测）

1. `aten::to.dtype(Tensor(a) self, ScalarType dtype, bool non_blocking=False, bool copy=False, MemoryFormat? memory_format=None) -> Tensor(a)`
   - 前端入口：`x.to(torch.float32)`、`x.float()`、`x.half()`、`x.bfloat16()`、`x.int()`。
2. `aten::to.device(Tensor(a) self, Device device, ScalarType dtype, bool non_blocking=False, bool copy=False, MemoryFormat? memory_format=None) -> Tensor(a)`
   - 前端入口：`x.to("cpu")`、`x.to("npu:0", torch.bfloat16)`。
3. `aten::to.other(Tensor(a) self, Tensor other, bool non_blocking=False, bool copy=False, MemoryFormat? memory_format=None) -> Tensor(a)`
   - 前端入口：`x.to(weight_tensor)`。
4. `aten::to.dtype_layout(Tensor(a) self, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, bool non_blocking=False, bool copy=False, MemoryFormat? memory_format=None) -> Tensor(a)`
   - 前端入口：关键字调用 `x.to(dtype=..., memory_format=..., copy=...)` 与 `nn.Module.to(...)`。

## 3. 双键注册机制与 `ops/_to_copy` 职责边界

1. **为什么必须双键绑定 `AutogradPrivateUse1 + PrivateUse1`**：
   - `aten::to.*` 默认仅在 `CompositeImplicitAutograd` 注册分解函数（无 `VariableType` 包装）；若只绑定 `PrivateUse1`，`requires_grad=True` 张量反向传播会触发 `VariableFallbackKernel.cpp:67` 告警；若只绑定 `AutogradPrivateUse1`，`torch.inference_mode()` 会跳过 `Autograd` 键导致零命中（`known-issues #19.3`）。
   - 双键注册后：`eager` / `no_grad` / `enable_grad` 走 `AutogradPrivateUse1`（单次计数，浮点/复数转换建立 `_ToAutogradFn` 反向节点，整型/布尔转换剥离 `requires_grad`），`torch.inference_mode()` 跳过 `AutogradPrivateUse1` 落入 `PrivateUse1`（同样单次计数）。因内部直调 `_to_copy_ascend910` 而不经 ATen 二次分发，**绝不产生双倍计数**。
2. **与 [ops/_to_copy](../_to_copy/PLATFORM.md) 的跨设备分发边界**：
   - 源张量位于 **NPU** 时（含 `npu -> npu` 转换与 `npu -> cpu` `D2H`）：ATen 按 `self` 的 `NPU` 键直接命中 `ops.to`；
   - 源张量位于 **CPU** 时（`cpu_tensor.to("npu:0")` `H2D`）：ATen 按 `self` 的 `CPU` 键进入 `CompositeImplicitAutograd` 的 `to` 分解，随即调用 `aten::_to_copy(cpu_tensor, device="npu:0")`，由 `BackendSelect` 路由至 `ops._to_copy@PrivateUse1`。二者分工互补、零递归共存。
