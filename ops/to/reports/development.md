# 算子开发报告: to

| 项 | 值 |
|---|---|
| 算子名称 | `to`（`to.dtype` / `to.device` / `to.other` / `to.dtype_layout`） |
| 实现路线 / 开发级别 | **A1** / **Triton 级**（+ torch 级对照） |
| 目标设备 | `ascend910`（Huawei Ascend 910C / `Ascend 910_9382`） |
| 日期 / 状态 | 2026-12-25 / 定稿 |

## 1. 环境配置

| 项 | 值 |
|---|---|
| 硬件 | `Ascend 910_9382`（64 GB HBM，CANN 9.0.0） |
| PyTorch / torch_npu | `2.10.0+cpu` / `2.10.0` |
| Triton / FlagGems | FlagTree `3.5.1` / `5.3.5` |
| A1 绑定分发键 | 双键 `AutogradPrivateUse1` + `PrivateUse1` |

## 2. 算子定义与设计要点

1. **四重载统一语义核心（`_dispatch_to_core` + `can_return_self_alias`）**：
   统一收敛 `to.dtype`、`to.device`、`to.other`、`to.dtype_layout` 四个张量级重载的参数规整与别名判定逻辑：当 `copy=False` 且目标 `(dtype, device, layout, pin_memory, memory_format)` 均已满足时，直接零拷贝返回 `self`（同时完整保留原 `autograd` 计算图）；否则进入拷贝/转换分支。
2. **`_ToAutogradFn` 双键无告警前反向设计**：
   针对 `aten::to.*` 作为 `CompositeImplicitAutograd` 无内置 `VariableType` 节点的特性，在 `register.py` 中同时绑定 `AutogradPrivateUse1` 与 `PrivateUse1`：
   - 当 `torch.is_grad_enabled() and self.requires_grad` 且目标为浮点/复数类型时，经 `_ToAutogradFn.apply` 建立反向转换节点（反向将 `grad_output` 经 `_to_copy_ascend910` 精确回投至源张量 `dtype` 与 `device`，消除 `VariableFallbackKernel` 告警）；
   - 当目标为整型/布尔类型时在 `torch.no_grad()` 下直调底层内核，自动剥离 `requires_grad`；
   - 在 `torch.inference_mode()` 下自动落入 `PrivateUse1` 基键，确保推理模式命中且不重复计数。
3. **跨算子零递归直调**：
   通过函数级直调 [ops/_to_copy/kernel/triton_level.py](../../_to_copy/kernel/triton_level.py) 中的 FlagAKA 多路径 Triton + PyACL 内核 `_to_copy_ascend910`，彻底切断 `to -> _to_copy -> copy_ -> contiguous` 之间的 ATen 分发重入风险。

| 级别 | 状态 | 位置 |
|---|---|---|
| torch 级 | ✅ | [kernel/torch_level.py](../kernel/torch_level.py) |
| Triton 级 | ✅ | [kernel/triton_level.py](../kernel/triton_level.py) |
| 硬件级 | ⬜ 置空 | [kernel/hardware_level/README.md](../kernel/hardware_level/README.md) |

## 3. 验证与性能结论

- `python3 example.py ascend910` 三层全绿；黄金 **126/126**（`max_abs_err = 0.00e+00`）；7 算子同进程（`copy_ + contiguous + _to_copy + to + embedding + linear + gelu`）前反向 + `inference_mode` + `H2D`/`D2H` 共存全部通过。
- `perf_compare --device ascend910` = **OK**（FAIL 0 / WARN 0 / NEW 0），详见 [performance.md](performance.md)。

## 附录: 复现命令

```bash
cd ops/to
python3 example.py ascend910
python3 script/gen_golden.py --device cpu
python3 script/check_accuracy.py --impl triton --device npu:0
python3 script/bench_perf.py --device npu:0 --impl triton
```
