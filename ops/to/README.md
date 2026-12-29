# to

`aten::to` 四大张量重载（`to.dtype` / `to.device` / `to.other` / `to.dtype_layout`）的华为昇腾 Ascend 910C（`ascend910`）实现，路线 **A1**，开发级别 **Triton 级**（FlagAKA 多分支生成并真机审计晋升）。

## 定位

| 项 | 值 |
|---|---|
| 宿主 | 标准 ATen 公开算子（`Tensor.to` / `.float()` / `.half()` / `.bfloat16()` / `nn.Module.to`） |
| 覆盖重载 | `aten::to.dtype` · `aten::to.device` · `aten::to.other` · `aten::to.dtype_layout` |
| 路线 | A1：双键注册 `AutogradPrivateUse1` + `PrivateUse1`（`register_a1(dispatch_key="AutogradPrivateUse1", counter=None, platform=None)`） |
| 设备 | `ascend910`（Ascend 910C / `Ascend 910_9382`） |
| 语义 | `copy=False` 且目标属性已满足时零拷贝返回 `self` 别名；否则分配独立新存储并直调同源 FlagAKA Triton + PyACL 转换搬运核 |

## 运行方式

```bash
cd ops/to
python3 example.py ascend910
python3 test/kernel_level.py ascend910
python3 test/op_level.py ascend910
python3 test/framework_level.py ascend910
python3 script/gen_golden.py --device cpu
python3 script/check_accuracy.py --impl triton --device npu:0
python3 script/bench_perf.py --device npu:0 --impl triton
```

## 关键点 / 坑

1. **`CompositeImplicitAutograd` 双键无告警注册**: `aten::to.*` 无内置 `VariableType` 包装——仅绑 `PrivateUse1` 会在反向传播时触发 `VariableFallbackKernel` 告警，仅绑 `AutogradPrivateUse1` 会在 `torch.inference_mode()` 下零命中。本实现双键绑定 `AutogradPrivateUse1 + PrivateUse1`，并在函数内直调底层 Triton/PyACL 内核（不二次向 `PrivateUse1` redispatch），实现**四模式全命中、单次精确计数、零反向告警**。
2. **`copy=False` 零拷贝别名快路径**: 当目标 `(dtype, device, layout, pin_memory, memory_format)` 已满足且 `copy=False` 时，在建立 `autograd.Function` 之前直接返回 `self` 本身（`14.29 µs` vs 原生 `14.48 µs`），同时保留 `out is self` 与原始 `grad_fn`。
3. **跨算子零递归共存**: 需要执行转换或 `D2H` 传输时，函数级直调 [ops/_to_copy/kernel/triton_level.py](../_to_copy/kernel/triton_level.py) 中的 `_to_copy_ascend910`，绝不经 ATen 重入 `to` / `_to_copy` / `copy_` / `contiguous`；已通过 7 算子同进程（`copy_ + contiguous + _to_copy + to + embedding + linear + gelu`）前反向 + `inference_mode` + `H2D`/`D2H` 共存实测。
4. **转置 `preserve_format` 反超原生 `2.64x`**: `8192² fp16 -> fp32 .t() preserve_format` 经 1D 物理存储折叠达 **`809.32 GB/s`（`0.4975 ms`）**，较 `torch_npu` 原生 `1.3111 ms`（`307.10 GB/s`）提速 **`2.64x`**。

## 注册契约

```python
from ops.to import register_a1

lib = register_a1(
    dispatch_key="AutogradPrivateUse1",
    counter={"n": 0},
    platform="ascend910",
)
```

详见 [PLATFORM.md](PLATFORM.md) 与 [REPORT.md](REPORT.md)。
