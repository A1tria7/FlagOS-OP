# _to_copy

`aten::_to_copy`（含 `aten::_to_copy.out`）的华为昇腾 Ascend 910C（`ascend910`）实现，路线 **A1**，开发级别 **Triton 级**（FlagAKA 多分支生成并真机审计晋升）。

## 定位

| 项 | 值 |
|---|---|
| 宿主 | ATen 私有拷贝/类型转换原语（`torch.ops.aten._to_copy.default` / `.out`，亦为 `Tensor.to` 底层落点） |
| 路线 | A1：`register_a1(dispatch_key="AutogradPrivateUse1", counter=None, platform=None)`；底层绑定 `PrivateUse1` |
| 设备 | `ascend910`（Ascend 910C / `Ascend 910_9382`） |
| 语义 | 始终分配独立新存储（`out is not self`），完成同设备类型转换/布局转换或基于 PyACL 的跨设备 `H2D`/`D2H` 零递归传输 |

## 运行方式

```bash
cd ops/_to_copy
python3 example.py ascend910
python3 test/kernel_level.py ascend910
python3 test/op_level.py ascend910
python3 test/framework_level.py ascend910
python3 script/gen_golden.py --device cpu
python3 script/check_accuracy.py --impl triton --device npu:0
python3 script/bench_perf.py --device npu:0 --impl triton
```

## 关键点 / 坑

1. **#11 设备上下文与队列同步**: 所有 Triton kernel 启动包在 `with torch_device_fn.device(...):` 内，并经 `torch_npu._C._npu_getCurrentRawStream` 排空 Host `OpCommand` 异步队列保证严格 FIFO 入流。
2. **稠密 `preserve_format` 1D 物理存储折叠**: 当 `memory_format=torch.preserve_format` 且输入为稠密非重叠视图（如 2D `.t()`、4D NHWC `.permute(0,2,3,1)`）时，源与目标在一维物理存储上的元素顺序完全一致；本实现直接构造 1D 连续存储视图发射 `BLOCK=4096` MTE2→`vcast`→MTE3 突发核，`8192² fp16->fp32 .t() preserve_format` 达 **`793.09 GB/s`（较 `torch_npu` C++ `NPUNativeFunctions::_to_copy` 提速 `2.56x`）**。
3. **`torch_npu` `memory_format` 平台契约对齐**: 实测 `NPUNativeFunctions::_to_copy` 在目标为 NPU 且 `memory_format=None` 时默认输出 `contiguous_format`（仅显式传 `torch.preserve_format` 时保留非连续步长），而在目标为 CPU 时默认 `preserve_format`；本实现严格对齐该契约。
4. **单遍 `tl.trans` 硬件 UB 片上转置融合转换**: 当输出要求 `contiguous_format` 且输入为 2D/批量 2D 单位步长转置时，按 `(BN, BM)` 连续突发读入 UB、执行硬件 `tl.trans` 片上转置并完成类型转换后按 `(BM, BN)` 连续突发写出（对 `64-bit` `int64` 自动旁路 `tl.trans` 规避 DaVinci V220 `hivm.hir.vtranspose` 半字重排缺陷）。
5. **跨设备零递归与与 `ops.to` / `ops.copy_` / `ops.contiguous` 共存**: `BackendSelect` 会将 `cpu_tensor.to("npu:0")` 直接路由至 `_to_copy@PrivateUse1`；跨设备 `H2D`/`D2H`（含 `pin_memory=True`）全程走 CANN PyACL `acl.rt.memcpy_async`，内部绝不回调 `Tensor.to` / `.cpu()` / `.copy_()`。

## 注册契约

```python
from ops._to_copy import register_a1

lib = register_a1(
    dispatch_key="AutogradPrivateUse1",
    counter={"n": 0},
    platform="ascend910",
)
```

详见 [PLATFORM.md](PLATFORM.md) 与 [REPORT.md](REPORT.md)。
