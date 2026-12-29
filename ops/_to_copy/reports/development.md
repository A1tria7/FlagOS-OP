# 算子开发报告: _to_copy

| 项 | 值 |
|---|---|
| 算子名称 | `_to_copy`（含 `_to_copy.out`） |
| 实现路线 / 开发级别 | **A1** / **Triton 级**（+ torch 级对照） |
| 目标设备 | `ascend910`（Huawei Ascend 910C / `Ascend 910_9382`） |
| 日期 / 状态 | 2026-12-25 / 定稿 |

## 1. 环境配置

| 项 | 值 |
|---|---|
| 硬件 | `Ascend 910_9382`（64 GB HBM，CANN 9.0.0） |
| PyTorch / torch_npu | `2.10.0+cpu` / `2.10.0` |
| Triton / FlagGems | FlagTree `3.5.1` / `5.3.5` |
| A1 绑定分发键 | `PrivateUse1`（入口兼容 `AutogradPrivateUse1` 与 `PrivateUse1`） |

## 2. 算子定义

### 2.1 语义

- `aten::_to_copy(Tensor self, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, bool non_blocking=False, MemoryFormat? memory_format=None) -> Tensor`
- `aten::_to_copy.out(Tensor self, *, bool non_blocking=False, MemoryFormat? memory_format=None, Tensor(a!) out) -> Tensor(a!)`

始终分配新存储（`out is not self`），完成同设备类型/布局转换或跨设备 `H2D`/`D2H` 传输。

### 2.2 参考与接口

[reference.py](../reference.py)（原生 `torch.ops.aten._to_copy.default`）；Triton 级 `_to_copy_triton` 与 `_to_copy_out_triton`。

## 3. FlagAKA 多分支演进与核心实现说明

本实现由 FlagAKA `ascend910c_to_copy` 多分支演进生成并经真机 ABBA 冷缓存评测晋升（`t0000@b5b7a163` `7.27x` → 晋升 `t0001@a528543b` **`22.19x` ABBA 几何平均提速**）：

1. **稠密非重叠 `preserve_format` 1D 物理存储折叠突发核（`flag_aka_to_copy_flat_cast_kernel`）**：
   当输出步长与稠密非重叠输入步长一致（包括连续张量、2D `.t()`、4D NHWC `.permute(0,2,3,1)` 等）时，源与目标在一维物理存储中的元素排布完全同构；直接在物理存储跨度上建立 `(numel,)` 1D 连续视图并发射 `BLOCK=4096`（`int64` 为 `2048`）MTE2→Vector `vcast`→MTE3 突发核，消除全部多维坐标求模与跨步散射，在 FlagAKA ABBA 评测中使转置 `preserve_format` 转换较 `t0000` 提速 **`110.3x`**，并在 `8192²` 大尺寸上反超 `torch_npu` C++ 原生 **`2.56x`**。
2. **批量化 2D `tl.trans` 片上转置+转换融合核（`flag_aka_to_copy_batched_2d_transpose_cast_kernel`）**：
   当目标要求 `contiguous_format` 且输入折叠后满足 `ss[-2] == 1, ds[-1] == 1` 时，以 `(BN, BM)` 连续突发读入 AIV UB、执行硬件 `tl.trans` 片上转置与类型转换后再以 `(BM, BN)` 连续突发写出（对 `int64` `>=8B` 自动关闭 `tl.trans` 改走 `32×32` 索引，规避 DaVinci V220 `hivm.hir.vtranspose` 64 位半字错位）。
3. **多行打包 Scalar-Unit 尾轴 MTE 转换核（`flag_aka_to_copy_row_vec_cast_kernel`）与 1D~8D 兜底核**：
   外维由 Scalar Unit 标量寻址（`0 B` 向量 UB 占用），单 program 按 `ROWS_PER_PROG` 打包多行摊薄启动开销，尾轴走 1D MTE 连续读写与转换。
4. **全 dtype 与 PyACL 跨设备零递归传输**：
   覆盖 9 种浮点/整型/布尔 dtype（`uint8/bool` 经 `.view(torch.int8)`，`bf16 <-> int/bool` 经两阶段 `fp32` 桥接）；跨设备 `H2D`/`D2H`（含 `pin_memory=True`）走 CANN PyACL `acl.rt.memcpy_async` 直传，零 ATen 递归。

| 级别 | 状态 | 位置 |
|---|---|---|
| torch 级 | ✅ | [kernel/torch_level.py](../kernel/torch_level.py) |
| Triton 级 | ✅ | [kernel/triton_level.py](../kernel/triton_level.py) |
| 硬件级 | ⬜ 置空 | [kernel/hardware_level/README.md](../kernel/hardware_level/README.md) |

## 4. 验证与性能结论

- `python3 example.py ascend910` 三层全绿；黄金 **126/126**（`max_abs_err = 0.00e+00`）；9×9×2 全 dtype×布局矩阵 **162/162** 通过；7 算子同进程零递归共存通过。
- `perf_compare --device ascend910` = **OK**（FAIL 0 / WARN 0 / NEW 0），详见 [performance.md](performance.md)。

## 附录: 复现命令

```bash
cd ops/_to_copy
python3 example.py ascend910
python3 script/gen_golden.py --device cpu
python3 script/check_accuracy.py --impl triton --device npu:0
python3 script/bench_perf.py --device npu:0 --impl triton
```
