# 算子开发报告: copy_

> **环境口径**：本报告记录 2026-09-18 的历史交付快照（Python 3.10.20、torch 2.7.1、torch_mlu 1.29.2、Triton 3.2.0）。当前复验环境与平台支持范围以 [软硬件环境版本汇总](../../../docs/environments.md)、[算子目录](../../../ops/README.md) 和当前 `REPORT.md` 为准；报告中的 `PrivateUse1` 结果属于兼容性记录，当前 canonical key 为 `AutogradPrivateUse1`。


| 项 | 值 |
|---|---|
| 算子名称 | `copy_` |
| 实现路线 / 开发级别 | **A1** / **Triton 级**（+ torch 级对照） |
| 目标设备 | `cambricon`（MLU590-M9） |
| 日期 / 状态 | 2026-09-18 / 定稿 |

> **2026-10-12 维护记录**：`register_a1` 已升级为 `counter + platform` 契约；canonical key 为 `AutogradPrivateUse1`，历史 `PrivateUse1` 结论保留为兼容 key。实现导入已改为包态优先、单算子脚本态 fallback。见 PR #25。

## 1. 环境配置

| 项 | 值 |
|---|---|
| 硬件 | MLU590-M9 ×8（98304 MiB/卡），firmware v1.5.0 / CNMON v6.2.29 |
| PyTorch / torch_mlu | 2.7.1+cpu / 1.29.2+torch2.7.1 |
| Triton / FlagGems | 3.2.0+mlu1.7.2 / 5.3.5 |
| dispatch key | `PrivateUse1`；vLLM/transformers 未安装 |

`check_env --device cambricon` → OK。

## 2. 算子定义

### 2.1 语义

`aten::copy_(Tensor self, Tensor src, bool non_blocking=False) -> Tensor`：
**原地**把 src 写入 self 并返回 self。src 可广播到 self.shape，元素按
self.dtype cast。纯搬运无算术，原生即位级标准。

### 2.2 参考与接口

[reference.py](../reference.py)（原生 `dst.copy_(src)`）；
Triton 级 `copy_triton(dst, src, non_blocking)`。

### 2.3 数值规格

dst/src bf16/fp16/fp32；cast 位级一致；容差按 **dst dtype** 分档。
`boundary` 特殊用例会合法溢出到 ±inf（fp32→fp16），判定用 isclose
（inf 相等、nan 相等）。

## 3. 实现说明

[kernel/triton_level.py](../kernel/triton_level.py)：连续侧扁平 kernel；
广播经 `src.expand`；非连续 `_collapse` 后 rank 1–4；**2D 转置型走
`_copy_2d_swiz` 分块**（端口自 copy_r3）；自拷贝/别名/溢出/不支持 dtype
走原生回退。**#11** device 上下文；无归约不涉 #15a；不用 autotune。

| 级别 | 状态 | 位置 |
|---|---|---|
| torch 级 | ✅ | [kernel/torch_level.py](../kernel/torch_level.py) |
| Triton 级 | ✅ | [kernel/triton_level.py](../kernel/triton_level.py) |
| 硬件级 | ⬜ 置空 | [kernel/hardware_level/README.md](../kernel/hardware_level/README.md) |

## 4. 验证结果

| 层级 | 结果 | 明细 |
|---|---|---|
| kernel 层 | ✅ | 4 shape × 9 dtype 对 + 广播 + 非连续 + 自拷贝；最差 err 0；哨兵 ✓ |
| 框架层 | ✅ | `aten::copy_@PrivateUse1`，拦截 4 次，cast/广播/回退正确 |
| 应用层 | ✅ | 子进程命中 1 次，输出逐位一致 |
| 黄金 | ✅ | 78/78（same/cast/broadcast 三类） |

## 5. 性能

8192² fp32 同形原地：

| 实现 | 延迟 | 带宽 |
|---|---|---|
| 自研 Triton | 0.242 ms | 2215 GB/s |
| torch 级 | 0.237 ms | 2261 GB/s |
| reference（原生） | **0.237 ms** | 2261 GB/s |

与原生持平（差 ~2%）。

## 6. 已知问题与风险

| # | 问题 | 影响 | 状态 |
|---|---|---|---|
| 1 | copy_ 为极高频内部算子，全局注册有侵入性 | 需子进程隔离编排 | 已在 register.py 注明 |
| 2 | rank≥3 非连续未分块 | 较慢 | 待优化 |
| 3 | vLLM 未安装 | 应用层等价验证 | 环境限制 |

## 7. 结论与后续

适用层验证通过（C1 等价 torch API），78/78 黄金，原地/广播/cast 语义正确，性能与原生持平。
后续: 高 rank 分块、真实 vLLM 应用层。

## P800（p800-kunlunxin）复验（2026-10-26）

- 平台呈现：XMLIR 将 XPU 呈现为 CUDA（`device.type == "cuda"`）。
- A1 拦截：`AutogradCUDA`（兼容 `CUDA`；profile `dispatch_key=CUDA`）。
- 实现路径：Triton（P800 dst=bf16 且 src 非 bf16 时先原生 type_as 转换）。
- 三层验证：`python3 example.py p800-kunlunxin` 全绿；op 层拦截 4 次；应用层为等价 torch API 子进程。
- 黄金：78/78，0 fail。
- 性能：`perf_compare --device p800-kunlunxin` = OK（FAIL 0 / WARN 0 / NEW 0）。
- 绑定细节与平台差异见 [PLATFORM.md](../PLATFORM.md)，合并流程见 [MERGE.md](../MERGE.md)。

## Ascend 910C（ascend910）接入（2026-12-24）

- **环境配置**：`Ascend 910_9382`（64 GB HBM，CANN 9.0.0）· Python 3.11.15 · `torch 2.10.0+cpu` · `torch_npu 2.10.0` · FlagTree `triton 3.5.1`（对齐 `configs/env/ascend910.lock.yaml`）。
- **FlagAKA 生成与多核架构**（[kernel/ascend910.py](../kernel/ascend910.py)）：
  1. `flag_aka_copy_flat_unrolled_kernel`：同设备同形状同 dtype 连续快速路径，直接以原生元素指针发射 MTE2/MTE3 突发 DMA（`<=65536` 元素 `UNROLL=1`、`>65536` 元素 `UNROLL=2`、`BLOCK_SIZE=4096`），Host 侧按驱动 `uint16` `coreDim <= 65535` 自动分块启动；
  2. `flag_aka_copy_2d_transpose_kernel`：严格限定在单位步长 2D 转置平面启用（`<=2B` 采用 `64×64`、`>=4B` 采用 `32×64` tile），避免非单位步长 2D 散射索引撑爆单 AIV `192 KB` UB；
  3. `flag_aka_copy_row_vec_cast_kernel`：折叠冗余维度后对尾轴连续或标量广播的 2D~4D 张量，在 Scalar Unit 上标量计算行偏移（`0 B` 向量 UB 开销），尾轴做 1D MTE 连续读写与类型转换（UB 仅占 `4~8 KB`）；
  4. `flag_aka_copy_nd_cast_kernel` / `flag_aka_copy_high_rank_cast_kernel`：任意步长 1D~8D 兜底核（`>8D` 递归外轴切片）；
  5. 全 dtype 与跨设备防递归：支持 `fp16/bf16/fp32/bool/uint8/int8/int16/int32/int64`（`uint8/bool` 经 `.view(torch.int8)` 重解释；`bf16 <-> int/bool` 经 `fp32` 临时张量两阶段桥接以规避 DaVinci V220 `hivm.hir.vcast` 指令缺口）；重叠检查严格对齐 PyTorch `TensorIterator`；跨设备 `H2D`/`D2H` 采用 PyACL `acl.rt.memcpy_async` 直传，避免重入 `aten::copy_`。
- **关键工程修复**：
  1. 规避 FlagTree 3.5.1 kernel 内动态 `range` 循环触发 `ModuleNotFoundError: No module named 'shmem'`；
  2. 移除临时视图路径上的 `@libentry()` 装饰器，消除 Python 回收临时 `.view(torch.int8)` 后复用 `id()` 引发的陈旧 `data_ptr` 缓存污染；
  3. 在 `torch_device_fn.device(dst.device)` 上下文内调用 `torch_npu._C._npu_getCurrentRawStream` 排空 Host `OpCommand` 队列，修复 `_npu_getCurrentRawStreamNoWait` 在 kernel 缓存命中时超前入流的问题。
- **验证与性能结论**：`python3 example.py ascend910` 三层全绿；黄金 **78/78**（`abs=0.00e+00`）；`8192² fp32` 达 `0.491 ms`（`1093.72 GB/s`），`perf_compare --device ascend910` = **OK**（FAIL 0 / WARN 0 / NEW 0）。

## 附录: 复现命令

```bash
cd ops/copy_
python3 example.py cambricon
python3 example.py ascend910
python3 script/gen_golden.py --device cpu
python3 script/check_accuracy.py --impl triton --device mlu
python3 script/check_accuracy.py --impl triton --device npu:0
python3 script/bench_perf.py --device mlu --impl triton
python3 script/bench_perf.py --device npu:0 --impl triton
```
