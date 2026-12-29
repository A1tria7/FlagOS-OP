# 精度分册: copy_

## 1. 判卷标准

参考 [reference.py](../reference.py)：原生 `dst.copy_(src)`（纯搬运）。
容差按 **dst dtype**: fp32 1e-5 / fp16,bf16 1e-2。判定含值、原地返回
（`out is dst`）、dtype。boundary 溢出到 ±inf 用 isclose（inf==inf）。

## 2. 黄金数据

- 规格 [goldendata/inputs_spec.yaml](../goldendata/inputs_spec.yaml)，**78** 组
- 三类: `same`（同形同/异 dtype）、`cast`（异 dtype）、`broadcast`（形状不同）
- 非整倍数: 14336/5000/4097；特殊: boundary/zeros/large

```bash
python3 script/gen_golden.py --device cpu
python3 script/check_accuracy.py --impl reference --device cpu
python3 script/check_accuracy.py --impl torch     --device mlu
python3 script/check_accuracy.py --impl triton    --device mlu
```

## 3. 结果

| 实现 | 通过 | 最差 abs err |
|---|---|---|
| reference | 78/78 | 0 |
| torch 级 | 78/78 | 0 |
| Triton 级 | 78/78 | 0 |

## 4. 结构性检查（kernel 层）

- 原地返回 `out is dst`，dtype 恒为 dst.dtype。
- 广播 `[64,128,256]<-[128,1]`、`[8,1,5000]<-[8,1,1]`、`[16,32]<-[1,32]` 全对。
- 非连续 dst（`[::2,1::3]`）正确。
- 自拷贝（`dst.copy_(dst)`）走回退，不崩且不变。
- 哨兵: 同输入两次一致、输入变化输出变化。

## 5. 结论

精度与结构均满足验收标准。

## P800（p800-kunlunxin）复验（2026-10-26）

```bash
python3 script/check_accuracy.py --impl triton --device cuda:1
```

| 实现 | 通过 | 最差 abs err |
|---|---|---|
| triton | 78/78 | 0 |

结论：P800 全用例 0 fail，黄金回归通过。

## Ascend 910C（ascend910）验证（2026-12-24）

```bash
python3 script/check_accuracy.py --impl triton --device npu:0
```

| 实现 | 通过 | 最差 abs err |
|---|---|---|
| triton（[kernel/ascend910.py](../kernel/ascend910.py)） | **78/78** | **0.00e+00** |

补充覆盖（`test/kernel_level.py ascend910` 与全矩阵校验）：
- `fp16 / bf16 / fp32 / bool / uint8 / int8 / int16 / int32 / int64` 共 `9×9` 全 dtype 交叉转换（连续 + 非连续广播共 162 组）全部 `max_abs_err = 0`；
- `bf16 <-> int/bool` 两阶段 `fp32` 桥接与原生 CPU `Tensor.copy_` 逐位一致；
- `boundary` `fp32 -> fp16` 溢出 `±inf` 与 `NaN` 保真通过；
- 同存储交错切片 `a[:, ::2].copy_(a[:, 1::2])` 两阶段无污染，写重叠与稠密重叠转置视图 `a.copy_(a.t())` 严格抛出 `RuntimeError`（对齐 PyTorch `TensorIterator`）。

结论：`ascend910` 78/78 黄金与扩展边界用例全部 0 fail，位级精确通过。
