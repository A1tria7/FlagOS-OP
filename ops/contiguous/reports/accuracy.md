# 精度分册: contiguous

## 1. 判卷标准

参考 [reference.py](../reference.py)：原生 `.contiguous(memory_format)`。
容差 fp32 1e-5 / fp16,bf16 1e-2；额外判定连续性 + 别名语义。

## 2. 黄金数据

- 规格 [goldendata/inputs_spec.yaml](../goldendata/inputs_spec.yaml)，共 **114** 组
- 每组合两种 layout：`contig`（别名快路径）/ `view`（transpose，拷贝路径）
- 非整倍数: 14336/5000/5120/4097；特殊: zeros/large/boundary

```bash
python3 script/gen_golden.py --device cpu
python3 script/check_accuracy.py --impl reference --device cpu
python3 script/check_accuracy.py --impl torch     --device mlu
python3 script/check_accuracy.py --impl triton    --device mlu
```

## 3. 结果

| 实现 | 通过 | 最差 abs err |
|---|---|---|
| reference | 114/114 | 0 |
| torch 级 | 114/114 | 0 |
| Triton 级 | 114/114 | 0 |

## 4. 结构性检查（kernel 层）

- 连续性: 所有拷贝路径输出 `is_contiguous() == True`。
- 别名语义: 连续输入返回 self 本身（`out is inp`）；非连续输入分配新存储。
- stride 与原生一致；转置/permute/步长/expand 全 err 0。
- 哨兵: 同输入两次一致、输入变化输出变化。

## 5. 结论

精度与结构均满足验收标准。

## P800（p800-kunlunxin）复验（2026-10-26）

```bash
python3 script/check_accuracy.py --impl triton --device cuda:1
```

| 实现 | 通过 | 最差 abs err |
|---|---|---|
| triton | 114/114 | 0 |

结论：P800 全用例 0 fail，黄金回归通过。

## Ascend 910C（ascend910）验证（2026-12-25）

```bash
python3 script/check_accuracy.py --impl triton --device npu:0
```

> 说明：`torch_npu` 的 H2D `.to("npu:0")` 会将 CPU 非连续转置视图归一化为连续张量；`script/check_accuracy.py` 在 `npu` 设备上对 `view` 用例先搬运底层连续张量再还原 `transpose(0, 1)` 步长，确保 57 组 `view` 黄金数据真实检验 NPU 非连续转置拷贝核。

| 实现 | 通过 | 最差 abs err |
|---|---|---|
| triton | **114/114** | **0.00e+00** |

结论：Ascend 910C 全 114 组黄金数据 + 扩展全整型/布尔转置用例 0 fail。
