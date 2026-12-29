# 精度分册: _to_copy

## 1. 判卷标准

参考 [reference.py](../reference.py)：CPU 原生 `torch.ops.aten._to_copy.default`。
容差：`float32` `1e-5`、`float16`/`bfloat16` `1e-2`、整型与布尔精确相等（`torch.equal`）；同时校验**独立新存储分配**（`out is not inp` 且 `out.data_ptr() != inp.data_ptr()`）与**输出 `stride()` 契约**。

## 2. 黄金数据（126 组）与扩展矩阵（162 组）

- 规格 [goldendata/inputs_spec.yaml](../goldendata/inputs_spec.yaml)，共 **126** 组：
  - 覆盖非整倍数维度 `14336 / 5000 / 5120 / 4097` 与特殊值 `zeros / large`；
  - 覆盖 `contig`（连续输入）、`view`（2D 转置 + `preserve_format` 步长保留）与 `view_contig`（2D 转置 + `contiguous_format` 单遍融合转置转换）三类布局。
- 扩展全类型矩阵：`fp16 / bf16 / fp32 / bool / uint8 / int8 / int16 / int32 / int64` 共 `9 × 9 = 81` 对 dtype × 2 种布局 = **162** 组。

```bash
python3 script/gen_golden.py --device cpu
python3 script/check_accuracy.py --impl reference --device cpu
python3 script/check_accuracy.py --impl triton    --device npu:0
```

## 3. 结果（Ascend 910C / `ascend910`）

| 实现 / 测试集 | 通过 | 最差 abs err | 新存储契约 | 步长契约 |
|---|---|---:|---|---|
| `triton` 黄金数据 | **126/126** | **0.00e+00** | ✅ | ✅ |
| `triton` 9×9×2 全 dtype 矩阵 | **162/162** | **0.00e+00** | ✅ | ✅ |

## 4. 结论

Ascend 910C 自研 Triton 实现与原生参考逐位一致，存储隔离与步长契约全部满足验收标准。
