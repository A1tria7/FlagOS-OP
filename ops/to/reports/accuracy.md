# 精度分册: to

## 1. 判卷标准

参考 [reference.py](../reference.py)：CPU 原生 `Tensor.to`。
容差：`float32` `1e-5`、`float16`/`bfloat16` `1e-2`；同时校验：
1. **别名契约**：当 `expect_alias=True`（同 dtype、`copy=False` 且 `memory_format` 已满足）时必须满足 `out is inp`；
2. **新存储契约**：当 `expect_alias=False`（异 dtype、`copy=True` 或 `memory_format=contiguous_format` 重排转置视图）时必须满足 `out is not inp` 且 `out.data_ptr() != inp.data_ptr()`；
3. **步长契约**：`out.stride() == expected_stride`。

## 2. 黄金数据（126 组）

- 规格 [goldendata/inputs_spec.yaml](../goldendata/inputs_spec.yaml)，共 **126** 组：
  - `pointwise` 组（`copy=False`）：同时覆盖同 dtype 别名返回与异 dtype 转换（含 `contig` 与 `view` `preserve_format`）；
  - `extreme` 组（`copy=True`，含 `zeros / large`）：同时覆盖同 dtype 强制深拷贝与 `view_contig` 单遍融合转置转换。

```bash
python3 script/gen_golden.py --device cpu
python3 script/check_accuracy.py --impl reference --device cpu
python3 script/check_accuracy.py --impl triton    --device npu:0
```

## 3. 结果（Ascend 910C / `ascend910`）

| 实现 | 通过 | 最差 abs err | 别名/新分配契约 | 步长契约 |
|---|---|---:|---|---|
| `triton` | **126/126** | **0.00e+00** | ✅ | ✅ |

## 4. 结论

数值精度、零拷贝别名与新存储隔离契约全部满足验收标准。
