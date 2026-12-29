# to 黄金数据说明

本目录规格由 [inputs_spec.yaml](inputs_spec.yaml) 声明，使用 CPU 原生 `Tensor.to` 生成跨平台黄金参考数据，同时校验**数值精度**、**同 dtype `copy=False` 零拷贝别名契约**、**`copy=True` 强制新存储契约**与 **输出 stride 契约**。

```bash
python3 script/gen_golden.py --device cpu
python3 script/check_accuracy.py --impl triton --device npu:0
```
