# _to_copy 黄金数据说明

本目录规格由 [inputs_spec.yaml](inputs_spec.yaml) 声明，使用 CPU 原生 `aten::_to_copy.default` 生成跨平台黄金参考数据（`data/` 与 `index.json` 为运行期生成产物，已被 `.gitignore` 忽略）。

```bash
python3 script/gen_golden.py --device cpu
python3 script/check_accuracy.py --impl triton --device npu:0
```
