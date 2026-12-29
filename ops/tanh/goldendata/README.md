# tanh 黄金数据

`inputs_spec.yaml` 是 shape、dtype、随机种子和特殊值的唯一事实来源。
`script/gen_golden.py` 在 CPU 生成 `data/*.pt` 与带 SHA-256 的
`data/index.json`；`data/` 可重建且不入库。

```bash
python3 ops/tanh/script/gen_golden.py
TANH_TEST_DEVICE=cuda:0 python3 ops/tanh/script/check_accuracy.py \
  --impl flaggems --profile p800-kunlunxin-gems5
```

容差：fp32 为 `atol=2e-6, rtol=2e-5`，fp16 为 `1e-3`，bf16 为
`8e-3`。NaN/Inf 单独检查位置与符号；`±0.0` 检查 signbit。
