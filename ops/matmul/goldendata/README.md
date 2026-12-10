# matmul 黄金数据

- `inputs_spec.yaml` — 声明式规格（唯一事实来源）。
- `data/` — `script/gen_golden.py --device cpu` 生成物（可复现，不入库）。
- 索引位于 `index.json`，记录样本文件名和 SHA-256。样本保存两输入、前向输出、上游梯度及两侧梯度。

生成与校验:

```bash
python3 script/gen_golden.py --device cpu
python3 script/check_accuracy.py --impl native --device cuda:6   # 真机
python3 script/check_accuracy.py --impl torch   --device cuda:6  # torch 级
```

容差（docs/acceptance.md 唯一权威表）: GEMM 形态 5e-2 rel。

P800 自研直调和 A1 校验分别使用 `--impl triton` 与 `--impl a1-triton`，
并传入 `--profile p800-kunlunxin-gems5`。生成到其他位置时，两脚本分别
使用 `--out` 与 `--golden` 指向同一目录。
