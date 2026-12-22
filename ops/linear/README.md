# linear-op: `aten::linear` 多平台实现

> 按 FlagOS-OP 算子模板交付（issue #55）。affine 变换（台账 74,944 次/427 模型）。
> 已交付: thead-ppu、Ascend910、P800；新增 Biren166M（C1 PASS）与
> MLU590（C1 兼容性通过，锁定环境待复验）。

## 一页看全

| 项 | 值 |
|---|---|
| 算子 | `aten::linear` |
| 平台 | thead-ppu / ascend910 / p800-kunlunxin / mlu590 / biren |
| 路线 | A1 · 原生委托或平台组合 |
| 生产实现 | 公共 shape 与注册入口，按平台选择原生 addmm/mm 或 SUPA matmul |
| 关键结论 | 原生复用 fp16 err=0.0 / 3D bf16 1.5e-5；133 TFLOPS（4096³ fp16） |
| 验证 | 三层全绿 + 黄金 native: [linear:native@cuda:6] 146/146 PASS, worst_rel=7.752e-03 + framework 消费取证（2026-11-25/26） |

## 快速开始

```bash
cd ops/linear
python3 example.py thead-ppu                       # 三层一键
python3 example.py ascend910                       # 昇腾三层
python3 example.py p800-kunlunxin                  # P800 三层
python3 example.py mlu590                          # MLU590 三层
python3 example.py biren                           # Biren 三层
python3 script/gen_golden.py --device cpu          # 黄金生成
python3 script/check_accuracy.py --impl native --device cuda:6
python3 script/check_accuracy.py --profile mlu590 --impl native
python3 script/check_accuracy.py --profile biren --impl native
python3 script/bench_perf.py --device cuda:6 --json-out reports/perf.json
```

平台绑定（redispatch 键/注册键/平台分化）见 [PLATFORM.md](PLATFORM.md)；
完整验证矩阵与证据见 [REPORT.md](REPORT.md)。
