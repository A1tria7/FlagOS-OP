# matmul-op · `aten::matmul`

> 按 FlagOS-OP 算子模板交付（issue #55）。通用矩阵乘（台账 41,595 次/285 模型; 公共骨架, PPU 首交付）。
> 平台实测覆盖 thead-ppu、p800-kunlunxin-gems5、mlu590 与 biren。
> 各平台证据范围见 REPORT。

[MLU590 复验记录](reports/cambricon.md) · [精简证据](reports/cambricon_evidence/mlu590_pr82.json)

寒武纪现有证据为 C1。设备上下文调整前，直调、A1、原生各通过 216 组黄金和双输入梯度检查。
候选后端已核实三模式派发。正式 C2 与当前版本全量结果待核对。

## 一页看全

| 项 | 值 |
|---|---|
| 算子 | `aten::matmul` |
| 平台 | thead-ppu / p800-kunlunxin-gems5 / mlu590 / biren |
| 路线 | A1 · PPU/Biren 原生 / P800/MLU Triton |
| 实现 | platform backend 路由 + 公共形状/反向规则 |
| PPU 历史结果 | 8 形态×3 dtype 5e-2 rel 内；132 TFLOPS；分形态反向 grad diff=0 |
| PPU 历史验证 | 三层全绿 + 黄金 native: matmul: native @ cuda:6 30 / 30 PASS, worst=7.692e-03 + framework 消费取证（2026-11-25/26） |

壁仞 `biren-c2-vllm` 的固定 Gemma3n 在单卡真实生成中取得 48 次有效模型命中，待复审。
在仓库根目录用 CPU [复算三跑证据](reports/biren_evidence/pr82/c2.json) 并验证 16 个反例。

```bash
python3 ops/matmul/test/biren_replay.py ops/matmul/reports/biren_evidence/pr82/brc205.zip --negative
```

## 快速开始

```bash
cd ops/matmul
python3 example.py cpu                             # CPU 包化、后端选择和 Torch 组合回归
python3 example.py thead-ppu                       # PPU 三层
python3 example.py p800-kunlunxin-gems5             # P800 三层
python3 example.py mlu590                           # MLU 三层
python3 example.py biren                            # Biren 三层
python3 script/gen_golden.py --device cpu          # 黄金生成
python3 script/check_accuracy.py --impl native --device cuda:6
python3 script/check_accuracy.py --impl a1-triton --profile p800-kunlunxin-gems5
python3 script/check_accuracy.py --impl backend --profile mlu590 --golden "$GOLDEN"
python3 script/check_accuracy.py --impl a1-backend --profile mlu590 --golden "$GOLDEN"
python3 script/check_accuracy.py --impl a1-backend --profile biren \
  --dtype float32 --dtype bfloat16
python3 script/bench_perf.py --device cuda:6 --json-out reports/perf.json
```

平台绑定（redispatch 键/注册键/平台分化）见 [PLATFORM.md](PLATFORM.md)；
完整验证矩阵与证据见 [REPORT.md](REPORT.md)。

P800 算子脚本可用 `MATMUL_TEST_DEVICE` 指定进程内逻辑设备。现场对照用
`script/bench_perf.py --profile p800-kunlunxin-gems5`。中央回归用仓库的
`scripts/perf_run.py` 和 `scripts/perf_compare.py`，共登记 10 条代表用例。
[性能口径和复现命令](reports/performance.md)

P800 默认从 `AutogradCUDA` 注册，并为 `inference_mode` 附加 `CUDA`。
在仓库根目录运行 `python3 ops/matmul/example.py cpu` 可检查注册生命周期和
C2 审计逻辑。设备上的逐键命中、实际 Triton 启动、五种黄金入口和 Gemma3n
TP=2 复测命令见 [P800 专项报告](reports/p800-kunlunxin.md)。

### PR #82 平台复验

[注册兼容与证据归属](reports/pr-readiness.md) · [壁仞 C1、48 项复测和 C2 复现](reports/biren.md) · [寒武纪分版记录](reports/cambricon.md)
