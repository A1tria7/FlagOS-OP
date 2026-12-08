# spmm-op: `aten::_sparse_mm` 多平台实现（thead-ppu / p800-kunlunxin）

> 按 FlagOS-OP 算子模板交付（issue #57 / #66）。CSR × dense（torch.sparse.mm 入口;
> Gowalla 训练链路消费位）。
> 平台: thead-ppu（PPU-ZW810E ×16）与 p800-kunlunxin（P800 OAM, XMLIR 伪装 CUDA;
> 5.0 栈 profile `p800-kunlunxin-gems5`）。
> C2 真实引擎证据分别归 thead-ppu-c2 / p800-kunlunxin-gems5 栈 profile 承接
> （Gowalla 训练入口待台账方提供, 现有 Gowalla replica 为 C1 口径）。

## 一页看全

| 项 | 值 |
|---|---|
| 算子 | `aten::_sparse_mm` |
| 平台 | thead-ppu（PPU-ZW810E; torch 2.10.0 / triton 3.6.0）· p800-kunlunxin（P800 OAM; torch 2.9.0+cu129 / torch_xmlir 1.0.0.1 / FlagGems 5.0.0） |
| 路线 | A1 · index_add 组合自建 |
| 生产实现 | index_add 组合自建（COO gather + fp32 累加; COO 组合反向）; p800 加累加分块（`SPMM_P800_CHUNK_ELEMS`） |
| 关键结论 | 两平台原生均不可用（thead: cusparse 缺口+abort; p800: cusparseCreate 全 dtype 失败）→ 自建；黄金 worst p800 3.9e-3 rel；GCN 消费 10 次（p800）+ Gowalla replica 双跑 loss 轨迹一致 |
| 验证 | p800 三层全绿 + 黄金 24/24 PASS worst=3.906e-03 + framework 消费取证（2026-11-30, 物理 XPU2; thead-ppu 侧 2026-11-25/26） |

## 快速开始

```bash
cd ops/spmm
python3 example.py thead-ppu                       # 三层一键
python3 script/gen_golden.py --device cpu          # 黄金生成
python3 script/check_accuracy.py --impl native --device cuda:6
python3 script/bench_perf.py --device cuda:6 --json-out reports/perf.json
```

平台绑定（两平台的注册键/原生缺口/分块/Gowalla 状态）见 [PLATFORM.md](PLATFORM.md)；
多平台合并流程见 [MERGE.md](MERGE.md)；完整验证矩阵与证据见 [REPORT.md](REPORT.md)。

## p800-kunlunxin 快速开始

```bash
cd ops/spmm
python3 example.py p800-kunlunxin                   # 三层一键（cuda:1 = 物理 XPU2）
python3 script/check_accuracy.py --profile p800-kunlunxin --device cuda:1
python3 script/bench_perf.py --profile p800-kunlunxin --json-out reports/perf_spmm_p800-kunlunxin.json
```

以下命令复现 P800 验收使用的三组训练步。每次运行的结果写入临时目录。

```bash
run_dir=$(mktemp -d)
python3 script/gowalla_replica.py --profile p800-kunlunxin --density 0.004 --mode baseline --json-out "$run_dir/base.json"
python3 script/gowalla_replica.py --profile p800-kunlunxin --density 0.004 --mode injected --chunk-elems 67108864 --json-out "$run_dir/chunked.json"
python3 script/gowalla_replica.py --profile p800-kunlunxin --density 0.004 --mode injected --chunk-elems 0 --json-out "$run_dir/full.json"
python3 script/gowalla_compare.py --base "$run_dir/base.json" --inj-chunked "$run_dir/chunked.json" --inj-full "$run_dir/full.json"
```
