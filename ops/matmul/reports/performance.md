# Matmul 性能分册

[PPU 主线报告](#ppu) · [P800 Gems 5 报告](#p800)

PPU 历史基准的完整 9 组数据及采集参数见 [原始 JSON](perf_matmul_thead-ppu.json)。

<a id="ppu"></a>
## PPU

### 性能分册: matmul（2026-11-25/26, 真机 卡 6）

#### 测量口径

warmup 20 + iters ≤100（known-issues #10 分配器陷阱: 不用长循环）·
计时区段前后 synchronize · 多用例独立口径 · 数字可由
`script/bench_perf.py` 复现（JSON: reports/perf_*.json）。

#### 结果（原始 JSON 为准）

```
{"M": 4096, "K": 4096, "N": 4096, "native_impl_ms": 1.0394, "native_impl_TFLOPS": 132.22, "native_direct_ms": 1.0391, "native_direct_TFLOPS": 132.26, "reference_ms": 4.2391, "reference_TFLOPS": 32.42}
{"M": 4096, "K": 4096, "N": 4096, "native_impl_ms": 1.0395, "native_impl_TFLOPS": 132.21, "native_direct_ms": 1.0397, "native_direct_TFLOPS": 132.19, "reference_ms": 4.2657, "reference_TFLOPS": 32.22}
{"M": 4096, "K": 4096, "N": 4096, "native_impl_ms": 4.0248, "native_impl_TFLOPS": 34.15, "native_direct_ms": 4.0248, "native_direct_TFLOPS": 34.15, "reference_ms": 4.0247, "reference_TFLOPS": 34.15}
```

#### 判读

对照口径详见 reports/perf_*.json; 复现命令见 README。

<a id="p800"></a>
## P800

### 1. 测试环境

| 数据集 | 设备与 profile | 采集身份 |
|---|---|---|
| P800 Gems 5 横向、分发和早期完整回归 | 物理 XPU 5 / `/dev/xpu7`，可见 `0,1` 下的 `cuda:1`，CPU 96 用于绑核采样 | 2026-12-09，`1fad187` 上的实验快照。JSON 保留源码或快照指纹 |
| P800 Gems 5 最终中央门禁及定向诊断 | 相同 profile、物理卡和 CPU 96 | 2026-12-09，干净检出 `b0f581b61aa4d0d55a224c643d80df8793911a68` |
| P800 Gems 4.2 历史完整轮 | 物理 XPU 2，可见 `1,2` 下的 `cuda:1`，`p800-kunlunxin` | 2026-10-14，`XMLIR_MATMUL_FAST_MODE=0`，采集时工作树身份见归档 |

Gems 5 使用 PyTorch 2.9.0+cu129、XMLIR 1.0.0.1、Triton 3.0.0+f69a5406、
FlagGems 5.0.0。主机驱动 5.0.21.47，固件 1.0.2.51.2.9。物理卡、容器可见号
和逻辑号按采集记录标注。 [开发环境](development.md) · [Gems 5 实测环境](p800-kunlunxin.md) · [Gems 4.2 归档](performance_xpu2_v1/README.md)

### 2. 计时协议

| 试验 | 计时和对照口径 |
|---|---|
| P800 横向 | 每个用例和实现独立进程，CPU 固定种子，在计时外准备输入及校验精度。每块预热 20 次、采样 100 次，块边界同步，每次调用读回结果，报告五个块均值的中位数 |
| P800 分发 | 相同 BF16/FP16/FP32 用例，Native、Triton 直调、A1 各用独立进程。预热 20 次、采样 100 次，每次读回一个值，取单次延迟中位数 |
| P800 纵向 | 中央门禁按项目默认单块 20+100 采集，固定 case ID、profile 和基线。历史 144 条全量另有五块协议独立复验 |

P800 Native 对照关闭 A1 和 FlagGems 接管并检查相关 ATen Python 注册。
反向计时计算并读回 dA、dB，Native 在计时外准备前向图。横向 speedup 按
`Native / Triton` 或 `FlagGems / Triton` 计算，大于 1 表示 Triton 更快。
精度代价列为各路径相对同一 CPU 参考的判卷误差。纵向变化率为
`当前延迟 / 基线延迟 − 1`，正值表示变慢。项目阈值为慢超过 20% 记 WARN，
慢超过 30% 记 FAIL。 [性能验收口径](../../../docs/acceptance.md#performance) · [门禁规则](../../../docs/performance-regression.md) · [精度定义](accuracy.md)

### 3. P800 横向性能

12 类输入 × 3 dtype × 前后向形成 72 个配对用例，Native 和 Triton 各有 72 条
实测。前向 Native/Triton speedup 中位数为 `0.456×`（0/36 超过 1），反向为
`1.035×`（19/36 超过 1）。以下为代表性样本，全量延迟、误差、种子和块均值
见 JSON。向量前向取同配置补测，保留两次采样的来源指纹。 [完整横向数据](perf_horizontal_p800-kunlunxin-gems5.json)

| 用例 / dtype / 方向 | Native ms | Triton ms | FlagGems ms | Native / Triton | FlagGems / Triton | 精度代价（Native / Triton / FlagGems） |
| --- | --- | --- | --- | --- | --- | --- |
| `matrix_regular.float16.forward` | 0.041383 | 0.092237 | — | 0.449× | — | 1.177e-04 / 1.177e-04 / — |
| `dot.float32.forward` | 0.036258 | 0.103393 | 0.054278 | 0.351× | 0.525× | 2.130e-07 / 4.397e-04 / 1.065e-07 |
| `dot.float16.forward` | 0.036491 | 0.103074 | 0.083313 | 0.354× | 0.808× | 0 / 0 / 0 |
| `dot.bfloat16.forward` | 0.038553 | 0.103328 | 0.079067 | 0.373× | 0.765× | 0 / 5.780e-03 / 0 |
| `batch_broadcast.bfloat16.backward` | 0.294450 | 0.332811 | — | 0.885× | — | 5.236e-03 / 6.667e-03 / — |
| `noncontiguous.float32.backward` | 0.207119 | 0.186303 | — | 1.112× | — | 4.910e-07 / 8.126e-04 / — |

FlagGems 可计时的 3 个样本均为 `dot` 前向。二维 `mm`、同批 `bmm` 与
`mv`（含向量左乘的转置适配）在其余 30 次尝试遇到编译错误，包括 `SPLIT_K`、`uni_sram`、
MLIR 结果索引或跨 region 断言。批广播与反向缺少已验证的同语义入口，
对应表格留空。 [FlagGems 尝试记录](perf_horizontal_p800-kunlunxin-gems5.json)

### 4. P800 分发开销

Gems 5 历史采样形状为 `(63,127) @ (127,65)`，输入开启梯度，计时为前向。
A1 与直调差值包含注册回调及 Autograd 封装。误差相对同输入 Native 前向。
[分发采样与 p20/p80](perf_matmul_p800-kunlunxin-gems5.json)

| dtype | Native ms | Triton 直调 ms | A1 ms | A1 − 直调 ms | A1 误差 |
| --- | --- | --- | --- | --- | --- |
| float32 | 0.047220 | 0.102595 | 0.138402 | 0.035807 | 7.483e-04 |
| float16 | 0.048080 | 0.103445 | 0.135081 | 0.031636 | 0 |
| bfloat16 | 0.048905 | 0.102405 | 0.134142 | 0.031737 | 5.714e-03 |

### 5. P800 最终中央门禁（10 条）

默认采样协议下，最终结果为 **10 OK / 0 WARN / 0 FAIL / 0 NEW**。每条复测记录
包含完整 Git SHA 和 `git_dirty=false`。冻结基线的 SHA256 随证据保存，基线早期
采样时的源码快照未带 `.git`，所以其 Git 字段为 `null`。 [最终原始记录](final_validation_p800-kunlunxin-gems5.json) · [入库基线](../../../perf/baselines/p800-kunlunxin-gems5.json)

| case ID | 基线 ms | 当前 ms | 变化率 | 判定 |
| --- | --- | --- | --- | --- |
| `ops.matmul.batch_broadcast.bfloat16.backward.native` | 0.298680 | 0.297692 | -0.33% | OK |
| `ops.matmul.batch_broadcast.bfloat16.backward.triton` | 0.348307 | 0.329329 | -5.45% | OK |
| `ops.matmul.batch_tail.bfloat16.forward.native` | 0.085587 | 0.085806 | +0.26% | OK |
| `ops.matmul.batch_tail.bfloat16.forward.triton` | 0.100750 | 0.099506 | -1.23% | OK |
| `ops.matmul.matrix_regular.float16.backward.native` | 0.224758 | 0.218136 | -2.95% | OK |
| `ops.matmul.matrix_regular.float16.backward.triton` | 0.186274 | 0.184730 | -0.83% | OK |
| `ops.matmul.matrix_regular.float16.forward.native` | 0.042663 | 0.043273 | +1.43% | OK |
| `ops.matmul.matrix_regular.float16.forward.triton` | 0.103123 | 0.100846 | -2.21% | OK |
| `ops.matmul.noncontiguous.float32.backward.native` | 0.208746 | 0.227830 | +9.14% | OK |
| `ops.matmul.noncontiguous.float32.backward.triton` | 0.187834 | 0.190353 | +1.34% | OK |

### 6. P800 Gems 5 历史完整回归（144 条）

同环境的完整矩阵为 12 类输入 × 3 dtype × 前后向 × 两实现。早期双轮单块结果
为 131 OK / 3 WARN / 10 FAIL，其中 9 个 FAIL 来自 Native。之后每例取五块，
同一 CPU 96 绑核、每项线程参数为 1，并按种子 20261209 和 20261210 分别打乱
两轮用例，复验为 **143 OK / 1 WARN / 0 FAIL**。五块复验轮的 Native/Triton
逐项 speedup 中位数为前向 0.451×、反向 1.004×。全量 JSON 保存 144 个
case ID 的基线、当前值、变化率、判定、块均值和源码指纹。
[完整 144 条复验](perf_matmul_p800-kunlunxin-gems5.json)

唯一 WARN 如下。这里的“当前”指该历史复验轮。

| case ID | 基线 ms | 当前 ms | 变化率 | 判定 |
| --- | --- | --- | --- | --- |
| `ops.matmul.noncontiguous.float32.backward.native` | 0.207668 | 0.261146 | +25.75% | WARN |

### 7. 历史异常及遗留问题

#### Gems 4.2 的 4 FAIL / 4 WARN

原归档在物理 XPU 2 分别采集 144 条基线与复验，全部 8 个超阈值项来自
PyTorch/XMLIR Native。原完整判定仍为 136 OK / 4 WARN / 4 FAIL。以下“当前”
指 4.2 原复验轮，同 case 在 Gems 5 的诊断轮及三次定向复测均为 OK，
4.2 逐项根因和修复待确认。 [旧栈判定](performance_xpu2_v1/gate.md) · [旧栈追加复核](performance_xpu2_v1/README.md)

| case ID | 基线 ms | 当前 ms | 变化率 | 判定 | Gems 5 五块基线 → 复验 ms（同 profile） |
| --- | --- | --- | --- | --- | --- |
| `ops.matmul.large_input.float32.backward.native` | 0.193877 | 0.246784 | +27.29% | WARN | 0.198857 → 0.223322 |
| `ops.matmul.matrix_regular.float16.forward.native` | 0.041121 | 0.056796 | +38.12% | FAIL | 0.039993 → 0.041937 |
| `ops.matmul.matrix_vector.float32.backward.native` | 0.150817 | 0.221842 | +47.09% | FAIL | 0.185248 → 0.184930 |
| `ops.matmul.noncontiguous.bfloat16.backward.native` | 0.195719 | 0.266999 | +36.42% | FAIL | 0.206729 → 0.205633 |
| `ops.matmul.noncontiguous.float16.backward.native` | 0.165623 | 0.234561 | +41.62% | FAIL | 0.203790 → 0.200277 |
| `ops.matmul.vector_matrix.bfloat16.backward.native` | 0.167057 | 0.210679 | +26.11% | WARN | 0.185956 → 0.183088 |
| `ops.matmul.vector_matrix.float16.backward.native` | 0.204462 | 0.251251 | +22.88% | WARN | 0.182198 → 0.182581 |
| `ops.matmul.zero_input.bfloat16.backward.native` | 0.178073 | 0.228168 | +28.13% | WARN | 0.197189 → 0.199674 |

#### Gems 5 的非连续 Native FP32 反向 WARN

`noncontiguous.float32.backward.native` 的输入为转置 `(65,37)` 和连续
`(37,29)`。历史五块复验的块均值范围为 `0.204212–0.298831 ms`，独立进程
三次定向复测分别为 `0.203548 / 0.203106 / 0.202053 ms`，各次精度通过。
早期交替诊断中，GC 开启时，autograd 多线程开启与关闭的七块中位数为
`0.202717 / 0.175187 ms`。仅关闭 GC 为 `0.203643 ms`。
[历史诊断与块数据](perf_matmul_p800-kunlunxin-gems5.json)

在最终源码上，以相同种子、CPU 绑核及独立进程做九块定向采样。单线程
autograd 的中位延迟比默认组低 `13.3%`，两组最大判卷误差同为 `4.91e-7`。
开关作用域为 Native 反向的对照采样，退出采样区间恢复。历史 WARN 的
触发条件待确认，冻结中央门禁中的同用例本次为 `+9.14%`、OK。
[最终诊断原始数据](final_validation_p800-kunlunxin-gems5.json)

| 采样方式 | 块均值中位数 ms | 最小块均值 ms | 最大块均值 ms | 最大判卷误差 |
| --- | --- | --- | --- | --- |
| 默认 | 0.205687 | 0.204835 | 0.210242 | 4.910e-07 |
| 单线程 autograd | 0.178329 | 0.177104 | 0.183271 | 4.910e-07 |

### 8. 复现命令

以下从仓库根目录执行。先按报告确认目标环境及卡号，结果写入独立目录。
中央复验使用只含本轮记录的工作树。

```bash
# P800 横向
ulimit -c 0
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export FLAGOS_A1_ATEN_INJECT=0 FLAGOS_TEMPLATES_A1_INJECT=0 USE_FLAGGEMS=0
python3 ops/matmul/script/bench_perf.py --profile p800-kunlunxin-gems5 \
  --cpu-affinity 96 --blocks 5 --order-seed 20261212 --json-out /path/to/p800-horizontal.json

# P800 分发
for dtype in float32 float16 bfloat16; do
  python3 ops/matmul/script/bench_dispatch.py --device p800-kunlunxin-gems5 \
    --shape 63 127 65 --dtype "$dtype" --json-out "/path/to/dispatch-$dtype.json"
done

# P800 中央门禁
taskset -c 96 python3 scripts/perf_run.py --device p800-kunlunxin-gems5 --pattern ops.matmul.
python3 scripts/perf_compare.py --device p800-kunlunxin-gems5

# P800 Native 反向诊断。保留默认组，并用单线程开关另采一组。
python3 ops/matmul/script/bench_perf.py --profile p800-kunlunxin-gems5 \
  --cpu-affinity 96 --blocks 9 --pattern noncontiguous.float32.backward.native \
  --impl native --json-out /path/to/native-backward.json
```

单线程诊断追加 `--native-backward-single-thread`，结果写入另一文件。
Gems 5 历史 144 条完整对比可直接用归档中每条的双轮延迟按原阈值复核。
4.2 的原始基线与采集身份见 [XPU 2 归档](performance_xpu2_v1/README.md)。
