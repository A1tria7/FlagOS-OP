# 性能分册: matmul（多平台，更新至 2026-12-09）

## 测量口径

warmup 20 + iters ≤100（known-issues #10 分配器陷阱: 不用长循环）·
计时区段前后 synchronize · 多用例独立口径 · 数字可由
`script/bench_perf.py` 复现（JSON: reports/perf_*.json）。

## 结果（原始 JSON 为准）

```
{"M": 4096, "K": 4096, "N": 4096, "native_impl_ms": 1.0394, "native_impl_TFLOPS": 132.22, "native_direct_ms": 1.0391, "native_direct_TFLOPS": 132.26, "reference_ms": 4.2391, "reference_TFLOPS": 32.42}
{"M": 4096, "K": 4096, "N": 4096, "native_impl_ms": 1.0395, "native_impl_TFLOPS": 132.21, "native_direct_ms": 1.0397, "native_direct_TFLOPS": 132.19, "reference_ms": 4.2657, "reference_TFLOPS": 32.22}
{"M": 4096, "K": 4096, "N": 4096, "native_impl_ms": 4.0248, "native_impl_TFLOPS": 34.15, "native_direct_ms": 4.0248, "native_direct_TFLOPS": 34.15, "reference_ms": 4.0247, "reference_TFLOPS": 34.15}
```

## 判读

对照口径详见 reports/perf_*.json; 复现命令见 README。

## 华为昇腾910（2026-12-08）

- 2D FP16 为 `0.066 ms`，原生为 `0.065 ms`。
- 广播用例为 `0.081 ms`，原生为 `0.025 ms`，包含 bmm 展开开销。
- 采用 warmup 10、iters 30 和 `torch.npu.synchronize`；共享卡有扰动。
- 明细见 `reports/perf_matmul_ascend910.json`。

## 昆仑芯 P800 横向对照

`script/bench_perf.py` 在当前 `p800-kunlunxin-gems5` 环境现场生成同一份
种子输入，独立进程分别执行 Native `torch.matmul`、直调自研 Triton 和
语义等价的 FlagGems 前向。CPU FP32 reference 在计时前校验输出和梯度。
Torch 组合实现用于诊断。Native 子进程关闭 A1 和 FlagGems 接管，计时前
检查相关 ATen 算子有无 Python 注册覆盖。

144 条 Native/Triton 样本覆盖 12 类输入、三种 dtype 和前后向。反向只测
dA、dB，Native 复用前向图。每块先预热 20 次，再采样 100 次。每次调用
读回标量，块边界做设备同步，最终取五块均值的中位数。

结果按输入、dtype、方向配对。`speedup_vs_native` 为当轮 `native_ms /
triton_ms`，大于 1 表示 Triton 更快。有有效 FlagGems 数据时，
`speedup_vs_flaggems` 为当轮 `flaggems_ms / triton_ms`。失败的路径保留
错误记录，相应延迟和倍数为 `null`。

FlagGems 5.0 的前向对照使用 `ops.mm`、`ops.bmm`、`ops.dot` 或
`ops.mv`，分别匹配二维、同批三维和向量形态。`vector @ matrix` 通过
`matrix.T @ vector` 调用 `ops.mv`。批广播和反向缺少已验证的等价入口。

2026-12-09 在物理 XPU 5（逻辑 `cuda:1`）实测。PyTorch 2.9.0+cu129、
XMLIR 1.0.0.1、Triton 3.0.0+f69a5406、FlagGems 5.0.0。Native 和 Triton
各完成 72 条。以同一方向逐项 speedup 的中位数计，Triton 前向为
**0.456×**，反向为 **1.035×**。例如规则 FP16 前向 `(128,256) @ (256,192)`
实测 Native 0.04138 ms、Triton 0.09224 ms，speedup 为 0.449×。

FlagGems `ops.dot` 三种 dtype 均通过精度校验并完成计时。其余 30 个
FlagGems 前向尝试遇到编译错误，`mm` 涉及 `SPLIT_K` 或 `uni_sram`，
`bmm` 和 `mv` 分别触发 MLIR 的结果索引和跨 region 断言。

| `[67] @ [67]` 前向 | Native ms | Triton ms | FlagGems ms | Triton 相对 FlagGems |
|---|---:|---:|---:|---:|
| FP32 | 0.03626 | 0.10339 | 0.05428 | 0.525× |
| FP16 | 0.03649 | 0.10307 | 0.08331 | 0.808× |
| BF16 | 0.03855 | 0.10333 | 0.07907 | 0.765× |

最终报告合并本次全量运行与同配置的向量前向补测。向量前向的三条实现
在补测中配对，原始运行哈希随数据保存。[横向实测 JSON](perf_horizontal_p800-kunlunxin-gems5.json)

```bash
ulimit -c 0
CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 python ops/matmul/script/bench_perf.py \
    --profile p800-kunlunxin-gems5 --cpu-affinity 96 --blocks 5 \
    --order-seed 20261212 \
    --json-out ops/matmul/reports/perf_horizontal_p800-kunlunxin-gems5.json
```

## 昆仑芯 P800 纵向回归

`perf_run.py` 采样当前延迟，`perf_compare.py` 用完整 `case_id` 比较同一
实现的历史延迟。中央基线有下列五组，每组分别保留 Native、Triton 两条。

| 用例 | dtype | 方向 | 覆盖路径 |
|---|---|---|---|
| `matrix_regular` | FP16 | 前向 | 规则二维 GEMM |
| `matrix_regular` | FP16 | 反向 | 双输入梯度 |
| `batch_tail` | BF16 | 前向 | 同批矩阵和非整倍数尾块 |
| `batch_broadcast` | BF16 | 反向 | 批维广播与梯度归约 |
| `noncontiguous` | FP32 | 反向 | 转置视图及历史 Native 波动项 |

在独立测试工作树使用同一张卡和 CPU 亲和配置运行。先确认
`results/perf/runs/p800-kunlunxin-gems5/` 只含当轮记录，再读取门禁结果。

```bash
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export FLAGOS_A1_ATEN_INJECT=0 FLAGOS_TEMPLATES_A1_INJECT=0 USE_FLAGGEMS=0
taskset -c 96 python scripts/perf_run.py --device p800-kunlunxin-gems5 --pattern ops.matmul.
python scripts/perf_compare.py --device p800-kunlunxin-gems5
```

采集中央基线时，`perf_run.py` 使用相同配置和 `--update-baseline`。
[Gems 5 中央基线](../../../perf/baselines/p800-kunlunxin-gems5.json)

2026-12-09 在 P800 物理 XPU 5、逻辑 `cuda:1`、CPU 96 上，用主线
`perf_run.py` 分别采样基线和验证轮。每轮均成功记录 10 条，默认门禁为
**10 OK / 0 WARN / 0 FAIL / 0 NEW**。这两轮使用主线每用例 20 次预热、
100 次采样的口径。

| 用例 | Native 基线 → 复验 ms | Triton 基线 → 复验 ms |
|---|---:|---:|
| `matrix_regular.float16.forward` | 0.043 → 0.042 | 0.103 → 0.095 |
| `matrix_regular.float16.backward` | 0.225 → 0.202 | 0.186 → 0.193 |
| `batch_tail.bfloat16.forward` | 0.086 → 0.085 | 0.101 → 0.103 |
| `batch_broadcast.bfloat16.backward` | 0.299 → 0.296 | 0.348 → 0.348 |
| `noncontiguous.float32.backward` | 0.209 → 0.213 | 0.188 → 0.183 |

采集源码来自合并基础 `1fad18715c2f` 上的工作树快照。快照未携带
`.git`，中央脚本记录的 `git_commit` 和 `git_dirty` 为 `null`。
计时入口 `script/perf_common.py` 的 SHA256 为
`2d8a4d39e58b10586fb153df7dd78a5f1920d3d5c3996a1af3a0a80bd577bbb2`，
P800 kernel 的 SHA256 为
`e3e255bf73a14d1440faf692de823750268881eb0b85929660cab9587b42cb04`。
中央基线采集后，`perf_common.py` 增加了横向实验中 FlagGems 的
`dot`/`mv` 适配。Native 和 Triton 的计时路径沿用采集时的实现。

## 昆仑芯 P800 历史全量复测

2026-12-09 · `p800-kunlunxin-gems5` · 物理 XPU 5，`CUDA_VISIBLE_DEVICES=0,1`
下的 `cuda:1`。12 类输入 × 3 dtype × 前后向 × Native/Triton，共 144 条
同口径对照。每条用例独立进程，输入和 CPU 参考在计时前准备。反向计时计算
dA、dB，Native 复用前向图。计时块两端做设备同步，每次调用读回标量以等待完成。

初始两轮每条采集一块，结果为 131 OK、3 WARN、10 FAIL、0 NEW。
首轮逐用例 Triton/Native 延迟比的中位数是前向 2.34 倍、反向 0.96 倍。
十个 FAIL 中九个为 Native，一个为 Triton FP16 前向。两轮全部 144 条均
先通过同一份数值检查。后续使用同一 CPU 核、五块均值取中位数、两轮独立
打乱用例顺序的口径重复采集，用于检验初始门禁中的波动。

### 五块采样的独立复验

本次全量复验使用 `p800-kunlunxin-gems5`。同一节点 NUMA 1 的逻辑 CPU 96
用于两轮，Torch intra/inter-op、OMP、MKL 和 OpenBLAS 均为 1。每进程 5
块，每块 20 预热和 100 次完成调用，取块均值的中位数。两轮各有 144 条
有效结果，用种子 20261209 和 20261210 分别打乱用例次序。项目默认阈值
下为 **143 OK / 1 WARN / 0 FAIL / 0 NEW**。第二轮逐项 Triton/Native
延迟比的中位数为前向 2.22 倍、反向 1.00 倍。

| 原 PR 异常用例（Native） | 类型 | 方向 | 新基线 ms | 独立验证 ms | 新环境判定 |
|---|---|---|---:|---:|---|
| matrix_regular | FP16 | 前向 | 0.039993 | 0.041937 | OK（+4.9%） |
| matrix_vector | FP32 | 反向 | 0.185248 | 0.184930 | OK（−0.2%） |
| noncontiguous | BF16 | 反向 | 0.206729 | 0.205633 | OK（−0.5%） |
| noncontiguous | FP16 | 反向 | 0.203790 | 0.200277 | OK（−1.7%） |
| large_input | FP32 | 反向 | 0.198857 | 0.223322 | OK（+12.3%） |
| vector_matrix | BF16 | 反向 | 0.185956 | 0.183088 | OK（−1.5%） |
| vector_matrix | FP16 | 反向 | 0.182198 | 0.182581 | OK（+0.2%） |
| zero_input | BF16 | 反向 | 0.197189 | 0.199674 | OK（+1.3%） |

以上八项在 Gems 5 的完整验证及三次定向复测均落在 OK 范围。Gems 4.2
的原门禁保留 4 FAIL / 4 WARN，逐项根因和旧栈修复仍待确认。全量初始值、
复验值、每块测量和原始数据哈希收录在算子报告内。
[全量复验数据](perf_matmul_p800-kunlunxin-gems5.json) ·
[旧栈原始基线](performance_xpu2_v1/baseline.json)

### 唯一 WARN 与后续跟踪

`noncontiguous.float32.backward.native` 的输入为转置视图 `(65,37)`
与连续 `(37,29)`，测 dA 和 dB。完整验证的中位耗时由 0.207668 ms
升至 0.261146 ms（+25.8%）。第二轮五块分布为 0.204–0.299 ms，
足以触发单次回归告警。新开独立进程三次复测为 0.203548、0.203106、
0.202053 ms。每轮数值通过。原门禁中的 WARN 保留。

对同一原生反向图交替试验，GC 开启且 autograd 多线程开启时的七块中位数
为 0.202717 ms，关闭 autograd 多线程后为 0.175187 ms。单独关闭 GC 的
中位数为 0.203643 ms。实验定位到 autograd 调度配置会影响该短用例的
绝对耗时，未再触发完整轮中的 +25.8%。告警的具体触发条件仍待剖析。

待登记 issue《P800 Gems5 非连续 FP32 native Matmul 反向延迟波动》。
影响当前为该输入的 Native 回归判定。后续在完整轮保留慢块的 autograd
worker 调度和 XMLIR BMM 时间线，区分反向执行、设备同步与标量读回时段。
在冻结基线下重跑，记下实际偏差和命中路径。

定向复测使用 `bench_perf.py --pattern noncontiguous.float32.backward.native`，
分别使用种子 20261211、20261212、20261213。完整轮的 CPU 96 与逻辑卡 1
按该节点记录。

### 历史 A1 分发开销与 FlagGems 探针

二维 `(63,127) @ (127,65)`，输入需要梯度，三条路径分别为 Native、直接
Triton 和 A1。每条路径预热 20 次、采样 100 次，表中为中位延迟。

| dtype | Native ms | 直接 Triton ms | A1 ms | A1 − 直调 ms |
|---|---:|---:|---:|---:|
| FP32 | 0.047220 | 0.102595 | 0.138402 | 0.035807 |
| FP16 | 0.048080 | 0.103445 | 0.135081 | 0.031636 |
| BF16 | 0.048905 | 0.102405 | 0.134142 | 0.031737 |

这一差值包含注册 wrapper 与 Autograd 包装。FlagGems 5.0 的
`ops.mm` 在三种 dtype 均报不认识 `SPLIT_K`。同批 3D 的 `ops.bmm`
在三种 dtype 的独立子进程中均触发 MLIR `getOpResultImpl` 断言，
因此这两条对照路径缺少有效延迟。详细数据来自 `script/bench_dispatch.py`
及 `script/bench_perf.py --impl flaggems`。

[C2 与功能实测](p800-kunlunxin.md) · [历史 4 FAIL / 4 WARN](performance_xpu2_v1/gate.md)

## 寒武纪 MLU590

兼容性环境建立 12 个非空 shape × FP32/FP16/BF16 × 前后向 ×
自研/原生，共 144 条独立进程记录：

| dtype | 方向 | 自研范围 ms | 原生范围 ms | 自研/原生几何平均 |
|---|---|---:|---:|---:|
| float32 | 前向 | 0.235–0.309 | 0.041–0.097 | 5.28x |
| float32 | 反向 | 0.477–0.694 | 0.173–0.287 | 2.49x |
| float16 | 前向 | 0.237–0.312 | 0.040–0.098 | 5.31x |
| float16 | 反向 | 0.479–0.695 | 0.171–0.306 | 2.46x |
| bfloat16 | 前向 | 0.235–0.307 | 0.041–0.099 | 5.14x |
| bfloat16 | 反向 | 0.480–0.700 | 0.174–0.306 | 2.45x |

该记录是兼容性基线，锁定环境和独立复跑仍待完成。

## 壁仞 Biren166M

原 C1 环境建立 12 个非空 shape × FP32/BF16 × 前后向，共 48 条初始记录。
BF16 `63×127 @ 127×65` 的 native / direct / A1 中位数为
`0.266696 / 0.380200 / 0.395256 ms`。

2026-12-09 在物理卡 3、torch_br `1.11.0.20800+br1xx` 上对原 48 条
基线做独立复跑：`48/48` 成功、`0` 跳过，所有用例计时前精度检查通过，
最大检查误差 `7.0e-3`。同一卡为共享设备，测量不做优化结论。

首轮逐条比较为 **1 FAIL / 12 WARN / 0 NEW**。唯一 FAIL 是
`zero_input.float32.backward`：基线 `0.796 ms`，首轮 `1.080 ms`
（`+35.8%`）。该用例隔离子进程连续复测三次，结果为
`0.974 / 0.980 / 0.980 ms`（`+22.3% / +23.1% / +23.1%`），
都降为 WARN，未再出现 FAIL。最终门禁为
**0 FAIL / 13 WARN / 0 NEW / 共 48 条**。

13 条 WARN 的涨幅范围为 `+20.2%` 至 `+26.8%`；除批尾 BF16 前向和
非连续输入前向外，其余集中在反向。当前未做 profiler 分解，不能把
差异归因于 wrapper、运行时初始化或 kernel 本体，也不能据此宣称优化
收益。原始两轮 JSON、首轮比较和三次定向复测已保留在本次实测容器；
入库归档与 PR 整理留待后续，本页先登记可复核的汇总结果。
