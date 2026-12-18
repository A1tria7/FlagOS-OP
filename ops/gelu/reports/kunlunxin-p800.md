# aten.gelu 昆仑芯 P800 平台报告

> wt-2026-12-04-fix · wt <liyanze1560495@hotmail.com>

## 当前实现（PR #68）

P800 默认使用 native。设置 `GELU_P800_IMPL=triton` 可显式启用自研 Triton。
在 `p800-kunlunxin-gems5` 环境中，前向与反向均有独立精度记录，
端到端验证范围为 C1 小型 FFN，未验证真实 vLLM C2。

- [黄金校验与 C1 样例](test-report.md)中，native 通过 143/144 项，保留
  BF16 反向 `tanh` 的 1 ULP 特例。自研 Triton 通过 144/144 项。
- [2026-12-17 的 72 项前向计时](performance.md#p800-results)中，native
  在 24 组输入上均快于自研 Triton。三种实现中，native 在 21 组延迟最低，
  FlagGems 5.0.0 在 `2048×2048` 的三个 `none` 组合中延迟最低。
- [原始数据](perf_gelu_p800-pr77-shapes.json)与[环境及哈希](../evidence/kunlunxin-p800-2026-12-17/manifest.json)
  对应提交 `0604326`。文件名中的 `pr77` 指复用的测试矩阵。

<a id="pr77-history"></a>

## 历史交叉验证（PR #77）

以下材料来自 PR #77 的源分支 `e1793c579ccaf12ab44b6bc8d16e6681fd7589b1`
及各次测试提交，仅覆盖当时的前向实现。该版本的时延和支持范围仅适用于
下列历史结果。[迁移说明](pr77-migration.md)记录了归档内容及来源。

### 实现

- 路线：A1 / Triton（FlagGems `pointwise_dynamic`）。
- 范围：`aten::gelu` forward，`approximate=none/tanh`。
- dtype：float16、bfloat16、float32。
- 修复：按 known-issues 第 13 条移除 XPU tanh shim，使用
  `1-2/(exp(2*inner)+1)`，全程 fp32 中间量。

### 环境

P800 OAM 96 GiB；PyTorch 2.9.0、Triton 3.0.0、FlagGems 5.0.0、
XPU-RT 5.0.21。2026-11-28 复测仅暴露物理 XPU 1 为 `cuda:0`。

### 结果

| 项目 | 结果 |
|---|---|
| 仓库单测 | 98/98 PASS（修复提交环境） |
| kernel | 148 例 PASS；max abs `6.104e-05` |
| A1 op | 10 个有效组合；共拦截 14 次 |
| C1 | 3 dtype × 2 mode，6/6 PASS |
| forward 黄金 | 360/360 PASS；最差 abs `1.221e-04` |
| 性能矩阵 | 72/72；每组合独立进程、warmup 20、iters 100 |

最新上游提交门禁另有 257 项 unit、`evidence_check.py`、索引生成检查和
24 个算子包态导入通过。`ops/test_packaging.py` 的后半段硬编码 NPU
设备消费，在 P800 镜像中因无 `torch_npu` 无法执行，未记为 PASS。

2048×2048 上，exact 自研/原生为 `0.724–0.738×`；tanh 为
`0.597–0.663×`，即快约 `1.51–1.67×`。小尺寸受约 52–56 μs
启动开销影响，不声明全面优于原生。

有限 `±20/±100` 修复后均为有限值；特殊值保持 ATen 当前语义：
`+inf -> +inf`、`-inf -> NaN`、NaN 传播。直接 FlagGems 5.0 基线在
当前栈饱和值域仍可能产生 NaN，因此其性能仅作实现分析。

原始日志、性能 JSON、机器信息与哈希见
[`evidence/kunlunxin-p800-2026-11-28`](../evidence/kunlunxin-p800-2026-11-28/ANALYSIS.md)。

同步到 `upstream/main@dd4aece` 后，最新上游黄金脚本在物理 XPU 2 上
forward `108/108` PASS，6 项 Inf 仅观察，36 项 backward 因 #77
仅交付 forward 而明确跳过。完整三层仍为 kernel 148 / op 14 / C1 6/6。
物理 XPU 0 的首次尝试发生 error 299 / NOC idle timeout，失败日志也已
保留，未将其误记为代码精度失败。

历史样例未覆盖其他五个平台或长时并发压力。各平台的验证范围见
[平台说明](../PLATFORM.md)。
