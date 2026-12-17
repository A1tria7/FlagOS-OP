# aten.gelu 昆仑芯 P800 平台报告

> wt-2026-12-04-fix · wt <liyanze1560495@hotmail.com>

> [!IMPORTANT]
> 本文及其链接的原始证据从 PR #77 迁入，用于 PR #68 的历史交叉验证。
> 证据绑定 PR #77 源分支最终提交 `e1793c579ccaf12ab44b6bc8d16e6681fd7589b1`
> 及文内逐项注明的测试提交，**不等同于对 PR #68 当前
> `kernel/p800_kunlunxin.py` 的复测或验收**。PR #68 的实现、注册、路由和
> 当前验收结论仍以其现有报告为准；本次迁移没有带入 PR #77 的重复
> kernel/register/profile 代码。

## 实现

- 路线：A1 / Triton（FlagGems `pointwise_dynamic`）。
- 范围：`aten::gelu` forward，`approximate=none/tanh`。
- dtype：float16、bfloat16、float32。
- 修复：按 known-issues 第 13 条移除 XPU tanh shim，使用
  `1-2/(exp(2*inner)+1)`，全程 fp32 中间量。

## 环境

P800 OAM 96 GiB；PyTorch 2.9.0、Triton 3.0.0、FlagGems 5.0.0、
XPU-RT 5.0.21。2026-11-28 复测仅暴露物理 XPU 1 为 `cuda:0`。

## 结果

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
forward `108/108` PASS，6 项 Inf 仅观察，36 项 backward 因 P800 当前
仅交付 forward 而明确跳过。完整三层仍为 kernel 148 / op 14 / C1 6/6。
物理 XPU 0 的首次尝试发生 error 299 / NOC idle timeout，失败日志也已
保留，未将其误记为代码精度失败。

## 当前实现性能实测（2026-12-17, PR #68 @ `0604326`）

以上章节均为 PR #77 迁入的历史交叉验证材料。对 **PR #68 当前
`kernel/p800_kunlunxin.py`** 的 72 项性能对照已于 2026-12-17 在 P800
真机完成（issue #64 最后一项实机验收项）：

- native 24/24 有效、几何均值 0.0341 ms；自研 Triton 24/24 达计入标准
  （`measured_impl=triton` + `triton_fwd_hits>0`）、几何均值 0.0818 ms
  （2.40× 慢，**0/24 快于 native**）；已装 FlagGems 5.0.0 24/24 有效、
  2.50×（仅 throughput/none 3/24 快，tanh 路径有 known-issues #13 NaN
  缺陷不参与路由）。
- **路由维持 native 委托默认 + Triton 显式可选（`GELU_P800_IMPL=triton`）**
  ——上文 #77 时代"Triton 快 1.51–1.67×"的结论在当前 #68 实现上不成立
  （实现谱系不同：#77 双行旧口径无命中记录，#68 有逐条
  `triton_fwd_hits`），这正是复审要求对当前实现重测的原因。
- 明细、命令、退出码、环境与文件哈希：
  [evidence/kunlunxin-p800-2026-12-17](../evidence/kunlunxin-p800-2026-12-17/ANALYSIS.md)；
  原始逐条记录：[perf_gelu_p800-pr77-shapes.json](perf_gelu_p800-pr77-shapes.json)。

## 范围边界

当前证据等级为 forward C1；不覆盖 gelu backward、真实 vLLM C2、
其他五个平台或长时并发压力。thead-ppu 的 backward/C2 结论不能外推
到 P800。
