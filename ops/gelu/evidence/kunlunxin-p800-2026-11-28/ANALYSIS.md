# GELU tanh XPU 规避修复与复测（2026-11-28）

> [!IMPORTANT]
> 本目录是从 PR #77 迁入 PR #68 的只读历史证据归档。它用于补充边界形状、
> forward C1 和 72 项隔离进程性能方法，不验证 PR #68 当前
> `kernel/p800_kunlunxin.py`。归档来源为 PR #77 最终提交
> `e1793c579ccaf12ab44b6bc8d16e6681fd7589b1`；原始日志、JSON 与 manifest
> 保持原样。PR #68 继续作为唯一实现主线，未迁入 #77 的 kernel、register
> 或 profile 路由。

> 代码提交：`9c1b3b4ed1958060f38ae1b73e02cedc9b3e542a`。测试仅暴露
> 空闲物理 XPU 1，在容器内映射为 `cuda:0`；未使用正被其他任务占用的 XPU 2。

> 2026-12-04 多平台同步：以上提交作为 P800 修复来源，代码已迁移到
> 最新 `upstream/main@dd4aece` 的现有 thead-ppu GELU 目录。同步后首次
> 在物理 XPU 0 复测遇到设备运行时 error 299 / NOC idle timeout；同一代码
> 在空闲物理 XPU 2 完整三层通过，故保留两份日志并以 XPU 2 结果验收。

## 1. 问题与责任边界

主仓库 `known-issues.md` 第 13 条说明了两个不同层次：

1. FlagGems 4.2 的 XPU libdevice 将 fp32 `tanh` 链接到 `Unsupported`；
2. 升级 5.0 可修复随机输入上的链接/运行问题，但该随机烟测不覆盖饱和值域。

本次在当前 FlagGems 5.0 栈复现到：直接 `flag_gems.gelu(...,
approximate="tanh")` 对有限大值 `±20/±100` 和 `+inf` 仍可能返回 NaN。
这是外部 FlagGems/xtriton 基线行为，不能在 FlagOS-OP 内替代上游修复。

原自研实现虽然用 `[-10,10]` 钳制避开了有限大值 NaN，但仍调用同一
`tl_extra_shim.tanh`，没有落实 #13 推荐的独立规避；P800 pointwise 后端
还在完成 fp32 转换后用原始 `x` 计算了部分中间表达式。

## 2. 修复

- 通用 Triton 与 P800 `pointwise_dynamic` 两条 tanh 路径均移除
  `tl_extra_shim.tanh`；
- 改用 `1 - 2 / (exp(2·inner) + 1)`，避免正大值处 `(inf-inf)/(inf+inf)`；
- P800 后端的 `inner` 与最终乘法全程使用 `x_fp32`；
- 特殊值测试新增有限输入必须全为有限值，以及 Inf mask 与 ATen 参考一致；
- 新增 CPU 源码契约测试，防止重新引入 XPU tanh shim 或丢失 fp32 中间精度。

ATen 当前语义为：有限 `±20/±100` 返回有限值，`+inf -> +inf`，
`-inf -> NaN`，输入 NaN 继续返回 NaN。这里不把 `-inf` 强行改成数学极限 0，
以保持 `aten::gelu(..., approximate="tanh")` 的现有语义。

## 3. 当前结果

| 项目 | 结果 |
|---|---|
| CPU 契约与仓库单测 | PASS，98 项 |
| kernel | PASS，148 例、19 shape、3 dtype、2 mode；max abs `6.104e-05` |
| A1 op | PASS，10 个有效组合、共拦截 14 次 |
| C1 | PASS，3 dtype × 2 mode，6/6 命中且输出一致 |
| Triton 黄金 | PASS，360/360；最差 abs `1.221e-04` |
| 性能矩阵 | 完成，72/72，每组合独立子进程、20+100 |
| dispatch | none 增量 `10.743 μs`（21.1%）；tanh 增量 `9.685 μs`（18.0%） |
| 最新上游同步复测 | XPU 2 三层 PASS；kernel 148、op 14、C1 6/6 |
| 最新上游黄金脚本 | forward 108/108 PASS；6 项 Inf observed；36 项 backward 按 P800 forward 范围跳过 |

`2048×2048` 上，当前自研/原生比值：

- exact：`0.724–0.738×`；
- tanh：`0.597–0.663×`，即自研约快 `1.51–1.67×`；
- tanh 相对 FlagGems 为 `0.214–0.278×`。

小尺寸仍受约 52–56 μs 的固定启动开销影响，不声明全面加速。

## 4. 证据入口

- [仓库单测 98/98](unit.log)
- [同步后三层（XPU 2，PASS）](three_level_sync_xpu2_2026-12-04.log)
- [同步后黄金（XPU 2，forward 108/108）](golden_sync_xpu2_2026-12-04.log)
- [XPU 0 运行时故障日志](three_level_sync_2026-12-04.log)
- [kernel 独立回归](kernel_level.log)
- [标准三层入口](three_level.log)
- [Triton 黄金回归](golden_triton.log)
- [72 项性能日志](bench_matrix.log)
- [72 项性能 JSON](bench_matrix.json)
- [none dispatch](dispatch_none.log)
- [tanh dispatch](dispatch_tanh.log)
- [机器清单与 SHA-256](manifest.json)

首次黄金命令在计算前发现新服务器缺少被 gitignore 的 `index.json`，生成 CPU
黄金后有效回归通过；对应原始日志保留为
`golden_triton.missing-prerequisite.log`。第一次三层命令使用了未登记的临时
profile 名称，在 op 调用前被注册守卫拒绝；改用既有本地别名后的标准三层
入口通过，原始守卫日志保留为 `three_level.unsupported-local-profile.log`。
