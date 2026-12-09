# 算子总体报告: matmul（aten::matmul）

> 交付批次: issue #55（平头哥真武 810E, P0/P1-1124 台账）· 2026-11-25/26
> 设备: PPU-ZW810E（真武 810E, 卡 6, ppu-smi 空闲确认） · 环境: flagos-ppu-wt-dev 基座: torch 2.10.0 / triton 3.6.0 / flagtree 0.6.1+ppu3.6（wheel 损坏在册）/ python 3.12.3; 无 flag_gems
> 本页是验证矩阵汇总; 使用入口见 README, 平台绑定见 PLATFORM, 实验数据在 reports/。

## 实现矩阵

| 平台 | 级别 | 文件 | 生产路径 | 状态 |
|---|---|---|---|---|
| thead-ppu | A1 · native 委托 | kernel/backends/thead_ppu.py | 原生委托（分形态组合反向: 2D/ND/广播/1D 全覆盖） | ✅ |
| p800-kunlunxin-gems5 | A1 · Triton | kernel/backends/p800_kunlunxin.py | Triton GEMM + 一阶反向，AutogradCUDA / CUDA | C2 待审阅 |

## 验证矩阵（2026-11-25/26, 真机 卡 6）

| 层级 | 入口 | 结果 |
|---|---|---|
| kernel 层 | `test/kernel_level.py thead-ppu` | ✅ |
| op 层 | `test/op_level.py thead-ppu` | ✅ |
| 应用层 | `test/framework_level.py thead-ppu` | ✅ |
| 黄金 | `script/check_accuracy.py` | native: matmul: native @ cuda:6 30 / 30 PASS, worst=7.692e-03 |
| 性能 | `script/bench_perf.py` | 见 [reports/performance.md](reports/performance.md) |

以上是主线 PPU 历史实测。整合后的 PPU CPU 兼容回归已通过，三层及基键
真机回归待平头哥侧验证。[合并验收状态](reports/pr-readiness.md)

## 证据等级

- 当前: **C2-routing-boundary**（引擎消费在案但非生成阶段完整消费; 真实 vLLM EngineCore 双跑 2026-11-28, thead-ppu-c2
  锁定栈 flagrelease_ppu_vllm024_gems_540:1012, check_env OK; A1 基键
  CUDA 直调注入——inference_mode 下 AutogradCUDA 零命中
  （known-issues #19.3）, 基键直调机制见 kernel/*_ppu_direct 与
  PLATFORM.md）。
- C2 证据（**C2-routing-boundary**, 评审 2026-11-30 第 2 点单列）:
  `reports/e2e_vllm_c2_thead-ppu-c2.json`（双 consumer token 逐位一致;
  生成/探针窗口分开归因——探针命中单列不计生成窗口; 引擎内定向消费
  探针（A1_ENGINE_PROBE_OPS, 真实激活形态, 基线/注入逐位对照; vLLM
  引擎前向无 aten::matmul 自然消费点——注意力经后端路由, 线性层走
  aten::linear）; catalog 本 profile 级别登记 C2-routing-boundary）。
  完整 C2 待模型前向实际消费 aten::matmul 的用例（手工 attention
  consumer, 附 worker 命中与输出对照）。采集脚本
  `scripts/dense_c2_collect.py`。

## 遗留与边界

- inference_mode 下注册零命中（known-issues #19.3, Autograd* 键通病）——
  如实登记为平台边界, 不影响 grad/no_grad 口径拦截。
- 平台分化与绑定结论逐条见 [PLATFORM.md](PLATFORM.md)。


## 昆仑芯 P800（2026-12-09，p800-kunlunxin-gems5）

物理 XPU 5，容器逻辑 `cuda:1`。三层通过。直接 Triton 与 A1 路径各
通过 216/216 组 CPU 黄金前向及双输入梯度，最大归一化误差 7.752e-3。
双键注册覆盖 grad、no_grad、inference_mode。mini-attention 前向、续写和
梯度通过，命中 12 次。 [平台实测](reports/p800-kunlunxin.md)

合并验收进度见 [PR readiness](reports/pr-readiness.md)，各 profile
证据登记见 [catalog](../catalog.yaml)。


`p800-kunlunxin-gems5` 的真实 vLLM C2 复测已通过，维护者审阅待完成。
固定随机权重 Gemma3n 以 TP=2 运行，两个 worker 的模型前向共命中 24 次，
三组 token 一致，3072 个 logprob 的最大绝对差为 0.004652。
[结构化结果](reports/e2e_vllm_c2_p800-kunlunxin-gems5.json) · [运行条件与命令](reports/p800-kunlunxin.md)

`p800-kunlunxin-gems5` 的中央基线覆盖 10 条代表性用例。干净 Git 检出
`b0f581b61aa4d0d55a224c643d80df8793911a68` 独立复测为
**10 OK / 0 WARN / 0 FAIL / 0 NEW**。完整横向实验与历史全量复验收录在性能分册。
[性能结果与复现](reports/performance.md) · [逐键分发与最终门禁数据](reports/final_validation_p800-kunlunxin-gems5.json)
