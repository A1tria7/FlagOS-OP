# Matmul 算子总体报告（`aten::matmul`）

[PPU 主线报告](#ppu) · [P800 Gems 5 报告](#p800)

整合 PR 状态为 `PARTIAL`。各平台的复验和审阅状态见 [PR 验收清单](reports/pr-readiness.md) · [使用入口](README.md) · [平台绑定](PLATFORM.md)

<a id="ppu"></a>
## PPU

### 算子总体报告: matmul（aten::matmul）

> 交付批次: issue #55（平头哥真武 810E, P0/P1-1124 台账）· 2026-11-25/26
> 设备: PPU-ZW810E（真武 810E, 卡 6, ppu-smi 空闲确认） · 环境: flagos-ppu-wt-dev 基座: torch 2.10.0 / triton 3.6.0 / flagtree 0.6.1+ppu3.6（wheel 损坏在册）/ python 3.12.3; 无 flag_gems
> 本页是验证矩阵汇总; 使用入口见 README, 平台绑定见 PLATFORM, 实验数据在 reports/。

#### 实现矩阵

| 平台 | 级别 | 文件 | 生产路径 | 状态 |
|---|---|---|---|---|
| thead-ppu | A1 · native 委托 | kernel/thead_ppu.py + kernel/torch_level.py | 原生委托（分形态组合反向: 2D/ND/广播/1D 全覆盖） | ✅ |

#### 验证矩阵（2026-11-25/26, 真机 卡 6）

| 层级 | 入口 | 结果 |
|---|---|---|
| kernel 层 | `test/kernel_level.py thead-ppu` | ✅ |
| op 层 | `test/op_level.py thead-ppu` | ✅ |
| 应用层 | `test/framework_level.py thead-ppu` | ✅ |
| 黄金 | `script/check_accuracy.py` | native: matmul: native @ cuda:6 30 / 30 PASS, worst=7.692e-03 |
| 性能 | `script/bench_perf.py` | 见 [reports/performance.md](reports/performance.md) |

#### 证据等级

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

#### 遗留与边界

- inference_mode 下注册零命中（known-issues #19.3, Autograd* 键通病）——
  如实登记为平台边界, 不影响 grad/no_grad 口径拦截。
- 平台分化与绑定结论逐条见 [PLATFORM.md](PLATFORM.md)。

<a id="p800"></a>
## P800

### 基本信息

| 项目 | 内容 |
|---|---|
| 语义 | 向量、矩阵和批维广播矩阵乘法，前向及一阶反向 |
| 路线 | A1，按设备绑定 `aten::matmul` |
| Profile | `p800-kunlunxin-gems5` |
| 设备 | 昆仑芯 P800，单卡测试使用物理 XPU 5（逻辑 `cuda:1`） |
| 评审状态 | `PARTIAL`（2026-12-09），C2 待维护者审阅 |

### 实现矩阵

| 平台 | 开发级别 | 计算和注册路径 | 验证范围 |
|---|---|---|---|
| P800 Gems 5 | Triton | 动态 K GEMM 和显式一阶反向。常规训练和 `no_grad` 命中 `AutogradCUDA`，`inference_mode` 命中 `CUDA` | 本轮三层 `PASS`，C2 评审 `PARTIAL` |
| 公共对照 | Torch 组合、CPU 参考 | Torch 组合用于判卷和诊断。CPU FP32 计算后转回输入 dtype，生成黄金数据 | P800 Torch 组合黄金 216/216 |

生产代码见 [P800 后端](kernel/backends/p800_kunlunxin.py) · [注册入口](register.py) · [参考实现](reference.py) · [硬件级范围](kernel/hardware_level/README.md)

### 验证矩阵

| 验证项 | P800 Gems 5（2026-12-09） |
|---|---|
| Kernel | `PASS`，72 组前向及双侧梯度，最大判卷误差 `7.752e-3`，两项哨兵通过 |
| Op | `PASS`，双键覆盖 grad、`no_grad`、`inference_mode`，区分注册命中和 Triton launch |
| 应用层 C1 | `PASS`，BF16 mini-attention 基线与注入对拍，注入命中 12 次 |
| 黄金回归 | `PASS`，Triton 直调、A1 Triton、Torch 组合各 216/216。原生对照 207/216 |
| 性能 | `PASS`，最终中央门禁 10 OK / 0 WARN / 0 FAIL / 0 NEW |
| 整合后真机回归 | `PASS`，逐键分发和中央门禁在干净提交 `b0f581b` 复测 |

[测试报告](reports/test-report.md#p800) · [精度分册](reports/accuracy.md#p800) · [最终实测记录](reports/final_validation_p800-kunlunxin-gems5.json)

### 关键指标

| 指标 | 结果 |
|---|---|
| P800 横向性能 | 36 个前向与 36 个反向配对用例，Native/Triton speedup 的中位数分别为 `0.456×` 和 `1.035×` |
| P800 中央门禁 | 独立复测 10 条通过。完整 144 条诊断轮仍保留 `143 OK / 1 WARN / 0 FAIL` |
| P800 C2 | 生成窗口内 24 次 `CUDA → Triton` 模型前向命中，3/3 请求 token 一致，最大 logprob 差 `0.004652` |

[性能分册](reports/performance.md#p800)

### C1 与 C2 证据

| 证据等级 | consumer_type | 引擎与 profile | 日期及源码身份 | 状态与边界 |
|---|---|---|---|---|
| C1 | mini-attention | PyTorch 2.9.0+cu129，`p800-kunlunxin-gems5` | 2026-12-09，`1fad187` 上的集成工作树 | `PASS`，前向、续写与梯度对拍 |
| C2 | vllm-enginecore | vLLM 0.20.2+empty，`p800-kunlunxin-gems5` | 2026-12-09（本地时区），`1fad187` 上的实测源码快照，9 项源码 SHA256 与 `b0f581b` 匹配 | `PARTIAL`，固定随机权重 Gemma3n TP=2 已取得真实模型前向证据，待维护者审阅 |

[P800 分发与 C2](reports/p800-kunlunxin.md) · [证据等级规范](../../docs/reporting.md)

### 遗留问题

- P800 原生对照在 9 组空批维用例触发 XMLIR BMM error code 7。CUDA 单键验证的训练反向存在后端错误，双键生产路径的梯度检查通过。
- P800 历史完整轮的 Native 反向 WARN 触发条件待确认。Gems 4.2 历史门禁保留 4 FAIL / 4 WARN。

[PR 验收清单](reports/pr-readiness.md#p800) · [历史性能归档](reports/performance_xpu2_v1/README.md)

<a id="交付物清单"></a>
## 交付物清单

| 交付物 | 位置 |
|---|---|
| 开发报告 | [开发报告](reports/development.md) |
| 测试报告 | [测试报告](reports/test-report.md) |
| 精度与性能 | [精度分册](reports/accuracy.md) · [性能分册](reports/performance.md) |
| PPU 原始数据 | [性能](reports/perf_matmul_thead-ppu.json) · [EngineCore](reports/e2e_vllm_c2_thead-ppu-c2.json) · [真机探针](../../probes/out/thead_dense_p0_probe.json) |
| P800 平台专项与编译诊断 | [P800 分发与 C2](reports/p800-kunlunxin.md) · [K=1 根因](reports/k1_root_cause.md) |
| 黄金样本规格及复现 | [goldendata](goldendata/README.md) |
| 历史测量与评审状态 | [XPU 2 归档](reports/performance_xpu2_v1/README.md) · [PR 验收清单](reports/pr-readiness.md) |
