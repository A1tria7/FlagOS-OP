# 算子总体报告: matmul（aten::matmul）

本文汇总 matmul 多平台交付：华为昇腾910、昆仑芯 P800、寒武纪 MLU590、壁仞
Biren166M，以及主线 thead-ppu。每个平台独立验收；一个平台的精度、
性能或端到端结果不能替代另一个平台。

## 平台实现矩阵

| 平台 | 级别 | 实现文件 | 平台路线 | 状态 |
|---|---|---|---|---|
| 华为昇腾910 | A1 | `kernel/backends/ascend910.py` | dot/mv/mm/bmm 分形态组合 | C2-routing-boundary |
| 昆仑芯 P800 | A1 | `kernel/backends/p800_kunlunxin.py` | Triton 矩阵乘与解析反向 | #35 已认可，#82 已复验待审阅 |
| 寒武纪 MLU590 | A1 | `kernel/backends/mlu590.py` | MLU Triton 与解析反向 | C1，候选全量回执待核 |
| 壁仞 Biren166M | A1 | `kernel/backends/biren.py` | SUPA 厂商矩阵乘与组合反向 | C1 通过，独立 C2 证据待复审 |
| 平头哥 thead-ppu | A1 | `kernel/backends/thead_ppu.py` | 原生委托与分形态反向 | C2-routing-boundary |

各平台共用 `register.py` 的注册入口和 `kernel/_shape.py` 的形状、广播
及反向规则；硬件相关调用保留在各自的实现文件中。

## 一、结论总览

| 平台 | 支持 dtype | 统一黄金与反向 | 三层测试 | 真实 vLLM | 当前结论 |
|---|---|---|---|---|---|
| 华为昇腾910 | FP32 / FP16 / BF16 | 30/30 | PASS | 路由边界证据 | C2-routing-boundary；待审阅 |
| 昆仑芯 P800 | FP32 / FP16 / BF16 | 216/216 | PASS | 生成阶段命中 24 次 | #82 工作区 C2 实测通过，待复审 |
| 寒武纪 MLU590 | FP32 / FP16 / BF16 | v02 三路各 216/216 | v02 PASS | 已试跑 | C1，正式 C2 待核 |
| 壁仞 Biren166M | FP32 / BF16 | 144/144 | PASS | Gemma3n 生成 48 次有效命中 | C2 待复审，算子性能 1 WARN |
| thead-ppu | FP32 / FP16 / BF16 | 主线骨架 | PASS | 路由边界证据 | C2-routing-boundary |

重要口径：

- P800 已有真实 vLLM `baseline / repeat / injected` 三轮生成证据；
  `injected` 在 worker 模型前向实际命中 matmul 24 次。当前只差维护者
  审阅，不再登记为“未做 C2”。
- MLU590 的完整 C1 对应设备上下文调整前的后端。候选后端已核实双键、
  三模式、实际 Triton 启动与独立性能，验收范围见下文。

- Biren166M 的 FP32/BF16 功能、前向、双输入梯度、三层和性能初始记录
  已完成。独立 C2 栈在三组引擎启用同一套进程内布局适配，
  [原始记录与复算入口](reports/biren.md) 仅覆盖锁定的 Gemma3n BF16 TP=1。
- FP16 不在 Biren BR10x matmul 的支持范围。C2 镜像虽有 Triton 3.6，
  但没有 Biren backend；FlagGems 未安装。

## 二、证据等级

| 等级 | 本文中的含义 |
|---|---|
| C1 | kernel、A1 注册、前向和反向、op 命中、小型应用消费者通过 |
| C2 | 同一模型、权重和输入完成真实引擎 baseline/injected 双跑，且生成阶段实际命中目标算子 |
| C2-routing-boundary | 引擎消费与路由已经记录，但前向路径不是完整的生成阶段直接消费 |

统一黄金的每一项同时检查输出、`dA` 和 `dB`。因此表中的
`144/144`、`216/216` 不是只测前向，而是每个输入均通过输出和双输入
梯度检查。

## 三、平台结果

### 3.1 昆仑芯 P800

2026-12-22 在 #82 合并提交 `197ffa4` 加本轮未提交修改上复验。
环境为 `p800-kunlunxin-gems5`：PyTorch 2.9.0+cu129、XMLIR
1.0.0.1、Triton 3.0.0+f69a5406、FlagGems 5.0.0。

| 项目 | 结果 |
|---|---|
| 统一黄金 | triton、a1-triton、torch、backend、a1-backend 各 216/216，最坏误差 `7.752e-3` |
| 反向 | 双输入梯度通过；覆盖空批维、零 stride、批广播、非连续输入和 `K=0/1/2` |
| kernel / op / framework | PASS |
| 注册模式 | 双键下 grad 和 no_grad 走 AutogradCUDA，inference_mode 走 CUDA。普通非空输入各启动一次 Triton，K=0 推理启动零次 |
| mini-attention | 命中 12 次 |
| `p800-kunlunxin-gems5` 真实 vLLM C2 | Gemma3n、BF16、TP=2；两个 worker 模型前向共命中 24 次 |
| C2 生成对照 | token 一致；3072 个 logprob 最大绝对差 `0.004652` |
| 性能 | 沿用 #35 冻结基线的 10 OK / 0 WARN / 0 FAIL，本轮未重测性能 |

详细命令和限制见 [P800 实测](reports/p800-kunlunxin.md)，
分开查阅 [#82 工作区复验](reports/e2e_vllm_c2_p800-kunlunxin-gems5_pr82.json)
和 [#35 历史 C2](reports/e2e_vllm_c2_p800-kunlunxin-gems5.json)。

### 3.2 寒武纪 MLU590

| 证据范围 | 结果 |
|---|---|
| 算子环境 | mlu590 软件包检查通过，驱动 6.5.52 与锁中 6.2.29 有差异 |
| v02 黄金 | 直调、A1、原生各 216/216，均含输出、dA、dB。最坏误差依次为 0.007752、0.007752、0.007407 |
| v02 三层 | Kernel 72 项与哨兵通过，Op 覆盖三模式，BF16 mini-attention 12 次调用 |
| v04 候选 | grad/no_grad 走 AutogradPrivateUse1，推理走 PrivateUse1。Triton 启动 3/1/1，均无回退 |
| v04/v05 性能 | 同栈复跑 143 OK、1 WARN、0 FAIL，警告定向复测 2 OK。归档中 backend 为 72 NEW |
| 独立引擎栈 | Gemma3n TP=1 已实际生成，观察到自然模型消费。正式三跑、性能及离线判定待核对 |

[MLU590 报告](reports/cambricon.md) 收录软件版本、快照、命令与证据范围。
2026-11-11 的 144 组历史兼容性数据另行保留。

### 3.3 壁仞 Biren166M

壁仞使用 `kernel/backends/biren.py` 封装 SUPA 厂商二维 matmul，并由
公共 `_shape.py` 处理一维输入、ND 批维、广播归约和零 stride 梯度
连续化。2026-12-09 在物理卡 3、逻辑设备 `supa:0` 复验，环境为
torch `2.8.0+cpu`、torch_br `1.11.0.20800+br1xx`。

| 项目 | 复验结果 |
|---|---|
| 统一黄金，FP32/BF16 | 直调 144/144；A1 144/144，命中 144 次 |
| 输出与双输入梯度 | 全部检查；最坏相对误差 `7.752e-3` |
| kernel | 统一 shape/dtype 子集 48 项通过；确定性和输入敏感哨兵通过 |
| op | `grad` / `no_grad` / `inference_mode` 各命中 1 次；CPU 隔离通过 |
| framework | 两次 matmul 命中；输出及三个梯度最大误差 `9.45e-5` |
| smoke | 7 种 shape × 2 dtype；三种模式各 14/14 命中 |
| FP16 | BR10x 返回 `STATUS_NOT_SUPPORTED`，子进程退出 `-6` |
| Triton | C1 未安装；C2 的 3.6.0 没有可用 Biren backend |
| FlagGems | 未安装 |
| 真实 vLLM C2 | 原生重跑稳定，注入组正确性 8 次、计时 40 次，生成 logprob 最大绝对差 0，延迟 +18.18% |
| 48 条性能独立复跑 | 12 月 23 日优化后 47 OK、1 WARN，定向 3 轮均 OK |

#### 反向与边界

- 2D、ND、同批矩阵、批广播、矩阵-向量、向量-矩阵和 1-D dot
  均在前向/反向矩阵范围内。
- 厂商原生批量反向存在广播错误，因此按 2-D 厂商 matmul 分块组合，
  由公共形状规则完成广播梯度归约。
- BR10x 厂商栈自身不支持一维 matmul；公共层通过升维解决，不能把它
  写成厂商原生一维能力。
- 早期 Llama 零命中。Gemma3n 前两轮原生复跑失败，修正 KV 布局与分片写入后 `brc205` 通过自动判定。

完整过程、版本、命令和边界见 [Biren 平台报告](reports/biren.md)；
11 月历史原始结果见 [biren_evidence](reports/biren_evidence/)。

### 3.4 thead-ppu

主线平头哥后端保留为 A1 native 委托，2D/ND/广播/1D 反向组合覆盖。
现有真实 vLLM 证据登记为 C2-routing-boundary：引擎实际消费已记录，
但注意力经后端路由、线性层走 `aten::linear`，生成阶段没有自然的
`aten::matmul` 消费点。该口径不代表其他平台已通过 C2。

### 3.5 华为昇腾910

昇腾使用 `kernel/backends/ascend910.py`，复用 `common/ascend_dense.py`
的 dot/mv/mm/bmm 分形态组合和厂商矩阵乘。注册采用
`AutogradPrivateUse1 + PrivateUse1` 双键，覆盖训练与推理执行。

| 项目 | 结果 |
|---|---|
| 统一黄金 | 30/30；最坏相对误差 `7.353e-3` |
| 反向 | 分形态组合反向通过 |
| kernel / op / framework | PASS |
| 执行模式 | `grad`、`no_grad`、`inference_mode` 均实际命中 |
| 真实 vLLM | 双模型 baseline/injected token 一致；生成窗口无自然 matmul 命中 |
| 性能 | 2D FP16 `0.066 ms`，原生 `0.065 ms` |

该平台保留上游已有的 `C2-routing-boundary` 口径，证据见
[昇腾910 探针报告](../../probes/ascend910_dense_p0_report.md)。

## 四、三层测试汇总

| 层级 | Ascend910 | P800 | MLU590 | Biren166M |
|---|---|---|---|---|
| kernel | PASS，30 组黄金 | PASS，72 组代表输入 | v02 PASS，72 项及哨兵 | PASS，48 组统一子集 |
| op / A1 | PASS，三模式命中 | PASS，三模式命中 | PASS，三模式命中 | PASS，三模式各 1 次命中 |
| framework | PASS | PASS，mini-attention | v02 PASS，12 次命中 | PASS，2 次命中 |
| 统一黄金 | 30/30 | 216/216 | v02 各 216/216 | 144/144 |

对应入口：

```bash
python ops/matmul/test/kernel_level.py <profile>
python ops/matmul/test/op_level.py <profile>
python ops/matmul/test/framework_level.py <profile>
python ops/matmul/example.py <profile>
```

## 五、性能结果入口

完整数据、环境和复现命令见 [性能分册](reports/performance.md)。

- P800：#35 Gems 5 历史中央门禁 **10 OK / 0 WARN / 0 FAIL**，
  另有 144 条同口径 Native/Triton 横向数据。
- MLU590 已完成两轮各 144 条独立采集和 WARN 定向复测。正式 backend 历史基线待评审。
- Biren166M 保留原 48 条基线。12 月 23 日首轮 2 FAIL、13 WARN，优化后完整复采 47 OK、1 WARN，见[逐项记录](reports/biren_evidence/pr82/perf.md)。

## 六、尚未完成与后续

1. MLU590 核对候选后端全量黄金与三层回执，复核 C2 三跑、计时和分片，补充 FlagGems 对照并提交基线评审。
2. Biren166M 待复审进程内布局适配、真实生成证据与算子性能 WARN。
3. Biren Triton backend 需要厂商提供可用驱动，FlagGems 需要先完成
   安装与共存验证。
4. Biren FP16 需等待 BR11x 或后续 SDK 支持。
5. 各平台外部分支与历史 PR 按独立验收整理；不把旧分支中的未审阅
   P800/MLU 改动整支带入多平台 PR。

## 七、相关材料

- [平台实现与注册边界](PLATFORM.md)
- [使用说明](README.md)
- [精度分册](reports/accuracy.md)
- [测试分册](reports/test-report.md)
- [性能分册](reports/performance.md)
- [合并检查](MERGE.md)
