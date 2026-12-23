# 测试报告: matmul（多平台，更新至 2026-12-09）

## 范围矩阵

| 层级 | 断言要点 | 结果 |
|---|---|---|
| kernel | 多 shape（含非整倍数尾块）× 三 dtype × 精度/哨兵/性能 | ✅ {'ok': True, 'max_rel_err': 0.007812, 'sentinel': 'deterministic+sensitive', 'latency_ms': 1.0395, 'native_latency_ms':  |
| op | 注册/拦截/counter + 精度不变形 + 反向 + 回退边界 | ✅ {'ok': True, 'registered': 'aten::matmul@AutogradCUDA', 'intercepted_calls': 7, 'inference_mode_note': 'inference_mode 命 |
| framework | mini consumer 基线/注入双跑（恒等/梯度/调用计数） | ✅ {'ok': True, 'consumer': 'mini-attention (QK^T/AV via matmul, bf16)', 'out_diff': 0.0, 'continuation_match': True, 'grad |
| 黄金 | CPU 权威黄金真机校验 | ✅ native: matmul: native @ cuda:6 30 / 30 PASS, worst=7.692e-03 |

## op 层拦截证据

```
{'ok': True, 'registered': 'aten::matmul@AutogradCUDA', 'intercepted_calls': 7, 'inference_mode_note': 'inference_mode 命中 0（known-issues #19.3 边界）'}
```

## 覆盖明细

- shape: 非 BLOCK 整倍数（5000/5120/4097/1023/3072）+ 边界（0 维/单行/空）
- dtype: fp32 / fp16 / bf16
- 特殊值: 负尾部 / 近零 / 非有限（parity 锚定官方, 见 gen_golden 注）/ 特征值
- 哨兵: 同输入确定性 + 输入敏感（#11 静默 no-op / 不写输出类缺陷）
- 2026-11-27 复审回归: PPU 对照 CPU autograd，
  `(2,3,4)@(4,)/(4,)@(2,4,5)/(3,4)@(2,4,5)` 输入/权重梯度最大误差
  `4.7684e-7`。

## 华为昇腾910（2026-12-08）

| 层级 | 结果 |
|---|---|
| kernel | PASS，真机同步 |
| op | PASS，双键拦截，inference_mode 命中共计 1 次 |
| framework | PASS，mini consumer 容差对拍 |
| 黄金 | 30/30，最坏相对误差 `7.353e-3` |
| 性能 | 2D FP16 `0.066 ms`，原生 `0.065 ms` |
| C2 | C2-routing-boundary；引擎定向探针一致，生成窗口无自然 matmul 命中 |

原始记录见 [昇腾910 探针报告](../../../probes/ascend910_dense_p0_report.md)。

## 昆仑芯 P800 复测（p800-kunlunxin-gems5）

三层、Triton/A1 黄金、独立分发进程和 FlagGems GELU 共存均通过。
CUDA 单独注册在 grad 下能够拦截前向，反向在原生
`aten::matmul_backward` 抛出错误。双键策略覆盖训练反向和推理。

[昆仑芯复测和 C2](p800-kunlunxin.md)

## CPU 兼容回归

`python3 ops/matmul/example.py cpu` 在独立进程检查包化和旧脚本入口、
无厂商依赖时的惰性导入、Torch 组合的批广播前向与双输入梯度，以及 A1
注册和注销。后端选择测试覆盖 P800、PPU 的共享 CUDA key、显式 profile
和未探测到受支持后端的情况。

## 寒武纪 MLU590

### 2026-12-23 复验

| 版本 | 测项 | 实际结果 |
|---|---|---|
| v02 | 黄金 | backend、A1、native 各 216/216，均验证输出和双输入梯度 |
| v02 | Kernel、Op、Framework | 72 项及哨兵通过，三模式命中，BF16 mini-attention 12 次调用 |
| v04 | grad / no_grad / inference_mode | 注册各 1 次，后端与 Triton 均为 3/1/1 次，回退均为零，CPU 隔离与注销通过 |
| v04、v05 | 独立性能 | 首轮 1 WARN、0 FAIL，定向复测 2 OK。正式自研归档为 72 NEW |
| 独立 C2 环境 | 真实引擎 | 原生和注入已各自生成并观察到目标消费，正式三跑与离线验收待核 |

[原始路径与快照](cambricon.md) · [精简记录](cambricon_evidence/mlu590_pr82.json)

### 2026-11-11 历史兼容性结果

| 层 | 结果 |
|---|---|
| kernel | 兼容性环境 144/144 |
| A1 黄金 | 144/144，A1 命中 144 次 |
| A1 op | 15 次 `AutogradPrivateUse1` 命中，覆盖三种执行模式 |
| framework | 输出/三个梯度通过，命中 2 次 |
| 性能 | 144/144 初始记录，0 跳过 |

详见 [cambricon.md](cambricon.md)。

## 壁仞 Biren166M

2026-12-23 优化后复验通过三层、直调和 A1 各 144 组。三模式二维后端调用 3/1/1，注销恢复。C2 两次原生重跑一致，正确性及计时窗口命中 8/40 次。离线复算通过，16 个反例全部拒绝，见[实机报告](biren.md)。

2026-12-09 在新 `kernel/backends/biren.py` 结构上复跑：

| 层 | 结果 |
|---|---|
| kernel | 统一 shape/dtype 子集 48 项通过，排除 0 失败；确定性/输入敏感哨兵通过 |
| A1 黄金 | FP32/BF16 144/144，A1 命中 144 次 |
| A1 op | `grad`、`no_grad`、`inference_mode` 各 1 次命中；CPU 隔离通过 |
| framework | 两次 matmul 命中；CPU 对照输出与三梯度最大误差 `9.45e-5` |
| smoke | 直调 14/14；三种模式各 14/14 命中 |

边界：

- FP16 由 BR10x SDK 拒绝；
- 原生一维 matmul 不支持；
- Triton 3.6 已安装但没有可用 Biren backend；
- FlagGems 未安装；
- 12 月 9 日的 vLLM C2 受厂商运行时阻塞，该轮仍保留失败结论。
