# Matmul 算子测试报告（`aten::matmul`）

[PPU 主线报告](#ppu) · [P800 Gems 5 报告](#p800)

<a id="ppu"></a>
## PPU

### 测试报告: matmul（2026-11-25/26, 真机 卡 6）

#### 范围矩阵

| 层级 | 断言要点 | 结果 |
|---|---|---|
| kernel | 多 shape（含非整倍数尾块）× 三 dtype × 精度/哨兵/性能 | ✅ {'ok': True, 'max_rel_err': 0.007812, 'sentinel': 'deterministic+sensitive', 'latency_ms': 1.0395, 'native_latency_ms':  |
| op | 注册/拦截/counter + 精度不变形 + 反向 + 回退边界 | ✅ {'ok': True, 'registered': 'aten::matmul@AutogradCUDA', 'intercepted_calls': 7, 'inference_mode_note': 'inference_mode 命 |
| framework | mini consumer 基线/注入双跑（恒等/梯度/调用计数） | ✅ {'ok': True, 'consumer': 'mini-attention (QK^T/AV via matmul, bf16)', 'out_diff': 0.0, 'continuation_match': True, 'grad |
| 黄金 | CPU 权威黄金真机校验 | ✅ native: matmul: native @ cuda:6 30 / 30 PASS, worst=7.692e-03 |

#### op 层拦截证据

```
{'ok': True, 'registered': 'aten::matmul@AutogradCUDA', 'intercepted_calls': 7, 'inference_mode_note': 'inference_mode 命中 0（known-issues #19.3 边界）'}
```

#### 覆盖明细

- shape: 非 BLOCK 整倍数（5000/5120/4097/1023/3072）+ 边界（0 维/单行/空）
- dtype: fp32 / fp16 / bf16
- 特殊值: 负尾部 / 近零 / 非有限（parity 锚定官方, 见 gen_golden 注）/ 特征值
- 哨兵: 同输入确定性 + 输入敏感（#11 静默 no-op / 不写输出类缺陷）
- 2026-11-27 复审回归: PPU 对照 CPU autograd，
  `(2,3,4)@(4,)/(4,)@(2,4,5)/(3,4)@(2,4,5)` 输入/权重梯度最大误差
  `4.7684e-7`。

<a id="p800"></a>
## P800

| 项目 | 内容 |
|---|---|
| 路线与级别 | A1，P800 Triton |
| 测试日期 | 2026-12-09 |
| 结论 | `PARTIAL`，P800 功能和门禁已验证，C2 待审阅 |

### 1. 测试范围

以下 `test/`、`script/` 和 `example.py` 路径相对于 `ops/matmul/`。

| 层级 | 入口 | P800 Gems 5 |
|---|---|---|
| Kernel | `test/kernel_level.py` | `PASS`，72 组前向、dA、dB，双哨兵通过 |
| 框架层 | `test/op_level.py` | `PASS`，三种注册策略独立复测，记录实际 key 与 Triton launch。验证 CPU 路由及注销恢复 |
| 应用层（C1） | `test/framework_level.py` | `PASS`，注入命中 12 次，前向/续写/梯度误差分别为 0.009524 / 0.005495 / 0.013274 |
| 真实引擎（C2） | `test/real_model.py` | `PARTIAL`，Gemma3n 两个 worker 共 24 次生成窗口前向命中，3/3 请求 token 一致 |
| 黄金 | `script/gen_golden.py` + `script/check_accuracy.py` | `PASS`，三条实现各 216/216，Native 对照有已知边界 |
| 性能门禁 | 仓库 `scripts/perf_compare.py` | `PASS`，冻结中央基线 10 条，最终复验 0 FAIL / 0 WARN |
| 跨层一致性与兼容 | `example.py cpu`、本算子三层和黄金入口 | `PASS`，相同 CPU 黄金下直调与 A1 分别对拍，双键梯度、CPU 隔离和原生恢复通过 |

### 2. 环境

| 平台 | 核对范围 |
|---|---|
| P800 | `p800-kunlunxin-gems5`，物理卡 5 / 逻辑 `cuda:1`，PyTorch 2.9.0+cu129、XMLIR 1.0.0.1、Triton 3.0.0+f69a5406、FlagGems 5.0.0。主线环境核对 `OK`，最终分发与门禁采集版本 `b0f581b` |

[完整软件栈与设备映射](development.md#p800) · [P800 平台环境和命令](p800-kunlunxin.md)

### 3. 精度结果

| 平台与层级 | 判卷结果 | 最大记录误差 |
|---|---|---:|
| P800 当前 Triton、A1 Triton、Torch 组合黄金 | 三条路径各 216/216 通过 | 各 7.752e-3 |
| P800 当前原生黄金对照 | 207/216，9 个空批维失败 | 未记录成功子集最大值 |
| P800 最终双键分发 | 三种模式前向通过，单侧及双侧梯度通过 | 前向 4.049e-3，双侧梯度 3.984e-3 / 3.185e-3 |
| P800 历史 BF16 K=1 探针（Gems 5） | 6 组各 40 次，零次超差 | 按专项断言判卷 |

FlagGems 同语义精度数据限于横向性能中成功编译的 `dot` 用例。黄金误差按已保留的汇总值记录。 [精度定义、输入覆盖和失败分析](accuracy.md#p800) · [验收标准](../../../docs/acceptance.md#accuracy)

### 4. 性能结果

| 范围 | 实测结论 |
|---|---|
| P800 横向配对 | Native/Triton 中位 speedup 前向 `0.456×`、反向 `1.035×`，FlagGems 仅有同语义 `dot` 有效计时 |
| P800 分发开销 | `(63,127) @ (127,65)`，A1 相对直调 Triton 增加 `0.031636–0.035807 ms`，含 Autograd 包装 |
| P800 最终中央门禁 | `b0f581b` 对冻结基线复测，10 OK / 0 WARN / 0 FAIL / 0 NEW |
| P800 历史完整轮 | Gems 5 为 143 OK / 1 WARN / 0 FAIL。Gems 4.2 另存旧轮原始判定 |

[延迟、speedup、精度代价和逐 case 门禁](performance.md#p800)

### 5. 问题与风险

| 问题 | 影响 | 状态 |
|---|---|---|
| 原生空批维、CUDA 单键反向 | XMLIR BMM 空批维报错，CUDA 单键训练反向报后端错误 | 双键生产路径和自研空输出通过，保留原生对照边界 |
| P800 FlagGems 编译限制 | 多数同语义比较缺少有效数据 | `PARTIAL`，失败路径已留档 |
| 历史 P800 Native 反向波动 | 完整轮 WARN | 默认口径中央复验为 OK，波动触发条件待确认 |

[平台专项](p800-kunlunxin.md) · [PR 验收清单](pr-readiness.md#p800)

### 6. 结论

P800 的三层、黄金、双哨兵、分发开销采样和中央性能门禁均有实测。FlagGems 可比子集及失败原因见性能分册。C2 待维护者审阅。 [验收分级](../../../docs/acceptance.md#levels)
