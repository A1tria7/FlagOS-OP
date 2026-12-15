# 测试报告: gelu（2026-11-25/26, 真机 卡 6）

## 范围矩阵

| 层级 | 断言要点 | 结果 |
|---|---|---|
| kernel | 多 shape（含非整倍数尾块）× 三 dtype × 精度/哨兵/性能 | ✅ {'ok': True, 'max_err': 0.0009765625, 'sentinel': 'deterministic+sensitive', 'latency_ms': 0.1311, 'native_latency_ms':  |
| op | 注册/拦截/counter + 精度不变形 + 反向 + 回退边界 | ✅ {'ok': True, 'registered': 'aten::gelu@AutogradCUDA', 'intercepted_calls': 9, 'inference_mode_note': 'inference_mode 命中  |
| framework | mini consumer 基线/注入双跑（恒等/梯度/调用计数） | ✅ {'ok': True, 'consumer': 'mini FFN (Linear+GELU+Linear, bf16, 6-step autoreg)', 'logits_diff': 0.0, 'top1_match': True,  |
| 黄金 | CPU 权威黄金真机校验 | ✅ triton: [gelu:triton@cuda:6] 150/150 PASS, worst=9.766e-04；native: [gelu:native@cuda:6] 150/150 PASS, worst=9.766e-04 |

## op 层拦截证据

```
{'ok': True, 'registered': 'aten::gelu@AutogradCUDA', 'intercepted_calls': 9, 'inference_mode_note': 'inference_mode 命中 0（known-issues #19.3 边界）'}
```

## 覆盖明细

- shape: 非 BLOCK 整倍数（5000/5120/4097/1023/3072）+ 边界（0 维/单行/空）
- dtype: fp32 / fp16 / bf16
- 特殊值: 负尾部 / 近零 / 非有限（parity 锚定官方, 见 gen_golden 注）/ 特征值
- 哨兵: 同输入确定性 + 输入敏感（#11 静默 no-op / 不写输出类缺陷）
- 2026-11-27 复审回归: fp64 参考、FlagFix 负尾 4/4 PASS；op 层
  tanh/边界改为按 dtype 容差判卷，不再要求与 fp64 参考逐位一致。


## 平台: ascend910（issue #72, 2026-12-08）

| 层级 | 结果 |
|---|---|
| kernel | ✅ `test/kernel_level.py ascend910`（真机同步） |
| op | ✅ `test/op_level.py ascend910`（双键拦截，inference_mode 命中 1） |
| framework | ✅ `test/framework_level.py ascend910`（mini consumer 容差对拍） |
| 黄金 | ✅ 144/144 PASS, worst 1.953e-03 |
| 性能 | 1024×1024 fp16: A1 0.122ms vs 原生 fused 0.019ms（约 6.3x；FlagGems 点式 kernel）；明细 `perf_gelu_ascend910.json` |
| C2 | C2：tiny GPT-2 生成命中 34；SmolLM2 用 SiLU 未消费 |

环境/命令/原始 JSON: [probes/ascend910_dense_p0_report.md](../../../probes/ascend910_dense_p0_report.md)。
## 平台 2: p800-kunlunxin-gems5（issue #64, 2026-11-30, 真机物理 XPU2）

> 环境: `flagos-p800-gems5-vllm0202-dev`（check_env 9/9）; profile
> `p800-kunlunxin-gems5`, `cuda:1` = 物理 XPU2。前置取证:
> probes/p800_dense_sparse_probe.py（PR for issue #65 分支）。

| 层级 | 断言要点 | 结果 |
|---|---|---|
| kernel | none/tanh × fwd/bwd × 三 dtype + 边界 + 哨兵 | ✅ max_err 9.8e-4（kernel_level 双线判卷: abs 1e-2 或 rel 1 bf16 ulp）; 路由实测划界: native ≈2.54ms vs 自研 Triton ≈9.58ms → 默认 native（2026-11-30 历史测量, **原始记录未归档, 数值待复测**） |
| op | AutogradCUDA 注册/拦截 + inference_mode 边界 | ✅ 拦截 9 次 |
| framework | mini FFN consumer 双跑 | ✅ logits diff 0.0; grad diff 1.2e-7; 注入 8 次 |

### 黄金校验（profile p800-kunlunxin-gems5, 判据分列后重采 2026-12-01）

判据口径（复审 2026-12-01）: **公共判据 = 仓库标准**（docs/acceptance.md
容差分档, pointwise 绝对误差: fp32 1e-5 / bf16|fp16 1e-2, 对所有 profile
一致, 决定退出码）; **P800 ULP 对照为单列指标**（不参与判定与退出码,
逐项记录 err 与 2×dtype-ulp@|expected|max 的对照, 与公共判据不一致的
样本逐项点名）。逐项 JSON 同时携带两个字段, 两个结果均可复现。
FlagFix REPR 判据: rel 1e-5 或 abs 1e-6 噪声地板（置零检出语义不变:
置零时 abs≈0.1 >> 1e-6）。逐项结果落盘, 按公共判据给出退出码。

```
[gelu:native@cuda:1]  143/144 PASS, worst=7.812e-03, observed=6, exit=1
                      （FAIL 项: 00147_bwd_tanh_bfloat16 err=0.015625）
[gelu:triton@cuda:1]  144/144 PASS, worst=1.953e-03, observed=6, exit=0
                      triton hits: fwd=114 bwd=36（显式 GELU_P800_IMPL=triton,
                      实际命中硬证据; native 默认路径走厂商 aten）
[gelu:*@cuda:1]       ulp 对照（单列指标）: 92/92 PASS（96 条半精度记录中 4 条 nonfinite 只做 NaN/Inf parity, 不入 ULP 分母）
                      native 与公共判据不一致样本: 00147_bwd_tanh_bfloat16
                      （err 0.015625 = 1 bf16 ulp @ |expected|max≈2）→ ULP 判 PASS
[gelu:triton@cuda:1]  flagfix 8/8 PASS
[gelu:native@cuda:1]  flagfix 8/8 PASS
```

两条路径的判读: **Triton opt-in 路径按仓库公共判据全绿**（worst 1.95e-3,
远小于 1e-2）; native 默认路径 143/144, 唯一未过项为 bf16 反向 tanh 的
1 bf16 ulp 量化噪声（绝对 0.0156, 处于 bf16 本征量化量级——acceptance.md
容差表依据栏即注明"bf16 量化噪声本身约 1e-2, 更严会误杀正确实现"）,
ULP 对照单列判 PASS。两路 none/tanh × fwd/bwd 全覆盖; 历史失败输入由
FlagFix 负尾重放 8 项（原值区 + 可表示区变体）覆盖。

### 平台特例验收决策（native 默认路径, 复审 2026-12-03 第 3 点）

**决策: native 默认路径按「公共判据 143/144 + ULP 对照 92/92 + 特例
1 项登记」验收为 P800 生产可用; 合并保持默认路由 native 不变。**

依据与边界:

1. **唯一未过项的性质**: `00147_bwd_tanh_bfloat16`（bf16 反向 tanh,
   err=0.015625 = 2⁻⁶ = **恰好 1 bf16 ulp** @ |expected|max≈2）——厂商
   aten::gelu_backward 的 bf16 量化噪声, 非实现缺陷: ULP 对照 92/92
   全 PASS（含该样本）, fp32/fp16 同输入无此偏差, 且 acceptance.md
   容差表依据栏明示 bf16 本征量化噪声约 1e-2 量级。
2. **生产语义**: 该样本为 bf16 反向 tanh 的单点 1 ulp 偏差, 对训练/推理
   数值链路的影响处于 bf16 量化噪声本征量级内, 不构成精度回归。
3. **可重现的完整通过路径**: 需要 triton opt-in 全绿的调用方
   显式 `GELU_P800_IMPL=triton`（opt-in, 实测 worst 1.95e-3, ULP 同
   92/92; 性能代价 native ≈2.54ms vs triton ≈9.58ms（2026-11-30 历史
   测量, 原始记录未归档, 数值待复测）, 故默认路由保持 native——实测
   划界的生产性能口径不变, 恢复节点后以当前实现重测归档）。
4. **退出码口径**: `--impl native` 黄金退出码 1（公共判据 143/144）
   与通过数一致、可复现; 单列 ULP 对照 92/92; 特例项在逐项 JSON
   双字段中同时可见。
5. **后续**: 厂商 aten 若修复 bf16 反向 tanh 的该 1 ulp 偏差, 重测后
   native 路径升为公共判据 144/144。

- 逐项结果（含公共/ULP 双字段）:
  [golden_per_item_p800-kunlunxin_native.json](golden_per_item_p800-kunlunxin_native.json) ·
  [golden_per_item_p800-kunlunxin_triton.json](golden_per_item_p800-kunlunxin_triton.json)
- 注册入口回归: tests/unit/test_dense_register_handle_cpu.py（句柄有效
  + dispatcher impl + 计数包装; 评审 2026-11-30 第 1 点）

一键三层存档: [example_p800-kunlunxin.log](example_p800-kunlunxin.log)；性能: [perf_gelu_p800-kunlunxin.json](perf_gelu_p800-kunlunxin.json)。

## PR #77 交叉验证证据迁移（2026-12-13）

按照评审意见，PR #77 的 forward C1、边界形状和性能方法证据已归档到
[kunlunxin-p800.md](kunlunxin-p800.md) 及
[evidence/kunlunxin-p800-2026-11-28](../evidence/kunlunxin-p800-2026-11-28/ANALYSIS.md)。

这些材料绑定 #77 的历史实现，仅用于与本 PR 的结果交叉核对，**不作为
当前 `kernel/p800_kunlunxin.py` 的复测通过证明**。本 PR 的当前实现、注册、
路由和验收结论仍以本报告前述结果为准；迁移未包含 #77 的重复
kernel/register/profile 代码。详细取舍见
[PR #77 → #68 迁移说明](pr77-migration.md)。
