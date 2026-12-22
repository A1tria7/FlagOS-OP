# 算子总体报告: efficient_attention（aten::_efficient_attention_forward）

> 交付批次: issue #73 收尾适配（PR #78 合入后）· 2026-12-10
> 设备: Ascend910_9382（chip 2 / `ASCEND_RT_VISIBLE_DEVICES=2`）
> 环境: torch 2.10.0+cpu / torch_npu 2.10.0 / FlagGems 5.3.5 / CANN 9.0.0

## 实现矩阵

| 平台 | 级别 | 文件 | 生产路径 | 状态 |
|---|---|---|---|---|
| ascend910 | A1 · 六返回值组装 | kernel/ascend910.py | 双键注册 → FlagGems `_scaled_dot_product_efficient_attention`（四返回值）+ max_seqlen/philox 组装 | ✅ |

## 验证矩阵

| 层级 | 入口 | 结果 |
|---|---|---|
| kernel 层 | `test/kernel_level.py ascend910` | ✅ 六返回值契约 / fp64 判卷（fp16 out 3.3e-4、bf16 3.2e-3、fp32 3.7e-7；反向 dq/dk/dv fp64 对拍）/ 哨兵 / 边界拒绝 |
| op 层 | `test/op_level.py ascend910` | ✅ 双键三口径拦截（grad/no_grad/inference 各命中）、调度路径记录 |
| 应用层 | `test/framework_level.py ascend910` | ✅ mini self-attention 直接消费六返回值入口；out_rel 4.3e-4；梯度链路有限 |
| 探针 | `probes/ascend910_attention_probe.py`（`a1_registered` 项） | ✅ fp16/bf16/fp32/causal fp16 数值通过（rel≤5e-2 判据；LSE rel ~1.1e-7） |

## 证据等级

- C1（三层 + 探针直调；真实引擎消费记录留待后续 consumer 集成）。
- 调度路径: A1 双键 → `ops/efficient_attention/kernel/ascend910.py` 组装
  → FlagGems `_scaled_dot_product_efficient_attention` → CANN/Triton-Ascend。
- 原生路径（无注册）: CPU fallback → `NotImplementedError`（探针 native
  项原始记录保留，作为适配前基线）。

## 边界与遗留

- dropout_p>0、packed/varlen（cu_seqlens）、seqlen_k、window_size、
  SQ≠SK bottom-right：显式 `NotImplementedError`（范围外显式拒绝）。
- 反向：FlagGems efficient backward（BHSD），fp16/fp32 对拍 fp64 通过。
- 反向（上游风险，issue #86）：FlagGems 5.3.5 `_flash_attn_bwd_dq_fused`
  在序列长度 < 64 且 autotune 选中 BLOCK_M ≥ 64 的配置时 dq 全为 NaN
  （dk/dv 正常，前向不受影响；纯 FlagGems 调用可复现）。本仓 kernel 层
  反向对拍使用 S=128 规避该配置区间。

## issue #86 修正：head_dim < 16（2026-12-17）

- 问题：0.17.0rc2 平台验收的安装检查用 head_dim = 8 调用本入口，FlagGems
  `_attn_fwd` 以 next_power_of_2(head_dim) 作 head 块并要求不小于最小
  BLOCK_N = 16，head_dim ≤ 8 时 `CompileTimeAssertionFailure`；无原生回退，
  调用直接失败，并连带使 all / context / spawn 三种组合模式中止。
- 修复：`kernel/ascend910.py` 在进入底层前把 head_dim 零填充到 16，输出与
  梯度切回原宽度；缺省 scale 按原始 head_dim 计算并显式下传。
- 验证（910C，torch_npu 2.10.0 / FlagGems 5.3.5）：
  - kernel 层新增 head_dim = 8 / 12 的前向、LSE 与显式 scale 对拍（S = 17，
    fp16 / bf16 / fp32 × causal）及 dq / dk / dv 对拍（S = 128，fp16 / fp32
    × causal），全部通过。
  - op 层新增经注册入口的 head_dim = 8 直调（六返回值形状、数值、
    inference_mode 一致性）。
  - CPU 回归 `tests/unit/test_efficient_attention_small_head_dim_cpu.py`
    17 项通过；去掉零填充或去掉显式 scale 均变红。
  - 以候选 v0.17.0rc2 叠加本修复构建诊断 wheel，用交接包自带的
    `verify_installed.py` 复验：49 条中 48 条通过；`_efficient_attention_forward`
    四种模式全部通过。剩余 1 条 `spmm` 的 all 模式梯度为零，原因是全量
    `flag_gems.enable()` 下 `Tensor.square()` 的输出未接入 autograd 图
    （上游问题，与本算子无关）。
