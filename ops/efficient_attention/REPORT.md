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
