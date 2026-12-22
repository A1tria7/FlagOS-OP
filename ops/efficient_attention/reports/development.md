# 开发报告: efficient_attention（aten::_efficient_attention_forward 六返回值）

> 交付批次: issue #73 收尾适配（PR #81 合入；模板补齐见后续小 PR）
> 设备: Ascend910_9382（物理 chip 2 / `ASCEND_RT_VISIBLE_DEVICES=2`）
> 环境: torch 2.10.0+cpu / torch_npu 2.10.0 / FlagGems 5.3.5 / CANN 9.0.0 / triton-ascend 3.5.1

## 1. 采用四返回值组装的原因

台账序号 75 的主入口 `aten::_efficient_attention_forward`（六返回值）在
torch_npu 2.10 / CANN 9.0 无 NPU kernel（CPU fallback →
`NotImplementedError`），本机 FlagGems 5.3.5 也**未注册**该六返回值入口；
但 FlagGems 的四返回值入口
`aten::_scaled_dot_product_efficient_attention` 已在本机探针验收
（fp16/bf16/fp32，output/LSE 对拍 rel≤5e-2 判据，见
[attention 探针报告](../../../probes/ascend910_attention_report.md)）。
因此实现选择**复用已验收的四返回值路径组装六返回值契约**：
稠密 BSHD 输入 → BHSD → FlagGems 四返回值（函数直调，不依赖
flag_gems.enable()）→ 组装 `max_seqlen_batch_q/k`（稠密即 Sq/Sk）与
`philox_seed/offset`（dropout=0 时 0 维 0）。packed/varlen、window、
dropout>0、SQ≠SK bottom-right、attn_bias 均显式 `NotImplementedError`
（范围登记，见 PLATFORM.md）。

## 2. 训练与推理下的 LSE 契约

- **开启** `compute_log_sumexp=True`：LSE 返回 `(B,H,Sq)` fp32，
  `mark_non_differentiable`（上游梯度契约：仅 output 可微）；数值为
  自然对数（log2 对照已排除）。
- **缺省（False）**：LSE 返回 `(B,H,0)` fp32 空张量（上游稠密契约；
  审计曾修复为一维 (0,) 的回归）。
- 训练/推理**汇合后统一整理**对外 LSE；反向所需完整 LSE 经
  `save_for_backward` 保存于本次调用的 autograd.Function 上下文（无
  全局态——训练/推理交错安全，见 kernel_level 交错断言）。
- 输出 layout 为 BSHD（与低层入口契约一致）；FlagGems backward 的
  BHSD 契约（全 BHSD + LSE (B,H,Sq)）在 `_EffAttnFn.backward` 对齐。

## 3. 支持边界

| 项 | 支持 | 说明 |
|---|---|---|
| 同形稠密 BSHD Q/K/V | ✅ | fp16/bf16/fp32 |
| custom_mask_type 0/1（SQ==SK） | ✅ | 1/2 等价 |
| scale | ✅ | 透传底层 |
| dropout_p>0 | ❌ | NotImplementedError |
| packed/varlen（cu_seqlens） | ❌ | NotImplementedError |
| seqlen_k / window_size | ❌ | NotImplementedError |
| SQ≠SK bottom-right | ❌ | NotImplementedError |
| attn_bias | ❌ | 显式拒绝（bias 布局/对齐语义未验收） |

## 4. 验证与证据

| 层级 | 入口 | 结果 |
|---|---|---|
| kernel | `test/kernel_level.py ascend910` | ✅ 六返回值契约 / fp64 判卷 / 反向 dq·dk·dv / 哨兵 / 边界拒绝 / 三模式 LSE 断言 / 交错 |
| op | `test/op_level.py ascend910` | ✅ 双键三口径拦截 + 调度路径 |
| framework | `test/framework_level.py ascend910` | ✅ mini self-attention 直接消费（out_rel 4.3e-4） |
| 黄金 | `script/check_accuracy.py` | ✅ 162/162（3 形状含非整块 × 3 seeds × 2 mask × specials × 3 dtype；相对误差口径） |
| 性能 | `script/bench_perf.py` | 按 fp16、bf16、fp32 顺序，A1 耗时 0.2599 / 0.2631 / 0.2752 ms，FlagGems 四返回值路径耗时 0.2253 / 0.2262 / 0.2362 ms。原生六返回值入口报告 `NotImplementedError`。[910C 逐项计时（归档提交 `75662ec`）](perf_efficient_attention_ascend910.json) |
| 探针 | `probes/ascend910_attention_probe.py::a1_registered` | ✅ 4/4 all_pass；负例注入（fail/drop/bad_out_dtype/bad_lse_dtype/bad_k_len）均 rc=1 且字段级诊断 |

原始记录: `probes/out/ascend910_attention_probe.json`（git_commit
`27d376d`+）、`probes/out/ascend910_efficient_attention_perf_compare.md`
（基线 0.294ms → 复跑 0.257ms，OK）、
`probes/ascend910_attention_report.md` §7.1–7.6。

## 5. 遗留与方向

- 真实引擎 consumer 集成（C2 加强项）。
- packed/varlen、window、dropout、bias 路径按代表模型依赖再评估。
- FlagGems backward 的 LSE 布局不对称（forward (B,H,S) vs backward 内部
  期望）已在调用侧对齐；上游修复后可简化。
