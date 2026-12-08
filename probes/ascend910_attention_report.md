# Ascend 910 attention 四入口探针报告（issue #73）

> 采集: 2026-12-08（复审修订版，物理 chip 2 / `ASCEND_RT_VISIBLE_DEVICES=2`），
> Ascend910_9382 · CANN 9.0.0 · torch 2.10.0+cpu · torch_npu 2.10.0 ·
> FlagGems 5.3.5 · triton-ascend 3.5.1 · 修订代码 commit `387e66c`（目标机复跑）
> 原始 JSON: [ascend910_attention_probe.json](out/ascend910_attention_probe.json)
> 复现: `ASCEND_RT_VISIBLE_DEVICES=2 python3 probes/ascend910_attention_probe.py`
>
> **修订说明**：上一版（commit `c3c2f8b`）的 FlagGems efficient SDPA 原始 JSON
> 记录 fp16 output rel 39.9998、causal rel 2.8919（bf16/fp32 正常）。复审指出
> 报告表与该原始数据不一致——确认属实。本次在目标机用**固定输入重复 3 次**
> 复跑（物理 chip 2），fp16/bf16/fp32/causal 全部稳定通过；上一版 JSON 保留在
> git 历史（`c3c2f8b:probes/out/ascend910_attention_probe.json`）作为历史异常
> 记录，不再作为支持范围依据。当前报告与支持范围完全由本次 JSON 生成。

## 1. 安装版 schema（真机打印）

```
aten::_efficient_attention_forward(Tensor query, Tensor key, Tensor value,
  Tensor? bias, Tensor? cu_seqlens_q, Tensor? cu_seqlens_k,
  SymInt? max_seqlen_q, SymInt? max_seqlen_k, float dropout_p,
  int custom_mask_type, bool compute_log_sumexp=False, *, float? scale=None,
  Tensor? seqlen_k=None, int? window_size=None)
  -> (output, logsumexp, philox_seed, philox_offset,
      max_seqlen_batch_q, max_seqlen_batch_k)          # 六返回值契约

aten::_scaled_dot_product_efficient_attention(Tensor query, Tensor key,
  Tensor value, Tensor? attn_bias, bool compute_log_sumexp, float dropout_p=0.,
  bool is_causal=False, *, float? scale=None)
  -> (output, log_sumexp, philox_seed, philox_offset)   # 四返回值

aten::_flash_attention_forward(Tensor query, Tensor key, Tensor value,
  Tensor? cum_seq_q, Tensor? cum_seq_k, SymInt max_q, SymInt max_k,
  float dropout_p, bool is_causal, bool return_debug_mask, *, float? scale=None,
  SymInt? window_size_left=None, SymInt? window_size_right=None,
  Tensor? seqused_k=None, Tensor? alibi_slopes=None)
  -> (output, softmax_logsumexp, rng_state, unused, debug_attn_mask)

aten::_scaled_dot_product_flash_attention(Tensor query, Tensor key,
  Tensor value, float dropout_p=0., bool is_causal=False,
  bool return_debug_mask=False, *, float? scale=None)
  -> (output, logsumexp, cum_seq_q, cum_seq_k, max_q, max_k,
      rng_state, unused, debug_attn_mask)
```

## 2. 主验收入口 `aten::_efficient_attention_forward`（台账 75）

原生（NPU）直调（BSHD，fp16/bf16/fp32，含 causal/非方阵/GQA）:

```
Warning: CAUTION: The operator 'aten::_efficient_attention_forward' is not
currently supported on the NPU backend and will fall back to run on the CPU.
NotImplementedError: Could not run 'aten::_efficient_attention_forward' with
arguments from the 'CPU' backend.   # 本镜像 CPU selective build 未含该 op
```

- 调度路径: `VariableFallbackKernel` → CPU fallback → 无 CPU kernel → 抛错；
  **拿不到六返回值**（output/logsumexp/philox_seed/philox_offset/
  max_seqlen_batch_q/max_seqlen_batch_k）。
- FlagGems 5.3.5 **未注册** `_efficient_attention_forward`（注册表只有
  `_flash_attention_forward` / `_scaled_dot_product_{efficient,flash}_attention`），
  启用后同一错误。
- 结论: 原生与 FlagGems 均无可用实现；代表模型（台账 290 模型/5,929 次
  调用）真实参数仍待提供。当前 vLLM-Ascend/transformers 的 SDPA 路径
  不使用该入口（见 §5），故未提交最小修复；如后续代表模型确认依赖，
  需按六返回值契约补实现。模型需求在本单继续跟踪。

## 3. 同批三个入口（判定口径与原始结果一致）

**判据（预先声明）**: 调用成功（`call_ok`）与数值通过（`numerical_pass`）
分开；attention 输出与 LSE 均按 GEMM/乘加放大档 **rel ≤ 5e-2**
（`docs/acceptance.md`）；固定输入重复 **3 次**，全部在阈值内才算通过。
LSE 参考为**自然对数**（log2 对照 rel≈0.307，可排除）。

| 入口 | 原生 NPU | FlagGems 5.3.5 启用后 | 数值判定 |
|---|---|---|---|
| `_scaled_dot_product_efficient_attention` | ❌ CPU fallback 错误 | ✅ 调用成功（fp16/bf16/fp32 + causal fp16） | ✅ 全部通过（见 §3.1） |
| `_flash_attention_forward` | ❌ CPU fallback 错误 | ❌ `ValueError: Expected a npu device, but got: cuda` | — 不可用 |
| `_scaled_dot_product_flash_attention` | ❌ CPU fallback 错误 | ❌ 同上 | — 不可用 |

### 3.1 `_scaled_dot_product_efficient_attention`（BHSD, B=2,H=4,S=64,D=32）

固定输入（CPU generator seed 1000/1001/1002；causal seed 1010/1011/1012），
每组合重复 3 次，结果稳定一致：

| 输入 | output dtype | LSE dtype | output rel（3 次） | LSE vs 自然对数 rel（3 次） | numerical_pass |
|---|---|---|---|---|---|
| fp16 | fp16 | **fp32** | 2.323e-4 / 2.323e-4 / 2.323e-4 | 1.042e-7（同值 3 次） | ✅ |
| bf16 | bf16 | **fp32** | 2.249e-3（同值 3 次） | 1.016e-7（同值 3 次） | ✅ |
| fp32 | fp32 | fp32 | 1.851e-7（同值 3 次） | 1.020e-7（同值 3 次） | ✅ |
| fp16 + causal | fp16 | fp32 | 3.045e-4（同值 3 次） | 1.032e-7（同值 3 次） | ✅ |

- 四返回值齐全；philox_seed/offset 在 dropout=0 下为 0 维 int64 张量。
- 支持范围（由本次 JSON 生成）: **fp16 / bf16 / fp32 + causal fp16 数值通过**
  （rel 判据 5e-2）；未测 packed/变长、window、dropout>0、反向。
- 历史异常: 上一版 `c3c2f8b` JSON 的 fp16/causal 异常值（39.9998/2.8919）
  未能在本次固定输入重复中复现；旧 JSON 保留于 git 历史，支持范围不采用。

## 4. 返回值/`max_seqlen` 契约

- `_efficient_attention_forward`: 六返回值 schema 已确认（§1）；NPU 无实现，
  `max_seqlen_batch_q/k` 及有效序列区 LSE 无法在本栈取得。
- `_scaled_dot_product_efficient_attention`: 四返回值（output/logsumexp/
  philox_seed/philox_offset）均已取得；返回张量形状/dtype 逐项入 JSON，
  LSE 有效区对拍见 §3.1。
- flash 两入口: 原生/FlagGems 均失败，返回契约为 schema 声明（§1），
  本栈无实测值。

## 5. 实际模型路由（ATen 入口 ↔ 厂商 API）

- `torch.nn.functional.scaled_dot_product_attention` 在 NPU 上可用，
  输出 vs fp64 rel 3.3e-4（B=2,H=4,S=64,D=32 fp16）——torch_npu 将其
  路由到 CANN 融合 attention，而非上述四个 ATen 低层入口。
- 厂商融合 API 直调（BNSD）:
  `torch_npu.npu_fusion_attention(q,k,v,head_num,"BNSD",...)` 返回 **7 项**:
  `(attention_out, softmax_max, softmax_sum, softmax_out, seed, offset, numels)`；
  真机输出 vs fp64 rel 3.3e-4，逐项形状/dtype 已入 JSON `sdpa_route`。
- vLLM-Ascend 源码中的 attention backend 直接调用
  `npu_fusion_attention` / `npu_fused_infer_attention`（文件清单落盘）——
  即代表模型实际路由是 vendor fused API，**不经过**本 issue 的四个
  ATen 入口；这也解释了真实引擎生成窗口对这些入口零命中。

## 6. 结论与边界

- 主入口 `_efficient_attention_forward`: 原生/FlagGems 均不可用，
  六返回值无法取得；代表模型参数待补，当前无真机可复现的消费路径，
  不提交最小修复，登记为路由边界与缺口。
- `_scaled_dot_product_efficient_attention`: fp16/bf16/fp32 与 causal fp16
  的 output/LSE 在固定输入重复 3 次下全部通过（rel 5e-2）；支持范围以本次
  JSON 为准。packed/变长、window、dropout、反向未测。
- `_flash_attention_forward` / `_scaled_dot_product_flash_attention`:
  FlagGems 设备假设错误（`Expected a npu device, but got: cuda`），不可用。
- 实际引擎路径 = `F.sdpa`/vLLM-Ascend → CANN `npu_fusion_attention`；
  与 ATen 低层入口的映射已现场记录。
- 环境: CANN 9.0 / torch_npu 2.10 / FlagGems 5.3.5 / triton-ascend 3.5.1；
  采集使用空闲物理 chip 2（profile 锁默认卡 0 当日被租户服务占用）。
- 证据状态: 已采集、待审阅。


## 7. 结论范围（复审确认）

- **本单完成的是四入口探针取证**（schema/原生/FlagGems/实际路由/数值判据），
  仍保持 open；**不能**表述为四入口完整实现或已关闭。
- 主入口 `_efficient_attention_forward` 的 NPU/FlagGems 实现缺口、代表模型、
  实际调用点与参数仍由台账维护方/智源侧提供后继续跟踪。
- 当前可接受范围仅限本报告列出的已测配置（efficient SDPA fp16/bf16/fp32
  + causal fp16；packed/变长、window、dropout、反向未测）。
