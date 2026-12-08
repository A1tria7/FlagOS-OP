# Ascend 910 attention 四入口探针报告（issue #73）

> 采集: 2026-12-08, Ascend910_9382 · CANN 9.0.0 · torch 2.10.0+cpu ·
> torch_npu 2.10.0 · FlagGems 5.3.5 · triton-ascend 3.5.1
> 原始 JSON: [ascend910_attention_probe.json](out/ascend910_attention_probe.json)
> 复现: `python3 probes/ascend910_attention_probe.py`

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
  需按六返回值契约补实现。

## 3. 同批三个入口

| 入口 | 原生 NPU | FlagGems 5.3.5 启用后 | 结果 |
|---|---|---|---|
| `_scaled_dot_product_efficient_attention` | ❌ 同 CPU fallback 错误 | ✅ fp16/fp32 可用；bf16 **输出错误** | 见 §3.1 |
| `_flash_attention_forward` | ❌ 同 CPU fallback 错误 | ❌ `ValueError: Expected a npu device, but got: cuda` | FlagGems 实现内部使用 CUDA 设备假设，NPU 不可用 |
| `_scaled_dot_product_flash_attention` | ❌ 同 CPU fallback 错误 | ❌ 同上 | 同上 |

### 3.1 `_scaled_dot_product_efficient_attention`（四返回值，BHSD）

FlagGems 启用后真机结果（B=2,H=4,S=64,D=32; CPU fp64 参考）:

| dtype | output rel | LSE vs 自然对数 rel | 返回值 |
|---|---:|---:|---|
| fp16 | 2.3e-4 | **1.0e-7** | output (2,4,64,32) fp16; logsumexp (2,4,64) fp16; philox_seed/offset 0 维 |
| fp32 | 1.9e-7 | **1.0e-7** | 同上（LSE fp32） |
| bf16 | **2.06（错误）** | 0.247（错误） | 输出无效——FlagGems Ascend bf16 路径缺口 |
| fp16 + causal | 3.0e-4 | — | mask 生效 |

- LSE 为**自然对数**（log2 对照 rel≈0.307，可排除 log2 单位）。
- 可复用范围: fp16/fp32 + dropout=0；bf16 不可复用（如实登记缺口）。
- 四返回值齐全；philox seed/offset 在 dropout=0 下为 0 维张量（与
  CUDA 语义一致）。

## 4. 返回值/`max_seqlen` 契约

- `_efficient_attention_forward`: 六返回值 schema 已确认（§1）；NPU 无实现，
  `max_seqlen_batch_q/k` 及有效序列区 LSE 无法在本栈取得。
- `_scaled_dot_product_efficient_attention`: 四返回值（output/logsumexp/
  philox_seed/philox_offset）均已取得；LSE 有效区对拍见 §3.1。
- flash 两入口: 原生/FlagGems 均失败，返回契约为 schema 声明（§1），
  本栈无实测值。

## 5. 实际模型路由（ATen 入口 ↔ 厂商 API）

- `torch.nn.functional.scaled_dot_product_attention` 在 NPU 上可用，
  输出 vs fp64 rel 3.3e-4（B=2,H=4,S=64,D=32 fp16）——torch_npu 将其
  路由到 CANN 融合 attention，而非上述四个 ATen 低层入口。
- 厂商融合 API 直调（BNSD）:
  `torch_npu.npu_fusion_attention(q,k,v,head_num,"BNSD",...)->(out,
  softmax_max, softmax_sum, seed, offset, numels)`，真机输出 vs fp64
  rel 3.3e-4，7 返回值形状现场记录（JSON `sdpa_route`）。
- vLLM-Ascend 源码中的 attention backend 直接调用
  `npu_fusion_attention`/`npu_fused_infer_attention`（文件清单落盘）——
  即代表模型实际路由是 vendor fused API，**不经过**本 issue 的四个
  ATen 入口；这也解释了真实引擎生成窗口对这些入口零命中。

## 6. 结论与边界

- 主入口 `_efficient_attention_forward`: 原生/FlagGems 均不可用，
  六返回值无法取得；代表模型参数待补，当前无真机可复现的消费路径，
  不提交最小修复，登记为路由边界与缺口。
- `_scaled_dot_product_efficient_attention`: fp16/fp32 可复用（四返回值
  与 LSE 自然对数均对拍通过）；bf16 输出错误，登记为 FlagGems Ascend
  缺口。
- `_flash_attention_forward` / `_scaled_dot_product_flash_attention`:
  FlagGems 设备假设错误（`Expected a npu device, but got: cuda`），不可用。
- 实际引擎路径 = `F.sdpa`/vLLM-Ascend → CANN `npu_fusion_attention`；
  与 ATen 低层入口的映射已现场记录。
- 环境: CANN 9.0 / torch_npu 2.10 / FlagGems 5.3.5 / triton-ascend 3.5.1；
  check_env 的 triton 项为已知源码树限制。
- 证据状态: 已采集、待审阅。
