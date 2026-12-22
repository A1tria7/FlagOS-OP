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


## 7.1 主入口适配（issue #73 收尾, 2026-12-10, PR 合入后）

新增 `ops/efficient_attention`（A1 双键注册）适配六返回值主入口：
稠密 BSHD 组装 → FlagGems 四返回值入口 + max_seqlen/philox 契约。
探针新增 `a1_registered` 项，真机结果（B=2,S=64,H=4,D=32，rel 判据 5e-2）:

| 输入 | n_returns | output rel | LSE rel（自然对数） | max_seqlen | numerical_pass |
|---|---:|---:|---:|---|---|
| fp16 | 6 | 3.315e-4 | 1.152e-7 | [64, 64] | ✅ |
| bf16 | 6 | 3.212e-3 | 1.162e-7 | [64, 64] | ✅ |
| fp32 | 6 | 3.681e-7 | 1.118e-7 | [64, 64] | ✅ |
| fp16 + causal | 6 | 3.165e-4 | 1.013e-7 | [64, 64] | ✅ |

- 调度路径: A1 双键（AutogradPrivateUse1+PrivateUse1）→
  `ops/efficient_attention/kernel/ascend910.py` 组装 → FlagGems
  `_scaled_dot_product_efficient_attention` → CANN/Triton-Ascend。
- 三层验证: kernel（含反向 dq/dk/dv fp64 对拍）/op（双键三口径拦截）/
  framework（mini self-attention 直接消费，out_rel 4.3e-4）全绿。
- 范围: dropout_p=0、无 packed/window/SQ≠SK bottom-right（显式拒绝）。
- 原生路径适配前 `NotImplementedError` 的原始记录保留（native 项），
  作为适配前基线；FlagGems 未注册六返回值入口的结论同样保留。


## 7.2 复审 #81 修订（2026-12-10, head `bd65d3a`）

按 PR #81 审阅意见四项修订：

1. **LSE 形状/可微性**：缺省 `compute_log_sumexp` 返回 **(B,H,0)**（上游
   PyTorch 2.10 稠密契约，此前为 (0,)）；自定义 Function 仅 **output
   可微**——lse/philox/max_seqlen 经辅助通道传出（上游梯度契约）；kernel
   层对两开关分别断言（形状、`requires_grad`、梯度有限）。
2. **bias 边界**：本轮只覆盖无 bias 路径，`attn_bias` 非 None 一律
   `NotImplementedError`（显式拒绝，不再仅查设备类型）。
3. **探针退出码**：`a1_registered` 用例失败/缺例 → **rc=1**（JSON 保留）；
   `_numerical` 对六返回值逐项核对（out 4 维/lse 3 维/philox 0 维/
   max_seqlen 正整数/dtype 齐备/output·LSE 误差）。干净提交重采：
   fp16 3.315e-4、bf16 3.212e-3、fp32 3.681e-7、causal fp16 3.165e-4，
   LSE rel ~1.1e-7，all_pass=true（`probes/out/ascend910_attention_probe.json`
   ，git_commit `4b1c6cf`；采集脚本修正提交 `bd65d3a`）。
4. **黄金 + 性能**：`goldendata/inputs_spec.yaml` + `script/gen_golden.py`
   （fp64 CPU 参考，BSHD→BHSD 对齐）+ `script/check_accuracy.py`：
   **6/6 PASS**（worst_out 7.8e-3、worst_grad 3.1e-2，反向按 GEMM 档
   5e-2；命令见 README）。`ops.efficient_attention.a1` 登记
   `common/perf_registry.py`；ascend910 基线 **0.294ms**（干净树采集，
   git_commit `78d630b`），同环境独立复跑 **0.257ms（-12.6%，OK，
   FAIL 0/WARN 0/NEW 0）**——`probes/out/ascend910_perf_compare_gate.md`。

mini consumer 参考续步 dtype 已修（fp32 参考转回 x.dtype 再拼接，
framework_level 重跑 out_rel 4.3e-4 / next_rel 4.2e-4）。


## 7.3 复审 #81 二轮修订（2026-12-10, head `30e47a7`）

1. **并发前向**：`_EffAttnFn` 改为返回 `(out, lse, seed, offset)` 四元组，
   辅助张量 `mark_non_differentiable`（上游契约仅 output 可微）；移除
   进程全局 `_LAST_AUX`（训练/推理交错 KeyError 根因）；底层调用
   3 次/前向 → **1 次**；去掉无条件 /tmp trace 写入。kernel 层新增
   训练/推理两路交错 + LSE 开关梯度断言。
2. **探针退出码**：`--item a1_registered` 单项失败 → rc=1；主进程按
   gate 后 rc 聚合（修复 gate 局部变量与计数器同名冲突）；`_numerical`
   增加 philox int64 标量与 `max_seqlen` 和 out/lse 实际序列长一致性
   （拒绝 [1,1] 假长度与错误 dtype）。干净树重采：git_commit `577587a`，
   4/4 all_pass（fp16 3.315e-4 / bf16 3.212e-3 / fp32 3.681e-7 /
   causal 3.165e-4，LSE ~1.1e-7，max_seqlen [64,64]）。
3. **perf 平台范围**：`ops.efficient_attention.a1` 仅 ascend910 入选
   （cpu/thead/p800 显式排除，registry 测试覆盖）；公共 compare 报告
   恢复 #72/#74 原 52 条结果（0bae3d1 版）；Attention 单独归档
   `probes/out/ascend910_efficient_attention_perf_compare.md`
   （基线 0.294ms → 复跑 0.257ms，-12.6%，OK）；性能分册更正。
4. **精度矩阵**：黄金扩为 **162 例**——3 形状（S=64/50/17，含非整块）
   × 3 seeds × 2 mask × {standard, zeros_q, large_values} × 3 dtype；
   out/lse/梯度统一**相对误差**，梯度按 GEMM 档 5e-2；**162/162 PASS**
   （worst_out_rel 6.0e-3 / worst_grad_rel 1.4e-2）。


## 7.4 复审 #81 三轮收口（2026-12-10, head `24a9b92`）

| 自测场景 | 结果 |
|---|---|
| 同一小张量在 train/no_grad/inference 省略 LSE | 三模式均返回六项；LSE fp32 **(2,4,0)**；LSE 不可微；train 反传梯度有限（kernel_level 表 1 断言） |
| 显式 compute_log_sumexp=True | LSE 不可微 fp32 (2,4,64)；output/LSE vs fp64 对齐（fp16 3.315e-4/1.15e-7）；黄金梯度判据通过 |
| 探针单项 `--item a1_registered`（正例） | **rc=0** |
| 探针整组（正例） | **rc=0**，JSON git_commit `27d376d`，4/4 all_pass |
| 探针负例（注入 fail/drop/bad_dtype/bad_len） | 单项 **rc=1** ×4；整组 fail/drop/bad_len **rc=1** 且 `gate_failed` 指出具体用例（如 drop→['causal_fp16']、bad_len→4 例全部 "max_seqlen=[1,1] 与实际序列长不一致"） |

- 实现路径: A1 双键 → `kernel/ascend910.py` 组装 → FlagGems 四返回值入口
  （一次性调用，`mark_non_differentiable` 辅助输出）。
- 命令与退出码: `python3 probes/ascend910_attention_probe.py --item
  a1_registered` / 整组 `python3 probes/ascend910_attention_probe.py`
  （负例经 `PROBE_A1_INJECT=<fail|drop|bad_dtype|bad_len>` 注入，测试专用）。
- CPU 回归: gate 共享判定 4 态负例 + 正例（`tests/unit/
  test_perf_registry_case_selection.py::test_probe_a1_gate_cpu`）；
  `pytest tests/unit` **284 passed**。
- 默认推理 LSE 实测 shape: **(2, 4, 0)**（fp32）。


## 7.5 复审 #81 四轮收口（2026-12-10, head `c3f2479`）

- **contract 校验从输入推导预期**：`_numerical_with_contract(entry,
  expected_returns, q_meta, k_meta)`——out (B,S,H,D) 且 dtype==输入、
  LSE (B,H,Sq) fp32（关闭时 (B,H,0)）、philox 0 维 int64 标量 ×2、
  returns[4]/[5] == Sq/Sk；errors 为**字段级**诊断。a1 四组用例的
  `ok` 全部由该函数计算（不再有手工置 False 旁路）。
- **负例注入改 raw 级真实返回值**：`bad_out_dtype`（out→fp32）、
  `bad_lse_dtype`（lse→fp64，经 CPU 规避 NPU double 限制）、
  `bad_k_len`（returns[5]=1）；`fail`/`drop` 保留。
- **910C 回放（评审回放表对齐）**:

| 回放输入 | 单项 rc | 整组 rc | 诊断 |
|---|---|---|---|
| 原样归档 | 0 | 0 | — |
| bad_out_dtype（仅改 output dtype） | 1 | 1 | `output dtype torch.float32 != input dtype torch.float16` |
| bad_lse_dtype（仅改 LSE dtype） | 1 | 1 | `lse dtype torch.float64 != torch.float32` |
| bad_k_len（仅改第 6 项 K 长度=1） | 1 | 1 | `max_seqlen_batch_k expected 64, got 1` |

- CPU 回归：`tests/unit/test_perf_registry_case_selection.py::
  test_probe_a1_gate_cpu`（正例 + 三负例，`ok` 由真实校验计算）；
  `pytest tests/unit` **284 passed**。JSON: `probes/out/
  ascend910_attention_probe.json`（git_commit `c3f2479`，4/4 all_pass）。


## 7.6 复审 #81 五轮收口（2026-12-10, head `3ce87b1`）

- **NaN 判定回归**：`_numerical_with_contract` 的 rel 判定改为
  `math.isfinite(value) and 0 <= value <= limit`（原 `v > limit` 会放过
  NaN——NaN 前向的误差归约同为 NaN）。
- **CPU 回归**：`test_probe_a1_gate_cpu` 新增两个 NaN 样例——每次只改
  base_fp16 的一个**实际误差值**（`out_rel_all=[nan]` /
  `lse_rel_all=[nan]`），由真实判定函数计算：均 `numerical_pass=False`，
  `contract_errors` 指明字段（"output/lse rel ... must be finite and
  in [0, limit]"）。
- **910C 归档重采**：原样 4/4 all_pass（fp16 3.315e-4 / bf16 3.212e-3 /
  fp32 3.681e-7 / causal 3.165e-4，LSE ~1.1e-7 均有限）；正例整组
  rc=0。JSON 的 `git_commit` 为被测提交 `70caefc`，归档随 `3ce87b1` 提交。
