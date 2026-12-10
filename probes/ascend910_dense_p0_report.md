# Ascend 910 稠密组七入口真机报告（issue #72）

> 采集: 2026-12-08, Ascend 910_9382（npu-smi 型号; issue 称 910C, 以实测
> 型号登记）· CANN 9.0.0 · torch 2.10.0+cpu · torch_npu 2.10.0 ·
> FlagGems 5.3.5 · triton-ascend 3.5.1 · python 3.11.15
> 原始 JSON: [ascend910_dense_p0_probe.json](out/ascend910_dense_p0_probe.json) ·
> C2: [ascend910_dense_c2.json](out/ascend910_dense_c2.json)
> 设备口径: 采集时 profile 锁默认卡 0 被其他租户 DeepSeek 服务占用（HBM
> 61.5/64 GiB），改用空闲物理 chip 2：`ASCEND_RT_VISIBLE_DEVICES=2`
> （torch 可见集合内为 `npu:0`）。C2 记录同口径。

## 1. 入口、后端与边界（逐入口）

| 台账序号 | 入口 | 原生可用性 | 交付实现（优先复用） | dtype | 回退/边界 |
|---|---|---|---|---|---|
| 9 | `aten.linear` | ✅ CompositeImplicitAutograd → 厂商 addmm/mm | `kernel/ascend910.py`: ATen 分解复刻（addmm/mm/matmul） | fp16/bf16/fp32 | 非 NPU/其他 dtype 显式报错 |
| 16 | `aten.layer_norm` | ✅ | fp32 统计量归约组合（mean/var/rsqrt） | fp16/bf16/fp32 | 反向委托 `native_layer_norm_backward` |
| 17 | `aten.native_layer_norm` | ✅（mean/rstd 恒 fp32） | 同式组合三元组 | fp16/bf16/fp32 | 公开入口 `layer_norm` 的底层入口; C2 模型不多走 |
| 20 | `aten.gelu` | ✅ | 复用 FlagGems 5.3.5 CANN pow 修复实现（wt-2026-09-10）; flag_gems 缺席退化 float 指数 torch 组合 | fp16/bf16/fp32 | none/tanh 前向+反向均验收 |
| 32 | `aten.matmul` | ✅ 分形态 dot/mv/mm/bmm | 同式分形态路由（复用厂商 GEMM） | fp16/bf16/fp32 | 广播批维经 bmm 展开 |
| 40 | `aten.softmax.int` | ✅ | fp32 域 max/exp/sum 组合（dtype/h2f 语义对齐） | fp16/bf16/fp32 | half_to_float 输出 fp32 |
| 41 | `aten._softmax` | ✅ | 同式原语组合 | fp16/bf16/fp32 | 公开 `softmax.int` 内部落点 |

安装版 schema（真机打印，节选）:

```
aten::linear(Tensor input, Tensor weight, Tensor? bias=None) -> Tensor
aten::layer_norm(Tensor input, SymInt[] normalized_shape, Tensor? weight=None,
                 Tensor? bias=None, float eps=1e-05, bool cudnn_enable=True) -> Tensor
aten::native_layer_norm(Tensor input, SymInt[] normalized_shape, Tensor? weight,
                 Tensor? bias, float eps) -> (Tensor, Tensor, Tensor)
aten::gelu(Tensor self, *, str approximate="none") -> Tensor
aten::matmul(Tensor self, Tensor other) -> Tensor
aten::softmax.int(Tensor self, int dim, ScalarType? dtype=None) -> Tensor
aten::_softmax(Tensor self, int dim, bool half_to_float) -> Tensor
```

## 2. 原生精度（CPU fp64 判卷，`items.native`）

覆盖: linear 2D/3D 批维 + bias + 梯度; layer_norm 家族 2D/3D + 统计量
（mean/rstd fp32、形状 `[2,4,1]`）; gelu none/tanh 前向+反向; matmul
2D/3D/广播/1D dot/mv; softmax.int 与 _softmax（h2f）。

| 入口 | 最差 rel（fp16 / bf16 / fp32） | 结论 |
|---|---|---|
| linear | 3.2e-4 / 2.6e-3 / 1.4e-7 | 前向与 gx/gw/gb 全过 GEMM 5e-2 |
| layer_norm | 2.7e-4 / 2.1e-3 / 1.0e-7 | gx/gw/gb 同量级; mean/rstd rel ≤1.5e-3 |
| native_layer_norm | 同上 | mean/rstd **fp32**、形状 `(B,...,1)`（真机核对） |
| gelu | 3.3e-4 / 2.1e-3 / 1.2e-4 | none/tanh 前反向均过 1e-2/1e-5 |
| matmul | 4.2e-4 / 4.2e-3 / 1.8e-7 | 含广播批维与 1D 折叠 |
| softmax.int | 3.6e-4 / 2.6e-3 / 4.7e-8 | h2f 输出 fp32 核对 |
| _softmax | 3.6e-4 / 2.6e-3 / 4.7e-8 | h2f True/False 均核对 |

## 3. A1 实现精度与同步计时（`items.a1`，1024×1024 / linear 1024×4096）

| 入口 | dtype | A1 vs 原生 rel | A1 ms | 原生 ms | 备注 |
|---|---|---|---|---|---|
| linear | fp16/bf16/fp32 | 0 / 0 / 0 | 0.129/0.130/0.411 | 0.127/0.129/0.411 | 同厂商 GEMM 路径 |
| matmul 2D | fp16/fp32 | 0 / 0 | 0.066/0.213 | 0.065/0.211 | 同厂商 GEMM |
| matmul 广播 | fp16/fp32 | 0 / 0 | 0.081/0.084 | 0.025/0.066 | bmm 展开 + 额外视图 |
| layer_norm | fp16/bf16/fp32 | 2.0e-4/3.1e-3/1.4e-7 | 0.144/0.142/0.114 | 0.025/0.025/0.025 | 组合路径 ~5x 慢于厂商 fused |
| native_layer_norm | 同上 | 同上 | 0.158/0.158/0.131 | 0.025/0.025/0.025 | 同上 |
| gelu | fp16/bf16/fp32 | 2.6e-5/3.2e-6/1.0e-7 | 0.122/0.119/0.119 | 0.019/0.018/0.019 | FlagGems 点式 kernel ~6x |
| softmax.int | fp16/bf16/fp32 | 2.6e-4/1.3e-4/9.4e-8 | 0.093/0.087/0.062 | 0.017/0.016/0.016 | 组合路径 |
| _softmax | fp16/bf16/fp32 | 5.1e-4/4.0e-3/9.4e-8 | 0.081/0.086/0.067 | 0.016/0.018/0.019 | 组合路径 |

结论: GEMM 族（linear/matmul）与原生逐位一致、同速；归约族（layer_norm/
softmax）精度达标但组合路径比厂商 fused kernel 慢约 4–6x，gelu 复用
FlagGems 修复实现慢约 6x——按 issue「优先复用」口径如实登记，留给后续
厂商 fused kernel 替换/FlagGems 优化，不作为本次阻塞。

## 4. 分发 key 口径（`items.dispatch`，aten::linear 代表）

| 注册 key | grad 命中 | no_grad 命中 | inference_mode 命中 | 反向 |
|---|---:|---:|---:|---|
| `AutogradPrivateUse1` | 1 | 1 | 0 | ✅ 有限 |
| `PrivateUse1` | 1 | — | — | ❌ `aten::linear_backward` 在 CPU 后端缺失（基键覆盖了 composite 的 autograd 包装） |
| **双键（交付口径）** | 1 | 1 | **1** | ✅ 有限 |

→ Ascend 交付统一注册 **AutogradPrivateUse1 + PrivateUse1 双键**：grad/
no_grad 由 Autograd 键拦截，inference_mode（真实 vLLM 引擎）由基键拦截；
实现内部调用不同名算子（addmm/mm/mean/exp 等）无同键递归。

## 5. FlagGems 5.3.5 对照（`items.flaggems`，1024×1024 fp16）

| 入口 | 启用后结果 | vs CPU fp64 原生 rel | ms | 选择 |
|---|---|---|---|---|
| layer_norm / native_layer_norm | ✅ | 0 | 0.120/0.127 | 精度 0 但慢于原生 fused; 交付用组合 |
| softmax / _softmax | ✅ | 0 | 0.070/0.073 | 同上 |
| gelu none/tanh | ✅（含 CANN 修复） | 1.3e-8 | 0.121/0.123 | **交付复用** |
| linear | ✅ | 4.1e-4（17.5ms） | 17.5 | 不采用（慢） |
| matmul | ✅ | 3.5e-4 | 0.015 | 对照 |

## 6. GELU(tanh) 整数指数反例回放（`items.gelu_replay`）

- 回放对象: FlagGems issue #5867 根因——CANN libdevice `pow` 查表缺
  `(fp32, int32)`，Triton `pow(x, 2)` 整型指数导致 `CompilationError:
  KeyError`；组织修复 FLAG-OP/geluFIX @ f07f222（`2 → 2.0` 热修层 +
  libdevice pow 泛化层）。
- **当前栈回放结果**: 独立 Triton kernel（`tl_extra_shim.pow`）int 指数
  与 float 指数均编译通过且数值正确（`int_exponent OK True`,
  `float_exponent OK True`）；geluFIX 仓库内**修复前** `gelu.py.orig`
  在 triton-ascend 3.5.1 上也编译通过——原 KeyError 在当前栈**未复现**，
  说明该栈 libdevice 分发器已兼容 int 指数；FlagGems 5.3.5 仍保留
  wt-2026-09-10 修复（`pow(x_fp32, 2.0)`），修复来源与适用版本如实保留。
- 修复后 gelu 验收: none/tanh × fp16/bf16/fp32 前向 rel ≤2e-3、反向
  rel ≤4e-3（CPU fp64 判卷，均过验收容差）。

## 7. 真实 vLLM-Ascend C2（`probes/ascend910_dense_c2.py`）

profile: `ascend910-c2-vllm`（证据记录以此 profile 归属）。
引擎: vLLM 0.20.2 editable + vllm-ascend 源码树（`VLLM_PLUGINS=ascend`），
`A1_DISPATCH_KEY=PrivateUse1` 双键注册，模型:
SmolLM2-135M（Llama 结构）与 tiny GPT-2; 两模型 baseline/injected
**token 逐位一致**（16 token × 2 prompt）。

| 入口 | SmolLM2 命中（init/gen） | GPT-2 命中（init/gen） | 判定 | 实际路由/备注 |
|---|---:|---:|---|---|
| linear | 2178（121/2057） | 162（9/153） | **C2 生成消费** | nn.Linear |
| layer_norm | 0 | 90（5/85） | **C2 生成消费** | SmolLM2 用 RMSNorm; GPT-2 消费 |
| native_layer_norm | 0（runner 探针 1） | 0（runner 探针 1） | C2-routing-boundary | 公开 layer_norm 被 A1 拦截后走组合; 引擎内直调探针可调通 |
| matmul | 10（10/0） | 10（10/0） | C2-routing-boundary | 注意力走 vendor fused; 引擎内定向探针逐位一致 |
| softmax.int | 3（3/0） | 3（3/0） | C2-routing-boundary | vLLM v1 采样/预热路径; 生成窗口 0 |
| _softmax | 0（runner 探针 1） | 0（runner 探针 1） | C2-routing-boundary | 引擎走 `_softmax` 的路径被 fused attention 取代 |
| gelu | 0 | 36（2/34） | **C2 生成消费** | SmolLM2 hidden_act=silu; GPT-2 消费 |

引擎内定向探针（baseline/injected 同输入）: matmul/native_layer_norm 输出
逐位一致（tol=0）；softmax/_softmax 最大单元素差 1.5e-5/3.1e-5、sum 差
2.4e-4/1.9e-4，按预先声明的 1e-2 容差判定通过（复审第 2 点）。
C2 采集器同时校验：双跑执行、token 非空、生成窗口有效、runner/worker
身份完整、7 个请求入口均完成注册、基线计数目录为空（父进程设置
`FLAGOS_A1_ATEN_INJECT=1` 时基线仍不继承注入）。任一缺失/越界 → FAIL。

延迟（generate 墙钟，单次）: SmolLM2 base 0.627s / inj 1.562s;
GPT-2 base 0.988s / inj 0.574s。首跑含 FlagGems Triton 编译与计数落盘
开销，不作为性能门禁；算子级同步计时见 §3。

## 7.1 复审修订（复审轮 2：`387e66c`；轮 3：`b2df7cc`；轮 4：`31aca47`）

- Softmax/_softmax：改为**统一 fp32 归约后按接口 dtype cast**；65,536 个
  FP16 零输入不再全零（行和=1），`(2,0)` 空维直接返回空张量。回归见
  `tests/unit/test_ascend_dense_contract_cpu.py` 与两算子 kernel 层。
- LayerNorm 家族：新增 `normalized_shape`/weight/bias 形状校验，`(2,3)` +
  `normalized_shape=(2,)` 等原生拒绝口径不再静默归一化；CPU 与 NPU
  回归均入档。
- C2 采集器：基线/注入独立计数目录（基线为空）；父进程注入环境显式
  隔离；缺模型/缺窗口/缺 worker/缺入口注册/探针越界 → `status=FAIL`；
  softmax 归因更正为**预热 3 次、生成 0**（原始 JSON 为准）。
- 复审轮 3（commit `b2df7cc`）新增：
  ① Softmax 显式 dtype **先 cast 输入再 fp32 归约**（fp32 `[10000.,10001.]`
  + dtype=fp16 原生对拍 `[0.5,0.5]`）；标量（0 维）softmax 恒 1；空张量
  先校验 dim（非法 dim 报 IndexError、合法空维返回空）；CPU+真机回归
  （`tests/unit/test_ascend_dense_contract_cpu.py` 与两算子 kernel 层）。
  ② C2 汇总 `_decide_status` 要求**两模型 `c2_ok` 均为真**（零命中模拟
  负例入单测）；计数文件清单移入临时目录上下文采集（本次 JSON
  `injected_count_files` 非空，28/30 项）。
- 复审轮 4（commit `31aca47`）：标量（0 维）改按长度一复用 fp32 归约——
  NaN/±Inf 标量为 NaN（与原生一致，不再 ones_like 特判）；`70000.` 显式
  fp16 溢出 → NaN；显式输出 dtype 限 fp16/bf16/fp32（int64/bool 转换前
  拒绝）；CPU 回归 + softmax/_softmax kernel_level NPU 对拍；dense probe
  与 C2 同 commit 重采（结论不变）。
- 原始结果：`probes/out/ascend910_dense_c2.json`（git_commit `31aca47`、
  源码 SHA256/脏文件清单已入 JSON）与 `probes/out/ascend910_dense_p0_probe.json`
  （dense probe 同 commit 重采，各项 rel/计时与上轮一致）。

## 8. 复现命令

```bash
# 探针（七入口原生/A1/FlagGems/分发/gelu 反例）
python3 probes/ascend910_dense_p0_probe.py

# 三层验证（每算子）
cd ops/<op> && python3 test/kernel_level.py ascend910 \
  && python3 test/op_level.py ascend910 \
  && python3 test/framework_level.py ascend910
python3 script/check_accuracy.py --impl native --device npu:0
python3 script/bench_perf.py --device npu:0 \
  --json-out reports/perf_<op>_ascend910.json

# 真实引擎 C2（物理 chip 2; 两模型双跑 + 引擎内探针）
ASCEND_RT_VISIBLE_DEVICES=2 python3 probes/ascend910_dense_c2.py
```

## 9. 交付边界

- 设备型号如实登记为 `Ascend910_9382`（issue 称 910C）；CANN 9.0 /
  torch_npu 2.10 / FlagGems 5.3.5 与仓库 Ascend 环境锁一致。
- 环境锁 check_env 的 triton 项为已知限制（triton-ascend 源码树无
  dist-info），`import triton.__version__` 实测 3.5.1。
- native_layer_norm / matmul / softmax / _softmax 在真实引擎生成窗口
  未命中——按 C2-routing-boundary 登记，附实际路由与引擎内定向探针；
  不声称完整 C2。
- 归约族/gelu 的 A1 实现慢于厂商 fused kernel，精度达标；后续可用
  torch_npu fused 或 FlagGems 优化替换，不改变注册/证据口径。
- 证据状态: 已采集、待维护者审阅（`complete-pending-review`）。
