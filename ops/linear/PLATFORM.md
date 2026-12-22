# 平台绑定清单（Platform Binding）— thead-ppu

> 环境锁定: flagos-ppu-wt-dev 基座: torch 2.10.0 / triton 3.6.0 / flagtree 0.6.1+ppu3.6（wheel 损坏在册）/ python 3.12.3; 无 flag_gems
> 用卡 6（物理卡号口径, sdpa PLATFORM §3c-2）;
> 跨平台移植时逐项重验, 不要把单平台实验结果当成普适行为。

| 绑定项 | 结论 |
|---|---|
| 注册 key | `AutogradCUDA`（thead 范式, 组合反向） |
| redispatch 键 | **后端键 CUDA**（CompositeExplicitAutograd 落组合分解, 累加序不同 → 半精度分化, bf16 LN 差 0.031 同源实证） |
| 反向 | 组合式（gW / Wᵀg / bias 求和; aten::matmul 组合, 无同键递归） |
| 边界 | inference_mode 零命中（#19.3）; 3D batched no-bias bf16 err 1.5e-5 |

---

## C2 基键直调口径（2026-11-28, thead-ppu-c2 锁定栈实证）

- **为什么需要**: 真实 vLLM EngineCore 前向运行在 `torch.inference_mode()`,
  `AutogradCUDA` 注册零命中（known-issues #19.3）→ C2 注入必须用**基键
  CUDA**; 而基键注册后 `linear_ppu` 的同名 CUDA redispatch 重入自身
  （RecursionError, 本栈复现）→ 基键口径使用 `linear_ppu_direct`:
  按 ATen LinearAlgebra 复刻原生分解（常规形态 reshape 2D + `addmm`/`mm`;
  weight 1D → `mv`/`dot`; 末维不匹配 → `matmul(input, weight.t())` 组合,
  同进程注册 ops.matmul 时路由到 matmul 交付, 族行为）。
- **逐位一致实证**: 本栈 torch 2.11.0 真机: 2D/3D/1D 输入/无 bias/
  1D weight 全部与原生逐位一致; C2 引擎内自检 143 次调用
  （A1_LINEAR_SELFCHECK）max|diff|=0.0（含 bf16——tiny-GPT-2 实际运行
  dtype 为 bf16）。
- **边界**: 基键注册覆盖该栈挂在 CUDA 键上的 autocast 粘合
  （autocast_mode.cpp 同键覆盖告警）→ 仅用于 C2 注入子进程（推理消费）;
  生产注册仍 AutogradCUDA。原生 `aten::linear` 为 CompositeImplicitAutograd
  组合（本栈无独立 CUDA kernel）。
- **引擎证据**: `reports/e2e_vllm_c2_thead-ppu-c2.json`（双 consumer
  token 逐位一致 + 命中计数）。


---

## Ascend 910（issue #72, 2026-12-08）

- 环境: Ascend910_9382 / CANN 9.0.0 / torch 2.10.0+cpu / torch_npu 2.10.0 /
  FlagGems 5.3.5 / triton-ascend 3.5.1; C2 profile `ascend910-c2-vllm`
  （采集时物理 chip 2，其他卡被租户占用）。
- 实现: ATen 原生组合分解（addmm/mm）（`kernel/ascend910.py`，公共分解在 `common/ascend_dense.py`）。
- 注册: 双键 **`AutogradPrivateUse1` + `PrivateUse1`**——grad/no_grad 走
  Autograd 键、inference_mode 走基键（`items.dispatch` 真机三口径表）。
- 边界: 非 NPU / 其他 dtype 显式报错; 归约族/gelu 组合路径比厂商 fused
  kernel 慢（见性能分册），精度达标。
- 证据: [probes/ascend910_dense_p0_report.md](../../probes/ascend910_dense_p0_report.md)
  · `probes/out/ascend910_dense_p0_probe.json` · `probes/out/ascend910_dense_c2.json`
  · `reports/perf_linear_ascend910.json`；C2：SmolLM2 生成命中 2057 / GPT-2 153。
## 2. p800-kunlunxin（issue #64, 本轮）

> 环境锁定: `flagos-p800-gems5-vllm0202-dev`（check_env 9/9; 环境锁
> p800-kunlunxin-gems5）; `cuda:1` = 物理 XPU2（XPU1 有 KL_XID 历史）。
> 取证: probes/p800_dense_sparse_report.md（PR for issue #65）§2.1/§2.2/§2.4。

| 绑定项 | 结论 |
|---|---|
| 注册 key | `AutogradCUDA`（实测拦截 grad/no_grad/aten 直调; inference_mode 零命中 = known-issues #19.3 边界） |
| redispatch 键 | 后端键 CUDA → 组合分解 → 厂商 addmm/mm（与直调逐位一致） |
| 原生精度 | fp16 rel 3.8e-4 / bf16 3.8e-3 / fp32 3.8e-7（含梯度; 2D/3D×bias、非连续、1D 输入、1D weight） |
| **真实落点** | 本栈 F.linear/nn.Linear 被 torch_xmlir 替换为 hydrax 融合路径——**不经过 aten::linear**（torch.ops.aten.linear 直调命中; C2 按 routing boundary 记录, 探针 §2.2） |
| 安装版 FlagGems | 无 `_kunlunxin/ops/linear.py`; `flag_gems.enable()` 后 linear→mm/addmm（autotune=0 容器默认下 K∈(64,256) 非整倍数形状算错、fp16 反向 NaN）→ 不路由 |

## mlu590

| 绑定项 | 实现与边界 |
|---|---|
| 后端 | `kernel/mlu590.py`，用 `mm`/`mv`/`dot` 加 bias 组合，底层使用 MLU 原生 GEMM |
| runtime | `torch_mlu`，设备 `mlu:0` |
| 注册 key | `AutogradPrivateUse1` + `PrivateUse1` 双键，覆盖训练和推理 |
| 输入 | 同设备、同 dtype 的 FP32/FP16/BF16；支持 1D、2D、ND、有/无 bias、非连续与空维 |
| 反向 | 公共组合反向；输入、权重和 bias 梯度分别计算 |
| 验证状态 | 兼容性环境真机三层、黄金 146/146 和 12 条性能通过；锁定环境待复验 |

[实现](kernel/mlu590.py) · [报告](REPORT.md)

## biren / biren-c2-vllm

| 绑定项 | 实现与边界 |
|---|---|
| 后端 | `kernel/biren.py`，用 SUPA 二维 matmul 加 bias 组合 |
| runtime | `torch_br` + `br_generator`，设备 `supa:0` |
| 注册 key | `AutogradPrivateUse1` + `PrivateUse1` 双键，覆盖训练和推理 |
| 输入 | FP32/BF16；支持 1D、2D、ND、有/无 bias、非连续与空维 |
| 反向 | Biren 专用二维 matmul 组合，显式计算输入、权重和 bias 梯度 |
| 边界 | BR10x 不支持 FP16；Triton 无可用 Biren backend；FlagGems 未安装 |
| 验证状态 | 真机三层、黄金 97/97 和 8 条性能通过；反向公式和双键注册 CPU 回归通过 |

[实现](kernel/biren.py) · [报告](REPORT.md)
