# 平台绑定清单（Platform Binding）— thead-ppu

> 环境锁定: flagos-ppu-wt-dev 基座: torch 2.10.0 / triton 3.6.0 / flagtree 0.6.1+ppu3.6（wheel 损坏在册）/ python 3.12.3; 无 flag_gems
> 用卡 6（物理卡号口径, sdpa PLATFORM §3c-2）;
> 跨平台移植时逐项重验, 不要把单平台实验结果当成普适行为。

| 绑定项 | 结论 |
|---|---|
| 注册 key | `AutogradCUDA`（thead 范式, 自带反向） |
| 反向 | `native_layer_norm_backward` 原生委托（真机可用; 该栈未暴露 `layer_norm_backward` Python 绑定, 层语义同式） |
| forward | 借道 `aten::native_layer_norm` 三元组（mean/rstd 供反向; 与公开 API 语义一致） |
| 边界 | inference_mode 零命中（#19.3） |

---

## C2 基键直调口径（2026-11-28, thead-ppu-c2 锁定栈实证）

- 基键注册后同名 redispatch 重入自身 → 基键口径使用 `layer_norm_ppu_direct`:
  成对委托原生 `aten::native_layer_norm`——并**显式走 `.out` 重载**:
  同进程注册 ops.native_layer_norm（C2 全量注册）时该调用落入其
  `.out` 基键直调 → **双 ATen 入口同链路消费, 命中分别计数**
  （engine → aten::layer_norm（注入）→ native_layer_norm.out（注入）→
  厂商 kernel）; native_layer_norm 未注册时直达原生 `.out`（逐位一致）。
- **逐位一致实证**: 本栈真机 layer_norm ≡ native_layer_norm[0]
  （成对委托依据, 三 dtype）; C2 引擎双跑 token 逐位一致
  （tiny-GPT-2 引擎前向 95 次命中, nn.LayerNorm 自然消费）。
- **边界**: 生产注册仍 AutogradCUDA; 基键口径仅 C2 注入子进程。


---

## Ascend 910（issue #72, 2026-12-08）

- 环境: Ascend910_9382 / CANN 9.0.0 / torch 2.10.0+cpu / torch_npu 2.10.0 /
  FlagGems 5.3.5 / triton-ascend 3.5.1; C2 profile `ascend910-c2-vllm`
  （采集时物理 chip 2，其他卡被租户占用）。
- 实现: fp32 统计量归约组合 + 原生反向（`kernel/ascend910.py`，公共分解在 `common/ascend_dense.py`）。
- 注册: 双键 **`AutogradPrivateUse1` + `PrivateUse1`**——grad/no_grad 走
  Autograd 键、inference_mode 走基键（`items.dispatch` 真机三口径表）。
- 边界: 非 NPU / 其他 dtype 显式报错; 归约族/gelu 组合路径比厂商 fused
  kernel 慢（见性能分册），精度达标。
- 证据: [probes/ascend910_dense_p0_report.md](../../probes/ascend910_dense_p0_report.md)
  · `probes/out/ascend910_dense_p0_probe.json` · `probes/out/ascend910_dense_c2.json`
  · `reports/perf_layer_norm_ascend910.json`；C2：tiny GPT-2 生成命中 85。
## 2. p800-kunlunxin（issue #64, 本轮）

> 环境锁定/用卡同上; 取证 §2.1/§2.4。

| 绑定项 | 结论 |
|---|---|
| 注册 key | `AutogradCUDA`（grad/no_grad/直调命中; inference_mode 零命中 #19.3） |
| redispatch 键 | 后端键 CUDA → 组合分解 → 厂商 native_layer_norm |
| 原生精度 | fp16 3.7e-4 / bf16 2.1e-3 / fp32 1.1e-7（含三向梯度） |
| 数值边界 | 厂商单遍方差在 \|mean\|>>std 失稳（fp16 c=1000 偏移 rel 8.3e-2 / fp32 3.6e-2; fp32 近常量行 rstd 误差 47）→ `LN_P800_STABLE=1` opt-in 两遍 fp32 稳定路径（默认仍原生, 避免数据依赖分支的每调同步） |
| 安装版 FlagGems | LN 反向 INVALID PARAMETER（error 1）; c=1000 偏移 rel 9.5e-1; mean/rstd 契约不同（(M,)+输入 dtype vs 原生 (N,1)+fp32）→ 不路由 |
