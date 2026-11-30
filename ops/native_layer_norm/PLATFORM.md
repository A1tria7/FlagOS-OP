# 平台绑定清单（Platform Binding）— thead-ppu

> 环境锁定: flagos-ppu-wt-dev 基座: torch 2.10.0 / triton 3.6.0 / flagtree 0.6.1+ppu3.6（wheel 损坏在册）/ python 3.12.3; 无 flag_gems
> 用卡 6（物理卡号口径, sdpa PLATFORM §3c-2）;
> 跨平台移植时逐项重验, 不要把单平台实验结果当成普适行为。

| 绑定项 | 结论 |
|---|---|
| 注册 key | `AutogradCUDA`（thead 范式, 自带反向） |
| mean/rstd 形状 | PPU 原生返回 **keepdim 形状**（(16,1) vs CPU (16,)）且**恒 fp32**（半精度输入亦然）——值广播等价, 测试 reshape 对拍 |
| 反向 | `aten::native_layer_norm_backward`（真机可用, 2026-11-25 卡6） |
| 配对 | 与 ops/layer_norm 一一对应（公开 API 消费原语, op 层第 1b 步取证） |

---

## C2 基键直调口径（2026-11-28, thead-ppu-c2 锁定栈实证）

- 基键注册后同名 redispatch 重入自身（本栈复现）; 本算子为**原语**,
  两条备选直调路径真机排除:
  1. CE 键集 redispatch → ATen 组合分解与厂商 kernel **不逐位**
     （三 dtype + 非连续实证）——不可用;
  2. ``Library.impl`` 无法单独绑定 ``.default``（"default is not a
     legal overload name"）; 裸名绑定连 ``.default`` 一并拦截 → 直调
     内部无法再达原生（RecursionError）。
- **采用口径**: 只绑 ``native_layer_norm.out`` 重载（softmax.int 同款
  重载名绑定）: ``.default`` 保持原生（消费不中断, 逐位一致）, ``.out``
  由直调 impl 借道原生 ``.default`` 后写回——无回环。
- **消费计数归属**: 引擎链路 engine → aten::layer_norm（注入）→
  native_layer_norm.out（注入）→ 厂商 kernel——双入口同链路, 命中分别
  计数（tiny-GPT-2 前向 95 次）; 直接 ``.default`` 消费为原生直通
  （基键口径边界, 如实登记）。
- **边界**: 生产注册仍 AutogradCUDA。


---

## Ascend 910（issue #72, 2026-12-08）

- 环境: Ascend910_9382 / CANN 9.0.0 / torch 2.10.0+cpu / torch_npu 2.10.0 /
  FlagGems 5.3.5 / triton-ascend 3.5.1; C2 profile `ascend910-c2-vllm`
  （采集时物理 chip 2，其他卡被租户占用）。
- 实现: 同式组合三元组 + 原生反向（`kernel/ascend910.py`，公共分解在 `common/ascend_dense.py`）。
- 注册: 双键 **`AutogradPrivateUse1` + `PrivateUse1`**——grad/no_grad 走
  Autograd 键、inference_mode 走基键（`items.dispatch` 真机三口径表）。
- 边界: 非 NPU / 其他 dtype 显式报错; 归约族/gelu 组合路径比厂商 fused
  kernel 慢（见性能分册），精度达标。
- 证据: [probes/ascend910_dense_p0_report.md](../../probes/ascend910_dense_p0_report.md)
  · `probes/out/ascend910_dense_p0_probe.json` · `probes/out/ascend910_dense_c2.json`
  · `reports/perf_native_layer_norm_ascend910.json`；C2-routing-boundary：引擎生成窗口 0（公开入口被 A1 拦截走组合）；引擎内直调探针可调通。
## 2. p800-kunlunxin（issue #64, 本轮）

> 同 layer_norm 环境; 取证 §2.1/§2.4。

| 绑定项 | 结论 |
|---|---|
| 注册 key | `AutogradCUDA`（grad/no_grad/直调命中; inference_mode 零命中 #19.3） |
| redispatch 键 | 后端键 CUDA → XMLIR 厂商 kernel（本算子注册不占 CUDA 键, 与直调逐位一致） |
| 三返回值契约 | mean/rstd **keepdim 形状、恒 fp32**（与 CPU ATen 同、与 CUDA ATen 展平 (N,) 不同; FlagGems 为 (M,)+输入 dtype——三方互异, 本后端保持原生契约） |
| 原生精度 | 同 layer_norm（三向梯度真机对拍通过） |
| 数值边界 | 同 layer_norm（`LN_P800_STABLE=1` opt-in 稳定路径） |
