# 平台绑定清单（Platform Binding）— thead-ppu

> 环境锁定: flagos-ppu-wt-dev 基座: torch 2.10.0 / triton 3.6.0 / flagtree 0.6.1+ppu3.6（wheel 损坏在册）/ python 3.12.3; 无 flag_gems
> 用卡 6（物理卡号口径, sdpa PLATFORM §3c-2）;
> 跨平台移植时逐项重验, 不要把单平台实验结果当成普适行为。

| 绑定项 | 结论 |
|---|---|
| 注册 key | `AutogradCUDA`（thead 范式, 解析反向） |
| h2f 边界 | 厂商 h2f **仅支持 Half**（bf16/fp32 报 "conversion is supported for Half type only", 实证）→ 回退 fp32 域计算 + cast（数学等价） |
| 调用关系 | F.softmax → aten::softmax（ops/softmax）→ 内部落点 _softmax 原语; 单独注册原语时公开 API 不经 Python 注册面（op 层 public_hits=1 取证） |

---

## C2 基键直调口径（2026-11-28, thead-ppu-c2 锁定栈实证）

- 基键注册后同名 redispatch 重入自身（本栈复现）; 原语算子两条备选
  真机排除: CE 键集 redispatch（**逐位一致可行**——_softmax 组合即内核
  分发 wrapper, 三 dtype + h2f 真机逐位）与 ``.out`` 重载绑定。
- **采用口径**: 只绑 ``_softmax.out`` 重载（native_layer_norm.out 同款
  规避口径——``.default`` 无法单独绑定, 裸名绑定连 ``.default`` 拦截
  致回环）: ``.default`` 保持原生消费, ``.out`` 由直调 impl 借道原生
  ``.default`` 后写回。成对计数经 ops.softmax 直调显式 ``.out``。
- **边界**: 生产注册仍 AutogradCUDA; 直接 ``.default`` 消费为原生直通
  （基键口径边界, 如实登记）。


---

## Ascend 910（issue #72, 2026-12-08）

- 环境: Ascend910_9382 / CANN 9.0.0 / torch 2.10.0+cpu / torch_npu 2.10.0 /
  FlagGems 5.3.5 / triton-ascend 3.5.1; C2 profile `ascend910-c2-vllm`
  （采集时物理 chip 2，其他卡被租户占用）。
- 实现: fp32 域 max/exp/sum 原语组合（**有限标量恒 1**，NaN/±Inf 标量为 NaN；
  空维先校验 dim）
  （`kernel/ascend910.py`，公共分解在 `common/ascend_dense.py`）。
  **Ascend 公开 softmax 实现不调用本原语**；单独注册本原语时公开入口
  不消费该 Python 注册面。
- 注册: 双键 **`AutogradPrivateUse1` + `PrivateUse1`**——grad/no_grad 走
  Autograd 键、inference_mode 走基键（`items.dispatch` 真机三口径表）。
- 边界: 非 NPU / 其他 dtype 显式报错; 归约族/gelu 组合路径比厂商 fused
  kernel 慢（见性能分册），精度达标。
- 证据: [probes/ascend910_dense_p0_report.md](../../probes/ascend910_dense_p0_report.md)
  · `probes/out/ascend910_dense_p0_probe.json` · `probes/out/ascend910_dense_c2.json`
  · `reports/perf__softmax_ascend910.json`；C2-routing-boundary：生成窗口 0；引擎内定向探针 rel ~3e-4。
## 2. p800-kunlunxin（issue #64, 本轮）

> 同上环境; 取证 §2.1/§2.4。

| 绑定项 | 结论 |
|---|---|
| 注册 key | `AutogradCUDA`（grad/no_grad/直调命中; inference_mode 零命中 #19.3） |
| redispatch 键 | 后端键 CUDA → XMLIR 厂商 kernel |
| 原生精度 | fp16 2.4e-4 / bf16 2.0e-3 / fp32 3.6e-7 |
| h2f 边界 | `half_to_float=True` 对 fp16/bf16/fp32 **均原生可用**（输出 fp32, rel ≤ 2.6e-7）——与 thead-ppu「仅 Half」不同, 透传 |
| 反向 | `_softmax_backward_data` 厂商 kernel 原生可用 |
