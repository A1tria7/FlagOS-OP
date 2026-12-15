# 平台绑定清单（Platform Binding）— thead-ppu

> 环境锁定: flagos-ppu-wt-dev 基座: torch 2.10.0 / triton 3.6.0 / flagtree 0.6.1+ppu3.6（wheel 损坏在册）/ python 3.12.3; 无 flag_gems
> 用卡 6（物理卡号口径, sdpa PLATFORM §3c-2）;
> 跨平台移植时逐项重验, 不要把单平台实验结果当成普适行为。

| 绑定项 | 结论 |
|---|---|
| 注册 key | `AutogradCUDA`（thead 范式, 自带解析反向; inference_mode 零命中 = #19.3 边界） |
| Triton tanh | PPU triton 3.6.0 `tl.math` **无 tanh**（erf 有）→ 手写稳定 tanh `1-2/(exp(2\|x\|)+1)`（#13 同款, IEEE inf 算术溢出安全） |
| schema | `approximate` 为 **keyword-only**（位置传参在 C++ boxed redispatch 层同样报错） |
| 非有限值 | `gelu(+inf, none)`: 官方 CPU=NaN（golden 锚）vs 设备 erf 公式=+Inf——不定式两种合法 IEEE 解释, INFO case 不硬判（gen_golden 注） |
| FlagFix #5867 | 修复对象=ascend 后端 CANN pow 查表（geglu/gelu_and_mul/gelu.py）; **平台边界=昇腾**; PPU 不消费 CANN libdevice, 不可复现; 迁移的是写法规约（fp32 显式常量/无 int 指数）; 真武验收按本算子三层+黄金独立完成 |
| 性能 | `1.08–1.10×` 仅限 8192×8192 半精度（复跑 fp16=1.082×, 历史 JSON bf16=1.098×）; 小形状/4096×4096/fp32 走 native |

---

## 实测默认路由与回退（评审 2026-11-30 第 4 点落地）

- **路由**: 连续 + 半精度（fp16/bf16）+ numel ≥ 8192² → Triton;
  其余（小形状、fp32、4096² 及未测区间）→ 原生。依据
  reports/performance.md 实测: 8192² 半精度 1.088–1.102× 获胜,
  4096² 0.458–0.906×、小形状 ~0.147× 慢于 native。阈值取实测获胜
  边界（保守）; 中间区间补测后可调。
- **非连续**: `contiguous()` 后进 Triton（逐元素值不变, 输出与原生
  逐位一致）。原先"非连续走回退"已移除——基键（C2 注入）注册下
  回退的 CUDA redispatch 会重入自身（评审 CPU 等价注册复现）。
- **基键注入口径**: 路由关闭, 支持 dtype 全量 Triton（无双跑数值
  分化——C2 双跑 token 逐位一致）; 不支持的 dtype/形状显式报错防回环。
- **生产注册（AutogradCUDA）**: 回退 = CUDA redispatch → 原生
  （无重入——CUDA 键非本注册）。

## C2 基键直调口径（2026-11-28, thead-ppu-c2 锁定栈实证）

- 本算子生产 impl 即自研 Triton kernel（无 aten::gelu redispatch）→
  基键 CUDA 注册**无回环**, 无需独立直调 impl（其余六个委托型算子的
  基键直调差异见各自 kernel.<op>_ppu_direct / PLATFORM.md）。
- C2 引擎双跑 token 逐位一致（tiny-GPT-2 前向 38 次命中, gelu MLP
  自然消费）; 生产注册仍 AutogradCUDA。


---

## Ascend 910（issue #72, 2026-12-08）

- 环境: Ascend910_9382 / CANN 9.0.0 / torch 2.10.0+cpu / torch_npu 2.10.0 /
  FlagGems 5.3.5 / triton-ascend 3.5.1; C2 profile `ascend910-c2-vllm`
  （采集时物理 chip 2，其他卡被租户占用）。
- 实现: FlagGems 5.3.5 CANN pow 修复实现（none/tanh 前反向）（`kernel/ascend910.py`，公共分解在 `common/ascend_dense.py`）。
- 注册: 双键 **`AutogradPrivateUse1` + `PrivateUse1`**——grad/no_grad 走
  Autograd 键、inference_mode 走基键（`items.dispatch` 真机三口径表）。
- 边界: 非 NPU / 其他 dtype 显式报错; 归约族/gelu 组合路径比厂商 fused
  kernel 慢（见性能分册），精度达标。
- 证据: [probes/ascend910_dense_p0_report.md](../../probes/ascend910_dense_p0_report.md)
  · `probes/out/ascend910_dense_p0_probe.json` · `probes/out/ascend910_dense_c2.json`
  · `reports/perf_gelu_ascend910.json`；C2：tiny GPT-2 生成命中 34；SmolLM2 用 SiLU 未消费。
## 2. p800-kunlunxin（issue #64, 本轮）

> 同上环境; 取证 §2.1/§2.4/§2.5。

| 绑定项 | 结论 |
|---|---|
| 注册 key | `AutogradCUDA`（自带反向） |
| 路由（实测划定） | **默认 native 委托**（划界依据: 2026-11-30 历史测量厂商 aten gelu tanh ≈2.54ms vs 自研 Triton ≈9.58ms = 3.8× 慢（xpu3 无 unroll 优化）——**原始测量记录未归档, 数值待复测**; 当前归档 `reports/perf_gelu_p800-kunlunxin.json` 为同实现双行旧口径, 仅作历史数据, 不含实际命中记录）; `GELU_P800_IMPL=triton` 为显式 opt-in |
| 原生精度 | fp16 ≤2.7e-4 / bf16 ≤4.0e-3 / fp32 ≤1.2e-7; 边界样本（-0.0 符号、次正规输出清零、±1e30 bwd NaN）如实记录 |
| FlagFix 迁移 | 写法规约（x*x、fp32 常量、稳定 tanh）已入 `kernel/p800_kunlunxin.py`（GELU_P800_IMPL=triton 路径）; pow 问题的适用范围是 FlagGems 实现, 厂商 aten 二进制不受影响; FlagFix 负尾重放 4/4 PASS |
| 安装版 FlagGems | `gelu(tanh)` 在 \|x\|≳12.93 处 **NaN**（三 dtype; 阈值实测, 机理推断）; none 路径正确但 pow 慢 → 不路由 |
| 非连续/越界 | 非连续、非三 dtype、numel 超 int32 → 原生回退 |
