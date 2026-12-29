# tanh 平台绑定清单

## 昆仑芯 P800

| 绑定项 | 结论 |
|---|---|
| profile | `p800-kunlunxin-gems5` |
| 环境 | PyTorch 2.9.0 + Triton 3.0.0 + FlagGems 5.0.0 + XPU-RT 5.0.21 |
| 注册键 | `AutogradCUDA`（canonical）+ `CUDA`（compatibility） |
| 计算 dtype | fp16 / bf16 / fp32 |
| 通用路径 | FlagGems `pointwise_dynamic`，稳定指数式 tanh |
| 1～256 元素 | 无 mask、下标钳制、256 lane 扩展、输出裁剪 |
| 回退 | 非目标 dtype/layout 走 ATen redispatch |
| 证据 | C1；RNN 状态更新三 dtype 前反向双跑 |

### 平台约束

- XMLIR 将 XPU 表示为 CUDA 设备；隔离容器中物理卡可映射为逻辑
  `cuda:0`，通过 `TANH_TEST_DEVICE` 覆盖测试设备，不修改中央 profile；
- FlagGems 5.0 tanh shim 在当前 P800 小张量路径可阻塞，因此实现不直接
  调用该 shim；
- bf16 小张量直接把 fp32 表达式写入 bf16 缓冲、以及双输入专用反向
  kernel，均在当前栈观察到阻塞，现采用已验证的分阶段方案；
- 性能结论只适用于报告中列出的 shape、dtype、容器和采样参数。

## 后续平台

昇腾、寒武纪、平头哥、燧原、壁仞必须分别补 profile、backend、注册键、
黄金、三层测试和性能证据；在此之前保持 planned，不复制 P800 结论。
