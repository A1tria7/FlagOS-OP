# tanh 开发报告

## 1. 目标

为 P800 提供 `aten::tanh` 可注册实现，并覆盖训练所需反向、边界 shape、
三种常用浮点 dtype 和 C1 consumer。

## 2. 语义

前向为 `y=tanh(x)`，反向为 `dx=dy*(1-y²)`。CPU 参考对低精度输入在
fp32 中计算后转换回原 dtype；整数与 bool 遵循 ATen 的 float32 输出语义。

## 3. 方案

通用路径使用昆仑芯 FlagGems `pointwise_dynamic`；1～256 元素采用固定
256 lane 无 mask kernel。越界 lane 重读最后一个合法元素，随后只裁剪合法
区间。稳定公式按绝对值计算并恢复符号，零值直接回传输入。

## 4. 反向

注册层用自定义 `torch.autograd.Function` 保存前向输出。小张量使用 fp32
ATen 组合；其他目标 dtype 使用 FlagGems tanh backward。

## 5. 注册

路线 A1，覆盖 `aten::tanh`。canonical key 为 `AutogradCUDA`，兼容 key 为
`CUDA`，Library 句柄保存在模块级，支持进程内和文件调用计数。

## 6. 验证

2026-12-23 基于最新主线复测：CPU 契约 5/5、全库 CPU 单测 522 项通过；
小边界 9/9；kernel 75 前向 + 9 反向；op 拦截 20 次；C1 consumer 三
dtype 均匹配；候选黄金 57/57。详见测试分册。

## 7. 遗留

- 需要继续优化通用 pointwise 和小张量启动开销；
- 当前仅 P800 C1，五个平台和真实模型 C2 待后续工作；
- 共享服务器其他卡有任务，本次使用同机空闲物理 XPU2，并映射为隔离容器
  的逻辑 `cuda:0`；设备选择不写入共享 profile。
