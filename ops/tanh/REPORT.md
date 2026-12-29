# aten.tanh 交付报告

## 结论

已完成昆仑芯 P800 的 `aten.tanh` 前向、反向、A1 注册、三层测试、黄金和
性能矩阵工具。2026-12-23 在 P800 OAM / PyTorch 2.9.0 / Triton 3.0.0 /
FlagGems 5.0.0 环境复测：小边界烟测 9/9，通过 kernel 75 前向 + 9 反向，
op 层双键拦截 20 次，C1 RNN 状态更新三 dtype 基线/注入一致；候选黄金
57/57，通过 native 对照 54/57（仅三个 dtype 的 `-0.0` signbit 丢失）。

候选 kernel 当前以语义完整性和边界可运行性为主要成果。21 个
shape×dtype case 的前反向矩阵中候选 0 组胜出；前向/反向几何平均分别为
native 的 0.1674× / 0.1644×，不宣称性能领先。默认注册保持 native，完整
矩阵见 [性能分册](reports/performance.md)。

## 关键修复

1. P800 小张量不使用 mask：钳制越界下标、扩展到 256 lane、输出后裁剪；
2. bf16 前向先写 fp32 临时缓冲，再由 ATen 转换；
3. bf16 小反向改为 fp32 ATen 组合；
4. 稳定 tanh 使用绝对值指数式，避免大负值下溢，并保留 signed zero；
5. 所有设备测试使用容器内硬超时，避免残留进程占卡。

## 交付物

- 核心：README / REPORT / `__init__.py` / reference / register / example；
- 实现：torch 组合、Triton 边界路径、昆仑芯 FlagGems 后端；
- 测试：kernel / op / framework 三层 + CPU 契约 + P800 烟测；
- 数据：声明式黄金规格、生成脚本、校验脚本；
- 性能：native 对照的 shape×dtype 前反向矩阵；
- 文档：development / test-report / accuracy / performance / PLATFORM / MERGE。

## 证据等级

P800 当前为 **C1**：小型 RNN 状态更新 consumer 在隔离子进程中完成
float16、bfloat16、float32 基线/注入前反向双跑并命中算子。未进行真实
vLLM 生成链 C2，因此不得标记为 C2。
