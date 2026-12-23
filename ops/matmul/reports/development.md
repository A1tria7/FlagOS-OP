# 开发报告: matmul（issue #55, 2026-11-25/26）

## 1. 语义定义
通用矩阵乘（台账 41,595 次/285 模型; 公共骨架, PPU 首交付）。参考实现 `reference.py`（fp32 内部精度 + cast 回,
docs/acceptance.md 参考实现约定）; 判卷口径见 accuracy.md。

## 2. 实现选型
原生委托（分形态组合反向覆盖 2D/ND/广播/1D）。选型依据如下，取自卡 6 的
真机探针。[探针脚本](../../../probes/thead_dense_p0_probe.py) ·
[原始记录](../../../probes/out/thead_dense_p0_probe.json)

- 原生可用性与精度取证 → 复用/自研裁定;
- redispatch 键口径: **后端键 CUDA** 与直调逐位一致;
  CompositeExplicitAutograd 落 ATen 组合分解, 半精度分化（bf16 LN 差 0.031 实证）;
- 注册键口径: **AutogradCUDA**（CUDA 基键注册会覆盖该栈 autocast 粘合并
  致同键 redispatch 重入——RecursionError 实证）。

## 3. dispatch 证据链
注册 `aten::matmul@AutogradCUDA`; op 层拦截/回退/反向三段验证全绿
（intercepted_calls 见 test-report.md）。

## 4. 测试设计
三层覆盖要点: 非 BLOCK 整倍数维度（3072/5000/5120/4097/1023, #15a 教训）、
三 dtype、哨兵（确定性 + 输入敏感）、边界输入、反向对拍（vs fp32/CPU 参考）。

## 5. 黄金与精度
CPU 权威黄金（seed 可复现 + sha256 索引）; 官方 CPU ATen 语义对拍内建于
gen_golden; 真机校验结果见 accuracy.md。

## 6. 性能
短采样 + synchronize 口径; native/direct/reference 三方对照,
数字见 performance.md（可由 script/bench_perf.py 复现）。

## 7. 交付物
README / REPORT / PLATFORM / MERGE / reports 四件套 / goldendata（spec+README,
data 不入库）/ script 三件套 / test 三层 / example 一键 / probes 取证。

## 昆仑芯后端合入

同一 A1 入口按显式平台或探测到的软件栈选定 backend。PPU 生产委托与
CUDA 基键直调仍使用各自原有路由。P800 复用 PR #35 的动态 K Triton
kernel，使用公共 shape 处理与显式一阶反向。PPU 和 P800 共享 CPU
黄金规格并维护各自的实测结果。

[平台接口](../PLATFORM.md) · [昆仑芯实测](p800-kunlunxin.md)

## MLU590 / Biren166M 后端迁移

多平台重构把设备差异收敛在 `kernel/backends/`：

| 平台 | backend | 计算原语 | 注册键 |
|---|---|---|---|
| P800 | `p800_kunlunxin.py` | Triton dot | `AutogradCUDA` + 推理 `CUDA` |
| MLU590 | `mlu590.py` | Triton dot | `AutogradPrivateUse1` + `PrivateUse1` |
| Biren166M | `biren.py` | SUPA vendor 2-D matmul | `AutogradPrivateUse1` + `PrivateUse1` |
| thead-ppu | `thead_ppu.py` | native 委托 | `AutogradCUDA` |

公共 `_shape.py` 统一向量升降维、批维广播、梯度归约和零 stride 连续化。
`register_a1` 同时保留主线 `platform=`、旧 `backend=` 和新的 `impl=`
调用，避免破坏 P800/PPU 已有入口。

### MLU590 设备上下文与引擎适配

v02 通过全量黄金后，v04 将 MLU 后端设备守卫从 FlagGems 提供的
`torch_device_fn.device` 切换到 `torch.mlu.device`，避免在 EngineCore 首个前向中
引入整套 FlagGems。Triton dot、梯度归约和公共注册策略保持不变。已用独立的
[派发测试](../test/mlu_dispatch.py) 验证候选真实双键、启动次数及注销。

独立 C2 栈中，Transformers 5.11 校验 Gemma3n 的整数窗口，MLU 分支保留原值。
厂商融合 RMSNorm 要求末维连续，三个进程组统一应用布局处理。调用来自实际
`AltUp.predict` 和 logits 计算。两次调试的首个错误分别见 `engine01` 和 `engine02`。
[平台报告](cambricon.md) 区分试跑与正式验收。

### Biren166M

2026-12-23 单矩阵路径跳过批量广播与切片，批量路径保留。独立复验见[平台记录](biren.md)。

壁仞最初 7-shape smoke 已扩展到统一 24-shape 规格，支持 FP32/BF16
直调及 A1 各 144/144。独立 C2 进程在引擎启动前加载厂商插件，使用相同的
[布局适配](../test/biren_c2.py) 处理 RMSNorm、RoPE、线性层、KV 缓存和分片视图。
保留 `Gemma3nAltUp.predict` 原始消费点，按 EngineCore、worker、模型栈和 PID 计数交叉复核。
`brc205` 得到 48 次有效调用，待复审。
