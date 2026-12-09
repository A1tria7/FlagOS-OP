# Matmul 算子开发报告（`aten::matmul`）

[PPU 主线报告](#ppu) · [P800 Gems 5 报告](#p800)

<a id="ppu"></a>
## PPU

### 开发报告: matmul（issue #55, 2026-11-25/26）

#### 1. 语义定义
通用矩阵乘（台账 41,595 次/285 模型; 公共骨架, PPU 首交付）。参考实现 `reference.py`（fp32 内部精度 + cast 回,
docs/acceptance.md 参考实现约定）; 判卷口径见 accuracy.md。

#### 2. 实现选型
原生委托（分形态组合反向: 2D/ND/广播/1D 全覆盖）。选型依据（真机探针 probes/thead_dense_p0_probe.py, 卡6）:
- 原生可用性与精度取证 → 复用/自研裁定;
- redispatch 键口径: **后端键 CUDA** 与直调逐位一致;
  CompositeExplicitAutograd 落 ATen 组合分解, 半精度分化（bf16 LN 差 0.031 实证）;
- 注册键口径: **AutogradCUDA**（CUDA 基键注册会覆盖该栈 autocast 粘合并
  致同键 redispatch 重入——RecursionError 实证）。

#### 3. dispatch 证据链
注册 `aten::matmul@AutogradCUDA`; op 层拦截/回退/反向三段验证全绿
（intercepted_calls 见 test-report.md）。

#### 4. 测试设计
三层覆盖要点: 非 BLOCK 整倍数维度（3072/5000/5120/4097/1023, #15a 教训）、
三 dtype、哨兵（确定性 + 输入敏感）、边界输入、反向对拍（vs fp32/CPU 参考）。

#### 5. 黄金与精度
CPU 权威黄金（seed 可复现 + sha256 索引）; 官方 CPU ATen 语义对拍内建于
gen_golden; 真机校验结果见 accuracy.md。

#### 6. 性能
短采样 + synchronize 口径; native/direct/reference 三方对照,
数字见 performance.md（可由 script/bench_perf.py 复现）。

#### 7. 交付物
README / REPORT / PLATFORM / MERGE / reports 四件套 / goldendata（spec+README,
data 不入库）/ script 三件套 / test 三层 / example 一键 / probes 取证。

<a id="p800"></a>
## P800

| 项目 | 内容 |
|---|---|
| 路线和开发级别 | A1，Triton 实现，Torch 组合用于对照 |
| 目标平台 | `p800-kunlunxin-gems5` |
| 日期与状态 | 2026-12-09，`PARTIAL`，P800 C2 待审阅 |

### 1. 环境配置

| 记录 | 硬件 | 软件栈与证据 |
|---|---|---|
| P800 Gems 5 | P800 OAM 物理卡 5 对应 `/dev/xpu7` 和逻辑 `cuda:1`。C2 使用物理卡 4、5 | Python 3.10.18、PyTorch 2.9.0+cu129、XMLIR 1.0.0.1、Triton 3.0.0+f69a5406、FlagGems 5.0.0。C2 使用 vLLM 0.20.2+empty、vllm-plugin-FL 0.2.0+g38e7dbc、Transformers 4.57.6 |

P800 实测主机驱动为 5.0.21.47、固件为 1.0.2.51.2.9。`CUDA_VISIBLE_DEVICES=0,1` 为该容器内的编号，单卡测试选逻辑卡 1。最终分发和性能门禁在干净提交 `b0f581b61aa4d0d55a224c643d80df8793911a68` 上运行。环境锁提供软件版本依据，主机驱动与卡号取自实测记录。 [P800 环境锁](../../../configs/env/p800-kunlunxin-gems5.lock.yaml) · [P800 实测](p800-kunlunxin.md)

### 2. 算子定义

公开接口为 `aten::matmul(Tensor self, Tensor other) -> Tensor`。支持向量内积、向量与矩阵乘法、二维矩阵乘法，以及高维批次乘法和批维广播。参考实现内部用 FP32 计算，再转回输入 dtype。黄金规格覆盖 FP32、FP16、BF16、尾块、空维、K=0/1/2、非连续及零 stride 布局。GEMM 判卷用 `max|实际值−参考值| / max|参考值|`，容差 `5e-2`，零参考按规格走绝对误差。 [参考实现](../reference.py) · [输入规格](../goldendata/inputs_spec.yaml) · [精度口径](accuracy.md) · [验收标准](../../../docs/acceptance.md#accuracy)

### 3. 实现说明

P800 按 XMLIR 和厂商运行时选中 Triton 后端。矩阵乘采用 32³ tile 与 FP32 累加，K 保留为运行时参数以规避 BF16 K=1 尾掩码丢失。反向复用 GEMM 计算 dA、dB，并归约广播批维。空输出和 K=0 由入口直接构造。常规注册绑定 `AutogradCUDA` 和 `CUDA`，C2 推理沿 `CUDA` 进入 Triton。 [P800 后端](../kernel/backends/p800_kunlunxin.py) · [K=1 根因](k1_root_cause.md)

P800 后端使用公共 shape 规约及输出形状恢复逻辑，测试采用统一黄金规格。`register_a1` 按设备延迟加载后端。Torch 组合路径可做诊断对照，硬件级实现的范围单独登记。 [公共 Shape](../kernel/_shape.py) · [注册入口](../register.py) · [硬件级范围](../kernel/hardware_level/README.md)

### 4. 验证结果

| 层级 | P800 Gems 5 |
|---|---|
| Kernel | `PASS`，72 组前向及双侧梯度，最大误差 `7.752e-3`，两项哨兵通过 |
| 框架层 | `PASS`，双键三模式和梯度通过，K=0 证明注册命中可独立于 Triton launch |
| 应用层 | C1 `PASS`，12 次命中。C2 取得 24 次生成窗口真实命中，评审 `PARTIAL` |
| 黄金 | `PASS`，Triton 直调、A1 Triton、Torch 组合各 216/216。Native 207/216 |
| 整合回归 | 逐键分发及冻结门禁在干净 Git 检出上完成 |

消费者、引擎、日期和采集身份见 [总体报告](../REPORT.md#p800) · [测试矩阵](test-report.md#p800) · [最终验证数据](final_validation_p800-kunlunxin-gems5.json)

### 5. 性能

P800 横向样本中，`matrix_regular` FP16 前向的 Native/Triton 延迟为 `0.041383/0.092237 ms`，speedup `0.449×`，两条路径的判卷误差均为 `1.177e-4`。该用例的 FlagGems `mm` 编译缺少有效样本。可比的三方性能、精度代价及完整门禁表见 [性能分册](performance.md)

### 6. 已知问题与风险

| 问题 | 影响 | 状态 |
|---|---|---|
| P800 BF16 K=1 特化丢失清零语义 | SRAM 残留污染计算 | 本算子动态 K 修复已验证，厂商编译器触发路径见专项报告 |
| P800 原生空批维与 CUDA 单键反向 | 原生黄金有 9 组 BMM 报错，单键训练反向报后端错误 | 双键生产路径及自研空输出通过，原生边界已记录 |
| FlagGems 5 编译失败与语义覆盖限制 | 三方性能和精度只覆盖可执行、语义相同的子集 | `PARTIAL`，可比 `dot` 样本及失败原因已归档 |
| 历史 Native 反向波动 | 完整轮 1 WARN | 冻结中央门禁复测为 OK，单线程自定义采样用于缓解，触发条件待确认 |

[K=1 根因](k1_root_cause.md) · [验收清单](pr-readiness.md)

### 7. 结论与后续

P800 三层、黄金、哨兵和中央门禁已验证。P800 C2 已采集并核对 9 项仓库源码指纹，待维护者审阅。[PR 验收清单](pr-readiness.md#p800) · [交付要求](../../../docs/acceptance.md#levels)

### 附录 复现命令

从仓库根目录运行。以下以本次 P800 容器内的卡号为例，使用 `--out` 与 `--golden` 指向同一目录。

```bash
python3 scripts/check_env.py --device p800-kunlunxin-gems5
python3 ops/matmul/example.py cpu

golden_dir=$(mktemp -d)
python3 ops/matmul/script/gen_golden.py --device cpu --out "$golden_dir"
export CUDA_VISIBLE_DEVICES=0,1 MATMUL_TEST_DEVICE=cuda:1
python3 ops/matmul/example.py p800-kunlunxin-gems5
python3 ops/matmul/script/check_accuracy.py --profile p800-kunlunxin-gems5 \
  --impl a1-triton --golden "$golden_dir"
```

性能采样、真实引擎启动及探针复现分别见 [性能分册](performance.md) · [P800 C2](p800-kunlunxin.md) · [K=1 根因](k1_root_cause.md)
