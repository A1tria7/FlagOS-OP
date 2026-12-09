# Matmul 精度分册

[PPU 主线报告](#ppu) · [P800 Gems 5 报告](#p800)

<a id="ppu"></a>
## PPU

### 精度分册: matmul（2026-11-25/26）

#### 容差依据（docs/acceptance.md 唯一权威表）

- pointwise 有界输出 → abs: fp32=1e-5(2e-5) / fp16|bf16=1e-2
- GEMM/乘加放大形态 → rel: 5e-2（除以 max|ref|）

#### 黄金校验（真机 cuda:6）

```
native: matmul: native @ cuda:6 30 / 30 PASS, worst=7.692e-03
```

#### 误差来源说明

- bf16 量化噪声 ~1e-2（容差档依据）; 参考实现 fp32 内部 + cast 回,
  不把量化噪声当实现误差;
- 累加型算子（GEMM 累加）以独立高精度参考判卷, 消除累加序噪声。

#### 边界记录

- 非有限值 parity 以官方 CPU ATen 为锚（+inf 行为的平台分化见 PLATFORM.md）。

<a id="p800"></a>
## P800

### 1. 用例覆盖

当前统一规格有 24 个用例。每例覆盖 FP32、FP16、BF16 和 3 个固定种子，共 216 组。每组检查前向输出、dA 与 dB。输入通常为正态随机值并乘以 `0.25`，特殊用例按规格设置。[统一规格](../goldendata/inputs_spec.yaml) · [黄金数据说明](../goldendata/README.md)

| 类别 | 用例 | 代表输入或边界 | 用例数 | 样本数 |
|---|---|---|---:|---:|
| 二维 GEMM | `matrix_tail`、`matrix_regular`、`matrix_tiny` | `(63,127) @ (127,65)`、`(128,256) @ (256,192)`、`(2,2) @ (2,2)` | 3 | 27 |
| 向量 | `dot`、`matrix_vector`、`vector_matrix` | `(67,) @ (67,)`、`(37,65) @ (65,)`、`(65,) @ (65,29)` | 3 | 27 |
| 批次及广播 | `batch_tail`、`batch_broadcast`、`batch_matrix`、`matrix_batch` | 3D 同批、`(2,1,33,65) @ (1,3,65,47)`、两种矩阵与批次输入顺序 | 4 | 36 |
| 布局 | `noncontiguous`、`zero_stride` | `(65,37) @ (37,29)` 转置左输入，及扩展行的零 stride 输入和上游梯度 | 2 | 18 |
| 空维与 K=0 | `empty_m`、`empty_n`、`empty_batch`、`zero_k` | 空行、空列、空批维和零规约长度 | 4 | 36 |
| 极小 K | `rank_one`、`singleton_k2` | `(37,K) @ (K,65)`，K 为 1 或 2 | 2 | 18 |
| 特殊值 | `zero_input`、`large_input` | 全零左输入、大幅值正态输入（scale=16） | 2 | 18 |
| 补充的大尺寸及高维形态 | `ppu_k_tail`、`ppu_mn_tail`、`ppu_matrix`、`ppu_four_dimensional` | K=5000、M=5120、规则二维、四维批次和二维矩阵 | 4 | 36 |
| 合计 | | | **24** | **216** |

### 2. 容差与结果

P800 黄金和 Kernel 直测以 CPU FP32 前向和反向生成参考，再转回输入 dtype。判卷先核对 dtype 和 shape。参考最大绝对值非零时，误差为 `max(abs(got-ref)) / max(abs(ref))`，三种 dtype 均按 `5e-2` 判定。参考全零时用最大绝对误差，FP32 容差 `1e-5`，FP16/BF16 容差 `1e-2`。形状、dtype 匹配的空结果记录为 0 误差。A1 黄金同时检查注册命中。黄金的组数以整组前向和两侧梯度全部通过计。 [验收标准](../../../docs/acceptance.md#accuracy) · [判卷脚本](../script/check_accuracy.py)

| 实现或检查 | 通过数 | 最大记录误差 | 判定 |
|---|---:|---:|---|
| Triton 直调黄金 | 216/216 | 7.752e-3 | `PASS` |
| A1 Triton 黄金 | 216/216 | 7.752e-3 | `PASS` |
| Torch 组合黄金 | 216/216 | 7.752e-3 | `PASS` |
| 原生 PyTorch 对照 | 207/216 | 成功子集未记录最大值 | `PARTIAL`，9 组空批维报错 |
| Kernel 直测 | 72/72 | 7.752e-3 | `PASS`，24 用例 × 3 dtype，双哨兵通过 |
| FlagGems 同语义 `dot` 前向 | 3/3 可计时样本 | 1.065e-7 | `PASS` 限于三组 `dot` 性能样本的计时前检查 |

黄金记录提供各实现的全局最坏值。横向性能 JSON 提供每个可计时样本的 `max_check_error`，其中 FlagGems `dot` 的 FP32、FP16、BF16 误差分别为 `1.065e-7`、`0`、`0`。这些数值来自性能样本。 [测试报告](test-report.md) · [性能样本](perf_horizontal_p800-kunlunxin-gems5.json)

P800 最终双键分发样本的最大前向误差为 `4.049e-3`，dA、dB 分别为 `3.984e-3`、`3.185e-3`。两项单侧梯度检查通过。 [逐键验证原始数据](final_validation_p800-kunlunxin-gems5.json)

### 3. 失败分析与边界

| 用例或路径 | 结果 | 解释与证据 |
|---|---|---|
| P800 Native `empty_batch` | `(0,7,17) @ (0,17,9)` 在三 dtype × 三种子全部失败 | XMLIR `xblas_ops/bmm.cpp:256` 返回 error code 7。Triton 提前构造空结果，9 组对应的前向与梯度均通过 |
| P800 BF16 K=1 | 原编译路径曾因残留 SRAM 出错 | 动态 K 修复后，Gems 5 的秩一前向和矩阵向量 dA 各测三种子，每组 40 次，240 次均在阈值内 |
| P800 FlagGems | `mm`、`bmm`、`mv` 的同语义性能样本遇到编译错误 | 有效精度对照限于 `dot`，其余失败原因按原始记录留档 |

[K=1 编译诊断](k1_root_cause.md) · [P800 平台边界](p800-kunlunxin.md) · [FlagGems 逐用例数据](perf_horizontal_p800-kunlunxin-gems5.json)

### 4. 复现

从仓库根目录生成 CPU 黄金，再在目标 P800 Gems 5 环境核对三条实现和 Native 对照。以下设备号对应本报告容器。

```bash
golden_dir=$(mktemp -d)
python3 ops/matmul/script/gen_golden.py --device cpu --out "$golden_dir"
export CUDA_VISIBLE_DEVICES=0,1 MATMUL_TEST_DEVICE=cuda:1
for impl in triton a1-triton torch native; do
  python3 ops/matmul/script/check_accuracy.py \
    --profile p800-kunlunxin-gems5 --impl "$impl" --golden "$golden_dir"
done
```
