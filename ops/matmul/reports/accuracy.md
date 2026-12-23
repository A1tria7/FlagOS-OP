# 精度分册: matmul（多平台，更新至 2026-12-09）

## 容差依据（docs/acceptance.md 唯一权威表）

- pointwise 有界输出 → abs: fp32=1e-5(2e-5) / fp16|bf16=1e-2
- GEMM/乘加放大形态 → rel: 5e-2（除以 max|ref|）

## thead-ppu 历史黄金校验（真机 cuda:6）

```
native: matmul: native @ cuda:6 30 / 30 PASS, worst=7.692e-03
```

## 误差来源说明

- bf16 量化噪声 ~1e-2（容差档依据）; 参考实现 fp32 内部 + cast 回,
  不把量化噪声当实现误差;
- 累加型算子（GEMM 累加）以独立高精度参考判卷, 消除累加序噪声。

## 边界记录

- 非有限值 parity 以官方 CPU ATen 为锚（+inf 行为的平台分化见 PLATFORM.md）。

## 华为昇腾910（2026-12-08）

- 黄金 30/30 通过，最坏相对误差 `7.353e-3`。
- 覆盖 2D、3D、广播批维、一维 dot/mv 和实际 mm/bmm 分发路径。
- 原始数据见 `probes/out/ascend910_dense_p0_probe.json`。

## 昆仑芯 P800 精度（p800-kunlunxin-gems5）

直接 Triton、A1 Triton 和 Torch 组合均通过 216/216 组前向与双输入梯度。
原生 PyTorch 通过 207/216，9 组空批维用例在厂商 BMM 返回 error code 7。
BF16 K=1 的六组探针各重复 40 次，结果 0 次超差。

[规格与实测](p800-kunlunxin.md) · [K=1 根因](k1_root_cause.md)

## 寒武纪 MLU590

2026-12-23 在算子镜像 `9ea0e3138915` 运行 v02。24 个形状、3 种 dtype、每组合 3 个种子，
每个样本均比较输出、dA 和 dB。非零参考的最大相对误差阈值为 0.05，零参考
绝对容差为 FP32 1e-5、FP16/BF16 1e-2。

| 路径 | 通过 | 跳过 | 三项合计最坏误差 |
|---|---:|---:|---:|
| backend | 216/216 | 0 | 0.007752 |
| a1-backend | 216/216 | 0 | 0.007752 |
| native | 216/216 | 0 | 0.007407 |

A1 计数为 216。逐样本记录在远程 `preopt/{backend,a1-backend,native}.json`。
设备上下文调整后的全量回执待核，当前汇总不推断各分项最坏样本。
[版本与证据](cambricon.md) 列出完整路径和输入清单哈希。

### 2026-11-11 兼容性精度

共用 16 类输入的兼容性黄金，每组包含前向、`dA`、`dB`：

- Triton 直调：144/144；
- A1：144/144，命中 144 次；
- 最坏前向/反向误差：`6.26e-3` / `7.41e-3`；
- FP32 / FP16 / BF16 均覆盖。

该结果来自兼容性容器，不等同于 `mlu590` 锁定环境正式 PASS。详见
[cambricon.md](cambricon.md)。

## 壁仞 Biren166M 支持 dtype 精度

2026-12-23 两版各完成直调及 A1 144/144，三项误差与最坏样例见[逐版记录](biren_evidence/pr82/validation.json)。

独立 C2 镜像 `c2cross01` 也完成直调和 A1 各 144/144，分别核对输出和两个输入梯度。
[固定 Gemma3n](biren_evidence/pr82/c2.json) 三条序列完全一致，正确性窗口每次对比 3072 个全词表值，最大绝对差 0。

2026-12-09 使用统一 24 类输入的扩展黄金，对 BR10x 支持的 FP32/BF16
执行 144 组（24 × 2 dtype × 3 seed）：

| 入口 | 通过 | A1 命中 | 最坏相对误差 |
|---|---:|---:|---:|
| platform backend 直调 | 144/144 | 不适用 | `7.752e-3` |
| A1 backend | 144/144 | 144 | `7.752e-3` |

覆盖 P800 新增的空批维、零 stride、ND/2D 双向广播、超长 K/M/N 和
`K=1` 用例。FP16 子进程被 BR10x SDK 以 `STATUS_NOT_SUPPORTED`
终止，未记为通过。
