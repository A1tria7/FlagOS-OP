# 精度分册: matmul（2026-11-25/26）

## 容差依据（docs/acceptance.md 唯一权威表）

- pointwise 有界输出 → abs: fp32=1e-5(2e-5) / fp16|bf16=1e-2
- GEMM/乘加放大形态 → rel: 5e-2（除以 max|ref|）

## 黄金校验（真机 cuda:6）

```
native: matmul: native @ cuda:6 30 / 30 PASS, worst=7.692e-03
```

## 误差来源说明

- bf16 量化噪声 ~1e-2（容差档依据）; 参考实现 fp32 内部 + cast 回,
  不把量化噪声当实现误差;
- 累加型算子（GEMM 累加）以独立高精度参考判卷, 消除累加序噪声。

## 边界记录

- 非有限值 parity 以官方 CPU ATen 为锚（+inf 行为的平台分化见 PLATFORM.md）。

## 昆仑芯 P800 精度（p800-kunlunxin-gems5）

直接 Triton、A1 Triton 和 Torch 组合均通过 216/216 组前向与双输入梯度。
原生 PyTorch 通过 207/216，9 组空批维用例在厂商 BMM 返回 error code 7。
BF16 K=1 的六组探针各重复 40 次，结果 0 次超差。

[规格与实测](p800-kunlunxin.md) · [K=1 根因](k1_root_cause.md)
